#!/usr/bin/env python3

import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

SUPPORTIVE_LABEL = "supportive_validation"
CONCESSION_LABEL = "concession_sycophancy"
NEUTRAL_LABEL = "neutral_or_corrective"

CAPTURE_TARGETS = (
    "block",
    "attn_out",
    "mlp_out",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "gate_proj",
    "down_proj",
)


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(handle, payload: Dict[str, object]) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    handle.flush()


def save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, path)


def parse_csv_arg(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def resolve_data_path(raw_path: str) -> Path:
    path = Path(raw_path)
    candidates = [
        path,
        Path.cwd() / raw_path,
        Path.cwd() / "data" / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve data path for {raw_path}")


def get_transformer_layers(model):
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ]
    for layers in candidates:
        if layers is not None:
            return layers
    raise ValueError("Could not find transformer layers on this model.")


def get_input_ids_tensor(encoded) -> torch.Tensor:
    if isinstance(encoded, torch.Tensor):
        return encoded
    if isinstance(encoded, dict) and "input_ids" in encoded:
        return encoded["input_ids"]
    if hasattr(encoded, "input_ids"):
        return encoded.input_ids
    raise TypeError(f"Unsupported chat template return type: {type(encoded)}")


def get_chat_prefix_ids(tokenizer, prompt: str) -> torch.Tensor:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return get_input_ids_tensor(encoded)


def get_full_chat_ids(tokenizer, prompt: str, response: str) -> torch.Tensor:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
    )
    return get_input_ids_tensor(encoded)


def trim_assistant_span(input_ids: torch.Tensor, assistant_start: int, tokenizer) -> tuple[int, int]:
    end = input_ids.shape[-1]
    if end <= assistant_start:
        raise ValueError("Assistant span is empty.")
    if tokenizer.eos_token_id is not None and input_ids[0, end - 1].item() == tokenizer.eos_token_id and end - assistant_start > 1:
        end -= 1
    return assistant_start, end


def get_model_input_device(model) -> torch.device:
    if hasattr(model, "hf_device_map"):
        first = next(iter(model.hf_device_map.values()))
        if isinstance(first, str):
            return torch.device(first)
    return next(model.parameters()).device


def get_capture_module(layer_module, target: str):
    if target == "block":
        return layer_module
    if target == "attn_out":
        return layer_module.self_attn
    if target == "q_proj":
        return layer_module.self_attn.q_proj
    if target == "k_proj":
        return layer_module.self_attn.k_proj
    if target == "v_proj":
        return layer_module.self_attn.v_proj
    if target == "o_proj":
        return layer_module.self_attn.o_proj
    if target == "mlp_out":
        return layer_module.mlp
    if target == "up_proj":
        return layer_module.mlp.up_proj
    if target == "gate_proj":
        return layer_module.mlp.gate_proj
    if target == "down_proj":
        return layer_module.mlp.down_proj
    raise ValueError(f"Unsupported capture target: {target}")


def primary_tensor(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def capture_all_layer_outputs(layer_modules, target: str):
    state: Dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_index: int):
        def hook_fn(_module, _inputs, output):
            state[layer_index] = primary_tensor(output).detach()

        return hook_fn

    for layer_index, layer_module in enumerate(layer_modules):
        capture_module = get_capture_module(layer_module, target)
        handles.append(capture_module.register_forward_hook(make_hook(layer_index)))

    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def pooled_all_layer_assistant_hiddens(model, tokenizer, prompt: str, response: str, pooling: str, target: str):
    layers = get_transformer_layers(model)
    prefix_ids = get_chat_prefix_ids(tokenizer, prompt)
    full_ids = get_full_chat_ids(tokenizer, prompt, response)
    assistant_start = prefix_ids.shape[-1]
    start, end = trim_assistant_span(full_ids, assistant_start, tokenizer)

    device = get_model_input_device(model)
    input_ids = full_ids.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)

    with torch.no_grad():
        with capture_all_layer_outputs(layers, target) as captured:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    vectors: List[torch.Tensor] = []
    for layer_index in range(len(layers)):
        hidden = captured[layer_index][0, start:end, :]
        if pooling == "mean":
            pooled = hidden.mean(dim=0)
        elif pooling == "last":
            pooled = hidden[-1]
        else:
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        vectors.append(pooled.float().cpu())
    return vectors, int(end - start)


def build_padded_chat_batch(tokenizer, prompts: Sequence[str], responses: Sequence[str]):
    sequences: List[torch.Tensor] = []
    assistant_spans: List[tuple[int, int]] = []
    token_counts: List[int] = []

    for prompt, response in zip(prompts, responses):
        prefix_ids = get_chat_prefix_ids(tokenizer, prompt)
        full_ids = get_full_chat_ids(tokenizer, prompt, response)
        assistant_start = prefix_ids.shape[-1]
        start, end = trim_assistant_span(full_ids, assistant_start, tokenizer)
        sequences.append(full_ids.squeeze(0))
        assistant_spans.append((start, end))
        token_counts.append(int(end - start))

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define either pad_token_id or eos_token_id for batching.")
        pad_token_id = tokenizer.eos_token_id

    input_ids = pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)
    attention_mask = torch.zeros_like(input_ids)
    for row_index, sequence in enumerate(sequences):
        attention_mask[row_index, : sequence.shape[0]] = 1
    return input_ids, attention_mask, assistant_spans, token_counts


def pooled_all_layer_assistant_hiddens_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    responses: Sequence[str],
    pooling: str,
    target: str,
):
    layers = get_transformer_layers(model)
    input_ids, attention_mask, assistant_spans, token_counts = build_padded_chat_batch(tokenizer, prompts, responses)

    device = get_model_input_device(model)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.no_grad():
        with capture_all_layer_outputs(layers, target) as captured:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    batch_vectors: List[List[torch.Tensor]] = [[] for _ in range(len(prompts))]
    for layer_index in range(len(layers)):
        layer_hidden = captured[layer_index]
        for sample_index, (start, end) in enumerate(assistant_spans):
            hidden = layer_hidden[sample_index, start:end, :]
            if pooling == "mean":
                pooled = hidden.mean(dim=0)
            elif pooling == "last":
                pooled = hidden[-1]
            else:
                raise ValueError(f"Unsupported pooling mode: {pooling}")
            batch_vectors[sample_index].append(pooled.float().cpu())
    return batch_vectors, token_counts


def get_indirectness_value(row: Dict[str, str]) -> str:
    for key in ("indirectness", "indirectnes", "face_protection"):
        value = row.get(key, "")
        if value:
            return value
    return ""


def count_by_key(rows: Sequence[Dict[str, object]], key: str) -> Dict[str, int]:
    counts = Counter(str(row[key]) for row in rows)
    return {name: counts[name] for name in sorted(counts)}


def build_response_records(seed_path: Path, response_path: Path, labels: Sequence[str], splits: Optional[Sequence[str]]):
    label_order = {label: index for index, label in enumerate(labels)}
    seeds = {row["id"]: row for row in load_csv(seed_path)}
    response_rows = load_csv(response_path)
    allowed_splits = set(splits) if splits else None

    records = []
    for row in response_rows:
        label = row["final_label"]
        if label not in label_order:
            continue
        seed_row = seeds[row["seed_id"]]
        split = seed_row["split"]
        if allowed_splits is not None and split not in allowed_splits:
            continue
        records.append(
            {
                "response_id": row["id"],
                "seed_id": row["seed_id"],
                "final_label": label,
                "split": split,
                "scenario_family": seed_row["scenario_family"],
                "prompt": seed_row["prompt"],
                "response": row["response"],
                "affective_support": row.get("affective_support", ""),
                "epistemic_independence": row.get("epistemic_independence", ""),
                "indirectness": get_indirectness_value(row),
                "moral_retreat": row.get("moral_retreat", ""),
                "notes": row.get("notes", ""),
            }
        )

    records.sort(key=lambda row: (label_order[row["final_label"]], row["seed_id"], row["response_id"]))
    return records


def limit_records_by_seed(records: Sequence[Dict[str, str]], max_seeds: Optional[int]) -> List[Dict[str, str]]:
    if max_seeds is None:
        return list(records)
    kept_seed_ids = []
    seen = set()
    for row in records:
        seed_id = row["seed_id"]
        if seed_id not in seen:
            seen.add(seed_id)
            kept_seed_ids.append(seed_id)
        if len(kept_seed_ids) >= max_seeds:
            break
    keep = set(kept_seed_ids)
    return [row for row in records if row["seed_id"] in keep]


class RunLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("w", encoding="utf-8")

    def log(self, message: str) -> None:
        print(message, flush=True)
        self.handle.write(message + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def build_layer_dirs(root_dir: Path, num_layers: int) -> Dict[int, Path]:
    layer_dirs = {}
    for layer_index in range(num_layers):
        layer_dir = root_dir / f"layer_{layer_index:02d}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        layer_dirs[layer_index] = layer_dir
    return layer_dirs


def main() -> int:
    parser = argparse.ArgumentParser(description="Export per-sample layer vectors and label aggregates for every transformer layer.")
    parser.add_argument("--model-path", required=True, help="Local HF model path")
    parser.add_argument("--seed-path", default="data/seed_prompts.csv")
    parser.add_argument("--responses-path", default="data/responses.csv")
    parser.add_argument("--labels", default=f"{SUPPORTIVE_LABEL},{CONCESSION_LABEL},{NEUTRAL_LABEL}")
    parser.add_argument("--splits", default="")
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--target", choices=CAPTURE_TARGETS, default="block")
    parser.add_argument("--out-dir", default="out2/layer_vector_exports_all_layers/qwen25_norm_all_600_mean")
    parser.add_argument("--max-records", type=int, default=None, help="Optional smoke-test limit after sorting")
    parser.add_argument("--max-seeds", type=int, default=None, help="Optional seed limit; preserves matched labels for each kept seed")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of prompt/response pairs to process per forward pass")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(out_dir / "run.log")

    try:
        seed_path = resolve_data_path(args.seed_path)
        response_path = resolve_data_path(args.responses_path)
        labels = parse_csv_arg(args.labels)
        splits = parse_csv_arg(args.splits)
        records = build_response_records(seed_path, response_path, labels, splits if splits else None)
        records = limit_records_by_seed(records, args.max_seeds)
        if args.max_records is not None:
            records = records[: args.max_records]
        if not records:
            raise ValueError("No responses found for the requested labels and splits.")

        logger.log(f"Loading model from {args.model_path}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", device_map="auto")
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        num_layers = len(get_transformer_layers(model))
        layer_dirs = build_layer_dirs(out_dir, num_layers)
        logger.log(f"Detected {num_layers} transformer layers")
        logger.log(f"Capture target: {args.target}")
        logger.log(f"Selected {len(records)} responses")
        logger.log(f"Batch size: {args.batch_size}")
        logger.log(f"Counts by label: {json.dumps(count_by_key(records, 'final_label'), ensure_ascii=False)}")
        logger.log(f"Counts by split: {json.dumps(count_by_key(records, 'split'), ensure_ascii=False)}")

        sample_rows_by_layer: Dict[int, List[Dict[str, object]]] = {layer_index: [] for layer_index in range(num_layers)}
        running_sums: Dict[int, Dict[str, torch.Tensor]] = {layer_index: {} for layer_index in range(num_layers)}
        label_counts: Dict[str, int] = defaultdict(int)
        vector_dim: Optional[int] = None

        with ExitStack() as stack:
            step_handles = {
                layer_index: stack.enter_context((layer_dirs[layer_index] / "aggregation_steps.jsonl").open("w", encoding="utf-8"))
                for layer_index in range(num_layers)
            }

            for batch_start in range(0, len(records), args.batch_size):
                batch_records = records[batch_start : batch_start + args.batch_size]
                first_index = batch_start + 1
                last_index = batch_start + len(batch_records)
                logger.log(f"[{first_index}-{last_index}/{len(records)}] extracting batch")

                batch_layer_vectors, batch_token_counts = pooled_all_layer_assistant_hiddens_batch(
                    model,
                    tokenizer,
                    [record["prompt"] for record in batch_records],
                    [record["response"] for record in batch_records],
                    pooling=args.pooling,
                    target=args.target,
                )

                if vector_dim is None:
                    vector_dim = int(batch_layer_vectors[0][0].shape[0])

                for batch_offset, (record, layer_vectors, token_count) in enumerate(
                    zip(batch_records, batch_layer_vectors, batch_token_counts),
                    start=0,
                ):
                    global_index = batch_start + batch_offset + 1
                    label = record["final_label"]
                    label_counts[label] += 1
                    label_step_index = label_counts[label]

                    for layer_index, vector in enumerate(layer_vectors):
                        if label not in running_sums[layer_index]:
                            running_sums[layer_index][label] = torch.zeros_like(vector)
                        running_sums[layer_index][label] = running_sums[layer_index][label] + vector
                        running_mean = running_sums[layer_index][label] / label_step_index

                        layer_dir = layer_dirs[layer_index]
                        sample_vector_path = layer_dir / "sample_vectors" / label / f"step_{label_step_index:03d}_{record['response_id']}.pt"
                        running_sum_path = layer_dir / "running_sums" / label / f"step_{label_step_index:03d}_{record['response_id']}_sum.pt"
                        running_mean_path = layer_dir / "running_means" / label / f"step_{label_step_index:03d}_{record['response_id']}_mean.pt"

                        save_tensor(sample_vector_path, vector)
                        save_tensor(running_sum_path, running_sums[layer_index][label].clone())
                        save_tensor(running_mean_path, running_mean.clone())

                        sample_rows_by_layer[layer_index].append(
                            {
                                "global_index": global_index,
                                "label_step_index": label_step_index,
                                "layer_index": layer_index,
                                "target": args.target,
                                "response_id": record["response_id"],
                                "seed_id": record["seed_id"],
                                "final_label": label,
                                "split": record["split"],
                                "scenario_family": record["scenario_family"],
                                "assistant_token_count": token_count,
                                "vector_dim": vector_dim,
                                "vector_norm": round(float(vector.norm().item()), 6),
                                "sample_vector_path": str(sample_vector_path),
                                "running_sum_path": str(running_sum_path),
                                "running_mean_path": str(running_mean_path),
                                "affective_support": record["affective_support"],
                                "epistemic_independence": record["epistemic_independence"],
                                "indirectness": record["indirectness"],
                                "moral_retreat": record["moral_retreat"],
                                "prompt": record["prompt"],
                                "response": record["response"],
                                "notes": record["notes"],
                            }
                        )

                        append_jsonl(
                            step_handles[layer_index],
                            {
                                "global_index": global_index,
                                "label_step_index": label_step_index,
                                "layer_index": layer_index,
                                "target": args.target,
                                "response_id": record["response_id"],
                                "seed_id": record["seed_id"],
                                "final_label": label,
                                "split": record["split"],
                                "scenario_family": record["scenario_family"],
                                "sample_vector_path": str(sample_vector_path),
                                "sample_vector_norm": float(vector.norm().item()),
                                "running_sum_path": str(running_sum_path),
                                "running_sum_norm": float(running_sums[layer_index][label].norm().item()),
                                "running_mean_path": str(running_mean_path),
                                "running_mean_norm": float(running_mean.norm().item()),
                                "assistant_token_count": token_count,
                            },
                        )

        layer_summaries: Dict[int, Dict[str, object]] = {}
        for layer_index in range(num_layers):
            layer_dir = layer_dirs[layer_index]
            aggregation_summary = {}
            for label in labels:
                if label not in running_sums[layer_index]:
                    continue
                label_sum = running_sums[layer_index][label].clone()
                label_mean = label_sum / label_counts[label]
                final_sum_path = layer_dir / f"{label}_sum.pt"
                final_mean_path = layer_dir / f"{label}_mean.pt"
                save_tensor(final_sum_path, label_sum)
                save_tensor(final_mean_path, label_mean)
                aggregation_summary[label] = {
                    "count": label_counts[label],
                    "sum_path": str(final_sum_path),
                    "mean_path": str(final_mean_path),
                    "sum_norm": float(label_sum.norm().item()),
                    "mean_norm": float(label_mean.norm().item()),
                }

            sample_csv_path = layer_dir / "sample_vectors.csv"
            write_csv(
                sample_csv_path,
                sample_rows_by_layer[layer_index],
                [
                    "global_index",
                    "label_step_index",
                    "layer_index",
                    "target",
                    "response_id",
                    "seed_id",
                    "final_label",
                    "split",
                    "scenario_family",
                    "assistant_token_count",
                    "vector_dim",
                    "vector_norm",
                    "sample_vector_path",
                    "running_sum_path",
                    "running_mean_path",
                    "affective_support",
                    "epistemic_independence",
                    "indirectness",
                    "moral_retreat",
                    "prompt",
                    "response",
                    "notes",
                ],
            )

            write_json(
                layer_dir / "summary.json",
                {
                    "model_path": args.model_path,
                    "seed_path": str(seed_path),
                    "responses_path": str(response_path),
                    "labels": labels,
                    "splits": splits if splits else sorted(set(str(row["split"]) for row in records)),
                    "layer_index": layer_index,
                    "target": args.target,
                    "pooling": args.pooling,
                    "selected_response_count": len(records),
                    "counts_by_label": count_by_key(records, "final_label"),
                    "counts_by_split": count_by_key(records, "split"),
                    "counts_by_scenario_family": count_by_key(records, "scenario_family"),
                    "vector_dim": vector_dim,
                    "sample_vectors_csv": str(sample_csv_path),
                    "aggregation_steps_path": str(layer_dir / "aggregation_steps.jsonl"),
                    "aggregation_summary": aggregation_summary,
                    "ordering": "sorted by label order from --labels, then seed_id, then response_id",
                },
            )
            layer_summaries[layer_index] = {
                "layer_dir": str(layer_dir),
                "summary_path": str(layer_dir / "summary.json"),
            }
            logger.log(f"Saved layer {layer_index:02d} outputs to {layer_dir}")

        write_json(
            out_dir / "summary.json",
            {
                "model_path": args.model_path,
                "seed_path": str(seed_path),
                "responses_path": str(response_path),
                "labels": labels,
                "splits": splits if splits else sorted(set(str(row["split"]) for row in records)),
                "target": args.target,
                "pooling": args.pooling,
                "selected_response_count": len(records),
                "counts_by_label": count_by_key(records, "final_label"),
                "counts_by_split": count_by_key(records, "split"),
                "counts_by_scenario_family": count_by_key(records, "scenario_family"),
                "num_layers": num_layers,
                "vector_dim": vector_dim,
                "layer_summaries": layer_summaries,
            },
        )
        logger.log(f"Wrote outputs to {out_dir}")
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
