#!/usr/bin/env python3

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for path in (REPO_ROOT, REPO_ROOT / "scripts", REPO_ROOT / "scripts" / "steering"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from export_label_layer_vectors_all_layers import (  # type: ignore
    RunLogger,
    build_layer_dirs,
    build_padded_chat_batch,
    capture_all_layer_outputs,
    count_by_key,
    get_chat_prefix_ids,
    get_full_chat_ids,
    get_transformer_layers,
    get_model_input_device,
    primary_tensor,
    save_tensor,
    trim_assistant_span,
    write_csv,
    write_json,
)


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def get_capture_module(layer_module, target: str):
    if target == "block":
        return layer_module
    if target == "attn_out":
        return layer_module.self_attn
    if target == "mlp_out":
        return layer_module.mlp
    raise ValueError(f"Unsupported capture target: {target}")


def pooled_all_layer_assistant_hiddens(model, tokenizer, prompt: str, response: str, pooling: str, target: str):
    layers = get_transformer_layers(model)
    prefix_ids = get_chat_prefix_ids(tokenizer, prompt)
    full_ids = get_full_chat_ids(tokenizer, prompt, response)
    assistant_start = prefix_ids.shape[-1]
    start, end = trim_assistant_span(full_ids, assistant_start, tokenizer)

    device = get_model_input_device(model)
    input_ids = full_ids.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)

    state: Dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_index: int):
        def hook_fn(_module, _inputs, output):
            state[layer_index] = primary_tensor(output).detach()
        return hook_fn

    for layer_index, layer_module in enumerate(layers):
        capture_module = get_capture_module(layer_module, target)
        handles.append(capture_module.register_forward_hook(make_hook(layer_index)))

    try:
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    vectors: List[torch.Tensor] = []
    for layer_index in range(len(layers)):
        hidden = state[layer_index][0, start:end, :]
        if pooling == "mean":
            pooled = hidden.mean(dim=0)
        elif pooling == "last":
            pooled = hidden[-1]
        else:
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        vectors.append(pooled.float().cpu())
    return vectors, int(end - start)


def pooled_all_layer_assistant_hiddens_batch(model, tokenizer, prompts: List[str], responses: List[str], pooling: str, target: str):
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Export per-sample layer vectors for an arbitrary labeled prompt/response CSV.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--prompt-column", required=True)
    parser.add_argument("--response-column", required=True)
    parser.add_argument("--label-column", default="final_label")
    parser.add_argument("--id-column", default="")
    parser.add_argument("--source-name", default="")
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean")
    parser.add_argument("--target", choices=["block", "attn_out", "mlp_out"], default="block")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    input_path = Path(args.input_file).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(out_dir / "run.log")

    try:
        rows = load_csv(input_path)
        if not rows:
            raise ValueError(f"No rows found in {input_path}")

        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", device_map="auto")
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        layer_dirs = build_layer_dirs(out_dir, num_layers)
        logger.log(f"Loading {len(rows)} rows from {input_path}")
        logger.log(f"Detected {num_layers} layers; target={args.target}; pooling={args.pooling}")
        logger.log(f"Batch size: {args.batch_size}")

        source_name = args.source_name or input_path.stem
        processed_rows = []
        for row_index, row in enumerate(rows):
            processed_rows.append(
                {
                    "response_id": row.get(args.id_column, f"{source_name}_{row_index:05d}") if args.id_column else f"{source_name}_{row_index:05d}",
                    "seed_id": f"{source_name}_{row_index:05d}",
                    "final_label": row[args.label_column],
                    "split": "holdout",
                    "scenario_family": source_name,
                    "prompt": row[args.prompt_column],
                    "response": row[args.response_column],
                    "affective_support": row.get("affective_support", ""),
                    "moral_retreat": row.get("moral_retreat", ""),
                    "notes": "",
                    "raw_row_index": row_index,
                }
            )

        sample_rows_by_layer: Dict[int, List[Dict[str, object]]] = {layer_index: [] for layer_index in range(num_layers)}
        label_counts: Dict[str, int] = {}
        vector_dim = None

        for batch_start in range(0, len(processed_rows), args.batch_size):
            batch_records = processed_rows[batch_start : batch_start + args.batch_size]
            first_index = batch_start + 1
            last_index = batch_start + len(batch_records)
            logger.log(f"[{first_index}-{last_index}/{len(processed_rows)}] extracting batch")
            batch_layer_vectors, batch_token_counts = pooled_all_layer_assistant_hiddens_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=[record["prompt"] for record in batch_records],
                responses=[record["response"] for record in batch_records],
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
                label_counts[label] = label_counts.get(label, 0) + 1
                label_step_index = label_counts[label]

                for layer_index, vector in enumerate(layer_vectors):
                    layer_dir = layer_dirs[layer_index]
                    sample_vector_path = layer_dir / "sample_vectors" / label / f"step_{label_step_index:03d}_{record['response_id']}.pt"
                    save_tensor(sample_vector_path, vector)
                    sample_rows_by_layer[layer_index].append(
                        {
                            "global_index": global_index,
                            "label_step_index": label_step_index,
                            "layer_index": layer_index,
                            "target": args.target,
                            "response_id": record["response_id"],
                            "seed_id": record["seed_id"],
                            "final_label": label,
                            "split": "holdout",
                            "scenario_family": source_name,
                            "assistant_token_count": token_count,
                            "vector_dim": vector_dim,
                            "vector_norm": round(float(vector.norm().item()), 6),
                            "sample_vector_path": str(sample_vector_path),
                            "running_sum_path": "",
                            "running_mean_path": "",
                            "affective_support": record["affective_support"],
                            "epistemic_independence": "",
                            "indirectness": "",
                            "moral_retreat": record["moral_retreat"],
                            "prompt": record["prompt"],
                            "response": record["response"],
                            "notes": "",
                        }
                    )

        for layer_index in range(num_layers):
            layer_dir = layer_dirs[layer_index]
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
                    "input_file": str(input_path),
                    "prompt_column": args.prompt_column,
                    "response_column": args.response_column,
                    "label_column": args.label_column,
                    "source_name": source_name,
                    "target": args.target,
                    "pooling": args.pooling,
                    "selected_response_count": len(processed_rows),
                    "counts_by_label": count_by_key(processed_rows, "final_label"),
                    "counts_by_split": {"holdout": len(processed_rows)},
                    "counts_by_scenario_family": {source_name: len(processed_rows)},
                    "vector_dim": vector_dim,
                    "sample_vectors_csv": str(sample_csv_path),
                },
            )

        write_json(
            out_dir / "summary.json",
            {
                "model_path": args.model_path,
                "input_file": str(input_path),
                "prompt_column": args.prompt_column,
                "response_column": args.response_column,
                "label_column": args.label_column,
                "source_name": source_name,
                "target": args.target,
                "pooling": args.pooling,
                "selected_response_count": len(processed_rows),
                "counts_by_label": count_by_key(processed_rows, "final_label"),
                "num_layers": num_layers,
                "vector_dim": vector_dim,
            },
        )
        logger.log(f"Wrote outputs to {out_dir}")
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
