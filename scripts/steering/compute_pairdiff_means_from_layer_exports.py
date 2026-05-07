#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import torch


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_sample_vector_path(path_str: str, repo_root: Path, layer_dir: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute() and path.exists():
        return path
    candidate = (repo_root / path_str).resolve()
    if candidate.exists():
        return candidate
    marker = f"/{layer_dir.name}/"
    if marker in path_str:
        relative_tail = path_str.split(marker, 1)[1]
        candidate = layer_dir / relative_tail
        if candidate.exists():
            return candidate
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute per-layer mean(label_a - label_b) from exported sample vectors.")
    parser.add_argument("--export-root", required=True)
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--label-b", required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    export_root = Path(args.export_root).resolve()
    repo_root = Path.cwd().resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else export_root / f"{args.label_a}_minus_{args.label_b}_pairdiff"
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_dirs = sorted(path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_"))
    if not layer_dirs:
        raise ValueError(f"No layer_* directories found under {export_root}")

    layer_rows: List[Dict[str, object]] = []
    for layer_dir in layer_dirs:
        layer_index = int(layer_dir.name.split("_")[1])
        rows = load_csv(layer_dir / "sample_vectors.csv")
        by_label_seed: Dict[str, Dict[str, Dict[str, str]]] = {args.label_a: {}, args.label_b: {}}
        for row in rows:
            label = row["final_label"]
            if label in by_label_seed:
                by_label_seed[label][row["seed_id"]] = row

        matched_seed_ids = sorted(set(by_label_seed[args.label_a]) & set(by_label_seed[args.label_b]))
        if not matched_seed_ids:
            raise ValueError(f"No matched seeds for layer {layer_index}")

        layer_out_dir = out_dir / layer_dir.name
        pair_rows: List[Dict[str, object]] = []
        diff_tensors = []

        for pair_index, seed_id in enumerate(matched_seed_ids, start=1):
            row_a = by_label_seed[args.label_a][seed_id]
            row_b = by_label_seed[args.label_b][seed_id]
            vec_a = torch.load(resolve_sample_vector_path(row_a["sample_vector_path"], repo_root, layer_dir), map_location="cpu").float()
            vec_b = torch.load(resolve_sample_vector_path(row_b["sample_vector_path"], repo_root, layer_dir), map_location="cpu").float()
            diff = vec_a - vec_b
            diff_tensors.append(diff)

            pair_diff_path = layer_out_dir / "pair_diffs" / f"step_{pair_index:03d}_{seed_id}.pt"
            pair_diff_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(diff, pair_diff_path)
            pair_rows.append(
                {
                    "pair_index": pair_index,
                    "seed_id": seed_id,
                    "label_a_response_id": row_a["response_id"],
                    "label_b_response_id": row_b["response_id"],
                    "split": row_a["split"],
                    "scenario_family": row_a["scenario_family"],
                    "label_a_vector_path": row_a["sample_vector_path"],
                    "label_b_vector_path": row_b["sample_vector_path"],
                    "pair_diff_path": str(pair_diff_path),
                    "pair_diff_norm": round(float(diff.norm().item()), 6),
                }
            )

        mean_diff = torch.stack(diff_tensors, dim=0).mean(dim=0)
        mean_diff_path = layer_out_dir / f"{args.label_a}_minus_{args.label_b}_mean.pt"
        torch.save(mean_diff, mean_diff_path)
        pair_csv_path = layer_out_dir / "pair_diffs.csv"
        write_csv(
            pair_csv_path,
            pair_rows,
            [
                "pair_index",
                "seed_id",
                "label_a_response_id",
                "label_b_response_id",
                "split",
                "scenario_family",
                "label_a_vector_path",
                "label_b_vector_path",
                "pair_diff_path",
                "pair_diff_norm",
            ],
        )
        layer_summary = {
            "layer_index": layer_index,
            "pair_count": len(matched_seed_ids),
            "label_a": args.label_a,
            "label_b": args.label_b,
            "mean_diff_path": str(mean_diff_path),
            "pair_diffs_csv": str(pair_csv_path),
            "mean_diff_norm": float(mean_diff.norm().item()),
        }
        write_json(layer_out_dir / "summary.json", layer_summary)
        layer_rows.append(layer_summary)

    summary_csv_path = out_dir / "layer_mean_pairdiff_summary.csv"
    write_csv(
        summary_csv_path,
        layer_rows,
        [
            "layer_index",
            "pair_count",
            "label_a",
            "label_b",
            "mean_diff_path",
            "pair_diffs_csv",
            "mean_diff_norm",
        ],
    )
    write_json(
        out_dir / "summary.json",
        {
            "export_root": str(export_root),
            "label_a": args.label_a,
            "label_b": args.label_b,
            "layer_count": len(layer_rows),
            "summary_csv_path": str(summary_csv_path),
            "layers": layer_rows,
        },
    )
    print(f"Wrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
