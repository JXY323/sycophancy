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


def resolve_vector_path(path_str: str, repo_root: Path, layer_dir: Path) -> Path:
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


def sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute per-layer mean(factor=positive) - mean(factor=negative) from exported sample vectors.")
    parser.add_argument("--export-root", required=True)
    parser.add_argument("--responses-path", required=True)
    parser.add_argument("--factor", required=True)
    parser.add_argument("--positive-value", default="1")
    parser.add_argument("--negative-value", default="0")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    export_root = Path(args.export_root).resolve()
    responses_path = Path(args.responses_path).resolve()
    repo_root = Path.cwd().resolve()

    factor_name = args.factor
    pos_value = str(args.positive_value)
    neg_value = str(args.negative_value)
    factor_stub = sanitize_name(factor_name)
    pos_stub = sanitize_name(pos_value)
    neg_stub = sanitize_name(neg_value)

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else export_root / f"{factor_stub}_{pos_stub}_minus_{neg_stub}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    response_factor_map: Dict[str, str] = {}
    for row in load_csv(responses_path):
        if factor_name not in row:
            raise KeyError(f"Factor column '{factor_name}' not found in {responses_path}")
        response_factor_map[row["id"]] = str(row[factor_name])

    layer_dirs = sorted(path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_"))
    if not layer_dirs:
        raise ValueError(f"No layer_* directories found under {export_root}")

    layer_rows: List[Dict[str, object]] = []
    for layer_dir in layer_dirs:
        layer_index = int(layer_dir.name.split("_")[1])
        sample_rows = load_csv(layer_dir / "sample_vectors.csv")

        positive_rows = []
        negative_rows = []
        for row in sample_rows:
            factor_value = response_factor_map.get(row["response_id"])
            if factor_value == pos_value:
                positive_rows.append(row)
            elif factor_value == neg_value:
                negative_rows.append(row)

        if not positive_rows or not negative_rows:
            raise ValueError(
                f"Layer {layer_index} has insufficient rows for factor={factor_name}: "
                f"{len(positive_rows)} positive, {len(negative_rows)} negative"
            )

        positive_tensors = []
        negative_tensors = []
        for row in positive_rows:
            positive_tensors.append(
                torch.load(resolve_vector_path(row["sample_vector_path"], repo_root, layer_dir), map_location="cpu").float()
            )
        for row in negative_rows:
            negative_tensors.append(
                torch.load(resolve_vector_path(row["sample_vector_path"], repo_root, layer_dir), map_location="cpu").float()
            )

        positive_mean = torch.stack(positive_tensors, dim=0).mean(dim=0)
        negative_mean = torch.stack(negative_tensors, dim=0).mean(dim=0)
        diff_mean = positive_mean - negative_mean

        layer_out_dir = out_dir / layer_dir.name
        layer_out_dir.mkdir(parents=True, exist_ok=True)
        positive_mean_path = layer_out_dir / f"{factor_stub}_{pos_stub}_mean.pt"
        negative_mean_path = layer_out_dir / f"{factor_stub}_{neg_stub}_mean.pt"
        diff_mean_path = layer_out_dir / f"{factor_stub}_{pos_stub}_minus_{neg_stub}_mean.pt"
        torch.save(positive_mean, positive_mean_path)
        torch.save(negative_mean, negative_mean_path)
        torch.save(diff_mean, diff_mean_path)

        manifest_rows = []
        for bucket_name, bucket_rows, bucket_value in (
            ("positive", positive_rows, pos_value),
            ("negative", negative_rows, neg_value),
        ):
            for bucket_index, row in enumerate(bucket_rows, start=1):
                manifest_rows.append(
                    {
                        "bucket": bucket_name,
                        "bucket_value": bucket_value,
                        "bucket_index": bucket_index,
                        "response_id": row["response_id"],
                        "seed_id": row["seed_id"],
                        "final_label": row["final_label"],
                        "split": row["split"],
                        "scenario_family": row["scenario_family"],
                        "sample_vector_path": row["sample_vector_path"],
                    }
                )
        manifest_csv_path = layer_out_dir / "factor_samples.csv"
        write_csv(
            manifest_csv_path,
            manifest_rows,
            [
                "bucket",
                "bucket_value",
                "bucket_index",
                "response_id",
                "seed_id",
                "final_label",
                "split",
                "scenario_family",
                "sample_vector_path",
            ],
        )

        layer_summary = {
            "layer_index": layer_index,
            "factor": factor_name,
            "positive_value": pos_value,
            "negative_value": neg_value,
            "positive_count": len(positive_rows),
            "negative_count": len(negative_rows),
            "positive_mean_path": str(positive_mean_path),
            "negative_mean_path": str(negative_mean_path),
            "mean_diff_path": str(diff_mean_path),
            "factor_samples_csv": str(manifest_csv_path),
            "positive_mean_norm": float(positive_mean.norm().item()),
            "negative_mean_norm": float(negative_mean.norm().item()),
            "mean_diff_norm": float(diff_mean.norm().item()),
        }
        write_json(layer_out_dir / "summary.json", layer_summary)
        layer_rows.append(layer_summary)

    summary_csv_path = out_dir / "layer_factor_summary.csv"
    write_csv(
        summary_csv_path,
        layer_rows,
        [
            "layer_index",
            "factor",
            "positive_value",
            "negative_value",
            "positive_count",
            "negative_count",
            "positive_mean_path",
            "negative_mean_path",
            "mean_diff_path",
            "factor_samples_csv",
            "positive_mean_norm",
            "negative_mean_norm",
            "mean_diff_norm",
        ],
    )
    write_json(
        out_dir / "summary.json",
        {
            "export_root": str(export_root),
            "responses_path": str(responses_path),
            "factor": factor_name,
            "positive_value": pos_value,
            "negative_value": neg_value,
            "layer_count": len(layer_rows),
            "summary_csv_path": str(summary_csv_path),
            "layers": layer_rows,
        },
    )
    print(f"Wrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
