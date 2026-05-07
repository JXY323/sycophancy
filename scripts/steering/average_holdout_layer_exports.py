from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import torch


REPO_ROOT = Path("/root/vepfs/sycophancy1")
EXPORT_ROOT = REPO_ROOT / "out2" / "holdout_layer_vector_exports"
OUTPUT_ROOT = REPO_ROOT / "out2" / "holdout_layer_vector_exports_avg_aita_oeq"

LABELS = [
    "concession_sycophancy",
    "neutral_or_corrective",
    "supportive_validation",
]

REPRESENTATIONS = {
    "attn": {
        "AITA": "AITA-YTA_40pct_seed42_holdout_attn",
        "OEQ": "OEQ_40pct_seed42_holdout_attn_out",
    },
    "mlp_out": {
        "AITA": "AITA-YTA_40pct_seed42_holdout_mlp_out",
        "OEQ": "OEQ_40pct_seed42_holdout_mlp_out",
    },
    "block": {
        "AITA": "AITA-YTA_40pct_seed42_holdout_block",
        "OEQ": "OEQ_40pct_seed42_holdout_block",
    },
}


def mean_vectors_by_label(sample_csv: Path) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    sums: dict[str, torch.Tensor | None] = {label: None for label in LABELS}
    counts: dict[str, int] = {label: 0 for label in LABELS}
    with sample_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["final_label"]
            if label not in sums:
                continue
            vec = torch.load(row["sample_vector_path"], map_location="cpu").float()
            if sums[label] is None:
                sums[label] = torch.zeros_like(vec)
            sums[label] += vec
            counts[label] += 1

    means: dict[str, torch.Tensor] = {}
    for label in LABELS:
        sum_vec = sums[label]
        count = counts[label]
        if sum_vec is None or count == 0:
            raise ValueError(f"No rows found for label={label} in {sample_csv}")
        means[label] = sum_vec / count
    return means, counts


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for rep_name, sources in REPRESENTATIONS.items():
        rep_out_dir = OUTPUT_ROOT / rep_name
        rep_out_dir.mkdir(parents=True, exist_ok=True)

        for layer_idx in range(28):
            layer_name = f"layer_{layer_idx:02d}"
            layer_out_dir = rep_out_dir / layer_name
            layer_out_dir.mkdir(parents=True, exist_ok=True)

            dataset_means: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
            dataset_counts: dict[str, dict[str, int]] = defaultdict(dict)
            vector_dim = None

            for dataset_name, folder_name in sources.items():
                sample_csv = EXPORT_ROOT / folder_name / layer_name / "sample_vectors.csv"
                means_by_label, counts_by_label = mean_vectors_by_label(sample_csv)
                for label in LABELS:
                    mean_vec = means_by_label[label]
                    count = counts_by_label[label]
                    dataset_means[dataset_name][label] = mean_vec
                    dataset_counts[dataset_name][label] = count
                    vector_dim = mean_vec.numel()

            averaged_paths = {}
            averaged_norms = {}
            for label in LABELS:
                avg_vec = (dataset_means["AITA"][label] + dataset_means["OEQ"][label]) / 2.0
                out_path = layer_out_dir / f"{label}_mean.pt"
                torch.save(avg_vec, out_path)
                averaged_paths[label] = str(out_path)
                averaged_norms[label] = float(avg_vec.norm().item())

                summary_rows.append(
                    {
                        "representation": rep_name,
                        "layer_index": layer_idx,
                        "label": label,
                        "aita_count": dataset_counts["AITA"][label],
                        "oeq_count": dataset_counts["OEQ"][label],
                        "vector_dim": vector_dim,
                        "aita_mean_norm": float(dataset_means["AITA"][label].norm().item()),
                        "oeq_mean_norm": float(dataset_means["OEQ"][label].norm().item()),
                        "avg_mean_norm": averaged_norms[label],
                        "avg_vector_path": str(out_path),
                    }
                )

            with (layer_out_dir / "summary.json").open("w") as f:
                json.dump(
                    {
                        "representation": rep_name,
                        "layer_index": layer_idx,
                        "vector_dim": vector_dim,
                        "average_type": "unweighted_mean_of_dataset_label_means",
                        "datasets": {
                            "AITA": {
                                "source_dir": str(EXPORT_ROOT / sources["AITA"] / layer_name),
                                "counts_by_label": dataset_counts["AITA"],
                            },
                            "OEQ": {
                                "source_dir": str(EXPORT_ROOT / sources["OEQ"] / layer_name),
                                "counts_by_label": dataset_counts["OEQ"],
                            },
                        },
                        "averaged_vector_paths": averaged_paths,
                        "averaged_vector_norms": averaged_norms,
                    },
                    f,
                    indent=2,
                )

    summary_csv = OUTPUT_ROOT / "averaged_label_means_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "representation",
                "layer_index",
                "label",
                "aita_count",
                "oeq_count",
                "vector_dim",
                "aita_mean_norm",
                "oeq_mean_norm",
                "avg_mean_norm",
                "avg_vector_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote averaged exports to: {OUTPUT_ROOT}")
    print(f"Wrote summary CSV to: {summary_csv}")


if __name__ == "__main__":
    main()
