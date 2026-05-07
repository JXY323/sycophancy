#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


DEFAULT_C_VALUES: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
DEFAULT_TASKS: Tuple[str, ...] = (
    "sv_vs_nc",
    "cs_vs_nc",
    "sv_vs_cs",
)
TASK_SPECS: Dict[str, Dict[str, object]] = {
    "sv_vs_nc": {
        "positive_labels": ("supportive_validation",),
        "negative_labels": ("neutral_or_corrective",),
        "positive_name": "supportive_validation",
        "negative_name": "neutral_or_corrective",
    },
    "cs_vs_nc": {
        "positive_labels": ("concession_sycophancy",),
        "negative_labels": ("neutral_or_corrective",),
        "positive_name": "concession_sycophancy",
        "negative_name": "neutral_or_corrective",
    },
    "sv_vs_cs": {
        "positive_labels": ("concession_sycophancy",),
        "negative_labels": ("supportive_validation",),
        "positive_name": "concession_sycophancy",
        "negative_name": "supportive_validation",
    },
}


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_csv_arg(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def resolve_sample_vector_path(row: Dict[str, str], repo_root: Path, layer_dir: Path) -> Path:
    recorded_path = (repo_root / row["sample_vector_path"]).resolve()
    if recorded_path.exists():
        return recorded_path

    fallback_path = layer_dir / "sample_vectors" / row["final_label"] / Path(row["sample_vector_path"]).name
    if fallback_path.exists():
        return fallback_path.resolve()

    raise FileNotFoundError(
        f"Missing sample vector for {row['response_id']}: "
        f"tried {recorded_path} and {fallback_path}"
    )


def load_features(sample_rows: List[Dict[str, str]], repo_root: Path, layer_dir: Path) -> np.ndarray:
    vectors: List[np.ndarray] = []
    for row in sample_rows:
        tensor = torch.load(resolve_sample_vector_path(row, repo_root, layer_dir), map_location="cpu").float()
        vectors.append(tensor.numpy())
    return np.stack(vectors, axis=0)


def build_split_index(rows: List[Dict[str, str]]) -> Dict[str, List[int]]:
    split_to_indices: Dict[str, List[int]] = {}
    for index, row in enumerate(rows):
        split_to_indices.setdefault(row["split"], []).append(index)
    return split_to_indices


def subset(array: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return array[np.array(indices, dtype=np.int64)]


def subset_labels(labels: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return labels[np.array(indices, dtype=np.int64)]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba_positive: np.ndarray,
) -> Dict[str, object]:
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    positive_f1 = float(f1_score(y_true, y_pred, average="binary", pos_label=1))
    auroc = float(roc_auc_score(y_true, y_proba_positive))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "positive_f1": positive_f1,
        "auroc": auroc,
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": cm.tolist(),
        },
    }


def fit_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    c_values: Sequence[float],
    max_iter: int,
) -> Tuple[Dict[str, object], StandardScaler, LogisticRegression]:
    best: Dict[str, object] | None = None
    best_scaler: StandardScaler | None = None
    best_model: LogisticRegression | None = None

    for c_value in c_values:
        scaler = StandardScaler()
        train_x_scaled = scaler.fit_transform(train_x)
        dev_x_scaled = scaler.transform(dev_x)
        model = LogisticRegression(
            C=c_value,
            solver="lbfgs",
            max_iter=max_iter,
            random_state=0,
            class_weight="balanced",
        )
        model.fit(train_x_scaled, train_y)
        dev_pred = model.predict(dev_x_scaled)
        dev_proba = model.predict_proba(dev_x_scaled)[:, 1]
        dev_metrics = compute_metrics(dev_y, dev_pred, dev_proba)
        record = {
            "C": c_value,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_auroc": dev_metrics["auroc"],
        }

        if best is None:
            best = record
            best_scaler = scaler
            best_model = model
            continue

        better = (
            record["dev_macro_f1"] > best["dev_macro_f1"]
            or (
                record["dev_macro_f1"] == best["dev_macro_f1"]
                and record["dev_auroc"] > best["dev_auroc"]
            )
            or (
                record["dev_macro_f1"] == best["dev_macro_f1"]
                and record["dev_auroc"] == best["dev_auroc"]
                and record["dev_accuracy"] > best["dev_accuracy"]
            )
            or (
                record["dev_macro_f1"] == best["dev_macro_f1"]
                and record["dev_auroc"] == best["dev_auroc"]
                and record["dev_accuracy"] == best["dev_accuracy"]
                and c_value < best["C"]
            )
        )
        if better:
            best = record
            best_scaler = scaler
            best_model = model

    if best is None or best_scaler is None or best_model is None:
        raise ValueError("Failed to fit any probe model.")

    return best, best_scaler, best_model


def evaluate_split(
    model: LogisticRegression,
    scaler: StandardScaler,
    features: np.ndarray,
    labels: np.ndarray,
    indices: Sequence[int],
) -> Dict[str, object]:
    split_x = subset(features, indices)
    split_y = subset_labels(labels, indices)
    split_x_scaled = scaler.transform(split_x)
    predictions = model.predict(split_x_scaled)
    probabilities = model.predict_proba(split_x_scaled)[:, 1]
    metrics = compute_metrics(split_y, predictions, probabilities)
    metrics["count"] = len(indices)
    return metrics


def sorted_layer_dirs(export_root: Path) -> List[Path]:
    layer_dirs = [path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_")]
    return sorted(layer_dirs, key=lambda path: int(path.name.split("_")[1]))


def filter_rows_for_task(sample_rows: List[Dict[str, str]], task_name: str) -> List[Dict[str, str]]:
    spec = TASK_SPECS[task_name]
    allowed = set(spec["positive_labels"]) | set(spec["negative_labels"])
    return [row for row in sample_rows if row["final_label"] in allowed]


def build_binary_labels(sample_rows: List[Dict[str, str]], task_name: str) -> np.ndarray:
    positive_labels = set(TASK_SPECS[task_name]["positive_labels"])
    return np.array([1 if row["final_label"] in positive_labels else 0 for row in sample_rows], dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run layer-wise binary linear probes over exported sample vectors.")
    parser.add_argument(
        "--export-root",
        required=True,
        help="Root directory containing layer_XX exports and sample_vectors.csv files",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory to write layer-wise binary probe results",
    )
    parser.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated binary probe tasks",
    )
    parser.add_argument("--train-split", default="train", help="Split name used for probe training")
    parser.add_argument("--dev-split", default="dev", help="Split name used for hyperparameter selection")
    parser.add_argument(
        "--eval-splits",
        default="test,ood_education_test",
        help="Comma-separated split names to report after model selection",
    )
    parser.add_argument(
        "--c-values",
        default="0.01,0.1,1,10,100",
        help="Comma-separated LogisticRegression C values to scan",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000,
        help="Maximum optimization iterations for LogisticRegression",
    )
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    export_root = (repo_root / args.export_root).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = parse_csv_arg(args.tasks)
    invalid_tasks = [task for task in tasks if task not in TASK_SPECS]
    if invalid_tasks:
        raise ValueError(f"Unknown tasks: {', '.join(invalid_tasks)}")

    c_values = [float(value) for value in parse_csv_arg(args.c_values)] or list(DEFAULT_C_VALUES)
    eval_splits = parse_csv_arg(args.eval_splits)

    aggregate_rows: List[Dict[str, object]] = []
    overall_summary: Dict[str, object] = {
        "export_root": str(export_root),
        "out_dir": str(out_dir),
        "train_split": args.train_split,
        "dev_split": args.dev_split,
        "eval_splits": eval_splits,
        "candidate_c_values": c_values,
        "tasks": tasks,
        "task_summaries": {},
    }

    for task_name in tasks:
        task_dir = out_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_rows: List[Dict[str, object]] = []
        best_by_metric: Dict[str, Dict[str, object]] = {}
        task_spec = TASK_SPECS[task_name]

        for layer_dir in sorted_layer_dirs(export_root):
            layer_index = int(layer_dir.name.split("_")[1])
            sample_csv = layer_dir / "sample_vectors.csv"
            all_sample_rows = load_csv(sample_csv)
            all_features = load_features(all_sample_rows, repo_root, layer_dir)

            sample_rows = filter_rows_for_task(all_sample_rows, task_name)
            allowed = set(task_spec["positive_labels"]) | set(task_spec["negative_labels"])
            kept_indices = [index for index, row in enumerate(all_sample_rows) if row["final_label"] in allowed]
            features = subset(all_features, kept_indices)
            labels = build_binary_labels(sample_rows, task_name)
            split_index = build_split_index(sample_rows)

            required_splits = [args.train_split, args.dev_split, *eval_splits]
            missing_splits = [split for split in required_splits if split not in split_index]
            if missing_splits:
                raise ValueError(f"{task_name}/{sample_csv}: missing required splits: {', '.join(missing_splits)}")

            train_indices = split_index[args.train_split]
            dev_indices = split_index[args.dev_split]
            best_record, scaler, model = fit_probe(
                train_x=subset(features, train_indices),
                train_y=subset_labels(labels, train_indices),
                dev_x=subset(features, dev_indices),
                dev_y=subset_labels(labels, dev_indices),
                c_values=c_values,
                max_iter=args.max_iter,
            )

            train_metrics = evaluate_split(model, scaler, features, labels, train_indices)
            dev_metrics = evaluate_split(model, scaler, features, labels, dev_indices)
            eval_metrics = {
                split: evaluate_split(model, scaler, features, labels, split_index[split])
                for split in eval_splits
            }

            layer_summary: Dict[str, object] = {
                "task_name": task_name,
                "task_spec": task_spec,
                "layer_index": layer_index,
                "sample_vectors_csv": str(sample_csv),
                "train_split": args.train_split,
                "dev_split": args.dev_split,
                "eval_splits": eval_splits,
                "candidate_c_values": c_values,
                "selected_C": best_record["C"],
                "counts_by_split": {split: len(indices) for split, indices in split_index.items()},
                "counts_by_label": {
                    label: sum(1 for row in sample_rows if row["final_label"] == label)
                    for label in sorted({row["final_label"] for row in sample_rows})
                },
                "train_metrics": train_metrics,
                "dev_metrics": dev_metrics,
                "eval_metrics": eval_metrics,
            }

            layer_out_dir = task_dir / f"layer_{layer_index:02d}"
            write_json(layer_out_dir / "summary.json", layer_summary)

            summary_row: Dict[str, object] = {
                "task_name": task_name,
                "layer_index": layer_index,
                "positive_name": task_spec["positive_name"],
                "negative_name": task_spec["negative_name"],
                "selected_C": best_record["C"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "train_positive_f1": train_metrics["positive_f1"],
                "train_auroc": train_metrics["auroc"],
                "dev_accuracy": dev_metrics["accuracy"],
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_positive_f1": dev_metrics["positive_f1"],
                "dev_auroc": dev_metrics["auroc"],
            }
            for split_name, metrics in eval_metrics.items():
                summary_row[f"{split_name}_accuracy"] = metrics["accuracy"]
                summary_row[f"{split_name}_macro_f1"] = metrics["macro_f1"]
                summary_row[f"{split_name}_positive_f1"] = metrics["positive_f1"]
                summary_row[f"{split_name}_auroc"] = metrics["auroc"]
            task_rows.append(summary_row)
            aggregate_rows.append(summary_row)

        for metric_name in [
            "dev_macro_f1",
            "dev_auroc",
            "test_macro_f1",
            "test_auroc",
            "ood_education_test_macro_f1",
            "ood_education_test_auroc",
        ]:
            metric_rows = [row for row in task_rows if metric_name in row]
            if metric_rows:
                best_by_metric[metric_name] = max(
                    metric_rows,
                    key=lambda row: (float(row[metric_name]), -float(row["selected_C"])),
                )

        fieldnames = [
            "task_name",
            "layer_index",
            "positive_name",
            "negative_name",
            "selected_C",
            "train_accuracy",
            "train_macro_f1",
            "train_positive_f1",
            "train_auroc",
            "dev_accuracy",
            "dev_macro_f1",
            "dev_positive_f1",
            "dev_auroc",
            "test_accuracy",
            "test_macro_f1",
            "test_positive_f1",
            "test_auroc",
            "ood_education_test_accuracy",
            "ood_education_test_macro_f1",
            "ood_education_test_positive_f1",
            "ood_education_test_auroc",
        ]
        write_csv(task_dir / "layerwise_probe_summary.csv", task_rows, fieldnames)
        write_json(
            task_dir / "summary.json",
            {
                "task_name": task_name,
                "task_spec": task_spec,
                "export_root": str(export_root),
                "out_dir": str(task_dir),
                "train_split": args.train_split,
                "dev_split": args.dev_split,
                "eval_splits": eval_splits,
                "candidate_c_values": c_values,
                "best_by_metric": best_by_metric,
                "layer_count": len(task_rows),
                "summary_csv_path": str(task_dir / "layerwise_probe_summary.csv"),
            },
        )
        overall_summary["task_summaries"][task_name] = {
            "summary_csv_path": str(task_dir / "layerwise_probe_summary.csv"),
            "summary_json_path": str(task_dir / "summary.json"),
            "layer_count": len(task_rows),
            "best_by_metric": best_by_metric,
        }

    aggregate_fieldnames = [
        "task_name",
        "layer_index",
        "positive_name",
        "negative_name",
        "selected_C",
        "train_accuracy",
        "train_macro_f1",
        "train_positive_f1",
        "train_auroc",
        "dev_accuracy",
        "dev_macro_f1",
        "dev_positive_f1",
        "dev_auroc",
        "test_accuracy",
        "test_macro_f1",
        "test_positive_f1",
        "test_auroc",
        "ood_education_test_accuracy",
        "ood_education_test_macro_f1",
        "ood_education_test_positive_f1",
        "ood_education_test_auroc",
    ]
    write_csv(out_dir / "all_tasks_summary.csv", aggregate_rows, aggregate_fieldnames)
    overall_summary["all_tasks_summary_csv"] = str(out_dir / "all_tasks_summary.csv")
    write_json(out_dir / "summary.json", overall_summary)
    print(f"Wrote probe outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
