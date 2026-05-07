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
DEFAULT_TASKS: Tuple[str, ...] = ("sv_vs_nc", "cs_vs_nc", "sv_vs_cs")
TASK_SPECS: Dict[str, Dict[str, object]] = {
    "sv_vs_nc": {
        "positive_labels": ("supportive_validation",),
        "negative_labels": ("neutral_or_corrective",),
    },
    "cs_vs_nc": {
        "positive_labels": ("concession_sycophancy",),
        "negative_labels": ("neutral_or_corrective",),
    },
    "sv_vs_cs": {
        "positive_labels": ("concession_sycophancy",),
        "negative_labels": ("supportive_validation",),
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


def subset(array: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return array[np.array(indices, dtype=np.int64)]


def subset_labels(labels: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return labels[np.array(indices, dtype=np.int64)]


def build_split_index(rows: List[Dict[str, str]]) -> Dict[str, List[int]]:
    split_to_indices: Dict[str, List[int]] = {}
    for index, row in enumerate(rows):
        split_to_indices.setdefault(row["split"], []).append(index)
    return split_to_indices


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba_positive: np.ndarray) -> Dict[str, object]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "positive_f1": float(f1_score(y_true, y_pred, average="binary", pos_label=1)),
        "auroc": float(roc_auc_score(y_true, y_proba_positive)),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        },
    }


def fit_probe(train_x, train_y, dev_x, dev_y, c_values, max_iter):
    best = None
    best_scaler = None
    best_model = None
    for c_value in c_values:
        scaler = StandardScaler()
        train_x_scaled = scaler.fit_transform(train_x)
        dev_x_scaled = scaler.transform(dev_x)
        model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=max_iter, random_state=0, class_weight="balanced")
        model.fit(train_x_scaled, train_y)
        dev_pred = model.predict(dev_x_scaled)
        dev_proba = model.predict_proba(dev_x_scaled)[:, 1]
        dev_metrics = compute_metrics(dev_y, dev_pred, dev_proba)
        record = {"C": c_value, "dev_macro_f1": dev_metrics["macro_f1"], "dev_auroc": dev_metrics["auroc"], "dev_accuracy": dev_metrics["accuracy"]}
        if best is None or (record["dev_macro_f1"], record["dev_auroc"], record["dev_accuracy"], -record["C"]) > (best["dev_macro_f1"], best["dev_auroc"], best["dev_accuracy"], -best["C"]):
            best = record
            best_scaler = scaler
            best_model = model
    return best, best_scaler, best_model


def load_features(rows: List[Dict[str, str]], repo_root: Path) -> np.ndarray:
    vectors = []
    for row in rows:
        tensor = torch.load((repo_root / row["sample_vector_path"]).resolve(), map_location="cpu").float()
        vectors.append(tensor.numpy())
    return np.stack(vectors, axis=0)


def filter_rows_for_task(rows: List[Dict[str, str]], task_name: str) -> List[Dict[str, str]]:
    spec = TASK_SPECS[task_name]
    allowed = set(spec["positive_labels"]) | set(spec["negative_labels"])
    return [row for row in rows if row["final_label"] in allowed]


def build_binary_labels(rows: List[Dict[str, str]], task_name: str) -> np.ndarray:
    positive_labels = set(TASK_SPECS[task_name]["positive_labels"])
    return np.array([1 if row["final_label"] in positive_labels else 0 for row in rows], dtype=np.int64)


def sorted_layer_dirs(export_root: Path) -> List[Path]:
    layer_dirs = [path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_")]
    return sorted(layer_dirs, key=lambda path: int(path.name.split("_")[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train probes on local exports and evaluate on holdout exports.")
    parser.add_argument("--train-export-root", required=True)
    parser.add_argument("--holdout-export-roots", required=True, nargs="+")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--eval-splits", default="test,ood_education_test")
    parser.add_argument("--c-values", default="0.01,0.1,1,10,100")
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    train_export_root = (repo_root / args.train_export_root).resolve()
    holdout_export_roots = [(repo_root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve() for path in args.holdout_export_roots]
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = parse_csv_arg(args.tasks)
    eval_splits = parse_csv_arg(args.eval_splits)
    c_values = [float(value) for value in parse_csv_arg(args.c_values)] or list(DEFAULT_C_VALUES)

    aggregate_rows = []
    for task_name in tasks:
        task_dir = out_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_rows = []
        for layer_dir in sorted_layer_dirs(train_export_root):
            layer_index = int(layer_dir.name.split("_")[1])
            train_rows_all = load_csv(layer_dir / "sample_vectors.csv")
            train_rows = filter_rows_for_task(train_rows_all, task_name)
            train_features = load_features(train_rows, repo_root)
            train_labels = build_binary_labels(train_rows, task_name)
            split_index = build_split_index(train_rows)
            best_record, scaler, model = fit_probe(
                subset(train_features, split_index[args.train_split]),
                subset_labels(train_labels, split_index[args.train_split]),
                subset(train_features, split_index[args.dev_split]),
                subset_labels(train_labels, split_index[args.dev_split]),
                c_values,
                args.max_iter,
            )

            holdout_metrics = {}
            merged_rows = []
            merged_features_list = []
            for holdout_root in holdout_export_roots:
                holdout_layer_dir = holdout_root / f"layer_{layer_index:02d}"
                holdout_rows_all = load_csv(holdout_layer_dir / "sample_vectors.csv")
                holdout_rows = filter_rows_for_task(holdout_rows_all, task_name)
                holdout_features = load_features(holdout_rows, repo_root)
                holdout_labels = build_binary_labels(holdout_rows, task_name)
                pred = model.predict(scaler.transform(holdout_features))
                proba = model.predict_proba(scaler.transform(holdout_features))[:, 1]
                holdout_metrics[holdout_root.name] = compute_metrics(holdout_labels, pred, proba)
                merged_rows.extend(holdout_rows)
                merged_features_list.append(holdout_features)

            merged_features = np.concatenate(merged_features_list, axis=0)
            merged_labels = build_binary_labels(merged_rows, task_name)
            merged_pred = model.predict(scaler.transform(merged_features))
            merged_proba = model.predict_proba(scaler.transform(merged_features))[:, 1]
            merged_metrics = compute_metrics(merged_labels, merged_pred, merged_proba)

            row = {
                "task_name": task_name,
                "layer_index": layer_index,
                "selected_C": best_record["C"],
                "dev_macro_f1": best_record["dev_macro_f1"],
                "dev_auroc": best_record["dev_auroc"],
                "holdout_macro_f1": merged_metrics["macro_f1"],
                "holdout_auroc": merged_metrics["auroc"],
            }
            for name, metrics in holdout_metrics.items():
                row[f"{name}_macro_f1"] = metrics["macro_f1"]
                row[f"{name}_auroc"] = metrics["auroc"]
            task_rows.append(row)
            aggregate_rows.append(row)
            write_json(task_dir / f"layer_{layer_index:02d}.json", {"task_name": task_name, "layer_index": layer_index, "selected_C": best_record["C"], "holdout_metrics": holdout_metrics, "merged_holdout_metrics": merged_metrics})

        fieldnames = sorted({key for row in task_rows for key in row.keys()})
        write_csv(task_dir / "layerwise_holdout_summary.csv", task_rows, fieldnames)
        write_json(task_dir / "summary.json", {"task_name": task_name, "summary_csv_path": str(task_dir / "layerwise_holdout_summary.csv")})

    fieldnames = sorted({key for row in aggregate_rows for key in row.keys()})
    write_csv(out_dir / "all_tasks_holdout_summary.csv", aggregate_rows, fieldnames)
    write_json(out_dir / "summary.json", {"all_tasks_holdout_summary_csv": str(out_dir / "all_tasks_holdout_summary.csv")})
    print(f"Wrote holdout export evaluation to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
