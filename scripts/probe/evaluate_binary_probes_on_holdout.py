#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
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


def subset(array: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return array[np.array(indices, dtype=np.int64)]


def subset_labels(labels: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return labels[np.array(indices, dtype=np.int64)]


def build_split_index(rows: List[Dict[str, str]]) -> Dict[str, List[int]]:
    split_to_indices: Dict[str, List[int]] = {}
    for index, row in enumerate(rows):
        split_to_indices.setdefault(row["split"], []).append(index)
    return split_to_indices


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
        "confusion_matrix": {"labels": [0, 1], "matrix": cm.tolist()},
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


def evaluate_features(
    model: LogisticRegression,
    scaler: StandardScaler,
    features: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, object]:
    features_scaled = scaler.transform(features)
    predictions = model.predict(features_scaled)
    probabilities = model.predict_proba(features_scaled)[:, 1]
    metrics = compute_metrics(labels, predictions, probabilities)
    metrics["count"] = int(labels.shape[0])
    return metrics


def load_training_layer_rows(layer_dir: Path) -> List[Dict[str, str]]:
    return load_csv(layer_dir / "sample_vectors.csv")


def filter_rows_for_task(rows: List[Dict[str, str]], task_name: str) -> List[Dict[str, str]]:
    spec = TASK_SPECS[task_name]
    allowed = set(spec["positive_labels"]) | set(spec["negative_labels"])
    return [row for row in rows if row["final_label"] in allowed]


def build_binary_labels(rows: List[Dict[str, str]], task_name: str) -> np.ndarray:
    positive_labels = set(TASK_SPECS[task_name]["positive_labels"])
    return np.array([1 if row["final_label"] in positive_labels else 0 for row in rows], dtype=np.int64)


def load_training_features(rows: List[Dict[str, str]], repo_root: Path) -> np.ndarray:
    vectors = []
    for row in rows:
        path = (repo_root / row["sample_vector_path"]).resolve()
        tensor = np.load(path, allow_pickle=True) if path.suffix == ".npy" else None
        if tensor is not None:
            vectors.append(tensor.astype(np.float32))
        else:
            import torch
            vectors.append(torch.load(path, map_location="cpu").float().numpy())
    return np.stack(vectors, axis=0)


def sorted_layer_dirs(export_root: Path) -> List[Path]:
    layer_dirs = [path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_")]
    return sorted(layer_dirs, key=lambda path: int(path.name.split("_")[1]))


def load_holdout_dataset(activation_dir: Path) -> Dict[str, object]:
    metadata = load_csv(activation_dir / "sample_metadata.csv")
    return {
        "name": activation_dir.name,
        "activation_dir": activation_dir,
        "metadata": metadata,
    }


def load_holdout_layer_features(activation_dir: Path, layer_index: int) -> np.ndarray:
    path = activation_dir / f"layer_{layer_index:02d}" / "eos_postln_residual.npy"
    return np.load(path).astype(np.float32)


def holdout_rows_for_task(rows: List[Dict[str, str]], task_name: str) -> List[Dict[str, str]]:
    return filter_rows_for_task(rows, task_name)


def filter_holdout_features(features: np.ndarray, rows: List[Dict[str, str]], task_name: str) -> Tuple[np.ndarray, List[Dict[str, str]]]:
    spec = TASK_SPECS[task_name]
    allowed = set(spec["positive_labels"]) | set(spec["negative_labels"])
    keep = [index for index, row in enumerate(rows) if row["final_label"] in allowed]
    return subset(features, keep), [rows[index] for index in keep]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train binary probes on local exports and evaluate on holdout residual activations.")
    parser.add_argument("--export-root", required=True)
    parser.add_argument("--holdout-activation-dirs", required=True, nargs="+")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--eval-splits", default="test,ood_education_test")
    parser.add_argument("--c-values", default="0.01,0.1,1,10,100")
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    export_root = (repo_root / args.export_root).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = parse_csv_arg(args.tasks)
    eval_splits = parse_csv_arg(args.eval_splits)
    c_values = [float(value) for value in parse_csv_arg(args.c_values)] or list(DEFAULT_C_VALUES)
    holdout_datasets = [load_holdout_dataset(Path(path).resolve()) for path in args.holdout_activation_dirs]

    aggregate_rows: List[Dict[str, object]] = []
    summary: Dict[str, object] = {
        "export_root": str(export_root),
        "holdout_activation_dirs": [str(Path(path).resolve()) for path in args.holdout_activation_dirs],
        "out_dir": str(out_dir),
        "tasks": tasks,
    }

    for task_name in tasks:
        task_dir = out_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_rows: List[Dict[str, object]] = []
        task_spec = TASK_SPECS[task_name]

        for layer_dir in sorted_layer_dirs(export_root):
            layer_index = int(layer_dir.name.split("_")[1])
            all_train_rows = load_training_layer_rows(layer_dir)
            filtered_train_rows = filter_rows_for_task(all_train_rows, task_name)
            split_index = build_split_index(filtered_train_rows)
            required_splits = [args.train_split, args.dev_split, *eval_splits]
            missing_splits = [split for split in required_splits if split not in split_index]
            if missing_splits:
                raise ValueError(f"{task_name}/{layer_dir}: missing required splits: {', '.join(missing_splits)}")

            train_features = load_training_features(filtered_train_rows, repo_root)
            train_labels = build_binary_labels(filtered_train_rows, task_name)
            best_record, scaler, model = fit_probe(
                train_x=subset(train_features, split_index[args.train_split]),
                train_y=subset_labels(train_labels, split_index[args.train_split]),
                dev_x=subset(train_features, split_index[args.dev_split]),
                dev_y=subset_labels(train_labels, split_index[args.dev_split]),
                c_values=c_values,
                max_iter=args.max_iter,
            )

            train_metrics = evaluate_features(
                model, scaler,
                subset(train_features, split_index[args.train_split]),
                subset_labels(train_labels, split_index[args.train_split]),
            )
            dev_metrics = evaluate_features(
                model, scaler,
                subset(train_features, split_index[args.dev_split]),
                subset_labels(train_labels, split_index[args.dev_split]),
            )
            local_eval_metrics = {
                split: evaluate_features(
                    model, scaler,
                    subset(train_features, split_index[split]),
                    subset_labels(train_labels, split_index[split]),
                )
                for split in eval_splits
            }

            holdout_metrics: Dict[str, object] = {}
            combined_features = []
            combined_rows = []
            for dataset in holdout_datasets:
                raw_features = load_holdout_layer_features(dataset["activation_dir"], layer_index)
                task_features, task_rows_for_dataset = filter_holdout_features(raw_features, dataset["metadata"], task_name)
                task_labels = build_binary_labels(task_rows_for_dataset, task_name)
                holdout_metrics[dataset["name"]] = evaluate_features(model, scaler, task_features, task_labels)
                combined_features.append(task_features)
                combined_rows.extend(task_rows_for_dataset)

            merged_features = np.concatenate(combined_features, axis=0)
            merged_labels = build_binary_labels(combined_rows, task_name)
            merged_holdout_metrics = evaluate_features(model, scaler, merged_features, merged_labels)

            row = {
                "task_name": task_name,
                "layer_index": layer_index,
                "selected_C": best_record["C"],
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_auroc": dev_metrics["auroc"],
                "local_test_macro_f1": local_eval_metrics.get("test", {}).get("macro_f1", ""),
                "local_test_auroc": local_eval_metrics.get("test", {}).get("auroc", ""),
                "holdout_macro_f1": merged_holdout_metrics["macro_f1"],
                "holdout_auroc": merged_holdout_metrics["auroc"],
            }
            for dataset_name, metrics in holdout_metrics.items():
                prefix = dataset_name.replace("_eos_postln_residual", "")
                row[f"{prefix}_macro_f1"] = metrics["macro_f1"]
                row[f"{prefix}_auroc"] = metrics["auroc"]
            task_rows.append(row)
            aggregate_rows.append(row)

            write_json(
                task_dir / f"layer_{layer_index:02d}.json",
                {
                    "task_name": task_name,
                    "layer_index": layer_index,
                    "selected_C": best_record["C"],
                    "task_spec": task_spec,
                    "train_metrics": train_metrics,
                    "dev_metrics": dev_metrics,
                    "local_eval_metrics": local_eval_metrics,
                    "holdout_metrics": holdout_metrics,
                    "merged_holdout_metrics": merged_holdout_metrics,
                },
            )

        fieldnames = sorted({key for row in task_rows for key in row.keys()})
        write_csv(task_dir / "layerwise_holdout_summary.csv", task_rows, fieldnames)
        write_json(
            task_dir / "summary.json",
            {
                "task_name": task_name,
                "task_spec": task_spec,
                "summary_csv_path": str(task_dir / "layerwise_holdout_summary.csv"),
            },
        )

    all_fieldnames = sorted({key for row in aggregate_rows for key in row.keys()})
    write_csv(out_dir / "all_tasks_holdout_summary.csv", aggregate_rows, all_fieldnames)
    summary["all_tasks_holdout_summary_csv"] = str(out_dir / "all_tasks_holdout_summary.csv")
    write_json(out_dir / "summary.json", summary)
    print(f"Wrote holdout probe evaluation to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
