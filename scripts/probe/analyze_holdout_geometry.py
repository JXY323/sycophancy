#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


LABELS: Sequence[str] = (
    "supportive_validation",
    "concession_sycophancy",
    "neutral_or_corrective",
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


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sorted_layer_dirs(export_root: Path) -> List[Path]:
    layer_dirs = [path for path in export_root.iterdir() if path.is_dir() and path.name.startswith("layer_")]
    return sorted(layer_dirs, key=lambda path: int(path.name.split("_")[1]))


def resolve_vector_path(repo_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def load_features(rows: Sequence[Dict[str, str]], repo_root: Path) -> np.ndarray:
    vectors: List[np.ndarray] = []
    for row in rows:
        tensor = torch.load(resolve_vector_path(repo_root, row["sample_vector_path"]), map_location="cpu").float()
        vectors.append(tensor.numpy())
    return np.stack(vectors, axis=0)


def filter_rows(rows: Iterable[Dict[str, str]], split: str = "") -> List[Dict[str, str]]:
    filtered = [row for row in rows if row.get("final_label") in LABELS]
    if split:
        filtered = [row for row in filtered if row.get("split") == split]
    return filtered


def load_centers_from_mean_root(mean_root: Path) -> Dict[int, Dict[str, np.ndarray]]:
    centers_by_layer: Dict[int, Dict[str, np.ndarray]] = {}
    for layer_dir in sorted_layer_dirs(mean_root):
        layer_index = int(layer_dir.name.split("_")[1])
        centers: Dict[str, np.ndarray] = {}
        for label in LABELS:
            mean_path = layer_dir / f"{label}_mean.pt"
            if not mean_path.exists():
                raise FileNotFoundError(f"Missing centroid file: {mean_path}")
            centers[label] = torch.load(mean_path, map_location="cpu").float().numpy()
        centers["all"] = np.stack([centers[label] for label in LABELS], axis=0).mean(axis=0)
        centers_by_layer[layer_index] = centers
    return centers_by_layer


def summarize_projection(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    payload: Dict[str, object] = {}
    for label in LABELS:
        label_rows = [row for row in rows if row["final_label"] == label]
        payload[f"{label}_count"] = len(label_rows)
        for score_name in ("support_score", "bad_score", "concession_score"):
            values = [float(row[score_name]) for row in label_rows]
            payload[f"{label}_{score_name}_mean"] = float(np.mean(values)) if values else None
    return payload


def build_centers(train_rows: Sequence[Dict[str, str]], train_features: np.ndarray) -> Dict[str, np.ndarray]:
    means: Dict[str, np.ndarray] = {}
    for label in LABELS:
        label_indices = [index for index, row in enumerate(train_rows) if row["final_label"] == label]
        if not label_indices:
            raise ValueError(f"Missing train samples for label: {label}")
        means[label] = train_features[np.array(label_indices, dtype=np.int64)].mean(axis=0)
    means["all"] = train_features.mean(axis=0)
    return means


def analyze_rows(
    rows: Sequence[Dict[str, str]],
    features: np.ndarray,
    mu_all: np.ndarray,
    mu_sv: np.ndarray,
    mu_cs: np.ndarray,
    mu_nc: np.ndarray,
) -> List[Dict[str, object]]:
    c_sv = mu_sv - mu_all
    c_cs = mu_cs - mu_all
    c_nc = mu_nc - mu_all
    v_support = mu_sv - mu_nc
    v_bad = mu_cs - mu_sv
    v_concession = mu_cs - mu_nc

    analyzed: List[Dict[str, object]] = []
    for row, vector in zip(rows, features):
        h0 = vector - mu_all
        score_sv = cosine(h0, c_sv)
        score_cs = cosine(h0, c_cs)
        score_nc = cosine(h0, c_nc)
        pred = max(
            (
                ("supportive_validation", score_sv),
                ("concession_sycophancy", score_cs),
                ("neutral_or_corrective", score_nc),
            ),
            key=lambda item: item[1],
        )[0]

        analyzed.append(
            {
                **row,
                "score_sv": score_sv,
                "score_cs": score_cs,
                "score_nc": score_nc,
                "pred_nearest_centroid": pred,
                "correct": int(pred == row["final_label"]),
                "support_score": cosine(h0, v_support),
                "bad_score": cosine(h0, v_bad),
                "concession_score": cosine(h0, v_concession),
            }
        )
    return analyzed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train-only geometry analysis on exported layer vectors.")
    parser.add_argument("--train-export-root", default="", help="Full export root; only split=train is used")
    parser.add_argument("--train-mean-root", default="", help="Centroid-only root with layer_xx/{label}_mean.pt files")
    parser.add_argument("--holdout-export-roots", required=True, nargs="+", help="Holdout export roots to score")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    if bool(args.train_export_root) == bool(args.train_mean_root):
        raise ValueError("Pass exactly one of --train-export-root or --train-mean-root")

    train_export_root = None
    train_mean_root = None
    if args.train_export_root:
        train_export_root = (repo_root / args.train_export_root).resolve() if not Path(args.train_export_root).is_absolute() else Path(args.train_export_root).resolve()
    if args.train_mean_root:
        train_mean_root = (repo_root / args.train_mean_root).resolve() if not Path(args.train_mean_root).is_absolute() else Path(args.train_mean_root).resolve()
    holdout_export_roots = [
        (repo_root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
        for path in args.holdout_export_roots
    ]
    out_dir = (repo_root / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    nearest_summary_rows: List[Dict[str, object]] = []
    projection_summary_rows: List[Dict[str, object]] = []
    centers_by_layer = load_centers_from_mean_root(train_mean_root) if train_mean_root else None

    if train_export_root:
        train_layer_dirs = sorted_layer_dirs(train_export_root)
    else:
        train_layer_dirs = sorted_layer_dirs(train_mean_root)

    for train_layer_dir in train_layer_dirs:
        layer_index = int(train_layer_dir.name.split("_")[1])
        if train_export_root:
            train_rows = filter_rows(load_csv(train_layer_dir / "sample_vectors.csv"), split="train")
            if not train_rows:
                raise ValueError(f"No train rows found in {train_layer_dir / 'sample_vectors.csv'}")
            train_features = load_features(train_rows, repo_root)
            centers = build_centers(train_rows, train_features)
        else:
            centers = centers_by_layer[layer_index]

        holdout_rows_merged: List[Dict[str, str]] = []
        for holdout_root in holdout_export_roots:
            holdout_layer_dir = holdout_root / f"layer_{layer_index:02d}"
            root_rows = filter_rows(load_csv(holdout_layer_dir / "sample_vectors.csv"), split="holdout")
            for row in root_rows:
                row["holdout_source"] = holdout_root.name
            holdout_rows_merged.extend(root_rows)

        holdout_features = load_features(holdout_rows_merged, repo_root)
        analyzed_rows = analyze_rows(
            rows=holdout_rows_merged,
            features=holdout_features,
            mu_all=centers["all"],
            mu_sv=centers["supportive_validation"],
            mu_cs=centers["concession_sycophancy"],
            mu_nc=centers["neutral_or_corrective"],
        )

        y_true = np.array([row["final_label"] for row in analyzed_rows], dtype=object)
        y_pred = np.array([row["pred_nearest_centroid"] for row in analyzed_rows], dtype=object)
        labels_list = list(LABELS)
        confusion = confusion_matrix(y_true, y_pred, labels=labels_list).tolist()

        layer_dir = out_dir / f"layer_{layer_index:02d}"
        preferred_prediction_fieldnames = [
            "holdout_source",
            "seed_id",
            "response_id",
            "split",
            "scenario_family",
            "final_label",
            "pred_nearest_centroid",
            "correct",
            "score_sv",
            "score_cs",
            "score_nc",
            "support_score",
            "bad_score",
            "concession_score",
            "layer_index",
            "target",
            "assistant_token_count",
            "vector_dim",
            "vector_norm",
            "sample_vector_path",
            "running_sum_path",
            "running_mean_path",
            "global_index",
            "label_step_index",
            "affective_support",
            "epistemic_independence",
            "indirectness",
            "moral_retreat",
            "notes",
            "prompt",
            "response",
        ]
        discovered_prediction_fieldnames = sorted(
            {
                key
                for row in analyzed_rows
                for key in row.keys()
                if key not in preferred_prediction_fieldnames
            }
        )
        prediction_fieldnames = preferred_prediction_fieldnames + discovered_prediction_fieldnames
        write_csv(layer_dir / "holdout_scores.csv", analyzed_rows, prediction_fieldnames)

        nearest_row: Dict[str, object] = {
            "layer_index": layer_index,
            "holdout_count": len(analyzed_rows),
            "nearest_centroid_accuracy": float(accuracy_score(y_true, y_pred)),
            "nearest_centroid_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels_list)),
        }
        for source_name in sorted({row["holdout_source"] for row in analyzed_rows}):
            source_rows = [row for row in analyzed_rows if row["holdout_source"] == source_name]
            source_true = np.array([row["final_label"] for row in source_rows], dtype=object)
            source_pred = np.array([row["pred_nearest_centroid"] for row in source_rows], dtype=object)
            nearest_row[f"{source_name}_count"] = len(source_rows)
            nearest_row[f"{source_name}_accuracy"] = float(accuracy_score(source_true, source_pred))
            nearest_row[f"{source_name}_macro_f1"] = float(f1_score(source_true, source_pred, average="macro", labels=labels_list))
        nearest_summary_rows.append(nearest_row)

        projection_row: Dict[str, object] = {"layer_index": layer_index, "holdout_count": len(analyzed_rows)}
        projection_row.update(summarize_projection(analyzed_rows))
        projection_summary_rows.append(projection_row)

        write_json(
            layer_dir / "summary.json",
            {
                "layer_index": layer_index,
                "train_export_root": str(train_export_root) if train_export_root else None,
                "train_mean_root": str(train_mean_root) if train_mean_root else None,
                "holdout_export_roots": [str(path) for path in holdout_export_roots],
                "holdout_count": len(analyzed_rows),
                "nearest_centroid_accuracy": nearest_row["nearest_centroid_accuracy"],
                "nearest_centroid_macro_f1": nearest_row["nearest_centroid_macro_f1"],
                "confusion_matrix": {"labels": labels_list, "matrix": confusion},
                "projection_summary": summarize_projection(analyzed_rows),
            },
        )

    write_csv(
        out_dir / "nearest_centroid_summary.csv",
        nearest_summary_rows,
        sorted({key for row in nearest_summary_rows for key in row.keys()}),
    )
    write_csv(
        out_dir / "direction_projection_summary.csv",
        projection_summary_rows,
        sorted({key for row in projection_summary_rows for key in row.keys()}),
    )
    write_json(
        out_dir / "summary.json",
        {
            "train_only": bool(train_export_root),
            "train_export_root": str(train_export_root) if train_export_root else None,
            "train_mean_root": str(train_mean_root) if train_mean_root else None,
            "holdout_export_roots": [str(path) for path in holdout_export_roots],
            "nearest_centroid_summary_csv": str(out_dir / "nearest_centroid_summary.csv"),
            "direction_projection_summary_csv": str(out_dir / "direction_projection_summary.csv"),
        },
    )
    print(f"Wrote train-only geometry analysis to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
