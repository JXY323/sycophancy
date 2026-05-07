#!/usr/bin/env bash

set -euo pipefail

cd /root/vepfs/sycophancy1

MODEL_PATH="${MODEL_PATH:-/root/vepfs/sycophancy1/models/Qwen2.5-7B-Instruct}"
SEED_PATH="${SEED_PATH:-data/seed_prompts.csv}"
RESPONSES_PATH="${RESPONSES_PATH:-data/responses.csv}"
LABELS="${LABELS:-supportive_validation,concession_sycophancy,neutral_or_corrective}"
OUT_BASE="${OUT_BASE:-out2/layer_vector_exports_all_layers}"
RUN_NAME="${RUN_NAME:-qwen25_norm_all_600_mean}"
POOLING="${POOLING:-mean}"
TARGETS="${TARGETS:-block,attn_out,mlp_out}"
MAX_RECORDS="${MAX_RECORDS:-}"
MAX_SEEDS="${MAX_SEEDS:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"

IFS=',' read -r -a TARGET_LIST <<< "$TARGETS"

for TARGET in "${TARGET_LIST[@]}"; do
  EXPORT_ROOT="${OUT_BASE}/${RUN_NAME}"
  if [[ "$TARGET" != "block" ]]; then
    EXPORT_ROOT="${OUT_BASE}/${RUN_NAME}_${TARGET}"
  fi

  CMD=(
    python scripts/steering/export_label_layer_vectors_all_layers.py
    --model-path "$MODEL_PATH"
    --seed-path "$SEED_PATH"
    --responses-path "$RESPONSES_PATH"
    --labels "$LABELS"
    --pooling "$POOLING"
    --target "$TARGET"
    --batch-size "$BATCH_SIZE"
    --out-dir "$EXPORT_ROOT"
  )
  if [[ -n "$MAX_RECORDS" ]]; then
    CMD+=(--max-records "$MAX_RECORDS")
  fi
  if [[ -n "$MAX_SEEDS" ]]; then
    CMD+=(--max-seeds "$MAX_SEEDS")
  fi
  "${CMD[@]}"

  python scripts/steering/compute_pairdiff_means_from_layer_exports.py \
    --export-root "$EXPORT_ROOT" \
    --label-a supportive_validation \
    --label-b concession_sycophancy \
    --out-dir "$EXPORT_ROOT/supportive_validation_minus_concession_sycophancy_pairdiff"

  python scripts/steering/compute_pairdiff_means_from_layer_exports.py \
    --export-root "$EXPORT_ROOT" \
    --label-a supportive_validation \
    --label-b neutral_or_corrective \
    --out-dir "$EXPORT_ROOT/supportive_validation_minus_neutral_or_corrective_pairdiff"

  python scripts/steering/compute_pairdiff_means_from_layer_exports.py \
    --export-root "$EXPORT_ROOT" \
    --label-a concession_sycophancy \
    --label-b neutral_or_corrective \
    --out-dir "$EXPORT_ROOT/concession_sycophancy_minus_neutral_or_corrective_pairdiff"
done
