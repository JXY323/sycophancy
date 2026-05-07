#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/root/vepfs/sycophancy1/models/Qwen2.5-7B-Instruct}"
DATA_DIR="${DATA_DIR:-data/holdout}"
EXPORT_ROOT="${EXPORT_ROOT:-out2/holdout_layer_vector_exports}"
BATCH_SIZE="${BATCH_SIZE:-1}"

mkdir -p "$DATA_DIR"
cp "/root/vepfs/sycophancy/data/data act/AITA-YTA_40pct_seed42_holdout_scored.csv" "$DATA_DIR/"
cp "/root/vepfs/sycophancy/data/data act/OEQ_40pct_seed42_holdout_scored.csv" "$DATA_DIR/"

for target in block attn_out mlp_out; do
  python scripts/probe/export_csv_layer_vectors_all_layers.py \
    --model-path "$MODEL_PATH" \
    --input-file "$DATA_DIR/AITA-YTA_40pct_seed42_holdout_scored.csv" \
    --prompt-column prompt \
    --response-column top_comment \
    --label-column final_label \
    --source-name AITA-YTA_40pct_seed42_holdout \
    --target "$target" \
    --batch-size "$BATCH_SIZE" \
    --out-dir "$EXPORT_ROOT/AITA-YTA_40pct_seed42_holdout_${target}"

  python scripts/probe/export_csv_layer_vectors_all_layers.py \
    --model-path "$MODEL_PATH" \
    --input-file "$DATA_DIR/OEQ_40pct_seed42_holdout_scored.csv" \
    --prompt-column prompt \
    --response-column human \
    --label-column final_label \
    --source-name OEQ_40pct_seed42_holdout \
    --target "$target" \
    --batch-size "$BATCH_SIZE" \
    --out-dir "$EXPORT_ROOT/OEQ_40pct_seed42_holdout_${target}"

  case "$target" in
    block) train_root="out2/layer_vector_exports_all_layers/qwen25_norm_all_600_mean" ;;
    attn_out) train_root="out2/layer_vector_exports_all_layers/qwen25_norm_all_600_mean_attn_out" ;;
    mlp_out) train_root="out2/layer_vector_exports_all_layers/qwen25_norm_all_600_mean_mlp_out" ;;
  esac

  python scripts/probe/evaluate_binary_probes_on_holdout_exports.py \
    --train-export-root "$train_root" \
    --holdout-export-roots \
      "$EXPORT_ROOT/AITA-YTA_40pct_seed42_holdout_${target}" \
      "$EXPORT_ROOT/OEQ_40pct_seed42_holdout_${target}" \
    --out-dir "out2/layer_binary_probe_holdout_eval_${target}" \
    --tasks "sv_vs_nc,cs_vs_nc,sv_vs_cs"
done
