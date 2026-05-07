#!/usr/bin/env bash
set -euo pipefail

ROOTS=(
  "qwen25_norm_all_600_mean"
  "qwen25_norm_all_600_mean_attn_out"
  "qwen25_norm_all_600_mean_mlp_out"
)

for name in "${ROOTS[@]}"; do
  python scripts/probe/run_layerwise_binary_probes.py \
    --export-root "out2/layer_vector_exports_all_layers/${name}" \
    --out-dir "out2/layer_binary_probe_${name}" \
    --tasks "sv_vs_nc,cs_vs_nc,sv_vs_cs"
done
