#!/usr/bin/env bash
# Standalone runner for the 128x128x3 full-resolution UL diagnostic (B_128_ul_s008).
set -euo pipefail

PROJECT_DIR="/srv/linuxdata/Ted/Projects/08-unified-latents-flow-mismatching"
mkdir -p "${PROJECT_DIR}/runs/B_128_ul_s008"
export PYTHONUNBUFFERED=1
cd "${PROJECT_DIR}/Flow-Mismatching"

echo "[$(date)] === [1/2] Training B-128 (128x128x3 UL, sigma0=0.08) ==="
bash scripts/run_phase2.sh train_b_128 2>&1 | tee -a "${PROJECT_DIR}/runs/B_128_ul_s008/train.log"

echo "[$(date)] === [2/2] Evaluating B-128 (128x128x3 UL, sigma0=0.08) ==="
bash scripts/run_phase2.sh eval_b_128 2>&1 | tee -a "${PROJECT_DIR}/runs/B_128_ul_s008/eval.log"

echo "[$(date)] === B-128 DIAGNOSTIC COMPLETE ==="
