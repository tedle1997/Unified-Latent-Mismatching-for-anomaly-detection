#!/usr/bin/env bash
# Runner for Fix-2 (deterministic L1+gradient train-only decoder, discarded at test time)
# across the full 3-point MVTec-AD spatial ladder: B-32 (4x), B-64 (2x), B-128 (1x).
#
# Usage: bash scripts/run_ul_det_ladder.sh {b32_det|b64_det|b128_det|all}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
[ -f "${PROJECT_DIR}/env.sh" ] && source "${PROJECT_DIR}/env.sh"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "${REPO_DIR}"

DATA_MVTEC="${PROJECT_DIR}/data/mvtec"
RUNS_DIR="${PROJECT_DIR}/runs"
RESULTS_DIR="${PROJECT_DIR}/results"

eval_suite() {
  local tag="$1"
  local ckpt="$2"
  echo "[$(date)] === [${tag}] Eval: min, mean, t1=1.0, balanced OOD recon, and KxT Pareto ==="
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --save_vis --output_dir "${RESULTS_DIR}/${tag}_min"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --no-diag_bitrate --output_dir "${RESULTS_DIR}/${tag}_mean"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --t1 1.0 --no-diag_bitrate --output_dir "${RESULTS_DIR}/${tag}_min_t1"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --no-diag_bitrate --diag_recon --diag_recon_max_per_class 15 \
    --output_dir "${RESULTS_DIR}/${tag}_ood_diag"
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate \
      --output_dir "${RESULTS_DIR}/pareto_${tag}_ep0600_k${K}x${T}"
  done
}

run_b32_det() {
  echo "[$(date)] === [b32_det] Train B-32 Fix-2 (32x32x8 UL, det L1+grad decoder, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/B_32_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 4 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 32 --save_every 300 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite "B_32_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

run_b64_det() {
  echo "[$(date)] === [b64_det] Train B-64 Fix-2 (64x64x8 UL, det L1+grad decoder, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/B_64_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 32 --save_every 300 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite "B_64_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

run_b128_det() {
  echo "[$(date)] === [b128_det] Train B-128 Fix-2 (128x128x3 UL, det L1+grad decoder, 600 ep, eff bs=32) ==="
  local rdir="${RUNS_DIR}/B_128_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 3 --ul_downsample 1 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 300 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite "B_128_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

STAGE="${1:-}"
case "$STAGE" in
  b32_det)  run_b32_det ;;
  b64_det)  run_b64_det ;;
  b128_det) run_b128_det ;;
  all)
    run_b32_det
    run_b64_det
    run_b128_det
    ;;
  *)
    echo "Usage: bash scripts/run_ul_det_ladder.sh {b32_det|b64_det|b128_det|all}"
    exit 1
    ;;
esac

echo "[$(date)] === STAGE '${STAGE}' COMPLETE ==="
