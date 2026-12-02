#!/usr/bin/env bash
# Runner for MVTec-LOCO comparison: Pixel baseline (A0), Frozen SD-VAE (A1, already trained) Pareto
# + Fix-2 UL B-64 (2x) and B-128 (1x) training & full evaluation suite.
#
# Usage: bash scripts/run_loco_ul_det.sh {a0_pixel|a1_pareto|b64_det|b128_det|all}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
[ -f "${PROJECT_DIR}/env.sh" ] && source "${PROJECT_DIR}/env.sh"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "${REPO_DIR}"

DATA_LOCO="${PROJECT_DIR}/data/mvtec_loco"
RUNS_DIR="${PROJECT_DIR}/runs"
RESULTS_DIR="${PROJECT_DIR}/results"

eval_suite_ul() {
  local tag="$1"
  local ckpt="$2"
  echo "[$(date)] === [${tag}] Eval: min, mean, min_t1, mean_t1, OOD recon, and KxT Pareto ==="
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation min --save_vis --output_dir "${RESULTS_DIR}/${tag}_min"
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation mean --no-diag_bitrate --output_dir "${RESULTS_DIR}/${tag}_mean"
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation min --t1 1.0 --no-diag_bitrate --output_dir "${RESULTS_DIR}/${tag}_min_t1"
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation mean --t1 1.0 --no-diag_bitrate --output_dir "${RESULTS_DIR}/${tag}_mean_t1"
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --no-diag_bitrate --diag_recon --diag_recon_max_per_class 15 \
    --output_dir "${RESULTS_DIR}/${tag}_ood_diag"
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate \
      --output_dir "${RESULTS_DIR}/pareto_${tag}_ep0600_k${K}x${T}"
  done
}

run_a0_pixel() {
  echo "[$(date)] === [a0_pixel] Train LOCO A0 pixel baseline (128x128x3, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/LOCO_A0_pixel_uni"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec_loco --space pixel --data_root "$DATA_LOCO" \
    --no-class_cond --cache_images --epochs 600 --batch_size 32 --save_every 100 --num_samples 16 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"

  local ckpt="${rdir}/ckpt_epoch0600.pt"
  echo "[$(date)] === [LOCO_A0_pixel_uni] Eval: min, mean, and KxT Pareto ==="
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation min --num_workers 0 --save_vis --output_dir "${RESULTS_DIR}/LOCO_A0_pixel_uni_ep0600_min"
  python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
    --aggregation mean --num_workers 0 --output_dir "${RESULTS_DIR}/LOCO_A0_pixel_uni_ep0600_mean"
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --num_workers 0 \
      --output_dir "${RESULTS_DIR}/pareto_LOCO_A0_pixel_ep0600_k${K}x${T}"
  done
}

run_a1_pareto() {
  echo "[$(date)] === [a1_pareto] End-to-end latency & KxT Pareto for existing LOCO_A1_vae_uni (ep0600) ==="
  local ckpt="${RUNS_DIR}/LOCO_A1_vae_uni/ckpt_epoch0600.pt"
  if [ ! -f "$ckpt" ]; then
    echo "ERROR: Missing $ckpt"
    exit 1
  fi
  for kt in "1 1" "2 3" "4 5" "10 10"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec_loco --data_root "$DATA_LOCO" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate \
      --output_dir "${RESULTS_DIR}/pareto_LOCO_A1_vae_ep0600_k${K}x${T}"
  done
}

run_b64_det() {
  echo "[$(date)] === [b64_det] Train LOCO B-64 Fix-2 (64x64x8 UL, det L1+grad decoder, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/LOCO_B_64_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec_loco --space ul --data_root "$DATA_LOCO" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 32 --save_every 300 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite_ul "LOCO_B_64_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

run_b128_det() {
  echo "[$(date)] === [b128_det] Train LOCO B-128 Fix-2 (128x128x3 UL, det L1+grad decoder, 600 ep, eff bs=32) ==="
  local rdir="${RUNS_DIR}/LOCO_B_128_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec_loco --space ul --data_root "$DATA_LOCO" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 3 --ul_downsample 1 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 300 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite_ul "LOCO_B_128_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

STAGE="${1:-}"
case "$STAGE" in
  a0_pixel)  run_a0_pixel ;;
  a1_pareto) run_a1_pareto ;;
  b64_det)   run_b64_det ;;
  b128_det)  run_b128_det ;;
  all)
    run_a0_pixel
    run_a1_pareto
    run_b64_det
    run_b128_det
    ;;
  *)
    echo "Usage: bash scripts/run_loco_ul_det.sh {a0_pixel|a1_pareto|b64_det|b128_det|all}"
    exit 1
    ;;
esac

echo "[$(date)] === LOCO STAGE '${STAGE}' COMPLETE ==="
