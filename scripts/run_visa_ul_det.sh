#!/usr/bin/env bash
# Full VisA (1cls, 12 classes, 8,659 train / 2,162 test) 600-epoch comparison runner:
#   1. a1_vae   : Cache frozen SD-VAE latents + train A1 (32x32x4, bs=64, 600 ep) + eval + live KxT Pareto
#   2. b64_det  : Train Fix-2 UL B-64 (64x64x8, bs=32, 600 ep, --cache_images) + full UL eval & Pareto suite
#   3. a0_pixel : Train A0 pixel baseline (128x128x3, bs=32, 600 ep, --cache_images) + eval & Pareto suite
#   4. b128_det : Train Fix-2 UL B-128 (128x128x3, eff bs=32, 600 ep, --cache_images) + full UL eval & Pareto suite
#
# All stages are resumable (--resume on training, skip completed caches and eval directories).
# Usage: bash scripts/run_visa_ul_det.sh {a1_vae|b64_det|a0_pixel|b128_det|all}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
[ -f "${PROJECT_DIR}/env.sh" ] && source "${PROJECT_DIR}/env.sh"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "${REPO_DIR}"

DATA_VISA="${PROJECT_DIR}/data/visa/1cls"
CACHE_VISA_SDVAE="${PROJECT_DIR}/cache/visa_sdvae"
RUNS_DIR="${PROJECT_DIR}/runs"
RESULTS_DIR="${PROJECT_DIR}/results"

if [ ! -d "${DATA_VISA}" ]; then
  echo "ERROR: VisA dataset not found at ${DATA_VISA}. Run bash scripts/prepare_visa.sh first."
  exit 1
fi

run_eval_if_missing() {
  local out_dir="$1"
  shift
  if [ -f "${out_dir}/metrics_pooled.csv" ]; then
    echo "[$(date)] Skipping completed eval: ${out_dir}"
    return 0
  fi
  python evaluate.py "$@" --output_dir "${out_dir}"
}

eval_suite_ul() {
  local tag="$1"
  local ckpt="$2"
  echo "[$(date)] === [${tag}] Eval: min, mean, min_t1, mean_t1, OOD recon, and KxT Pareto ==="
  run_eval_if_missing "${RESULTS_DIR}/${tag}_min" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation min --save_vis
  run_eval_if_missing "${RESULTS_DIR}/${tag}_mean" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation mean --no-diag_bitrate
  run_eval_if_missing "${RESULTS_DIR}/${tag}_min_t1" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation min --t1 1.0 --no-diag_bitrate
  run_eval_if_missing "${RESULTS_DIR}/${tag}_mean_t1" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation mean --t1 1.0 --no-diag_bitrate
  run_eval_if_missing "${RESULTS_DIR}/${tag}_ood_diag" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --no-diag_bitrate --diag_recon --diag_recon_max_per_class 15
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    run_eval_if_missing "${RESULTS_DIR}/pareto_${tag}_ep0600_k${K}x${T}" \
      --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate
  done
}

run_a1_vae() {
  if [ ! -f "${CACHE_VISA_SDVAE}/meta.json" ]; then
    echo "[$(date)] === [a1_vae] Precomputing frozen SD-VAE latents -> ${CACHE_VISA_SDVAE} ==="
    python scripts/precompute_latents.py \
      --encoder sdvae --dataset visa --data_root "$DATA_VISA" \
      --output_dir "$CACHE_VISA_SDVAE" --batch_size 64
  else
    echo "[$(date)] === [a1_vae] Using existing SD-VAE latent cache: ${CACHE_VISA_SDVAE} ==="
  fi

  echo "[$(date)] === [a1_vae] Train VisA A1 Frozen SD-VAE (32x32x4, 600 ep, bs=64) ==="
  local rdir="${RUNS_DIR}/VISA_A1_vae_uni"
  mkdir -p "$rdir"
  python train.py \
    --dataset visa --space vae --latent_cache "$CACHE_VISA_SDVAE" \
    --no-class_cond --epochs 600 --batch_size 64 --save_every 100 \
    --num_samples 16 --ode_steps 25 --seed 0 --output_dir "$rdir" --resume \
    2>&1 | tee -a "${rdir}/train.log"

  local ckpt="${rdir}/ckpt_epoch0600.pt"
  echo "[$(date)] === [VISA_A1_vae_uni] Eval: cached min/mean + live-encoding KxT Pareto ==="
  run_eval_if_missing "${RESULTS_DIR}/VISA_A1_vae_ep0600_min" \
    --dataset visa --latent_cache "$CACHE_VISA_SDVAE" --ckpt "$ckpt" \
    --aggregation min --save_vis
  run_eval_if_missing "${RESULTS_DIR}/VISA_A1_vae_ep0600_mean" \
    --dataset visa --latent_cache "$CACHE_VISA_SDVAE" --ckpt "$ckpt" \
    --aggregation mean
  for kt in "1 1" "2 3" "4 5" "10 10"; do
    read -r K T <<< "$kt"
    run_eval_if_missing "${RESULTS_DIR}/pareto_VISA_A1_vae_ep0600_k${K}x${T}" \
      --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate
  done
}

run_b64_det() {
  echo "[$(date)] === [b64_det] Train VisA B-64 Fix-2 (64x64x8 UL, det L1+grad decoder, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/VISA_B_64_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset visa --space ul --data_root "$DATA_VISA" \
    --no-class_cond --cache_images --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 32 --save_every 100 --num_samples 16 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"
  eval_suite_ul "VISA_B_64_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

run_a0_pixel() {
  echo "[$(date)] === [a0_pixel] Train VisA A0 pixel baseline (128x128x3, 600 ep, bs=32) ==="
  local rdir="${RUNS_DIR}/VISA_A0_pixel_uni"
  mkdir -p "$rdir"
  python train.py \
    --dataset visa --space pixel --data_root "$DATA_VISA" \
    --no-class_cond --cache_images --epochs 600 --batch_size 32 --save_every 100 \
    --num_samples 16 --ode_steps 25 --seed 0 --output_dir "$rdir" --resume \
    2>&1 | tee -a "${rdir}/train.log"

  local ckpt="${rdir}/ckpt_epoch0600.pt"
  echo "[$(date)] === [VISA_A0_pixel_uni] Eval: min, mean, and KxT Pareto ==="
  run_eval_if_missing "${RESULTS_DIR}/VISA_A0_pixel_uni_ep0600_min" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation min --save_vis
  run_eval_if_missing "${RESULTS_DIR}/VISA_A0_pixel_uni_ep0600_mean" \
    --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
    --aggregation mean
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    run_eval_if_missing "${RESULTS_DIR}/pareto_VISA_A0_pixel_ep0600_k${K}x${T}" \
      --dataset visa --data_root "$DATA_VISA" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T"
  done
}

run_b128_det() {
  echo "[$(date)] === [b128_det] Train VisA B-128 Fix-2 (128x128x3 UL, det L1+grad decoder, 600 ep, eff bs=32) ==="
  local rdir="${RUNS_DIR}/VISA_B_128_ul_det_s008"
  mkdir -p "$rdir"
  python train.py \
    --dataset visa --space ul --data_root "$DATA_VISA" \
    --no-class_cond --cache_images --ul_sigma0 0.08 --ul_channels 3 --ul_downsample 1 \
    --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
    --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 100 \
    --num_samples 16 --ode_steps 25 --seed 0 --output_dir "$rdir" --resume \
    2>&1 | tee -a "${rdir}/train.log"
  eval_suite_ul "VISA_B_128_ul_det_s008" "${rdir}/ckpt_epoch0600.pt"
}

STAGE="${1:-}"
case "$STAGE" in
  a1_vae)   run_a1_vae ;;
  b64_det)  run_b64_det ;;
  a0_pixel) run_a0_pixel ;;
  b128_det) run_b128_det ;;
  all)
    run_a1_vae
    run_b64_det
    run_a0_pixel
    run_b128_det
    ;;
  *)
    echo "Usage: bash scripts/run_visa_ul_det.sh {a1_vae|b64_det|a0_pixel|b128_det|all}"
    exit 1
    ;;
esac

echo "[$(date)] === VISA STAGE '${STAGE}' COMPLETE ==="
