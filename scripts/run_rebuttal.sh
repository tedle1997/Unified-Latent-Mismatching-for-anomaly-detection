#!/usr/bin/env bash
# Rebuttal-aligned follow-up runner (strictly from-scratch main study + optional SD-VAE appendix control).
# Intended to run AFTER the current step5_6a batch (c_lf sweep + MVTec-LOCO) finishes.
#
# Usage:
#   bash scripts/run_rebuttal.sh <stage>
#
# Core from-scratch stages:
#   b128_ood          Quick (~3 min) OOD recon PSNR/MSE diagnostic on existing B_128_ul_s008 ep0600
#   b64               Train & eval B-64 (2x downsample: 64x64x8 UL, 600 ep) + Pareto + true ELBO + OOD diag
#   a0_match600       Resume A0_pixel_uni (ep500 -> ep600 matched) + min/mean + matched KxT Pareto
#   a0_converge1500   Continue A0_pixel_uni (ep600 -> ep1500 converged) + eval ep1000 & ep1500 + Pareto
#   seeds_b64         Train & eval seeds 1 & 2 of B-64 (600 ep) for 3-seed error bars
#   seeds_b1          Train & eval seeds 1 & 2 of B1 (32x32x8, 600 ep) for 3-seed error bars
#   seeds_a0          Train & eval seeds 1 & 2 of A0 pixel (600 ep matched) for 3-seed error bars
#
# Composite stages:
#   main_core         b128_ood -> b64 -> a0_match600 -> a0_converge1500
#   main_seeds        seeds_b64 -> seeds_b1 -> seeds_a0
#   all               main_core -> main_seeds
#
# Optional appendix control (opt-in; not included in 'all'):
#   appendix_sdvae_128  Resolution-matched frozen SD-VAE on 128x128 inputs (16x16x4 latents, 600 ep)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ -z "${PROJECT_DIR:-}" ]; then
  if [ -f "${REPO_DIR}/../env.sh" ] || [ -d "${REPO_DIR}/../data" ]; then
    PROJECT_DIR="$(cd "${REPO_DIR}/.." && pwd)"
  else
    PROJECT_DIR="${REPO_DIR}"
  fi
fi
[ -f "${PROJECT_DIR}/env.sh" ] && source "${PROJECT_DIR}/env.sh"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "${REPO_DIR}"

DATA_MVTEC="${PROJECT_DIR}/data/mvtec"
RUNS_DIR="${PROJECT_DIR}/runs"
RESULTS_DIR="${PROJECT_DIR}/results"
CACHE_SDVAE_128="${PROJECT_DIR}/cache/mvtec_sdvae_128"

run_b128_ood() {
  echo "[$(date)] === [b128_ood] OOD recon PSNR/MSE diagnostic on B_128_ul_s008 (ep0600) ==="
  python evaluate.py \
    --dataset mvtec --data_root "$DATA_MVTEC" \
    --ckpt "${RUNS_DIR}/B_128_ul_s008/ckpt_epoch0600.pt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --no-diag_bitrate --diag_recon --diag_recon_steps 20 --diag_recon_max_per_class 10 \
    --output_dir "${RESULTS_DIR}/B_128_ul_s008_ep0600_ood_diag"
}

run_b64() {
  echo "[$(date)] === [b64] Train B-64 (2x downsample: 64x64x8 UL, sigma0=0.08, c_lf=2.5, 600 ep, eff batch=32) ==="
  mkdir -p "${RUNS_DIR}/B_64_ul_s008"
  python train.py \
    --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
    --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
    --ul_enc_channels 64 --ul_dec_channels 32 --ul_decoder_bias 4.0 --ul_loss_factor 2.5 --ul_prior_warmup_epochs 5 \
    --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 300 --num_samples 8 --ode_steps 25 \
    --seed 0 --output_dir "${RUNS_DIR}/B_64_ul_s008" --resume 2>&1 | tee -a "${RUNS_DIR}/B_64_ul_s008/train.log"

  local ckpt="${RUNS_DIR}/B_64_ul_s008/ckpt_epoch0600.pt"
  echo "[$(date)] === [b64] Eval B-64: min, mean, t1=1.0, true ELBO, OOD recon, and KxT Pareto ==="
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --save_vis --output_dir "${RESULTS_DIR}/B_64_ul_s008_min"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --no-diag_bitrate --output_dir "${RESULTS_DIR}/B_64_ul_s008_mean"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --t1 1.0 --no-diag_bitrate --output_dir "${RESULTS_DIR}/B_64_ul_s008_min_t1"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --time_weight elbo --time_grid midpoint --num_paths 10 --num_steps 20 \
    --no-diag_bitrate --output_dir "${RESULTS_DIR}/B_64_ul_s008_true_elbo"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --no-diag_bitrate --diag_recon --diag_recon_steps 20 --diag_recon_max_per_class 10 \
    --output_dir "${RESULTS_DIR}/B_64_ul_s008_ood_diag"

  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" --no-diag_bitrate \
      --output_dir "${RESULTS_DIR}/pareto_B64_ul_ep0600_k${K}x${T}"
  done
}

run_a0_match600() {
  echo "[$(date)] === [a0_match600] Resume A0_pixel_uni (ep500 -> ep600 matched to UL runs) ==="
  mkdir -p "${RUNS_DIR}/A0_pixel_uni"
  python train.py \
    --dataset mvtec --space pixel --data_root "$DATA_MVTEC" \
    --no-class_cond --epochs 600 --batch_size 32 --save_every 100 --num_samples 16 \
    --seed 0 --output_dir "${RUNS_DIR}/A0_pixel_uni" --resume 2>&1 | tee -a "${RUNS_DIR}/A0_pixel_uni/train.log"

  local ckpt="${RUNS_DIR}/A0_pixel_uni/ckpt_epoch0600.pt"
  echo "[$(date)] === [a0_match600] Eval A0 ep0600: min, mean, and matched KxT Pareto ==="
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --save_vis --output_dir "${RESULTS_DIR}/A0_pixel_uni_ep0600_min"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --output_dir "${RESULTS_DIR}/A0_pixel_uni_ep0600_mean"
  for kt in "1 1" "2 3" "4 5"; do
    read -r K T <<< "$kt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --num_paths "$K" --num_steps "$T" \
      --output_dir "${RESULTS_DIR}/pareto_A0_pixel_ep0600_k${K}x${T}"
  done
}

run_a0_converge1500() {
  echo "[$(date)] === [a0_converge1500] Continue A0_pixel_uni (-> ep1500, saving ep1000 & ep1500) ==="
  mkdir -p "${RUNS_DIR}/A0_pixel_uni"
  python train.py \
    --dataset mvtec --space pixel --data_root "$DATA_MVTEC" \
    --no-class_cond --epochs 1500 --batch_size 32 --save_every 500 --num_samples 16 \
    --seed 0 --output_dir "${RUNS_DIR}/A0_pixel_uni" --resume 2>&1 | tee -a "${RUNS_DIR}/A0_pixel_uni/train.log"

  if [ -f "${RUNS_DIR}/A0_pixel_uni/ckpt_epoch1000.pt" ]; then
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" \
      --ckpt "${RUNS_DIR}/A0_pixel_uni/ckpt_epoch1000.pt" \
      --aggregation min --output_dir "${RESULTS_DIR}/A0_pixel_uni_ep1000_min"
  fi
  local ckpt="${RUNS_DIR}/A0_pixel_uni/ckpt_epoch1500.pt"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --save_vis --output_dir "${RESULTS_DIR}/A0_pixel_uni_ep1500_min"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --output_dir "${RESULTS_DIR}/A0_pixel_uni_ep1500_mean"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --num_paths 4 --num_steps 5 \
    --output_dir "${RESULTS_DIR}/pareto_A0_pixel_ep1500_k4x5"
}

run_seeds_b64() {
  for SEED in 1 2; do
    echo "[$(date)] === [seeds_b64] Train & eval B_64_ul_s008 seed=${SEED} (600 ep) ==="
    local rdir="${RUNS_DIR}/B_64_ul_s008_seed${SEED}"
    mkdir -p "$rdir"
    python train.py \
      --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
      --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
      --ul_enc_channels 64 --ul_dec_channels 32 --ul_decoder_bias 4.0 --ul_loss_factor 2.5 --ul_prior_warmup_epochs 5 \
      --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 600 --num_samples 8 --ode_steps 25 \
      --seed "$SEED" --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"

    local ckpt="${rdir}/ckpt_epoch0600.pt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --seed "$SEED" --output_dir "${RESULTS_DIR}/B_64_ul_s008_seed${SEED}_min"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation mean --seed "$SEED" --no-diag_bitrate --output_dir "${RESULTS_DIR}/B_64_ul_s008_seed${SEED}_mean"
  done
}

run_seeds_b1() {
  for SEED in 1 2; do
    echo "[$(date)] === [seeds_b1] Train & eval B1_ul_s008 seed=${SEED} (600 ep) ==="
    local rdir="${RUNS_DIR}/B1_ul_s008_seed${SEED}"
    mkdir -p "$rdir"
    python train.py \
      --dataset mvtec --space ul --data_root "$DATA_MVTEC" \
      --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 4 \
      --ul_dec_channels 32 --ul_decoder_bias 4.0 --ul_loss_factor 2.5 --ul_prior_warmup_epochs 5 \
      --epochs 600 --batch_size 32 --save_every 600 --num_samples 8 --ode_steps 25 \
      --seed "$SEED" --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"

    local ckpt="${rdir}/ckpt_epoch0600.pt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --seed "$SEED" --output_dir "${RESULTS_DIR}/B1_ul_s008_seed${SEED}_min"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation mean --seed "$SEED" --no-diag_bitrate --output_dir "${RESULTS_DIR}/B1_ul_s008_seed${SEED}_mean"
  done
}

run_seeds_a0() {
  for SEED in 1 2; do
    echo "[$(date)] === [seeds_a0] Train & eval A0_pixel_uni seed=${SEED} (600 ep matched) ==="
    local rdir="${RUNS_DIR}/A0_pixel_uni_seed${SEED}"
    mkdir -p "$rdir"
    python train.py \
      --dataset mvtec --space pixel --data_root "$DATA_MVTEC" \
      --no-class_cond --epochs 600 --batch_size 32 --save_every 600 --num_samples 8 --ode_steps 25 \
      --seed "$SEED" --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"

    local ckpt="${rdir}/ckpt_epoch0600.pt"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation min --seed "$SEED" --output_dir "${RESULTS_DIR}/A0_pixel_uni_seed${SEED}_ep0600_min"
    python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
      --aggregation mean --seed "$SEED" --output_dir "${RESULTS_DIR}/A0_pixel_uni_seed${SEED}_ep0600_mean"
  done
}

run_appendix_sdvae_128() {
  echo "[$(date)] === [appendix_sdvae_128] Optional appendix control: SD-VAE on 128x128 inputs (16x16x4, 600 ep) ==="
  if [ ! -f "${CACHE_SDVAE_128}/train_latents.pt" ]; then
    python scripts/precompute_latents.py \
      --encoder sdvae --input_size 128 \
      --data_root "$DATA_MVTEC" --output_dir "$CACHE_SDVAE_128" --batch_size 64
  fi
  local rdir="${RUNS_DIR}/A1_vae_128_uni"
  mkdir -p "$rdir"
  python train.py \
    --dataset mvtec --space vae --latent_cache "$CACHE_SDVAE_128" \
    --no-class_cond --epochs 600 --batch_size 64 --save_every 300 --num_samples 8 --ode_steps 25 \
    --seed 0 --output_dir "$rdir" --resume 2>&1 | tee -a "${rdir}/train.log"

  local ckpt="${rdir}/ckpt_epoch0600.pt"
  # Online eval (includes live SD-VAE encode latency) for min and mean.
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation min --output_dir "${RESULTS_DIR}/A1_vae_128_ep0600_min_online"
  python evaluate.py --dataset mvtec --data_root "$DATA_MVTEC" --ckpt "$ckpt" \
    --aggregation mean --output_dir "${RESULTS_DIR}/A1_vae_128_ep0600_mean_online"
}

STAGE="${1:-}"
case "$STAGE" in
  b128_ood)            run_b128_ood ;;
  b64)                 run_b64 ;;
  a0_match600)         run_a0_match600 ;;
  a0_converge1500)     run_a0_converge1500 ;;
  seeds_b64)           run_seeds_b64 ;;
  seeds_b1)            run_seeds_b1 ;;
  seeds_a0)            run_seeds_a0 ;;
  appendix_sdvae_128)  run_appendix_sdvae_128 ;;
  main_core)
    run_b128_ood
    run_b64
    run_a0_match600
    run_a0_converge1500
    ;;
  main_seeds)
    run_seeds_b64
    run_seeds_b1
    run_seeds_a0
    ;;
  all)
    run_b128_ood
    run_b64
    run_a0_match600
    run_a0_converge1500
    run_seeds_b64
    run_seeds_b1
    run_seeds_a0
    ;;
  *)
    echo "Usage: bash scripts/run_rebuttal.sh {b128_ood|b64|a0_match600|a0_converge1500|seeds_b64|seeds_b1|seeds_a0|main_core|main_seeds|all|appendix_sdvae_128}"
    exit 1
    ;;
esac

echo "[$(date)] === STAGE '${STAGE}' COMPLETE ==="
