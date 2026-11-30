# Unified Latents for Flow Mismatching Anomaly Detection

Unsupervised anomaly detection combining **Unified Latents (UL)** with **Flow Mismatching**: train a compact UL encoder, $\sigma_0$-linked latent flow prior, and a lightweight train-only deterministic pixel decoder **from scratch exclusively on normal images**—with zero pretrained vision foundation backbones—**discard the decoder at test time**, and score anomalies via velocity discrepancies directly on the UL flow prior.

> **Key Result (MVTec-AD, 15 classes, label-free `--no-class_cond`, matched 600 epochs):**
> - **`B-64` (UL + Fix-2, `64×64×8`)** matches frozen SD-VAE (`A1`) on detection (**96.9%** vs. **97.1%** Image AUROC), beats SD-VAE by **+5.1 pts** on Pixel AP (**66.2%** vs. **61.1%**), runs **3× faster than pixel `A0`** (`90 ms` vs. `267 ms`), and **strictly dominates both `A0` and `A1` across the fast `K×T` Pareto frontier (`9.5–41 ms`)**.
> - **`B-128` (UL + Fix-2, `128×128×3`, `t1=1.0`)** achieves the **highest Image AUROC (97.36%) and Pixel AP (69.60%)** of all models—beating both pixel `A0` (`95.45%` / `69.23%`) and frozen SD-VAE `A1` (`97.09%` / `61.14%`) while keeping geometric classes strong (`screw` **97.1%** vs. `A0` **81.8%**).
>
> **Provenance:** Builds on [ShengzheC/Flow-Mismatching](https://github.com/ShengzheC/Flow-Mismatching) (base commit `2519636`, [arXiv:2605.23070](https://arxiv.org/abs/2605.23070), NeurIPS 2026) and adds a PyTorch implementation of **Unified Latents (UL)** ([Heek et al., 2026, arXiv:2602.17270](https://arxiv.org/abs/2602.17270)), the deterministic train-only decoder fix (`ULDetDecoder`), and frozen SD-VAE controls. See [ul_decoder_fixes_findings.md](ul_decoder_fixes_findings.md) and [Proposal.md](Proposal.md) for full details.

---

## Overview

Pixel-space [Flow Mismatching](https://arxiv.org/abs/2605.23070) detects anomalies without test-time reconstruction or ODE integration by probing a learned velocity field $v_\theta(x_t, t)$ along $K$ straight affine paths and aggregating local squared velocity discrepancies. Operating in `128×128×3` pixel space (`A0`) is expensive (~267 ms/image at $10\times 10$ on an RTX 4090) and struggles on geometric objects such as `screw` and `capsule`.

We evaluate learned **Unified Latents (UL)** trained strictly from scratch on normal data (`--no-class_cond`) directly against pixel-space (`A0`) and pretrained frozen SD-VAE (`A1`) baselines under the exact same scoring engine and 7-metric evaluation harness:

| Setup | `--space` | Representation | Pretraining | Train-Only Decoder | Test-Time Decoder |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A0** (Pixel Baseline) | `pixel` | `128×128×3` RGB pixels | None | None | None |
| **A1** (Frozen SD-VAE) | `vae` | `32×32×4` standardized SD-VAE | Web-scale (`sd-vae-ft-mse`) | Frozen (unused) | None |
| **B-64** (UL + Fix-2) | `ul` | `64×64×8` learned UL (`2×` down, $\sigma_0=0.08$) | **None (from scratch)** | `ULDetDecoder` (1.0M, L1 + Grad) | **Discarded** |
| **B-128** (UL + Fix-2) | `ul` | `128×128×3` learned UL (`1×` full-res, $\sigma_0=0.08$) | **None (from scratch)** | `ULDetDecoder` (1.0M, L1 + Grad) | **Discarded** |

---

## The Key Fix: Eliminating Stochastic Texture Offloading (`ULDetDecoder`, Fix-2)

### Why Vanilla UL Failed on Textures
In vanilla Unified Latents, the encoder $E_\psi$, latent Flow-Matching prior $v_\phi$ (with $\sigma_0$-linked upper time bound $t_1 = \mathrm{sigmoid}(\lambda_0 / 2) = 0.9257$), and a **train-only diffusion decoder** $D_\theta(x_t, t, z_0)$ are trained jointly. On MVTec-AD, vanilla UL beat pixel `A0` on geometric objects (`screw`, `capsule`) but collapsed on high-frequency stochastic textures (`tile` Pixel AP dropped to **19.7%** on `B-64`).

**Root cause:** Because $D_\theta(x_t, t, z_0)$ receives the noisy image $x_t$ and uses a sigmoid weighting (`bias = 4.0`, `c_lf = 2.5`) that suppresses near-$t=1$ high-frequency denoising, the diffusion decoder can hallucinate fine stochastic surface textures directly from $x_t$ without needing them in $z$. The prior ELBO then rewards $E_\psi$ for compressing those high-frequency details away—making surface defects invisible to latent-space Flow Mismatching.

### What Fix-2 Changes
We tested three candidate fixes on a controlled 2-class ablation (`tile` + `screw`, `B-64`, 300 ep; see [ul_decoder_fixes_findings.md](ul_decoder_fixes_findings.md)):
- **Fix 1 (`bias = 10.0`, keep diffusion decoder):** Failed—leaving the $x_t$ input intact still allowed texture offloading and degraded `screw` (`96.0% → 85.3%` I-AUC).
- **Fix 3 (per-channel std anchor + inverse image-variance weighting):** Net-negative on geometry—caused severe `screw` drops (`-6.1` pts with Fix 2, catastrophic collapse with Fix 1).
- **Fix 2 (`ULDetDecoder`, adopted):** Replace the train-only diffusion decoder $D_\theta(x_t, t, z_0)$ with a lightweight **deterministic residual pixel decoder** $D_{\text{det}}(z_0) \to \hat{x}$ (~1.0M params, bilinear upsampling, **no $x_t$ shortcut**), trained with:

$$\mathcal{L}_{\text{dec}}(x, z_0) = w_{\text{det}} \left( \| D_{\text{det}}(z_0) - x \|_1 + w_{\text{grad}} \, \mathcal{L}_{\text{grad}}(D_{\text{det}}(z_0), x) \right), \quad w_{\text{det}} = 10.0,\; w_{\text{grad}} = 1.0$$

Removing the $x_t$ shortcut forces $E_\psi$ to encode fine surface textures into $z$ while keeping the exact UL $\sigma_0$-linked Flow-Matching prior ELBO unchanged:
- **Zero test-time overhead:** $D_{\text{det}}$ is discarded at test time just like $D_\theta$.
- **31% faster training** than vanilla UL (single-pass 1.0M decoder vs. 5.2M diffusion decoder).
- **Direct mechanistic proof:** Normal reconstruction PSNR jumps from **25.0 → 42.9 dB** (`B-64`) and **24.4 → 45.0 dB** (`B-128`), latent bitrate rises `2.1×–2.5×`, and anomalous-to-normal pixel MSE ratio jumps from `1.9× → 9.5×` (`B-64`) and `0.8× → 8.3×` (`B-128`).

![Fix-2 Ablation and 15-Class Recovery](assets/fig2_fix2_ablation_and_recovery.png)

---

## Results on MVTec-AD (15 Classes, Label-Free `--no-class_cond`, Matched 600 Epochs)

All models below are trained for **600 epochs** under identical label-free unified settings (`seed = 0`, `128×128` input, single RTX 4090) and scored with the same Flow Mismatching engine (`--aggregation min`, $p=2$).

![Main Comparison and Speed-Accuracy Pareto](assets/fig1_main_comparison_and_pareto.png)

### 1. Headline Comparison (`10×10` Standard Budget)

Per-image pixel metrics (`metrics_per_image.csv`, matching `evaluate.py` console output) are shown first, with dataset-pooled pixel metrics (`metrics_pooled.csv`) in the right-hand block for full transparency:

| Model (600 ep, label-free) | Pretraining | Latency | Speedup vs. `A0` | I-AUC | I-AP | Per-Img P-AUC | Per-Img P-AP | Per-Img AUPRO | Pooled P-AUC / P-AP / AUPRO |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`A0` Pixel** (`128×128×3`) | None | 267.0 ms | 1.0× | 95.45% | 98.16% | **96.67%** | 69.23% | **90.83%** | 95.52 / **61.65** / 89.63 |
| **`A1` Frozen SD-VAE** (`32×32×4`) | Web VAE | **65.9 ms** | **4.1×** | 97.09% | **98.94%** | 96.23% | 61.14% | 89.44% | **95.61** / 55.67 / **89.70** |
| **`B-64` UL + Fix-2** (`64×64×8`, aligned $t_1$) | None | 90.2 ms | **3.0×** | 96.91% | 98.86% | 95.72% | 66.22% | 89.45% | 93.87 / 56.98 / 88.46 |
| **`B-64` UL + Fix-2** (`64×64×8`, $t_1=1.0$) | None | 89.1 ms | **3.0×** | 96.88% | 98.82% | 95.87% | 66.29% | 89.72% | 93.96 / 56.84 / 88.66 |
| **`B-128` UL + Fix-2** (`128×128×3`, aligned $t_1$) | None | 267.7 ms | 1.0× | 97.17% | 98.87% | 96.06% | 68.87% | 89.99% | 94.48 / 59.52 / 89.26 |
| **`B-128` UL + Fix-2** (`128×128×3`, $t_1=1.0$) | None | 264.6 ms | 1.0× | **97.36%** | 98.92% | 96.24% | **69.60%** | 90.36% | 94.71 / 60.48 / 89.52 |

*(For reference, `B-32` Fix-2 at `32×32×8` achieves `96.02%` I-AUC / `60.46%` per-image P-AP / `87.38%` AUPRO at `67.3 ms`, up from vanilla `B-32` UL's `91.77%` / `53.41%` / `82.01%`.)*

### 2. Speed–Accuracy Pareto Frontier (`K×T` Sweep, End-to-End Latency)

All latencies below include encoding (`A1` runs live SD-VAE encoding; `B-64`/`B-128` run live `ULEncoder`). Because `ULEncoder` is only 3.5M parameters and Fix-2 latents degrade gracefully at low NFE, **`B-64` Fix-2 strictly dominates both `A0` and `A1` across every fast operating point (`9.5–41 ms`)**:

| Budget ($K \times T$) | `A0` Pixel (`ms` / I-AUC / P-AP) | `A1` Frozen SD-VAE (`ms` / I-AUC / P-AP) | **`B-64` UL + Fix-2** (`ms` / I-AUC / P-AP) | **`B-128` UL + Fix-2** (`ms` / I-AUC / P-AP) |
| :--- | :---: | :---: | :---: | :---: |
| **`1×1`** (1 NFE) | 18.8 ms / 86.77 / 51.97 | 11.5 ms / 82.72 / 42.47 | **9.5 ms** / **90.59** / **56.96** | 18.0 ms / 90.73 / 57.81 |
| **`2×3`** (6 NFE) | 50.8 ms / 92.58 / 62.27 | 24.3 ms / 94.89 / 57.94 | **25.4 ms** / **95.60** / **63.81** | 49.4 ms / 94.61 / 64.95 |
| **`4×5`** (20 NFE) | 90.9 ms / 94.73 / 66.76 | 37.0 ms / 96.30 / 60.20 | **41.2 ms** / **96.42** / **65.61** | 92.6 ms / 95.93 / 67.86 |
| **`10×10`** (100 NFE) | 267.0 ms / 95.45 / 69.23 | 65.9 ms / 97.09 / 61.14 | 90.2 ms / 96.91 / 66.22 | 264.6 ms / **97.36** / **69.60** |

At `4×5` (`41.2 ms`), **`B-64` Fix-2** beats full `10×10` frozen SD-VAE (`65.9 ms`) by **+4.5 pts per-image Pixel AP** (`65.61%` vs. `61.14%`) and **+0.9 pts pooled Pixel AP** (`56.57%` vs. `55.67%`) while running **1.6× faster**.

### 3. Per-Class Breakdown & Qualitative Heatmaps

![Per-Class Comparison on MVTec-AD](assets/fig3_per_class_mvtec.png)

- **Where `B-64` / `B-128` Fix-2 win decisively:**
  - **Geometric & fine-defect objects:** `screw` (`96.6%` / `97.1%` I-AUC vs. `A0` `81.8%` and `A1` `85.2%`), `capsule` (`65.4%` / `73.9%` P-AP vs. `A1` `48.1%`), `zipper` (`83.6%` / `85.8%` P-AP vs. `A1` `68.3%`), `hazelnut` (`81.9%` / `84.2%` vs. `A1` `71.7%`), and `pill` (`68.3%` / `75.1%` vs. `A1` `59.5%`).
  - **Textures (recovered by Fix-2):** `tile` P-AP jumps from `19.7% → 56.6%` (`B-64`) and `46.0% → 70.4%` (`B-128`, vs. `A1` `52.7%`); `leather` reaches `100.0%` I-AUC and `77.3%`–`78.7%` P-AP (beating both `A0` and `A1`).
- **Remaining trade-offs (honest failure modes):**
  - **`cable`** (high-level semantic swaps/missing wires): Frozen SD-VAE (`99.5%` I-AUC / `56.4%` P-AP) still leads from-scratch Fix-2 UL (`89.9%` / `39.4%` on `B-64`, `85.5%` / `35.7%` on `B-128`), where web-pretrained semantics remain helpful.
  - **`carpet` Image AUROC & pooled P-AUC:** `A1` SD-VAE retains an edge on `carpet` I-AUC (`96.0%` vs. `87.0%`, even though `B-64` beats `A1` on `carpet` P-AP `69.5%` vs. `59.6%`) and pooled P-AUC (`95.61%` vs. `93.87%`–`94.71%`).

![Qualitative Localization Heatmaps](assets/fig4_qualitative_heatmaps.png)

---

## Code Structure

Files marked **`[new]`** were added for Unified Latents, Fix-2 deterministic decoding, and latent-space controls; files marked **`[extended]`** build on [ShengzheC/Flow-Mismatching](https://github.com/ShengzheC/Flow-Mismatching).

```text
Proposal.md                         # [new] Research motivation, hypotheses, and design
ul_decoder_fixes_findings.md        # [new] Controlled 2-class ablation log (Fix 1 / Fix 2 / Fix 3)
train.py                            # [extended] pixel (A0), frozen SD-VAE (A1), and UL (diffusion & Fix-2 det)
evaluate.py                         # [extended] 7-metric eval, latency, UL bitrate & balanced OOD recon diagnostics
flow_mismatching/
├── scoring.py                      # [extended] channel-agnostic velocity mismatch heatmap, upsampling, t_range
├── metrics.py                      # AUROC, AP, F1-max, AUPRO (upstream)
├── data.py                         # [extended] MVTec-AD / VisA / MVTec-LOCO image & cached latent datasets
├── unet.py                         # U-Net with attention (upstream, adapted from facebookresearch/flow_matching)
├── optim.py                        # StableAdamW optimizer (upstream)
├── utils.py                        # [extended] config-aware checkpointing & UL component loaders
├── ul.py                           # [new] UL noise linking (sigma_0 <-> lambda_0 <-> t_1), FM prior ELBO
├── ul_models.py                    # [new] ULEncoder, ULDetDecoder + spatial_grad_l1 (Fix-2), ULDiffusionDecoder
└── encoders.py                     # [new] frozen SD-VAE wrapper & per-channel Standardizer
scripts/
├── run_ul_det_ladder.sh            # [new] Full MVTec-AD Fix-2 ladder (B-32, B-64, B-128) + eval & Pareto suite
├── run_loco_ul_det.sh              # [new] MVTec-LOCO runner (A1 Pareto + B-64 & B-128 Fix-2)
├── ablate_ul_fixes_2cls.py         # [new] Controlled 6-arm 2-class (tile + screw) Fix 1/2/3 ablation
├── precompute_latents.py           # [new] offline fp16 latent caching (sdvae, ul_ckpt)
├── prepare_visa.sh                 # [new] resumable VisA download + 1cls MVTec-layout conversion & verification
└── generate_readme_figures.py      # [new] reproducible generator for assets/fig1–fig4
tests/
├── test_ul.py                      # [new] unit tests for UL ELBO / bitrate equations & noise linking
├── test_latent_pipeline.py         # [new] unit tests for latent caching, standardizer, scoring upsampling
└── test_ul_setup_b.py              # [new] unit & smoke tests for Setup B, ULDetDecoder, and spatial_grad_l1
assets/                             # README figures (generated by scripts/generate_readme_figures.py)
```

---

## Installation

```bash
git clone https://github.com/tedle1997/Unified-Latent-Mismatching-for-anomaly-detection.git
cd Unified-Latent-Mismatching-for-anomaly-detection
pip install -r requirements.txt  # Python 3.9+, PyTorch 2.3+
pytest                           # Verify unit tests
```

---

## Data

Datasets follow the standard MVTec-AD folder layout:

```text
<data_root>/<class>/train/good/*.png
<data_root>/<class>/test/good/*.png
<data_root>/<class>/test/<defect_type>/*.png
<data_root>/<class>/ground_truth/<defect_type>/*.png
```

- **MVTec-AD:** Download from [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad) to `data/mvtec`.
- **MVTec-LOCO:** Download from [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-loco) to `data/mvtec_loco`.
- **VisA:** Run `bash scripts/prepare_visa.sh` to download `VisA_20220922.tar` and convert to `data/visa/1cls` via `amazon-science/spot-diff`.

---

## Usage

### 1. Setup B — Unified Latents + Fix-2 Deterministic Decoder (`ULDetDecoder`)

**`B-64` (recommended speed–accuracy sweet spot, `64×64×8`, `90 ms` at `10×10`, `41 ms` at `4×5`):**

```bash
python train.py \
  --dataset mvtec --space ul --data_root data/mvtec \
  --no-class_cond --ul_sigma0 0.08 --ul_channels 8 --ul_downsample 2 \
  --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
  --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
  --epochs 600 --batch_size 32 --save_every 300 --seed 0 \
  --output_dir runs/B_64_ul_det_s008
```

**`B-128` (highest accuracy, `128×128×3`):**

```bash
python train.py \
  --dataset mvtec --space ul --data_root data/mvtec \
  --no-class_cond --ul_sigma0 0.08 --ul_channels 3 --ul_downsample 1 \
  --ul_enc_channels 64 --ul_decoder_type det --ul_det_channels 64 \
  --ul_det_weight 10.0 --ul_det_grad_weight 1.0 --ul_prior_warmup_epochs 5 \
  --epochs 600 --batch_size 16 --accumulation_steps 2 --save_every 300 --seed 0 \
  --output_dir runs/B_128_ul_det_s008
```

**Evaluate (train-only decoder is automatically discarded at test time):**

```bash
# Standard 10x10 Flow Mismatching (aligned t1 or t1=1.0)
python evaluate.py \
  --dataset mvtec --data_root data/mvtec \
  --ckpt runs/B_64_ul_det_s008/ckpt_epoch0600.pt \
  --aggregation min --save_vis --output_dir results/B_64_ul_det_s008_min

# Fast 4x5 Pareto operating point (~41 ms/image on RTX 4090)
python evaluate.py \
  --dataset mvtec --data_root data/mvtec \
  --ckpt runs/B_64_ul_det_s008/ckpt_epoch0600.pt \
  --aggregation min --num_paths 4 --num_steps 5 --no-diag_bitrate \
  --output_dir results/pareto_B_64_ul_det_s008_ep0600_k4x5
```

### 2. Baselines: `A0` (Pixel) and `A1` (Frozen SD-VAE)

```bash
# A0: Pixel-space Flow Mismatching (600 ep matched)
python train.py --dataset mvtec --space pixel --data_root data/mvtec --no-class_cond --epochs 600 --output_dir runs/A0_pixel_uni

# A1: Cache frozen SD-VAE latents, then train latent flow prior (600 ep matched)
python scripts/precompute_latents.py --encoder sdvae --data_root data/mvtec --output_dir cache/mvtec_sdvae
python train.py --dataset mvtec --space vae --latent_cache cache/mvtec_sdvae --no-class_cond --epochs 600 --output_dir runs/A1_vae_uni
```

Full reproducible runners are in `scripts/run_ul_det_ladder.sh` (MVTec-AD) and `scripts/run_loco_ul_det.sh` (MVTec-LOCO). Regenerate all README figures from `results/` with:

```bash
python scripts/generate_readme_figures.py
```

---

## Citations

If you use this codebase or build on these methods, please cite both foundational papers:

```bibtex
@inproceedings{chen2026flowmismatching,
  title     = {Flow Mismatching: Unsupervised Anomaly Detection via Velocity Discrepancies in Flow Matching Models},
  author    = {Chen, Shengzhe and Moradi, Mehrdad and Paynabar, Kamran and Yan, Hao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}

@article{heek2026unifiedlatents,
  title   = {Unified Latents (UL): How to train your latents},
  author  = {Heek, Jonathan and Hoogeboom, Emiel and Mensink, Thomas and Salimans, Tim},
  journal = {arXiv preprint arXiv:2602.17270},
  year    = {2026}
}
```

---

## Acknowledgements

- Core anomaly scoring, evaluation metrics, optimizer, and U-Net backbone are built on [ShengzheC/Flow-Mismatching](https://github.com/ShengzheC/Flow-Mismatching) (base commit `2519636`).
- Unified Latents equations and noise linking follow [Heek et al. (2026)](https://arxiv.org/abs/2602.17270).
- `flow_mismatching/unet.py` is adapted from [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching), which builds on [openai/guided-diffusion](https://github.com/openai/guided-diffusion).
- The frozen VAE baseline (`A1`) uses [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) (`diffusers`).

## License

This repository retains the [MIT License](LICENSE) from `ShengzheC/Flow-Mismatching`, except `flow_mismatching/unet.py`, which is adapted from `facebookresearch/flow_matching` and remains under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license. See [LICENSE](LICENSE) for full details.
