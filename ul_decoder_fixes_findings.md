# UL Decoder & Latent Regularization Fixes (Fix 1 / Fix 2 / Fix 3) — Findings

_Recorded 2026-11-30. Sources: `scripts/ablate_ul_fixes_2cls.py`, `results/ablation_ul_fixes_2cls/all_summary.json`, `runs/ablation_ul_fixes_2cls.log`, and `scripts/run_ul_det_ladder.sh`._

## 1. Motivation: Stochastic Texture Offloading in Vanilla UL

In vanilla Unified Latents (UL), the encoder $E_\psi$, latent Flow Matching prior $v_\phi$, and train-only diffusion decoder $D_\theta(x_t, t, z_0)$ are trained jointly, and $D_\theta$ is discarded at test time. On MVTec-AD, vanilla UL outperforms pixel-space Flow Mismatching (`A0`) on complex geometric objects (`screw`, `capsule`), but suffers severe localization drops on high-frequency stochastic textures (`tile`, `carpet`, `wood`)—even at higher latent spatial resolutions (`B-64`, `B-128`).

**Root cause hypothesis:** Because $D_\theta(x_t, t, z_0)$ receives the noisy image $x_t$ and uses a sigmoid loss weighting (`bias = 4.0`, `c_lf = 2.5`) that suppresses high-frequency / near-$t=1$ denoising terms, the decoder can hallucinate fine stochastic surface textures directly from $x_t$ without needing them in $z$. The prior ELBO term then rewards $E_\psi$ for compressing away high-frequency texture details and shrinking latent variance (`z_std` drops to ~0.45), leaving defects on stochastic textures invisible to latent-space Flow Mismatching.

---

## 2. Candidate Fixes Tested

To isolate the cause cleanly and cheaply before committing to full 15-class runs, we ran a controlled **2-class B-64 ablation** (`scripts/ablate_ul_fixes_2cls.py`) on the two opposite extremes of MVTec-AD:
- **`tile`** (high-frequency stochastic texture — vanilla UL's worst failure mode)
- **`screw`** (geometric object — vanilla UL's strongest win over pixel space)

All 6 arms share identical training settings: **550 images**, `128×128` resolution, strictly label-free unified training (`--no-class_cond`), `seed = 0`, `300` epochs, batch size `32`, `StableAdamW(lr=1e-4)`, `bfloat16` AMP. UL arms use `B-64` (`8×64×64` latent, `2×` downsample, $\sigma_0 = 0.08$, $t_1 = 0.9257$, 5-epoch prior warmup `0.1 → 1.0`). **All decoders are discarded at test time**; anomaly scoring uses the exact upstream Flow Mismatching engine (`10×10`, `min`, $p=2$).

| Arm | Description |
| :--- | :--- |
| **`UL_base`** | Vanilla B-64 UL: diffusion decoder $D_\theta(x_t, t, z_0)$ with sigmoid `bias = 4.0`, `c_lf = 2.5`. |
| **`UL_fix1_nosig`** | **Fix 1 only:** Diffusion decoder with `bias = 10.0` (removes the high-frequency sigmoid cutoff, while keeping the $x_t$ diffusion input). |
| **`UL_fix1_fix3`** | **Fix 1 + Fix 3:** Diffusion decoder (`bias = 10.0`) + per-channel std anchor ($\lambda_{\text{var}} \cdot \text{mean}((\log \text{std}_c(z))^2)$, $\lambda_{\text{var}} = 0.05$) + inverse image-variance weighting ($1/\sigma_x^2$) on decoder loss. |
| **`UL_fix2_det`** | **Fix 2 only:** Replace the train-only diffusion decoder with a **deterministic residual pixel decoder** $D_{\text{det}}(z_0) \to \hat{x}$ (`ULDetDecoder`, bilinear upsampling, no $x_t$ shortcut; discarded at test time), trained with `det_w * (L1(x_hat, x) + grad_w * SpatialGradL1(x_hat, x))` (`det_w = 10.0`, `grad_w = 1.0`). |
| **`UL_fix2_fix3`** | **Fix 2 + Fix 3:** Deterministic L1+gradient decoder + per-channel std $\approx 1$ anchor ($\lambda_{\text{var}} = 0.05$) + inverse image-std weighting ($1/\sigma_x$) on decoder loss. |
| **`A0_2cls`** | Pixel-space Flow Mismatching baseline (`128×128×3`, 6-stage `45.3M` U-Net). |

---

## 3. Quantitative Results (2-Class Controlled Ablation, 300 Epochs)

### Flow Mismatching Anomaly Detection (aligned $t_1 = 0.9257$ for UL; $t_1 = 1.0$ for `A0_2cls`)

| Arm | Train Time | Latency | `tile` I-AUC | `tile` P-AUC | `tile` P-AP | `tile` AUPRO | `screw` I-AUC | `screw` P-AUC | `screw` P-AP | `screw` AUPRO | **2-cls Mean I-AUC** | **2-cls Mean P-AP** | **2-cls Mean AUPRO** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UL_base` | 19.2 min | 89.1 ms | 84.6 | 44.3 | 10.2 | 29.0 | **96.0** | **99.6** | **55.5** | **97.7** | 90.3 | 32.8 | 63.4 |
| `UL_fix1_nosig` | 19.3 min | 90.1 ms | 82.6 | 59.1 | 20.8 | 39.8 | 85.3 | 98.7 | 41.5 | 93.9 | 84.0 | 31.2 | 66.8 |
| `UL_fix1_fix3` | 19.3 min | 89.9 ms | 76.3 | 60.2 | 20.1 | 38.2 | 15.3 | 97.4 | 12.5 | 88.4 | 45.8 | 16.3 | 63.3 |
| **`UL_fix2_det`** | **13.2 min** | 90.0 ms | **97.8** | 67.5 | 23.8 | 57.2 | 92.2 | 99.1 | 49.1 | 95.7 | **95.0** | 36.5 | 76.4 |
| `UL_fix2_fix3` | **13.2 min** | 89.4 ms | 97.6 | **69.9** | **26.3** | **59.3** | 86.1 | 98.9 | 47.2 | 95.2 | 91.8 | **36.8** | **77.3** |
| `A0_2cls` (pixel) | 28.0 min | 266.4 ms | 98.5 | 90.1 | 67.2 | 76.1 | 42.2 | 95.9 | 14.6 | 83.2 | 70.3 | 40.9 | 79.7 |

### Effect of Scoring Upper Bound ($t_1 = 1.0$ vs. aligned $t_1 = 0.9257$) on Fix-2 Arms

| Arm | `tile` I-AUC ($t_1=1$) | `tile` P-AUC ($t_1=1$) | `tile` P-AP ($t_1=1$) | `tile` AUPRO ($t_1=1$) | `screw` I-AUC ($t_1=1$) | `screw` P-AP ($t_1=1$) | `screw` AUPRO ($t_1=1$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UL_base` | 85.5 | 47.7 | 10.8 | 29.3 | 96.5 | 53.7 | 97.7 |
| **`UL_fix2_det`** | **97.8** | **72.7** (+5.2) | **28.8** (+5.0) | **59.5** (+2.3) | 91.4 (−0.8) | 46.4 (−2.7) | 95.6 (−0.1) |
| `UL_fix2_fix3` | 97.4 | **74.9** (+5.0) | **31.9** (+5.6) | **61.5** (+2.2) | 84.1 (−2.0) | 44.9 (−2.3) | 94.8 (−0.4) |

### Representation & Reconstruction Diagnostics

| Arm | `tile` 1-NN I-AUC / P-AP | `tile` HF Frac | `tile` bpd (norm / anom) | `tile` Recon PSNR | `tile` OOD MSE Ratio | `screw` 1-NN I-AUC / P-AP | `screw` HF Frac | `screw` Recon PSNR | `screw` OOD MSE Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UL_base` | 82.5 / 15.4 | 0.358 | 0.32 / 0.34 | 23.2 dB | 1.89× | 46.0 / 5.6 | 0.032 | 26.1 dB | 4.44× |
| `UL_fix1_nosig` | 64.5 / 18.6 | 0.142 | 0.35 / 0.36 | 18.8 dB | 1.64× | 41.8 / 5.5 | 0.009 | 25.3 dB | 5.26× |
| `UL_fix1_fix3` | 65.1 / 11.8 | 0.110 | 0.41 / 0.42 | 20.4 dB | 1.84× | 37.3 / 2.0 | 0.008 | 25.2 dB | 3.62× |
| **`UL_fix2_det`** | **91.2** / 13.8 | **0.640** | 0.77 / 0.85 | 37.7 dB | 7.91× | **74.6 / 8.9** | **0.065** | 44.8 dB | 8.47× |
| `UL_fix2_fix3` | 90.9 / 14.8 | 0.629 | 0.82 / 0.90 | **38.4 dB** | **7.94×** | 67.7 / 8.6 | 0.036 | **45.1 dB** | **8.83×** |
| `A0_2cls` (pixel) | 94.2 / 46.8 | 0.228 | — | — | — | 82.7 / 3.5 | 0.013 | — | — |

---

## 4. Key Takeaways

1. **Fix 1 alone (`UL_fix1_nosig`) does NOT fix texture offloading — and hurts `screw`.**
   Raising the diffusion decoder sigmoid bias (`4.0 → 10.0`) still leaves the $x_t$ shortcut intact. Latent high-frequency energy actually *dropped* (`0.358 → 0.142` on `tile`), reconstruction PSNR worsened (`23.2 → 18.8 dB`), `tile` I-AUC fell (`84.6 → 82.6%`), and `screw` degraded sharply (`I-AUC 96.0 → 85.3%`, `P-AP 55.5 → 41.5%`).

2. **Fix 2 (`UL_fix2_det`, deterministic L1 + spatial-gradient decoder) is the clear winner.**
   Removing the $x_t$ shortcut forces $E_\psi$ to retain high-frequency texture structure in $z$:
   - **`tile` Image AUROC jumps `+13.2` pts (`84.6% → 97.8%`)**, nearly matching pixel `A0` (`98.5%`) at **3× faster inference** (`90 ms` vs `265 ms`).
   - **`tile` localization roughly doubles:** P-AUC `44.3% → 67.5%` (`72.7%` at $t_1=1.0$), P-AP `10.2% → 23.8%` (`28.8%` at $t_1=1.0$), AUPRO `29.0% → 57.2%` (`59.5%` at $t_1=1.0$).
   - **Direct mechanistic confirmation:** `tile` latent HF energy rises `0.358 → 0.640`, test bitrate doubles (`0.32 → 0.77 bpd`) with a clear anomalous-vs-normal gap (`0.85` vs `0.77`), reconstruction PSNR jumps `+14.5 dB` (`23.2 → 37.7 dB`), and anomalous-to-normal pixel MSE ratio jumps `1.89× → 7.91×`.
   - **`screw` stays strong** (`92.2%` I-AUC, `99.1%` P-AUC, `49.1%` P-AP, `95.7%` AUPRO — still far ahead of pixel `A0`'s `42.2%` I-AUC / `14.6%` P-AP at 300 epochs).
   - **Training is 31% faster** (`13.2 min` vs `19.2 min` for 300 epochs) because the deterministic decoder is ~1M parameters with a single forward pass.
   - **Zero test-time overhead:** $D_{\text{det}}$ is discarded at test time just like $D_\theta$.

3. **Fix 3 (`*_fix3`, per-channel std anchor + inverse image-variance weighting) is net-negative on geometric classes.**
   - Paired with Fix 1 (`UL_fix1_fix3`), it causes catastrophic `screw` collapse (`I-AUC 96.0% → 15.3%`, `P-AP 55.5% → 12.5%`).
   - Paired with Fix 2 (`UL_fix2_fix3`), it adds a small texture gain on `tile` (`+2.4` P-AUC, `+2.5` P-AP, `+2.1` AUPRO) but costs **`-6.1` I-AUC on `screw`** (`92.2% → 86.1%`), pulling 2-class mean I-AUC down from `95.0%` to `91.8%`. Forcing isotropic channel std $\approx 1$ and reweighting by inverse image variance distorts sparse foreground/background geometry.

4. **Remaining gap on stochastic textures is now structural (`2×` downsampling + latent bottleneck), not decoder offloading.**
   Even with Fix 2 eliminating offloading (`tile` I-AUC `97.8%` vs `A0` `98.5%`), `tile` `P-AP` at `64×64` (`23.8%`–`28.8%`) still trails pixel `A0` (`67.2%`), motivating evaluation of Fix 2 across the full 3-point spatial ladder (`B-32`, `B-64`, `B-128`).

---

## 5. Production Implementation & Next Steps

Based on these findings, **Fix 2 alone** was promoted into the main codebase (Fix 1 and Fix 3 were dropped):

- **`flow_mismatching/ul_models.py`:** Added `ULDetDecoder` and `spatial_grad_l1`, plus `build_ul_decoder_from_config` dispatch on `decoder_type="det"`.
- **`train.py`:** Added `--ul_decoder_type {diffusion,det}`, `--ul_det_channels 64`, `--ul_det_weight 10.0`, `--ul_det_grad_weight 1.0`, and deterministic L1+grad training path in `_ULSystem`.
- **`evaluate.py`:** Fixed balanced normal/anomalous OOD reconstruction sampling (`recon_norm_count` / `recon_anom_count`) and support for `ULDetDecoder` diagnostic recon.
- **`tests/test_ul_setup_b.py`:** Added unit tests for `ULDetDecoder` and `spatial_grad_l1`.
- **`scripts/run_ul_det_ladder.sh`:** Full 15-class MVTec-AD 3-point spatial ladder (`B-32`, `B-64`, `B-128`, 600 epochs each) with full eval suite (`min`, `mean`, `t1=1.0`, balanced OOD recon, and $K \times T \in \{1\times 1, 2\times 3, 4\times 5\}$ Pareto sweep).
