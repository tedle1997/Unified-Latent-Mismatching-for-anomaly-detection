# Unified Latents for Flow Mismatching Anomaly Detection

## One-line pitch
Train **Unified Latents (UL)** strictly from scratch on normal images, drop the decoder at test time, and score anomalies directly on the UL flow prior via **Flow Mismatching**—mapping how **spatial compression (`128×128 → 64×64 → 32×32`)** and **effective latent bitrate (decoder loss weight $c_{\text{lf}}$ vs. $\sigma_0$)** trade off inference latency, stochastic texture localization, and geometric/structural object anomalies.

## Background
- **Flow Mismatching** ([arXiv 2605.23070](https://arxiv.org/abs/2605.23070), NeurIPS 2026; [ShengzheC/Flow-Mismatching](https://github.com/ShengzheC/Flow-Mismatching)) trains a single class-conditional (or label-free unified `--no-class_cond`) Flow Matching U-Net exclusively on normal `128×128×3` images for 2,000 epochs. At test time, it avoids reconstruction and ODE integration by probing the learned velocity field $v_\theta(x_t, t)$ along $K$ straight affine paths $x_t^{(k)} = (1-t)x_0^{(k)} + t y$ across $T$ time steps and aggregating the local squared velocity discrepancy $\|v_\theta(x_t^{(k)}, t) - (y - x_0^{(k)})\|_2^2$ via `min` over paths and $t^r$ time weighting.
- Two clear bottlenecks reported in the paper's own Appendix D.2–D.3:
  1. **Large structural / object-level failure mode (Appendix D.2):** Because the model operates directly in pixel space, it captures local textures and edges well (98.7% I-AUROC / 67.5% P-AP on MVTec-AD with class conditioning) but often highlights only the *boundaries* of large structural or logical anomalies instead of the full anomalous region. The authors explicitly point to **latent-space flow formulations** as a natural next step.
  2. **Compute & throughput bottleneck (Appendix D.3):** Training requires 2,000 epochs of a 6-stage `128×128` U-Net, and inference requires $K \times T = 100$ full-resolution forward passes per image.
- **Unified Latents (UL)** ([arXiv 2602.17270](https://arxiv.org/abs/2602.17270), Heek et al., 2026) jointly trains a deterministic encoder $E_\psi(x)$, a **latent diffusion/flow prior** $v_\theta$ anchored at a fixed base noise level $\sigma_0$ (e.g., $\sigma_0 \approx 0.08$), and a **diffusion decoder** $D_\omega$ weighted by loss factor $c_{\text{lf}}$. Linking the encoder's output noise to the prior's noise floor turns the KL penalty into a clean prior-matching MSE loss with an explicit **latent bitrate bound**.

## Key catches, and how we isolate them
Putting UL and Flow Mismatching together—purely from scratch on normal data—introduces four non-obvious catches:

1. **OOD encoder projection (normal-only collapse):** Unlike generative modeling (where train and test share a distribution), unsupervised anomaly detection trains UL *only* on normal images. A learned encoder $E_\psi$ trained from scratch can partially project anomalous test patches toward the normal latent manifold, attenuating defects before the prior sees them.
   - **Isolation:** Rely on UL's train-only pixel-diffusion decoder $D_\omega$ (sigmoid-weighted reconstruction loss) to retain pixel fidelity in $E_\psi$, and **quantify OOD attenuation directly** across all spatial scales (`32×32`, `64×64`, `128×128`) via normal-vs.-anomalous pixel reconstruction PSNR/MSE of $D_\omega(E_\psi(y))$.
2. **Spatial downsampling vs. UL bottleneck smoothing:** Moving from `128×128×3` pixels to `32×32×8` latents simultaneously introduces 4× spatial downsampling and UL's prior-regularized bottleneck.
   - **Isolation:** Map the **3-point spatial compression ladder**—`128×128×3` (`1×`, no downsampling), **`64×64×8` (`2×`)**, and `32×32×8` (`4×`)—at matched epochs and matched $K \times T$ inference budgets, plus a **Stage-2 decoupled Flow Matching prior** trained on frozen $E_\psi(x)$. This cleanly separates resolution loss from UL's intrinsic bottleneck effect (which improves geometric object detection while still smoothing high-frequency stochastic textures even at `1×`).
3. **Effective bitrate control ($c_{\text{lf}}$ vs. $\sigma_0$ scale compensation):** In an unconstrained Flow-Matching UL formulation (where the $t=0$ boundary KL is identically zero), sweeping base noise $\sigma_0$ alone allows the encoder to rescale latent standard deviation (`z_std` $\propto \sigma_0$), keeping bitrate nearly flat.
   - **Isolation:** Use the **decoder loss factor $c_{\text{lf}} \in \{1.2, 2.5, 6.0\}$** as the primary bitrate control knob (directly shifting measured latent bitrate from near-collapse to high capacity), while reporting the $\sigma_0 \in \{0.04, 0.08, 0.16\}$ sweep as an explicit diagnostic of latent scale compensation.
4. **Noise boundary ($t_1$) and Flow Mismatching vs. true UL ELBO:** UL's prior terminates at $t_1 = \alpha_0 / (\alpha_0 + \sigma_0) < 1$, and standard Flow Mismatching uses $t^r$ weighting with an outer square root and interior time grid (`linspace[1:-1]`)—which differs from UL's true prior ELBO integrand $(t_1 - t_0)\frac{t}{1-t}$ and can accidentally avoid probing beyond $t_1$ when $T$ is small.
   - **Isolation:** Directly compare **(i) Flow Mismatching `min` ($t^2$)**, **(ii) Flow Mismatching `mean` ($t^2$)**, and **(iii) true midpoint-quadrature UL prior ELBO** (`time_weight="elbo"`, `time_grid="midpoint"`), and verify the $t_1$ boundary using dense ($T=20$) **aligned vs. past-$t_1$ vs. OOD-tail-only** grids that genuinely probe $(t_1, 1)$.

## Research questions
On **MVTec-AD** and **MVTec-LOCO** (structural vs. logical anomalies), under strictly **label-free unified multi-class modeling (`--no-class_cond`)** and **strictly from scratch (zero pretrained vision or generative encoders in the main study)**:

1. **Spatial compression & speed–accuracy frontier:** Across `128×128` (`1×`), `64×64` (`2×`), and `32×32` (`4×`) UL latents versus pixel-space Flow Mismatching (`A0`) under matched epochs (600 ep), converged `A0` (1,500 ep), and matched $K \times T$ inference budgets, how do spatial compression and UL bottleneck regularization trade off inference latency, **objects vs. stochastic textures**, and **image-level vs. pixel-level (P-AP / AUPRO)** accuracy?
2. **Bitrate control & failure-mode mechanics:** Why does sweeping $\sigma_0$ fail to control bitrate in unconstrained FM-UL while sweeping decoder loss weight $c_{\text{lf}}$ succeeds, and how does effective bitrate govern accuracy on fine textures (`tile`, `carpet`, `wood`), geometric objects (`screw`, `capsule`), and large logical/structural defects (`MVTec-LOCO`)?
3. **Prior scoring & training design:** On the exact same UL checkpoints, how does Flow Mismatching's `min` aggregation compare against $t^2$-weighted `mean` and the **true midpoint UL prior ELBO**, does probing past $t_1(\sigma_0)$ degrade scoring, and does a dedicated Stage-2 uniform FM prior improve over the jointly trained UL prior?

## Proposed experimental design
All comparisons reuse `ShengzheC/Flow-Mismatching`'s exact data layout, `scoring.py` velocity-mismatch engine, and 7-metric evaluation harness (`evaluate.py`) on 1× RTX 4090 (24 GB):

1. **Main Baseline — Pixel-space Flow Mismatching (`A0`):**
   - Official `128×128×3` 6-stage U-Net under label-free `--no-class_cond` evaluated at **matched 600 epochs** (plus 3 seeds for error bars) and **converged 1,000 / 1,500 epochs** (resolving undertraining confounds on `screw`), with paper `--class_cond` numbers as reference.
   - Matched inference compute Pareto sweep across $K \times T \in \{1\times 1, 2\times 3, 4\times 5, 10\times 10\}$.
2. **Main Method — Unified Latents from Scratch + Flow Mismatching (`B`):**
   - **Spatial compression ladder (`--no-class_cond`, 600 ep, $\sigma_0 = 0.08, c_{\text{lf}} = 2.5$):**
     - `B-128` (`128×128×3`, `1×`, 6-stage prior matching `A0`)
     - **`B-64` (`64×64×8`, `2×`, 4-stage prior)** — key intermediate compression & speed–accuracy point
     - `B1` (`32×32×8`, `4×`, 3-stage prior)
     - All three evaluated with the decoder discarded at test time across matched $K \times T \in \{1\times 1, 2\times 3, 4\times 5, 10\times 10\}$, plus train-only decoder OOD reconstruction diagnostics.
   - **Bitrate control sweeps (on `32×32×8`, 600 ep):**
     - Primary decoder-weight sweep: $c_{\text{lf}} \in \{1.2, 2.5, 6.0\}$ (mapping collapse → sweet spot → high bitrate).
     - Diagnostic noise-floor sweep: $\sigma_0 \in \{0.04, 0.08, 0.16\}$ (documenting `z_std` rescaling).
   - **Scoring, boundary & Stage-2 ablations:** `min` ($t^2$) vs. `mean` ($t^2$) vs. true midpoint ELBO, genuine beyond-$t_1$ tail probing (`T=20`), and Stage-2 uniform FM prior (`1,500 ep`) on frozen $E_\psi(x)$.
   - **Multi-seed reliability:** 3 seeds (`0, 1, 2`) on the headline 600-epoch comparison (`A0`, `B-64`, `B1`) to report mean ± std across all 7 metrics (especially high-variance `screw`).
   - **MVTec-LOCO transfer:** Matched 600-epoch `A0` (pixel) vs. `B1` (UL) on MVTec-LOCO, reporting separate structural vs. logical anomaly splits.
3. **Appendix — External Pretrained Latent Control (Frozen SD-VAE `A1`):**
   - Retained strictly as an **appendix reference** outside the from-scratch main comparison: frozen `stabilityai/sd-vae-ft-mse` (`256×256 → 32×32×4`, standardized, `--no-class_cond`) on MVTec-AD (600 ep & 1,500 ep, including online vs. cached latency Pareto measuring live encoder overhead) and MVTec-LOCO, with an optional resolution-matched `128×128` SD-VAE control (`16×16×4`) to isolate the 4× input-pixel confound.
   - Pretrained-anchored residual UL adapters on SD-VAE were evaluated and explicitly deferred to keep the study faithful to its from-scratch thesis (archived in [sdvae_residualUL_pivot.md](sdvae_residualUL_pivot.md)).

## Metrics
- **All 7 official Flow Mismatching metrics** (`evaluate.py`), emphasizing **Pixel AP and AUPRO** alongside saturated Image AUROC:
  - Image-level: **AUROC**, **AP**, **F1-max**
  - Pixel-level: **AUROC**, **AP**, **F1-max**, **AUPRO** (up to 30% FPR)
- **UL diagnostics:** Measured latent bitrate (nats/dim and bpd on normal vs. anomalous test images), latent `z_std` trajectory during training, and train-only decoder reconstruction PSNR / anomalous-to-normal pixel MSE ratio.
- **Efficiency:** Training wall-clock hours and online end-to-end inference latency (**ms / image** across matched $K \times T \in \{1\times 1, 2\times 3, 4\times 5, 10\times 10\}$).
- **Category & defect-scale breakdown:** MVTec-AD textures (5) vs. objects (10), per-class highlights (`screw`, `capsule`, `tile`, `carpet`, `wood`), 3-seed error bars, and MVTec-LOCO structural vs. logical splits.

## Closest prior work
- [Flow Mismatching](https://arxiv.org/abs/2605.23070) ([ShengzheC/Flow-Mismatching](https://github.com/ShengzheC/Flow-Mismatching)): base pixel-space velocity-discrepancy AD framework and codebase (NeurIPS 2026)
- [Unified Latents (UL)](https://arxiv.org/abs/2602.17270): joint encoder + diffusion prior ($\sigma_0$-linked ELBO bitrate) + diffusion decoder (Heek et al., 2026)
- [DiAD](https://arxiv.org/abs/2404.06008): latent-diffusion reconstruction on SD-VAE latents for unified multi-class AD (requires test-time decoding/reconstruction; relevant to the Appendix SD-VAE comparison)
- [UniAD](https://arxiv.org/abs/2206.03687), [MambaAD](https://arxiv.org/abs/2404.06564), [ViTAD](https://arxiv.org/abs/2312.07495): unified multi-class feature-reconstruction AD baselines using pretrained backbones (separate regime from our from-scratch study)

## Feasibility and risks
Feasibility is high: `ShengzheC/Flow-Mismatching` is lightweight (`train.py`, `evaluate.py`, and modular `flow_mismatching/`), `scoring.py` is channel-agnostic (`[1, C, H, W]`), the 4-stage `64×64` U-Net branch is already implemented in `train.py`, and all runs fit comfortably on a single RTX 4090 (24 GB).
- **Spatial downsampling vs. stochastic-texture smoothing:** Early results (`B1` vs. `B-128`) show that 4× downsampling explains most of the Image AUROC drop (`91.8% → 96.4/96.9%`), whereas UL's prior-regularized bottleneck still lowers Pixel AP on high-frequency stochastic textures (`carpet`, `wood`) even at `1×` resolution while boosting geometric objects (`screw`, `capsule`). `B-64` completes this curve directly.
- **Unconstrained latent scaling & posterior collapse:** Without a latent norm constraint, $\sigma_0$ is neutralized by `z_std` rescaling, while lowering $c_{\text{lf}}$ too far (`1.2`) triggers partial posterior collapse (`0.105` test bpd). Mapping this explicitly is a concrete technical finding rather than a hidden failure.
- **Honest empirical framing:** Rather than forcing a pretrained pivot to chase saturated I-AUROC numbers, this study provides a clean, confound-free analysis of where from-scratch UL latents genuinely help Flow Mismatching (geometric objects, faster convergence, controllable speed–accuracy trade-offs) and where pixel space remains superior (stochastic texture Pixel AP).

## Resolved decisions & next steps
- [x] Evaluate on both **MVTec-AD** and **MVTec-LOCO** (structural vs. logical splits).
- [x] Keep strictly **label-free unified modeling (`--no-class_cond`)** and **from-scratch training (zero pretrained encoders)** as the main study; move **Frozen SD-VAE (`A1`)** to an **Appendix**.
- [x] Commit to matched $K \times T \in \{1\times 1, 2\times 3, 4\times 5, 10\times 10\}$ online latency Pareto curves across `A0`, `B-128`, `B-64`, and `B1`.
- [ ] Run post-`step5_6a` rebuttal suite via `scripts/run_rebuttal.sh`: `B-128` OOD recon diag, `B-64` (`64×64×8`), `A0` continuation (`ep600` matched + `ep1500` converged), and 3-seed error bars (`seeds 1 & 2`).

## Discussion
- Methodological audit and initial negative/confound findings are documented in [Critique.md](Critique.md).
- Evaluation of a pretrained-anchored SD-VAE + Residual UL pivot—and the rebuttal explaining why we stayed strictly from scratch with SD-VAE in the appendix—is preserved in [sdvae_residualUL_pivot.md](sdvae_residualUL_pivot.md).
