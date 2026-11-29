"""Controlled 2-class (tile + screw) B-64 ablation testing UL decoder & latent compression fixes.

Arms (all strictly --no-class_cond, 128x128 input, seed=0, matched epochs & effective batch=32):
  1. A0_2cls       : Pixel-space Flow Mismatching (128x128x3, 6-stage 45.3M U-Net)
  2. UL_base       : Vanilla B-64 (8x64x64, diffusion decoder, sigmoid bias=4.0, c_lf=2.5)
  3. UL_fix1_nosig : Fix 1 only — diffusion decoder with bias=10.0 (removes high-freq sigmoid cutoff)
  4. UL_fix1_fix3  : Fix 1 + Fix 3 — diffusion decoder (bias=10.0) + per-channel std~1 anchor + per-image var balance
  5. UL_fix2_det   : Fix 2 only — train-only deterministic pixel+high-pass decoder (no x_t shortcut)
  6. UL_fix2_fix3  : Fix 2 + Fix 3 — deterministic L1+grad decoder + per-channel std~1 anchor + per-image var balance

At test time, ALL decoders are discarded; scoring uses the exact upstream Flow Mismatching engine,
plus latent diagnostics (1-NN patch anomaly survival, 2D FFT HF retention, per-channel std, OOD recon MSE).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flow_mismatching.data import NORM_STATS, TestDataset, TrainDataset
from flow_mismatching.metrics import class_summary, pixel_metrics
from flow_mismatching.optim import StableAdamW
from flow_mismatching.scoring import anomaly_heatmap, gaussian_smooth, image_score
from flow_mismatching.ul import (
    LN2,
    decoder_sigmoid_weight_fm_velocity,
    encode_with_fixed_noise,
    estimate_ul_bitrate_nats_per_dim,
    fm_prior_elbo_nats,
    sigma0_to_alpha_sigma,
    sigma0_to_fm_t1,
)
from flow_mismatching.ul_models import ULDiffusionDecoder, ULEncoder, _EncResBlock, _gn
from flow_mismatching.unet import UNetModel
from flow_mismatching.utils import denormalize, enable_tf32

CLASSES = ["tile", "screw"]


def _stratified_uniform(batch_size: int, low: float, high: float, device: torch.device) -> torch.Tensor:
    u = (torch.arange(batch_size, device=device, dtype=torch.float32) + torch.rand(batch_size, device=device)) / float(
        max(batch_size, 1)
    )
    return low + (high - low) * u


class DetPixelDecoder(nn.Module):
    """Train-only deterministic decoder D_det(z_0) -> x_hat (no x_t diffusion shortcut; bilinear upsampling)."""

    def __init__(self, latent_channels: int = 8, img_channels: int = 3, base_channels: int = 64, downsample: int = 2):
        super().__init__()
        self.downsample = int(downsample)
        num_up = int(round(math.log2(self.downsample)))
        self.stem = nn.Conv2d(latent_channels, base_channels, 3, padding=1)
        self.pre = nn.Sequential(_EncResBlock(base_channels, base_channels), _EncResBlock(base_channels, base_channels))
        ups = []
        for _ in range(num_up):
            ups.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(base_channels, base_channels, 3, padding=1),
                    _EncResBlock(base_channels, base_channels),
                    _EncResBlock(base_channels, base_channels),
                )
            )
        self.ups = nn.ModuleList(ups)
        self.head = nn.Sequential(_gn(base_channels), nn.SiLU(), nn.Conv2d(base_channels, img_channels, 3, padding=1))

    def forward(self, z_0: torch.Tensor) -> torch.Tensor:
        h = self.pre(self.stem(z_0))
        for up in self.ups:
            h = up(h)
        return self.head(h)


def spatial_grad_l1(x_hat: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    """Per-sample mean L1 error on horizontal and vertical 1st-order spatial gradients (high-pass detail)."""
    dx_hat = x_hat[:, :, :, 1:] - x_hat[:, :, :, :-1]
    dx_true = x_true[:, :, :, 1:] - x_true[:, :, :, :-1]
    dy_hat = x_hat[:, :, 1:, :] - x_hat[:, :, :-1, :]
    dy_true = x_true[:, :, 1:, :] - x_true[:, :, :-1, :]
    return 0.5 * ((dx_hat - dx_true).abs().mean(dim=(1, 2, 3)) + (dy_hat - dy_true).abs().mean(dim=(1, 2, 3)))


def build_b64_prior(in_channels: int = 8) -> UNetModel:
    return UNetModel(
        in_channels=in_channels,
        out_channels=in_channels,
        model_channels=64,
        num_res_blocks=2,
        channel_mult=(1, 2, 2, 4),
        attention_resolutions=(4, 8),
        dropout=0.05,
        num_head_channels=32,
        num_classes=None,
    )


def build_a0_unet() -> UNetModel:
    return UNetModel(
        in_channels=3,
        out_channels=3,
        model_channels=64,
        num_res_blocks=3,
        channel_mult=(1, 1, 2, 2, 4, 4),
        attention_resolutions=(4, 8, 16, 32),
        dropout=0.05,
        num_head_channels=32,
        num_classes=None,
    )


def hf_ratio(tensor_bchw: torch.Tensor) -> float:
    x = tensor_bchw.float()
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    fft = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    psd = fft.abs().pow(2).mean(dim=(0, 1))
    h, w = psd.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device) - h / 2.0,
        torch.arange(w, device=x.device) - w / 2.0,
        indexing="ij",
    )
    r = torch.sqrt(xx**2 + yy**2) / (h / 2.0)
    return float(psd[r > 0.35].sum().item() / (psd.sum().item() + 1e-12))


@torch.inference_mode()
def patch_1nn_probe(
    feat_train: torch.Tensor,
    feat_test: torch.Tensor,
    masks_test: np.ndarray,
    labels_test: np.ndarray,
    stride: int = 2,
    patch_k: int = 3,
    max_bank: int = 12000,
) -> Dict[str, float]:
    mu = feat_train.mean(dim=(0, 2, 3), keepdim=True)
    sd = feat_train.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-5)
    tr = (feat_train - mu) / sd
    te = (feat_test - mu) / sd

    def extract(x):
        unf = F.unfold(x, kernel_size=patch_k, padding=patch_k // 2, stride=stride)
        n, d, _ = unf.shape
        gh = (x.shape[2] + 2 * (patch_k // 2) - patch_k) // stride + 1
        gw = (x.shape[3] + 2 * (patch_k // 2) - patch_k) // stride + 1
        return unf.transpose(1, 2).reshape(n, gh, gw, d)

    p_tr = extract(tr).reshape(-1, tr.shape[1] * patch_k * patch_k)
    if p_tr.shape[0] > max_bank:
        g = torch.Generator(device=p_tr.device).manual_seed(0)
        idx = torch.randperm(p_tr.shape[0], generator=g, device=p_tr.device)[:max_bank]
        p_tr = p_tr[idx]
    p_te = extract(te)
    n_te, gh, gw, d = p_te.shape

    hmaps = []
    for i in range(n_te):
        q = p_te[i].reshape(-1, d)
        min_d = torch.cdist(q, p_tr).min(dim=1).values.reshape(1, 1, gh, gw)
        up = F.interpolate(min_d, size=(128, 128), mode="bilinear", align_corners=False)[0, 0]
        hmaps.append(up.cpu().numpy())
    hmaps = np.stack(hmaps)
    img_scores = np.array([h.max() for h in hmaps])
    return {
        "knn_i_auroc": float(roc_auc_score(labels_test, img_scores)),
        "knn_p_auroc": float(roc_auc_score(masks_test.ravel(), hmaps.ravel())),
        "knn_p_ap": float(average_precision_score(masks_test.ravel(), hmaps.ravel())),
    }


def train_and_eval_arm(
    arm: str,
    data_root: str,
    out_root: Path,
    epochs: int,
    batch_size: int,
    det_weight: float,
    var_weight: float,
    seed: int,
    device: torch.device,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = NORM_STATS["mvtec"]
    amp_dtype = torch.bfloat16

    train_ds = TrainDataset(data_root, CLASSES, 128, mean, std)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)

    is_ul = arm != "A0_2cls"
    sigma0 = 0.08
    t1 = sigma0_to_fm_t1(sigma0)
    alpha0, _ = sigma0_to_alpha_sigma(sigma0)
    img_dims = float(3 * 128 * 128)
    lat_dims = float(8 * 64 * 64)

    if not is_ul:
        prior = build_a0_unet().to(device)
        encoder = None
        decoder = None
        params = list(prior.parameters())
    else:
        encoder = ULEncoder(in_channels=3, latent_channels=8, base_channels=64, downsample=2, num_res_blocks=2, dropout=0.0).to(device)
        prior = build_b64_prior(in_channels=8).to(device)
        if arm in ("UL_base", "UL_fix1_nosig", "UL_fix1_fix3"):
            decoder = ULDiffusionDecoder(
                img_channels=3,
                latent_channels=8,
                downsample=2,
                cond_channels=16,
                model_channels=32,
                num_res_blocks=2,
                channel_mult=(1, 2, 2, 4),
                attention_resolutions=(8,),
                dropout=0.05,
                num_head_channels=32,
                num_classes=None,
            ).to(device)
        else:
            decoder = DetPixelDecoder(latent_channels=8, img_channels=3, base_channels=64, downsample=2).to(device)
        params = list(encoder.parameters()) + list(prior.parameters()) + list(decoder.parameters())

    optimizer = StableAdamW(params, lr=1e-4, betas=(0.9, 0.99), eps=1e-6, weight_decay=1e-4, amsgrad=True, update_clip=1.0)
    t_start = time.time()
    print(f"\n[{arm}] Training {epochs} epochs on {CLASSES} ({len(train_ds)} imgs, bs={batch_size})...", flush=True)

    for epoch in range(epochs):
        prior.train()
        if is_ul:
            encoder.train()
            decoder.train()
        prior_w = (0.1 + 0.9 * (epoch / 5.0)) if (is_ul and epoch < 5) else 1.0
        loss_sum = prior_sum = dec_sum = bpd_sum = zstd_sum = 0.0

        for x1, _ in loader:
            x1 = x1.to(device, non_blocking=True)
            bs = x1.shape[0]
            optimizer.zero_grad(set_to_none=True)

            if not is_ul:
                t = torch.rand(bs, device=device)
                x0 = torch.randn_like(x1)
                t_ = t.view(-1, 1, 1, 1)
                xt = (1.0 - t_) * x0 + t_ * x1
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = F.mse_loss(prior(xt, t, extra={}), x1 - x0)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach())
            else:
                t_z = _stratified_uniform(bs, 1e-4, t1 - 1e-4, device)
                eps_z = torch.randn((bs, 8, 64, 64), device=device, dtype=x1.dtype)
                eps_z0 = torch.randn((bs, 8, 64, 64), device=device, dtype=x1.dtype)

                with torch.autocast("cuda", dtype=amp_dtype):
                    z_clean = encoder(x1)
                    t_z_v = t_z.view(-1, 1, 1, 1)
                    z_t = (1.0 - t_z_v) * eps_z + t_z_v * z_clean
                    v_z_pred = prior(z_t, t_z, extra={})
                    prior_nats = fm_prior_elbo_nats(v_z_pred, z_clean - eps_z, t_z, t1)
                    loss_prior = (prior_nats / img_dims).mean()

                    z_0 = encode_with_fixed_noise(z_clean, sigma0=sigma0, noise=eps_z0)

                    if arm in ("UL_base", "UL_fix1_nosig", "UL_fix1_fix3"):
                        dec_bias = 4.0 if arm == "UL_base" else 10.0
                        t_x = _stratified_uniform(bs, 1e-3, 1.0 - 1e-3, device)
                        eps_x = torch.randn_like(x1)
                        t_x_v = t_x.view(-1, 1, 1, 1)
                        x_t = (1.0 - t_x_v) * eps_x + t_x_v * x1
                        v_x_pred = decoder(x_t, t_x, z_0, extra={})
                        dec_sq = (v_x_pred.float() - (x1.float() - eps_x.float())).pow(2).flatten(1).sum(dim=1)
                        dec_w = decoder_sigmoid_weight_fm_velocity(t_x, bias=dec_bias, loss_factor=2.5)
                        per_img_dec = dec_w * dec_sq / img_dims
                        if arm == "UL_fix1_fix3":
                            img_s = x1.float().std(dim=(2, 3)).mean(dim=1).clamp(min=0.15).detach()
                            inv_var = 1.0 / (img_s * img_s)
                            inv_var = inv_var / inv_var.mean()
                            loss_dec = (inv_var * per_img_dec).mean()
                            ch_std = z_clean.float().std(dim=(0, 2, 3)).clamp(min=1e-4)
                            loss_var = var_weight * torch.log(ch_std).pow(2).mean()
                        else:
                            loss_dec = per_img_dec.mean()
                            loss_var = torch.zeros((), device=device)
                    else:
                        x_hat = decoder(z_0).float()
                        x_f = x1.float()
                        per_img_err = (x_hat - x_f).abs().mean(dim=(1, 2, 3)) + 1.0 * spatial_grad_l1(x_hat, x_f)
                        if arm == "UL_fix2_fix3":
                            # Per-image variance balancing so low-contrast textures get equal weight.
                            img_s = x_f.std(dim=(2, 3)).mean(dim=1).clamp(min=0.15).detach()
                            inv_s = 1.0 / img_s
                            inv_s = inv_s / inv_s.mean()
                            loss_dec = det_weight * (inv_s * per_img_err).mean()
                            # Per-channel std ~ 1.0 anchor (prevents channel collapse & sigma0 scale cheating).
                            ch_std = z_clean.float().std(dim=(0, 2, 3)).clamp(min=1e-4)
                            loss_var = var_weight * torch.log(ch_std).pow(2).mean()
                        else:
                            loss_dec = det_weight * per_img_err.mean()
                            loss_var = torch.zeros((), device=device)

                    loss = prior_w * loss_prior + loss_dec + loss_var

                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach())
                prior_sum += float(loss_prior.detach())
                dec_sum += float(loss_dec.detach())
                bpd_sum += float((prior_nats / (LN2 * lat_dims)).mean().detach())
                zstd_sum += float(z_clean.detach().float().std())

        n_st = max(len(loader), 1)
        if (epoch + 1) in (1, 50, 100, 200, epochs):
            dt = (time.time() - t_start) / 60.0
            if not is_ul:
                print(f"  [{arm}] ep {epoch+1:3d}/{epochs} | loss {loss_sum/n_st:.4f} | {dt:.1f} min", flush=True)
            else:
                print(
                    f"  [{arm}] ep {epoch+1:3d}/{epochs} | loss {loss_sum/n_st:.4f} "
                    f"(pri {prior_sum/n_st:.4f}, dec {dec_sum/n_st:.4f}) | bpd {bpd_sum/n_st:.3f} | "
                    f"z_std {zstd_sum/n_st:.3f} | {dt:.1f} min",
                    flush=True,
                )

    train_min = (time.time() - t_start) / 60.0
    arm_dir = out_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    # Save lightweight checkpoint.
    ckpt_payload = {"arm": arm, "epochs": epochs, "train_min": train_min, "model": prior.state_dict()}
    if is_ul:
        ckpt_payload["encoder"] = encoder.state_dict()
        ckpt_payload["decoder"] = decoder.state_dict()
    torch.save(ckpt_payload, arm_dir / "ckpt.pt")

    # ---- Evaluation (decoder DISCARDED for FM scoring!) ----
    prior.eval()
    if is_ul:
        encoder.eval()
        decoder.eval()

    results = {"arm": arm, "epochs": epochs, "train_min": train_min, "classes": {}}

    for cname in CLASSES:
        tr_c = TrainDataset(data_root, [cname], 128, mean, std)
        te_c = TestDataset(data_root, cname, 128, mean, std)

        # Collect train & test images
        tr_xs = torch.stack([tr_c[i][0] for i in range(min(60, len(tr_c)))], dim=0).to(device)
        te_items = [te_c[i] for i in range(len(te_c))]
        te_xs = torch.stack([it[0] for it in te_items], dim=0).to(device)
        te_masks = np.stack([it[1][0].numpy().astype(np.uint8) for it in te_items])
        te_labels = np.array([int(it[2]) for it in te_items])

        with torch.inference_mode():
            if is_ul:
                tr_feat = encoder(tr_xs).float()
                te_feat = encoder(te_xs).float()
                ch_std = te_feat.std(dim=(0, 2, 3)).cpu().numpy().tolist()
                sp_std = float(te_feat.std(dim=(2, 3)).mean().item())
                hfr = hf_ratio(te_feat)
                knn = patch_1nn_probe(tr_feat, te_feat, te_masks, te_labels, stride=2)
            else:
                tr_feat, te_feat = tr_xs, te_xs
                ch_std = te_feat.std(dim=(0, 2, 3)).cpu().numpy().tolist()
                sp_std = float(te_feat.std(dim=(2, 3)).mean().item())
                hfr = hf_ratio(te_feat)
                knn = patch_1nn_probe(tr_feat, te_feat, te_masks, te_labels, stride=4)

        # Flow Mismatching scoring (10x10, min) — aligned t1 (and t1=1.0 for UL)
        fm_scores = {}
        t1_list = [1.0] if not is_ul else [t1, 1.0]
        for t1_eval in t1_list:
            gen = torch.Generator(device=device).manual_seed(0)
            scores_l, hmaps_l, per_img_l, lats = [], [], [], []
            for i in range(len(te_items)):
                x_i = te_xs[i : i + 1]
                torch.cuda.synchronize()
                t0_p = time.perf_counter()
                with torch.inference_mode():
                    s_in = encoder(x_i).float() if is_ul else x_i
                hm = anomaly_heatmap(
                    prior,
                    s_in,
                    num_paths=10,
                    num_steps=10,
                    power=2.0,
                    aggregation="min",
                    class_idx=None,
                    t_range=(0.0, t1_eval),
                    amp_dtype=amp_dtype,
                    generator=gen,
                    output_size=(128, 128),
                )
                hm = gaussian_smooth(hm, 9, 3.0)
                sc = image_score(hm, 0.01, 0.5)
                torch.cuda.synchronize()
                if i > 0:
                    lats.append((time.perf_counter() - t0_p) * 1000.0)
                hm_np = hm.cpu().numpy()
                hmaps_l.append(hm_np)
                scores_l.append(sc)
                per_img_l.append(pixel_metrics(te_masks[i], hm_np))

            summ = class_summary(te_labels.tolist(), scores_l, te_masks, np.stack(hmaps_l), per_img_l)["pooled"]
            tag = "t1_aligned" if (is_ul and t1_eval < 0.99) else "t1_1.0"
            fm_scores[tag] = {**summ, "ms": float(np.mean(lats))}

        # Balanced OOD recon & test bitrate diagnostic for UL arms
        diag = {}
        if is_ul:
            gen_b = torch.Generator(device=device).manual_seed(0)
            n_bpds, a_bpds = [], []
            mse_n_px, mse_a_px, psnr_n, psnr_a = [], [], [], []
            norm_idxs = [i for i, l in enumerate(te_labels) if l == 0][:15]
            anom_idxs = [i for i, l in enumerate(te_labels) if l == 1][:25]
            with torch.inference_mode():
                for i in norm_idxs + anom_idxs:
                    z_i = te_feat[i : i + 1]
                    nats_d = estimate_ul_bitrate_nats_per_dim(
                        prior, z_i, sigma0=sigma0, num_paths=4, num_steps=8, amp_dtype=amp_dtype, generator=gen_b
                    )
                    (n_bpds if te_labels[i] == 0 else a_bpds).append(nats_d / LN2)
                    z0_i = encode_with_fixed_noise(z_i, sigma0=sigma0)
                    if arm in ("UL_base", "UL_fix1_nosig", "UL_fix1_fix3"):
                        x_rec = decoder.sample(z0_i, img_shape=(128, 128), steps=20, amp_dtype=amp_dtype)[0].float()
                    else:
                        x_rec = decoder(z0_i)[0].float()
                    orig_rgb = denormalize(te_xs[i].float(), mean, std)
                    rec_rgb = denormalize(x_rec, mean, std)
                    px_mse = (orig_rgb - rec_rgb).pow(2).mean(dim=0)
                    psnr = -10.0 * float(np.log10(max(float(px_mse.mean()), 1e-10)))
                    if te_labels[i] == 0:
                        psnr_n.append(psnr)
                    else:
                        psnr_a.append(psnr)
                        m_b = torch.from_numpy(te_masks[i]).to(device) > 0
                        if m_b.any():
                            mse_a_px.append(float(px_mse[m_b].mean()))
                        if (~m_b).any():
                            mse_n_px.append(float(px_mse[~m_b].mean()))
            diag = {
                "normal_bpd": float(np.mean(n_bpds)),
                "anomalous_bpd": float(np.mean(a_bpds)),
                "recon_psnr_normal_db": float(np.mean(psnr_n)),
                "recon_psnr_anom_db": float(np.mean(psnr_a)),
                "recon_mse_anom_to_norm_ratio": float(np.mean(mse_a_px) / max(np.mean(mse_n_px), 1e-10)),
            }

        results["classes"][cname] = {
            "fm": fm_scores,
            "knn": knn,
            "hf_frac": hfr,
            "spatial_std": sp_std,
            "ch_std": [round(v, 3) for v in ch_std],
            "diag": diag,
        }
        primary = fm_scores["t1_aligned"] if "t1_aligned" in fm_scores else fm_scores["t1_1.0"]
        print(
            f"  [{arm}] {cname:5s} | FM I-AUC={100*primary['image_auroc']:5.1f} P-AUC={100*primary['pixel_auroc']:5.1f} "
            f"P-AP={100*primary['pixel_ap']:5.1f} AUPRO={100*primary['pixel_aupro']:5.1f} ({primary['ms']:.1f}ms) | "
            f"1NN P-AP={100*knn['knn_p_ap']:4.1f} | HF={hfr:.3f} | "
            + (f"bpd={diag['normal_bpd']:.2f} OOD_ratio={diag['recon_mse_anom_to_norm_ratio']:.2f}x" if diag else "pixel"),
            flush=True,
        )

    with open(arm_dir / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/srv/linuxdata/Ted/Projects/08-unified-latents-flow-mismatching/data/mvtec")
    parser.add_argument("--output_dir", default="/srv/linuxdata/Ted/Projects/08-unified-latents-flow-mismatching/results/ablation_ul_fixes_2cls")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--det_weight", type=float, default=10.0)
    parser.add_argument("--var_weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["UL_base", "UL_fix1_nosig", "UL_fix1_fix3", "UL_fix2_det", "UL_fix2_fix3", "A0_2cls"],
    )
    args = parser.parse_args()

    enable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_res = {}
    for arm in args.arms:
        all_res[arm] = train_and_eval_arm(
            arm=arm,
            data_root=args.data_root,
            out_root=out_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            det_weight=args.det_weight,
            var_weight=args.var_weight,
            seed=args.seed,
            device=device,
        )

    with open(out_root / "all_summary.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n=== ALL ARMS COMPLETE -> {out_root / 'all_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
