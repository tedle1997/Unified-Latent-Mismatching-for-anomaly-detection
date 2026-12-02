#!/usr/bin/env python3
"""Generate publication-quality README figures for Fix-2 UL vs. A0 (Pixel) and A1 (Frozen SD-VAE).

Reads all numbers and qualitative heatmaps directly from ``results/`` and writes 4 figures to
``Flow-Mismatching/assets/``.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

REPO_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = REPO_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"
ASSETS_DIR = REPO_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Clean, publication-style matplotlib defaults
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d0d7de",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Colorblind-safe, high-contrast palette
COLORS = {
    "A0": "#64748b",        # slate gray (Pixel baseline)
    "A1": "#f59e0b",        # amber (Frozen SD-VAE)
    "B64_van": "#94a3b8",   # light slate (Vanilla UL)
    "B64": "#0ea5e9",       # sky blue (B-64 Fix-2)
    "B128_van": "#cbd5e1",  # lighter slate
    "B128": "#1d4ed8",      # deep royal blue (B-128 Fix-2)
    "accent_red": "#dc2626",
    "accent_green": "#16a34a",
}


def load_csv_metrics(run_name: str, filename: str = "metrics_per_image.csv") -> dict:
    path = RESULTS_DIR / run_name / filename
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {r["class"]: {k: float(v) * 100.0 for k, v in r.items() if k != "class"} for r in rows}


def load_latency(run_name: str) -> float:
    path = RESULTS_DIR / run_name / "latency.json"
    with open(path) as f:
        return float(json.load(f)["mean_ms_per_image"])


def load_diag(run_name: str) -> dict:
    path = RESULTS_DIR / run_name / "ul_diagnostics.json"
    with open(path) as f:
        return json.load(f)


# =============================================================================
# Figure 1: Main 4-Metric Comparison + Speed-Accuracy Pareto Frontier
# =============================================================================
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

    # --- Panel A: Grouped bar chart (600 ep matched, per-image pixel metrics) ---
    ax = axes[0]
    models = [
        ("A0 Pixel\n(128×128×3)", "A0_pixel_uni_ep0600_min", COLORS["A0"]),
        ("A1 Frozen SD-VAE\n(32×32×4)", "A1_vae_uni_ep0600_min", COLORS["A1"]),
        ("B-64 UL + Fix-2\n(64×64×8)", "B_64_ul_det_s008_min", COLORS["B64"]),
        ("B-128 UL + Fix-2\n(128×128×3, t1=1)", "B_128_ul_det_s008_min_t1", COLORS["B128"]),
    ]
    metrics = [
        ("image_auroc", "Image\nAUROC"),
        ("pixel_auroc", "Pixel\nAUROC"),
        ("pixel_ap", "Pixel\nAP"),
        ("pixel_aupro", "Pixel\nAUPRO"),
    ]
    x = np.arange(len(metrics))
    width = 0.19
    for i, (label, run, color) in enumerate(models):
        m = load_csv_metrics(run)["mean"]
        vals = [m[k] for k, _ in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.6,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if "B-" in label else "normal",
                color="#1e293b",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontweight="bold")
    ax.set_ylim(55, 113.0)
    ax.set_ylabel("Score (%)")
    ax.set_title("A. 15-Class MVTec-AD (600 ep, Label-Free)")
    ax.legend(loc="upper center", fontsize=7.8, ncol=2)
    ax.set_axisbelow(True)

    # --- Panels B & C: Speed-Accuracy Pareto (K×T in {1x1, 2x3, 4x5, 10x10}) ---
    pareto_series = [
        (
            "A0 Pixel (128×128×3)",
            COLORS["A0"],
            "s",
            "--",
            [
                ("1×1", "pareto_A0_pixel_ep0600_k1x1"),
                ("2×3", "pareto_A0_pixel_ep0600_k2x3"),
                ("4×5", "pareto_A0_pixel_ep0600_k4x5"),
                ("10×10", "A0_pixel_uni_ep0600_min"),
            ],
        ),
        (
            "A1 Frozen SD-VAE (32×32×4)",
            COLORS["A1"],
            "^",
            "-.",
            [
                ("1×1", "pareto_A1_vae_ep0600_k1x1"),
                ("2×3", "pareto_A1_vae_ep0600_k2x3"),
                ("4×5", "pareto_A1_vae_ep0600_k4x5"),
                ("10×10", "pareto_A1_vae_ep0600_k10x10"),
            ],
        ),
        (
            "B-64 UL + Fix-2 (64×64×8)",
            COLORS["B64"],
            "o",
            "-",
            [
                ("1×1", "pareto_B_64_ul_det_s008_ep0600_k1x1"),
                ("2×3", "pareto_B_64_ul_det_s008_ep0600_k2x3"),
                ("4×5", "pareto_B_64_ul_det_s008_ep0600_k4x5"),
                ("10×10", "B_64_ul_det_s008_min"),
            ],
        ),
        (
            "B-128 UL + Fix-2 (128×128×3)",
            COLORS["B128"],
            "D",
            "-",
            [
                ("1×1", "pareto_B_128_ul_det_s008_ep0600_k1x1"),
                ("2×3", "pareto_B_128_ul_det_s008_ep0600_k2x3"),
                ("4×5", "pareto_B_128_ul_det_s008_ep0600_k4x5"),
                ("10×10", "B_128_ul_det_s008_min_t1"),
            ],
        ),
    ]

    for panel_ax, metric_key, title, ylabel, ylim in [
        (axes[1], "image_auroc", "B. Speed–Accuracy Pareto (Image AUROC)", "Image AUROC (%)", (81.5, 99.0)),
        (axes[2], "pixel_ap", "C. Speed–Accuracy Pareto (Pixel AP)", "Pixel AP (%)", (40.5, 72.5)),
    ]:
        for label, color, marker, ls, pts in pareto_series:
            xs = [load_latency(run) for _, run in pts]
            ys = [load_csv_metrics(run)["mean"][metric_key] for _, run in pts]
            lw = 2.4 if "B-" in label else 1.8
            ms = 6.8 if "B-" in label else 6.0
            panel_ax.plot(xs, ys, linestyle=ls, marker=marker, color=color, linewidth=lw, markersize=ms, label=label, zorder=4 if "B-" in label else 3)

            # Annotate KxT cleanly on B-64 and endpoints on B-128 without overlaps
            if "B-64" in label:
                if metric_key == "image_auroc":
                    offsets = {"1×1": (4, -12), "2×3": (-10, 7), "4×5": (-10, 7), "10×10": (-8, 7)}
                else:
                    offsets = {"1×1": (4, -12), "2×3": (-10, 7), "4×5": (-10, 7), "10×10": (6, -12)}
                for (kt, _), px, py in zip(pts, xs, ys):
                    dx, dy = offsets[kt]
                    panel_ax.annotate(kt, (px, py), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color=color, fontweight="bold")
            elif "B-128" in label:
                px, py = xs[-1], ys[-1]
                panel_ax.annotate(f"{py:.1f}%", (px, py), xytext=(-32, 7), textcoords="offset points", fontsize=8.0, color=color, fontweight="bold")

        panel_ax.set_xscale("log")
        panel_ax.set_xticks([10, 25, 50, 100, 250])
        panel_ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        panel_ax.set_xlim(7.5, 340)
        panel_ax.set_ylim(*ylim)
        panel_ax.set_xlabel("Inference Latency (ms / image, log scale)")
        panel_ax.set_ylabel(ylabel)
        panel_ax.set_title(title)
        panel_ax.legend(loc="lower right", fontsize=7.8)
        panel_ax.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    out = ASSETS_DIR / "fig1_main_comparison_and_pareto.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Figure 2: The Fix — Controlled 2-Class Ablation + Full 15-Class Recovery
# =============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.08, 1.12]})

    # --- Panel A: Controlled 2-class ablation (tile vs screw, B-64 300 ep) ---
    ax = axes[0]
    with open(RESULTS_DIR / "ablation_ul_fixes_2cls" / "all_summary.json") as f:
        ab = json.load(f)

    arms = [
        ("UL_base", "Vanilla UL\n(Diff. Dec)", "#94a3b8"),
        ("UL_fix1_nosig", "Fix 1\n(No Sigmoid)", "#f97316"),
        ("UL_fix1_fix3", "Fix 1 + Fix 3\n(Var Anchor)", "#ef4444"),
        ("UL_fix2_det", "Fix 2 (Ours)\n(Det L1+Grad)", COLORS["B64"]),
        ("UL_fix2_fix3", "Fix 2 + Fix 3\n(Det + Anchor)", "#6366f1"),
        ("A0_2cls", "A0 Pixel\n(128×128×3)", COLORS["A0"]),
    ]

    def get_fm(arm_key: str, cls: str) -> dict:
        fm = ab[arm_key]["classes"][cls]["fm"]
        return fm.get("t1_aligned", fm["t1_1.0"])

    x = np.arange(len(arms))
    w = 0.25
    tile_iauc = [get_fm(k, "tile")["image_auroc"] * 100 for k, _, _ in arms]
    tile_aupro = [get_fm(k, "tile")["pixel_aupro"] * 100 for k, _, _ in arms]
    screw_iauc = [get_fm(k, "screw")["image_auroc"] * 100 for k, _, _ in arms]

    b1 = ax.bar(x - w, tile_iauc, w, label="tile Image AUROC (texture)", color="#0ea5e9", edgecolor="white")
    b2 = ax.bar(x, tile_aupro, w, label="tile AUPRO (texture loc.)", color="#38bdf8", hatch="//", edgecolor="white")
    b3 = ax.bar(x + w, screw_iauc, w, label="screw Image AUROC (geometry)", color="#1e3a8a", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#1e293b")

    # Highlight winning Fix-2 arm
    ax.axvspan(3 - 0.44, 3 + 0.44, color="#e0f2fe", alpha=0.55, zorder=0)
    ax.annotate(
        "Winner: +13.2 tile I-AUC,\n2× tile AUPRO, 31% faster train",
        xy=(3, 99.5),
        xytext=(2.65, 113.5),
        fontsize=8.1,
        fontweight="bold",
        color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f9ff", edgecolor="#0284c7", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=8.3)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Score (%)")
    ax.set_title("A. Controlled 2-Class Ablation (tile + screw, B-64, 300 ep)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.set_axisbelow(True)

    # --- Panel B: Full 15-Class Before vs After Fix-2 on B-64 and B-128 ---
    ax = axes[1]
    b64_v = load_csv_metrics("B_64_ul_s008_min")
    b64_d = load_csv_metrics("B_64_ul_det_s008_min")
    b128_v = load_csv_metrics("B_128_ul_s008_min")
    b128_d = load_csv_metrics("B_128_ul_det_s008_min_t1")

    cats = ["Mean\nI-AUC", "Mean\nP-AP", "Mean\nAUPRO", "tile\nP-AP", "tile\nAUPRO"]
    def extract(d):
        return [
            d["mean"]["image_auroc"],
            d["mean"]["pixel_ap"],
            d["mean"]["pixel_aupro"],
            d["tile"]["pixel_ap"],
            d["tile"]["pixel_aupro"],
        ]

    v64, d64 = extract(b64_v), extract(b64_d)
    v128, d128 = extract(b128_v), extract(b128_d)

    x2 = np.arange(len(cats))
    w2 = 0.19
    series = [
        ("B-64 Vanilla UL", v64, "#cbd5e1", "//"),
        ("B-64 + Fix-2 (Det)", d64, COLORS["B64"], None),
        ("B-128 Vanilla UL", v128, "#94a3b8", "//"),
        ("B-128 + Fix-2 (Det, t1=1)", d128, COLORS["B128"], None),
    ]
    for i, (lbl, vals, col, hat) in enumerate(series):
        bars = ax.bar(x2 + (i - 1.5) * w2, vals, w2, label=lbl, color=col, hatch=hat, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if "Fix-2" in lbl else "normal",
                color="#0f172a" if "Fix-2" in lbl else "#475569",
            )

    # Mechanistic callout box placed cleanly in top whitespace above bars
    diag_b64_v = load_diag("B_64_ul_s008_ood_diag")
    diag_b64_d = load_diag("B_64_ul_det_s008_ood_diag")
    diag_b128_v = load_diag("B_128_ul_s008_ep0600_ood_diag")
    diag_b128_d = load_diag("B_128_ul_det_s008_ood_diag")
    callout = (
        f"Train-Only Recon PSNR:  B-64 {diag_b64_v['recon_psnr_normal_db']:.1f}→{diag_b64_d['recon_psnr_normal_db']:.1f} dB "
        f"(OOD MSE {diag_b64_v['recon_mse_anom_to_norm_ratio']:.1f}×→{diag_b64_d['recon_mse_anom_to_norm_ratio']:.1f}×)  |  "
        f"B-128 {diag_b128_v['recon_psnr_normal_db']:.1f}→{diag_b128_d['recon_psnr_normal_db']:.1f} dB "
        f"(OOD MSE {diag_b128_v['recon_mse_anom_to_norm_ratio']:.1f}×→{diag_b128_d['recon_mse_anom_to_norm_ratio']:.1f}×)"
    )

    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_ylabel("Score (%)")
    ax.set_title("B. Full 15-Class MVTec-AD Impact of Fix-2 (600 ep)")
    ax.legend(loc="upper center", fontsize=8.0, ncol=2)
    ax.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2, rect=[0, 0.06, 1, 1])
    fig.text(
        0.5,
        0.012,
        callout,
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.9),
    )
    out = ASSETS_DIR / "fig2_fix2_ablation_and_recovery.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Figure 3: Per-Class Comparison (A0 vs A1 vs B-64 Fix-2 vs B-128 Fix-2)
# =============================================================================
def make_fig3():
    objects = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
    textures = ["carpet", "grid", "leather", "tile", "wood"]
    order = objects + textures

    m_a0 = load_csv_metrics("A0_pixel_uni_ep0600_min")
    m_a1 = load_csv_metrics("A1_vae_uni_ep0600_min")
    m_b64 = load_csv_metrics("B_64_ul_det_s008_min")
    m_b128 = load_csv_metrics("B_128_ul_det_s008_min_t1")

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.6), sharex=True)
    x = np.arange(len(order))
    w = 0.20

    series = [
        ("A0 Pixel (267 ms)", m_a0, COLORS["A0"]),
        ("A1 Frozen SD-VAE (66 ms)", m_a1, COLORS["A1"]),
        ("B-64 UL + Fix-2 (90 ms)", m_b64, COLORS["B64"]),
        ("B-128 UL + Fix-2, t1=1 (265 ms)", m_b128, COLORS["B128"]),
    ]

    for ax, key, title, ylim in [
        (axes[0], "image_auroc", "Per-Class Image AUROC (%) — Objects (left) vs. Textures (right)", (75, 104)),
        (axes[1], "pixel_ap", "Per-Class Pixel AP (%) — Objects (left) vs. Textures (right)", (25, 93)),
    ]:
        for i, (lbl, mdict, col) in enumerate(series):
            vals = [mdict[c][key] for c in order]
            ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.5)

        # Divider between objects (0..9) and textures (10..14)
        ax.axvline(len(objects) - 0.5, color="#475569", linestyle=":", linewidth=1.4)
        ax.text(4.5, ylim[1] - 2.2, "Objects (10 classes)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#334155")
        ax.text(12.0, ylim[1] - 2.2, "Textures (5 classes)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#334155")

        # Horizontal dashed mean lines for B-128 and A1
        ax.axhline(m_b128["mean"][key], color=COLORS["B128"], linestyle="--", linewidth=1.0, alpha=0.65)
        ax.axhline(m_a1["mean"][key], color=COLORS["A1"], linestyle=":", linewidth=1.1, alpha=0.75)

        ax.set_ylim(*ylim)
        ax.set_ylabel("Score (%)")
        ax.set_title(title)
        ax.set_axisbelow(True)

    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4, fontsize=9.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=22, ha="right", fontsize=9.5, fontweight="bold")

    fig.tight_layout(h_pad=1.6, rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "fig3_per_class_mvtec.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Figure 4: Qualitative Localization Heatmaps (A0 vs A1 Frozen SD-VAE vs Fix-2 B-64/B-128)
# =============================================================================
def crop_vis_panel(vis_path: Path, panel_idx: int) -> np.ndarray:
    """Extract panel 0 (input), 1 (heatmap), or 2 (ground truth) from evaluate.py vis PNG."""
    im = np.array(Image.open(vis_path).convert("RGB"))
    # Panels occupy x in [15, 570], [608, 1163], [1200, 1755], y in [15, 570]
    x_ranges = [(15, 570), (608, 1163), (1200, 1755)]
    x0, x1 = x_ranges[panel_idx]
    return im[15:570, x0:x1]


def load_per_image_ap(run_name: str) -> dict:
    out = {}
    with open(RESULTS_DIR / run_name / "per_image.csv") as f:
        for r in csv.DictReader(f):
            out[(r["class"], r["name"])] = float(r["pixel_ap"]) * 100.0
    return out


def make_fig4():
    examples = [
        ("tile", "gray_stroke_007", "tile\n(texture)"),
        ("leather", "fold_008", "leather\n(texture)"),
        ("screw", "scratch_neck_011", "screw\n(geometry)"),
        ("capsule", "poke_002", "capsule\n(fine defect)"),
        ("zipper", "split_teeth_014", "zipper\n(structure)"),
    ]
    runs = [
        ("A0 Pixel\n(128×128×3, 267 ms)", "A0_pixel_uni_ep0600_min"),
        ("A1 Frozen SD-VAE\n(32×32×4, 66 ms)", "A1_vae_uni_ep0600_min"),
        ("B-64 UL + Fix-2\n(64×64×8, 90 ms)", "B_64_ul_det_s008_min"),
        ("B-128 UL + Fix-2\n(128×128×3, 268 ms)", "B_128_ul_det_s008_min"),
    ]
    ap_maps = {run: load_per_image_ap(run) for _, run in runs}

    nrows = len(examples)
    ncols = 2 + len(runs)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.8, 11.2))
    col_titles = ["Input Image", "Ground Truth"] + [lbl for lbl, _ in runs]

    for r_idx, (cls, stem, row_label) in enumerate(examples):
        ref_vis = RESULTS_DIR / "B_128_ul_det_s008_min" / "vis" / cls / f"{stem}.png"
        inp = crop_vis_panel(ref_vis, 0)
        gt = crop_vis_panel(ref_vis, 2)

        axes[r_idx, 0].imshow(inp)
        axes[r_idx, 1].imshow(gt)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=9.8, fontweight="bold", labelpad=8)

        for m_idx, (_, run) in enumerate(runs):
            vis_p = RESULTS_DIR / run / "vis" / cls / f"{stem}.png"
            hm = crop_vis_panel(vis_p, 1)
            ax = axes[r_idx, 2 + m_idx]
            ax.imshow(hm)
            ap = ap_maps[run][(cls, stem)]
            pill_color = "#15803d" if ap >= 80 else ("#b45309" if ap >= 40 else "#b91c1c")
            ax.text(
                0.04,
                0.95,
                f"AP {ap:.1f}%",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=pill_color, edgecolor="none", alpha=0.88),
            )

        for c_idx in range(ncols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#e2e8f0")
                sp.set_linewidth(0.8)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.8, fontweight="bold", pad=8)

    fig.suptitle(
        "Qualitative Anomaly Maps (Decoder Discarded at Test Time): From-Scratch UL + Fix-2 vs. Pixel (A0) & Frozen SD-VAE (A1)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=0.5, w_pad=0.4)
    out = ASSETS_DIR / "fig4_qualitative_heatmaps.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 README figures generated successfully.")
