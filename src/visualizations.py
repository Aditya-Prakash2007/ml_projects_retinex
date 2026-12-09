"""Research visualizations for Retinex decomposition, ambiguity theory, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import compute_non_identifiability_data
from src.inference import InferenceResult


def plot_model_decomposition_figure(
    result: InferenceResult,
    out_path: str | Path,
    image_name: str = "sample",
) -> Path:
    """
    Generate a 2x3 research figure from ACTUAL trained model outputs:
    Input, Enhanced, Reflectance R, Illumination L, Reconstructed (R*L), and Residual |I - R*L|.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    inp = result.input_tensor[0].permute(1, 2, 0).clamp(0, 1).numpy()
    enh = result.enhanced_tensor[0].permute(1, 2, 0).clamp(0, 1).numpy()
    refl = result.reflectance_scaled[0].permute(1, 2, 0).clamp(0, 1).numpy()
    illum = result.illumination_norm[0, 0].clamp(0, 1).numpy()
    recon = result.reconstructed_tensor[0].permute(1, 2, 0).clamp(0, 1).numpy()
    residual = np.abs(inp - recon).mean(axis=2)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    panels = [
        (axes[0, 0], inp, "1. Original Low-Light Input (I)", None),
        (axes[0, 1], enh, "2. Enhanced Output (Model Prediction)", None),
        (axes[0, 2], refl, f"3. Reflectance Map R (std={result.reflectance_std:.3f})", None),
        (axes[1, 0], illum, "4. Illumination Map L (12x12 Smooth Grid)", "inferno"),
        (axes[1, 1], recon, f"5. Reconstructed I_hat = R_raw * L_raw", None),
        (axes[1, 2], residual, f"6. Reconstruction Residual |I - I_hat| (MAE={result.recon_mae_pixel:.4f})", "viridis"),
    ]
    for ax, arr, title, cmap in panels:
        if cmap:
            im = ax.imshow(arr, cmap=cmap)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.imshow(arr)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"[Actual Trained Model Output] RetinexLogNet Decomposition — {image_name}",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_before_after_gallery(
    items: Sequence[tuple[str, InferenceResult]],
    out_path: str | Path,
) -> Path:
    """Create a multi-image before/after comparison gallery from actual model predictions."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original Input (I)", "Enhanced Output", "Reflectance (R)", "Illumination (L)"]
    for idx, (name, res) in enumerate(items):
        imgs = [
            (res.input_tensor[0].permute(1, 2, 0).clamp(0, 1).numpy(), None),
            (res.enhanced_tensor[0].permute(1, 2, 0).clamp(0, 1).numpy(), None),
            (res.reflectance_scaled[0].permute(1, 2, 0).clamp(0, 1).numpy(), None),
            (res.illumination_norm[0, 0].clamp(0, 1).numpy(), "inferno"),
        ]
        for c, (arr, cmap) in enumerate(imgs):
            ax = axes[idx, c]
            ax.imshow(arr, cmap=cmap)
            if idx == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(name, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("[Actual Trained Model Output] Before & After Gallery", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ambiguity_diagram(out_path: str | Path) -> Path:
    """
    Create a mathematical visualization demonstrating Retinex decomposition ambiguity:
    i = r + l = (r - c(x)) + (l + c(x)) = (r - c0) + (l + c0).
    Explicitly marked as an Illustrative Mathematical Diagram.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = compute_non_identifiability_data()
    m = data["metrics"]

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5))
    rows = [
        (
            "True Decomposition (r, l)",
            data["r_true"],
            data["l_true"],
            data["r_true"] + data["l_true"],
            f"TV(r)={m['true']['tv_r']:.4f}\nSmooth2(l)={m['true']['smooth2_l']:.2e}",
        ),
        (
            "Spatially Shifted (r - c(x), l + c(x))",
            data["r_spatial"],
            data["l_spatial"],
            data["r_spatial"] + data["l_spatial"],
            f"TV(r)={m['spatial_gauge']['tv_r']:.4f} (higher)\nSmooth2(l)={m['spatial_gauge']['smooth2_l']:.2e}",
        ),
        (
            "Global Scale Shift (r - 0.5, l + 0.5)",
            data["r_const"],
            data["l_const"],
            data["r_const"] + data["l_const"],
            f"TV(r)={m['constant_gauge']['tv_r']:.4f} (identical)\nSmooth2(l)={m['constant_gauge']['smooth2_l']:.2e}",
        ),
    ]

    for row_idx, (label, r_arr, l_arr, i_arr, stats_text) in enumerate(rows):
        for col_idx, (arr, title) in enumerate(
            [(r_arr, "Log Reflectance (r)"), (l_arr, "Log Illumination (l)"), (i_arr, "Log Image (i = r + l)")]
        ):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(arr, cmap="coolwarm")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if row_idx == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=9.5, fontweight="bold")
            if col_idx == 2:
                ax.text(
                    0.03,
                    0.05,
                    stats_text,
                    transform=ax.transAxes,
                    fontsize=8.5,
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.65, pad=3),
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "[Illustrative Mathematical Diagram] Non-Identifiability of I = R ⊙ L (i = r + l)\n"
        "All 3 rows produce the exact same image i; priors (TV(r), Smooth2(l)) reject c(x) up to a global constant",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_evaluation_metrics(
    ablation_rows: List[Dict[str, Any]],
    noise_rows: List[Dict[str, Any]],
    exposure_rows: List[Dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot actual experimental metrics: checkpoint ablation, noise stability, and exposure consistency."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Checkpoint ablation on LOL eval15
    ax1 = axes[0]
    labels = [r["checkpoint"].replace("checkpoints_", "").replace(".pth", "") for r in ablation_rows]
    psnrs = [r["PSNR"] for r in ablation_rows]
    ssims = [r["SSIM"] for r in ablation_rows]
    x = np.arange(len(labels))
    bars = ax1.bar(x, psnrs, color="#2b6cb0", alpha=0.85, label="PSNR (dB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("PSNR (dB)", color="#2b6cb0")
    ax1.set_title("Existing Checkpoint Ablation (LOL eval15)", fontsize=10.5, fontweight="bold")
    for bar, s_val in zip(bars, ssims):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{bar.get_height():.2f}\n(S:{s_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax1.set_ylim(0, max(psnrs) * 1.18 if psnrs else 25)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Noise stability
    ax2 = axes[1]
    sigmas = [r["sigma"] for r in noise_rows]
    r_diffs = [r["mean_abs_R_diff"] for r in noise_rows]
    l_diffs = [r["mean_abs_L_diff"] for r in noise_rows]
    ax2.plot(sigmas, r_diffs, marker="o", label="|R_noisy - R_clean|", color="#c53030")
    ax2.plot(sigmas, l_diffs, marker="s", label="|L_noisy - L_clean|", color="#2f855a")
    ax2.set_xlabel("Gaussian Noise Std (sigma)")
    ax2.set_ylabel("Mean Absolute Deviation")
    ax2.set_title("Stability Under Additive Noise", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # 3. Exposure scaling consistency
    ax3 = axes[2]
    ks = [r["scale_k"] for r in exposure_rows]
    exp_r = [r["mean_abs_R_diff"] for r in exposure_rows]
    exp_lvar = [r["var_logL_diff"] for r in exposure_rows]
    ax3.plot(ks, exp_r, marker="o", label="|R(I) - R(kI)|", color="#805ad5")
    ax3.plot(ks, exp_lvar, marker="^", label="Var(l(kI) - l(I))", color="#d69e2e")
    ax3.set_xlabel("Exposure Factor k (I' = kI)")
    ax3.set_ylabel("Deviation")
    ax3.set_title("Exposure Scaling Consistency", fontsize=10.5, fontweight="bold")
    ax3.legend(fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("[Actual Trained Model Evaluation] Quantitative & Theoretical Experiments", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
