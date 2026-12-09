"""Single-image and batch inference pipeline for the trained RetinexLogNet model."""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.utils import save_image

from retinex_v2 import (
    EPS,
    RetinexLogNet,
    combine,
    log_img,
    normalize_illumination,
    prepare_reflectance,
    scale_reflectance,
    shadow_lift_to_gamma,
)

logger = logging.getLogger("retinex.inference")

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class EnhancementParams:
    """Inference enhancement parameters matching retinex_v2 conventions."""

    brightness: float = 0.25
    shadow_lift: float = 0.55
    color_strength: float = 0.85
    color_balance: bool = False
    border_padding: int = 16
    max_size: Optional[int] = None


@dataclass
class InferenceResult:
    """Outputs and diagnostics from a single image inference pass."""

    input_tensor: torch.Tensor
    enhanced_tensor: torch.Tensor
    reflectance_raw: torch.Tensor
    reflectance_scaled: torch.Tensor
    illumination_raw: torch.Tensor
    illumination_norm: torch.Tensor
    reconstructed_tensor: torch.Tensor
    log_reflectance: torch.Tensor
    log_illumination: torch.Tensor
    gain_map: torch.Tensor
    original_size: Tuple[int, int]  # (W, H)
    processed_size: Tuple[int, int]  # (W, H)
    elapsed_sec: float
    recon_mae_pixel: float
    recon_mae_log: float
    reflectance_std: float
    all_finite: bool


@dataclass
class BatchSummary:
    """Summary of a batch inference run."""

    total_files: int
    succeeded: int
    failed: int
    skipped: int
    total_elapsed_sec: float
    mean_elapsed_sec: float
    output_dir: Path
    records: List[Dict[str, Any]] = field(default_factory=list)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [1, C, H, W] or [C, H, W] tensor in [0, 1] to an RGB PIL image."""
    t = tensor.detach().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    arr = (t.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def normalize_map_for_display(tensor: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a tensor to [0, 1] for visualization."""
    t = tensor.detach()
    tmin = t.min()
    tmax = t.max()
    return (t - tmin) / (tmax - tmin + 1e-8)


def load_rgb_image(image_source: str | Path | Image.Image, max_size: Optional[int] = None) -> Tuple[Image.Image, Tuple[int, int]]:
    """Load and validate an RGB image, optionally capping the longest side."""
    if isinstance(image_source, Image.Image):
        img = ImageOps.exif_transpose(image_source).convert("RGB")
    else:
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as opened:
            opened.verify()
        with Image.open(path) as reopened:
            img = ImageOps.exif_transpose(reopened).convert("RGB")

    orig_size = img.size  # (W, H)
    if orig_size[0] < 4 or orig_size[1] < 4:
        raise ValueError(f"Image dimensions too small ({orig_size}); expected at least 4x4 pixels.")

    if max_size is not None and max(orig_size) > max_size:
        scale = float(max_size) / float(max(orig_size))
        new_w = max(32, int(round(orig_size[0] * scale)))
        new_h = max(32, int(round(orig_size[1] * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    return img, orig_size


def safe_decompose(
    model: RetinexLogNet,
    image_tensor: torch.Tensor,
    border_padding: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run RetinexLogNet in eval/inference mode with safe reflect padding."""
    if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected input shape [B, 3, H, W], got {tuple(image_tensor.shape)}.")

    _, _, h, w = image_tensor.shape
    pad = max(0, min(int(border_padding), h - 1, w - 1))

    model.eval()
    with torch.inference_mode():
        if pad > 0:
            padded = F.pad(image_tensor, (pad, pad, pad, pad), mode="reflect")
            log_r, log_l = model(padded)
            log_r = log_r[..., pad:-pad, pad:-pad]
            log_l = log_l[..., pad:-pad, pad:-pad]
        else:
            log_r, log_l = model(image_tensor)

        r_raw = torch.exp(log_r)
        l_raw = torch.exp(log_l)
        l_norm = normalize_illumination(l_raw)

    return r_raw, l_norm, l_raw, log_r, log_l


def run_inference_tensor(
    model: RetinexLogNet,
    image_tensor: torch.Tensor,
    params: Optional[EnhancementParams] = None,
    original_size: Optional[Tuple[int, int]] = None,
) -> InferenceResult:
    """Enhance a [1, 3, H, W] RGB tensor in [0, 1] using the trained RetinexLogNet."""
    cfg = params or EnhancementParams()
    dev = next(model.parameters()).device
    x = image_tensor.to(dev)
    h, w = x.shape[-2:]
    orig_sz = original_size if original_size is not None else (w, h)

    t0 = time.perf_counter()
    with torch.inference_mode():
        r_raw, l_norm, l_raw, log_r, log_l = safe_decompose(model, x, border_padding=cfg.border_padding)
        r_prep = prepare_reflectance(r_raw, cfg.color_balance, cfg.color_strength)
        r_scaled = scale_reflectance(r_prep, cfg.brightness)
        enhanced = combine(r_scaled, l_norm, cfg.shadow_lift)
        reconstructed = (r_raw * l_raw).clamp(0.0, 1.0)
        gain_map = l_norm.pow(shadow_lift_to_gamma(cfg.shadow_lift) - 1.0)
    elapsed = time.perf_counter() - t0

    tensors_to_check = (enhanced, r_raw, l_norm, reconstructed, log_r, log_l)
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in tensors_to_check)
    if not all_finite:
        raise FloatingPointError("Non-finite values detected in RetinexLogNet inference output.")

    recon_mae_pixel = float((reconstructed - x).abs().mean().item())
    recon_mae_log = float((log_r + log_l - log_img(x)).abs().mean().item())
    r_std = float(r_raw.std(dim=(2, 3)).mean().item())

    return InferenceResult(
        input_tensor=x.detach().cpu(),
        enhanced_tensor=enhanced.detach().cpu(),
        reflectance_raw=r_raw.detach().cpu(),
        reflectance_scaled=r_scaled.detach().cpu(),
        illumination_raw=l_raw.detach().cpu(),
        illumination_norm=l_norm.detach().cpu(),
        reconstructed_tensor=reconstructed.detach().cpu(),
        log_reflectance=log_r.detach().cpu(),
        log_illumination=log_l.detach().cpu(),
        gain_map=gain_map.detach().cpu(),
        original_size=orig_sz,
        processed_size=(w, h),
        elapsed_sec=elapsed,
        recon_mae_pixel=recon_mae_pixel,
        recon_mae_log=recon_mae_log,
        reflectance_std=r_std,
        all_finite=all_finite,
    )


def enhance_image(
    model: RetinexLogNet,
    image_source: str | Path | Image.Image,
    params: Optional[EnhancementParams] = None,
) -> InferenceResult:
    """Load an RGB image from path or PIL.Image and run enhancement."""
    cfg = params or EnhancementParams()
    pil_img, orig_size = load_rgb_image(image_source, max_size=cfg.max_size)
    tensor = TF.to_tensor(pil_img)[None]
    return run_inference_tensor(model, tensor, params=cfg, original_size=orig_size)


def save_comparison_figure(result: InferenceResult, out_path: str | Path, title: str = "") -> Path:
    """Save a side-by-side comparison (and decomposition strip) using matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    panels = [
        ("Input Low-Light", result.input_tensor),
        ("Enhanced Output", result.enhanced_tensor),
        ("Reflectance (R)", result.reflectance_scaled),
        ("Illumination (L)", result.illumination_norm.repeat(1, 3, 1, 1)),
        ("Reconstructed (R*L)", result.reconstructed_tensor),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0))
    for ax, (label, t) in zip(axes, panels):
        ax.imshow(t[0].permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_single_outputs(
    result: InferenceResult,
    output_dir: str | Path,
    stem: str,
    save_layers: bool = True,
    save_comparison: bool = True,
) -> Dict[str, Path]:
    """Save enhanced image, side-by-side comparison, and optional decomposition layers."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    enh_path = out / f"{stem}_enhanced.png"
    save_image(result.enhanced_tensor, enh_path)
    saved["enhanced"] = enh_path

    if save_comparison:
        sbs_path = out / f"{stem}_side_by_side.png"
        save_image(torch.cat([result.input_tensor, result.enhanced_tensor], dim=3), sbs_path)
        saved["side_by_side"] = sbs_path

        panel_path = out / f"{stem}_decomposition_panel.png"
        save_comparison_figure(result, panel_path, title=f"{stem} | recon_MAE={result.recon_mae_pixel:.4f}")
        saved["panel"] = panel_path

    if save_layers:
        layer_dir = out / f"{stem}_layers"
        layer_dir.mkdir(parents=True, exist_ok=True)
        layers = {
            "01_input.png": result.input_tensor,
            "02_reflectance.png": result.reflectance_scaled,
            "03_illumination.png": result.illumination_norm.repeat(1, 3, 1, 1),
            "04_reconstructed.png": result.reconstructed_tensor,
            "05_gain_map.png": normalize_map_for_display(result.gain_map).repeat(1, 3, 1, 1),
            "06_log_reflectance.png": normalize_map_for_display(result.log_reflectance),
            "07_log_illumination.png": normalize_map_for_display(result.log_illumination).repeat(1, 3, 1, 1),
        }
        for fname, tensor in layers.items():
            p = layer_dir / fname
            save_image(tensor, p)
            saved[fname] = p

    return saved


def discover_image_files(input_dir: str | Path, recursive: bool = True) -> List[Path]:
    """Discover candidate files in an input directory."""
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in iterator if p.is_file() and p.name != ".DS_Store"]
    return sorted(files)


def enhance_batch_folder(
    model: RetinexLogNet,
    input_dir: str | Path,
    output_dir: str | Path,
    params: Optional[EnhancementParams] = None,
    recursive: bool = True,
    save_comparisons: bool = False,
    limit: Optional[int] = None,
) -> BatchSummary:
    """Enhance a folder of images, preserving filenames and skipping corrupted/unsupported files."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_files = discover_image_files(in_root, recursive=recursive)
    if limit is not None:
        all_files = all_files[:limit]

    t_start = time.perf_counter()
    succeeded = 0
    failed = 0
    skipped = 0
    records: List[Dict[str, Any]] = []

    for path in all_files:
        rel = path.relative_to(in_root)
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            skipped += 1
            records.append(
                {
                    "file": str(rel),
                    "status": "skipped_unsupported",
                    "error": f"Unsupported extension '{path.suffix}'",
                }
            )
            continue

        try:
            result = enhance_image(model, path, params=params)
            # Preserve relative path & filename (output as .png to avoid lossy recompression artifacts,
            # or preserve exact filename stem + original suffix if png/jpg).
            dest_path = out_root / rel
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(result.enhanced_tensor, dest_path)

            if save_comparisons:
                comp_dir = out_root / "_comparisons"
                comp_dir.mkdir(parents=True, exist_ok=True)
                save_image(
                    torch.cat([result.input_tensor, result.enhanced_tensor], dim=3),
                    comp_dir / f"{rel.stem}_compare.png",
                )

            succeeded += 1
            records.append(
                {
                    "file": str(rel),
                    "status": "ok",
                    "output": str(dest_path),
                    "orig_w": result.original_size[0],
                    "orig_h": result.original_size[1],
                    "proc_w": result.processed_size[0],
                    "proc_h": result.processed_size[1],
                    "elapsed_sec": round(result.elapsed_sec, 4),
                    "recon_mae_pixel": round(result.recon_mae_pixel, 5),
                    "reflectance_std": round(result.reflectance_std, 5),
                    "error": "",
                }
            )
        except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as exc:
            failed += 1
            logger.warning("Skipping failed/corrupted image %s: %s", path, exc)
            records.append(
                {
                    "file": str(rel),
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    total_elapsed = time.perf_counter() - t_start
    mean_elapsed = total_elapsed / succeeded if succeeded > 0 else 0.0

    summary = BatchSummary(
        total_files=len(all_files),
        succeeded=succeeded,
        failed=failed,
        skipped=skipped,
        total_elapsed_sec=total_elapsed,
        mean_elapsed_sec=mean_elapsed,
        output_dir=out_root,
        records=records,
    )

    csv_path = out_root / "batch_summary.csv"
    fieldnames = [
        "file",
        "status",
        "output",
        "orig_w",
        "orig_h",
        "proc_w",
        "proc_h",
        "elapsed_sec",
        "recon_mae_pixel",
        "reflectance_std",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})

    json_path = out_root / "batch_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_files": summary.total_files,
                "succeeded": summary.succeeded,
                "failed": summary.failed,
                "skipped": summary.skipped,
                "total_elapsed_sec": round(summary.total_elapsed_sec, 4),
                "mean_elapsed_sec": round(summary.mean_elapsed_sec, 4),
                "records": records,
            },
            f,
            indent=2,
        )

    logger.info(
        "Batch inference complete: total=%d ok=%d failed=%d skipped=%d elapsed=%.2fs -> %s",
        summary.total_files,
        summary.succeeded,
        summary.failed,
        summary.skipped,
        summary.total_elapsed_sec,
        out_root,
    )
    return summary
