"""Evaluation metrics, dataset auditing, and research experiments for RetinexLogNet."""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from retinex_v2 import RetinexLogNet, find_images, log_img, make_signals, psnr, smooth2, ssim, tv
from src.config import get_project_root, resolve_path
from src.inference import EnhancementParams, run_inference_tensor
from src.model_loader import discover_checkpoints, load_trained_model

logger = logging.getLogger("retinex.evaluation")


def _try_init_lpips(dev: torch.device):
    try:
        import lpips

        return lpips.LPIPS(net="alex").to(dev).eval()
    except Exception as exc:
        logger.info("LPIPS unavailable (%s). Reporting 'n/a'.", type(exc).__name__)
        return None


def _try_init_niqe(dev: torch.device):
    try:
        import pyiqa

        return pyiqa.create_metric("niqe", device=dev)
    except Exception as exc:
        logger.info("NIQE unavailable (%s). Reporting 'n/a'.", type(exc).__name__)
        return None


def audit_datasets(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Inspect configured dataset paths and report availability without fabricating missing sets."""
    root = get_project_root()
    ds_cfg = cfg.get("datasets", {})
    entries = [
        ("LOL v1 (eval15 paired test)", ds_cfg.get("lol_v1_eval_low"), "paired_test"),
        ("LOL v1 (our485 paired train - not used for retraining)", ds_cfg.get("lol_v1_train_low"), "paired_train"),
        ("ExDark (unpaired low-light)", ds_cfg.get("exdark"), "unpaired"),
        ("Sample IN_DIR (unpaired test)", ds_cfg.get("sample_input"), "unpaired"),
        ("LOL v2 (paired)", ds_cfg.get("lol_v2_low"), "paired_test"),
        ("MIT-Adobe FiveK (paired)", ds_cfg.get("fivek_low"), "paired_test"),
        ("SICE (multi-exposure sequences)", ds_cfg.get("sice"), "multi_exposure"),
    ]
    for name, val in (ds_cfg.get("unpaired_benchmarks") or {}).items():
        entries.append((f"Unpaired benchmark ({name.upper()})", val, "unpaired"))

    report: List[Dict[str, Any]] = []
    for label, rel_path, role in entries:
        p = resolve_path(rel_path, root) if rel_path else None
        exists = bool(p is not None and p.exists())
        count = len(find_images(str(p))) if exists else 0
        report.append(
            {
                "dataset": label,
                "role": role,
                "path": str(p) if p else "not_configured",
                "available": exists and count > 0,
                "image_count": count,
            }
        )
    return report


def _load_pair_tensors(low_path: str | Path, high_path: str | Path, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    x = TF.to_tensor(Image.open(low_path).convert("RGB"))[None].to(dev)
    y = TF.to_tensor(Image.open(high_path).convert("RGB"))[None].to(dev)
    if x.shape != y.shape:
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return x, y


def evaluate_paired_dataset(
    model: RetinexLogNet,
    low_dir: str | Path,
    high_dir: str | Path,
    params: Optional[EnhancementParams] = None,
    max_images: Optional[int] = None,
    compute_lpips: bool = True,
) -> Dict[str, Any]:
    """Evaluate trained model on a paired dataset (e.g., LOL eval15)."""
    low_root = Path(low_dir)
    high_root = Path(high_dir)
    if not low_root.exists() or not high_root.exists():
        raise FileNotFoundError(f"Paired dataset directory missing: low={low_root}, high={high_root}")

    dev = next(model.parameters()).device
    low_files = find_images(str(low_root))
    if max_images is not None:
        low_files = low_files[:max_images]

    lpips_fn = _try_init_lpips(dev) if compute_lpips else None

    psnr_vals, ssim_vals, lpips_vals = [], [], []
    recon_mae_px, recon_mae_log, tv_r_vals, smooth2_l_vals, r_std_vals = [], [], [], [], []
    per_image: List[Dict[str, Any]] = []

    for pl in low_files:
        rel = Path(pl).relative_to(low_root)
        ph = high_root / rel
        if not ph.exists():
            # Fallback match by stem
            matches = list(high_root.rglob(f"{Path(pl).stem}.*"))
            if not matches:
                continue
            ph = matches[0]

        x, y = _load_pair_tensors(pl, ph, dev)
        res = run_inference_tensor(model, x, params=params)
        enh_dev = res.enhanced_tensor.to(dev)

        p_val = psnr(enh_dev, y)
        s_val = ssim(enh_dev, y)
        l_val = None
        if lpips_fn is not None:
            with torch.inference_mode():
                l_val = float(lpips_fn(enh_dev * 2.0 - 1.0, y * 2.0 - 1.0).item())
            lpips_vals.append(l_val)

        tv_val = float(tv(res.log_reflectance).item())
        sm_val = float(smooth2(res.log_illumination).item())

        psnr_vals.append(p_val)
        ssim_vals.append(s_val)
        recon_mae_px.append(res.recon_mae_pixel)
        recon_mae_log.append(res.recon_mae_log)
        tv_r_vals.append(tv_val)
        smooth2_l_vals.append(sm_val)
        r_std_vals.append(res.reflectance_std)

        per_image.append(
            {
                "file": str(rel),
                "psnr": round(p_val, 4),
                "ssim": round(s_val, 4),
                "lpips": round(l_val, 4) if l_val is not None else "n/a",
                "recon_mae_pixel": round(res.recon_mae_pixel, 5),
                "recon_mae_log": round(res.recon_mae_log, 5),
                "tv_r": round(tv_val, 5),
                "smooth2_l": round(sm_val, 6),
                "r_std": round(res.reflectance_std, 5),
            }
        )

    if not per_image:
        raise RuntimeError(f"No matching image pairs found between {low_root} and {high_root}.")

    return {
        "n_pairs": len(per_image),
        "PSNR": round(float(np.mean(psnr_vals)), 4),
        "SSIM": round(float(np.mean(ssim_vals)), 4),
        "LPIPS": round(float(np.mean(lpips_vals)), 4) if lpips_vals else "n/a",
        "recon_mae_pixel": round(float(np.mean(recon_mae_px)), 5),
        "recon_mae_log": round(float(np.mean(recon_mae_log)), 5),
        "tv_r": round(float(np.mean(tv_r_vals)), 5),
        "smooth2_l": round(float(np.mean(smooth2_l_vals)), 6),
        "r_std": round(float(np.mean(r_std_vals)), 5),
        "per_image": per_image,
    }


def evaluate_unpaired_dataset(
    model: RetinexLogNet,
    image_dir: str | Path,
    params: Optional[EnhancementParams] = None,
    max_images: Optional[int] = 50,
    compute_niqe: bool = True,
) -> Dict[str, Any]:
    """Evaluate trained model on an unpaired dataset (ExDark, IN_DIR, LIME/DICM/NPE/MEF)."""
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"Unpaired dataset directory missing: {root}")

    dev = next(model.parameters()).device
    files = find_images(str(root))
    if max_images is not None:
        files = files[:max_images]

    niqe_fn = _try_init_niqe(dev) if compute_niqe else None
    niqe_vals = []
    recon_mae_px, recon_mae_log, tv_r_vals, smooth2_l_vals, r_std_vals = [], [], [], [], []
    used = 0

    for p in files:
        try:
            x = TF.to_tensor(Image.open(p).convert("RGB"))[None].to(dev)
        except Exception:
            continue
        res = run_inference_tensor(model, x, params=params)
        used += 1
        recon_mae_px.append(res.recon_mae_pixel)
        recon_mae_log.append(res.recon_mae_log)
        tv_r_vals.append(float(tv(res.log_reflectance).item()))
        smooth2_l_vals.append(float(smooth2(res.log_illumination).item()))
        r_std_vals.append(res.reflectance_std)
        if niqe_fn is not None:
            niqe_vals.append(float(niqe_fn(res.enhanced_tensor.to(dev))))

    return {
        "n_images": used,
        "NIQE": round(float(np.mean(niqe_vals)), 4) if niqe_vals else "n/a",
        "recon_mae_pixel": round(float(np.mean(recon_mae_px)), 5) if recon_mae_px else "n/a",
        "recon_mae_log": round(float(np.mean(recon_mae_log)), 5) if recon_mae_log else "n/a",
        "tv_r": round(float(np.mean(tv_r_vals)), 5) if tv_r_vals else "n/a",
        "smooth2_l": round(float(np.mean(smooth2_l_vals)), 6) if smooth2_l_vals else "n/a",
        "r_std": round(float(np.mean(r_std_vals)), 5) if r_std_vals else "n/a",
    }


def run_noise_stability_experiment(
    model: RetinexLogNet,
    image_dir: str | Path,
    sigmas: Sequence[float] = (0.0, 0.01, 0.03, 0.05, 0.10),
    max_images: int = 10,
    params: Optional[EnhancementParams] = None,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Measure decomposition and enhancement stability under additive Gaussian noise."""
    files = find_images(str(image_dir))[:max_images]
    if not files:
        raise FileNotFoundError(f"No images found in {image_dir} for noise stability test.")

    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows: List[Dict[str, Any]] = []

    clean_cache = []
    for p in files:
        x = TF.to_tensor(Image.open(p).convert("RGB"))[None].to(dev)
        clean_res = run_inference_tensor(model, x, params=params)
        clean_cache.append((x, clean_res))

    for sigma in sigmas:
        r_diffs, l_diffs, enh_psnrs, recon_maes = [], [], [], []
        for x, clean_res in clean_cache:
            if sigma == 0.0:
                x_noisy = x
            else:
                noise = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(dev) * sigma
                x_noisy = (x + noise).clamp(0.0, 1.0)
            noisy_res = run_inference_tensor(model, x_noisy, params=params)
            r_diffs.append(float((noisy_res.reflectance_raw - clean_res.reflectance_raw).abs().mean().item()))
            l_diffs.append(float((noisy_res.illumination_norm - clean_res.illumination_norm).abs().mean().item()))
            enh_psnrs.append(psnr(noisy_res.enhanced_tensor, clean_res.enhanced_tensor))
            recon_maes.append(noisy_res.recon_mae_pixel)

        rows.append(
            {
                "sigma": float(sigma),
                "n_images": len(clean_cache),
                "mean_abs_R_diff": round(float(np.mean(r_diffs)), 5),
                "mean_abs_L_diff": round(float(np.mean(l_diffs)), 5),
                "enh_psnr_vs_clean": round(float(np.mean(enh_psnrs)), 3) if sigma > 0 else "inf",
                "recon_mae_pixel": round(float(np.mean(recon_maes)), 5),
            }
        )
    return rows


def run_exposure_consistency_experiment(
    model: RetinexLogNet,
    image_dir: str | Path,
    scales: Sequence[float] = (0.7, 0.5, 0.3),
    max_images: int = 15,
    params: Optional[EnhancementParams] = None,
) -> List[Dict[str, Any]]:
    """Evaluate R invariance and L log-shift consistency under controlled exposure scaling I' = k * I."""
    files = find_images(str(image_dir))[:max_images]
    if not files:
        raise FileNotFoundError(f"No images found in {image_dir} for exposure consistency test.")

    dev = next(model.parameters()).device
    rows: List[Dict[str, Any]] = []
    base_cache = []
    for p in files:
        x = TF.to_tensor(Image.open(p).convert("RGB"))[None].to(dev)
        res_x = run_inference_tensor(model, x, params=params)
        base_cache.append((x, res_x))

    for k in scales:
        r_diffs, l_vars, shift_errs = [], [], []
        expected_shift = math.log(k)
        for x, res_x in base_cache:
            xk = (x * k).clamp(0.0, 1.0)
            res_k = run_inference_tensor(model, xk, params=params)
            r_diffs.append(float((res_x.reflectance_raw - res_k.reflectance_raw).abs().mean().item()))
            dl = res_k.log_illumination - res_x.log_illumination
            l_vars.append(float(dl.var().item()))
            shift_errs.append(float(abs(dl.mean().item() - expected_shift)))

        rows.append(
            {
                "scale_k": float(k),
                "expected_log_shift": round(expected_shift, 4),
                "n_images": len(base_cache),
                "mean_abs_R_diff": round(float(np.mean(r_diffs)), 5),
                "var_logL_diff": round(float(np.mean(l_vars)), 6),
                "mean_logL_shift_error": round(float(np.mean(shift_errs)), 5),
            }
        )
    return rows


def run_sice_multi_exposure_consistency(
    model: RetinexLogNet,
    sice_dir: Optional[str | Path],
    max_scenes: int = 20,
    params: Optional[EnhancementParams] = None,
) -> Dict[str, Any]:
    """Evaluate reflectance and illumination consistency across real SICE multi-exposure scenes."""
    if sice_dir is None or not Path(sice_dir).exists():
        return {
            "available": False,
            "reason": "SICE multi-exposure dataset is not present on disk.",
        }

    root = Path(sice_dir)
    scenes = [d for d in sorted(root.iterdir()) if d.is_dir()][:max_scenes]
    dev = next(model.parameters()).device
    r_diffs, l_vars = [], []
    evaluated_scenes = 0

    for scene in scenes:
        imgs = find_images(str(scene))
        if len(imgs) < 2:
            continue
        x1 = TF.to_tensor(Image.open(imgs[0]).convert("RGB"))[None].to(dev)
        x2 = TF.to_tensor(Image.open(imgs[-1]).convert("RGB"))[None].to(dev)
        if x1.shape != x2.shape:
            x2 = F.interpolate(x2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        res1 = run_inference_tensor(model, x1, params=params)
        res2 = run_inference_tensor(model, x2, params=params)
        r_diffs.append(float((res1.reflectance_raw - res2.reflectance_raw).abs().mean().item()))
        l_vars.append(float((res2.log_illumination - res1.log_illumination).var().item()))
        evaluated_scenes += 1

    if evaluated_scenes == 0:
        return {"available": False, "reason": f"No multi-image scene subfolders found under {root}."}

    return {
        "available": True,
        "n_scenes": evaluated_scenes,
        "mean_abs_R_diff": round(float(np.mean(r_diffs)), 5),
        "var_logL_diff": round(float(np.mean(l_vars)), 6),
    }


def run_checkpoint_ablation(
    low_dir: str | Path,
    high_dir: str | Path,
    device: str = "auto",
    params: Optional[EnhancementParams] = None,
) -> List[Dict[str, Any]]:
    """Compare all available existing checkpoints on a paired test set without retraining."""
    root = get_project_root()
    ckpts = discover_checkpoints()
    results: List[Dict[str, Any]] = []

    for ckpt in ckpts:
        model, info, _ = load_trained_model(ckpt, device=device, strict=True)
        metrics = evaluate_paired_dataset(model, low_dir, high_dir, params=params, compute_lpips=False)
        rel = str(ckpt.relative_to(root)) if ckpt.is_relative_to(root) else str(ckpt)
        results.append(
            {
                "checkpoint": rel,
                "sha256": info.sha256_prefix,
                "n_pairs": metrics["n_pairs"],
                "PSNR": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "recon_mae_pixel": metrics["recon_mae_pixel"],
                "recon_mae_log": metrics["recon_mae_log"],
                "tv_r": metrics["tv_r"],
                "smooth2_l": metrics["smooth2_l"],
                "r_std": metrics["r_std"],
            }
        )
    return results


def compute_non_identifiability_data() -> Dict[str, Any]:
    """Compute exact numerical demonstration of Retinex non-identifiability and prior separation."""
    r, l = make_signals()
    i = r + l
    n = r.shape[0]
    xs = torch.linspace(0, 1, n)
    x_grid, y_grid = torch.meshgrid(xs, xs, indexing="xy")
    c_spatial = 0.8 * torch.cos(math.pi * x_grid) * torch.cos(math.pi * y_grid)
    c_const = 0.5

    r_shift, l_shift = r - c_spatial, l + c_spatial
    r_const, l_const = r - c_const, l + c_const

    return {
        "r_true": r.numpy(),
        "l_true": l.numpy(),
        "i_true": i.numpy(),
        "c_spatial": c_spatial.numpy(),
        "r_spatial": r_shift.numpy(),
        "l_spatial": l_shift.numpy(),
        "r_const": r_const.numpy(),
        "l_const": l_const.numpy(),
        "metrics": {
            "true": {
                "recon_max_err": float((r + l - i).abs().max().item()),
                "tv_r": float(tv(r[None, None]).item()),
                "smooth2_l": float(smooth2(l[None, None]).item()),
            },
            "spatial_gauge": {
                "recon_max_err": float((r_shift + l_shift - i).abs().max().item()),
                "tv_r": float(tv(r_shift[None, None]).item()),
                "smooth2_l": float(smooth2(l_shift[None, None]).item()),
            },
            "constant_gauge": {
                "recon_max_err": float((r_const + l_const - i).abs().max().item()),
                "tv_r": float(tv(r_const[None, None]).item()),
                "smooth2_l": float(smooth2(l_const[None, None]).item()),
            },
        },
    }


def save_json_and_csv(data: Any, out_dir: str | Path, stem: str) -> Tuple[Path, Optional[Path]]:
    """Save evaluation dictionary/rows to JSON and (if tabular) CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    csv_path: Optional[Path] = None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        csv_path = out / f"{stem}.csv"
        fieldnames = list(data[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
    return json_path, csv_path
