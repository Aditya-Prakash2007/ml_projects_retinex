"""Baseline comparison framework for Retinex low-light enhancement methods."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from retinex_v2 import find_images, psnr, ssim
from src.evaluation import _try_init_lpips, _try_init_niqe

BASELINE_METHODS: List[Dict[str, str]] = [
    {"slug": "ours", "name": "Ours (RetinexLogNet)", "type": "Self-Supervised Retinex (Trained Weights)"},
    {"slug": "retinexnet", "name": "RetinexNet", "type": "Paired Retinex Decomposition (BMVC 2018)"},
    {"slug": "zero_dce", "name": "Zero-DCE", "type": "Zero-Reference Curve Estimation (CVPR 2020)"},
    {"slug": "enlightengan", "name": "EnlightenGAN", "type": "Unpaired Adversarial Enhancement (TIP 2021)"},
    {"slug": "sci", "name": "SCI", "type": "Self-Calibrated Illumination (CVPR 2022)"},
    {"slug": "ruas", "name": "RUAS", "type": "Retinex Unrolling Architecture Search (CVPR 2021)"},
    {"slug": "retinexformer", "name": "Retinexformer", "type": "One-Stage Retinex Transformer (ICCV 2023)"},
    {"slug": "pairlie", "name": "PairLIE", "type": "Paired Low-Light Instance Enhancement (CVPR 2023)"},
]


def _match_stem(path: str | Path) -> str:
    return Path(path).stem.split("_enhanced")[0]


def evaluate_baseline_suite(
    method_dirs: Dict[str, str | Path],
    gt_dir: Optional[str | Path] = None,
    compute_niqe: bool = False,
    compute_lpips: bool = True,
    device: str = "cpu",
    out_dir: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate all registered baselines whose output directories are supplied and non-empty.
    Methods without predictions on disk are explicitly recorded as 'not_available' without guessing.
    """
    dev = torch.device(device)
    lpips_fn = _try_init_lpips(dev) if (gt_dir and compute_lpips) else None
    niqe_fn = _try_init_niqe(dev) if compute_niqe else None

    gt_map: Dict[str, Path] = {}
    if gt_dir is not None and Path(gt_dir).exists():
        gt_map = {_match_stem(p): Path(p) for p in find_images(str(gt_dir))}

    rows: List[Dict[str, Any]] = []
    for entry in BASELINE_METHODS:
        slug = entry["slug"]
        pred_dir = method_dirs.get(slug)
        if pred_dir is None or not Path(pred_dir).exists():
            rows.append(
                {
                    "method": entry["name"],
                    "slug": slug,
                    "category": entry["type"],
                    "status": "not_available (no prediction folder provided)",
                    "n": 0,
                    "PSNR": "n/a",
                    "SSIM": "n/a",
                    "LPIPS": "n/a",
                    "NIQE": "n/a",
                }
            )
            continue

        pred_map = {_match_stem(p): Path(p) for p in find_images(str(pred_dir))}
        if not pred_map:
            rows.append(
                {
                    "method": entry["name"],
                    "slug": slug,
                    "category": entry["type"],
                    "status": "not_available (folder empty)",
                    "n": 0,
                    "PSNR": "n/a",
                    "SSIM": "n/a",
                    "LPIPS": "n/a",
                    "NIQE": "n/a",
                }
            )
            continue

        psnr_vals, ssim_vals, lpips_vals, niqe_vals = [], [], [], []
        n_eval = len(pred_map)

        if gt_map:
            common = sorted(set(pred_map) & set(gt_map))
            n_eval = len(common)
            for k in common:
                x = TF.to_tensor(Image.open(pred_map[k]).convert("RGB"))[None].to(dev)
                y = TF.to_tensor(Image.open(gt_map[k]).convert("RGB"))[None].to(dev)
                if x.shape != y.shape:
                    x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
                psnr_vals.append(psnr(x, y))
                ssim_vals.append(ssim(x, y))
                if lpips_fn is not None:
                    with torch.inference_mode():
                        lpips_vals.append(float(lpips_fn(x * 2.0 - 1.0, y * 2.0 - 1.0).item()))

        if niqe_fn is not None:
            for p in pred_map.values():
                x = TF.to_tensor(Image.open(p).convert("RGB"))[None].to(dev)
                niqe_vals.append(float(niqe_fn(x)))

        rows.append(
            {
                "method": entry["name"],
                "slug": slug,
                "category": entry["type"],
                "status": "evaluated",
                "n": n_eval,
                "PSNR": round(float(np.mean(psnr_vals)), 4) if psnr_vals else "n/a",
                "SSIM": round(float(np.mean(ssim_vals)), 4) if ssim_vals else "n/a",
                "LPIPS": round(float(np.mean(lpips_vals)), 4) if lpips_vals else "n/a",
                "NIQE": round(float(np.mean(niqe_vals)), 4) if niqe_vals else "n/a",
            }
        )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "baseline_comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out / "baseline_comparison.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

    return rows
