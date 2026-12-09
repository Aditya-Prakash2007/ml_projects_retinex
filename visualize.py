"""CLI to generate research visualizations from actual model predictions and evaluation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config, resolve_path
from src.evaluation import (
    run_checkpoint_ablation,
    run_exposure_consistency_experiment,
    run_noise_stability_experiment,
)
from src.inference import EnhancementParams, enhance_image
from src.logging_utils import setup_logging
from src.model_loader import load_trained_model
from src.visualizations import (
    plot_ambiguity_diagram,
    plot_before_after_gallery,
    plot_evaluation_metrics,
    plot_model_decomposition_figure,
)
from retinex_v2 import find_images


def _load_json_if_exists(path: Path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Retinex research visualizations")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--input", default=None, help="Sample folder of low-light images")
    ap.add_argument("--out", default=None, help="Visualization output directory")
    ap.add_argument("--num-samples", type=int, default=4, help="Number of real sample images to visualize")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=resolve_path(log_cfg.get("log_file")) if log_cfg.get("log_file") else None,
    )

    viz_dir = resolve_path(args.out) if args.out else resolve_path(cfg.get("outputs", {}).get("viz_dir", "outputs/visualizations"))
    viz_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = resolve_path(cfg.get("outputs", {}).get("eval_dir", "outputs/evaluation"))

    # 1. Mathematical diagram of Retinex non-identifiability
    amb_path = plot_ambiguity_diagram(viz_dir / "01_retinex_ambiguity_diagram.png")
    print(f"Saved illustrative diagram: {amb_path}")

    # 2. Actual model decomposition & before/after gallery
    device_pref = args.device if args.device != "auto" else cfg.get("inference", {}).get("device", "auto")
    model, info, dev = load_trained_model(ckpt_path=args.ckpt, device=device_pref, config_path=args.config)
    inf_cfg = cfg.get("inference", {})
    preset = inf_cfg.get("presets", {}).get(inf_cfg.get("default_preset", "balanced"), {})
    params = EnhancementParams(
        brightness=float(preset.get("brightness", 0.25)),
        shadow_lift=float(preset.get("shadow_lift", 0.55)),
        color_strength=float(preset.get("color_strength", 0.85)),
        color_balance=bool(preset.get("color_balance", False)),
        border_padding=int(inf_cfg.get("border_padding", 16)),
        max_size=None,
    )

    sample_dir = resolve_path(args.input) if args.input else resolve_path(cfg.get("datasets", {}).get("sample_input", "IN_DIR"))
    sample_files = find_images(str(sample_dir))[: args.num_samples]
    gallery_items = []
    for idx, p in enumerate(sample_files, start=1):
        res = enhance_image(model, p, params=params)
        stem = Path(p).stem
        gallery_items.append((stem, res))
        decomp_path = plot_model_decomposition_figure(
            res,
            viz_dir / f"02_decomposition_{idx:02d}_{stem}.png",
            image_name=stem,
        )
        print(f"Saved model decomposition figure: {decomp_path}")

    if gallery_items:
        gal_path = plot_before_after_gallery(gallery_items, viz_dir / "03_before_after_gallery.png")
        print(f"Saved before/after gallery: {gal_path}")

    # 3. Quantitative evaluation plots (reuse cached evaluation JSONs if present, else compute)
    ds_cfg = cfg.get("datasets", {})
    ablation_rows = _load_json_if_exists(eval_dir / "checkpoint_ablation.json")
    if ablation_rows is None:
        ablation_rows = run_checkpoint_ablation(
            resolve_path(ds_cfg.get("lol_v1_eval_low", "LOL_dataset/eval15/low")),
            resolve_path(ds_cfg.get("lol_v1_eval_high", "LOL_dataset/eval15/high")),
            device=device_pref,
            params=params,
        )

    noise_rows = _load_json_if_exists(eval_dir / "noise_stability.json")
    if noise_rows is None:
        noise_rows = run_noise_stability_experiment(model, sample_dir, max_images=6, params=params)

    exp_rows = _load_json_if_exists(eval_dir / "exposure_consistency.json")
    if exp_rows is None:
        exp_rows = run_exposure_consistency_experiment(model, sample_dir, max_images=8, params=params)

    metrics_path = plot_evaluation_metrics(
        ablation_rows,
        noise_rows,
        exp_rows,
        viz_dir / "04_evaluation_metrics.png",
    )
    print(f"Saved evaluation metric plots: {metrics_path}")


if __name__ == "__main__":
    main()
