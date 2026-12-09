"""CLI entry point for single-image and batch low-light image enhancement."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config, resolve_path
from src.inference import (
    EnhancementParams,
    enhance_batch_folder,
    enhance_image,
    save_single_outputs,
)
from src.logging_utils import setup_logging
from src.model_loader import load_trained_model


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--ckpt", default=None, help="Path to trained checkpoint (default from config.yaml)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device selection")
    parser.add_argument("--preset", default=None, choices=["natural", "balanced", "bright"], help="Enhancement preset")
    parser.add_argument("--brightness", type=float, default=None, help="Brightness scale [0..1]")
    parser.add_argument("--shadow-lift", type=float, default=None, help="Shadow lift [0..0.95]")
    parser.add_argument("--color-strength", type=float, default=None, help="Color strength [0..1.5]")
    parser.add_argument("--color-balance", choices=["on", "off"], default=None, help="Gray-world color balance")
    parser.add_argument("--border-padding", type=int, default=None, help="Reflect padding pixels (0=off)")
    parser.add_argument("--max-size", type=int, default=None, help="Optional longest-side resize cap (default: preserve)")


def _build_params(args: argparse.Namespace, cfg: dict) -> EnhancementParams:
    inf_cfg = cfg.get("inference", {})
    preset_name = args.preset or inf_cfg.get("default_preset", "balanced")
    preset = inf_cfg.get("presets", {}).get(preset_name, {})

    return EnhancementParams(
        brightness=args.brightness if args.brightness is not None else float(preset.get("brightness", 0.25)),
        shadow_lift=args.shadow_lift if args.shadow_lift is not None else float(preset.get("shadow_lift", 0.55)),
        color_strength=args.color_strength if args.color_strength is not None else float(preset.get("color_strength", 0.85)),
        color_balance=(
            args.color_balance == "on"
            if args.color_balance is not None
            else bool(preset.get("color_balance", False))
        ),
        border_padding=args.border_padding if args.border_padding is not None else int(inf_cfg.get("border_padding", 16)),
        max_size=args.max_size if args.max_size is not None else inf_cfg.get("max_size", None),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="RetinexLogNet Inference CLI (uses existing trained weights)")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_single = sp.add_parser("single", help="Enhance a single low-light RGB image")
    p_single.add_argument("--input", required=True, help="Path to input low-light image")
    p_single.add_argument("--out", default=None, help="Output directory")
    p_single.add_argument("--no-layers", action="store_true", help="Skip saving individual R/L layer PNGs")
    p_single.add_argument("--no-comparison", action="store_true", help="Skip saving side-by-side comparison")
    _add_common_args(p_single)

    p_batch = sp.add_parser("batch", help="Enhance all images in a folder")
    p_batch.add_argument("--input", required=True, help="Input directory containing images")
    p_batch.add_argument("--out", default=None, help="Output directory")
    p_batch.add_argument("--non-recursive", action="store_true", help="Only process top-level files")
    p_batch.add_argument("--save-comparisons", action="store_true", help="Save side-by-side comparisons in _comparisons/")
    p_batch.add_argument("--limit", type=int, default=None, help="Optional limit on number of files")
    _add_common_args(p_batch)

    args = ap.parse_args()
    cfg = load_config(args.config)
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=resolve_path(log_cfg.get("log_file")) if log_cfg.get("log_file") else None,
    )

    device_pref = args.device if args.device != "auto" else cfg.get("inference", {}).get("device", "auto")
    model, info, dev = load_trained_model(ckpt_path=args.ckpt, device=device_pref, config_path=args.config)
    params = _build_params(args, cfg)

    print(
        f"Loaded {info.path.name} (sha256={info.sha256_prefix}, strict={info.strict_compatible}) on {dev}"
    )

    if args.cmd == "single":
        out_dir = resolve_path(args.out) if args.out else resolve_path(cfg.get("outputs", {}).get("inference_dir", "outputs/inference"))
        in_path = Path(args.input)
        res = enhance_image(model, in_path, params=params)
        saved = save_single_outputs(
            res,
            out_dir,
            stem=in_path.stem,
            save_layers=not args.no_layers,
            save_comparison=not args.no_comparison,
        )
        print(
            f"Enhanced {in_path.name} ({res.original_size[0]}x{res.original_size[1]} -> "
            f"{res.processed_size[0]}x{res.processed_size[1]}) in {res.elapsed_sec:.3f}s | "
            f"recon_MAE={res.recon_mae_pixel:.4f} | R_std={res.reflectance_std:.4f}"
        )
        for k, v in saved.items():
            print(f"  [{k}] {v}")

    elif args.cmd == "batch":
        out_dir = resolve_path(args.out) if args.out else resolve_path(cfg.get("outputs", {}).get("batch_dir", "outputs/batch"))
        summary = enhance_batch_folder(
            model,
            input_dir=args.input,
            output_dir=out_dir,
            params=params,
            recursive=not args.non_recursive,
            save_comparisons=args.save_comparisons,
            limit=args.limit,
        )
        print(
            f"Batch summary: total={summary.total_files}, succeeded={summary.succeeded}, "
            f"failed={summary.failed}, skipped={summary.skipped}, "
            f"total_time={summary.total_elapsed_sec:.2f}s (avg {summary.mean_elapsed_sec:.3f}s/img)"
        )
        print(f"Saved outputs and batch_summary.csv/.json to {summary.output_dir}")


if __name__ == "__main__":
    main()
