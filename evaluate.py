"""CLI for running evaluations, research experiments, and baseline comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.baselines import evaluate_baseline_suite
from src.config import load_config, resolve_path
from src.evaluation import (
    audit_datasets,
    compute_non_identifiability_data,
    evaluate_paired_dataset,
    evaluate_unpaired_dataset,
    run_checkpoint_ablation,
    run_exposure_consistency_experiment,
    run_noise_stability_experiment,
    run_sice_multi_exposure_consistency,
    save_json_and_csv,
)
from src.inference import EnhancementParams, enhance_batch_folder
from src.logging_utils import setup_logging
from src.model_loader import load_trained_model


def _params_from_cfg(cfg: dict, preset_name: str | None = None) -> EnhancementParams:
    inf = cfg.get("inference", {})
    name = preset_name or inf.get("default_preset", "balanced")
    p = inf.get("presets", {}).get(name, {})
    return EnhancementParams(
        brightness=float(p.get("brightness", 0.25)),
        shadow_lift=float(p.get("shadow_lift", 0.55)),
        color_strength=float(p.get("color_strength", 0.85)),
        color_balance=bool(p.get("color_balance", False)),
        border_padding=int(inf.get("border_padding", 16)),
        max_size=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="RetinexLogNet Evaluation & Research Experiments CLI")
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--ckpt", default=None, help="Trained checkpoint path")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--preset", default=None, choices=["natural", "balanced", "bright"])
    ap.add_argument("--out", default=None, help="Output directory for evaluation reports")

    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("audit", help="Audit configured datasets and checkpoint inventory")

    p_paired = sp.add_parser("paired", help="Evaluate on paired low/high dataset (default: LOL eval15)")
    p_paired.add_argument("--low", default=None)
    p_paired.add_argument("--high", default=None)
    p_paired.add_argument("--max-images", type=int, default=None)

    p_unpaired = sp.add_parser("unpaired", help="Evaluate on unpaired dataset (default: ExDark sample or IN_DIR)")
    p_unpaired.add_argument("--input", default=None)
    p_unpaired.add_argument("--max-images", type=int, default=32)
    p_unpaired.add_argument("--niqe", action="store_true")

    p_research = sp.add_parser("research", help="Run all theoretical/experimental analyses on existing weights")
    p_research.add_argument("--sample-dir", default=None, help="Directory for noise & exposure consistency tests")
    p_research.add_argument("--max-images", type=int, default=15)

    p_base = sp.add_parser("baselines", help="Run baseline comparison framework on LOL eval15 (or custom GT)")
    p_base.add_argument("--low", default=None)
    p_base.add_argument("--high", default=None)
    p_base.add_argument("--niqe", action="store_true")
    p_base.add_argument("--baseline-dir", action="append", default=[], help="slug=path mapping, e.g. zero_dce=preds/zero_dce")

    sp.add_parser("all", help="Run dataset audit, paired LOL eval15, unpaired IN_DIR, research suite, and baselines")

    args = ap.parse_args()
    cfg = load_config(args.config)
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=resolve_path(log_cfg.get("log_file")) if log_cfg.get("log_file") else None,
    )

    out_dir = resolve_path(args.out) if args.out else resolve_path(cfg.get("outputs", {}).get("eval_dir", "outputs/evaluation"))
    out_dir.mkdir(parents=True, exist_ok=True)
    params = _params_from_cfg(cfg, args.preset)

    if args.cmd in ("audit", "all"):
        ds_report = audit_datasets(cfg)
        save_json_and_csv(ds_report, out_dir, "dataset_audit")
        print("=== Dataset Audit ===")
        for row in ds_report:
            status = f"AVAILABLE ({row['image_count']} imgs)" if row["available"] else "UNAVAILABLE"
            print(f"  {row['dataset']}: {status}")

    if args.cmd == "audit":
        return

    device_pref = args.device if args.device != "auto" else cfg.get("inference", {}).get("device", "auto")
    model, info, dev = load_trained_model(ckpt_path=args.ckpt, device=device_pref, config_path=args.config)
    print(f"Using checkpoint {info.path.name} (sha256={info.sha256_prefix}) on {dev}")

    ds_cfg = cfg.get("datasets", {})
    lol_low = resolve_path(getattr(args, "low", None) or ds_cfg.get("lol_v1_eval_low", "LOL_dataset/eval15/low"))
    lol_high = resolve_path(getattr(args, "high", None) or ds_cfg.get("lol_v1_eval_high", "LOL_dataset/eval15/high"))

    if args.cmd in ("paired", "all"):
        paired_res = evaluate_paired_dataset(
            model,
            lol_low,
            lol_high,
            params=params,
            max_images=getattr(args, "max_images", None),
        )
        save_json_and_csv(paired_res, out_dir, "paired_lol_eval15")
        save_json_and_csv(paired_res["per_image"], out_dir, "paired_lol_eval15_per_image")
        print("=== Paired Evaluation (LOL eval15) ===")
        for k in ("n_pairs", "PSNR", "SSIM", "LPIPS", "recon_mae_pixel", "recon_mae_log", "tv_r", "smooth2_l", "r_std"):
            print(f"  {k}: {paired_res[k]}")

    if args.cmd in ("unpaired", "all"):
        unpaired_dir = resolve_path(getattr(args, "input", None) or ds_cfg.get("sample_input", "IN_DIR"))
        unpaired_res = evaluate_unpaired_dataset(
            model,
            unpaired_dir,
            params=params,
            max_images=getattr(args, "max_images", 32),
            compute_niqe=getattr(args, "niqe", False),
        )
        save_json_and_csv(unpaired_res, out_dir, "unpaired_eval")
        print(f"=== Unpaired Evaluation ({unpaired_dir.name}) ===")
        for k, v in unpaired_res.items():
            print(f"  {k}: {v}")

    if args.cmd in ("research", "all"):
        sample_dir = resolve_path(getattr(args, "sample_dir", None) or ds_cfg.get("sample_input", "IN_DIR"))
        max_n = getattr(args, "max_images", 15)

        non_id = compute_non_identifiability_data()["metrics"]
        save_json_and_csv(non_id, out_dir, "theory_non_identifiability")

        noise_rows = run_noise_stability_experiment(model, sample_dir, max_images=min(max_n, 10), params=params)
        save_json_and_csv(noise_rows, out_dir, "noise_stability")

        exp_rows = run_exposure_consistency_experiment(model, sample_dir, max_images=max_n, params=params)
        save_json_and_csv(exp_rows, out_dir, "exposure_consistency")

        sice_res = run_sice_multi_exposure_consistency(model, resolve_path(ds_cfg.get("sice")), params=params)
        save_json_and_csv(sice_res, out_dir, "sice_consistency")

        ablation_rows = run_checkpoint_ablation(lol_low, lol_high, device=device_pref, params=params)
        save_json_and_csv(ablation_rows, out_dir, "checkpoint_ablation")

        print("=== Research Experiments Complete ===")
        print("  Non-identifiability metrics:", json.dumps(non_id))
        print("  Noise stability rows:", len(noise_rows))
        print("  Exposure consistency rows:", len(exp_rows))
        print("  SICE multi-exposure:", json.dumps(sice_res))
        print("  Checkpoint ablation:")
        for row in ablation_rows:
            print(f"    {row['checkpoint']}: PSNR={row['PSNR']} SSIM={row['SSIM']} recon_MAE={row['recon_mae_pixel']}")

    if args.cmd in ("baselines", "all"):
        ours_pred_dir = out_dir / "ours_lol_eval15_preds"
        enhance_batch_folder(model, lol_low, ours_pred_dir, params=params)
        method_dirs = {"ours": ours_pred_dir}
        for spec in getattr(args, "baseline_dir", []):
            if "=" in spec:
                slug, path_str = spec.split("=", 1)
                method_dirs[slug.strip()] = resolve_path(path_str.strip())

        base_rows = evaluate_baseline_suite(
            method_dirs=method_dirs,
            gt_dir=lol_high,
            compute_niqe=getattr(args, "niqe", False),
            device=str(dev),
            out_dir=out_dir,
        )
        print("=== Baseline Comparison Framework ===")
        for r in base_rows:
            print(f"  {r['method']}: status={r['status']} PSNR={r['PSNR']} SSIM={r['SSIM']} LPIPS={r['LPIPS']} NIQE={r['NIQE']}")


if __name__ == "__main__":
    main()
