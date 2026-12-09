"""Automated verification tests for RetinexLogNet integration with existing trained weights."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image

from retinex_v2 import RetinexLogNet, find_images
from src.config import get_project_root, load_config
from src.evaluation import compute_non_identifiability_data, evaluate_paired_dataset
from src.inference import (
    EnhancementParams,
    enhance_batch_folder,
    enhance_image,
    run_inference_tensor,
    save_single_outputs,
)
from src.model_loader import discover_checkpoints, inspect_checkpoint, load_trained_model


def test_imports_and_config():
    import app  # noqa: F401
    import evaluate  # noqa: F401
    import evaluate_folder  # noqa: F401
    import infer  # noqa: F401
    import visualize  # noqa: F401

    cfg = load_config()
    assert cfg["model"]["architecture"] == "RetinexLogNet"
    assert cfg["model"]["channels"] == 32
    assert cfg["model"]["grid"] == 12


def test_all_existing_checkpoints_load_strictly():
    ckpts = discover_checkpoints()
    assert len(ckpts) >= 1, "Expected existing trained checkpoints in workspace."
    for ckpt in ckpts:
        info = inspect_checkpoint(ckpt)
        assert info.exists
        assert info.strict_compatible, f"Checkpoint {ckpt} incompatible: {info}"
        assert info.missing_keys == []
        assert info.unexpected_keys == []
        model, _, _ = load_trained_model(ckpt, device="cpu", strict=True)
        assert isinstance(model, RetinexLogNet)
        assert not model.training


@pytest.mark.parametrize("shape", [(1, 3, 128, 96), (1, 3, 63, 77), (1, 3, 12, 12)])
def test_dummy_rgb_forward_dimensions_and_finiteness(shape):
    model, _, _ = load_trained_model(device="cpu", strict=True)
    x = torch.rand(*shape)
    res = run_inference_tensor(model, x, params=EnhancementParams(border_padding=16))
    _, _, h, w = shape
    assert res.enhanced_tensor.shape == (1, 3, h, w)
    assert res.reflectance_raw.shape == (1, 3, h, w)
    assert res.illumination_norm.shape == (1, 1, h, w)
    assert res.reconstructed_tensor.shape == (1, 3, h, w)
    assert res.all_finite
    assert 0.0 <= float(res.enhanced_tensor.min()) <= float(res.enhanced_tensor.max()) <= 1.0


def test_real_image_single_inference_and_save(tmp_path: Path):
    root = get_project_root()
    samples = find_images(str(root / "IN_DIR")) or find_images(str(root / "LOL_dataset/eval15/low"))
    assert samples, "Expected at least one sample image in IN_DIR or LOL_dataset/eval15/low."

    model, _, _ = load_trained_model(device="cpu", strict=True)
    sample_path = Path(samples[0])
    res = enhance_image(model, sample_path, params=EnhancementParams(max_size=None))
    saved = save_single_outputs(res, tmp_path, stem=sample_path.stem, save_layers=True, save_comparison=True)

    assert saved["enhanced"].exists()
    assert saved["side_by_side"].exists()
    assert saved["panel"].exists()
    with Image.open(saved["enhanced"]) as out_img:
        assert out_img.size == res.original_size
        assert out_img.mode == "RGB"


def test_batch_inference_resilience_and_filename_preservation(tmp_path: Path):
    root = get_project_root()
    samples = find_images(str(root / "IN_DIR"))[:2]
    assert len(samples) == 2

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for p in samples:
        shutil.copy2(p, in_dir / Path(p).name)
    # Corrupted image + unsupported text file
    (in_dir / "corrupt.png").write_bytes(b"not a valid png file")
    (in_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    model, _, _ = load_trained_model(device="cpu", strict=True)
    summary = enhance_batch_folder(model, in_dir, out_dir)

    assert summary.total_files == 4
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.skipped == 1
    for p in samples:
        assert (out_dir / Path(p).name).exists()
    assert (out_dir / "batch_summary.csv").exists()
    assert (out_dir / "batch_summary.json").exists()


def test_paired_evaluation_and_theory_math():
    root = get_project_root()
    low_dir = root / "LOL_dataset/eval15/low"
    high_dir = root / "LOL_dataset/eval15/high"
    model, _, _ = load_trained_model(device="cpu", strict=True)

    metrics = evaluate_paired_dataset(model, low_dir, high_dir, max_images=2, compute_lpips=False)
    assert metrics["n_pairs"] == 2
    assert metrics["PSNR"] > 10.0
    assert 0.0 < metrics["SSIM"] <= 1.0

    theory = compute_non_identifiability_data()["metrics"]
    assert theory["true"]["recon_max_err"] < 1e-6
    assert theory["spatial_gauge"]["recon_max_err"] < 1e-5
    assert theory["spatial_gauge"]["tv_r"] > theory["true"]["tv_r"]
