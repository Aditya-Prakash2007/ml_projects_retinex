"""Checkpoint inspection, validation, and model loading for RetinexLogNet."""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from retinex_v2 import EPS, GRID, RetinexLogNet
from src.config import get_project_root, load_config, resolve_device, resolve_path

logger = logging.getLogger("retinex.model_loader")

SUPPORTED_CHECKPOINT_EXTS = (".pth", ".pt", ".ckpt", ".safetensors")


@dataclass
class CheckpointInfo:
    """Metadata and validation summary for a checkpoint file."""

    path: Path
    exists: bool
    size_bytes: int = 0
    sha256_prefix: str = ""
    modified_time: str = ""
    container_type: str = ""
    top_level_keys: List[str] = field(default_factory=list)
    epoch: Optional[int] = None
    has_optimizer_state: bool = False
    has_config: bool = False
    state_dict_source: str = ""
    num_tensors: int = 0
    inferred_channels: Optional[int] = None
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    shape_mismatches: List[str] = field(default_factory=list)
    strict_compatible: bool = False


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def _load_raw_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> Any:
    """Safely read a checkpoint file (.pth, .pt, .ckpt, or .safetensors)."""
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Checkpoint uses .safetensors format, but the 'safetensors' package is not installed."
            ) from exc
        return load_file(str(path), device=str(map_location))

    if suffix not in (".pth", ".pt", ".ckpt"):
        raise ValueError(f"Unsupported checkpoint extension '{suffix}' for {path}")

    try:
        return torch.load(str(path), map_location=map_location, weights_only=True)
    except Exception:
        # Some checkpoints wrap metadata objects (epoch/config/optimizer); fall back cleanly.
        return torch.load(str(path), map_location=map_location, weights_only=False)


def _extract_state_dict(raw: Any) -> Tuple[Dict[str, torch.Tensor], str, Dict[str, Any]]:
    """Extract a tensor state_dict and any metadata from a loaded checkpoint object."""
    metadata: Dict[str, Any] = {}
    if isinstance(raw, (dict, OrderedDict)):
        keys = list(raw.keys())
        for meta_key in ("epoch", "global_step", "step", "best_metric", "config", "args", "hparams"):
            if meta_key in raw:
                metadata[meta_key] = raw[meta_key]
        metadata["has_optimizer_state"] = any(
            k in raw for k in ("optimizer_state_dict", "optimizer", "opt_state_dict")
        )

        for candidate_key in ("model_state_dict", "state_dict", "model", "net"):
            if candidate_key in raw and isinstance(raw[candidate_key], (dict, OrderedDict)):
                sd = raw[candidate_key]
                return _strip_module_prefix(sd), candidate_key, metadata

        # Direct state_dict / OrderedDict of tensors
        if keys and all(isinstance(v, torch.Tensor) for v in raw.values()):
            return _strip_module_prefix(raw), "direct_state_dict", metadata

    if hasattr(raw, "state_dict") and callable(raw.state_dict):
        return _strip_module_prefix(raw.state_dict()), "nn_module_object", metadata

    raise ValueError(f"Could not extract a PyTorch state_dict from checkpoint object of type {type(raw).__name__}.")


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove DataParallel 'module.' prefix only if all keys carry it."""
    keys = list(state_dict.keys())
    if keys and all(k.startswith("module.") for k in keys):
        return OrderedDict((k[len("module."):], v) for k, v in state_dict.items())
    return OrderedDict(state_dict.items())


def _infer_channels(state_dict: Dict[str, torch.Tensor]) -> Optional[int]:
    """Infer base channel count from RetinexLogNet's first convolution weight."""
    w = state_dict.get("e1.0.0.weight")
    if isinstance(w, torch.Tensor) and w.ndim == 4:
        return int(w.shape[0])
    return None


def inspect_checkpoint(ckpt_path: str | Path, channels: Optional[int] = None) -> CheckpointInfo:
    """Inspect a checkpoint file without modifying it and verify key/shape compatibility."""
    path = Path(ckpt_path)
    if not path.exists():
        return CheckpointInfo(path=path, exists=False)

    stat = path.stat()
    raw = _load_raw_checkpoint(path, map_location="cpu")
    state_dict, sd_source, metadata = _extract_state_dict(raw)
    inferred_ch = _infer_channels(state_dict)
    target_ch = channels if channels is not None else (inferred_ch or 32)

    ref_model = RetinexLogNet(ch=target_ch)
    ref_sd = ref_model.state_dict()

    ref_keys = set(ref_sd.keys())
    sd_keys = set(state_dict.keys())
    missing = sorted(ref_keys - sd_keys)
    unexpected = sorted(sd_keys - ref_keys)

    shape_mismatches: List[str] = []
    for k in sorted(ref_keys & sd_keys):
        if tuple(ref_sd[k].shape) != tuple(state_dict[k].shape):
            shape_mismatches.append(f"{k}: expected {tuple(ref_sd[k].shape)}, got {tuple(state_dict[k].shape)}")

    top_keys = list(raw.keys()) if isinstance(raw, dict) else []
    return CheckpointInfo(
        path=path,
        exists=True,
        size_bytes=stat.st_size,
        sha256_prefix=_sha256_prefix(path),
        modified_time=datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        container_type=type(raw).__name__,
        top_level_keys=top_keys[:30],
        epoch=metadata.get("epoch"),
        has_optimizer_state=bool(metadata.get("has_optimizer_state", False)),
        has_config="config" in metadata or "args" in metadata or "hparams" in metadata,
        state_dict_source=sd_source,
        num_tensors=len(state_dict),
        inferred_channels=inferred_ch,
        missing_keys=missing,
        unexpected_keys=unexpected,
        shape_mismatches=shape_mismatches,
        strict_compatible=(not missing and not unexpected and not shape_mismatches),
    )


def discover_checkpoints(config_path: Optional[str | Path] = None) -> List[Path]:
    """Discover existing checkpoint files from config candidates and workspace checkpoint dirs."""
    root = get_project_root()
    found: List[Path] = []
    seen = set()

    try:
        cfg = load_config(config_path)
        candidates = cfg.get("checkpoints", {}).get("candidates", [])
    except FileNotFoundError:
        candidates = []

    for c in candidates:
        p = resolve_path(c, root)
        if p is not None and p.exists() and p not in seen:
            found.append(p)
            seen.add(p)

    for folder in sorted(root.glob("checkpoints*")):
        if folder.is_dir():
            for ext in SUPPORTED_CHECKPOINT_EXTS:
                for p in sorted(folder.glob(f"*{ext}")):
                    rp = p.resolve()
                    if rp not in seen:
                        found.append(rp)
                        seen.add(rp)
    return found


def select_default_checkpoint(config_path: Optional[str | Path] = None) -> Path:
    """Return the configured default checkpoint, verifying it exists."""
    root = get_project_root()
    cfg = load_config(config_path)
    default_rel = cfg.get("checkpoints", {}).get("default", "checkpoints_exdark_full/best.pth")
    default_path = resolve_path(default_rel, root)
    if default_path is not None and default_path.exists():
        return default_path

    discovered = discover_checkpoints(config_path)
    if discovered:
        return discovered[0]
    raise FileNotFoundError(f"No trained checkpoint found. Expected {default_path}.")


def load_trained_model(
    ckpt_path: Optional[str | Path] = None,
    device: str | torch.device = "auto",
    channels: Optional[int] = None,
    strict: bool = True,
    config_path: Optional[str | Path] = None,
) -> Tuple[RetinexLogNet, CheckpointInfo, torch.device]:
    """Instantiate RetinexLogNet, strictly load existing trained weights, move to device, and set eval()."""
    resolved_ckpt = resolve_path(ckpt_path) if ckpt_path else select_default_checkpoint(config_path)
    if resolved_ckpt is None or not resolved_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {resolved_ckpt}")

    dev = device if isinstance(device, torch.device) else resolve_device(device)
    info = inspect_checkpoint(resolved_ckpt, channels=channels)

    if info.missing_keys or info.unexpected_keys or info.shape_mismatches:
        msg = (
            f"Checkpoint mismatch for {resolved_ckpt}: "
            f"missing={info.missing_keys}, unexpected={info.unexpected_keys}, "
            f"shape_mismatches={info.shape_mismatches}"
        )
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)

    target_ch = channels if channels is not None else (info.inferred_channels or 32)
    raw = _load_raw_checkpoint(resolved_ckpt, map_location=dev)
    state_dict, _, _ = _extract_state_dict(raw)

    model = RetinexLogNet(ch=target_ch).to(dev)
    load_result = model.load_state_dict(state_dict, strict=strict)
    model.eval()

    logger.info(
        "Loaded RetinexLogNet(ch=%d, grid=%d, eps=%s) from %s (sha256=%s) onto %s | strict=%s | missing=%d unexpected=%d",
        target_ch,
        GRID,
        EPS,
        resolved_ckpt.name,
        info.sha256_prefix,
        dev,
        strict,
        len(load_result.missing_keys),
        len(load_result.unexpected_keys),
    )
    return model, info, dev
