"""Configuration management for the Retinex project."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def get_project_root() -> Path:
    """Return the repository root directory."""
    return PROJECT_ROOT


def resolve_path(path: Optional[str | os.PathLike], root: Optional[Path] = None) -> Optional[Path]:
    """Resolve a relative path against the project root without hardcoding machine paths."""
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    base = root if root is not None else PROJECT_ROOT
    return (base / p).resolve()


def load_config(config_path: Optional[str | os.PathLike] = None) -> Dict[str, Any]:
    """Load YAML configuration, falling back to sensible defaults if missing."""
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def resolve_device(device_pref: str = "auto"):
    """Resolve torch.device from 'auto', 'cpu', or 'cuda'."""
    import torch

    pref = (device_pref or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config/CLI, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
