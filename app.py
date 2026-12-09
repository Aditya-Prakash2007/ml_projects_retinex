"""Streamlit interface for Retinex Low-Light Image Enhancement using trained weights."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.config import get_project_root, load_config, resolve_path
from src.inference import (
    EnhancementParams,
    enhance_image,
    normalize_map_for_display,
    tensor_to_pil,
)
from src.model_loader import discover_checkpoints, load_trained_model, select_default_checkpoint


st.set_page_config(
    page_title="Retinex Decomposition Revisited — Low-Light Enhancer",
    page_icon="🌙",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained RetinexLogNet checkpoint...")
def get_model_cached(ckpt_path: str, device_pref: str):
    return load_trained_model(ckpt_path=ckpt_path, device=device_pref, strict=True)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    cfg = load_config()
    root = get_project_root()

    st.title("Retinex Decomposition Revisited — Low-Light Image Enhancement")
    st.caption(
        "Self-supervised log-domain Retinex decomposition (`I = R ⊙ L`) powered by your "
        "already-trained `RetinexLogNet` weights. No training is performed in the UI."
    )

    with st.sidebar:
        st.header("1. Trained Model & Checkpoint")
        discovered = discover_checkpoints()
        default_ckpt = select_default_checkpoint()
        ckpt_options = [str(p) for p in discovered]
        if str(default_ckpt) not in ckpt_options:
            ckpt_options.insert(0, str(default_ckpt))

        selected_ckpt = st.selectbox(
            "Checkpoint",
            options=ckpt_options,
            index=ckpt_options.index(str(default_ckpt)),
            format_func=lambda p: str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else p,
        )
        device_choice = st.selectbox("Device", options=["auto", "cpu", "cuda"], index=0)

        try:
            model, info, dev = get_model_cached(selected_ckpt, device_choice)
            st.success(
                f"Weights loaded strictly (`{info.num_tensors}` tensors, "
                f"ch={info.inferred_channels}, device=`{dev}`, sha256=`{info.sha256_prefix}`)"
            )
        except Exception as exc:
            st.error(f"Failed to load checkpoint: {exc}")
            st.stop()

        st.header("2. Enhancement Controls")
        presets = cfg.get("inference", {}).get("presets", {})
        preset_name = st.selectbox("Preset", options=["balanced", "natural", "bright", "custom"], index=0)
        base = presets.get(preset_name, presets.get("balanced", {}))

        brightness = st.slider(
            "Brightness (reflectance scale)",
            0.0,
            1.0,
            float(base.get("brightness", 0.25)),
            0.05,
        )
        shadow_lift = st.slider(
            "Shadow Lift (illumination gamma)",
            0.0,
            0.95,
            float(base.get("shadow_lift", 0.55)),
            0.05,
        )
        color_strength = st.slider(
            "Color Strength",
            0.0,
            1.5,
            float(base.get("color_strength", 0.85)),
            0.05,
        )
        color_balance = st.checkbox(
            "Gray-world Color Balance",
            value=bool(base.get("color_balance", False)),
        )
        border_padding = st.slider("Reflect Border Padding (px)", 0, 32, 16, 4)
        preserve_size = st.checkbox("Preserve Original Resolution", value=True)
        max_size = None if preserve_size else st.slider("Max Longest Side (px)", 256, 2048, 512, 64)

    # Input section
    col_up, col_sample = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload a low-light RGB image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )
    with col_sample:
        sample_dir = resolve_path(cfg.get("datasets", {}).get("sample_input", "IN_DIR"), root)
        lol_low = resolve_path(cfg.get("datasets", {}).get("lol_v1_eval_low", "LOL_dataset/eval15/low"), root)
        sample_files = []
        for d in (sample_dir, lol_low):
            if d is not None and d.exists():
                sample_files.extend(sorted(p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}))
        sample_choice = st.selectbox(
            "Or pick a workspace sample image",
            options=[None] + sample_files[:30],
            format_func=lambda p: "— Select sample —" if p is None else f"{p.parent.name}/{p.name}",
        )

    image_source = None
    image_name = "image"
    if uploaded is not None:
        image_source = Image.open(uploaded)
        image_name = Path(uploaded.name).stem
    elif sample_choice is not None:
        image_source = sample_choice
        image_name = sample_choice.stem

    if image_source is None:
        st.info("Upload a low-light image or choose a sample image above to run Retinex enhancement.")
        return

    params = EnhancementParams(
        brightness=brightness,
        shadow_lift=shadow_lift,
        color_strength=color_strength,
        color_balance=color_balance,
        border_padding=border_padding,
        max_size=max_size,
    )

    try:
        res = enhance_image(model, image_source, params=params)
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        return

    in_pil = tensor_to_pil(res.input_tensor)
    enh_pil = tensor_to_pil(res.enhanced_tensor)
    refl_pil = tensor_to_pil(res.reflectance_scaled)
    illum_pil = tensor_to_pil(res.illumination_norm)
    recon_pil = tensor_to_pil(res.reconstructed_tensor)
    gain_pil = tensor_to_pil(normalize_map_for_display(res.gain_map))

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Processing Time", f"{res.elapsed_sec * 1000:.1f} ms")
    m2.metric("Resolution", f"{res.processed_size[0]} × {res.processed_size[1]}")
    m3.metric("Reconstruction MAE (I vs R⊙L)", f"{res.recon_mae_pixel:.4f}")
    m4.metric("Reflectance Std (non-collapse)", f"{res.reflectance_std:.4f}")

    st.subheader("Before & After Comparison")
    c1, c2 = st.columns(2)
    with c1:
        st.image(in_pil, caption="Original Low-Light Input", use_container_width=True)
    with c2:
        st.image(enh_pil, caption="Enhanced Output (RetinexLogNet)", use_container_width=True)

    # Combined side-by-side strip & download
    sbs_arr = np.concatenate([np.array(in_pil), np.array(enh_pil)], axis=1)
    sbs_pil = Image.fromarray(sbs_arr)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Enhanced Image (PNG)",
            data=pil_to_png_bytes(enh_pil),
            file_name=f"{image_name}_enhanced.png",
            mime="image/png",
            type="primary",
        )
    with dl2:
        st.download_button(
            "Download Before/After Side-by-Side (PNG)",
            data=pil_to_png_bytes(sbs_pil),
            file_name=f"{image_name}_comparison.png",
            mime="image/png",
        )

    st.subheader("Retinex Decomposition Maps (`I = R ⊙ L`)")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.image(refl_pil, caption="Reflectance Map (R)", use_container_width=True)
    with d2:
        st.image(illum_pil, caption="Illumination Map (L)", use_container_width=True)
    with d3:
        st.image(recon_pil, caption="Reconstructed (R_raw ⊙ L_raw)", use_container_width=True)
    with d4:
        st.image(gain_pil, caption="Illumination Gain Map", use_container_width=True)


if __name__ == "__main__":
    main()
