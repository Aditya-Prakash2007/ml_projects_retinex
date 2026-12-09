# Retinex Decomposition Revisited: Identifiability and Stable Priors for Self-Supervised Low-Light Enhancement

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Architecture](https://img.shields.io/badge/Model-RetinexLogNet-2B6CB0)
![Inference](https://img.shields.io/badge/Weights-Pretrained%20Ready-2F855A)

**Category:** Computer Vision · Deep Learning · Self-Supervised Low-Light Image Enhancement  
**Objective:** Investigate the inherent non-identifiability of Retinex image decomposition ($I = R \odot L$) and deliver a reproducible, end-to-end enhancement, evaluation, visualization, and interactive UI pipeline powered by **already-trained `RetinexLogNet` weights**—without requiring retraining.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Research Objectives](#research-objectives)
- [Proposed Methodology](#proposed-methodology)
- [Mathematical Formulation and Loss Functions](#mathematical-formulation-and-loss-functions)
- [Dataset Information](#dataset-information)
- [Project Architecture](#project-architecture)
- [Technology Stack](#technology-stack)
- [Installation and Setup](#installation-and-setup)
- [Using the Pretrained Model](#using-the-pretrained-model)
- [Training Instructions](#training-instructions)
- [Evaluation Metrics](#evaluation-metrics)
- [Results and Visual Comparisons](#results-and-visual-comparisons)
- [Research Experiments and Ablation Studies](#research-experiments-and-ablation-studies)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [References](#references)

---

## Overview

Images captured in low-light environments suffer from severely reduced photon counts, compressed dynamic range, poor contrast, color distortion, and amplified sensor noise. Simply stretching pixel intensities uniformly amplifies background noise and washes out well-lit regions.

Inspired by human visual perception, **Retinex theory** models an observed image $I$ as the element-wise product of two physical components:
- **Reflectance ($R$):** Intrinsic surface albedo, texture, and object color, invariant to lighting conditions.
- **Illumination ($L$):** Spatial distribution of ambient light falling on the scene.

Separating $I$ into $R$ and $L$ enables **physically grounded enhancement**: boosting the smooth illumination component $L$ (e.g., via gamma correction $L^\gamma$) while preserving scene structure and suppressing noise amplification in $R$.

This project provides:
1. A self-supervised log-domain neural architecture (**`RetinexLogNet`**) with structural and variational identifiability priors.
2. **Pretrained checkpoints** ready for immediate inference on CPU or GPU.
3. Single-image and resilient batch inference CLIs ([`infer.py`](infer.py)), a **Streamlit** interactive interface ([`app.py`](app.py)), a quantitative evaluation & research experiment suite ([`evaluate.py`](evaluate.py)), and automated figure generation ([`visualize.py`](visualize.py)).

---

## Problem Statement

Under the classical Retinex image formation model:

$$I = R \odot L$$

where:
- $I \in [0, 1]^{3 \times H \times W}$ is the observed low-light RGB image,
- $R \in (0, 1]^{3 \times H \times W}$ is the scene reflectance,
- $L \in \mathbb{R}_{>0}^{1 \times H \times W}$ is the scalar illumination map,
- $\odot$ denotes element-wise multiplication (broadcast across RGB channels).

### Inherent Non-Identifiability

Decomposing a single observed image $I$ into $(R, L)$ is fundamentally **ill-posed**. For any strictly positive spatial field $c(x, y) > 0$, the pair:

$$(R\,c^{-1},\; L\,c), \quad c > 0$$

reconstructs the **exact same image**:

$$(R \odot c^{-1}) \odot (L \odot c) = R \odot L = I$$

Taking the logarithm (with numerical stabilizer $\varepsilon = 10^{-3}$, implemented as `log_img(x) = torch.log(x + EPS)` in [`retinex_v2.py`](retinex_v2.py)) converts multiplication into an additive decomposition:

$$i = r + \ell, \quad r = \log R \le 0, \quad \ell = \log L$$

In the log domain, any spatial gauge perturbation $c(x, y)$ satisfies $(r - c) + (\ell + c) = r + \ell = i$. Without structural constraints, neural networks frequently collapse (e.g., pushing all scene detail into $L$ while $R$ collapses to a flat grey sheet, or vice versa).

### Identifiability via Complementary Priors

To break spatial ambiguity, the two components are constrained to complementary function spaces:
1. **Smooth Illumination ($\mathcal{S}$):** Illumination varies slowly across a scene; penalized via a coarse spatial bottleneck (`12 × 12` adaptive grid) and second-order Hessian smoothness.
2. **Piecewise-Constant Reflectance ($\mathcal{P}$):** Surface reflectance exhibits sharp object boundaries over locally constant regions; regularized via Charbonnier Total Variation ($\text{TV}(r)$).
3. **Global Scale Gauge Fixing:** Even with smoothness and TV priors, a constant shift $(r - c_0,\; \ell + c_0)$ leaves $\text{TV}(r)$ and $\|\nabla^2 \ell\|_2^2$ unchanged. A percentile gauge constraint pins the 99th percentile of $R$ toward $1$ ($r_{0.99} \to 0$).

---

## Research Objectives

| Status | Objective | Implementation in Codebase |
|---|---|---|
| **Implemented** | Characterize Retinex non-identifiability mathematically & numerically | `ambiguity_cmd` in [`retinex_v2.py`](retinex_v2.py) and `compute_non_identifiability_data` in [`src/evaluation.py`](src/evaluation.py) |
| **Implemented** | Enforce smooth illumination by architecture + prior | `12 × 12` `adaptive_avg_pool2d` head in `RetinexLogNet` + `smooth2(l)` Hessian loss |
| **Implemented** | Enforce piecewise-constant reflectance without collapse | `r = -softplus(...) <= 0` + Charbonnier `tv(r)` + `R_std` collapse diagnostics |
| **Implemented** | Evaluate decomposition stability under additive sensor noise | Synthetic noise augmentation during training (`--noise_max`) + `run_noise_stability_experiment` |
| **Implemented** | Evaluate consistency across exposure shifts | Synthetic exposure scaling ($I' = k I$) in `consistency_cmd` & `run_exposure_consistency_experiment`; real SICE scene evaluation via `run_sice_multi_exposure_consistency` |
| **Future / Optional** | Train with real multi-exposure SICE pairs or gray-world color prior | CLI flags (`--pairs`, `--w_color`) exist in [`retinex_v2.py`](retinex_v2.py), but supplied checkpoints were trained on ExDark without SICE pairs (`w_color=0.0`) |

---

## Proposed Methodology

### `RetinexLogNet` Architecture ([`retinex_v2.py`](retinex_v2.py))

`RetinexLogNet(ch=32)` is a **reflect-padded U-Net–style encoder–decoder** operating in the normalized log-intensity domain with **dual specialized prediction heads**:

1. **Input Normalization:** Given RGB $x \in [0, 1]^{B \times 3 \times H \times W}$, compute normalized log input:
   $$\tilde{i} = \frac{\log(x + \varepsilon)}{-\log(\varepsilon)}, \quad \varepsilon = 10^{-3}$$
2. **Reflect-Padded Encoder:** Three convolutional stages (`e1`: $3 \to 32$, `e2`: stride-2 $32 \to 64$, `e3`: stride-2 $64 \to 128$), each using two $3\times 3$ `Conv2d` layers (`padding=1, padding_mode="reflect"`) with `LeakyReLU(0.1)`.
3. **Reflectance Decoder (`d2`, `d1`, `head_r`):** Bilinear upsampling with skip concatenations (`f3` + `f2` $\to$ `d2`, `d2` + `f1` $\to$ `d1`), followed by $3\times 3$ `head_r` and negative softplus activation:
   $$r = -\text{softplus}(\text{head}_r(d_1)) \le 0 \implies R_{\text{raw}} = \exp(r) \in (0, 1]^{B \times 3 \times H \times W}$$
4. **Band-Limited Illumination Head (`head_l`):** Pools bottleneck features `f3` to a coarse **`12 × 12` spatial grid** (`F.adaptive_avg_pool2d(f3, (12, 12))`), applies `conv(128, 32)` + `Conv2d(32, 1, 3)`, and bilinearly upsamples back to $(H, W)$:
   $$\ell = \text{Upsample}_{(H,W)}(\text{head}_\ell(\text{Pool}_{12\times 12}(f_3))) \implies L_{\text{raw}} = \exp(\ell) \in \mathbb{R}_{>0}^{B \times 1 \times H \times W}$$
   Because `head_l` passes through a $12 \times 12$ bottleneck, $L$ **physically cannot store high-frequency scene edges**, preventing reflectance collapse.
5. **Inference Post-Processing & Enhancement ([`src/inference.py`](src/inference.py)):**
   - Safe reflect border padding (`border_padding=16`, clamped automatically if image dimensions are smaller) during decomposition to prevent boundary artifacts.
   - Illumination normalization by its 99th percentile: $L_{\text{norm}} = \text{clamp}(L_{\text{raw}} / q_{0.99}(L_{\text{raw}}),\, \max=1)$.
   - Optional gray-world color balance (`color_balance`) and saturation control (`color_strength`).
   - Percentile reflectance scaling controlled by `brightness`: $q = 1 - 0.2 \cdot \text{brightness}$.
   - Gamma shadow lifting on illumination only:
     $$\hat{I}_{\text{enh}} = \text{clamp}\Big(R_{\text{scaled}} \odot L_{\text{norm}}^{\gamma},\; 0,\; 1\Big), \quad \gamma = 1 - \text{shadow\_lift}$$

### Inference Pipeline Flowchart

```mermaid
flowchart TD
    A["Input Low-Light RGB Image I ∈ [0,1]"] --> B["Reflect Border Padding (pad ≤ 16 px)"]
    B --> C["Log Normalization: log(I + ε) / -log(ε)"]
    C --> D["Encoder (e1 → e2 ↓2 → e3 ↓2, reflect Conv + LeakyReLU)"]
    D --> E["Decoder (d2 ↑2 + f2 → d1 ↑2 + f1)"]
    D --> F["Adaptive Avg Pool (12 × 12 Grid)"]
    E --> G["head_r + (-softplus) → log R (r ≤ 0)"]
    F --> H["head_l + Bilinear Upsample → log L (ℓ)"]
    G --> I["Crop Padding & exp(r) → R_raw"]
    H --> J["Crop Padding & exp(ℓ) → L_raw"]
    I --> K["Reconstructed Image: I_hat = R_raw ⊙ L_raw"]
    I --> L["Color Strength / Balance & 99th-Pct Scaling → R_scaled"]
    J --> M["99th-Pct Normalization → L_norm ∈ (0,1]"]
    L --> N["Combine: Enhanced = R_scaled ⊙ L_norm^(1 - shadow_lift)"]
    M --> N
```

---

## Mathematical Formulation and Loss Functions

All loss components are implemented in `IdentifiabilityLoss` ([`retinex_v2.py`](retinex_v2.py#L164-L192)) for an input image $a$ (with log-intensity $i_a = \log(I_a + \varepsilon)$) and a second exposure $b$ (with clean target $i_b$):

1. **Log-Domain Reconstruction Loss (`w_recon = 5.0`):**
   $$\mathcal{L}_{\text{recon}} = \big\| r + \ell - i \big\|_1$$

2. **Piecewise-Constant Reflectance Regularizer (`w_tv_r = 0.05`):**
   Uses isotropic-style horizontal/vertical finite differences with Charbonnier penalty $\phi(u) = \sqrt{u^2 + \epsilon^2}$ ($\epsilon = 10^{-3}$):
   $$\mathcal{L}_{\text{tv}}(r) = \mathbb{E}\!\left[\phi(\partial_x r)\right] + \mathbb{E}\!\left[\phi(\partial_y r)\right]$$

3. **Second-Order Illumination Smoothness (`w_smooth_l = 200.0`):**
   Penalizes the discrete squared Frobenius norm of the Hessian of $\ell$:
   $$\mathcal{L}_{\text{smooth}}(\ell) = \mathbb{E}\!\left[(\ell_{xx})^2\right] + \mathbb{E}\!\left[(\ell_{yy})^2\right] + 2\,\mathbb{E}\!\left[(\ell_{xy})^2\right]$$

4. **Global Scale Gauge Loss (`w_gauge = 0.1`):**
   Pins the 99th percentile of $r$ per image toward $0$ (equivalently $R_{0.99} \to 1$) so blown-out highlights do not darken the entire scene:
   $$\mathcal{L}_{\text{gauge}} = \mathbb{E}\!\left[\big(\text{quantile}_{0.99}(r)\big)^2\right]$$

5. **Multi-Exposure Consistency Loss (`w_exp = 1.0`):**
   Enforces identical reflectance across exposures $a, b$ and requires log-illumination differences $d = \ell_a - \ell_b$ to be spatially constant:
   $$\mathcal{L}_{\text{exp}} = \big\| r_a - r_b \big\|_1 + \text{Var}_{x,y}(\ell_a - \ell_b)$$
   During training on unpaired images (`pairs=False`), $b$ is generated via $I_b = \text{clamp}(k I_a + \sigma \eta,\, 0,\, 1)$ with $k \sim \mathcal{U}(0.2, 0.7)$ and $\sigma \sim \mathcal{U}(0, \text{noise\_max})$ while keeping the reconstruction target $i_b$ clean (denoising by consistency).

6. **Optional Gray-World Color Prior (`w_color = 0.0` default):**
   $$\mathcal{L}_{\text{color}} = \mathbb{E}\!\left[\big(\mu_c(e^{r_a}) - \bar{\mu}(e^{r_a})\big)^2\right]$$

**Total Training Objective:**

$$\mathcal{L}_{\text{total}} = 5.0\,\mathcal{L}_{\text{recon}} + 0.05\,\mathcal{L}_{\text{tv}} + 200.0\,\mathcal{L}_{\text{smooth}} + 0.1\,\mathcal{L}_{\text{gauge}} + 1.0\,\mathcal{L}_{\text{exp}} + w_{\text{color}}\,\mathcal{L}_{\text{color}}$$

---

## Dataset Information

Dataset availability was audited directly via `python evaluate.py audit` ([`outputs/evaluation/dataset_audit.json`](outputs/evaluation/dataset_audit.json)).

### Datasets Present in This Workspace

| Dataset | Role in Project | Count | Directory Path | Source |
|---|---|---:|---|---|
| **ExDark** | Self-supervised training (`retinex_v2.py train`) & unpaired evaluation | 7,363 images (12 classes) | `ExDark/` | [ExDark GitHub](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) |
| **LOL v1 (`eval15`)** | Official paired test split (PSNR / SSIM / decomposition evaluation only) | 15 low/high pairs | `LOL_dataset/eval15/{low,high}/` | [LOL Dataset (BMVC 2018)](https://daooshee.github.io/BMVC2018website/) |
| **LOL v1 (`our485`)** | Official paired train split (**present on disk, NOT used for retraining**) | 485 low/high pairs | `LOL_dataset/our485/{low,high}/` | [LOL Dataset (BMVC 2018)](https://daooshee.github.io/BMVC2018website/) |
| **Sample Test Set** | Real-world qualitative inference, noise & exposure stability tests | 32 low-light images | `IN_DIR/` | Local workspace samples |

### Supported External Datasets (Not Present on Disk)

Configured in [`config.yaml`](config.yaml) and supported by [`src/evaluation.py`](src/evaluation.py) / [`retinex_v2.py`](retinex_v2.py) if supplied by the user, currently audited as `UNAVAILABLE`:

| Dataset | Purpose | Config Keys in `config.yaml` | Official Link |
|---|---|---|---|
| **LOL v2** | Paired real/synthetic low-light benchmark | `lol_v2_low`, `lol_v2_high` | [LOL-v2 (GitHub)](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) |
| **MIT-Adobe FiveK** | Paired retouching/exposure benchmark | `fivek_low`, `fivek_high` | [MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/) |
| **SICE** | Real multi-exposure sequences (`--pairs` / `run_sice_multi_exposure_consistency`) | `sice` (one subfolder per scene) | [SICE Dataset](https://github.com/csjcai/SICE) |
| **LIME / DICM / NPE / MEF** | Unpaired no-reference evaluation benchmarks | `unpaired_benchmarks.{lime,dicm,npe,mef}` | Standard LLIE unpaired sets |

**Expected Folder Layout for External Paired / Multi-Exposure Sets:**
```text
LOL_v2/                     SICE/
├── low/                    ├── scene_001/
│   ├── 001.png             │   ├── ev_-2.jpg
│   └── ...                 │   └── ev_0.jpg
└── high/                   └── scene_002/
    ├── 001.png                 └── ...
    └── ...
```

---

## Project Architecture

```text
Retinex/
├── retinex_v2.py                 # Core RetinexLogNet architecture, IdentifiabilityLoss, training & legacy CLI
├── evaluate_folder.py            # Standalone folder evaluator (PSNR, SSIM, optional LPIPS / NIQE -> CSV)
├── config.yaml                   # Relative paths, model constants, presets, dataset & logging configuration
├── infer.py                      # Single-image and resilient batch inference CLI
├── evaluate.py                   # Dataset audit, paired/unpaired eval, research experiments & baseline comparison CLI
├── visualize.py                  # Research plots & mathematical ambiguity diagram CLI
├── app.py                        # Streamlit web application for interactive enhancement & map inspection
├── requirements.txt              # Python package dependencies
├── PROJECT_REPORT.md             # Implementation & verification report
├── .streamlit/
│   └── config.toml               # Streamlit headless & telemetry settings
├── src/
│   ├── __init__.py
│   ├── config.py                 # YAML loading, path & device resolution
│   ├── logging_utils.py          # Structured console & file logging
│   ├── model_loader.py           # Checkpoint inspection (.pth/.pt/.ckpt/.safetensors) & strict RetinexLogNet loader
│   ├── inference.py              # Single/batch inference, safe reflect padding, finiteness checks & summaries
│   ├── evaluation.py             # Paired/unpaired metrics, noise stability, exposure consistency & ablation
│   ├── baselines.py              # Unified comparison suite (Ours + 7 literature baselines)
│   └── visualizations.py         # Matplotlib figures for decompositions, galleries & metrics
├── tests/
│   ├── conftest.py
│   └── test_retinex.py           # Pytest verification suite (8 tests)
├── checkpoints_exdark_full/      # Preserved trained weights on full ExDark (best.pth [default], last.pth)
├── checkpoints_3000/             # Preserved trained weights on 3,000-image subset (best.pth, last.pth)
├── checkpoints.zip               # Backup archive of checkpoints_3000/
├── ExDark/                       # 7,363 low-light images across 12 object categories
├── LOL_dataset/                  # eval15/ and our485/ paired subsets
├── IN_DIR/                       # 32 sample low-light test images
├── results_final/                # Earlier per-photo outputs from retinex_v2.py test
└── outputs/                      # Generated inference, batch, evaluation JSON/CSV, and visualization PNGs
```

---

## Technology Stack

| Component | Technology / Package | Usage |
|---|---|---|
| Language | **Python 3.13+** | Core runtime (tested on Python 3.13.5) |
| Deep Learning | **PyTorch** (`torch>=2.1.0`), **torchvision** (`torchvision>=0.16.0`) | `RetinexLogNet`, losses, tensor I/O, image saving |
| Numerical & Scientific | **NumPy** (`>=1.24.0`), **SciPy** (`>=1.10.0`) | Metric aggregation & numerical utilities |
| Image Processing | **Pillow** (`>=10.0.0`), **OpenCV** (`cv2` available in environment) | RGB image loading, EXIF orientation, resizing |
| Visualization | **Matplotlib** (`>=3.7.0`) | Decomposition panels, galleries, ambiguity & metric plots |
| Interactive UI | **Streamlit** (`>=1.32.0`) | Interactive upload, slider tuning, layer inspection & PNG export |
| Configuration & Tests | **PyYAML** (`>=6.0`), **pytest** (`>=7.4.0`) | `config.yaml` parsing and automated verification |
| Optional Metrics | `lpips`, `pyiqa`, `safetensors` | Perceptual LPIPS, no-reference NIQE, `.safetensors` checkpoints (gracefully skipped as `n/a` when absent) |

---

## Installation and Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Aditya-Prakash2007/ml_projects_retinex.git
cd ml_projects_retinex
```
*(Note: Pretrained checkpoints and large datasets are excluded via `.gitignore`; place your `checkpoints_exdark_full/`, `checkpoints_3000/`, `LOL_dataset/`, `ExDark/`, or sample `IN_DIR/` folders in the project root.)*

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
Optional perceptual / no-reference evaluation packages (only needed if you want LPIPS / NIQE instead of `n/a`):
```bash
pip install lpips pyiqa
```

### 4. Configure Paths & Presets (Optional)
Edit [`config.yaml`](config.yaml) to adjust relative dataset directories, default checkpoint (`checkpoints.default`), device (`auto`, `cpu`, `cuda`), or enhancement presets (`natural`, `balanced`, `bright`).

---

## Using the Pretrained Model

No training is needed. The project includes **four preserved checkpoints** that load strictly (`26 / 26` tensors, `ch=32`, `0` missing/unexpected keys) via [`src/model_loader.py`](src/model_loader.py):

| Checkpoint Path | Size | SHA-256 Prefix | Status |
|---|---:|---|---|
| `checkpoints_exdark_full/best.pth` | 2,045,870 B | `b904cb322f9e` | **Default** (best `LOL eval15` PSNR/SSIM) |
| `checkpoints_exdark_full/last.pth` | 2,045,870 B | `60fc5694e14c` | Preserved alternative |
| `checkpoints_3000/best.pth` | 2,045,870 B | `324f032865ca` | Preserved 3k-subset checkpoint |
| `checkpoints_3000/last.pth` | 2,045,870 B | `0c0c34c5f0d1` | Preserved 3k-subset final epoch |

Both **CPU and GPU (CUDA)** are supported via `--device auto|cpu|cuda` (or the Streamlit sidebar selector).

### Option 1: Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Features in [`app.py`](app.py):
- Loads the selected `.pth` checkpoint once via `@st.cache_resource` (never retrains).
- Upload any RGB low-light image (`png`, `jpg`, `jpeg`, `bmp`, `webp`) or choose a sample from `IN_DIR/` or `LOL_dataset/eval15/low/`.
- Tune `brightness`, `shadow_lift`, `color_strength`, `color_balance`, `border_padding`, and resolution preservation live.
- Inspect processing time, reconstruction MAE, reflectance std, before/after comparison, Reflectance ($R$), Illumination ($L$), Reconstructed ($R_{\text{raw}} \odot L_{\text{raw}}$), and Gain Map, with one-click PNG downloads.

### Option 2: Single-Image Inference CLI
```bash
python infer.py single --input IN_DIR/2015_07292.jpg --out outputs/inference
```
Saves:
- `<stem>_enhanced.png` (native resolution preserved by default)
- `<stem>_side_by_side.png`
- `<stem>_decomposition_panel.png`
- `<stem>_layers/` (`01_input.png` … `07_log_illumination.png`)

Common options: `--ckpt checkpoints_3000/best.pth`, `--preset natural|balanced|bright`, `--brightness 0.25`, `--shadow-lift 0.55`, `--color-strength 0.85`, `--color-balance on|off`, `--border-padding 16`, `--max-size 512`, `--device cpu|cuda|auto`.

### Option 3: Batch Folder Inference CLI
```bash
python infer.py batch --input IN_DIR --out outputs/batch --save-comparisons
```
- Processes supported images recursively, preserves filenames, safely skips corrupted/unsupported files without aborting the batch, and writes `batch_summary.csv` and `batch_summary.json`.

### Option 4: Legacy Dual-Version CLI (`retinex_v2.py`)
```bash
python retinex_v2.py test --ckpt checkpoints_exdark_full/best.pth --input IN_DIR --out results_final
```

---

## Training Instructions

> **Note:** Pretrained checkpoints are already supplied and loaded by default. Use the commands below **only** if you intentionally wish to reproduce or extend training.

### Requirements & Hyperparameters (`retinex_v2.py train`)
- **Dataset:** Any folder of low-light images (e.g., `ExDark/`) for self-supervised training, or scene-grouped folders (e.g., SICE) with `--pairs`.
- **Defaults in [`retinex_v2.py`](retinex_v2.py):** `epochs=30`, `bs=8`, `lr=5e-4` (`Adam` + `CosineAnnealingLR` to `0.05 * lr`), `size=256`, `workers=2`, `noise_max=0.03`, `w_color=0.0`, `5%` validation split (`seed=0`), gradient clipping norm `1.0`, horizontal flip augmentation (`p=0.5`).
- **Checkpoints & Diagnostics:** Saves `best.pth` (lowest validation loss) and `last.pth` into `--save_dir`, and logs per-epoch loss components plus `R_std` (collapse detector).

```bash
# Self-supervised training on ExDark (reproduces checkpoints_exdark_full/)
python retinex_v2.py train --root ExDark --epochs 30 --save_dir checkpoints_exdark_full

# Optional: training on real multi-exposure sequences (e.g., SICE)
python retinex_v2.py train --root path/to/SICE --pairs --epochs 30 --save_dir checkpoints_sice
```

---

## Evaluation Metrics

Implemented across [`src/evaluation.py`](src/evaluation.py), [`src/baselines.py`](src/baselines.py), [`retinex_v2.py`](retinex_v2.py), and [`evaluate_folder.py`](evaluate_folder.py):

| Metric | Reference Needed? | What It Measures | Implementation Status |
|---|---|---|---|
| **PSNR** (dB) | Yes (Paired GT) | Pixel-level signal-to-noise fidelity ($\uparrow$ better) | Implemented in PyTorch (`retinex_v2.psnr`) |
| **SSIM** | Yes (Paired GT) | Structural luminance/contrast similarity ($11\times 11$ Gaussian window, $\uparrow$ better) | Implemented in PyTorch (`retinex_v2.ssim`) |
| **LPIPS** | Yes (Paired GT) | Deep perceptual similarity (AlexNet features, $\downarrow$ better) | Optional (`pip install lpips`; reports `n/a` when absent) |
| **NIQE** | No (Unpaired) | Natural Image Quality Evaluator ($\downarrow$ better) | Optional (`pip install pyiqa`; reports `n/a` when absent) |
| **Decomposition Metrics** | No | `recon_mae_pixel` ($\|I - R_{\text{raw}} L_{\text{raw}}\|_1$), `recon_mae_log` ($\|r + \ell - i\|_1$), `tv_r` ($\text{TV}(r)$), `smooth2_l` ($\|\nabla^2 \ell\|_2^2$), `r_std` ($\text{std}(R)$ non-collapse check) | Implemented in `src/evaluation.py` |
| **mAP** | — | Object detection mean Average Precision | Not implemented (task is enhancement/decomposition) |

### Running Evaluations
```bash
# Full audit + paired LOL eval15 + unpaired IN_DIR + research experiments + baselines
python evaluate.py all

# Standalone folder scoring (reusable for external baseline predictions)
python evaluate_folder.py --name ours --pred outputs/evaluation/ours_lol_eval15_preds --gt LOL_dataset/eval15/high
```

---

## Results and Visual Comparisons

All results below were **actually executed on the preserved trained checkpoints** using `balanced` preset (`brightness=0.25`, `shadow_lift=0.55`, `color_strength=0.85`, `color_balance=False`, `border_padding=16`, native resolution).

### Quantitative Results (`checkpoints_exdark_full/best.pth`)

| Evaluation Set | Samples | PSNR (dB) | SSIM | LPIPS | NIQE | Pixel Recon MAE | Log Recon MAE | `TV(r)` | `Smooth2(l)` | `R_std` |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|
| **LOL v1 `eval15`** (paired) | 15 | **18.1715** | **0.7207** | `n/a` | — | 0.00770 | 0.23738 | 0.21091 | 2e-06 | 0.12218 |
| **`IN_DIR`** (unpaired) | 32 | — | — | — | `n/a` | 0.02501 | 0.21061 | 0.32258 | 3e-06 | 0.14276 |

### Actual Model Decomposition & Before/After Visuals

> *(Generated locally by `python visualize.py` into `outputs/visualizations/`. Because `outputs/` is in `.gitignore`, regenerate them locally with `python visualize.py` if viewing from a fresh clone.)*

#### Single-Image Decomposition (`IN_DIR/2015_07292.jpg` — `1028 × 753`, `recon_MAE = 0.0152`)
![Actual Trained Model Decomposition for 2015_07292](outputs/visualizations/02_decomposition_01_2015_07292.png)

#### Multi-Image Before & After Gallery (`IN_DIR` Samples)
![Actual Trained Model Before and After Gallery](outputs/visualizations/03_before_after_gallery.png)

#### Mathematical Illustration of Retinex Non-Identifiability (`[Illustrative Mathematical Diagram]`)
![Illustrative Diagram of Retinex Non-Identifiability](outputs/visualizations/01_retinex_ambiguity_diagram.png)

---

## Research Experiments and Ablation Studies

### Completed Experiments (Executed on Existing Trained Weights)

![Quantitative Evaluation Plots](outputs/visualizations/04_evaluation_metrics.png)

#### 1. Existing Checkpoint Ablation on `LOL_dataset/eval15` (15 pairs)
| Checkpoint | PSNR (dB) | SSIM | Pixel Recon MAE | Log Recon MAE | `TV(r)` | `Smooth2(l)` | `R_std` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `checkpoints_exdark_full/best.pth` | **18.1715** | **0.7207** | 0.00770 | 0.23738 | 0.21091 | 2e-06 | 0.12218 |
| `checkpoints_exdark_full/last.pth` | 18.1109 | 0.7182 | 0.00774 | 0.23359 | 0.21901 | 2e-06 | 0.12819 |
| `checkpoints_3000/best.pth` | 18.0120 | 0.7046 | 0.00783 | 0.24656 | 0.18743 | 3e-06 | 0.12583 |
| `checkpoints_3000/last.pth` | 18.0714 | 0.6653 | 0.00765 | 0.23765 | 0.21962 | 3e-06 | 0.12252 |

#### 2. Non-Identifiability & Prior Separation (`retinex_v2.py ambiguity` / `compute_non_identifiability_data`)
| Decomposition Pair | Max Recon Error | `TV(r)` | `Smooth2(l)` | Interpretation |
|---|---:|---:|---:|---|
| True pair $(r, \ell)$ | `0.0` | `0.04113` | `2.292e-05` | Reference piecewise-constant $r$, smooth $\ell$ |
| Spatial gauge shift $(r - c(x),\; \ell + c(x))$ | `1.192e-07` | `0.07071` | `2.324e-05` | Identical image $i$, penalized by higher $\text{TV}(r)$ |
| Constant gauge shift $(r - 0.5,\; \ell + 0.5)$ | `1.192e-07` | `0.04113` | `2.292e-05` | Prior-invariant; resolved by 99th-percentile gauge |

#### 3. Stability Under Additive Gaussian Noise (`IN_DIR`, 10 images)
| Noise $\sigma$ | Mean $\|R_{\text{noisy}} - R_{\text{clean}}\|$ | Mean $\|L_{\text{noisy}} - L_{\text{clean}}\|$ | Enhanced PSNR vs. Clean (dB) | Pixel Recon MAE |
|---:|---:|---:|---:|---:|
| `0.00` | 0.00000 | 0.00000 | `inf` | 0.02427 |
| `0.01` | 0.02475 | 0.01337 | 32.360 | 0.02789 |
| `0.03` | 0.03507 | 0.01811 | 29.005 | 0.03743 |
| `0.05` | 0.04187 | 0.02013 | 27.308 | 0.04698 |
| `0.10` | 0.05117 | 0.02489 | 24.625 | 0.06978 |

#### 4. Exposure Scaling Consistency (`IN_DIR`, 15 images, $I' = k I$)
| Scale $k$ | Expected Shift $\log k$ | Mean $\|R(I) - R(kI)\|$ | $\text{Var}(\ell(kI) - \ell(I))$ | Mean $\ell$ Shift Error |
|---:|---:|---:|---:|---:|
| `0.7` | -0.3567 | 0.01164 | 0.002313 | 0.09004 |
| `0.5` | -0.6931 | 0.02249 | 0.008518 | 0.18104 |
| `0.3` | -1.2040 | 0.03939 | 0.025355 | 0.33533 |

#### 5. Baseline Comparison Framework (`src/baselines.py`)
`Ours (RetinexLogNet)` was evaluated on `LOL_dataset/eval15` saved PNG outputs (**PSNR = 18.171 dB**, **SSIM = 0.7203**). External baseline prediction folders (**RetinexNet**, **Zero-DCE**, **EnlightenGAN**, **SCI**, **RUAS**, **Retinexformer**, **PairLIE**) are not included in this repository and are reported as `not_available` in [`outputs/evaluation/baseline_comparison.csv`](outputs/evaluation/baseline_comparison.csv) until supplied via `--baseline-dir <slug>=<folder>`.

### Planned / Future Ablations (Require Additional Training)
The following ablations are **not** present in the existing checkpoints and would require training separate model variants via `retinex_v2.py train`:
- Reconstruction-only baseline ($\mathcal{L}_{\text{recon}}$ without $\text{TV}(r)$ or $\mathcal{L}_{\text{smooth}}$) to quantify collapse rate (`R_std` $\to 0$).
- Stepwise addition of $\mathcal{L}_{\text{smooth}}$, $\mathcal{L}_{\text{tv}}$, and $\mathcal{L}_{\text{exp}}$.
- Training with real SICE multi-exposure pairs (`--pairs`) and gray-world color regularization (`--w_color > 0`).

---

## Limitations

1. **Scalar Illumination Model:** $L$ has 1 channel (`[B, 1, H, W]`), so colored light sources (e.g., sodium vapor streetlamps or colored indoor LEDs) remain baked into reflectance $R$ unless mitigated post-hoc with `--color-balance on`.
2. **Coarse $12 \times 12$ Illumination Bottleneck:** While guaranteeing edge-free $L$ and preventing reflectance collapse, sharp cast shadow boundaries finer than the $12 \times 12$ grid cannot be represented in $L$ and leak partially into $R$.
3. **Noise vs. Texture Trade-Off:** Under heavy sensor noise ($\sigma \ge 0.05$), pixel-level residuals and high-frequency reflectance variations increase (`|R_noisy - R_clean| = 0.05117` at $\sigma = 0.10$).
4. **Optional Metric Packages & Datasets:** `lpips` and `pyiqa` (NIQE) are not installed in the current environment, and external datasets (LOL v2, MIT-Adobe FiveK, SICE, LIME/DICM/NPE/MEF) and baseline predictions are not bundled.

---

## Future Scope

*(Proposed future extensions — not currently implemented in the trained weights)*

- **Chrominance-Aware Illumination:** Extend $L$ to low-frequency 3-channel RGB illumination with chroma smoothness regularization to separate colored lighting casts from true albedo.
- **Edge-Aware / Structure-Guided Illumination:** Replace fixed $12\times 12$ pooling with edge-preserving guided filtering or multi-scale smooth fields to handle sharp shadow boundaries without absorbing reflectance texture.
- **Joint Multi-Exposure SICE Training:** Fine-tune using real multi-exposure sequences (`--pairs`) rather than purely synthetic scaling $I' = k I$.
- **Learned Shadow Denoising & Color Preservation:** Integrate dedicated noise-level conditioning or raw-domain priors in extremely dark regions.
- **Quantitative Benchmark Expansion:** Evaluate against precomputed outputs from RetinexNet, Zero-DCE, EnlightenGAN, SCI, RUAS, Retinexformer, and PairLIE across LOL v1/v2, SICE, and LIME/DICM/NPE/MEF with `lpips` and `pyiqa` installed.

---

## References

1. **E. H. Land and J. J. McCann**, *"Lightness and Retinex Theory,"* *Journal of the Optical Society of America (JOSA)*, vol. 61, no. 1, pp. 1–11, 1971. DOI: [10.1364/JOSA.61.000001](https://doi.org/10.1364/JOSA.61.000001)
2. **C. Wei, W. Wang, W. Yang, and J. Liu**, *"Deep Retinex Decomposition for Low-Light Enhancement,"* *British Machine Vision Conference (BMVC)*, 2018. [arXiv:1808.04560](https://arxiv.org/abs/1808.04560)
3. **X. Guo, Y. Li, and H. Ling**, *"LIME: Low-Light Image Enhancement via Illumination Map Estimation,"* *IEEE Transactions on Image Processing (TIP)*, vol. 26, no. 2, pp. 982–993, 2017. DOI: [10.1109/TIP.2016.2639450](https://doi.org/10.1109/TIP.2016.2639450)
4. **C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong**, *"Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement (Zero-DCE),"* *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020. DOI: [10.1109/CVPR42600.2020.00185](https://doi.org/10.1109/CVPR42600.2020.00185)
5. **L. Ma, T. Ma, R. Liu, X. Fan, and Z. Luo**, *"Toward Fast, Flexible, and Robust Low-Light Image Enhancement (SCI),"* *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022. DOI: [10.1109/CVPR52688.2022.00555](https://doi.org/10.1109/CVPR52688.2022.00555)
6. **Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, and Y. Zhang**, *"Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement,"* *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023. [arXiv:2303.06705](https://arxiv.org/abs/2303.06705)
7. **Z. Fu, Y. Yang, X. Tu, Y. Huang, X. Ding, and K.-K. Ma**, *"Learning a Simple Low-Light Image Enhancer from Paired Low-Light Instances (PairLIE),"* *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 22252–22261, 2023. DOI: [10.1109/CVPR52729.2023.02131](https://doi.org/10.1109/CVPR52729.2023.02131)
8. **R. Kimmel, M. Elad, D. Shaked, R. Keshet, and I. Sobel**, *"A Variational Framework for Retinex,"* *International Journal of Computer Vision (IJCV)*, vol. 52, no. 1, pp. 7–23, 2003. DOI: [10.1023/A:1022314423998](https://doi.org/10.1023/A:1022314423998)
9. **L. A. Vese and S. J. Osher**, *"Modeling Textures with Total Variation Minimization and Oscillating Patterns in Image Processing,"* *Journal of Scientific Computing*, vol. 19, pp. 553–572, 2003. DOI: [10.1023/A:1025384832106](https://doi.org/10.1023/A:1025384832106)
10. **J.-L. Starck, M. Elad, and D. L. Donoho**, *"Image Decomposition via the Combination of Sparse Representations and a Variational Approach,"* *IEEE Transactions on Image Processing (TIP)*, vol. 14, no. 10, pp. 1570–1582, 2005. DOI: [10.1109/TIP.2005.852206](https://doi.org/10.1109/TIP.2005.852206)
