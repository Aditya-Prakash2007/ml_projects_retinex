# Retinex Decomposition Revisited: Identifiability and Stable Priors for Self-Supervised Low-Light Enhancement

Completed inference, evaluation, research visualization, and interactive UI project built around the existing trained **`RetinexLogNet`** model (`retinex_v2.py`) and its preserved checkpoint weights.

> **Important:** No model retraining is performed by the inference, UI, or evaluation pipelines. All outputs use your already-trained `.pth` weights loaded strictly into `RetinexLogNet`.

---

## Project Structure

```text
Retinex/
├── retinex_v2.py              # Original model (RetinexLogNet), losses, priors, and theory CLI
├── evaluate_folder.py         # Existing folder-level metric evaluator (PSNR/SSIM/LPIPS/NIQE)
├── config.yaml                # Centralized configuration (relative paths, checkpoints, presets)
├── infer.py                   # Single-image & batch inference CLI
├── evaluate.py                # Dataset audit, paired/unpaired eval, research experiments & baselines CLI
├── visualize.py               # Research figure & diagram generator CLI
├── app.py                     # Streamlit interactive enhancement & decomposition UI
├── requirements.txt           # Python dependencies
├── PROJECT_REPORT.md          # Implementation audit & experimental findings report
├── .streamlit/config.toml     # Local Streamlit configuration
├── src/
│   ├── config.py              # YAML config & device/path resolution
│   ├── logging_utils.py       # Console + file logging setup
│   ├── model_loader.py        # Safe checkpoint inspector & strict RetinexLogNet loader
│   ├── inference.py           # Single-image & resilient batch enhancement pipeline
│   ├── evaluation.py          # Paired/unpaired metrics & research experiments
│   ├── baselines.py           # Unified baseline comparison suite
│   └── visualizations.py      # Matplotlib figures (model predictions & ambiguity diagram)
├── tests/
│   ├── conftest.py
│   └── test_retinex.py        # Automated pytest verification suite
├── checkpoints_exdark_full/   # Preserved trained weights (default: best.pth)
├── checkpoints_3000/          # Preserved earlier trained weights
├── LOL_dataset/               # eval15 (15 test pairs) & our485 (485 train pairs, not used for retraining)
├── ExDark/                    # 7,363 unpaired low-light images
└── IN_DIR/                    # 32 sample low-light test images
```

---

## Trained Checkpoints (Preserved Untouched)

| Checkpoint | Size | SHA-256 Prefix | Keys Match `RetinexLogNet(ch=32)` | LOL `eval15` PSNR / SSIM | Role |
|---|---:|---|---|---|---|
| `checkpoints_exdark_full/best.pth` | 2,045,870 B | `b904cb322f9e` | 26 / 26 (strict) | **18.1715 / 0.7207** | **Default** |
| `checkpoints_exdark_full/last.pth` | 2,045,870 B | `60fc5694e14c` | 26 / 26 (strict) | 18.1109 / 0.7182 | Comparison |
| `checkpoints_3000/best.pth` | 2,045,870 B | `324f032865ca` | 26 / 26 (strict) | 18.0120 / 0.7046 | Comparison |
| `checkpoints_3000/last.pth` | 2,045,870 B | `0c0c34c5f0d1` | 26 / 26 (strict) | 18.0714 / 0.6653 | Comparison |

---

## Installation

```bash
pip install -r requirements.txt
```

Optional perceptual / no-reference metrics (not required for core inference or PSNR/SSIM):
```bash
pip install lpips pyiqa
```

---

## How to Run

### 1. Interactive Streamlit Web App
```bash
streamlit run app.py
```
- Loads the existing trained weights once via `@st.cache_resource` (no retraining).
- Supports uploading an image or selecting a sample from `IN_DIR` / `LOL_dataset/eval15/low`.
- Displays before/after comparison, processing time, reflectance (`R`), illumination (`L`), reconstructed (`R_raw ⊙ L_raw`), gain map, and PNG downloads.

### 2. Single-Image Inference
```bash
python infer.py single --input IN_DIR/2015_07292.jpg --out outputs/inference
```
Optional flags: `--ckpt checkpoints_3000/best.pth`, `--preset natural|balanced|bright`, `--brightness 0.25`, `--shadow-lift 0.55`, `--color-strength 0.85`, `--color-balance on|off`, `--max-size 512`, `--device cpu|cuda|auto`.

### 3. Batch Folder Inference
```bash
python infer.py batch --input IN_DIR --out outputs/batch --save-comparisons
```
- Preserves relative filenames, skips corrupted/unsupported files gracefully without aborting, and writes `batch_summary.csv` and `batch_summary.json`.

### 4. Evaluation, Research Experiments & Baseline Framework
```bash
# Run everything (audit, LOL eval15 paired, IN_DIR unpaired, noise/exposure/ablation, baselines)
python evaluate.py all

# Or individual subcommands:
python evaluate.py audit
python evaluate.py paired
python evaluate.py unpaired --input IN_DIR --max-images 32
python evaluate.py research
python evaluate.py baselines --baseline-dir zero_dce=path/to/zero_dce_preds --baseline-dir sci=path/to/sci_preds
```

### 5. Research Visualizations
```bash
python visualize.py
```
Generates figures in `outputs/visualizations/`:
- `01_retinex_ambiguity_diagram.png` — **[Illustrative Mathematical Diagram]** of Retinex non-identifiability (`i = r + l = (r - c) + (l + c)`).
- `02_decomposition_*.png` — **[Actual Trained Model Output]** 6-panel decomposition (`Input`, `Enhanced`, `R`, `L`, `R*L`, `Residual`).
- `03_before_after_gallery.png` — **[Actual Trained Model Output]** multi-image gallery.
- `04_evaluation_metrics.png` — **[Actual Trained Model Evaluation]** checkpoint ablation, noise stability, and exposure consistency plots.

### 6. Automated Tests
```bash
pytest -v
```

---

## Feature Distinction: Trained vs. Evaluable vs. Requires Retraining

| Category | Features |
|---|---|
| **Already Implemented & Trained in Existing Weights** | `RetinexLogNet(ch=32)` log-domain decomposition (`r <= 0`, `l` on `12x12` coarse grid), reconstruction loss, `TV(r)` piecewise-constant prior, `smooth2(l)` illumination smoothness, 99th-percentile gauge loss, synthetic exposure consistency, and denoising consistency during training. |
| **Evaluable Using Existing Weights (No Retraining)** | Single/batch inference at native resolution, Streamlit UI, LOL v1 `eval15` paired evaluation (PSNR/SSIM + optional LPIPS), ExDark/`IN_DIR` unpaired evaluation (decomposition metrics + optional NIQE), noise stability sweep, exposure scaling consistency, checkpoint ablation, baseline prediction-folder comparison. |
| **Would Require Additional Training (Not Performed)** | Training on real SICE multi-exposure pairs (`--pairs`), enabling gray-world color loss (`--w_color > 0` during training), or training/fine-tuning baseline architectures (`RetinexNet`, `Zero-DCE`, `EnlightenGAN`, `SCI`, `RUAS`, `Retinexformer`, `PairLIE`). |
