# Project Implementation & Verification Report

**Project:** *Retinex Decomposition Revisited: Identifiability and Stable Priors for Self-Supervised Low-Light Enhancement*  
**Mode:** Completion and integration using **already-trained `RetinexLogNet` weights** (zero retraining performed; all original checkpoints preserved).

---

## 1. Initial Codebase Audit

### Existing Completed Modules (Preserved)
- [`retinex_v2.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/retinex_v2.py):
  - `RetinexLogNet(ch=32)` with `EPS = 1e-3`, `GRID = 12` (predicts `r = -softplus(...) <= 0` via U-Net encoder/decoder and `l` via a `12x12` coarse adaptive-pooled map bilinearly upsampled to `(H, W)`).
  - `IdentifiabilityLoss` (`recon`, `tv_r`, `smooth2`, `gauge` at 99th percentile of `r`, `exp`, optional `color`).
  - Enhancement math (`decompose`, `enhance_batch`, `normalize_illumination`, `scale_reflectance`, `prepare_reflectance`, `combine`), metrics (`psnr`, `ssim`), training loop (`train`, `run_epoch`), and CLI commands (`ambiguity`, `synth`, `train`, `test`, `consistency`, `eval_paired`).
- [`evaluate_folder.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/evaluate_folder.py):
  - Folder-based PSNR/SSIM evaluation with optional `lpips` and `pyiqa` (NIQE) support, gracefully reporting `n/a` when optional packages are absent.

### Existing Incomplete / Missing Project Components (Now Completed)
1. **Configuration & logging management:** No YAML config or structured logger existed; paths/hyperparameters were CLI-only.
2. **Safe checkpoint inspection & strict loading:** `retinex_v2.load_model` lacked format inspection (`.pth`/`.pt`/`.ckpt`/`.safetensors`), metadata extraction, key/shape mismatch reporting, and multi-checkpoint discovery.
3. **Production single-image & batch inference:** `test_cmd` forced `max_size=512`, `ImageFolder._load` silently replaced corrupted files with all-zero tensors, and there was no batch summary report or per-image finiteness/dimension verification. Also `F.pad(..., mode="reflect")` fails if image dimensions are smaller than `border_padding` (fixed in `src/inference.py:safe_decompose`).
4. **Interactive UI:** No Streamlit web app existed.
5. **Comprehensive evaluation & baseline suite:** No dataset availability audit, no unified decomposition + restoration evaluation script, no noise-stability experiment on real images using the trained model, no SICE loader, and no multi-baseline comparison framework.
6. **Research visualizations & tests:** `ambiguity` and `synth` only printed text to stdout; no visual plots or automated pytest suite existed.

---

## 2. Checkpoint & Dataset Inventory

### Trained Checkpoints (SHA-256 Verified Untouched)
- `checkpoints_exdark_full/best.pth` (`sha256=b904cb322f9e`, 2,045,870 B) — **Selected as default** (trained on full ExDark, best LOL `eval15` metrics).
- `checkpoints_exdark_full/last.pth` (`sha256=60fc5694e14c`, 2,045,870 B)
- `checkpoints_3000/best.pth` (`sha256=324f032865ca`, 2,045,870 B)
- `checkpoints_3000/last.pth` (`sha256=0c0c34c5f0d1`, 2,045,870 B)
- All four files are `OrderedDict` state dicts containing 26 tensors matching `RetinexLogNet(ch=32)` with `strict=True`, 0 missing keys, and 0 unexpected keys.

### Dataset Availability
- **Available on disk:**
  - `LOL_dataset/eval15` (15 paired test images — used for evaluation)
  - `LOL_dataset/our485` (485 paired training images — not used for retraining)
  - `ExDark` (7,363 unpaired low-light images)
  - `IN_DIR` (32 unpaired test images)
- **Not present on disk (reported as `UNAVAILABLE`):** LOL v2, MIT-Adobe FiveK, SICE, LIME, DICM, NPE, MEF. No problem statement PDF was present in the workspace.
- **Missing optional Python packages:** `lpips` and `pyiqa` are not installed in the Python 3.13 environment, so LPIPS and NIQE are reported as `n/a` rather than fabricated.

---

## 3. Modules Added

- [`config.yaml`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/config.yaml), [`src/config.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/config.py), [`src/logging_utils.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/logging_utils.py)
- [`src/model_loader.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/model_loader.py)
- [`src/inference.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/inference.py), [`infer.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/infer.py)
- [`app.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/app.py), [`.streamlit/config.toml`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/.streamlit/config.toml)
- [`src/evaluation.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/evaluation.py), [`src/baselines.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/baselines.py), [`evaluate.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/evaluate.py)
- [`src/visualizations.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/src/visualizations.py), [`visualize.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/visualize.py)
- [`tests/test_retinex.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/tests/test_retinex.py), [`tests/conftest.py`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/tests/conftest.py)
- [`requirements.txt`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/requirements.txt), [`README.md`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/README.md)

---

## 4. Observed Experimental Results (Existing Trained Weights)

### A. Checkpoint Ablation on `LOL_dataset/eval15` (15 pairs, native resolution, `balanced` preset)
| Checkpoint | PSNR (dB) | SSIM | Pixel Recon MAE |
|---|---:|---:|---:|
| `checkpoints_exdark_full/best.pth` | **18.1715** | **0.7207** | 0.00770 |
| `checkpoints_exdark_full/last.pth` | 18.1109 | 0.7182 | 0.00774 |
| `checkpoints_3000/best.pth` | 18.0120 | 0.7046 | 0.00783 |
| `checkpoints_3000/last.pth` | 18.0714 | 0.6653 | 0.00765 |

On `checkpoints_exdark_full/best.pth` (`LOL eval15`): `recon_mae_log = 0.23738`, `tv_r = 0.21091`, `smooth2_l = 2e-06`, `r_std = 0.12218` (clearly non-collapsed).  
On `IN_DIR` (32 unpaired images): `recon_mae_pixel = 0.02501`, `recon_mae_log = 0.21061`, `tv_r = 0.32258`, `smooth2_l = 3e-06`, `r_std = 0.14276`.

### B. Non-Identifiability & Identifiability Priors (`make_signals`)
- True pair `(r, l)`: `recon_max_err = 0.0`, `TV(r) = 0.04113`, `smooth2(l) = 2.292e-05`
- Spatially shifted `(r - c(x), l + c(x))`: `recon_max_err = 1.192e-07`, `TV(r) = 0.07071` (penalized), `smooth2(l) = 2.324e-05`
- Constant shift `(r - 0.5, l + 0.5)`: `recon_max_err = 1.192e-07`, `TV(r) = 0.04113`, `smooth2(l) = 2.292e-05` (the single global-scale degree of freedom fixed by the 99th-percentile gauge).

### C. Noise Stability (`IN_DIR`, 10 images)
| Noise `sigma` | Mean \|R_noisy - R_clean\| | Mean \|L_noisy - L_clean\| | Enhanced PSNR vs Clean (dB) |
|---:|---:|---:|---:|
| 0.00 | 0.00000 | 0.00000 | inf |
| 0.01 | 0.02475 | 0.01337 | 32.360 |
| 0.03 | 0.03507 | 0.01811 | 29.005 |
| 0.05 | 0.04187 | 0.02013 | 27.308 |
| 0.10 | 0.05117 | 0.02489 | 24.625 |

### D. Exposure Scaling Consistency (`IN_DIR`, 15 images, `I' = k * I`)
| Scale `k` | Expected `log(k)` | Mean \|R(I) - R(kI)\| | Var(`l(kI) - l(I)`) | Mean `l` Shift Error |
|---:|---:|---:|---:|---:|
| 0.7 | -0.3567 | 0.01164 | 0.002313 | 0.09004 |
| 0.5 | -0.6931 | 0.02249 | 0.008518 | 0.18104 |
| 0.3 | -1.2040 | 0.03939 | 0.025355 | 0.33533 |

### E. Baseline Comparison Status
`Ours (RetinexLogNet)` was evaluated on `LOL_dataset/eval15` (`PSNR=18.171`, `SSIM=0.7203` on saved PNG outputs). Prediction folders for `RetinexNet`, `Zero-DCE`, `EnlightenGAN`, `SCI`, `RUAS`, `Retinexformer`, and `PairLIE` are not present in the workspace and are explicitly reported as `not_available` in [`outputs/evaluation/baseline_comparison.csv`](file:///c:/Users/adity/OneDrive/Pictures/Screenshots/Retinex/Retinex/outputs/evaluation/baseline_comparison.csv).

---

## 5. Verification Summary
- `python -m py_compile` passed on all Python modules.
- `pytest -v` passed **8 / 8** tests.
- `python infer.py single` and `python infer.py batch` succeeded on `IN_DIR` images preserving original resolution (`1028x753 -> 1028x753`) and generating `batch_summary.csv`/`.json`.
- `python evaluate.py all` and `python visualize.py` completed and saved all JSON/CSV reports and PNG figures.
- `streamlit.testing.v1.AppTest` verified `app.py` loads `checkpoints_exdark_full/best.pth` strictly (`26` tensors, `ch=32`) and renders without exceptions.
- SHA-256 verification confirmed all 4 original `.pth` checkpoint files are completely unmodified.
