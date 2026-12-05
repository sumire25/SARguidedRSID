# Thesis Experimental Protocol, Training Configurations & Execution Guide (`thesis-framework`)

This document is the complete, reproducible reference for all architectures, training configurations, regularization/stopping methods, evaluation metrics, Weights & Biases (`wandb`) tracking, and parallel single-GPU Kaggle execution for the SAR-guided optical remote sensing dehazing thesis.

---

## 1. Unified Experimental Controls & Fixed Hyperparameters

To ensure valid scientific attribution (directly addressing advisor critiques on uncontrolled comparisons, missing ablations, and convergence stability), **every experiment (`E0–E7`, `E_final`, `E_ctrl`) shares the exact same nuisance hyperparameters and training pipeline** while varying *only* the architectural or loss mechanism under test:

| Parameter | Wave 1 Ablations (30 ep) | Wave 2 Final Benchmark (150 ep) | Rationale |
| :--- | :---: | :---: | :--- |
| **Hardware** | Single GPU (`P100` or `T4`) | Single GPU (`P100` or `T4`) | Zero multi-GPU/DDP failure risk |
| **Input Resolution** | `256 × 256` synchronized crops | `256 × 256` synchronized crops | Fits Kaggle VRAM with `batch_size=6` |
| **Batch Size** | `6` (`accumulation_steps=1`) | `6` (`accumulation_steps=1`) | Matches DehazeMamba's batch size (`6`) |
| **Precision** | AMP FP16 forward / **FP32 losses & metrics** | AMP FP16 forward / **FP32 losses & metrics** | Fast throughput with zero NaN in FFT/SSIM/CIEDE2000 |
| **Optimizer** | `AdamW` (`weight_decay=1e-4`) | `AdamW` (`weight_decay=1e-4`) | Matches DehazeMamba optimizer family |
| **Learning Rate** | `2e-4 → 1e-6` (cosine decay) | `2e-4 → 1e-6` (cosine decay) | Matches DehazeMamba LR bounds |
| **LR Warmup** | Linear warmup: **2 epochs** | Linear warmup: **5 epochs** | Stabilizes early attention/VIB gradients |
| **Stage LR Ratio** | `gray_joint_lr_scale = 1.0` | `gray_joint_lr_scale = 1.0` | **Fairness fix:** removes hidden LR asymmetry between Stage 1 and Stage 2 |
| **Gradient Clipping** | Global L2 norm `1.0` | Global L2 norm `1.0` | Logged every epoch (`grad_norm`) for stability proof |
| **Training Mode** | `e2e` (joint from epoch 1) | `e2e` (joint from epoch 1) | Identical end-to-end optimization across 1-stage and 2-stage models |
| **SAR Dropout** | `0.10` | `0.10` | Prevents brittle over-reliance on SAR |
| **Data Augmentation** | Synchronized random crop + 8-way dihedral (90° rot + flip) | Same | Strictly identical across hazy RGB, SAR, and GT |
| **Train / Val Split** | `5,400 / 600` (`split_seed=42`) | `5,400 / 600` (`split_seed=42`) | **Fixed across all seeds** (`seed=42, 123, 456` only changes model init & shuffle!) |
| **Test Split** | `2,000` official MRSHaze test pairs | `2,000` official MRSHaze test pairs | Sealed during training; evaluated full-frame (`512×512`) |
| **Validation Cadence** | Every **3 epochs** (`val_every=3`) | Every **5 epochs** (`val_every=5`) | Cuts redundant 600-image full-res eval overhead while logging full convergence curves |
| **Milestone Checkpoints** | — | `save_milestones: [30]` | Automatically saves `epoch_30.pt` so 150-ep models also enter the 30-ep Table A apples-to-apples |
| **Time Guard** | `max_hours: 10.5` | `max_hours: 10.5` | Clean atomic checkpoint stop before Kaggle's 12 h hard limit |

---

## 2. Stopping Criteria, Model Selection & Dynamic Scheduling Methods

### 2.1 Why Early Stopping Is Disabled (`null`) in Controlled Ablations—and How Best-Checkpoint Selection Works
- **Controlled Ablations & Final Runs (`early_stopping_patience: null`):**
  In fixed-budget architectural comparisons (`researchProcess.md` §2 & §4), terminating some architectures early alters their cosine learning-rate decay trajectory and total optimizer updates, confounding architectural quality with convergence speed. Therefore, **all controlled runs complete their full scheduled cosine horizon** (30 or 150 epochs) and select the final checkpoint via **Best Validation Checkpoint Selection (`best.pt`)** at the epoch achieving the highest full-frame validation PSNR.
- **Optional Early Stopping (Supported in `train.py`):**
  For exploratory tuning runs, setting `train.early_stopping_patience: 10` and `train.early_stopping_min_delta: 0.01` in any YAML stops training cleanly after 10 consecutive validation evaluations without $\ge 0.01$ dB PSNR improvement while preserving `best.pt` and `last.pt`.

### 2.2 Dynamic Weight Scheduling (DWS) for SIBF Channel-VIB (`E5`, `E_final`)
Following **IB-HFN** (Guo et al., 2026, Section III-C2 & Table VI), activating the Variational Information Bottleneck KL penalty at epoch 0 causes premature channel collapse before cross-modal spatial alignment stabilizes. We implement smooth **Dynamic Weight Scheduling** (`dws_kl_scale` in `graytocolor/losses.py`):
$$\beta(e) = \begin{cases} 0, & e < E_{\text{warm}} \\ \beta_{\max} \cdot \frac{1}{2}\left(1 - \cos\left(\pi \frac{e - E_{\text{warm}} + 1}{E_{\text{total}} - E_{\text{warm}}}\right)\right), & e \ge E_{\text{warm}} \end{cases}$$
with $\beta_{\max} = 10^{-3}$, $\mu_{\text{prior}} = -2.0$, and $E_{\text{warm}} = 3$ (for 30-ep ablations) or $E_{\text{warm}} = 10$ (for 150-ep runs).

### 2.3 Shared Base Loss vs. Intervention-Specific Losses
All architectures (`E0–E7`) optimize the **exact same base multi-domain loss** on their final reconstructed output:
$$\mathcal{L}_{\text{base}} = 1.0\,\mathcal{L}_1^{\text{RGB}} + 0.5\,\mathcal{L}_1^{\text{chroma}} + 0.2\,\mathcal{L}_{\text{SSIM}}^{\text{RGB}} + 1.0\,\mathcal{L}_1^{Y'} + 0.2\,\mathcal{L}_{\text{SSIM}}^{Y'} + 0.1\,\mathcal{L}_{\text{edge}}^{Y'} + 0.05\,\mathcal{L}_{\text{FFT}}^{\text{RGB}} + 0.05\,\mathcal{L}_{\text{gate}}$$
*(where `gate = 0` for `E0` optical-only)*. Only the tested intervention modifies/adds terms:
- **`E2` (CSAM):** `+ 0.1 * csam_aux` (multi-scale L1 supervision on CSAM's learnable color calibration matrix $W_{\text{color}}$).
- **`E5` (SIBF-SAR):** `+ beta(e) * kl` (Channel-VIB speckle suppression) `+ 0.5 * identity` on clean optical–SAR pairs sampled at `clean_sample_prob = 0.15` (clear-sky misguidance suppression).
- **`E6` (ICLR-YCbCr):** replaces unweighted $\mathcal{L}_1^{\text{chroma}}$ with luminance-error-weighted **YCbCr-CCL** (`use_ccl: true`), `+ 0.2 * cov` (inter-chrominance covariance constraint), and `+ 0.1 * sam` (differentiable RGB Spectral Angle Mapper loss).

---

## 3. Complete Experiment Matrix & Verified Capacity Parity

All models are capacity-matched around the `E4` baseline (`width=32`, `depth=2` → **1,326,414 active parameters**), eliminating DehazeMamba's 2.75× SAR-ablation capacity confound:

| Config File | Arch | Width | Active Params | Δ vs. E4 | Specific Scientific Contrast |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `configs/e0_optical_rgb.yaml` | `optical_rgb` | 62 | 1,294,443 | −2.41% | True SAR value at matched capacity (`use_sar=False`) |
| `configs/e1_sar_rgb.yaml` | `sar_rgb` | 38 | 1,326,058 | −0.03% | Conventional 1-stage SAR–RGB baseline |
| `configs/e2_sar_rgb_csam.yaml` | `sar_rgb_csam` | 38 | 1,381,968 | +4.19% | Primary color-calibrated 1-stage competitor (**MCAF-Net CSAM**) |
| `configs/e3_sar_parallel_ycc.yaml` | `sar_parallel_ycc` | 38 | 1,326,058 | −0.03% | Isolates Y′CbCr + gamut mapping vs. `E1`, and 2-stage sequentiality vs. `E4` |
| `configs/e4_sar_twostage_ycc.yaml` | `sar_twostage_ycc` | 32 | **1,326,414** | **0.00%** | Baseline 2-stage Y′→CbCr (`SARguidedRSID` reference) |
| `configs/e4r_twostage_restricted.yaml` | `sar_twostage_ycc` | 32 | 1,304,686 | −1.64% | Zeroes lateral SAR features & haze mask into Stage 2 |
| `configs/e5_twostage_sibf.yaml` | `sar_twostage_ycc` | 32 | 1,257,876 | −5.17% | **`SIBF-SAR`** (Channel-VIB + Clamped Gate + Dirac skip + High-Pass SAR + Identity Reg) |
| `configs/e6_twostage_iclr.yaml` | `sar_twostage_ycc` | 32 | 1,402,933 | +5.77% | **`ICLR-YCbCr`** (`MAFM` + `YCbCr-CCL` + `SAM` loss) |
| `configs/e7_twostage_sscm.yaml` | `sar_twostage_ycc` | 32 | 1,376,464 | +3.77% | **`SSCM-Chroma`** (bottleneck SAR-indexed non-local chroma cross-attention) |
| `configs/e_final_composite_150ep.yaml` | `sar_twostage_ycc` | 32 | 1,384,445 | +4.38% | Full composite (150 ep + Ep-30 milestone; prune any non-helpful module at Gate 1!) |
| `configs/e_ctrl_csam_150ep.yaml` | `sar_rgb_csam` | 38 | 1,381,968 | +4.19% | Full 150-ep single-stage calibrated competitor (+ Ep-30 milestone) |

---

## 4. Evaluation Metrics & Paired SAR Stress-Test Protocol

Every completed run automatically executes:
1. **Full 2,000-Image Float Test Evaluation (`infer.py`, native `512×512`):**
   - **Color Fidelity:** Exact Sharma (2005) **CIEDE2000 ($\Delta E_{00}$)** (sRGB D65 → CIELAB), **SAM (deg)**, **Chroma MAE ($C_b$, $C_r$)**, **Gamut contraction fraction**.
   - **Structure & Fidelity:** **Final-Y′ SSIM & PSNR** (always derived from final RGB so 1-stage and 2-stage models are strictly apples-to-apples), RGB PSNR, RGB SSIM, Edge Gradient MAE, ERGAS.
2. **Zero-Retraining 8-Condition Paired SAR Stress Test (`graytocolor/stress_test.py`, 200 fixed test IDs + 100 clear GT pairs):**
   - `clean_sar` (baseline reference)
   - `sar_noise_003` (additive Gaussian $\sigma = 0.03$, deterministic RNG)
   - `sar_noise_010` (additive Gaussian $\sigma = 0.10$)
   - `sar_shift_2px` (balanced directional 2-px geometric shift, replicate padding)
   - `sar_shift_4px` (balanced directional 4-px geometric shift)
   - `sar_permuted` (deterministic derangement: mismatched scene's SAR!)
   - `sar_zero` (absent SAR)
   - `clean_optical_maa` (clear GT optical + matching SAR → Clear-Sky Mean Absolute Alteration & $\Delta E_{00}$)

---

## 5. Weights & Biases (`wandb`) & Parallel Kaggle Execution Workflow

### 5.1 Setting Up Your W&B Academic Account (2 Minutes)
1. Sign up at [wandb.ai](https://wandb.ai) using your university email (Academic Plan = unlimited private projects + 100 GB artifact storage).
2. Create a team (or project `sar-guided-rsid`) and copy your `WANDB_API_KEY` from `wandb.ai/authorize`.
3. On Kaggle: **Add-ons → Secrets → Add a new secret → Label: `WANDB_API_KEY`**.
4. **Zero-crash guarantee:** If a friend runs without `WANDB_API_KEY` (or if W&B is unreachable), `train.py` and `kaggle/worker.py` automatically continue offline and still produce the complete `<2 MB` **`results_light_<exp>_s<seed>.zip`** in `/kaggle/working/`.

### 5.2 Launching Parallel Wave 1 (9 Jobs × 30 Epochs, ~5.5–6 h Each)
Open a fresh single-GPU Kaggle Notebook (`P100` or single `T4`, **Internet ON**, attach `MRSHaze` dataset), paste `kaggle/launch_template.py`, set `CONFIG` (one of `e0` through `e7`) and `SEED = 42`, and click **Save & Run All (Commit)**.

### 5.3 Chaining 150-Epoch Wave 2 Runs Across 2 Kaggle Sessions (Zero Multi-GPU Risk)
- **Session 1 (Epochs 1–80, ~9.5–10 h):**
  - `CONFIG = "configs/e_final_composite_150ep.yaml"`, `SEED = 42`, `STOP_AFTER_EPOCH = 80`, `SKIP_EVAL = True`.
  - Automatically saves `epoch_30.pt` (for Table A) and `last.pt` (at epoch 80) in Kaggle Output.
- **Session 2 (Epochs 81–150 + Full Eval + Stress Test, ~9.5 h):**
  - Attach Session 1's Notebook Output via **Add Input → Your Work**.
  - Set `RESUME_PATH = "/kaggle/input/<session1-slug>/runs/e_final_composite_150ep_s42/last.pt"`, `STOP_AFTER_EPOCH = None`, `SKIP_EVAL = False`.
  - Resumes exact optimizer/LR/RNG state AND appends smoothly to the **same W&B run ID**! Automatically evaluates both `best.pt` (150-ep Table B) and `epoch_30.pt` (30-ep Table A)!

### 5.4 Multi-Seed Stability (Wave 2, Parallel)
On 4 parallel single-GPU sessions (30 epochs, ~5.5 h each), run:
- `E_ctrl` with `SEED = 123` and `SEED = 456`
- `E_final` with `SEED = 123` and `SEED = 456`

### 5.5 Local Aggregation into Thesis Tables & Paired Bootstrap 95% CIs
Drop all downloaded `results_light_*.zip` files into `./collected_results/` (or pull straight from W&B) and run:
```bash
python scripts/aggregate_report.py \
  --from-dir ./collected_results \
  --out-dir ./thesis_tables \
  --compare-a e2_sar_rgb_csam_s42 \
  --compare-b e_final_composite_150ep_s42
```
Or directly from Weights & Biases:
```bash
python scripts/aggregate_report.py \
  --from-wandb <your-entity>/sar-guided-rsid \
  --out-dir ./thesis_tables
```
Outputs `summary_comparison.csv`, `table_main.tex`, `stress_test_comparison.csv`, and `paired_ci_*.json`.
