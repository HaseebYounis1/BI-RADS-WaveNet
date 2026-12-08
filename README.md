# BI-RADS-WaveNet: Physics-Informed Wavelet and Evidential Network for Breast Cancer Detection

This repository provides the complete, standalone, and deterministic PyTorch implementation of **BI-RADS-WaveNet** (accepted at **ICOSST 2026**), a physics-guided evidential deep learning architecture evaluated on the high-resolution **BreastMNIST+** ($224 \times 224$, $N = 780$) B-mode breast ultrasound benchmark.

---

## 1. Scientific & Architectural Overview

Automated deep learning classification of B-mode breast ultrasonography faces three fundamental challenges:
1. **Multiplicative Rayleigh Acoustic Speckle**: Coherent ultrasound backscattering generates multiplicative Rayleigh speckle noise $I(x,y) = R(x,y)\cdot \eta_{\text{Rayleigh}}(x,y)$ that obscures subtle lesion boundaries and induces overfitting in standard spatial convolutions.
2. **Anisotropic BI-RADS Acoustic Geometry**: Under the ACR BI-RADS ultrasound atlas, malignancy manifests through orthogonal directional cues—vertical posterior acoustic shadowing columns ($H \times 1$) beneath desmoplastic tumors and lateral margin spiculation ($1 \times W$)—which isotropic global pooling dilutes.
3. **Unaudited Cross-Split Near-Duplicate Leakage & Miscalibration**: Uncalibrated classifiers fail to separate epistemic ignorance (vacuity) from aleatoric conflict (dissonance) on equivocal lesions and can exhibit optimistic single-split metrics when near-duplicate scans span train, validation, and test partitions.

**BI-RADS-WaveNet** addresses these limitations through four integrated modules:
- **Quasi-Homomorphic 2D Discrete Haar Wavelet Despeckler (`HomomorphicWaveletDespeckler`)**: Applies a variance-stabilising log-transform $\tilde{I} = \log(I + \epsilon)$, decomposes $\{W_{LL}, W_{LH}, W_{HL}, W_{HH}\}$ via orthonormal $2 \times 2$ Haar filters, suppresses diagonal high-frequency speckle ($W_{HH}$) via learnable Donoho soft-thresholding shrinkage $\mathcal{S}_\tau(W_{HH})$, and amplifies horizontal tissue interfaces ($\gamma_{LH}W_{LH}$) and vertical posterior acoustic shadow columns ($\gamma_{HL}W_{HL}$) under a bounded residual gate ($\le 0.22$).
- **Anisotropic BI-RADS Axial-Lateral Morphological Attention (`BIRADSMorphAttention`) & GeM Pooling (`GeMPool2d`)**: Adapts Coordinate Attention (Hou et al., CVPR 2021) with directional $3\times 1$ and $1\times 3$ kernels along the vertical axial beam profile ($H \times 1$) and horizontal lateral margin profile ($1 \times W$) prior to Generalised Mean (GeM) spatial pooling.
- **Asymmetric $\ell_{1.5}$-Regularised Beta Evidential Objective (`AsymmetricRenyiEvidentialLoss`)**: Combines asymmetric cost-sensitive focal cross-entropy ($\gamma_1 = 2.2 > \gamma_0 = 1.2$) with Subjective Logic Beta/Dirichlet risk minimisation and an $\ell_{1.5}$ evidence-shrinkage penalty ($\|\tilde{\boldsymbol{\alpha}} - \mathbf{1}\|_{1.5}^{1.5}$) suppressing spurious non-target evidence.
- **Validation-Tuned Multi-Stream Temperature Calibration & Selective Abstention**: Computes post-fusion Dirichlet parameters $\boldsymbol{\alpha} = \operatorname{softplus}(\mathbf{z}_{\text{full}}) + \mathbf{1}$, calibrated probabilities $\hat{\mathbf{p}}(x) = 0.76\operatorname{softmax}(\mathbf{z}_{\text{full}}/T^*) + 0.24(\boldsymbol{\alpha}/S)$, and epistemic vacuity ($u_{\text{vac}} = 2/S$) / aleatoric dissonance ($u_{\text{diss}}$) to flag equivocal cases for abstention (inspired by ACR BI-RADS 4 clinical triage).

![Figure 1: BI-RADS-WaveNet Architecture, 2D Haar Wavelet Subbands, and Provenance Audit](figures/fig1_architecture_and_wavelet.png)

---

## 2. Dataset Provenance & Acoustic Biomarker Audit

`download_and_audit_breastmnist.py` audits all $780$ B-mode scans in `BreastMNIST+` ($224 \times 224$) using bitwise `SHA-256` digests and 64-bit perceptual difference hashes (`dHash`, connected-component clustering at Hamming distance $\text{HD} \le 6$):

| Cohort / Class | Train / Val | Official Test | Cluster-Disjoint Test | Acoustic Biomarkers (Mean $\pm$ SD) |
| :--- | :---: | :---: | :---: | :--- |
| **Malignant ($y = 1$)** | $147$ / $21$ | $42$ (26.9%) | $33$ (35.5%) | $\rho_{\text{shadow}} = 0.635 \pm 0.27$, $\text{ENL} = 3.61 \pm 2.93$ |
| **Benign / Normal ($y = 0$)** | $399$ / $57$ | $114$ (73.1%) | $60$ (64.5%) | $\rho_{\text{shadow}} = 0.459 \pm 0.28$, $\text{ENL} = 5.41 \pm 4.20$ |
| **Total Benchmark** | $546$ / $78$ | $156$ (100%) | $93$ (59.6% Retained) | $604$ dHash Clusters ($210$ Pairs at $\text{HD} \le 6$) |

---

## 3. Primary Benchmark & Camera-Ready Validation Results

### 3.1 Official Held-Out Test Split ($N = 156$) & Matched Plain Ensemble

| Architecture / Study | Params (M) | FPS ($b=1$) | Accuracy (%) | Balanced Acc (%) | Macro-$F_1$ | Malignant $F_1$ | Sensitivity (%) | Specificity (%) | MCC | ROC-AUC | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (Yang et al., 2023 / MedMNIST+) | 11.18 M | — | 87.80% | — | — | — | — | — | — | 0.9150 | — |
| **ResNet-50** (Doerrich et al., MedMNIST+ 2024) | 23.51 M | — | 89.60% | — | — | — | — | — | — | 0.9300 | — |
| **ViT-B/16 Standard** (MedMNIST+ 2024) | 86.00 M | — | 83.80% | — | — | — | — | — | — | 0.8620 | — |
| **EVA-02 ViT-B/16** (MedMNIST+ 2024) | 86.00 M | — | 84.07% | — | — | — | — | — | — | 0.7770 | — |
| **CONCH Foundation Model** (BioFuse, 2025) | 86.00 M | — | — | — | — | — | — | — | — | 0.9110 | — |
| **ViT-B/16 Optimized** (Wu & Papież, 2025) | 86.00 M | — | 91.67% | — | — | — | — | — | — | 0.9409 | — |
| **DINO ViT-B/16** (MedMNIST+, 2024) | 86.00 M | — | 93.04% | — | — | — | — | — | — | 0.8524 | — |
| **ResNet-18 Baseline** (Trained End-to-End) | 11.18 M | **565.2** | 92.95% | 90.66% | 0.9097 | 0.8675 | 85.71% | 95.61% | 0.8196 | 0.9298 | 0.0599 |
| **ResNet-50 Baseline** (Trained End-to-End) | 23.51 M | 228.7 | 87.82% | 84.15% | 0.8441 | 0.7711 | 76.19% | 92.11% | 0.6882 | 0.9177 | 0.0402 |
| **DenseNet-121 Baseline** (Trained End-to-End) | **6.96 M** | 82.7 | 89.10% | 85.03% | 0.8583 | 0.7901 | 76.19% | 93.86% | 0.7176 | 0.9025 | 0.0283 |
| **Swin-Tiny Transformer** (Trained End-to-End) | 27.52 M | 119.3 | 86.54% | 81.95% | 0.8276 | 0.7470 | 73.81% | 90.35% | 0.6554 | 0.9165 | 0.0552 |
| **ConvNeXt-Tiny Baseline** (Trained End-to-End) | 27.82 M | 278.7 | 91.67% | 89.16% | 0.8933 | 0.8434 | 83.33% | 94.74% | 0.7867 | 0.9355 | 0.0334 |
| **Plain 3-Backbone Ensemble** (DN121+CNX+R18) | 45.96 M | 62.4 | 88.46% | 87.59% | 0.8595 | 0.8000 | 85.71% | 89.47% | 0.7226 | 0.9338 | 0.0793 |
| **BI-RADS-WaveNet Single-Stream (Ours)** | 10.89 M | 75.7 | 92.95% | 89.25% | 0.9068 | 0.8571 | 78.57% | **98.25%** | 0.8167 | 0.9584 | **0.0252** |
| **BI-RADS-WaveNet Full Ensemble (Ours)** | 40.78 M | 55.8 | **95.51%** | **93.17%** | **0.9416** | **0.9136** | **88.10%** | **98.25%** | **0.8844** | **0.9624** | 0.0309 |

- **95% Confidence Intervals ($N=156$):** Accuracy Wilson CI `[91.03, 97.81]%`; 1,000-bootstrap ROC-AUC CI `[0.9307, 0.9907]`, Macro-$F_1$ CI `[0.8976, 0.9826]`.
- **Exact McNemar Tests vs. Full BI-RADS-WaveNet ($N=156$):** vs. ResNet-50 (`12–0`, $p=0.0005$), vs. Plain 3-Backbone Ensemble (`12–1`, $p=0.0034$), vs. ConvNeXt-Tiny (`6–0`, $p=0.0312$), vs. ResNet-18 (`5–1`, $p=0.2188$).

### 3.2 Cluster-Disjoint Test Subset ($N = 93$)

| Architecture | Accuracy (%) | Balanced Acc (%) | Macro-$F_1$ | Malignant $F_1$ | Sensitivity (%) | Specificity (%) | MCC | ROC-AUC | PR-AUC | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 Baseline** | 84.95% | 82.88% | 0.8332 | 0.7812 | 75.76% | 90.00% | 0.6674 | 0.9071 | 0.8889 | 0.0724 |
| **ConvNeXt-Tiny Baseline** | 92.47% | 91.44% | 0.9172 | 0.8923 | 87.88% | 95.00% | 0.8347 | 0.9535 | 0.9458 | **0.0241** |
| **Plain 3-Backbone Ensemble** | 87.10% | 87.27% | 0.8626 | 0.8286 | 87.88% | 86.67% | 0.7287 | 0.9667 | 0.9497 | 0.0916 |
| **BI-RADS-WaveNet Single-Stream (Ours)** | 92.47% | 90.08% | 0.9146 | 0.8852 | 81.82% | 98.33% | 0.8360 | 0.9631 | 0.9590 | 0.0298 |
| **BI-RADS-WaveNet Full Ensemble (Ours)** | **96.77%** | **95.45%** | **0.9640** | **0.9524** | **90.91%** | **100.0%** | **0.9305** | **0.9833** | **0.9782** | 0.0285 |

- **95% Wilson CI ($N=93$):** `[90.94, 98.90]%`; 1,000-bootstrap ROC-AUC CI `[0.9555, 1.0000]`. Accuracy on the 63 excluded near-duplicate test scans was `59/63` (`93.65%`).

### 3.3 Additional Camera-Ready Validation (`run_rebuttal_experiments.py`)

- **3-Seed Stability ($s \in \{42, 123, 2026\}$, Official Split):**
  - Single-Stream BI-RADS-WaveNet: `92.10 ± 0.80%` Acc, `0.9491 ± 0.0112` ROC-AUC.
  - Full BI-RADS-WaveNet Ensemble: `92.73 ± 2.36%` Acc, `0.9584 ± 0.0041` ROC-AUC, `0.9098 ± 0.0259` Macro-$F_1$, `0.8235 ± 0.0483` MCC.
- **Strict Group-Aware 5-Fold Cross-Validation (`StratifiedGroupKFold` over all 604 Clusters, Zero Train/Val/Test Overlap, Full Retraining):**
  - **BI-RADS-WaveNet Full Ensemble:** **`0.9321 ± 0.0440` ROC-AUC** (highest), `86.97 ± 5.89%` Acc, `0.8412 ± 0.0721` Macro-$F_1$.
  - **ConvNeXt-Tiny:** `0.9289 ± 0.0351` ROC-AUC, `89.67 ± 4.31%` Acc, `0.8666 ± 0.0526` Macro-$F_1$.
  - **ResNet-18:** `0.9236 ± 0.0300` ROC-AUC, `86.66 ± 2.32%` Acc, `0.8310 ± 0.0288` Macro-$F_1$.
- **Single-Stream Physics Stem Ablation ($N=156$):**
  - **Learnable Quasi-Homomorphic Haar (Ours):** **`92.95%` Acc, `0.9584` AUC, `0.9068` Macro-$F_1$, `0.0252` ECE**.
  - **Fixed Haar (Frozen $\tau, \gamma$):** `91.03%` Acc, `0.9196` AUC, `0.8782` Macro-$F_1$, `0.0526` ECE.
  - **Same-Size $2\times 2$ Conv Stem:** `91.67%` Acc, `0.9173` AUC, `0.8898` Macro-$F_1$, `0.0473` ECE.
  - **Classical $5\times 5$ Lee Filter:** `89.74%` Acc, `0.9302` AUC, `0.8655` Macro-$F_1$, `0.0596` ECE.
- **Adebayo et al. (2018) Cascading Saliency-Map Sanity Check ($N=42$ Malignant Scans):**
  - Grad-CAM++ Spearman $|\rho|$ drops `1.00 → 0.36 ± 0.21` (Rand. Head) `→ 0.24 ± 0.13` (Rand. Stage-4); SSIM drops `1.00 → 0.01 → -0.11`.

![Figure 2: Comprehensive Benchmark & ROC Comparison](figures/fig2_sota_benchmark_and_roc.png)

![Figure 3: Evidential Calibration, Uncertainty Decomposition, & Selective Abstention](figures/fig3_calibration_and_triage.png)

![Figure 4: Ultrasound Physics Perturbation Stress-Testing & Hardware Pareto Frontier](figures/fig4_ultrasound_stress_and_ablation.png)

![Figure 5: Spatial BI-RADS Attention, Grad-CAM++, & Adebayo Saliency Sanity Verification](figures/fig5_gradcam_and_sanity.png)

---

## 4. Repository Structure

```text
.
├── download_and_audit_breastmnist.py    # Downloads Zenodo BreastMNIST+ (224x224) & runs SHA-256 + 64-bit dHash audit
├── models.py                            # HomomorphicWaveletDespeckler, BIRADSMorphAttention, GeM, baselines, & BI-RADS-WaveNet
├── losses_and_calibration.py            # AsymmetricRenyiEvidentialLoss (L1.5-Beta), post-fusion calibration, ECE/AURC, & metrics
├── train_and_benchmark.py               # End-to-end training, validation-tuned calibration, ablations, stress-tests, & FPS profiling
├── run_rebuttal_experiments.py          # Plain ensemble, Wilson/bootstrap CIs, McNemar, stem ablations, 3-seed, group 5-fold CV, Adebayo check
├── generate_figures.py                  # Deterministic generator for 300-DPI publication figures Fig 1 through Fig 5
├── data/
│   ├── provenance_and_leakage_audit.json# Complete SHA-256, dHash cluster, and acoustic physics audit report
│   └── breastmnist_manifest.csv         # Per-scan split, cluster assignment, and ultrasound physics manifest
├── results/
│   ├── benchmark_summary.json           # Per-model, cluster-disjoint, ablation, perturbation, and statistical metrics
│   └── rebuttal_experiments.json        # Plain ensemble, CIs, McNemar, stem controls, multi-seed, 5-fold CV, & Adebayo saliency metrics
├── figures/
│   └── fig1_*.png .. fig5_*.png         # 5 multi-panel 300-DPI publication figures
├── tests/
│   └── test_birads_wavenet.py           # Automated unit test suite verifying wavelet DWT/IDWT, attention, loss, and metrics
└── requirements.txt                     # Python dependencies
```

---

## 5. Step-by-Step Reproducibility Guide

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Automated Unit Test Suite

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### Step 3: Download & Audit the Official `BreastMNIST+` ($224 \times 224$) Dataset

```bash
python download_and_audit_breastmnist.py
```

### Step 4: Train Models, Run Perturbation Stress-Tests & Profile Hardware

```bash
python train_and_benchmark.py
```

### Step 5: Run Camera-Ready Validation Experiments (Plain Ensemble, CIs, Stem Ablations, Multi-Seed, Group 5-Fold CV, Adebayo Saliency Check)

```bash
python run_rebuttal_experiments.py
```

### Step 6: Regenerate All 5 Publication Figures

```bash
python generate_figures.py
```
