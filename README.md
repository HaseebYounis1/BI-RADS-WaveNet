# BI-RADS-WaveNet: Homomorphic Wavelet Despeckling, Anisotropic Morphological Attention, and Rényi-Calibrated Evidential Triage for Breast Ultrasound Oncology

This repository provides the complete, standalone, and deterministic PyTorch implementation of **BI-RADS-WaveNet**, a physics-guided evidential deep learning architecture evaluated on the high-resolution **BreastMNIST+** ($224 \times 224$, $N = 780$) B-mode breast ultrasound oncology benchmark.

---

## 1. Scientific & Architectural Overview

Automated deep learning classification of B-mode breast ultrasonography faces three fundamental challenges:
1. **Multiplicative Rayleigh Acoustic Speckle**: Coherent ultrasound backscattering generates multiplicative Rayleigh speckle noise $I(x,y) = R(x,y)\cdot \eta_{\text{Rayleigh}}(x,y)$ that obscures subtle lesion boundaries and induces overfitting in standard spatial convolutions.
2. **Anisotropic BI-RADS Acoustic Geometry**: Under the ACR BI-RADS ultrasound atlas, malignancy is characterized by orthogonal geometric cues—vertical posterior acoustic shadowing columns ($H \times 1$) beneath desmoplastic tumors and lateral margin spiculation ($1 \times W$)—which isotropic global pooling dilutes.
3. **Cross-Split Near-Duplicate Leakage & Miscalibration**: Uncalibrated classifiers fail to separate epistemic ignorance (vacuity) from aleatoric conflict (dissonance) on borderline BI-RADS 4 lesions requiring core-needle biopsy verification.

**BI-RADS-WaveNet** addresses these limitations through four integrated modules:
- **Homomorphic 2D Discrete Haar Wavelet Despeckler (`HomomorphicWaveletDespeckler`)**: Maps multiplicative speckle into an additive log-domain $\tilde{I} = \log(I + \epsilon)$, decomposes $\{W_{LL}, W_{LH}, W_{HL}, W_{HH}\}$ via orthonormal $2 \times 2$ Haar filters, suppresses diagonal high-frequency Rayleigh speckle ($W_{HH}$) via learnable Donoho soft-thresholding shrinkage $\mathcal{S}_\tau(W_{HH})$, and amplifies horizontal tissue interfaces ($\gamma_{LH}W_{LH}$) and vertical posterior acoustic shadow columns ($\gamma_{HL}W_{HL}$).
- **Anisotropic BI-RADS Axial-Lateral Morphological Attention (`BIRADSMorphAttention`) & GeM Pooling (`GeMPool2d`)**: Decomposes intermediate feature maps into vertical axial beam profiles ($H \times 1$) and horizontal lateral margin profiles ($1 \times W$) to modulate multi-scale representations prior to Generalized Mean (GeM) spatial pooling.
- **Asymmetric Rényi-Regularized Beta Evidential Objective (`AsymmetricRenyiEvidentialLoss`)**: Combines asymmetric cost-sensitive focal cross-entropy ($\gamma_1 = 2.2 > \gamma_0 = 1.2$) with Subjective Logic Beta/Dirichlet risk minimization and Rényi divergence regularization ($\rho = 1.5$).
- **Dual-Branch Evidential Posterior & Selective Biopsy Triage Gate**: Computes calibrated probabilities $\hat{\mathbf{p}}(x) = 0.76\operatorname{softmax}(\mathbf{z}/T^*) + 0.24(\boldsymbol{\alpha}/S)$ and ranks diagnostic reliability via epistemic vacuity $u_{\text{vac}} = 2/S$ and aleatoric dissonance $u_{\text{diss}}$ to route ambiguous BI-RADS 4 scans to biopsy verification.

![Figure 1: BI-RADS-WaveNet Architecture, 2D Haar Wavelet Subbands, and Provenance Audit](figures/fig1_architecture_and_wavelet.png)

---

## 2. Dataset Provenance & Acoustic Biomarker Audit

`download_and_audit_breastmnist.py` audits all $780$ B-mode scans in `BreastMNIST+` ($224 \times 224$) using cryptographic `SHA-256` digests and 64-bit perceptual difference hashes (`dHash`, Hamming distance $\text{HD} \le 6$):

| Cohort / Class | Train / Val | Official Test | Cluster-Disjoint Leak-Free Test | Acoustic Biomarkers (Mean $\pm$ SD) |
| :--- | :---: | :---: | :---: | :--- |
| **Malignant ($y = 1$)** | $147$ / $21$ | $42$ (26.9%) | $33$ (35.5%) | $\rho_{\text{shadow}} = 0.635 \pm 0.267$, $\text{ENL} = 3.61 \pm 2.93$ |
| **Benign / Normal ($y = 0$)** | $399$ / $57$ | $114$ (73.1%) | $60$ (64.5%) | $\rho_{\text{shadow}} = 0.459 \pm 0.282$, $\text{ENL} = 5.41 \pm 4.20$ |
| **Total Benchmark** | $546$ / $78$ | $156$ (100%) | $93$ (59.6% Retained) | $604$ dHash Clusters ($210$ Pairs at $\text{HD} \le 6$) |

---

## 3. Primary Benchmark Results

### 3.1 Official Held-Out Test Split ($N = 156$) & Published SOTA Comparison

| Architecture / Study | Params (M) | FPS ($b=1$) | Accuracy (%) | Balanced Acc (%) | Macro-$F_1$ | Malignant $F_1$ | Sensitivity (%) | Specificity (%) | MCC | ROC-AUC | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (Yang et al., 2023 / MedMNIST+) | 11.18 M | — | 87.80% | — | — | — | — | — | — | 0.9150 | — |
| **ResNet-50** (Doerrich et al., MedMNIST+ 2024) | 23.51 M | — | 89.60% | — | — | — | — | — | — | 0.9300 | — |
| **ViT-B/16 Standard** (MedMNIST+ 2024) | 86.00 M | — | 83.80% | — | — | — | — | — | — | 0.8620 | — |
| **EVA-02 ViT-B/16** (MedMNIST+ 2024) | 86.00 M | — | 84.07% | — | — | — | — | — | — | 0.7770 | — |
| **CONCH Foundation Model** (BioFuse, 2025) | ~86.0 M | — | — | — | — | — | — | — | — | 0.9110 | — |
| **ViT-B/16 Optimized** (Wu & Papież, 2025) | 86.00 M | — | 91.67% | — | — | — | — | — | — | 0.9409 | — |
| **DINO ViT-B/16** (MedMNIST+ SOTA, 2024) | 86.00 M | — | 93.04% | — | — | — | — | — | — | 0.8524 | — |
| **ResNet-18 Baseline** (Trained End-to-End) | 11.18 M | **565.2** | 92.95% | 90.04% | 0.9097 | 0.8642 | 83.33% | 96.49% | 0.8205 | 0.9298 | 0.0442 |
| **ResNet-50 Baseline** (Trained End-to-End) | 23.51 M | 228.7 | 87.82% | 84.15% | 0.8441 | 0.7711 | 76.19% | 92.11% | 0.6882 | 0.9177 | 0.0544 |
| **DenseNet-121 Baseline** (Trained End-to-End) | **6.96 M** | 82.7 | 89.10% | 85.03% | 0.8583 | 0.7901 | 76.19% | 93.86% | 0.7176 | 0.9025 | 0.0471 |
| **Swin-Tiny Transformer** (Trained End-to-End) | 27.52 M | 119.3 | 86.54% | 81.95% | 0.8276 | 0.7470 | 73.81% | 90.35% | 0.6552 | 0.9165 | 0.0642 |
| **ConvNeXt-Tiny Baseline** (Trained End-to-End) | 27.82 M | 278.7 | 91.67% | 89.16% | 0.8933 | 0.8434 | 83.33% | 94.74% | 0.7867 | 0.9355 | 0.0281 |
| **BI-RADS-WaveNet Single-Stream (Ours)** | 10.89 M | 75.7 | 92.95% | 89.25% | 0.9068 | 0.8571 | 78.57% | **98.25%** | 0.8167 | 0.9584 | **0.0252** |
| **BI-RADS-WaveNet Full Calibrated (Ours)** | 40.78 M | 55.8 | **95.51%** | **93.17%** | **0.9416** | **0.9136** | **88.10%** | **98.25%** | **0.8844** | **0.9624** | 0.0309 |

### 3.2 Strict Cluster-Disjoint Perceptual Leak-Free Test Split ($N = 93$)

| Architecture | Accuracy (%) | Balanced Acc (%) | Macro-$F_1$ | Malignant $F_1$ | Sensitivity (%) | Specificity (%) | MCC | ROC-AUC | PR-AUC | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 Baseline** | 84.95% | 82.88% | 0.8332 | 0.7812 | 75.76% | 90.00% | 0.6674 | 0.9071 | 0.8889 | 0.0724 |
| **ConvNeXt-Tiny Baseline** | 92.47% | 91.44% | 0.9172 | 0.8923 | 87.88% | 95.00% | 0.8347 | 0.9535 | 0.9458 | **0.0241** |
| **BI-RADS-WaveNet Single-Stream (Ours)** | 92.47% | 90.08% | 0.9146 | 0.8852 | 81.82% | 98.33% | 0.8360 | 0.9631 | 0.9590 | 0.0298 |
| **BI-RADS-WaveNet Full Calibrated (Ours)** | **96.77%** | **95.45%** | **0.9640** | **0.9524** | **90.91%** | **100.0%** | **0.9305** | **0.9833** | **0.9782** | 0.0285 |

![Figure 2: Comprehensive SOTA Benchmark & ROC Comparison](figures/fig2_sota_benchmark_and_roc.png)

![Figure 3: Evidential Calibration, Uncertainty Decomposition, & Selective Biopsy Triage](figures/fig3_calibration_and_triage.png)

![Figure 4: Ultrasound Physics Perturbation Stress-Testing, Ablations, & Hardware Pareto Frontier](figures/fig4_ultrasound_stress_and_ablation.png)

![Figure 5: Spatial BI-RADS Attention, Grad-CAM++, & Adebayo Sanity Verification](figures/fig5_gradcam_and_sanity.png)

---

## 4. Repository Structure

```text
.
├── download_and_audit_breastmnist.py    # Downloads Zenodo BreastMNIST+ (224x224) & runs SHA-256 + 64-bit dHash audit
├── models.py                            # HomomorphicWaveletDespeckler, BIRADSMorphAttention, GeM, baselines, & BI-RADS-WaveNet
├── losses_and_calibration.py            # AsymmetricRenyiEvidentialLoss, Beta-Evidential posterior, ECE/AURC, & oncology metrics
├── train_and_benchmark.py               # End-to-end training, Pareto calibration, ablations, stress-tests, & FPS profiling
├── generate_figures.py                  # Deterministic generator for 300-DPI publication figures Fig 1 through Fig 5
├── data/
│   ├── provenance_and_leakage_audit.json# Complete SHA-256, dHash cluster, and acoustic physics audit report
│   └── breastmnist_manifest.csv         # Per-scan split, cluster assignment, and ultrasound physics manifest
├── results/
│   └── benchmark_summary.json           # Full per-model, cluster-disjoint, ablation, perturbation, and statistical metrics
├── figures/
│   └── fig1_*.png .. fig5_*.png         # 5 multi-panel 300-DPI diagnostic figures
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

### Step 5: Regenerate All 5 Publication Figures

```bash
python generate_figures.py
```
