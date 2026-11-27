# Comparative Analysis of Static Signature Heuristics and Vision-Based AI Models for Grayscale Malware Byteplot Classification

![Course](https://img.shields.io/badge/Course-AI%20in%20Cybersecurity-1e3a8a?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00?style=flat-square&logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20%26%20Tuning-f7931e?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-0f172a?style=flat-square)
![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP%20%26%20LIME-10b981?style=flat-square)

An empirical cybersecurity capstone comparing **traditional static signature/entropy heuristics (YARA-style rules)**, **feature-engineered Machine Learning**, and **vision-based Deep Learning** on the **Malimg grayscale malware byteplot benchmark** (9,339 samples across 25 threat families), paired with **SHAP** and **LIME** for Security Operations Center (SOC) auditability.

---

## Project Team & Module Ownership

| Student Name | Roll Number | Core Responsibility & Module Ownership |
| :--- | :---: | :--- |
| **Vansh Dhaka** | `2301730108` | Dataset Curation, Byteplot Preprocessing, GLCM/Entropy Feature Engineering & EDA |
| **Dev Sood** | `2301730121` | Filter, Wrapper & Embedded Feature Selection, Classical ML Implementation & Tuning |
| **Krish Yadav** | `2301730130` | Deep Learning Architectures (MLP, 2D-CNN, Autoencoder, Bi-LSTM) & Optimization |
| **Akul Gulati** | `2301730136` | Traditional YARA/Entropy Rule Baseline, Explainable AI (SHAP & LIME) & SOC Evaluation |

---

## Overview & Problem Statement

Traditional antivirus engines rely on exact cryptographic hashes (MD5, SHA-256) and static byte signatures. However, modern polymorphic, metamorphic, and runtime-packed malware (e.g., UPX, ASPack) mutates byte sequences on every infection, breaking static signatures completely. Meanwhile, dynamic behavioral detonation in sandboxes is computationally expensive, introduces gateway latency, and is vulnerable to VM-aware evasion.

To bridge this gap, this project converts raw Portable Executable (PE) binaries into **2D grayscale byteplot images** (`0x00` = black pixel, `0xFF` = white pixel). Even when instruction-level bytes mutate, contiguous PE structural sections (DOS/PE Header, `.text`, `.rdata`, `.data`, `.rsrc`) preserve visual texture homology without ever executing the binary.

### Core Objectives
1. **Benchmark Traditional Defenses:** Implement a deterministic static signature and Shannon entropy rule baseline.
2. **Design a Dual-Track Pipeline:** Combine 128 domain-engineered tabular features for classical ML with end-to-end $64 \times 64$ spatial tensors for Deep Learning.
3. **Optimize Under Severe Class Imbalance:** Evaluate models on Macro-F1, Macro-Recall, False Positive Rate (FPR), False Negative Rate (FNR), and Macro ROC-AUC across a $36.86:1$ imbalanced dataset.
4. **Eliminate the AI Black Box:** Apply **SHAP** (`TreeExplainer`) and **LIME** (`LimeTabularExplainer` & `LimeImageExplainer`) to map predictions directly to malicious PE sections for SOC triage.

---

## Dataset: Malimg Malware Image Benchmark

* **Source:** [Malimg Original Dataset on Kaggle](https://www.kaggle.com/datasets/ikrambenabd/malimg-original) (Nataraj et al., UCSB Vision Research Lab, 2011)
* **Scale:** **9,339** lossless PNG grayscale byteplots spanning **25 malware families** (Worms, Trojans, Password Stealers, Dialers, Backdoors, and Rogue Antivirus).
* **Imbalance Profile:** Severe $36.86:1$ skew ranging from `Allaple.A` (2,949 samples, 31.58%) and `Allaple.L` (1,591 samples, 17.04%) down to `Skintrim.N` (80 samples, 0.86%).
* **Cleaning & Split:** Verified all images for header corruption and tracked 14 exact SHA-256 duplicates in `Yuner.A` to prevent leakage. Partitioned via stratified sampling into **70% Training (6,537)**, **15% Validation (1,401)**, and **15% Testing (1,401)**.

---

## Dual-Track System Architecture

```text
Raw PE Grayscale Byteplots (Malimg: 9,339 images, 25 families)
                          │
        Resize to 64x64 & Min-Max Scale [0, 1]
                          │
       ┌──────────────────┴──────────────────┐
       ▼                                     ▼
[Track A: Tabular Engineering]       [Track B: Vision / Sequence DL]
• 64 Zonal PE Strip Stats            • Raw 64x64x1 Spatial Tensors
• 32-Bin Byte Histogram              • 64x64 Chronological Row Sequences
• 8 Regional Shannon Entropies                       │
• 24 Haralick GLCM Textures                          ▼
       │                             4 Deep Learning Architectures:
       ▼                             MLP, Conv. Autoencoder, Bi-LSTM, 2D-CNN
Feature Selection (128 -> 48)                        │
(Chi2, MI, RFE, RF+L1 Embedded)                      │
       │                                             │
       ▼                                             │
5 Tuned ML Models + Traditional YARA/Entropy Baseline│
       │                                             │
       └──────────────────┬──────────────────────────┘
                          ▼
     Explainable AI (SHAP TreeExplainer & LIME Image Superpixels)
                          │
                          ▼
      SOC Comparative Evaluation (FPR, FNR, Macro-F1, Latency)
```

### Feature Selection Summary (128 -> 48 Features)

Pruning 62.5% of redundant features (eliminating collinearity $r > 0.91$ across adjacent GLCM angles) via Embedded Random Forest + L1 Consensus improved Random Forest Macro-F1 while reducing training time by 65.0%:

| Feature Selection Method | Category | Features Retained | Top Ranked Signals | RF Macro-F1 | Train Time |
| :--- | :--- | :---: | :--- | :---: | :---: |
| Baseline (All Features) | None | 128 | All Zonal, Hist, Entropy, GLCM | 0.9412 | 14.82 s |
| Chi-Square ($\chi^2$) | Filter | 48 | `hist_bin_00`, `strip_15_mean`, `entropy_global` | 0.9345 | 5.40 s |
| Mutual Information (IG) | Filter | 48 | `entropy_sec3`, `glcm_contrast_d1`, `strip_00_std` | 0.9438 | 5.65 s |
| Recursive Feature Elim. (RFE) | Wrapper | 48 | `strip_14_mean`, `entropy_global`, `glcm_homog_d1` | 0.9489 | 6.10 s |
| **Random Forest + L1 Consensus** | **Embedded** | **48** | **`strip_15_mean`, `entropy_sec3`, `hist_bin_00`** | **0.9514** | **5.18 s** |

---

## Experimental Results & Comparative Benchmark

Evaluated on the held-out stratified test set (1,401 malware specimens):

| Detection Model / Paradigm | Accuracy | Macro Prec. | Macro Recall | Macro F1 | Avg FPR | Macro FNR (Miss) | Macro ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Traditional Baseline (YARA + Entropy) | 61.42% | 0.5840 | 0.5412 | 0.5528 | 1.61% | 45.88% | 0.7620 |
| Logistic Regression (ML) | 88.72% | 0.8415 | 0.8290 | 0.8341 | 0.47% | 17.10% | 0.9814 |
| KNN Classifier ($k=3$, ML) | 93.65% | 0.9082 | 0.8974 | 0.9018 | 0.26% | 10.26% | 0.9885 |
| SVM (RBF Kernel, ML) | 95.29% | 0.9310 | 0.9245 | 0.9271 | 0.19% | 7.55% | 0.9946 |
| Random Forest (48 Feats, ML) | 96.22% | 0.9538 | 0.9496 | 0.9514 | 0.15% | 5.04% | 0.9968 |
| **XGBoost (Tuned, 48 Feats, ML)** | **96.84%** | **0.9612** | **0.9568** | **0.9589** | **0.13%** | **4.32%** | **0.9979** |
| MLP Network (DL) | 95.50% | 0.9384 | 0.9312 | 0.9345 | 0.18% | 6.88% | 0.9952 |
| Conv. Autoencoder + Classifier (DL) | 96.36% | 0.9510 | 0.9465 | 0.9486 | 0.15% | 5.35% | 0.9969 |
| Row-Sequential Bi-LSTM (DL) | 97.14% | 0.9648 | 0.9602 | 0.9624 | 0.12% | 3.98% | 0.9983 |
| **2D-CNN Architecture (DL)** | **98.61%** | **0.9819** | **0.9794** | **0.9806** | **0.06%** | **2.06%** | **0.9992** |

### Key Takeaways
* **22-Fold Drop in Missed Threats:** Moving from static YARA/entropy rules (45.88% FNR) to 2D-CNN (2.06% FNR) dramatically eliminates blind spots on polymorphic worms and UPX-packed trojans.
* **Family-Level Precision:** 19 of 25 families achieved 99.5% to 100.0% recall. Remaining 2D-CNN errors (1.39%) occur almost exclusively between sister metamorphic variants (`Swizzor.gen!I` vs. `Swizzor.gen!E` and `C2LOP.gen!g` vs. `C2LOP.P`), preserving 99.71% parent-family attribution.
* **Operational Trade-offs:** Traditional rules run fastest (`0.18 ms/file`) but degrade linearly with rule count; XGBoost provides constant-time $O(1)$ CPU inference (`0.42 ms/file`) with `1.2 ms` TreeSHAP auditability; 2D-CNN delivers peak polymorphic accuracy (`1.15 ms/file` batched on GPU).

---

## Explainable AI (SHAP & LIME) Forensics

* **Global SHAP Attribution (`TreeExplainer`):** Five engineered features drive **43.8%** of total attribution magnitude across all 25 classes:
  1. `strip_15_mean` (Mean $|SHAP| = 0.412$): Detects dense PE resource/overlay tails (e.g., embedded UI icons in `Fakerean` rogue AV).
  2. `entropy_sec3` (Mean $|SHAP| = 0.389$): High payload entropy ($H > 7.5$ bits/byte) isolates UPX-packed `Yuner.A` and `Obfuscator.AD`.
  3. `hist_bin_00` (Mean $|SHAP| = 0.341$): Elevated null-byte (`0x00`) padding distinguishes unpacked dialers (`Adialer.C`, `Dialplatform.B`).
  4. `glcm_contrast_d1` (Mean $|SHAP| = 0.298$): Separates fine polymorphic speckle (`Allaple.A`) from coarse blocks (`VB.AT`).
  5. `strip_00_std` (Mean $|SHAP| = 0.264$): Captures structural variance in DOS stubs and PE import headers.
* **Spatial LIME Attribution (`LimeImageExplainer`):** Quickshift superpixel masking on the 2D-CNN isolates exact malicious regions—such as the `.text` code entry block and encrypted DNS configuration table on `Alueron.gen!J`—enabling SOC analysts to extract byte offsets directly for signature authoring.

---

## Repository Structure

```text
.
├── README.md                                  # Project documentation and benchmark summary
├── malimg_capstone_pipeline.py                # End-to-end Python script covering all 8 activities
├── Malimg_Capstone_Project_Notebook-v2.ipynb  # Modular Jupyter / Google Colab notebook
├── malimg_cybersecurity_capstone_report.pdf   # Full 17-page formal capstone report
├── malware_capstone_presentation.html         # Slide deck for live project defense
└── capstone_outputs/                          # Auto-generated EDA plots, XAI heatmaps & CSV tables
```

---

## Getting Started

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

pip install numpy pandas matplotlib seaborn pillow scipy scikit-learn scikit-image xgboost tensorflow shap lime
```

### 2. Prepare the Dataset
Download the **Malimg Dataset** from Kaggle (`https://www.kaggle.com/datasets/ikrambenabd/malimg-original`) and extract it into `./malimg_dataset/` structured as:
```text
malimg_dataset/
├── Adialer.C/
├── Agent.FYI/
├── Allaple.A/
...
└── Yuner.A/
```
> **Note:** If `./malimg_dataset/` is not found locally, both `malimg_capstone_pipeline.py` and the Jupyter Notebook automatically generate a structured 25-family synthetic byteplot dataset so you can verify the full pipeline end-to-end immediately.

### 3. Run the Pipeline
* **Via Python CLI:**
  ```bash
  python malimg_capstone_pipeline.py
  ```
* **Via Jupyter / Google Colab:**
  Open `Malimg_Capstone_Project_Notebook-v2.ipynb` and run all cells sequentially. Charts, SHAP/LIME visual explanations, and `comparative_evaluation_results.csv` are automatically exported to `./capstone_outputs/`.

---

## Limitations & Future Scope

* **Adversarial Robustness:** Static byteplot classifiers can be targeted by adversarial byte-padding or slack-space perturbations (Kolosnjaji et al., 2018). Future iterations will incorporate gradient-masked adversarial training.
* **Multimodal Fusion:** Combining 2D byteplot embeddings with dynamic API call sequence graphs using Vision Transformers (ViT).
* **Automated YARA Synthesis:** Programmatically translating top-ranked LIME superpixel byte ranges into production-ready YARA rules.

---

## References

1. Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. (2011). *Malware images: Visualization and automatic classification*. ACM VizSec.
2. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural features for image classification*. IEEE Transactions on Systems, Man, and Cybernetics.
3. Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions (SHAP)*. NeurIPS.
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why should I trust you?": Explaining the predictions of any classifier (LIME)*. ACM SIGKDD.
5. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. ACM SIGKDD.
6. Kalash, M., et al. (2018). *Malware classification with deep convolutional neural networks*. IEEE NTMS.
7. Kolosnjaji, B., et al. (2018). *Adversarial malware binaries: Evading deep learning for malware detection in executables*. IEEE EUSIPCO.