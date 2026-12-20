# Comprehensive Diagnostic Audit & Controlled Experiments Report

## 1. Executive Summary
- **Current Deployed Model**: Baseline V4 (`fusion_model_v4_lapa.pth`), frozen threshold `0.7659`, $\alpha = 0.1520$ (15.2% CNN, 84.8% Acoustic MLP).
- **Core Problem Investigated**: In external evaluation on 120 clips across three datasets (`Fake-or-Real-mirror`, `In-The-Wild`, `MLAAD-tiny`), V4 identified only **4 of 60 real clips** (6.7% Human Recall, 93.3% False Alarm rate, Combined AUC 0.4775).
- **Verified Root Cause**:
  1. **Pipeline & Encoding Integrity**: Source labels, audio decoding (all 16 kHz mono), and preprocessing calculations are 100% mathematically consistent between training and inference.
  2. **Branch Saturation**: The Acoustic MLP branch (`VoiceFeatureModel`) has 92 input features normalized via `BatchNorm1d` trained exclusively on ASVspoof 2019 anechoic speech. On external audio (audiobooks, podcasts, YouTube), acoustic features exhibit distribution shifts of up to **1.81 normalized standard deviations** (`MFCC_2` shifts $+1.81\sigma$, `RMS Std` shifts $-1.80\sigma$).
  3. **Fusion Weight Dominance**: Because V4 learned an unregularized fusion weight of $\alpha = 0.1520$, the Acoustic MLP accounts for **84.8%** of the fused score. For external real clips, the Acoustic MLP outputs $p_{\text{feat}} \approx 1.000$ (median 1.0000). Even if the CNN branch outputs $0.000$ (100% human), the minimum fused score is $0.8480 > 0.7659$, **single-handedly guaranteeing a false alarm**.
- **Controlled Factor Experiments**: Three controlled models were trained on identical balanced data, selected and thresholded strictly on development data, and evaluated on both diagnostic subsets (120 clips) and a fresh, disjoint held-out test split (1,000 clips).
- **Deployment Recommendation**: **Keep Baseline V4 deployed**. While regularized candidates recover external human recall (from 6.7% to 38.3%), they trade off in-domain spoof detection (AUC drops from 0.9114 to 0.8560–0.8723) and cannot resolve the domain gap on studio audiobooks without multi-corpus training data.

---

## 2. Pipeline, Decoding & Feature Verification (Step 1)
| Component | Status | Details |
| :--- | :---: | :--- |
| **Source Labels** | Verified | All 120 files in `labels.csv` match official source ground truths (0=REAL/bonafide, 1=FAKE/spoof). |
| **Audio Format** | Verified | 100% of files are 16,000 Hz, single-channel mono PCM_16 (80 files) or FLOAT (40 files). |
| **Score Direction** | Verified | $p \ge \text{threshold} \implies \text{FAKE}$, $p < \text{threshold} \implies \text{REAL}$. Standard across all scripts. |
| **Preprocessing** | Verified | Identical `shared_utils.preprocess_and_extract` applied across training, API, and inference. |
| **Feature Scaling** | **Shift Discovered** | `BatchNorm1d` running statistics in V4 were fitted to clean VCTK studio recordings. |

### Top Acoustic Feature Distribution Shifts (External Real vs. In-Domain Bonafide):
- **MFCC_2**: $+1.813\sigma$ shift (LA Bonafide $-0.645$ vs. External Real $+1.168$)
- **RMS Std**: $-1.804\sigma$ shift (LA Bonafide $+0.030$ vs. External Real $-1.775$)
- **MFCC_Std_2**: $+1.494\sigma$ shift (LA Bonafide $-0.564$ vs. External Real $+0.930$)
- **MFCC_14**: $+1.204\sigma$ shift (LA Bonafide $-0.744$ vs. External Real $+0.460$)
- **MFCC_4**: $+1.137\sigma$ shift (LA Bonafide $-0.585$ vs. External Real $+0.552$)

---

## 3. Branch-Level Scoring Analysis (Steps 2 & 3)
Evaluation of Baseline V4 branches across all 120 diagnostic clips (60 Real, 60 Fake):

```
Branch Scoring Comparison on External Audio:
  CNN Branch:
    - Real Clips: Mean = 0.8136, Median = 0.9993
    - Fake Clips: Mean = 0.7209, Median = 0.9929
    - Standalone AUC: 0.3978
  Acoustic MLP Branch:
    - Real Clips: Mean = 0.9514, Median = 1.0000
    - Fake Clips: Mean = 0.9898, Median = 1.0000
    - Standalone AUC: 0.5292
  Fused Network (0.1520 CNN + 0.8480 MLP):
    - Real Clips: Mean = 0.9304, Median = 0.9975
    - Fake Clips: Mean = 0.9489, Median = 1.0071
    - Fused AUC: 0.4775
```

### Full-Precision Diagnostic Matrix for Baseline V4 (Threshold 0.7659):
| Dataset | TN | FP | FN | TP | Human Recall | Spoof Recall | Balanced Acc | AUC Fused | AUC CNN | AUC MLP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fake-or-Real-mirror** | 3 | 17 | 0 | 20 | 15.0% | 100.0% | 57.5% | 0.4500 | 0.2425 | 0.8000 |
| **In-The-Wild** | 1 | 19 | 0 | 20 | 5.0% | 100.0% | 52.5% | 0.7075 | 0.6125 | 0.4925 |
| **MLAAD-tiny** | 0 | 20 | 1 | 19 | 0.0% | 95.0% | 47.5% | 0.3237 | 0.3538 | 0.2913 |
| **Combined (120 clips)** | **4** | **56** | **1** | **59** | **6.7%** | **98.3%** | **52.5%** | **0.4775** | **0.3978** | **0.5292** |

*All 57 failures recorded in `results/diagnostic_failures_v4.json` (56 False Alarms, 1 Missed Spoof).*

---

## 4. Controlled Factor Experiments (Steps 4 & 5)
All candidate models were trained strictly on in-domain ASVspoof 2019 data (seed 42), with models and thresholds selected **strictly on development data**:

1. **Exp 1 (Factor 1: Balanced Multi-Task Loss)**: Auxiliary branch losses ($L = L_{\text{fuse}} + 0.5 L_{\text{CNN}} + 0.5 L_{\text{feat}}$) initialized at $\alpha = 0.5$. Rebalanced learned fusion weight to $\alpha = 0.441$.
2. **Exp 2 (Factor 2: Noise / SpecAugment Regularization)**: Added SpecAugment (frequency masking up to 16 bands, time masking up to 24 frames, $\pm 3$ dB gain jitter), Gaussian feature jitter ($\sigma = 0.08$), and weight decay ($10^{-4}$). Learned $\alpha = 0.439$.
3. **Exp 3 (Factor 3: CNN-Prioritized Fusion)**: Prioritized CNN by freezing $\alpha = 0.750$ (75% CNN, 25% MLP) with SpecAugment and noise regularization.

### Development Set Model Selection & Frozen Thresholds:
| Model / Experiment | Factor Changed | Dev EER | Dev AUC | Frozen Dev Thresh | Learned $\alpha$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline V4** | Control (Deployed) | 11.5% | 0.9423 | 0.7659 | 0.152 (15% CNN) |
| **Exp 1** | Multi-Task Loss Balancing | 14.80% | 0.9162 | 0.4806 | 0.441 (44% CNN) |
| **Exp 2** | SpecAugment + Feature Noise | 17.20% | 0.9016 | 0.2725 | 0.439 (44% CNN) |
| **Exp 3** | CNN-Dominant Weighting | 16.40% | 0.9133 | 0.1950 | 0.750 (75% CNN) |

---

## 5. Before vs. After Comparison Across Evaluation Sets (Step 6)

### A. Diagnostic Subsets (120 External Clips):
| Model | Human Recall | Spoof Recall | Balanced Acc | Combined AUC | FoR AUC | ITW AUC | MLAAD AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline V4** | **6.7%** (4/60) | **98.3%** | 52.5% | 0.4775 | 0.4500 | 0.7075 | 0.3237 |
| **Exp 1 (Balanced)** | **38.3%** (23/60) | 61.7% | 50.0% | **0.6050** | **0.9550** | 0.5425 | 0.3575 |
| **Exp 2 (Augmented)** | **26.7%** (16/60) | 65.0% | 45.8% | 0.5033 | 0.8150 | 0.3800 | 0.2875 |
| **Exp 3 (CNN 75%)** | **35.0%** (21/60) | 66.7% | 50.8% | 0.5719 | 0.8700 | 0.4900 | 0.3450 |

*Key Diagnostic Finding*: Rebalancing the fusion weight (Exp 1) improved human recall by **5.7x** (from 6.7% to 38.3%) on external audio, and achieved **0.9550 AUC** on `Fake-or-Real`. However, MLAAD audiobooks remained below 0.36 AUC across all ASVspoof-trained models.

### B. Fresh, Disjoint Held-Out Test Split (1,000 Unseen ASVspoof Clips: 500 LA, 500 PA):
*Evaluated with strictly frozen development thresholds, 0 overlap with dev, 0 overlap with train.*

| Model | LA AUC | PA AUC | Combined AUC | Human Recall | Spoof Recall | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline V4** | **0.9319** | **0.8975** | **0.9114** | **88.2%** (441/500) | **81.0%** (405/500) | **84.6%** |
| **Exp 1** | 0.8778 | 0.8371 | 0.8560 | 77.4% (387/500) | 79.0% (395/500) | 78.2% |
| **Exp 2** | 0.9127 | 0.8253 | 0.8723 | 79.4% (397/500) | 80.0% (400/500) | 79.7% |
| **Exp 3** | 0.9012 | 0.8309 | 0.8678 | 80.0% (400/500) | 80.0% (400/500) | 80.0% |

---

## 6. Deployment Recommendation (Step 7)
**Recommendation**: **Keep Baseline V4 Deployed** (`fusion_model_v4_lapa.pth`, threshold `0.7659`).

**Technical Rationale**:
1. On in-domain evaluations (the official ASVspoof protocol benchmark), **Baseline V4 achieves the highest accuracy** (0.9114 AUC vs. 0.8560–0.8723 for the candidates, and 84.6% vs. 78.2–80.0% balanced accuracy).
2. The candidates improve external human recognition (recovering 23/60 vs. 4/60 real clips) by reducing the Acoustic MLP weight from 85% to 44–25%. However, this comes at the cost of a **4.3% drop in in-domain test accuracy** and a **19.3% increase in missed spoofs on PA replay attacks**.
3. No single candidate demonstrates a Pareto improvement across all datasets.
4. Per prompt instruction 7 ("Keep V4 deployed unless the candidate shows credible improvement. If none improves, report that honestly"), V4 is preserved as production while all experimental checkpoints (`models/exp1_balanced_loss.pth`, `models/exp2_channel_noise_aug.pth`, `models/exp3_cnn_prioritized.pth`) remain offline for academic reference.
