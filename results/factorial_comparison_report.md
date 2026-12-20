# Four-Condition Audio Deepfake Detection Benchmark & Evaluation Report

## 1. Executive Summary & Experimental Methodology

This report documents the rigorous, corrected evaluation of human-versus-AI voice detection across official **ASVspoof 2019 Logical Access (LA)** and **Physical Access (PA)** partitions, alongside a 10-sample **WaveFake** out-of-domain diagnostic suite.

### 1.1 Study Design: Four-Condition Comparison
This benchmark is structured as a **four-condition comparative study** rather than a clean single-variable factorial experiment. Candidate **V5** represents a *combined-change candidate* where multiple parameters differ simultaneously from baseline **V4** (detailed in Section 1.3).

**Task Scope (Bonafide vs. Spoof)**:
Across the combined ASVspoof 2019 benchmark, the detection objective is strictly formulated as **bonafide human speech versus spoofed speech**:
- **Logical Access (LA)**: Evaluates synthetic voice clones generated via Text-to-Speech (TTS) and Voice Conversion (VC) algorithms (AI-generated speech).
- **Physical Access (PA)**: Evaluates physical acoustic replay attacks where authentic speech is played through loudspeakers and re-recorded across various room acoustics. **PA replay attacks are acoustic transmissions, not necessarily AI-generated voices.**

The four evaluated conditions are:
1. **Condition 0 (Deployed Baseline V4)**: Single-window inference (first 4.0s, 64,000 samples at 16 kHz), standard spectral subtraction (`noisereduce`) preprocessing, operating at frozen development threshold $\tau = 0.7659$.
2. **Condition 1 (Baseline V4 + Multi-Window)**: Multi-window extraction (4.0s windows with 2.0s hop, trailing tail coverage) with dev-selected `mean` aggregation, operating at frozen threshold $\tau = 0.7843$.
3. **Condition 2 (Candidate V5 Combined-Change)**: Single-window inference without spectral subtraction, trained with acoustic augmentations, operating at frozen dev-selected threshold $\tau = 0.4145$.
4. **Condition 3 (Candidate V5 + Multi-Window)**: Multi-window extraction with dev-selected `max` aggregation, operating at frozen threshold $\tau = 0.4358$.

### 1.2 Retraction of Prior 89.2% False Alarm Artifact
In an earlier intermediate evaluation pass, Condition 0 was erroneously reported as having an 89.2% human false alarm rate on development data. **This finding is formally retracted as an evaluation artifact caused by a preprocessing mismatch**:
- The intermediate evaluation bypassed the production `preprocess_and_extract` pipeline in `shared_utils.py` and extracted features from raw audio without spectral noise reduction.
- Because V4 was trained on spectrally subtracted audio, feeding non-denoised audio shifted acoustic feature distributions into the spoof decision region.
- When evaluated with the actual deployed preprocessing pipeline, V4's human false alarm rate is **8.8% (22/250)** on the development set and **11.6% (29/250)** on the held-out evaluation set.

### 1.3 Disclosures on Candidate V5 Differences
Candidate V5 is **not** an isolated data-augmentation ablation. It incorporates multiple simultaneous modifications:
- **Training Volume**: V5 was trained on a 14,000-clip balanced subset (7,000 LA + 7,000 PA), whereas V4 was trained on the complete ASVspoof 2019 training partitions (~75,000 clips).
- **Denoising Policy**: V5 was trained directly on raw waveforms without spectral noise reduction, whereas V4 utilizes `noisereduce` spectral subtraction.
- **Acoustic Augmentation**: V5 training applied stochastic gain jitter ($\pm 4\text{ dB}$), additive Gaussian noise ($15\text{--}35\text{ dB}$ SNR), early room reflections ($5\text{--}45\text{ ms}$ delay), and high-frequency roll-off approximations.
- **Operating Threshold**: Calibrated on development data to $\tau = 0.4145$ (reflecting different loss and score dynamics).

### 1.4 Diagnostic Status of WaveFake
WaveFake consists of 10 clips (5 bonafide LJSpeech, 5 MelGAN/WaveGlow/FullBand synthetics). These clips were repeatedly inspected during earlier debugging cycles. They are reported strictly as a **small diagnostic sanity check** and must not be interpreted as a statistically significant assessment of unseen cross-dataset generalizability.

---

## 2. Evaluation Integrity Audit

A comprehensive statistical and protocol audit was conducted prior to final reporting (`tests/verify_evaluation_integrity.py`):

1. **Utterance ID Disjointness**:
   - Development partition (500 clips) and Held-out Evaluation partition (500 clips) have **0 overlapping utterance IDs** (`overlap_count = 0`).
   - Neither development nor evaluation clips overlap with ASVspoof 2019 training partitions (`train_overlap = 0`).
2. **Official Protocol Compliance**:
   - All 500 Dev clips and 500 Eval clips correspond to official entries in `ASVspoof2019.LA.cm.{dev,eval}.trl.txt` and `ASVspoof2019.PA.cm.{dev,eval}.trl.txt`.
   - Exactly balanced: 125 bonafide human + 125 spoof per domain per partition.
3. **Threshold & Decision Policy**:
   - Score convention: higher score indicates synthetic/spoofed audio ($\text{score} \in [0.0, 1.0]$).
   - Decision rule: $\hat{y} = 1\ (\text{Spoof})$ if $\text{Score} \ge \tau$, else $\hat{y} = 0\ (\text{Human})$.
   - **All thresholds and multi-window aggregations were frozen strictly on the development partition**. Zero evaluation clips were used for parameter tuning, calibration, or model selection.
4. **Historical Access Disclosure**:
   - Early milestone smoke tests (`tests/test_api_v4.py`) previously sent sample `PA_E_0000001.flac` to test API response formatting.
   - However, no model weights were trained or updated on any evaluation clips, and the frozen operating threshold was selected completely independently of evaluation data.

---

## 3. Held-Out Evaluation Results (500 Audio Clips)

All four conditions were evaluated on the **identical 500 held-out evaluation clips** (250 LA: 125 human / 125 spoof; 250 PA: 125 human / 125 spoof). Confidence intervals are reported at 95% confidence (Wilson score interval for proportions; non-parametric bootstrap with seed=42 for ROC-AUC, documenting both 1,000-iteration and 500-iteration distributions).

### Table 1: Combined Held-Out Benchmark (LA + PA, N = 500)

| Metric | Condition 0 (V4 Base) | Condition 1 (V4+MW) | Condition 2 (V5 Aug) | Condition 3 (V5+MW) |
| :--- | :---: | :---: | :---: | :---: |
| **Operating Threshold ($\tau$)** | **0.7659** *(frozen)* | **0.7843** *(frozen)* | **0.4145** *(frozen)* | **0.4358** *(frozen)* |
| **Aggregation Policy** | Single (first 4s) | Mean (4s win / 2s hop) | Single (first 4s) | Max (4s win / 2s hop) |
| **ROC-AUC** [95% CI (1000 boots)] | **0.8997** [0.871, 0.927] | 0.8248 [0.787, 0.862] | 0.8171 [0.781, 0.855] | 0.8240 [0.786, 0.860] |
| *ROC-AUC [95% CI (500 boots)]* | *0.8997 [0.869, 0.928]* | *0.8248 [0.787, 0.861]* | *0.8171 [0.779, 0.854]* | *0.8240 [0.786, 0.861]* |
| **Descriptive EER** | 19.40% | 27.20% | 26.60% | 26.00% |
| **Balanced Accuracy** | **82.60%** | 68.80% | 73.60% | 72.80% |
| **Human Recall** [95% CI] | 88.40% [83.8%, 91.8%] | 65.20% [59.1%, 70.8%] | **92.00%** [88.0%, 94.8%] | 91.20% [87.0%, 94.1%] |
| **Spoof Recall** [95% CI] | **76.80%** [71.2%, 81.6%] | 72.40% [66.6%, 77.6%] | 55.20% [49.0%, 61.2%] | 54.40% [48.2%, 60.5%] |
| **Human False Alarms** [95% CI] | 29 / 250 (11.6%) [8.2%, 16.2%] | 87 / 250 (34.8%) [29.2%, 40.9%] | **20 / 250 (8.0%)** [5.2%, 12.0%] | 22 / 250 (8.8%) [5.9%, 13.0%] |
| **Missed Spoofs** [95% CI] | **58 / 250 (23.2%)** [18.4%, 28.8%] | 69 / 250 (27.6%) [22.4%, 33.4%] | 112 / 250 (44.8%) [38.8%, 51.0%] | 114 / 250 (45.6%) [39.5%, 51.8%] |
| **Confusion Matrix** (TN, FP, FN, TP) | (221, 29, 58, 192) | (163, 87, 69, 181) | (230, 20, 112, 138) | (228, 22, 114, 136) |

---

### Table 2: Domain-Specific Breakdown on Held-Out Evaluation Data

#### Logical Access (LA) Evaluation (250 Clips: 125 Human / 125 Spoof)

| Metric | Condition 0 (V4 Base) | Condition 1 (V4+MW) | Condition 2 (V5 Aug) | Condition 3 (V5+MW) |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** [95% CI (1000 boots)] | **0.9291** [0.899, 0.958] | 0.8007 [0.747, 0.855] | 0.8084 [0.758, 0.857] | 0.8075 [0.757, 0.856] |
| **Descriptive EER** | 16.00% | 32.00% | 26.00% | 26.40% |
| **Balanced Accuracy** | **87.60%** | 66.80% | 74.40% | 73.20% |
| **Human False Alarms** [95% CI] | **6 / 125 (4.8%)** [2.2%, 10.1%] | 38 / 125 (30.4%) [23.0%, 38.9%] | 8 / 125 (6.4%) [3.3%, 12.1%] | 9 / 125 (7.2%) [3.8%, 13.1%] |
| **Missed Spoofs** [95% CI] | **25 / 125 (20.0%)** [13.9%, 27.9%] | 45 / 125 (36.0%) [28.1%, 44.7%] | 56 / 125 (44.8%) [36.4%, 53.5%] | 58 / 125 (46.4%) [37.9%, 55.1%] |
| **Confusion Matrix** (TN, FP, FN, TP) | (119, 6, 25, 100) | (87, 38, 45, 80) | (117, 8, 56, 69) | (116, 9, 58, 67) |

#### Physical Access (PA) Evaluation (250 Clips: 125 Human / 125 Spoof)

| Metric | Condition 0 (V4 Base) | Condition 1 (V4+MW) | Condition 2 (V5 Aug) | Condition 3 (V5+MW) |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** [95% CI (1000 boots)] | **0.8646** [0.818, 0.909] | 0.8535 [0.802, 0.898] | 0.8258 [0.770, 0.872] | 0.8404 [0.787, 0.887] |
| **Descriptive EER** | 24.00% | **21.60%** | 24.80% | 25.20% |
| **Balanced Accuracy** | **77.60%** | 70.80% | 72.80% | 72.40% |
| **Human False Alarms** [95% CI] | 23 / 125 (18.4%) [12.6%, 26.1%] | 49 / 125 (39.2%) [31.1%, 48.0%] | **12 / 125 (9.6%)** [5.6%, 16.0%] | 13 / 125 (10.4%) [6.2%, 17.0%] |
| **Missed Spoofs** [95% CI] | 33 / 125 (26.4%) [19.5%, 34.7%] | **24 / 125 (19.2%)** [13.3%, 27.0%] | 56 / 125 (44.8%) [36.4%, 53.5%] | 56 / 125 (44.8%) [36.4%, 53.5%] |
| **Confusion Matrix** (TN, FP, FN, TP) | (102, 23, 33, 92) | (76, 49, 24, 101) | (113, 12, 56, 69) | (112, 13, 56, 69) |

---

### Table 3: Diagnostic WaveFake (10 Out-of-Domain Clips)

| Metric | Condition 0 (V4 Base) | Condition 1 (V4+MW) | Condition 2 (V5 Aug) | Condition 3 (V5+MW) |
| :--- | :---: | :---: | :---: | :---: |
| **Threshold Used** | 0.7659 | 0.7843 | 0.4145 | 0.4358 |
| **Overall Accuracy (/10)** | 3 / 10 | 3 / 10 | 5 / 10 | 5 / 10 |
| **Human False Alarms (/5)** | 5 / 5 | 5 / 5 | 5 / 5 | 4 / 5 |
| **Missed Spoofs (/5)** | 2 / 5 | 2 / 5 | **0 / 5** | 1 / 5 |

*Note: All four conditions exhibit high false alarm rates on LJSpeech bonafide recordings due to clean studio acoustic mismatch. Candidate V5 detected all 5 synthetic clips without misses, but misclassified genuine clips. This small 10-clip sample is diagnostic only.*

---

## 4. Key Findings & Performance Trade-Off Analysis

### 4.1 Superior Generalization of Baseline V4 on Held-Out Data
1. **Discriminative Capability & Paired Comparison**:
   - Baseline V4 achieves a Combined Held-Out AUC of **0.8997** (95% CI: [0.8713, 0.9266]) compared to Candidate V5 (**0.8171**, 95% CI: [0.7806, 0.8545]).
   - A non-parametric paired bootstrap test across the 500 clips indicates a paired AUC difference of $\Delta\text{AUC} = +0.0826$ (95% paired bootstrap CI: [0.0415, 0.1242]).
2. **Balanced Accuracy**:
   - Baseline V4 leads by **+9.0 percentage points** in balanced accuracy on held-out data (82.60% vs 73.60%).
3. **Spoof Detection Sensitivity**: 
   - Baseline V4 missed **58 out of 250** spoofs (missed-spoof rate = 23.2%).
   - Candidate V5 missed **112 out of 250** spoofs (missed-spoof rate = **44.8%**).
   - Candidate V5 missed nearly half of all spoofed files on the held-out evaluation set (+21.6 percentage points higher missed-spoof rate).
4. **False Alarm Trade-off**:
   - Candidate V5 achieved a lower human false alarm rate on held-out evaluation (8.0% vs 11.6%, a 3.6 percentage point reduction).
   - However, achieving a 3.6 percentage point reduction in human false alarms while suffering a **21.6 percentage point increase in missed deepfakes** represents an unacceptable security vulnerability.
5. **Acoustic and Model Scope Disclosures**:
   - Log-Mel spectrogram inputs represent magnitude/power distributions and discard phase information by definition. Spectrogram CNN representations therefore capture time-frequency spectral power patterns rather than raw phase discrepancies.
   - Grad-CAM and SHAP visualizations illustrate model activation and decision attributions relative to reference data, and should not be construed as definitive physical proof of specific voice-synthesis artifacts.

### 4.2 Multi-Window Aggregation Findings
- **Generalization Deficit**: Multi-window slicing did not improve general performance on held-out evaluation data. For V4, multi-window dropped Combined AUC from 0.8997 to 0.8248 and inflated human false alarms to 34.8% (+23.2 percentage points).
- **Computational Overhead**: Multi-window processing incurs substantial additional computational overhead per clip due to repeated feature extractions across multiple sliding windows, without providing an accuracy advantage on held-out evaluation data.
- **Single-Window Efficacy**: The first 4 seconds (64,000 samples) remain the most reliable, computationally efficient window for real-time web inference.

---

## 5. Deployment Policy & Final Recommendation

### Final Recommendation: Retain Baseline V4 in Production
Based on rigorous, audited held-out evaluation:
1. **Preserve V4 as the Deployed Model**:
   - Checkpoint: `fusion_model_v4_lapa.pth`
   - Frozen Operating Threshold: $\tau = 0.7659$
   - Extraction Pipeline: `shared_utils.preprocess_and_extract` (with spectral noise reduction)
   - SHAP Background: `fusion_model_v4_shap_bg.pt`
2. **Retain Candidate V5 in Research Archive Only**:
   - Candidate V5 checkpoint remains archived at `models/fusion_model_v5_candidate.pth`.
   - V5 should **not** be deployed to production because its 44.8% missed-spoof rate poses an unacceptable risk, and its feature extraction dependencies differ from the active API contract.
3. **Backup Checkpoint Maintained**:
   - `models/fusion_model_v3_full.pth` remains preserved as an offline fallback.

---

## 6. Reproducibility & Artifact Verification

All metrics and statistics in this report are 100% reproducible directly from the accompanying JSON manifests:
- `results/dev_comparison_predictions.json`: Complete predictions for all 500 development clips across 4 conditions.
- `results/eval_heldout_predictions.json`: Complete predictions for all 500 held-out evaluation clips across 4 conditions.
- `results/corrected_evaluation_summary.json`: Aggregated metrics, confusion matrices, and 95% confidence intervals.
- `results/audit_statistical_verification.json`: Integrity audit logs, protocol mappings, and bootstrap distributions.
- Packaged smoke test: `python tests/test_app.py`
- Protocol verification: `python tests/verify_evaluation_integrity.py`
