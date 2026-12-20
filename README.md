# 🎙️ Robust and Explainable Deepfake Audio Detection Using Multi-View Acoustic Features

> **Hybrid Acoustic Fusion, Pretrained Speech Representations, and Explainable AI for Genuine vs. Spoofed Audio Forensics**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Wav2Vec2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/facebook/wav2vec2-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Model Lineages & Specifications](#-model-lineages--specifications)
- [Dataset Overview & Partitions](#-dataset-overview--partitions)
- [Benchmark Results & Evaluation](#-benchmark-results--evaluation)
- [Explainability (XAI) & Studio Web UI](#-explainability-xai--studio-web-ui)
- [Installation & Quick Start](#-installation--quick-start)
- [Repository Structure](#-repository-structure)
- [Future Scope](#-future-scope)
- [Authors & Acknowledgements](#-authors--acknowledgements)
- [License & Third-Party Notices](#-license--third-party-notices)

---

## 🎯 Overview

Advances in neural text-to-speech (TTS), voice conversion (VC), and acoustic replay attacks make distinguishing genuine (*bonafide*) speech from spoofed recordings increasingly challenging. A replay recording can contain a real human voice while still representing a spoofing attack against voice authentication or media verification systems.

This project implements a complete supervised-learning and browser-inference pipeline for binary audio presentation authenticity (`0 = Genuine / Bonafide`, `1 = Spoofed: TTS, VC, or Replay`), comparing two complementary modeling strategies:

1. **V4 Dual-Branch Acoustic Fusion (`shared_utils.py`)**: Combines a 3-layer convolutional network on **Log-Mel spectrograms** (`128 × 251`) with a multilayer perceptron on **92 handcrafted acoustic descriptors** via a learned bounded late-fusion scalar ($\alpha \approx 0.1520$), paired with **Grad-CAM** and **SHAP** explanations.
2. **V5 Pretrained Speech Representations (`src/detector_v5.py`)**: Uses a frozen `facebook/wav2vec2-base` encoder producing 768-dimensional mean-pooled contextual embeddings with two separately trained classifier heads — **V5 Original** and replay-weighted **V5 Balanced** — evaluated at frozen development-calibrated operating thresholds.

> **Decision Rule**: Given a mono 16 kHz recording, the selected model outputs a spoof probability score $p \in [0, 1]$. If $p \ge \tau$ (the frozen development threshold), the verdict is **FAKE**; otherwise, **REAL**.

---

## ✨ Key Features

| Capability | Description |
| :--- | :--- |
| 🔀 **Multi-Model Selector** | Switch live between **V5 Balanced** (default, $\tau = 0.6800$), **V5 Original** ($\tau = 0.7300$), and **V4 Late Fusion** ($\tau = 0.7659$) in the FastAPI backend (`app_v3.py`). |
| 🧠 **Multi-View Acoustic Fusion (V4)** | Integrates spectral time-frequency energy (`SpectrogramCNN`) with 92 denoised pitch, energy, harmonicity, spectral, and MFCC statistics (`VoiceFeatureModel`). |
| 🌊 **Foundation Speech Representations (V5)** | Leverages frozen `facebook/wav2vec2-base` 768-dim temporal embeddings with category-weighted training (`2.2×` replay, `1.2×` synthesis, `1.0×` genuine) for stronger cross-corpus robustness. |
| 🔍 **Explainable AI Telemetry** | Computes **Conv3 Grad-CAM** time-frequency saliency overlays and **SHAP** (`GradientExplainer`) feature decision plots against an empirical LA+PA training background (`models/fusion_model_v4_shap_bg.pt`). |
| 🎛️ **Interactive Studio Web App** | Dark/light multi-theme browser UI (*Sonic Glass*, *Midnight Studio*, *Precision Lab*) with Three.js 3D WebGL visualizer, audio transport playback, waveform/spectrogram views, and acoustic telemetry (`Crest Factor`, `HNR`, `RMS Std`, `ZCR`). |
| 🛡️ **Resilient Audio Decoding** | Supports `.wav`, `.flac`, and `.mp3` resampled to mono 16 kHz with automatic FFmpeg fallback for malformed streams. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["🎙️ Input Audio (.wav / .flac / .mp3)<br/>Decoded to Mono @ 16 kHz"] --> B{"Selected Architecture"}

    B -->|"V4 Pipeline (with noisereduce)"| C1["📊 Log-Mel Spectrogram<br/>(128 × 251, 4.0s window)"]
    B -->|"V4 Pipeline (full valid signal)"| C2["📐 92 Acoustic Descriptors<br/>(12 Core Stats + 40 MFCC Means + 40 Stds)"]
    B -->|"V5 Pipeline (4.0s standardized)"| C3["🧬 Frozen facebook/wav2vec2-base<br/>Mean-Pooled 768-dim Embedding"]

    C1 --> D1["SpectrogramCNN (3× Conv2D + BN + Pool)<br/>Logit → p_CNN"]
    C2 --> D2["VoiceFeatureModel (BN + 92→64→32→1)<br/>Logit → p_MLP"]
    D1 --> E1["⚖️ Learned Late Fusion<br/>p = α·p_CNN + (1-α)·p_MLP (α ≈ 0.1520)"]
    D2 --> E1

    C3 --> D3["AudioSpoofClassifier Head<br/>LN → 768→256→64→1 (GELU + Dropout)"]
    D3 --> E2["🎛️ Head Variant<br/>V5 Original (τ=0.73) | V5 Balanced (τ=0.68)"]

    E1 --> F{"Threshold Check<br/>p ≥ τ ?"}
    E2 --> F

    F -->|"Yes"| G1["🔴 FAKE (Spoof / Synthetic / Replay)"]
    F -->|"No"| G2["🟢 REAL (Genuine / Bonafide)"]

    D1 -.->|"Compatibility XAI"| X1["🔥 Conv3 Grad-CAM Heatmap"]
    D2 -.->|"Compatibility XAI"| X2["📈 SHAP Decision Plot"]
```

---

## 🧠 Model Lineages & Specifications

### 1. V4 Dual-Branch Fusion (`shared_utils.py`)

| Component | Details | Parameters / Shape |
| :--- | :--- | :--- |
| **Spectral Branch (`SpectrogramCNN`)** | 3 × `Conv2d` (`32 → 64 → 128`, `3×3`, `BatchNorm2d`, `ReLU`, `MaxPool2d`), `AdaptiveAvgPool2d((1,1))`, `Linear(128→64→1)` (`Dropout(0.3)`) | Input: `(1, 128, 251)` from 4.0s signal (`n_fft=1024`, `win=512`, `hop=256`) |
| **Acoustic Branch (`VoiceFeatureModel`)** | `BatchNorm1d(92)` → `Linear(92→64)` → `ReLU` → `Dropout(0.2)` → `Linear(64→32)` → `ReLU` → `Linear(32→1)` | Input: `92` descriptors on full valid denoised recording |
| **Late Fusion (`LateFusionModel`)** | $p_{\text{fused}} = \alpha \cdot p_{\text{CNN}} + (1 - \alpha) \cdot p_{\text{MLP}}$, $\alpha = \sigma(\alpha_{\text{logit}}) \approx 0.1520$ | **109,691** trainable parameters |
| **Training & Calibration** | Combined ASVspoof 2019 LA+PA (`79,380` clips), `BCEWithLogitsLoss`/BCE, Adam (`lr=0.001`), batch `256`, weighted sampler, checkpoint at epoch 5 | Frozen Dev Threshold: **`0.76588294`** (`0.7659`) |

#### 📐 Breakdown of the 92 V4 Acoustic Descriptors

| Feature Component | Count | Descriptors Included |
| :--- | :---: | :--- |
| **Core Acoustic Statistics** | `12` | `Pitch Mean`, `Pitch Std` (pYIN, `C2`–`C7`), `RMS Mean`, `RMS Std`, `Voiced %`, `HNR` proxy (harmonic/residual energy, clipped `[0, 45]` dB), `Centroid Mean/Std`, `Flatness Mean/Std`, `Flux Mean/Std` |
| **MFCC Means** | `40` | Temporal means across 40 Mel-Frequency Cepstral Coefficients |
| **MFCC Standard Deviations** | `40` | Temporal standard deviations across 40 Mel-Frequency Cepstral Coefficients |
| **Total Acoustic Vector** | **`92`** | Complete vector passed to `VoiceFeatureModel` and SHAP explainer |

---

### 2. V5 Pretrained Wav2Vec2 Heads (`src/detector_v5.py`)

Both V5 variants share a frozen `facebook/wav2vec2-base` encoder with mean-pooled 768-dim representations feeding an `AudioSpoofClassifier` head (`LayerNorm(768) → Linear(768→256) → LayerNorm → GELU → Dropout → Linear(256→64) → GELU → Dropout → Linear(64→1)`), containing **215,425** trainable head parameters in addition to the frozen encoder.

| Training Setting | V5 Original (`candidate_wav2vec2_classifier.pth`) | V5 Balanced (`candidate_v5_balanced.pth`) |
| :--- | :---: | :---: |
| **Dropout Probabilities** | `0.30 / 0.21` | `0.20 / 0.14` |
| **Batch Size / Epochs** | `32 / 30` | `32 / 25` |
| **Optimizer / Initial LR** | `AdamW / 0.001` | `AdamW / 0.001` |
| **Weight Decay** | `0.01` | `0.001` |
| **LR Scheduler** | Cosine annealing to `0.00001` | None |
| **BCE Category Weights** | All examples: `1.0` | Genuine: `1.0`, Synthesis: `1.2`, Replay: `2.2` |
| **Dev Calibration Rule** | Searches `181` thresholds for max balanced accuracy | Searches `81` thresholds requiring both class recalls $\ge 80\%$ |
| **Saved Operating Threshold ($\tau$)** | **`0.7300`** | **`0.6800`** |

> **Note**: `models/fusion_model_v5_candidate.pth` is an earlier dual-branch fusion training artifact stored in `models/`; the active application endpoints in `app_v3.py` serve `v5_balanced` (default), `v5_orig`, and `v4`. Also note that the V5 cached embedding study uses 3.0s audio windows while live `DeepfakeAudioDetectorV5` inference uses 4.0s standardized windows.

---

## 📊 Dataset Overview & Partitions

> ⚠️ **Note on Datasets**: Raw audio datasets (`ASVspoof 2019`, `In-The-Wild`, `Fake-or-Real`, `MLAAD`) and large `.pt` feature caches are **not included** in this repository and must be obtained from their official sources for retraining or full-corpus benchmarking. Pretrained model weights (`models/` & `fusion_model_v4_lapa.pth`) and test fixtures (`tests/`) are included for immediate inference and smoke testing.

### ASVspoof 2019 Countermeasure Partitions (Mono, 16-bit FLAC @ 16 kHz)

| Track | Training | Development | Evaluation | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Logical Access (LA)** — TTS & Voice Conversion | `25,380` | `24,844` | `71,237` | `121,461` |
| **Physical Access (PA)** — Acoustic Replay | `54,000` | `29,700` | `134,730` | `218,430` |
| **Combined** | **`79,380`** | **`54,544`** | **`205,967`** | **`339,891`** |

- **V4 Training Set**: Uses the combined `79,380` training recordings (`7,980` genuine / `71,400` spoof).
- **V5 Multi-Corpus Study**: Combines selected disjoint subsets across ASVspoof 2019 LA/PA, **In-The-Wild**, **Fake-or-Real (FoR)**, and **MLAAD** (`1,129` train / `379` dev / `396` usable test from `447` attempted files after excluding `51` PA decoder failures consistently across all three evaluated models).

---

## 📈 Benchmark Results & Evaluation

All evaluation metrics below are verified from saved experiment records in `results/` (`results/v4_fresh_test_summary.json`, `results/final_reconciled_metrics_summary.json`, `results/corrected_evaluation_summary.json`, and `results/candidate_wav2vec2_training_summary.json`) using frozen development thresholds without test-set tuning.

### 1. V4 on Selected 1,000-Recording ASVspoof Evaluation (`τ = 0.76588294`)

*(500 LA + 500 PA; 500 genuine + 500 spoof; separate LA development EER = `5.02%`)*

| Domain (Count) | Genuine Recall | Spoof Recall | Balanced Accuracy | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **LA (`500`)** | `93.20%` | `79.60%` | `86.40%` | `0.9319` |
| **PA (`500`)** | `83.20%` | `82.40%` | `82.80%` | `0.8975` |
| **Combined (`1,000`)** | **`88.20%`** | **`81.00%`** | **`84.60%`** | **`0.9114`** |

- **Combined Confusion Matrix**: `TN = 441`, `FP = 59` (11.80% false-alarm rate), `FN = 95` (19.00% missed-spoof rate), `TP = 405` → **Accuracy `84.60%`**, **Spoof Precision `87.28%`**, **Spoof F1 `84.02%`**.

---

### 2. Head-to-Head Comparison on Shared 396-Recording Multi-Corpus Test

*(190 genuine, 206 spoof [`161` synthesis, `45` replay] across `150` LA, `99` PA, `72` In-The-Wild, `50` MLAAD, and `25` Fake-or-Real recordings)*

| Metric | V4 (`τ = 0.7659`) | V5 Original (`τ = 0.73`) | V5 Balanced (`τ = 0.68`) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | `75.76%` | `75.25%` | **`79.55%`** |
| **Balanced Accuracy** | `75.17%` | `75.52%` | **`79.40%`** |
| **Spoof F1-Score** | `79.40%` | `74.35%` | **`80.85%`** |
| **Spoof Precision** | `71.15%` | **`80.68%`** | `78.80%` |
| **Spoof Recall** | **`89.81%`** | `68.93%` | `83.01%` |
| **Genuine Recall** | `60.53%` | **`82.11%`** | `75.79%` |
| **ROC-AUC** | `0.7760` | `0.8357` | **`0.8367`** |
| **Confusion (`TN / FP / FN / TP`)** | `115 / 75 / 21 / 185` | `156 / 34 / 64 / 142` | `144 / 46 / 35 / 171` |

#### 🎯 Category-Specific Spoof Recall (Shared 396-Clip Test)

| Model | Synthesis Recall (`n = 161`) | Replay Recall (`n = 45`) |
| :--- | :---: | :---: |
| **V4 Dual-Branch Fusion** | **`90.68%`** | **`86.67%`** |
| **V5 Original (Wav2Vec2)** | `73.29%` | `53.33%` |
| **V5 Balanced (Wav2Vec2)** | `85.71%` | `73.33%` |

> **Key Takeaway**: **V5 Balanced** improves balanced accuracy by **+3.88 pp** (`79.40%` vs `75.52%`) and replay recall by **+20.00 pp** (`73.33%` vs `53.33%`) over **V5 Original**, while trading off some genuine recall (`75.79%` vs `82.11%`). **V4** retains the strongest replay recall (`86.67%`) on this test population at the cost of higher false alarms (`FP = 75`) on out-of-domain genuine speech.

---

## 🔬 Explainability (XAI) & Studio Web UI

The FastAPI server (`app_v3.py`) and browser studio (`templates/index.html`) deliver real-time diagnostics alongside classification verdicts:

- **Time-Domain Waveform (`s(t)`)**: 16 kHz resampled 4.0-second analysis window.
- **Log-Mel Frequency Spectrogram**: `0 – 8,000 Hz` power spectral density (`magma` colormap).
- **Grad-CAM Neural Activation Overlay**: Targets `model.cnn.conv3` in the V4 spectral branch (`viridis` + `jet` activation overlay).
- **SHAP Feature Attribution Decision Plot**: Evaluates the 92-feature V4 acoustic MLP (`VoiceFeatureModel`) via `shap.GradientExplainer` against `models/fusion_model_v4_shap_bg.pt` (displayed in model-output logit units).
- **V5 Representation Note**: When **V5 Balanced** or **V5 Original** is active, the Grad-CAM and SHAP panels are provided as V4 compatibility views (with fallback to frame-wise Wav2Vec2 hidden-state $L_2$ norm energy if needed); they do not directly attribute the V5 linear/MLP head's own internal decision.

### REST API Endpoints (`app_v3.py`)

| Method & Route | Query Parameter | Description |
| :--- | :--- | :--- |
| `GET /` | — | Serves the interactive browser Studio UI (`templates/index.html`). |
| `GET /info` | `model_version` (`v5_balanced`, `v5_orig`, `v4`) | Returns active architecture metadata, status, and frozen operating threshold. |
| `POST /analyze` | `model_version` (`v5_balanced`, `v5_orig`, `v4`) | Accepts multipart audio upload (`file`), returns verdict (`REAL` / `FAKE`), score, telemetry, and base64 plots. |

---

## 🚀 Installation & Quick Start

### Prerequisites
- Python **3.10+**
- **FFmpeg** installed on your system path (used as fallback decoder for malformed audio streams; e.g., `brew install ffmpeg` on macOS or `apt install ffmpeg` on Ubuntu)
- Internet access on first launch of V5 to download `facebook/wav2vec2-base` weights from Hugging Face (falls back gracefully to V4 if offline)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/dsingla3be24/Robust-and-Explainable-Deepfake-Audio-Detection-Using-Multi-View-Acoustic-Features.git
cd Robust-and-Explainable-Deepfake-Audio-Detection-Using-Multi-View-Acoustic-Features

python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Inference Studio Web App

```bash
python -m uvicorn app_v3:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/`** in your browser, upload a `.wav`, `.flac`, or `.mp3` recording (or test with `tests/sample_real.wav` and `tests/sample_fake.flac`), select a model variant, and click **Analyze Audio Authenticity**.

### 3. Run the Packaged Smoke Test

Verify preprocessing, V4 dual-branch inference, Grad-CAM, and SHAP without downloading the full ASVspoof corpus:

```bash
python tests/run_tests.py --suite basic
```

---

## 📁 Repository Structure

```text
├── app_v3.py                  # FastAPI backend serving UI, /info, /analyze (V4 & V5)
├── shared_utils.py            # V4 SpectrogramCNN, VoiceFeatureModel, LateFusionModel & 92-feature DSP
├── src/
│   └── detector_v5.py         # DeepfakeAudioDetectorV5 (facebook/wav2vec2-base + V5 heads)
├── templates/
│   └── index.html             # Multi-theme Studio Web UI with Three.js 3D visualizer & diagnostic tabs
├── models/
│   ├── candidate_v5_balanced.pth        # V5 Balanced head checkpoint (τ = 0.6800)
│   ├── candidate_wav2vec2_classifier.pth# V5 Original head checkpoint (τ = 0.7300)
│   ├── fusion_model_v4_lapa.pth         # V4 Dual-Branch Fusion checkpoint (τ = 0.7659)
│   ├── fusion_model_v4_shap_bg.pt       # SHAP empirical LA+PA background tensor
│   └── fusion_model_v5_candidate.pth    # Historical dual-branch fusion candidate
├── fusion_model_v4_lapa.pth   # Root V4 checkpoint copy resolved by legacy evaluation scripts
├── results/                   # Reconciled evaluation metrics, confusion matrices & test manifests (.json/.md)
├── scripts/
│   ├── training/              # Model training pipelines (V1–V4 CNN/MLP & V5 Wav2Vec2 heads)
│   ├── features/              # Feature extraction, LFCC/MFCC, augmentations & caching scripts
│   ├── evaluation/            # Disjoint held-out evaluation, factor comparisons & statistical CI scripts
│   └── utils/                 # Packaging, artifact & workspace organization utilities
├── tests/
│   ├── run_tests.py           # Unified test runner (--suite basic|v3|v4|v5|diagnostic|all)
│   ├── basic/                 # Standalone smoke test runnable without external datasets
│   ├── v3/, v4/, v5/, diagnostic/ # Protocol & ablation test suites + sample fixtures
├── requirements.txt           # Python dependencies
├── AUTHORS.md                 # Project authors & academic supervision details
└── LICENSE                    # MIT License
```

---

## 🔭 Future Scope

- **Matched Full-Partition Benchmarks**: Evaluate complete ASVspoof 2019 LA and PA evaluation partitions under official track-specific policies, unified FFmpeg decoding, and ASV-linked minimum `t-DCF`.
- **Controlled Ablation Studies**: Train matched CNN-only, MLP-only, fixed-fusion, and learned-fusion baselines under identical seeds, hyperparameters, and selection rules.
- **Window Alignment & Multi-Corpus Coverage**: Align V5 cached training duration (`3.0s`) with live inference duration (`4.0s`), and expand speaker- and generator-disjoint evaluations across codecs, devices, languages, and reverberation conditions.
- **Head-Specific Explainability**: Implement attribution methods directly explaining V5 Wav2Vec2 head decisions alongside calibration, latency, and quantization profiling.

---

## 👥 Authors & Acknowledgements

**B.E. Third Year CSE Joint Project (Academic Session 2026–2027)**  
*Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala*

| Author | Roll No. | Role & Contributions | Profile |
| :--- | :---: | :--- | :--- |
| **Dhruv Singla** | `1024170434` | Dataset preparation, preprocessing, V4/V5 model development, evaluation, FastAPI/UI integration & documentation | [@dsingla3be24](https://github.com/dsingla3be24) |
| **Srishti** | `1024170451` | Dataset preparation, preprocessing, V4/V5 model development, evaluation, FastAPI/UI integration & documentation | — |

- **Lab Instructor / Supervisor**: **Ms. Arushi**, Lab Instructor, CSED, Thapar Institute of Engineering and Technology, Patiala.

---

## 📄 License & Third-Party Notices

- **Source Code & Project Artifacts**: Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 Dhruv Singla and Srishti.
- **Third-Party Datasets & Pretrained Weights**:
  - **ASVspoof 2019** is governed by the [Open Data Commons Attribution License (ODC-By)](https://www.asvspoof.org/).
  - **In-The-Wild**, **Fake-or-Real (FoR)**, **MLAAD**, and **`facebook/wav2vec2-base`** remain subject to their respective original licenses and terms of use.
