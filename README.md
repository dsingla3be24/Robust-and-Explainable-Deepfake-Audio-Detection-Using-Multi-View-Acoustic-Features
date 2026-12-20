<div align="center">

# 🎙️ Robust & Explainable Deepfake Audio Detection

**Detecting AI-Synthesized Speech, Voice Conversion, and Replay Attacks Using Multi-View Acoustic Features & Wav2Vec2**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Studio_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Wav2Vec2](https://img.shields.io/badge/HuggingFace-Wav2Vec2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/facebook/wav2vec2-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

</div>

---

## ✨ Overview

This project verifies whether an audio recording is **🟢 REAL (Bonafide Human)** or **🔴 FAKE (TTS Synthesis, Voice Conversion, or Acoustic Replay)** through a complete training, evaluation, and interactive FastAPI web studio pipeline:

- 🔀 **Multi-Model Inference**: Switch live between **V5 Balanced** (default), **V5 Original**, and **V4 Dual-Branch Fusion** in the browser dashboard.
- 🔍 **Explainable Diagnostics**: Visualizes **Time-Domain Waveforms**, **Log-Mel Spectrograms**, **Conv3 Grad-CAM** overlays, and **SHAP** acoustic feature attributions (`92` descriptors).
- 🎛️ **Studio Web Interface**: Multi-theme FastAPI UI (`templates/index.html`) supporting `.wav`, `.flac`, and `.mp3` uploads with real-time playback and acoustic telemetry (`Crest Factor`, `HNR`, `RMS Std`, `ZCR`).

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A["🎙️ Audio Input<br/>(.wav / .flac / .mp3 · 16 kHz Mono)"] --> B["V4: Log-Mel CNN + 92-Feature MLP<br/>Learned Fusion (α ≈ 0.1520)"]
    A --> C["V5: Frozen Wav2Vec2 (768-dim)<br/>Original / Replay-Balanced Head"]
    B --> D{"Score p ≥ τ ?"}
    C --> D
    D -->|"Yes"| E["🔴 FAKE (Spoof)"]
    D -->|"No"| F["🟢 REAL (Bonafide)"]
    B -.-> G["🔥 Grad-CAM & 📈 SHAP Plots"]
```

### 🧠 Models at a Glance

| Model | Input Representation | Architecture & Trainable Params | Operating Threshold ($\tau$) | Role |
| :--- | :--- | :--- | :---: | :--- |
| **V5 Balanced** ⭐ | 4.0s Standardized Waveform → `facebook/wav2vec2-base` (768-d) | `AudioSpoofClassifier` (`215,425` head params) · Replay-weighted BCE (`2.2×`) | **`0.6800`** | **Default** (best overall balance) |
| **V5 Original** | 4.0s Standardized Waveform → `facebook/wav2vec2-base` (768-d) | `AudioSpoofClassifier` (`215,425` head params) · Unweighted BCE | **`0.7300`** | High genuine acceptance |
| **V4 Fusion** | `128×251` Log-Mel + `92` Acoustic Features (denoised) | 3-Layer CNN + 92-dim MLP · Late fusion ($\alpha \approx 0.1520$, `109,691` params) | **`0.7659`** | Compact baseline & XAI source |

> **Note**: When running V5 in the web UI, the Grad-CAM and SHAP panels serve as V4 compatibility views (with frame-wise Wav2Vec2 $L_2$-norm energy fallback) rather than direct attribution of the V5 head.

---

## 📊 Key Results

Evaluated strictly at frozen development thresholds with zero test-set tuning:

### 1. Multi-Corpus Benchmark (`396` Usable Test Clips)
*190 genuine + 206 spoof (`161` synthesis, `45` replay) across ASVspoof 2019 LA/PA, In-The-Wild, MLAAD, and Fake-or-Real:*

| Model | Accuracy | Balanced Accuracy | Spoof F1 | Genuine Recall | Spoof Recall | Replay Recall | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V5 Balanced** ⭐ | **`79.55%`** | **`79.40%`** | **`80.85%`** | `75.79%` | `83.01%` | `73.33%` | **`0.8367`** |
| **V5 Original** | `75.25%` | `75.52%` | `74.35%` | **`82.11%`** | `68.93%` | `53.33%` | `0.8357` |
| **V4 Fusion** | `75.76%` | `75.17%` | `79.40%` | `60.53%` | **`89.81%`** | **`86.67%`** | `0.7760` |

### 2. V4 on Selected ASVspoof 2019 Evaluation (`1,000` Clips)
*500 LA + 500 PA (500 genuine + 500 spoof; separate LA Dev EER = `5.02%`):*

| Track | Genuine Recall | Spoof Recall | Balanced Accuracy | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logical Access (LA)** | `93.20%` | `79.60%` | `86.40%` | `0.9319` |
| **Physical Access (PA)** | `83.20%` | `82.40%` | `82.80%` | `0.8975` |
| **Combined (`1,000`)** | **`88.20%`** | **`81.00%`** | **`84.60%`** | **`0.9114`** |

---

## 🚀 Quick Start

### 1. Setup Environment
*Requires Python **3.10+** and **FFmpeg** on PATH (used as fallback decoder for malformed audio).*

```bash
git clone https://github.com/dsingla3be24/Robust-and-Explainable-Deepfake-Audio-Detection-Using-Multi-View-Acoustic-Features.git
cd Robust-and-Explainable-Deepfake-Audio-Detection-Using-Multi-View-Acoustic-Features

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Web Studio

```bash
python -m uvicorn app_v3:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/`**, upload any `.wav`, `.flac`, or `.mp3` file (or try `tests/sample_real.wav` and `tests/sample_fake.flac`), pick a model, and click **Analyze Audio Authenticity**.

> *First launch downloads `facebook/wav2vec2-base` from Hugging Face; if offline, the app falls back to V4 automatically.*

### 3. Run Smoke Tests

```bash
python tests/run_tests.py --suite basic
```

---

## 📁 Project Structure

```text
├── app_v3.py             # FastAPI server (/, /info, /analyze)
├── shared_utils.py       # V4 CNN + 92-Feature MLP, late fusion & preprocessing
├── src/detector_v5.py    # V5 Wav2Vec2 inference engine
├── templates/index.html  # Interactive multi-theme Studio UI
├── models/               # Pretrained V4 & V5 checkpoints + SHAP background
├── results/              # Saved evaluation summaries & confusion counts
├── scripts/              # Training, feature caching & benchmark scripts
├── tests/                # Unified test runner & sample audio fixtures
├── AUTHORS.md            # Project authors & academic attribution
└── LICENSE               # MIT License
```

*(Raw datasets such as ASVspoof 2019, In-The-Wild, Fake-or-Real, and MLAAD are excluded and must be downloaded separately for retraining or full-corpus benchmarking.)*

---

## 👥 Authors & Attribution

**B.E. Third Year CSE Joint Project (2026–2027)** · *Thapar Institute of Engineering and Technology, Patiala*

| Author | Roll No. | GitHub | Contributions |
| :--- | :---: | :--- | :--- |
| **Dhruv Singla** | `1024170434` | [@dsingla3be24](https://github.com/dsingla3be24) | Dataset prep, V4/V5 models, evaluation, FastAPI/UI & docs |
| **Srishti** | `1024170451` | — | Dataset prep, V4/V5 models, evaluation, FastAPI/UI & docs |

Supervised by **Ms. Arushi**, Lab Instructor (CSED). See [AUTHORS.md](AUTHORS.md) for full details.

---

## 📄 License

- **Codebase**: Released under the **[MIT License](LICENSE)** — Copyright © 2026 Dhruv Singla & Srishti.
- **Datasets & Backbone**: **ASVspoof 2019** (ODC-By), **In-The-Wild**, **Fake-or-Real**, **MLAAD**, and **`facebook/wav2vec2-base`** remain subject to their respective original licenses.
