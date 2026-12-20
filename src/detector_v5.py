import os
import sys
import io
import base64
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Model

class AudioSpoofClassifier(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        return self.net(x).squeeze(-1)

class DeepfakeAudioDetectorV5:
    """Production inference engine utilizing pretrained Wav2Vec2 representations and calibrated classification heads."""
    def __init__(self, default_variant="v5_balanced", checkpoint_path=None, device=None):
        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"[DetectorV5] Initializing on device: {self.device}")
        
        # 1. Load pretrained audio encoder (shared across heads)
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.encoder.eval()
        self.encoder.to(self.device)
        
        # 2. Load candidate heads
        self.heads = {}
        self.thresholds = {}
        
        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            h = AudioSpoofClassifier(in_dim=768, hidden_dim=256, dropout=0.2)
            h.load_state_dict(ckpt["model_state_dict"])
            h.eval()
            h.to(self.device)
            tau = float(ckpt.get("calibrated_threshold", 0.6800))
            self.heads[default_variant] = h
            self.thresholds[default_variant] = tau
            self.heads["v5"] = h
            self.thresholds["v5"] = tau
            print(f"[DetectorV5] Custom Head loaded from {checkpoint_path}: threshold = {tau:.4f}")
        else:
            base_models_dir = Path(__file__).resolve().parent.parent / "models"
            # Head A: Balanced Candidate (Threshold calibrated on dev: 0.6800)
            bal_path = base_models_dir / "candidate_v5_balanced.pth"
            if not bal_path.exists():
                bal_path = Path("models/candidate_v5_balanced.pth")
            if bal_path.exists():
                ckpt_bal = torch.load(bal_path, map_location=self.device, weights_only=False)
                h_bal = AudioSpoofClassifier(in_dim=768, hidden_dim=256, dropout=0.2)
                h_bal.load_state_dict(ckpt_bal["model_state_dict"])
                h_bal.eval()
                h_bal.to(self.device)
                self.heads["v5_balanced"] = h_bal
                self.heads["v5"] = h_bal
                self.thresholds["v5_balanced"] = float(ckpt_bal.get("calibrated_threshold", 0.6800))
                self.thresholds["v5"] = self.thresholds["v5_balanced"]
                print(f"[DetectorV5] Balanced Head loaded: threshold = {self.thresholds['v5_balanced']:.4f}")
                
            # Head B: Original Wav2Vec2 Candidate (Frozen threshold: 0.7300)
            orig_path = base_models_dir / "candidate_wav2vec2_classifier.pth"
            if not orig_path.exists():
                orig_path = Path("models/candidate_wav2vec2_classifier.pth")
            if orig_path.exists():
                ckpt_orig = torch.load(orig_path, map_location=self.device, weights_only=False)
                h_orig = AudioSpoofClassifier(in_dim=768, hidden_dim=256, dropout=0.3)
                h_orig.load_state_dict(ckpt_orig["model_state_dict"])
                h_orig.eval()
                h_orig.to(self.device)
                self.heads["v5_orig"] = h_orig
                self.thresholds["v5_orig"] = float(ckpt_orig.get("calibrated_threshold", 0.7300))
                print(f"[DetectorV5] Original Head loaded: threshold = {self.thresholds['v5_orig']:.4f}")
            
        self.default_variant = default_variant
        self.threshold = self.thresholds.get(default_variant, 0.6800)
        self.model_name = "V5 Balanced (Wav2Vec2 Foundation Model)"

    def load_audio(self, audio_source, target_sr=16000, max_seconds=4.0):
        """Load audio from path or byte buffer, convert to mono 16kHz, pad or truncate."""
        max_samples = int(target_sr * max_seconds)
        if isinstance(audio_source, (str, bytes, io.BytesIO)):
            if isinstance(audio_source, bytes):
                audio_source = io.BytesIO(audio_source)
            try:
                wav, sr = sf.read(audio_source, dtype="float32")
            except Exception:
                wav, sr = librosa.load(audio_source, sr=target_sr, mono=True)
        else:
            raise ValueError("Unsupported audio input type")
            
        if len(wav.shape) > 1:
            wav = np.mean(wav, axis=1)
            
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            
        orig_len = len(wav)
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        elif len(wav) < max_samples:
            wav = np.pad(wav, (0, max_samples - len(wav)), mode='constant')
            
        std = np.std(wav)
        if std > 1e-6:
            norm_wav = (wav - np.mean(wav)) / std
        else:
            norm_wav = wav
            
        return wav, norm_wav, target_sr, orig_len / target_sr

    def predict(self, audio_source, variant="v5_balanced"):
        if variant not in self.heads:
            raise KeyError(
                f"Requested model variant '{variant}' is not loaded. "
                f"Available loaded variants: {list(self.heads.keys())}. "
                f"Ensure the corresponding checkpoint exists under models/."
            )
            
        classifier = self.heads[variant]
        threshold = self.thresholds[variant]
        
        raw_wav, norm_wav, sr, duration = self.load_audio(audio_source)
        inp = torch.tensor(np.array([norm_wav]), dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            outputs = self.encoder(inp)
            hidden_states = outputs.last_hidden_state # [1, T, 768]
            pooled = hidden_states.mean(dim=1)        # [1, 768]
            logit = classifier(pooled).item()
            prob = float(torch.sigmoid(torch.tensor(logit)).item())
            
        verdict = "FAKE" if prob >= threshold else "REAL"
        model_score_pct = prob * 100.0
        
        # Temporal representation energy across Wav2Vec2 frames
        frame_energies = hidden_states[0].norm(dim=-1).cpu().numpy()
        time_axis = np.linspace(0, min(duration, 4.0), len(frame_energies))
        
        # Generate temporal telemetry plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.5), dpi=120)
        plt.style.use('default')
        
        # Plot 1: Waveform
        t_wav = np.linspace(0, len(raw_wav)/sr, len(raw_wav))
        ax1.plot(t_wav, raw_wav, color='#3b82f6', alpha=0.8, linewidth=0.8)
        ax1.set_title("Audio Waveform Telemetry", fontsize=10, fontweight='bold')
        ax1.set_xlabel("Time (s)", fontsize=8)
        ax1.set_ylabel("Amplitude", fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Latent Representation Energy (Strictly scoped as representation visualization)
        plot_color = '#ef4444' if verdict == "FAKE" else '#10b981'
        ax2.plot(time_axis, frame_energies, color=plot_color, linewidth=1.5)
        ax2.fill_between(time_axis, frame_energies, color=plot_color, alpha=0.2)
        ax2.set_title("Wav2Vec2 Latent Representation Energy (L2 Norm over Hidden Frames)\n[Representation Visualization — Not Grad-CAM or Causal Feature Attribution]", fontsize=9, fontweight='bold')
        ax2.set_xlabel("Time (s)", fontsize=8)
        ax2.set_ylabel("Latent Frame Energy", fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)
        heatmap_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        variant_label = "V5 Balanced" if "bal" in variant or variant == "v5" else "V5 Original"
        return {
            "model_name": f"{variant_label} (Wav2Vec2 Foundation Model)",
            "verdict": verdict,
            "model_score": round(model_score_pct, 2),
            "uncalibrated_probability": prob,
            "calibrated_threshold": threshold,
            "threshold_margin": round(prob - threshold, 4),
            "duration_seconds": round(duration, 2),
            "sample_rate": sr,
            "representation_visualization": heatmap_base64,
            "heatmap_base64": heatmap_base64,
            "verdict_reason": (
                f"Classified as {verdict} by {variant_label}. "
                f"Model score: {model_score_pct:.1f}% (Operating Threshold: {threshold*100:.1f}%, Margin: {prob - threshold:+.4f})."
            )
        }

    def predict_audio_file(self, audio_source, variant=None):
        """Convenience wrapper mapping result keys for backward compatibility."""
        res = self.predict(audio_source, variant=variant or self.default_variant)
        res["confidence_score"] = res["model_score"]
        res["probability"] = res["uncalibrated_probability"]
        return res

if __name__ == "__main__":
    detector = DeepfakeAudioDetectorV5()
    print("DetectorV5 initialized successfully.")
