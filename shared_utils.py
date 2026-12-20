import torch
import torch.nn as nn
import librosa
import numpy as np
import noisereduce as nr

CONFIG = {
    "sample_rate": 16000,
    "target_duration_sec": 4,
    "mel_bands": 128,
    "hop_length": 256,
    "n_fft": 1024,
    "win_length": 512,
    "acoustic_features_count": 92
}

FEATURE_NAMES = [
    "Pitch Mean", "Pitch Std", "RMS Mean", "RMS Std", "Voiced %", "HNR",
    "Centroid Mean", "Centroid Std", "Flatness Mean", "Flatness Std", "Flux Mean", "Flux Std"
] + [f"MFCC_{i}" for i in range(1, 41)] + [f"MFCC_Std_{i}" for i in range(1, 41)]

class SpectrogramCNN(nn.Module):
    def __init__(self):
        super(SpectrogramCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1) # p_CNN_fake logit
        )

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.fc(x)

class VoiceFeatureModel(nn.Module):
    def __init__(self, input_dim=92):
        super(VoiceFeatureModel, self).__init__()
        self.bn = nn.BatchNorm1d(input_dim)
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # p_feature_fake logit
        )

    def forward(self, x):
        x = self.bn(x)
        return self.fc(x)

class LateFusionModel(nn.Module):
    def __init__(self, num_features=92):
        super(LateFusionModel, self).__init__()
        self.cnn = SpectrogramCNN()
        self.feature_model = VoiceFeatureModel(num_features)
        
        # Smooth bounded parameter mapping to [0,1]
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        
    def forward(self, spec, feats):
        cnn_logit = self.cnn(spec)
        feat_logit = self.feature_model(feats)
        
        p_cnn = torch.sigmoid(cnn_logit)
        p_feat = torch.sigmoid(feat_logit)
        
        alpha = torch.sigmoid(self.alpha_logit)
        p_fused = alpha * p_cnn + (1 - alpha) * p_feat
        
        return p_fused

def preprocess_and_extract(audio_path=None, y=None, sr=None):
    if y is None or sr is None:
        try:
            y, sr = librosa.load(audio_path, sr=16000)
        except Exception as e:
            import tempfile
            import subprocess
            import os
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                proc = subprocess.run(['ffmpeg', '-y', '-i', audio_path, '-ar', '16000', tmp_path], 
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                os.makedirs(log_dir, exist_ok=True)
                log_file = os.path.join(log_dir, "ffmpeg_fallbacks.log")
                with open(log_file, "a") as logf:
                    logf.write(f"Fallback triggered for {audio_path}: {e}\n")
                    if proc.returncode != 0 or "Warning" in proc.stderr:
                        logf.write(f"FFmpeg stderr: {proc.stderr}\n")
                
                if proc.returncode != 0:
                    raise RuntimeError("FFmpeg failed to decode the file")
                    
                y, sr = librosa.load(tmp_path, sr=16000)
                
                duration = len(y) / sr
                if duration == 0 or not np.isfinite(y).all():
                    raise RuntimeError("Decoded file has 0 duration or non-finite samples")
                    
            except Exception as e2:
                with open("quarantine.log", "a") as logf:
                    logf.write(f"QUARANTINED: {audio_path} - Unresolved corruption: {e2}\n")
                raise ValueError(f"Corrupted audio file quarantined: {audio_path}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
    
    # 1. Noise reduction
    y = nr.reduce_noise(y=y, sr=sr)
    
    # 2. Extract Acoustic Features ON VALID SEGMENT BEFORE PADDING
    # pYIN for F0 and true voiced frames
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
    
    valid_f0 = f0[voiced_flag] if (f0 is not None and voiced_flag is not None) else []
    pitch_mean = np.mean(valid_f0) if len(valid_f0) > 0 else 0.0
    pitch_std = np.std(valid_f0) if len(valid_f0) > 0 else 0.0
    
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
    
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    
    # HNR Proxy (Harmonic separation vs residual energy)
    y_harmonic = librosa.effects.harmonic(y)
    y_noise = y - y_harmonic
    p_harm = float(np.mean(y_harmonic**2))
    p_noise = float(np.mean(y_noise**2))
    hnr = float(10 * np.log10(p_harm / (p_noise + 1e-9))) if p_noise > 0 else 30.0
    hnr = np.clip(hnr, 0.0, 45.0)
    
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    flux = librosa.onset.onset_strength(y=y, sr=sr)
    
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    
    custom_feats = np.array([
        pitch_mean, pitch_std, rms_mean, rms_std, voiced_ratio, hnr,
        np.mean(cent), np.std(cent), np.mean(flatness), np.std(flatness), 
        np.mean(flux), np.std(flux)
    ])
    
    acoustic_features = np.concatenate([custom_feats, np.mean(mfccs, axis=1), np.std(mfccs, axis=1)])
    
    # 3. Apply Padding for CNN
    target_len = 16000 * 4
    if len(y) > target_len: y_padded = y[:target_len]
    else: y_padded = np.pad(y, (0, target_len - len(y)), 'constant')
    
    # 4. Extract Spectrogram from padded
    mel = librosa.feature.melspectrogram(y=y_padded, sr=sr, n_fft=1024, hop_length=256, win_length=512, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    return mel_db, acoustic_features, y_padded, sr
