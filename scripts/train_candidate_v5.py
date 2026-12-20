"""
Trains a candidate dual-branch deepfake detection model using realistic
training-only audio augmentations (additive noise, room reflections, codec simulation).
Preserves ground-truth labels.
Saves model checkpoint to models/fusion_model_v5_candidate.pth.
"""
import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import librosa
from multiprocessing import Pool, cpu_count
from sklearn.metrics import roc_curve

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract
from scripts.audio_augmentations import apply_training_augmentations

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def load_audio_file(audio_path, sr=16000):
    try:
        y, s = librosa.load(audio_path, sr=sr)
        return y, s
    except Exception:
        import tempfile, subprocess
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            subprocess.run(['ffmpeg', '-y', '-i', audio_path, '-ar', str(sr), tmp_path],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            y, s = librosa.load(tmp_path, sr=sr)
            return y, s
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

def process_augmented_sample(args):
    """
    Worker task: loads audio, applies realistic training augmentation,
    and extracts Log-Mel + 92 acoustic descriptors.
    """
    file_id, audio_path, label, domain, augment = args
    try:
        y, sr = load_audio_file(audio_path, sr=16000)
        if len(y) == 0:
            return None
        
        # Apply training-only augmentation if requested
        if augment:
            y = apply_training_augmentations(y, sr=sr)
            
        # Target length 4.0s for CNN
        target_len = 16000 * 4
        if len(y) > target_len:
            y_cnn = y[:target_len]
        else:
            y_cnn = np.pad(y, (0, target_len - len(y)), 'constant')
            
        # Extract Log-Mel Spectrogram (128, 251)
        mel = librosa.feature.melspectrogram(
            y=y_cnn, sr=sr, n_fft=1024, hop_length=256, win_length=512, n_mels=128
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Extract 92 Handcrafted Acoustic Descriptors on y_cnn (synchronized)
        f0, voiced_flag, _ = librosa.pyin(
            y_cnn, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr
        )
        valid_f0 = f0[voiced_flag] if (f0 is not None and voiced_flag is not None) else []
        pitch_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
        pitch_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
        voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
        
        rms = librosa.feature.rms(y=y_cnn)[0]
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))
        
        w_harm = librosa.effects.harmonic(y_cnn)
        w_noise = y_cnn - w_harm
        p_harm = float(np.mean(w_harm ** 2))
        p_noise = float(np.mean(w_noise ** 2))
        hnr = float(10 * np.log10(p_harm / (p_noise + 1e-9))) if p_noise > 0 else 30.0
        hnr = np.clip(hnr, 0.0, 45.0)
        
        cent = librosa.feature.spectral_centroid(y=y_cnn, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(y=y_cnn)[0]
        flux = librosa.onset.onset_strength(y=y_cnn, sr=sr)
        
        mfccs = librosa.feature.mfcc(y=y_cnn, sr=sr, n_mfcc=40)
        
        custom_feats = np.array([
            pitch_mean, pitch_std, rms_mean, rms_std, voiced_ratio, hnr,
            np.mean(cent), np.std(cent), np.mean(flatness), np.std(flatness),
            np.mean(flux), np.std(flux)
        ])
        acoustic_features = np.concatenate([
            custom_feats, np.mean(mfccs, axis=1), np.std(mfccs, axis=1)
        ])
        
        return (mel_db, acoustic_features, label, domain)
    except Exception as e:
        return None

def build_dataset_tasks(proto_path, audio_dir, domain, limit_per_class, augment=True):
    bonafide_tasks = []
    spoof_tasks = []
    
    with open(proto_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            fid = parts[1]
            lbl_str = parts[-1]
            apath = os.path.join(audio_dir, f"{fid}.flac")
            if not os.path.exists(apath):
                apath = os.path.join(audio_dir, f"{fid}.wav")
            if not os.path.exists(apath):
                continue
                
            if lbl_str == 'bonafide' and len(bonafide_tasks) < limit_per_class:
                bonafide_tasks.append((fid, apath, 0.0, domain, augment))
            elif lbl_str == 'spoof' and len(spoof_tasks) < limit_per_class:
                spoof_tasks.append((fid, apath, 1.0, domain, augment))
                
            if len(bonafide_tasks) >= limit_per_class and len(spoof_tasks) >= limit_per_class:
                break
                
    return bonafide_tasks + spoof_tasks

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return float(eer), float(thresholds[idx])

def train_candidate():
    print("=" * 65)
    print("  TRAINING CANDIDATE MODEL V5 (REALISTIC TRAINING AUGMENTATION)")
    print("=" * 65)
    start_time = time.time()
    
    # 1. Prepare Training Tasks (Balanced: 1000 LA Bonafide, 1000 LA Spoof, 1000 PA Bonafide, 1000 PA Spoof)
    print("Selecting 4,000 balanced LA+PA training recordings...")
    la_train_proto = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
    la_train_audio = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_train/flac")
    
    pa_train_proto = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt")
    pa_train_audio = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_train/flac")
    
    train_tasks_la = build_dataset_tasks(la_train_proto, la_train_audio, "LA", limit_per_class=1000, augment=True)
    train_tasks_pa = build_dataset_tasks(pa_train_proto, pa_train_audio, "PA", limit_per_class=1000, augment=True)
    all_train_tasks = train_tasks_la + train_tasks_pa
    print(f"Total training tasks: {len(all_train_tasks)} (LA: {len(train_tasks_la)}, PA: {len(train_tasks_pa)})")
    
    # 2. Prepare Dev Tasks (Un-augmented, for clean threshold selection)
    la_dev_proto = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    la_dev_audio = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_dev/flac")
    
    pa_dev_proto = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt")
    pa_dev_audio = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_dev/flac")
    
    dev_tasks_la = build_dataset_tasks(la_dev_proto, la_dev_audio, "LA", limit_per_class=250, augment=False)
    dev_tasks_pa = build_dataset_tasks(pa_dev_proto, pa_dev_audio, "PA", limit_per_class=250, augment=False)
    all_dev_tasks = dev_tasks_la + dev_tasks_pa
    print(f"Total dev validation tasks: {len(all_dev_tasks)} (LA: {len(dev_tasks_la)}, PA: {len(dev_tasks_pa)})")
    
    # 3. Parallel Feature Extraction
    workers = min(8, cpu_count())
    print(f"\nExtracting features in parallel across {workers} CPU workers...")
    
    t0 = time.time()
    with Pool(workers) as pool:
        train_results = pool.map(process_augmented_sample, all_train_tasks)
    train_results = [r for r in train_results if r is not None]
    print(f"Extracted {len(train_results)} training samples in {time.time() - t0:.1f}s.")
    
    with Pool(workers) as pool:
        dev_results = pool.map(process_augmented_sample, all_dev_tasks)
    dev_results = [r for r in dev_results if r is not None]
    print(f"Extracted {len(dev_results)} dev validation samples in {time.time() - t0:.1f}s.")
    
    # 4. Convert to Tensors
    n_train = len(train_results)
    X_train_mel = torch.zeros((n_train, 1, 128, 251), dtype=torch.float32)
    X_train_ac = torch.zeros((n_train, 92), dtype=torch.float32)
    y_train = torch.zeros((n_train, 1), dtype=torch.float32)
    
    for i, (mel_db, ac, lbl, _) in enumerate(train_results):
        X_train_mel[i, 0] = torch.tensor(mel_db, dtype=torch.float32)
        X_train_ac[i] = torch.tensor(ac, dtype=torch.float32)
        y_train[i, 0] = lbl
        
    n_dev = len(dev_results)
    X_dev_mel = torch.zeros((n_dev, 1, 128, 251), dtype=torch.float32)
    X_dev_ac = torch.zeros((n_dev, 92), dtype=torch.float32)
    y_dev = torch.zeros((n_dev, 1), dtype=torch.float32)
    
    for i, (mel_db, ac, lbl, _) in enumerate(dev_results):
        X_dev_mel[i, 0] = torch.tensor(mel_db, dtype=torch.float32)
        X_dev_ac[i] = torch.tensor(ac, dtype=torch.float32)
        y_dev[i, 0] = lbl
        
    # 5. Model Training on MPS/CPU
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"\nInitializing LateFusionModel on acceleration device: {device}...")
    
    model = LateFusionModel(num_features=92).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCELoss()
    
    train_loader = DataLoader(
        TensorDataset(X_train_mel, X_train_ac, y_train),
        batch_size=128, shuffle=True
    )
    
    epochs = 15
    print(f"Training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for b_mel, b_ac, b_y in train_loader:
            b_mel, b_ac, b_y = b_mel.to(device), b_ac.to(device), b_y.to(device)
            optimizer.zero_grad()
            preds = model(b_mel, b_ac)
            loss = criterion(preds, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_y)
            
        avg_loss = total_loss / n_train
        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.4f}")
            
    # 6. Evaluation & Threshold Selection on Dev Set
    model.eval()
    with torch.no_grad():
        dev_preds = model(X_dev_mel.to(device), X_dev_ac.to(device)).cpu().numpy().flatten()
    dev_labels = y_dev.numpy().flatten()
    
    dev_eer, dev_threshold = compute_eer(dev_labels, dev_preds)
    alpha = torch.sigmoid(model.alpha_logit).item()
    print(f"\nCandidate V5 Training Complete:")
    print(f"  Dev EER:            {dev_eer * 100:.2f}%")
    print(f"  Dev EER Threshold:  {dev_threshold:.4f}")
    print(f"  Learned Alpha:      {alpha:.4f}")
    
    # 7. Save Candidate Checkpoint
    checkpoint_path = os.path.join(MODELS_DIR, "fusion_model_v5_candidate.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': dev_threshold,
        'dev_eer': dev_eer,
        'alpha': alpha,
        'epochs': epochs,
        'training_samples': n_train,
        'training_time_sec': time.time() - start_time
    }, checkpoint_path)
    print(f"Saved candidate checkpoint to: {checkpoint_path}")
    print("=" * 65)

if __name__ == "__main__":
    train_candidate()
