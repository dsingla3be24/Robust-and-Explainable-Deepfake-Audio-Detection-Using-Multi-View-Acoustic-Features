import os
import sys
import json
import numpy as np
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import preprocess_and_extract

warnings.filterwarnings('ignore')

protocol_path = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
cache_dir = "dataset/cache/train"

print("--- Step 1: Verifying Features ---")
with open(protocol_path, "r") as f:
    lines = f.readlines()[:10]

mismatches = 0
for line in lines:
    parts = line.strip().split()
    if len(parts) < 5: continue
    spk, file_id, _, _, label_str = parts
    
    audio_path = os.path.join(audio_dir, f"{file_id}.flac")
    cache_path = os.path.join(cache_dir, f"{file_id}.npz")
    
    if not os.path.exists(audio_path) or not os.path.exists(cache_path):
        print(f"Missing file for {file_id}")
        continue
        
    mel_db_fresh, feats_fresh, _, _ = preprocess_and_extract(audio_path)
    
    cached_data = np.load(cache_path)
    mel_db_cached = cached_data['mel_db']
    feats_cached = cached_data['acoustic_features']
    label_cached = cached_data['label']
    
    mel_diff = np.max(np.abs(mel_db_fresh - mel_db_cached))
    feats_diff = np.max(np.abs(feats_fresh - feats_cached))
    
    print(f"[{file_id}] Mel Shape: {mel_db_fresh.shape} vs {mel_db_cached.shape} | Feats Shape: {feats_fresh.shape} vs {feats_cached.shape}")
    print(f"[{file_id}] Max Mel Diff: {mel_diff:.6f} | Max Feat Diff: {feats_diff:.6f}")
    
    if not np.allclose(mel_db_fresh, mel_db_cached, atol=1e-4) or not np.allclose(feats_fresh, feats_cached, atol=1e-4):
        mismatches += 1

print(f"\nTotal Feature Mismatches: {mismatches}")

print("\n--- Step 2: Label Mapping ---")
sample_label_str = lines[0].strip().split()[4]
sample_cached_label = np.load(os.path.join(cache_dir, f"{lines[0].strip().split()[1]}.npz"))['label']
print(f"Train.txt label: '{sample_label_str}' -> Cached label: {sample_cached_label}")
print("Expected Mapping: human(bonafide)=0, fake(spoof)=1")
