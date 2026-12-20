import os
import sys
import glob
import numpy as np
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import preprocess_and_extract

def check_overlap(la_prot, pa_prot):
    with open(la_prot, "r") as f:
        la_spks = set(line.strip().split()[0] for line in f if line.strip())
    with open(pa_prot, "r") as f:
        pa_spks = set(line.strip().split()[0] for line in f if line.strip())
    
    overlap = la_spks.intersection(pa_spks)
    return la_spks, pa_spks, overlap

def count_classes(prot_path):
    human = 0
    fake = 0
    with open(prot_path, "r") as f:
        for line in f:
            if not line.strip(): continue
            label = line.strip().split()[4]
            if label == "bonafide":
                human += 1
            else:
                fake += 1
    return human, fake

print("--- Data and Speaker Overlap Analysis ---")
la_train_prot = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
pa_train_prot = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"

if not os.path.exists(pa_train_prot):
    print("PA dataset not found in expected path!")
else:
    la_spk, pa_spk, overlap = check_overlap(la_train_prot, pa_train_prot)
    print(f"LA Train Speakers: {len(la_spk)}")
    print(f"PA Train Speakers: {len(pa_spk)}")
    print(f"Overlap (Train): {len(overlap)} speakers")
    
    la_h, la_f = count_classes(la_train_prot)
    pa_h, pa_f = count_classes(pa_train_prot)
    print(f"LA Train - Human: {la_h}, Fake: {la_f}")
    print(f"PA Train - Human: {pa_h}, Fake: {pa_f}")

print("\n--- Verifying PA Features vs Regenerated (if cached) ---")
audio_dir = "dataset/PA/PA/ASVspoof2019_PA_train/flac"
cache_dir = "dataset/cache/train"
if os.path.exists(pa_train_prot):
    with open(pa_train_prot, "r") as f:
        lines = [l for l in f.readlines() if l.strip()][:10]
    
    mismatches = 0
    missing = 0
    for line in lines:
        parts = line.strip().split()
        file_id = parts[1]
        label_str = parts[4]
        
        audio_path = os.path.join(audio_dir, f"{file_id}.flac")
        cache_path = os.path.join(cache_dir, f"{file_id}.npz")
        
        if not os.path.exists(cache_path):
            missing += 1
            continue
            
        mel_fresh, feat_fresh, _, _ = preprocess_and_extract(audio_path)
        data = np.load(cache_path)
        
        mel_cache = data['mel_db']
        feat_cache = data['acoustic_features']
        
        if not np.allclose(mel_fresh, mel_cache, atol=1e-4) or not np.allclose(feat_fresh, feat_cache, atol=1e-4):
            mismatches += 1
            print(f"Mismatch in {file_id}")
    
    if missing == len(lines):
        print("PA features are NOT cached yet. Must run caching on PA.")
    else:
        print(f"Checked 10 PA files. Mismatches: {mismatches}. Missing: {missing}")

print("\n--- Next Steps & CPU Training Time Estimate ---")
total_clips = (la_h + la_f) + (pa_h + pa_f)
print(f"Total training clips (LA+PA): {total_clips}")
# Assume ~0.05 seconds per step on CPU, batch size 64 => ~50 seconds per epoch per 10k clips
est_seconds_per_epoch = (total_clips / 64) * 0.25 # ~0.25s per batch iteration on CPU
print(f"Estimated CPU time per epoch: {est_seconds_per_epoch/60:.2f} minutes")
