import os
import sys
import time
import json
import numpy as np
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import preprocess_and_extract, CONFIG

warnings.filterwarnings('ignore')

pa_train_prot = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
audio_dir = "dataset/PA/PA/ASVspoof2019_PA_train/flac"
cache_dir = "dataset/cache/train"
os.makedirs(cache_dir, exist_ok=True)

with open(pa_train_prot, "r") as f:
    lines = [l for l in f.readlines() if l.strip()]

# Step 1: Benchmark cache generation for 10 clips
print("--- Caching 10 PA clips ---")
start_time = time.time()
test_lines = lines[:10]
mismatches = 0

for line in test_lines:
    parts = line.strip().split()
    file_id = parts[1]
    label_str = parts[4]
    label = 0.0 if label_str == 'bonafide' else 1.0
    
    audio_path = os.path.join(audio_dir, f"{file_id}.flac")
    out_path = os.path.join(cache_dir, f"{file_id}.npz")
    
    # Generate and save
    try:
        mel_fresh, feat_fresh, _, _ = preprocess_and_extract(audio_path)
        np.savez_compressed(
            out_path, mel_db=mel_fresh, acoustic_features=feat_fresh, 
            label=label, file_id=file_id, config_str=json.dumps(CONFIG, sort_keys=True)
        )
        
        # Reload and verify
        data = np.load(out_path)
        mel_cache = data['mel_db']
        feat_cache = data['acoustic_features']
        
        mel_diff = np.max(np.abs(mel_fresh - mel_cache))
        feat_diff = np.max(np.abs(feat_fresh - feat_cache))
        print(f"[{file_id}] Mel: {mel_fresh.shape} Diff: {mel_diff:.6f} | Feat: {feat_fresh.shape} Diff: {feat_diff:.6f}")
        if not np.allclose(mel_fresh, mel_cache, atol=1e-4) or not np.allclose(feat_fresh, feat_cache, atol=1e-4):
            mismatches += 1
    except Exception as e:
        print(f"Failed to process {file_id}: {e}")

elapsed = time.time() - start_time
print(f"10 clips cached and verified in {elapsed:.2f}s. Mismatches: {mismatches}")
total_pa = 54000 + 29700 # Train + Dev
est_cache_time = (elapsed / 10.0) * total_pa
print(f"Estimated time to cache all PA Train+Dev (1 core): {est_cache_time/3600:.2f} hours")
# Check disk size of one npz
size_bytes = os.path.getsize(os.path.join(cache_dir, f"{test_lines[0].strip().split()[1]}.npz"))
print(f"Estimated disk space for PA Train+Dev: {(size_bytes * total_pa) / (1024**3):.2f} GB")

print("\n--- Verifying Underlying Speaker Overlap ---")
def get_spk(prot_path):
    with open(prot_path, "r") as f:
        # ASVspoof IDs like "LA_0079", take the "0079" part
        return set(line.strip().split()[0].split('_')[1] for line in f if line.strip())

la_tr = get_spk("dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
la_dev = get_spk("dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
la_eval = get_spk("dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")

pa_tr = get_spk("dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt")
pa_dev = get_spk("dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt")
pa_eval = get_spk("dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt")

print(f"LA Train/Dev Overlap: {len(la_tr.intersection(la_dev))}")
print(f"LA Train/Eval Overlap: {len(la_tr.intersection(la_eval))}")
print(f"LA Dev/Eval Overlap: {len(la_dev.intersection(la_eval))}")

print(f"PA Train/Dev Overlap: {len(pa_tr.intersection(pa_dev))}")
print(f"PA Train/Eval Overlap: {len(pa_tr.intersection(pa_eval))}")
print(f"PA Dev/Eval Overlap: {len(pa_dev.intersection(pa_eval))}")

print(f"LA Train / PA Train Overlap: {len(la_tr.intersection(pa_tr))}")
print(f"LA Train / PA Dev Overlap: {len(la_tr.intersection(pa_dev))}")
print(f"LA Dev / PA Dev Overlap: {len(la_dev.intersection(pa_dev))}")

if len(la_tr.intersection(pa_tr)) > 0:
    print(f"Identical speakers used in LA and PA train! -> {la_tr.intersection(pa_tr)}")
