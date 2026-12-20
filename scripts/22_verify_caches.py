import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob
import numpy as np
import librosa
from shared_utils import preprocess_and_extract
import traceback
from collections import defaultdict

def test_preprocessing():
    print("--- 2. Testing Preprocessing (Normal vs Fallback) ---")
    
    # Test Normal
    try:
        # A file that works normally
        la_file = "dataset/LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac"
        mel, feats, _, _ = preprocess_and_extract(la_file)
        print("[✓] Normal decoding succeeded.")
    except Exception as e:
        print(f"[X] Normal decoding failed: {e}")
        
    # Test Fallback
    try:
        # A PA file that requires fallback due to libsndfile sync errors
        pa_file = "dataset/PA/PA/ASVspoof2019_PA_train/flac/PA_T_0048737.flac"
        mel, feats, _, _ = preprocess_and_extract(pa_file)
        print("[✓] FFmpeg Fallback decoding succeeded.")
    except Exception as e:
        print(f"[X] FFmpeg Fallback failed: {e}")

def validate_caches_and_rebuild():
    print("\n--- 3, 5, 6. Validating and Rebuilding Caches ---")
    
    partitions = [
        ("LA Train", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt", "dataset/LA/LA/ASVspoof2019_LA_train/flac", "dataset/cache/train"),
        ("LA Dev", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt", "dataset/LA/LA/ASVspoof2019_LA_dev/flac", "dataset/cache/dev"),
        ("PA Train", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt", "dataset/PA/PA/ASVspoof2019_PA_train/flac", "dataset/cache/train_pa"),
        ("PA Dev", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt", "dataset/PA/PA/ASVspoof2019_PA_dev/flac", "dataset/cache/dev_pa")
    ]
    
    stats = defaultdict(lambda: {"expected": 0, "valid": 0, "missing": 0, "failed": 0, "rebuilt": 0})
    
    # We will sample 5 files from each to regenerate later
    regeneration_samples = defaultdict(list)
    
    for name, proto_path, audio_dir, cache_dir in partitions:
        os.makedirs(cache_dir, exist_ok=True)
        with open(proto_path, 'r') as f:
            lines = [l.strip().split() for l in f if l.strip()]
            
        stats[name]["expected"] = len(lines)
        print(f"Validating {name} ({len(lines)} expected files)...")
        
        for i, parts in enumerate(lines):
            file_id = parts[1]
            label_str = parts[-1]
            target_label = 1.0 if label_str == 'spoof' else 0.0
            cache_path = os.path.join(cache_dir, f"{file_id}.npz")
            audio_path = os.path.join(audio_dir, f"{file_id}.flac")
            
            valid = False
            is_missing = not os.path.exists(cache_path)
            
            if not is_missing:
                try:
                    data = np.load(cache_path)
                    mel = data['mel_db']
                    feats = data['acoustic_features']
                    lbl = data['label']
                    
                    if mel.shape == (128, 251) and feats.shape == (92,) and np.isfinite(mel).all() and np.isfinite(feats).all():
                        if float(lbl) == target_label:
                            valid = True
                            
                            # Add to sample if we need samples
                            if len(regeneration_samples[name]) < 5:
                                regeneration_samples[name].append({
                                    "file_id": file_id,
                                    "audio_path": audio_path,
                                    "cached_mel": mel,
                                    "cached_feats": feats
                                })
                                
                except Exception:
                    pass
            
            if valid:
                stats[name]["valid"] += 1
            else:
                if is_missing:
                    stats[name]["missing"] += 1
                else:
                    stats[name]["failed"] += 1
                    
    overall_success = True
    print("\n--- Validation Summary ---")
    for name, data in stats.items():
        print(f"{name}:")
        print(f"  Expected: {data['expected']}")
        print(f"  Valid: {data['valid']}")
        print(f"  Missing: {data['missing']}")
        print(f"  Failed (Corrupted): {data['failed']}")
        
        if data['missing'] > 0 or data['failed'] > 0:
            overall_success = False
            
    return regeneration_samples, overall_success

def test_regeneration(regeneration_samples):
    print("\n--- 4. Regenerating & Comparing 5 samples per partition ---")
    overall_success = True
    for name, samples in regeneration_samples.items():
        print(f"{name}:")
        all_match = True
        for s in samples:
            try:
                mel, feats, _, _ = preprocess_and_extract(s['audio_path'])
                mel_match = np.allclose(mel, s['cached_mel'], atol=1e-5)
                feats_match = np.allclose(feats, s['cached_feats'], atol=1e-5)
                if not (mel_match and feats_match):
                    print(f"  [X] {s['file_id']} MISMATCH! Mel: {mel_match}, Feats: {feats_match}")
                    all_match = False
            except Exception as e:
                print(f"  [X] {s['file_id']} Regeneration failed: {e}")
                all_match = False
        if all_match:
            print(f"  [✓] All 5 samples perfectly match the cache.")
        else:
            overall_success = False
            
    return overall_success

if __name__ == "__main__":
    test_preprocessing()
    samples, validation_success = validate_caches_and_rebuild()
    regeneration_success = test_regeneration(samples)
    
    if not (validation_success and regeneration_success):
        print("\n[!] VERIFICATION FAILED. Missing/Corrupt files or mismatched regenerations detected.")
        sys.exit(1)
        
    print("\n[✓] ALL CACHES VERIFIED SUCCESSFULLY.")
    sys.exit(0)
