import os
import sys
import numpy as np
import torch
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import FEATURE_NAMES

def inspect_features():
    print("=== INSPECTING FEATURE DISTRIBUTIONS ===")
    
    # 1. Load ASVspoof LA train cache
    la_cache_dir = "dataset/cache/train"
    la_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    
    la_bonafide_feats = []
    la_spoof_feats = []
    la_bonafide_mels = []
    la_spoof_mels = []
    
    with open(la_protocol, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            file_id = parts[1]
            label_str = parts[4]
            path = os.path.join(la_cache_dir, f"{file_id}.npz")
            if os.path.exists(path):
                data = np.load(path)
                if label_str == 'bonafide':
                    if len(la_bonafide_feats) < 100:
                        la_bonafide_feats.append(data['acoustic_features'])
                        la_bonafide_mels.append(data['mel_db'])
                else:
                    if len(la_spoof_feats) < 100:
                        la_spoof_feats.append(data['acoustic_features'])
                        la_spoof_mels.append(data['mel_db'])
            if len(la_bonafide_feats) >= 100 and len(la_spoof_feats) >= 100:
                break
                
    la_bf = np.array(la_bonafide_feats)
    la_sp = np.array(la_spoof_feats)
    
    print(f"ASVspoof LA Bonafide (n={len(la_bf)}): Feat mean={np.mean(la_bf):.3f}, std={np.std(la_bf):.3f}")
    print(f"ASVspoof LA Spoof (n={len(la_sp)}):    Feat mean={np.mean(la_sp):.3f}, std={np.std(la_sp):.3f}")
    
    # 2. Check PA train cache
    pa_cache_dir = "dataset/cache/train_pa"
    pa_protocol = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
    pa_bonafide_feats = []
    pa_spoof_feats = []
    with open(pa_protocol, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            file_id = parts[1]
            label_str = parts[4]
            path = os.path.join(pa_cache_dir, f"{file_id}.npz")
            if os.path.exists(path):
                data = np.load(path)
                if label_str == 'bonafide':
                    if len(pa_bonafide_feats) < 100:
                        pa_bonafide_feats.append(data['acoustic_features'])
                else:
                    if len(pa_spoof_feats) < 100:
                        pa_spoof_feats.append(data['acoustic_features'])
            if len(pa_bonafide_feats) >= 100 and len(pa_spoof_feats) >= 100:
                break
    pa_bf = np.array(pa_bonafide_feats)
    pa_sp = np.array(pa_spoof_feats)
    print(f"ASVspoof PA Bonafide (n={len(pa_bf)}): Feat mean={np.mean(pa_bf):.3f}, std={np.std(pa_bf):.3f}")
    print(f"ASVspoof PA Spoof (n={len(pa_sp)}):    Feat mean={np.mean(pa_sp):.3f}, std={np.std(pa_sp):.3f}")
    
    # 3. Load checkpoint model and check BatchNorm
    ckpt_path = "fusion_model_v4_lapa.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint['model_state_dict']
    running_mean = state['feature_model.bn.running_mean'].numpy()
    running_var = state['feature_model.bn.running_var'].numpy()
    
    print("\n--- BatchNorm Statistics (Trained on combined LA+PA train set) ---")
    print(f"Running mean: min={running_mean.min():.3f}, max={running_mean.max():.3f}")
    print(f"Running var : min={running_var.min():.3f}, max={running_var.max():.3f}")
    
    # 4. Now extract features from external diagnostic subsets
    from shared_utils import preprocess_and_extract
    import csv
    
    with open("audio_dataset_subsets/labels.csv", "r") as f:
        reader = list(csv.DictReader(f))
        
    ext_real_feats = []
    ext_fake_feats = []
    
    for row in reader:
        path = os.path.join("audio_dataset_subsets", row['path'])
        _, feats, _, _ = preprocess_and_extract(path)
        if row['label'] == '0':
            ext_real_feats.append(feats)
        else:
            ext_fake_feats.append(feats)
            
    ext_rf = np.array(ext_real_feats)
    ext_ff = np.array(ext_fake_feats)
    print(f"\nExternal REAL (n={len(ext_rf)}): Feat mean={np.mean(ext_rf):.3f}, std={np.std(ext_rf):.3f}")
    print(f"External FAKE (n={len(ext_ff)}): Feat mean={np.mean(ext_ff):.3f}, std={np.std(ext_ff):.3f}")
    
    # 5. Let's compare feature-by-feature normalized inputs to the MLP
    # Normalized feature: z = (x - running_mean) / sqrt(running_var + eps)
    eps = 1e-5
    z_la_bf = (la_bf - running_mean) / np.sqrt(running_var + eps)
    z_la_sp = (la_sp - running_mean) / np.sqrt(running_var + eps)
    z_ext_rf = (ext_rf - running_mean) / np.sqrt(running_var + eps)
    z_ext_ff = (ext_ff - running_mean) / np.sqrt(running_var + eps)
    
    print(f"\nAfter BatchNorm Normalization:")
    print(f"  LA Bonafide normalized mean: {np.mean(z_la_bf):.3f}, std: {np.std(z_la_bf):.3f}")
    print(f"  LA Spoof normalized mean:    {np.mean(z_la_sp):.3f}, std: {np.std(z_la_sp):.3f}")
    print(f"  Ext REAL normalized mean:    {np.mean(z_ext_rf):.3f}, std: {np.std(z_ext_rf):.3f}")
    print(f"  Ext FAKE normalized mean:    {np.mean(z_ext_ff):.3f}, std: {np.std(z_ext_ff):.3f}")
    
    # Check individual features with highest discrepancy
    print("\n--- Features with highest discrepancy between LA Bonafide and External REAL ---")
    diffs = np.abs(np.mean(z_ext_rf, axis=0) - np.mean(z_la_bf, axis=0))
    top_diff_indices = np.argsort(diffs)[::-1][:15]
    for idx in top_diff_indices:
        print(f"  {FEATURE_NAMES[idx]:<18}: LA_BF={np.mean(z_la_bf[:, idx]):.3f} vs Ext_REAL={np.mean(z_ext_rf[:, idx]):.3f} (diff={diffs[idx]:.3f})")
        
    # Check Mel Spectrogram differences
    la_bf_mels = np.array(la_bonafide_mels)
    la_sp_mels = np.array(la_spoof_mels)
    print(f"\n--- Mel Spectrogram Statistics ---")
    print(f"  LA Bonafide Mel dB: mean={np.mean(la_bf_mels):.3f}, min={np.min(la_bf_mels):.3f}, max={np.max(la_bf_mels):.3f}")
    print(f"  LA Spoof Mel dB:    mean={np.mean(la_sp_mels):.3f}, min={np.min(la_sp_mels):.3f}, max={np.max(la_sp_mels):.3f}")
    
    # External mels
    ext_real_mels = []
    for row in reader[:10]:
        if row['label'] == '0':
            path = os.path.join("audio_dataset_subsets", row['path'])
            mel_db, _, _, _ = preprocess_and_extract(path)
            ext_real_mels.append(mel_db)
    ext_rm = np.array(ext_real_mels)
    print(f"  Ext REAL Mel dB:    mean={np.mean(ext_rm):.3f}, min={np.min(ext_rm):.3f}, max={np.max(ext_rm):.3f}")

if __name__ == "__main__":
    inspect_features()
