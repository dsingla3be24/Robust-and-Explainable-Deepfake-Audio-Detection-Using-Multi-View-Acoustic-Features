import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import librosa
import subprocess
import tempfile
import noisereduce as nr
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import VoiceFeatureModel, preprocess_and_extract
from scripts.lfcc_extractor import extract_lfcc

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return eer, thresholds[idx]

def load_audio_robust(audio_path, sr=16000):
    try:
        y, s = librosa.load(audio_path, sr=sr)
        return y, s
    except Exception:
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

def extract_lfcc_from_audio(audio_path, custom_12):
    y, sr = load_audio_robust(audio_path, sr=16000)
    y = nr.reduce_noise(y=y, sr=sr)
    lfccs = extract_lfcc(y, sr=sr, n_fft=1024, hop_length=256, win_length=512, n_lfcc=40, n_filters=40)
    lfcc_means = np.mean(lfccs, axis=1)
    lfcc_stds = np.std(lfccs, axis=1)
    return np.concatenate([custom_12, lfcc_means, lfcc_stds])

def prepare_data(partition='train', n_per_group=300):
    """
    Prepares matched MFCC and LFCC feature tensors from balanced LA and PA files.
    """
    print(f"\n--- Loading and Extracting {partition.upper()} data ({n_per_group} per group) ---")
    if partition == 'train':
        la_proto = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
        la_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
        la_cache_dir = "dataset/cache/train"
        
        pa_proto = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
        pa_audio_dir = "dataset/PA/PA/ASVspoof2019_PA_train/flac"
        pa_cache_dir = "dataset/cache/train_pa"
    else:
        la_proto = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
        la_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_dev/flac"
        la_cache_dir = "dataset/cache/dev"
        
        pa_proto = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
        pa_audio_dir = "dataset/PA/PA/ASVspoof2019_PA_dev/flac"
        pa_cache_dir = "dataset/cache/dev_pa"
        
    def select_files(proto, cache_dir, audio_dir, limit):
        bonafide_files, spoof_files = [], []
        with open(proto, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                fid, lbl = parts[1], parts[-1]
                cpath = os.path.join(cache_dir, f"{fid}.npz")
                apath = os.path.join(audio_dir, f"{fid}.flac")
                if os.path.exists(cpath) and os.path.exists(apath):
                    if lbl == 'bonafide' and len(bonafide_files) < limit:
                        bonafide_files.append((fid, apath, cpath, 0.0))
                    elif lbl == 'spoof' and len(spoof_files) < limit:
                        spoof_files.append((fid, apath, cpath, 1.0))
                if len(bonafide_files) >= limit and len(spoof_files) >= limit:
                    break
        return bonafide_files + spoof_files

    selected_la = select_files(la_proto, la_cache_dir, la_audio_dir, n_per_group)
    selected_pa = select_files(pa_proto, pa_cache_dir, pa_audio_dir, n_per_group)
    all_selected = [(item, 'LA') for item in selected_la] + [(item, 'PA') for item in selected_pa]
    
    total = len(all_selected)
    print(f"Total files selected: {total} (LA: {len(selected_la)}, PA: {len(selected_pa)})")
    
    mfcc_list = []
    lfcc_list = []
    label_list = []
    domain_list = []
    
    for (fid, apath, cpath, lbl), domain in all_selected:
        try:
            cdata = np.load(cpath)
            mfcc_vec = cdata['acoustic_features']
            custom_12 = mfcc_vec[:12]
            
            lfcc_vec = extract_lfcc_from_audio(apath, custom_12)
            
            mfcc_list.append(mfcc_vec)
            lfcc_list.append(lfcc_vec)
            label_list.append([lbl])
            domain_list.append(domain)
        except Exception as e:
            continue
            
    print(f"Successfully processed {len(mfcc_list)} / {total} samples.")
    return (
        np.array(mfcc_list, dtype=np.float32),
        np.array(lfcc_list, dtype=np.float32),
        np.array(label_list, dtype=np.float32),
        np.array(domain_list)
    )

def train_feature_model(X_train, y_train, X_val, y_val, name="MFCC", epochs=15):
    print(f"\n==========================================")
    print(f"  Training Feature Model with {name}  ")
    print(f"==========================================")
    device = torch.device('cpu')
    model = VoiceFeatureModel(input_dim=92).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for b_x, b_y in loader:
            optimizer.zero_grad()
            logits = model(b_x)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_x)
        avg_loss = total_loss / len(dataset)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.4f}")
            
    # Evaluation on validation set
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val)).squeeze().numpy()
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        
    return model, val_probs

def evaluate_metrics(y_true, y_probs, domain_mask=None):
    if domain_mask is not None:
        y_true = y_true[domain_mask]
        y_probs = y_probs[domain_mask]
    auc = roc_auc_score(y_true, y_probs)
    eer, thresh = compute_eer(y_true, y_probs)
    preds = (y_probs >= thresh).astype(float)
    acc = np.mean(preds == y_true) * 100.0
    return auc, eer * 100.0, thresh, acc

def test_wavefake(model_mfcc, model_lfcc):
    print("\n--- Evaluating WaveFake 10-Sample Benchmark ---")
    wf_samples = [
        ('REAL/LJ001-0001.flac', 0.0),
        ('REAL/LJ001-0002.flac', 0.0),
        ('REAL/LJ001-0003.flac', 0.0),
        ('REAL/LJ001-0004.flac', 0.0),
        ('REAL/LJ001-0005.flac', 0.0),
        ('FAKE/LJ001-0001_gen.flac', 1.0),
        ('FAKE/LJ001-0002_gen.flac', 1.0),
        ('FAKE/LJ001-0003_gen.flac', 1.0),
        ('FAKE/LJ001-0004_gen.flac', 1.0),
        ('FAKE/LJ001-0005_gen.flac', 1.0)
    ]
    
    mfcc_corr, lfcc_corr = 0, 0
    print(f"{'Sample':<25} | {'Label':<4} | {'MFCC Prob':<10} | {'LFCC Prob':<10} | {'MFCC Result':<10} | {'LFCC Result'}")
    print("-" * 80)
    
    for rel_path, true_lbl in wf_samples:
        full_path = f"wavefake_test_samples/{rel_path}"
        mel_db, mfcc_vec, y, sr = preprocess_and_extract(full_path)
        custom_12 = mfcc_vec[:12]
        lfcc_vec = extract_lfcc_from_audio(full_path, custom_12)
        
        with torch.no_grad():
            m_prob = torch.sigmoid(model_mfcc(torch.tensor(mfcc_vec, dtype=torch.float32).unsqueeze(0))).item()
            l_prob = torch.sigmoid(model_lfcc(torch.tensor(lfcc_vec, dtype=torch.float32).unsqueeze(0))).item()
            
        m_pred = 1.0 if m_prob >= 0.5 else 0.0
        l_pred = 1.0 if l_prob >= 0.5 else 0.0
        
        if m_pred == true_lbl: mfcc_corr += 1
        if l_pred == true_lbl: lfcc_corr += 1
        
        lbl_str = 'FAKE' if true_lbl == 1.0 else 'REAL'
        m_res = 'CORRECT' if m_pred == true_lbl else 'WRONG'
        l_res = 'CORRECT' if l_pred == true_lbl else 'WRONG'
        print(f"{rel_path:<25} | {lbl_str:<4} | {m_prob*100:>8.1f}% | {l_prob*100:>8.1f}% | {m_res:<10} | {l_res}")
        
    print(f"\nWaveFake Accuracy (Threshold 0.50):")
    print(f"  MFCC Model: {mfcc_corr}/10 ({mfcc_corr*10}%)")
    print(f"  LFCC Model: {lfcc_corr}/10 ({lfcc_corr*10}%)")
    return mfcc_corr, lfcc_corr

def run_experiment():
    print("==========================================================")
    print("  EXPERIMENT: MFCC vs LFCC ON BALANCED LA+PA DATASET  ")
    print("==========================================================")
    start_time = time.time()
    
    # 1. Prepare balanced training and validation sets
    X_train_mfcc, X_train_lfcc, y_train, train_domains = prepare_data('train', n_per_group=250) # 1000 total (500 LA, 500 PA)
    X_val_mfcc, X_val_lfcc, y_val, val_domains = prepare_data('dev', n_per_group=125)       # 500 total (250 LA, 250 PA)
    
    # 2. Train MFCC model
    model_mfcc, val_probs_mfcc = train_feature_model(X_train_mfcc, y_train, X_val_mfcc, y_val, name="MFCC", epochs=15)
    
    # 3. Train LFCC model
    model_lfcc, val_probs_lfcc = train_feature_model(X_train_lfcc, y_train, X_val_lfcc, y_val, name="LFCC", epochs=15)
    
    # 4. Evaluate metrics
    la_mask = (val_domains == 'LA')
    pa_mask = (val_domains == 'PA')
    y_val_flat = y_val.flatten()
    
    # MFCC metrics
    auc_mfcc_all, eer_mfcc_all, thresh_mfcc_all, acc_mfcc_all = evaluate_metrics(y_val_flat, val_probs_mfcc)
    auc_mfcc_la, eer_mfcc_la, _, acc_mfcc_la = evaluate_metrics(y_val_flat, val_probs_mfcc, la_mask)
    auc_mfcc_pa, eer_mfcc_pa, _, acc_mfcc_pa = evaluate_metrics(y_val_flat, val_probs_mfcc, pa_mask)
    
    # LFCC metrics
    auc_lfcc_all, eer_lfcc_all, thresh_lfcc_all, acc_lfcc_all = evaluate_metrics(y_val_flat, val_probs_lfcc)
    auc_lfcc_la, eer_lfcc_la, _, acc_lfcc_la = evaluate_metrics(y_val_flat, val_probs_lfcc, la_mask)
    auc_lfcc_pa, eer_lfcc_pa, _, acc_lfcc_pa = evaluate_metrics(y_val_flat, val_probs_lfcc, pa_mask)
    
    # 5. External WaveFake benchmark
    wf_mfcc, wf_lfcc = test_wavefake(model_mfcc, model_lfcc)
    
    total_time = time.time() - start_time
    
    # 6. Final Comparative Report Table
    print("\n" + "=" * 65)
    print("       FINAL COMPARATIVE RESULTS: MFCC vs LFCC")
    print("=" * 65)
    print(f"{'Metric':<30} | {'MFCC (Current)':<15} | {'LFCC (Experiment)'}")
    print("-" * 65)
    print(f"{'LA Dev AUC':<30} | {auc_mfcc_la:<15.4f} | {auc_lfcc_la:.4f}")
    print(f"{'LA Dev EER':<30} | {eer_mfcc_la:<14.2f}% | {eer_lfcc_la:.2f}%")
    print(f"{'PA Dev AUC':<30} | {auc_mfcc_pa:<15.4f} | {auc_lfcc_pa:.4f}")
    print(f"{'PA Dev EER':<30} | {eer_mfcc_pa:<14.2f}% | {eer_lfcc_pa:.2f}%")
    print(f"{'Combined LA+PA AUC':<30} | {auc_mfcc_all:<15.4f} | {auc_lfcc_all:.4f}")
    print(f"{'Combined LA+PA EER':<30} | {eer_mfcc_all:<14.2f}% | {eer_lfcc_all:.2f}%")
    print(f"{'Combined Accuracy':<30} | {acc_mfcc_all:<14.2f}% | {acc_lfcc_all:.2f}%")
    print(f"{'WaveFake Accuracy (10 clips)':<30} | {wf_mfcc:<14d}/10 | {wf_lfcc}/10")
    print(f"{'Experiment Duration':<30} | {total_time:<14.1f}s | {total_time:.1f}s")
    print("=" * 65)

    results = {
        "mfcc": {"la_auc": auc_mfcc_la, "la_eer": eer_mfcc_la, "pa_auc": auc_mfcc_pa, "pa_eer": eer_mfcc_pa, "combined_auc": auc_mfcc_all, "combined_eer": eer_mfcc_all, "acc": acc_mfcc_all, "wavefake": wf_mfcc},
        "lfcc": {"la_auc": auc_lfcc_la, "la_eer": eer_lfcc_la, "pa_auc": auc_lfcc_pa, "pa_eer": eer_lfcc_pa, "combined_auc": auc_lfcc_all, "combined_eer": eer_lfcc_all, "acc": acc_lfcc_all, "wavefake": wf_lfcc}
    }
    os.makedirs("results", exist_ok=True)
    with open("results/mfcc_vs_lfcc_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    run_experiment()
