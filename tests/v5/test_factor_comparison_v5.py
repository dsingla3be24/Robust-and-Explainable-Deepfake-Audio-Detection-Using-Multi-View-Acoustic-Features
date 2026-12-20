"""
Corrected Factorial Model Comparison & Evaluation Suite:
1. Condition 0: Baseline V4 with its ACTUAL deployed preprocessing (preprocess_and_extract).
2. Condition 1: V4 Multi-Window with independent dev aggregation selection and frozen dev threshold.
3. Condition 2: Candidate V5 with consistent training preprocessing (no-denoise, 4s window features).
4. Condition 3: Candidate V5 Multi-Window with independent dev aggregation selection and frozen dev threshold.

Phase 1: Development calibration and comparison on identical 500-sample dev split (250 LA + 250 PA).
Phase 2: Evaluation on untouched 500-sample held-out evaluation split (250 LA eval + 250 PA eval).
Diagnostic WaveFake (10 clips) evaluated separately under frozen dev thresholds.
Serializes per-file predictions and detailed metrics to results/.
"""
import os
import sys
import time
import json
import torch
import numpy as np
import librosa
import noisereduce as nr
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared_utils import LateFusionModel, preprocess_and_extract
from scripts.multiwindow_utils import slice_audio_into_windows, extract_window_features, aggregate_scores

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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

def extract_v5_features(y, sr=16000):
    """
    Consistent with Candidate V5 training preprocessing:
    - NO spectral noise reduction (nr.reduce_noise)
    - 4.0s padded/truncated window
    - 128 mel bins + 92 acoustic descriptors computed on that 4.0s window
    """
    target_len = 16000 * 4
    if len(y) > target_len:
        y_4s = y[:target_len]
    else:
        y_4s = np.pad(y, (0, target_len - len(y)), 'constant')
    return extract_window_features(y_4s, sr=sr)

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return float(eer), float(thresholds[idx])

def evaluate_metrics_detailed(y_true, y_scores, threshold):
    auc = float(roc_auc_score(y_true, y_scores))
    eer, eer_thresh = compute_eer(y_true, y_scores)
    
    preds = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    
    total_human = tn + fp
    total_spoof = fn + tp
    
    human_recall = (tn / total_human) * 100.0 if total_human > 0 else 0.0
    spoof_recall = (tp / total_spoof) * 100.0 if total_spoof > 0 else 0.0
    fp_rate = (fp / total_human) * 100.0 if total_human > 0 else 0.0
    fn_rate = (fn / total_spoof) * 100.0 if total_spoof > 0 else 0.0
    balanced_acc = (human_recall + spoof_recall) / 2.0
    
    return {
        "auc": round(auc, 4),
        "eer": round(eer * 100.0, 2),
        "eer_threshold": round(eer_thresh, 4),
        "active_threshold": round(threshold, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "human_total": int(total_human),
        "human_recall": round(human_recall, 2),
        "spoof_total": int(total_spoof),
        "spoof_recall": round(spoof_recall, 2),
        "human_false_alarms": int(fp),
        "human_fa_rate": round(fp_rate, 2),
        "missed_fakes": int(fn),
        "missed_fake_rate": round(fn_rate, 2),
        "balanced_acc": round(balanced_acc, 2)
    }

def get_protocol_manifest(split="dev", domain="LA", limit_per_group=125):
    """
    Selects balanced bonafide and spoof items from official ASVspoof protocol.
    split: 'dev' or 'eval'
    """
    proto = os.path.join(BASE_DIR, f"dataset/{domain}/{domain}/ASVspoof2019_{domain}_cm_protocols/ASVspoof2019.{domain}.cm.{split}.trl.txt")
    audio_dir = os.path.join(BASE_DIR, f"dataset/{domain}/{domain}/ASVspoof2019_{domain}_{split}/flac")
    
    bonafide, spoof = [], []
    with open(proto, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            fid, lbl = parts[1], parts[-1]
            apath = os.path.join(audio_dir, f"{fid}.flac")
            if not os.path.exists(apath):
                apath = os.path.join(audio_dir, f"{fid}.wav")
            if os.path.exists(apath):
                if lbl == 'bonafide' and len(bonafide) < limit_per_group:
                    bonafide.append((fid, apath, 0.0, domain))
                elif lbl == 'spoof' and len(spoof) < limit_per_group:
                    spoof.append((fid, apath, 1.0, domain))
            if len(bonafide) >= limit_per_group and len(spoof) >= limit_per_group:
                break
    return bonafide + spoof

def evaluate_diagnostic_wavefake(model_v4, thresh_v4, model_v5, thresh_v5, best_v4_agg, thresh_v4_mw, best_v5_agg, thresh_v5_mw, device='cpu'):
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
    if not os.path.exists(os.path.join(BASE_DIR, "wavefake_test_samples")):
        print("\n[NOTE] WaveFake benchmark samples omitted from repository. Skipping WaveFake diagnostic evaluation.")
        return {
            cname: {"acc": 0, "human_fp": 0, "missed_fakes": 0, "threshold_used": 0.0, "scores": []}
            for cname in ["Cond 0 (V4 Base)", "Cond 1 (V4+MW)", "Cond 2 (V5 Aug)", "Cond 3 (V5+MW)"]
        }

    model_v4.eval()
    model_v5.eval()
    
    wf_results = {"Cond 0 (V4 Base)": [], "Cond 1 (V4+MW)": [], "Cond 2 (V5 Aug)": [], "Cond 3 (V5+MW)": []}
    true_labels = []
    
    for rel_path, lbl in wf_samples:
        fpath = os.path.join(BASE_DIR, "wavefake_test_samples", rel_path)
        if not os.path.exists(fpath):
            continue

        true_labels.append(lbl)
        
        # Cond 0: V4 deployed preprocessing
        mel_v4, feats_v4, _, _ = preprocess_and_extract(fpath)
        t_mel4 = torch.tensor(mel_v4, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        t_feat4 = torch.tensor(feats_v4, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            s_c0 = model_v4(t_mel4, t_feat4).item()
        wf_results["Cond 0 (V4 Base)"].append(s_c0)
        
        # Cond 2: V5 consistent preprocessing
        y_raw, sr = load_audio_file(fpath, sr=16000)
        mel_v5, feats_v5 = extract_v5_features(y_raw, sr=sr)
        t_mel5 = torch.tensor(mel_v5, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        t_feat5 = torch.tensor(feats_v5, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            s_c2 = model_v5(t_mel5, t_feat5).item()
        wf_results["Cond 2 (V5 Aug)"].append(s_c2)
        
        # Multi-window slicing
        # V4 MW uses denoised audio
        y_denoised = nr.reduce_noise(y=y_raw, sr=sr)
        windows_v4 = slice_audio_into_windows(y_denoised, sr=sr, window_sec=4.0, hop_sec=2.0)
        v4_w_scores = []
        with torch.no_grad():
            for w in windows_v4:
                wm, wf = extract_window_features(w, sr=sr)
                tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                v4_w_scores.append(model_v4(tw_m, tw_f).item())
        s_c1 = aggregate_scores(v4_w_scores, method=best_v4_agg)
        wf_results["Cond 1 (V4+MW)"].append(s_c1)
        
        # V5 MW uses raw audio (no nr.reduce_noise)
        windows_v5 = slice_audio_into_windows(y_raw, sr=sr, window_sec=4.0, hop_sec=2.0)
        v5_w_scores = []
        with torch.no_grad():
            for w in windows_v5:
                wm, wf = extract_window_features(w, sr=sr)
                tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                v5_w_scores.append(model_v5(tw_m, tw_f).item())
        s_c3 = aggregate_scores(v5_w_scores, method=best_v5_agg)
        wf_results["Cond 3 (V5+MW)"].append(s_c3)
        
    true_labels = np.array(true_labels)
    summary = {}
    thresh_map = {
        "Cond 0 (V4 Base)": thresh_v4,
        "Cond 1 (V4+MW)": thresh_v4_mw,
        "Cond 2 (V5 Aug)": thresh_v5,
        "Cond 3 (V5+MW)": thresh_v5_mw
    }
    for cname, scores in wf_results.items():
        s_arr = np.array(scores)
        preds = (s_arr >= thresh_map[cname]).astype(int)
        human_fp = int(np.sum((preds == 1) & (true_labels == 0)))
        missed_fakes = int(np.sum((preds == 0) & (true_labels == 1)))
        acc = int(np.sum(preds == true_labels))
        summary[cname] = {
            "acc": acc,
            "human_fp": human_fp,
            "missed_fakes": missed_fakes,
            "threshold_used": round(thresh_map[cname], 4),
            "scores": [round(float(s), 4) for s in scores]
        }
    return summary

def run_evaluation_suite():
    print("=" * 85)
    print("      CORRECTED MODEL COMPARISON & BENCHMARK EVALUATION SUITE")
    print("=" * 85)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Execution Device: {device}")
    
    # 1. Load Baseline V4 Model
    v4_path = os.path.join(BASE_DIR, "fusion_model_v4_lapa.pth")
    model_v4 = LateFusionModel(num_features=92).to(device)
    ckpt_v4 = torch.load(v4_path, map_location=device, weights_only=False)
    model_v4.load_state_dict(ckpt_v4['model_state_dict'])
    model_v4.eval()
    threshold_v4 = float(ckpt_v4['threshold'])
    print(f"Loaded Baseline V4 Checkpoint (Frozen Operating Threshold = {threshold_v4:.4f})")
    
    # 2. Load Candidate V5 Model
    v5_path = os.path.join(BASE_DIR, "models/fusion_model_v5_candidate.pth")
    model_v5 = LateFusionModel(num_features=92).to(device)
    ckpt_v5 = torch.load(v5_path, map_location=device, weights_only=False)
    model_v5.load_state_dict(ckpt_v5['model_state_dict'])
    model_v5.eval()
    threshold_v5_dev = float(ckpt_v5['threshold'])
    print(f"Loaded Candidate V5 Checkpoint (Dev Calibration Threshold = {threshold_v5_dev:.4f})")
    
    # =========================================================================
    # PHASE 1: DEVELOPMENT CALIBRATION & INDEPENDENT AGGREGATION SELECTION
    # =========================================================================
    print("\n" + "=" * 85)
    print("  PHASE 1: DEVELOPMENT COMPARISON (500 recordings: 250 LA dev + 250 PA dev)")
    print("=" * 85)
    
    domains = ["LA", "PA"]
    agg_candidates = ['mean', 'max', 'median', 'top2_mean']
    
    dev_records = []
    
    for dom in domains:
        print(f"Processing Dev Domain [{dom}] (125 bonafide + 125 spoof)...")
        manifest = get_protocol_manifest(split="dev", domain=dom, limit_per_group=125)
        
        for idx, (fid, apath, lbl, domain) in enumerate(manifest):
            # 1. Cond 0: Actual deployed V4 preprocessing
            mel_v4, feats_v4, _, _ = preprocess_and_extract(apath)
            t_mel4 = torch.tensor(mel_v4, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat4 = torch.tensor(feats_v4, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                s_c0 = model_v4(t_mel4, t_feat4).item()
                
            # 2. Cond 2: Candidate V5 consistent training preprocessing (no nr.reduce_noise, 4s window)
            y_raw, sr = load_audio_file(apath, sr=16000)
            mel_v5, feats_v5 = extract_v5_features(y_raw, sr=sr)
            t_mel5 = torch.tensor(mel_v5, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat5 = torch.tensor(feats_v5, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                s_c2 = model_v5(t_mel5, t_feat5).item()
                
            # 3. Multi-Window Extraction for V4 (denoised) and V5 (raw)
            y_denoised = nr.reduce_noise(y=y_raw, sr=sr)
            win_v4 = slice_audio_into_windows(y_denoised, sr=sr, window_sec=4.0, hop_sec=2.0)
            win_v5 = slice_audio_into_windows(y_raw, sr=sr, window_sec=4.0, hop_sec=2.0)
            
            v4_w_scores = []
            with torch.no_grad():
                for w in win_v4:
                    wm, wf = extract_window_features(w, sr=sr)
                    tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                    v4_w_scores.append(model_v4(tw_m, tw_f).item())
                    
            v5_w_scores = []
            with torch.no_grad():
                for w in win_v5:
                    wm, wf = extract_window_features(w, sr=sr)
                    tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                    v5_w_scores.append(model_v5(tw_m, tw_f).item())
                    
            dev_records.append({
                "fid": fid, "domain": domain, "label": lbl,
                "s_c0": s_c0, "s_c2": s_c2,
                "v4_w_scores": v4_w_scores, "v5_w_scores": v5_w_scores
            })
            if (idx + 1) % 50 == 0 or (idx + 1) == len(manifest):
                print(f"  [{dom} dev] {idx + 1}/{len(manifest)} processed...")
            
    dev_labels = np.array([r["label"] for r in dev_records])
    dev_domains = np.array([r["domain"] for r in dev_records])
    
    # Independent Aggregation & Threshold Selection on Dev for V4 Multi-Window
    print("\n--- Independent Dev Aggregation & Threshold Search for Condition 1 (V4 Multi-Window) ---")
    best_v4_agg = 'mean'
    best_v4_eer = float('inf')
    best_v4_thresh = 0.5
    for agg in agg_candidates:
        s_arr = np.array([aggregate_scores(r["v4_w_scores"], method=agg) for r in dev_records])
        eer, ethresh = compute_eer(dev_labels, s_arr)
        auc = roc_auc_score(dev_labels, s_arr)
        print(f"  V4-MW Agg [{agg:<10}]: Dev AUC = {auc:.4f} | Dev EER = {eer*100:.2f}% | Optimal Dev Thresh = {ethresh:.4f}")
        if eer < best_v4_eer:
            best_v4_eer = eer
            best_v4_agg = agg
            best_v4_thresh = ethresh
    print(f"  >>> Selected V4-MW Policy: [{best_v4_agg}] with FROZEN Dev Threshold = {best_v4_thresh:.4f}")
    
    # Independent Aggregation & Threshold Selection on Dev for V5 Multi-Window
    print("\n--- Independent Dev Aggregation & Threshold Search for Condition 3 (V5 Multi-Window) ---")
    best_v5_agg = 'mean'
    best_v5_eer = float('inf')
    best_v5_thresh = 0.5
    for agg in agg_candidates:
        s_arr = np.array([aggregate_scores(r["v5_w_scores"], method=agg) for r in dev_records])
        eer, ethresh = compute_eer(dev_labels, s_arr)
        auc = roc_auc_score(dev_labels, s_arr)
        print(f"  V5-MW Agg [{agg:<10}]: Dev AUC = {auc:.4f} | Dev EER = {eer*100:.2f}% | Optimal Dev Thresh = {ethresh:.4f}")
        if eer < best_v5_eer:
            best_v5_eer = eer
            best_v5_agg = agg
            best_v5_thresh = ethresh
    print(f"  >>> Selected V5-MW Policy: [{best_v5_agg}] with FROZEN Dev Threshold = {best_v5_thresh:.4f}")
    
    # Development Results Summary
    dev_conditions = {
        "Cond 0 (V4 Base)": (np.array([r["s_c0"] for r in dev_records]), threshold_v4),
        "Cond 1 (V4+MW)":   (np.array([aggregate_scores(r["v4_w_scores"], method=best_v4_agg) for r in dev_records]), best_v4_thresh),
        "Cond 2 (V5 Aug)":  (np.array([r["s_c2"] for r in dev_records]), threshold_v5_dev),
        "Cond 3 (V5+MW)":   (np.array([aggregate_scores(r["v5_w_scores"], method=best_v5_agg) for r in dev_records]), best_v5_thresh)
    }
    
    dev_metrics_summary = {}
    for cname, (s_arr, thresh) in dev_conditions.items():
        m_comb = evaluate_metrics_detailed(dev_labels, s_arr, thresh)
        la_m = evaluate_metrics_detailed(dev_labels[dev_domains == "LA"], s_arr[dev_domains == "LA"], thresh)
        pa_m = evaluate_metrics_detailed(dev_labels[dev_domains == "PA"], s_arr[dev_domains == "PA"], thresh)
        dev_metrics_summary[cname] = {"combined": m_comb, "la": la_m, "pa": pa_m}
        
    # Diagnostic WaveFake under frozen thresholds
    wf_summary = evaluate_diagnostic_wavefake(
        model_v4, threshold_v4, model_v5, threshold_v5_dev,
        best_v4_agg, best_v4_thresh, best_v5_agg, best_v5_thresh, device=device
    )
    for cname in dev_metrics_summary:
        dev_metrics_summary[cname]["wavefake"] = wf_summary[cname]
        
    print("\n" + "=" * 90)
    print("             PHASE 1: CORRECTED DEVELOPMENT COMPARISON SUMMARY")
    print("=" * 90)
    headers = f"{'Metric / Condition':<28} | {'Cond 0 (V4 Base)':<14} | {'Cond 1 (V4+MW)':<14} | {'Cond 2 (V5 Aug)':<14} | {'Cond 3 (V5+MW)'}"
    print(headers)
    print("-" * 90)
    print(f"{'Combined Dev AUC':<28} | {dev_metrics_summary['Cond 0 (V4 Base)']['combined']['auc']:<14.4f} | {dev_metrics_summary['Cond 1 (V4+MW)']['combined']['auc']:<14.4f} | {dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['auc']:<14.4f} | {dev_metrics_summary['Cond 3 (V5+MW)']['combined']['auc']:.4f}")
    print(f"{'Combined Dev EER':<28} | {dev_metrics_summary['Cond 0 (V4 Base)']['combined']['eer']:<13.2f}% | {dev_metrics_summary['Cond 1 (V4+MW)']['combined']['eer']:<13.2f}% | {dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['eer']:<13.2f}% | {dev_metrics_summary['Cond 3 (V5+MW)']['combined']['eer']:.2f}%")
    print(f"{'Frozen Operating Thresh':<28} | {threshold_v4:<14.4f} | {best_v4_thresh:<14.4f} | {threshold_v5_dev:<14.4f} | {best_v5_thresh:.4f}")
    print(f"{'Balanced Accuracy':<28} | {dev_metrics_summary['Cond 0 (V4 Base)']['combined']['balanced_acc']:<13.2f}% | {dev_metrics_summary['Cond 1 (V4+MW)']['combined']['balanced_acc']:<13.2f}% | {dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['balanced_acc']:<13.2f}% | {dev_metrics_summary['Cond 3 (V5+MW)']['combined']['balanced_acc']:.2f}%")
    print(f"{'Human False Alarms':<28} | {dev_metrics_summary['Cond 0 (V4 Base)']['combined']['human_false_alarms']:<4d} ({dev_metrics_summary['Cond 0 (V4 Base)']['combined']['human_fa_rate']:>4.1f}%) | {dev_metrics_summary['Cond 1 (V4+MW)']['combined']['human_false_alarms']:<4d} ({dev_metrics_summary['Cond 1 (V4+MW)']['combined']['human_fa_rate']:>4.1f}%) | {dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['human_false_alarms']:<4d} ({dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['human_fa_rate']:>4.1f}%) | {dev_metrics_summary['Cond 3 (V5+MW)']['combined']['human_false_alarms']:<4d} ({dev_metrics_summary['Cond 3 (V5+MW)']['combined']['human_fa_rate']:>4.1f}%)")
    print(f"{'Missed Spoofs':<28} | {dev_metrics_summary['Cond 0 (V4 Base)']['combined']['missed_fakes']:<4d} ({dev_metrics_summary['Cond 0 (V4 Base)']['combined']['missed_fake_rate']:>4.1f}%) | {dev_metrics_summary['Cond 1 (V4+MW)']['combined']['missed_fakes']:<4d} ({dev_metrics_summary['Cond 1 (V4+MW)']['combined']['missed_fake_rate']:>4.1f}%) | {dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['missed_fakes']:<4d} ({dev_metrics_summary['Cond 2 (V5 Aug)']['combined']['missed_fake_rate']:>4.1f}%) | {dev_metrics_summary['Cond 3 (V5+MW)']['combined']['missed_fakes']:<4d} ({dev_metrics_summary['Cond 3 (V5+MW)']['combined']['missed_fake_rate']:>4.1f}%)")
    print(f"{'WaveFake Acc (/10)':<28} | {wf_summary['Cond 0 (V4 Base)']['acc']:<14d}/10 | {wf_summary['Cond 1 (V4+MW)']['acc']:<14d}/10 | {wf_summary['Cond 2 (V5 Aug)']['acc']:<14d}/10 | {wf_summary['Cond 3 (V5+MW)']['acc']}/10")
    print("=" * 90)

    # Save dev predictions
    dev_preds = {
        r["fid"]: {
            "domain": r["domain"], "true_label": int(r["label"]),
            "cond0_v4_base": round(r["s_c0"], 4),
            "cond1_v4_mw": round(float(aggregate_scores(r["v4_w_scores"], method=best_v4_agg)), 4),
            "cond2_v5_aug": round(r["s_c2"], 4),
            "cond3_v5_mw": round(float(aggregate_scores(r["v5_w_scores"], method=best_v5_agg)), 4)
        }
        for r in dev_records
    }
    with open(os.path.join(BASE_DIR, "results/dev_comparison_predictions.json"), "w") as f:
        json.dump(dev_preds, f, indent=2)

    # =========================================================================
    # PHASE 2: EVALUATION ON UNTOUCHED HELD-OUT DATASETS
    # =========================================================================
    print("\n" + "=" * 85)
    print("  PHASE 2: UNTOUCHED HELD-OUT EVALUATION (500 recordings: 250 LA eval + 250 PA eval)")
    print("=" * 85)
    
    eval_records = []
    for dom in domains:
        print(f"Processing Held-Out Eval Domain [{dom}] (125 bonafide + 125 spoof)...")
        manifest = get_protocol_manifest(split="eval", domain=dom, limit_per_group=125)
        
        for idx, (fid, apath, lbl, domain) in enumerate(manifest):
            # Cond 0: V4 actual deployed preprocessing
            mel_v4, feats_v4, _, _ = preprocess_and_extract(apath)
            t_mel4 = torch.tensor(mel_v4, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat4 = torch.tensor(feats_v4, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                s_c0 = model_v4(t_mel4, t_feat4).item()
                
            # Cond 2: V5 consistent training preprocessing
            y_raw, sr = load_audio_file(apath, sr=16000)
            mel_v5, feats_v5 = extract_v5_features(y_raw, sr=sr)
            t_mel5 = torch.tensor(mel_v5, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat5 = torch.tensor(feats_v5, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                s_c2 = model_v5(t_mel5, t_feat5).item()
                
            # Cond 1: V4 Multi-Window using best dev aggregation
            y_denoised = nr.reduce_noise(y=y_raw, sr=sr)
            win_v4 = slice_audio_into_windows(y_denoised, sr=sr, window_sec=4.0, hop_sec=2.0)
            v4_w_scores = []
            with torch.no_grad():
                for w in win_v4:
                    wm, wf = extract_window_features(w, sr=sr)
                    tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                    v4_w_scores.append(model_v4(tw_m, tw_f).item())
            s_c1 = aggregate_scores(v4_w_scores, method=best_v4_agg)
            
            # Cond 3: V5 Multi-Window using best dev aggregation
            win_v5 = slice_audio_into_windows(y_raw, sr=sr, window_sec=4.0, hop_sec=2.0)
            v5_w_scores = []
            with torch.no_grad():
                for w in win_v5:
                    wm, wf = extract_window_features(w, sr=sr)
                    tw_m = torch.tensor(wm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    tw_f = torch.tensor(wf, dtype=torch.float32).unsqueeze(0).to(device)
                    v5_w_scores.append(model_v5(tw_m, tw_f).item())
            s_c3 = aggregate_scores(v5_w_scores, method=best_v5_agg)
            
            eval_records.append({
                "fid": fid, "domain": domain, "label": lbl,
                "s_c0": s_c0, "s_c1": s_c1, "s_c2": s_c2, "s_c3": s_c3
            })
            if (idx + 1) % 50 == 0 or (idx + 1) == len(manifest):
                print(f"  [{dom} eval] {idx + 1}/{len(manifest)} processed...")
            
    eval_labels = np.array([r["label"] for r in eval_records])
    eval_domains = np.array([r["domain"] for r in eval_records])
    
    # Evaluate under FROZEN Dev-Selected Thresholds
    eval_conditions = {
        "Cond 0 (V4 Base)": (np.array([r["s_c0"] for r in eval_records]), threshold_v4),
        "Cond 1 (V4+MW)":   (np.array([r["s_c1"] for r in eval_records]), best_v4_thresh),
        "Cond 2 (V5 Aug)":  (np.array([r["s_c2"] for r in eval_records]), threshold_v5_dev),
        "Cond 3 (V5+MW)":   (np.array([r["s_c3"] for r in eval_records]), best_v5_thresh)
    }
    
    eval_metrics_summary = {}
    for cname, (s_arr, thresh) in eval_conditions.items():
        m_comb = evaluate_metrics_detailed(eval_labels, s_arr, thresh)
        la_m = evaluate_metrics_detailed(eval_labels[eval_domains == "LA"], s_arr[eval_domains == "LA"], thresh)
        pa_m = evaluate_metrics_detailed(eval_labels[eval_domains == "PA"], s_arr[eval_domains == "PA"], thresh)
        eval_metrics_summary[cname] = {"combined": m_comb, "la": la_m, "pa": pa_m}
        
    print("\n" + "=" * 90)
    print("         PHASE 2: HELD-OUT EVALUATION SUMMARY (FROZEN THRESHOLDS)")
    print("=" * 90)
    headers = f"{'Metric / Condition':<28} | {'Cond 0 (V4 Base)':<14} | {'Cond 1 (V4+MW)':<14} | {'Cond 2 (V5 Aug)':<14} | {'Cond 3 (V5+MW)'}"
    print(headers)
    print("-" * 90)
    print(f"{'Combined Eval AUC':<28} | {eval_metrics_summary['Cond 0 (V4 Base)']['combined']['auc']:<14.4f} | {eval_metrics_summary['Cond 1 (V4+MW)']['combined']['auc']:<14.4f} | {eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['auc']:<14.4f} | {eval_metrics_summary['Cond 3 (V5+MW)']['combined']['auc']:.4f}")
    print(f"{'Combined Eval EER':<28} | {eval_metrics_summary['Cond 0 (V4 Base)']['combined']['eer']:<13.2f}% | {eval_metrics_summary['Cond 1 (V4+MW)']['combined']['eer']:<13.2f}% | {eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['eer']:<13.2f}% | {eval_metrics_summary['Cond 3 (V5+MW)']['combined']['eer']:.2f}%")
    print(f"{'Frozen Operating Thresh':<28} | {threshold_v4:<14.4f} | {best_v4_thresh:<14.4f} | {threshold_v5_dev:<14.4f} | {best_v5_thresh:.4f}")
    print(f"{'Balanced Accuracy':<28} | {eval_metrics_summary['Cond 0 (V4 Base)']['combined']['balanced_acc']:<13.2f}% | {eval_metrics_summary['Cond 1 (V4+MW)']['combined']['balanced_acc']:<13.2f}% | {eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['balanced_acc']:<13.2f}% | {eval_metrics_summary['Cond 3 (V5+MW)']['combined']['balanced_acc']:.2f}%")
    print(f"{'Human False Alarms':<28} | {eval_metrics_summary['Cond 0 (V4 Base)']['combined']['human_false_alarms']:<4d} ({eval_metrics_summary['Cond 0 (V4 Base)']['combined']['human_fa_rate']:>4.1f}%) | {eval_metrics_summary['Cond 1 (V4+MW)']['combined']['human_false_alarms']:<4d} ({eval_metrics_summary['Cond 1 (V4+MW)']['combined']['human_fa_rate']:>4.1f}%) | {eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['human_false_alarms']:<4d} ({eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['human_fa_rate']:>4.1f}%) | {eval_metrics_summary['Cond 3 (V5+MW)']['combined']['human_false_alarms']:<4d} ({eval_metrics_summary['Cond 3 (V5+MW)']['combined']['human_fa_rate']:>4.1f}%)")
    print(f"{'Missed Spoofs':<28} | {eval_metrics_summary['Cond 0 (V4 Base)']['combined']['missed_fakes']:<4d} ({eval_metrics_summary['Cond 0 (V4 Base)']['combined']['missed_fake_rate']:>4.1f}%) | {eval_metrics_summary['Cond 1 (V4+MW)']['combined']['missed_fakes']:<4d} ({eval_metrics_summary['Cond 1 (V4+MW)']['combined']['missed_fake_rate']:>4.1f}%) | {eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['missed_fakes']:<4d} ({eval_metrics_summary['Cond 2 (V5 Aug)']['combined']['missed_fake_rate']:>4.1f}%) | {eval_metrics_summary['Cond 3 (V5+MW)']['combined']['missed_fakes']:<4d} ({eval_metrics_summary['Cond 3 (V5+MW)']['combined']['missed_fake_rate']:>4.1f}%)")
    print("=" * 90)
    
    # Save eval predictions
    eval_preds = {
        r["fid"]: {
            "domain": r["domain"], "true_label": int(r["label"]),
            "cond0_v4_base": round(r["s_c0"], 4),
            "cond1_v4_mw": round(r["s_c1"], 4),
            "cond2_v5_aug": round(r["s_c2"], 4),
            "cond3_v5_mw": round(r["s_c3"], 4)
        }
        for r in eval_records
    }
    with open(os.path.join(BASE_DIR, "results/eval_heldout_predictions.json"), "w") as f:
        json.dump(eval_preds, f, indent=2)
        
    full_output = {
        "dev_calibration": {
            "selected_v4_mw_aggregation": best_v4_agg,
            "frozen_v4_mw_threshold": best_v4_thresh,
            "selected_v5_mw_aggregation": best_v5_agg,
            "frozen_v5_mw_threshold": best_v5_thresh,
            "metrics": dev_metrics_summary
        },
        "heldout_evaluation": {
            "metrics": eval_metrics_summary
        }
    }
    with open(os.path.join(BASE_DIR, "results/corrected_evaluation_summary.json"), "w") as f:
        json.dump(full_output, f, indent=2)
    print("\nSaved all evaluation summaries and prediction manifests to results/.")

if __name__ == "__main__":
    run_evaluation_suite()
