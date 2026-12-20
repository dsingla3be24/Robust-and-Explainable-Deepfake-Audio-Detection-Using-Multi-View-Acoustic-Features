import os
import sys
import csv
import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract
from src.detector_v5 import DeepfakeAudioDetectorV5

def evaluate_subsets():
    csv_path = "audio_dataset_subsets/labels.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        sys.exit(1)

    print("=" * 80)
    print("EVALUATING ALL SAMPLES IN audio_dataset_subsets/")
    print("=" * 80)

    # 1. Load Ground Truth Labels
    samples = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_path = os.path.join("audio_dataset_subsets", row["path"])
            if os.path.exists(full_path):
                samples.append({
                    "dataset": row["dataset"],
                    "rel_path": row["path"],
                    "full_path": full_path,
                    "label": int(row["label"]) # 0 = REAL, 1 = FAKE
                })

    print(f"Found {len(samples)} valid audio files in audio_dataset_subsets/.")
    n_human = sum(1 for s in samples if s["label"] == 0)
    n_spoof = sum(1 for s in samples if s["label"] == 1)
    print(f"Composition: {n_human} Genuine Human Voice (REAL) | {n_spoof} Deepfake/Synthetic Audio (FAKE)")

    # 2. Load Models
    print("\nLoading Baseline V4 (Dual Fusion CNN + Acoustic MLP)...")
    v4_ckpt = "fusion_model_v4_lapa.pth"
    v4_model = LateFusionModel(num_features=92)
    v4_data = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
    v4_model.load_state_dict(v4_data["model_state_dict"])
    v4_model.eval()
    v4_tau = 0.7659

    print("Loading Candidate V5 (Pretrained Wav2Vec2 Foundation Model)...")
    detector_v5 = DeepfakeAudioDetectorV5(default_variant="v5_balanced", device="cpu")

    # 3. Evaluate each sample
    results = []
    print(f"\nProcessing {len(samples)} audio clips...")

    for idx, s in enumerate(samples):
        p = s["full_path"]
        y_true = s["label"]
        
        # V4 Prediction
        try:
            mel_db, acoustic_features, _, _ = preprocess_and_extract(p)
            tm = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            ta = torch.tensor(acoustic_features, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                v4_score = float(v4_model(tm, ta).item())
            v4_pred = int(v4_score >= v4_tau)
        except Exception as e:
            v4_score = 0.5
            v4_pred = 0

        # V5 Balanced & Original Predictions
        try:
            v5_bal = detector_v5.predict(p, variant="v5_balanced")
            v5_bal_score = v5_bal["uncalibrated_probability"]
            v5_bal_pred = int(v5_bal_score >= v5_bal["calibrated_threshold"])
            
            v5_orig = detector_v5.predict(p, variant="v5_orig")
            v5_orig_score = v5_orig["uncalibrated_probability"]
            v5_orig_pred = int(v5_orig_score >= v5_orig["calibrated_threshold"])
        except Exception as e:
            v5_bal_score, v5_bal_pred = 0.5, 0
            v5_orig_score, v5_orig_pred = 0.5, 0

        results.append({
            "dataset": s["dataset"],
            "path": s["rel_path"],
            "true_label": y_true,
            "v4_score": v4_score,
            "v4_pred": v4_pred,
            "v5_bal_score": v5_bal_score,
            "v5_bal_pred": v5_bal_pred,
            "v5_orig_score": v5_orig_score,
            "v5_orig_pred": v5_orig_pred
        })

    # 4. Metric Calculations
    def calc_metrics(y_true, y_pred, y_scores):
        acc = accuracy_score(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        hr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fa = fp / (tn + fp) if (tn + fp) > 0 else 0.0
        bacc = (hr + sr) / 2.0
        try:
            auc = roc_auc_score(y_true, y_scores)
        except Exception:
            auc = 0.5
        return {
            "accuracy": acc * 100.0,
            "balanced_accuracy": bacc * 100.0,
            "human_recall": hr * 100.0,
            "spoof_recall": sr * 100.0,
            "false_alarm_rate": fa * 100.0,
            "auc": auc,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        }

    y_t = np.array([r["true_label"] for r in results])
    v4_p = np.array([r["v4_pred"] for r in results])
    v4_s = np.array([r["v4_score"] for r in results])
    
    v5b_p = np.array([r["v5_bal_pred"] for r in results])
    v5b_s = np.array([r["v5_bal_score"] for r in results])
    
    v5o_p = np.array([r["v5_orig_pred"] for r in results])
    v5o_s = np.array([r["v5_orig_score"] for r in results])

    m_v4 = calc_metrics(y_t, v4_p, v4_s)
    m_v5b = calc_metrics(y_t, v5b_p, v5b_s)
    m_v5o = calc_metrics(y_t, v5o_p, v5o_s)

    # Print Summary Table
    print("\n" + "=" * 80)
    print("OVERALL TEST RESULTS ON audio_dataset_subsets/ (120 Audio Clips)")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Baseline V4':<15} | {'Wav2Vec2 Orig':<15} | {'Wav2Vec2 Balanced (Rec)':<22}")
    print("-" * 82)
    print(f"{'Overall Accuracy':<25} | {m_v4['accuracy']:<14.2f}% | {m_v5o['accuracy']:<14.2f}% | {m_v5b['accuracy']:<21.2f}%")
    print(f"{'Balanced Accuracy':<25} | {m_v4['balanced_accuracy']:<14.2f}% | {m_v5o['balanced_accuracy']:<14.2f}% | {m_v5b['balanced_accuracy']:<21.2f}%")
    print(f"{'Human Recall (Real voices)':<25} | {m_v4['human_recall']:<14.2f}% | {m_v5o['human_recall']:<14.2f}% | {m_v5b['human_recall']:<21.2f}%")
    print(f"{'Spoof Recall (Deepfakes)':<25} | {m_v4['spoof_recall']:<14.2f}% | {m_v5o['spoof_recall']:<14.2f}% | {m_v5b['spoof_recall']:<21.2f}%")
    print(f"{'False Alarm Rate':<25} | {m_v4['false_alarm_rate']:<14.2f}% | {m_v5o['false_alarm_rate']:<14.2f}% | {m_v5b['false_alarm_rate']:<21.2f}%")
    print(f"{'ROC AUC':<25} | {m_v4['auc']:<14.4f}  | {m_v5o['auc']:<14.4f}  | {m_v5b['auc']:<21.4f}")
    print(f"{'Confusion (TN / FP / FN / TP)':<25} | {m_v4['tn']}/{m_v4['fp']}/{m_v4['fn']}/{m_v4['tp']:<9} | {m_v5o['tn']}/{m_v5o['fp']}/{m_v5o['fn']}/{m_v5o['tp']:<9} | {m_v5b['tn']}/{m_v5b['fp']}/{m_v5b['fn']}/{m_v5b['tp']}")
    print("=" * 80)

    # Per-Dataset Breakdown
    datasets = sorted(list(set(r["dataset"] for r in results)))
    print("\nPER-DATASET BREAKDOWN:")
    for ds in datasets:
        ds_res = [r for r in results if r["dataset"] == ds]
        ds_yt = np.array([r["true_label"] for r in ds_res])
        ds_v4p = np.array([r["v4_pred"] for r in ds_res])
        ds_v4s = np.array([r["v4_score"] for r in ds_res])
        ds_v5bp = np.array([r["v5_bal_pred"] for r in ds_res])
        ds_v5bs = np.array([r["v5_bal_score"] for r in ds_res])
        
        dm_v4 = calc_metrics(ds_yt, ds_v4p, ds_v4s)
        dm_v5b = calc_metrics(ds_yt, ds_v5bp, ds_v5bs)
        
        n_real = sum(1 for y in ds_yt if y == 0)
        n_fake = sum(1 for y in ds_yt if y == 1)
        print(f"\n[{ds}] (Total: {len(ds_res)} clips: {n_real} Real, {n_fake} Fake)")
        print(f"  • Baseline V4:         Accuracy: {dm_v4['accuracy']:.1f}%, Human Recall: {dm_v4['human_recall']:.1f}%, Spoof Recall: {dm_v4['spoof_recall']:.1f}%, False Alarms: {dm_v4['false_alarm_rate']:.1f}%")
        print(f"  • Wav2Vec2 Balanced:   Accuracy: {dm_v5b['accuracy']:.1f}%, Human Recall: {dm_v5b['human_recall']:.1f}%, Spoof Recall: {dm_v5b['spoof_recall']:.1f}%, False Alarms: {dm_v5b['false_alarm_rate']:.1f}%")

    # Save detailed evaluation to results/
    out_path = "results/audio_dataset_subsets_evaluation.json"
    summary = {
        "dataset_path": "audio_dataset_subsets",
        "sample_count": len(samples),
        "metrics": {
            "v4_baseline": m_v4,
            "v5_original": m_v5o,
            "v5_balanced": m_v5b
        },
        "per_sample_predictions": results
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved detailed evaluation output to {out_path}")

if __name__ == "__main__":
    evaluate_subsets()
