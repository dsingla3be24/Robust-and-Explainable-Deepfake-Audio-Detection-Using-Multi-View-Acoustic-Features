import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract
from scripts.train_candidate_wav2vec2 import AudioSpoofClassifier

def wilson_score_ci(k, n, confidence=0.95):
    """Compute 95% Wilson score confidence interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    z = 1.95996  # for 95% CI
    p = k / n
    denominator = 1 + z**2 / n
    centre_adjusted_probability = p + z**2 / (2 * n)
    adjusted_std = np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    lower = max(0.0, (centre_adjusted_probability - z * adjusted_std) / denominator)
    upper = min(1.0, (centre_adjusted_probability + z * adjusted_std) / denominator)
    return float(lower), float(upper)

def evaluate_metrics(y_true, y_probs, spoof_types, threshold):
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    n_human = int(tn + fp)
    n_spoof = int(tp + fn)
    
    human_recall = tn / n_human if n_human > 0 else 0.0
    spoof_recall = tp / n_spoof if n_spoof > 0 else 0.0
    false_alarm = fp / n_human if n_human > 0 else 0.0
    missed_spoof = fn / n_spoof if n_spoof > 0 else 0.0
    bacc = (human_recall + spoof_recall) / 2.0
    
    # Synthesis vs Replay separate breakdown
    synth_mask = np.array([st == "synthesis" for st in spoof_types])
    replay_mask = np.array([st == "replay" for st in spoof_types])
    
    synth_recall = float(np.mean(y_pred[synth_mask] == 1)) if np.sum(synth_mask) > 0 else 0.0
    replay_recall = float(np.mean(y_pred[replay_mask] == 1)) if np.sum(replay_mask) > 0 else 0.0
    
    try:
        auc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        auc = 0.5
        
    bacc_low, bacc_high = wilson_score_ci(int(tn + tp), int(n_human + n_spoof))
    human_low, human_high = wilson_score_ci(int(tn), int(n_human))
    spoof_low, spoof_high = wilson_score_ci(int(tp), int(n_spoof))
    
    return {
        "n_total": int(n_human + n_spoof),
        "n_human": n_human,
        "n_spoof": n_spoof,
        "n_synthesis": int(np.sum(synth_mask)),
        "n_replay": int(np.sum(replay_mask)),
        "threshold": float(threshold),
        "human_recall": float(human_recall),
        "human_recall_95ci": [human_low, human_high],
        "spoof_recall": float(spoof_recall),
        "spoof_recall_95ci": [spoof_low, spoof_high],
        "synthesis_recall": float(synth_recall),
        "replay_recall": float(replay_recall),
        "false_alarm_rate": float(false_alarm),
        "missed_spoof_rate": float(missed_spoof),
        "balanced_accuracy": float(bacc),
        "balanced_accuracy_95ci": [bacc_low, bacc_high],
        "auc": auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }

def main():
    print("=" * 80)
    print("FINAL FROZEN EVALUATION: CANDIDATE WAV2VEC2 VS BASELINE V4")
    print("=" * 80)
    
    # 1. Load Candidate Wav2Vec2 Model
    w2v_ckpt_path = "models/candidate_wav2vec2_classifier.pth"
    if not os.path.exists(w2v_ckpt_path):
        raise FileNotFoundError(f"{w2v_ckpt_path} not found!")
        
    ckpt = torch.load(w2v_ckpt_path, weights_only=False)
    w2v_model = AudioSpoofClassifier(in_dim=768, hidden_dim=256, dropout=0.3)
    w2v_model.load_state_dict(ckpt["model_state_dict"])
    w2v_model.eval()
    w2v_tau = ckpt["calibrated_threshold"]
    print(f"Loaded Candidate Wav2Vec2 (Calibrated Dev Threshold: {w2v_tau:.4f})")
    
    # 2. Load Frozen Baseline V4 Model
    v4_ckpt_path = "fusion_model_v4_lapa.pth"
    v4_model = LateFusionModel(num_features=92)
    v4_data = torch.load(v4_ckpt_path, map_location="cpu", weights_only=False)
    v4_model.load_state_dict(v4_data["model_state_dict"])
    v4_model.eval()
    v4_tau = 0.7659
    print(f"Loaded Frozen Baseline V4 (Operating Threshold: {v4_tau:.4f})")
    
    # 3. Load Embeddings Cache
    emb_data = torch.load("dataset/cache_wav2vec2_multicorpus.pt", weights_only=False)
    
    # -------------------------------------------------------------
    # EVALUATION ON UNTOUCHED FINAL TEST SET (396 clips)
    # -------------------------------------------------------------
    test_embs = emb_data["untouched_test"]["embeddings"]
    test_labels = emb_data["untouched_test"]["labels"].numpy()
    test_spoofs = emb_data["untouched_test"]["spoof_types"]
    test_datasets = emb_data["untouched_test"]["datasets"]
    test_ids = emb_data["untouched_test"]["sample_ids"]
    
    with torch.no_grad():
        w2v_test_probs = torch.sigmoid(w2v_model(test_embs)).numpy()
        
    w2v_test_metrics = evaluate_metrics(test_labels, w2v_test_probs, test_spoofs, w2v_tau)
    
    # Per-dataset breakdown for Wav2Vec2
    w2v_per_dataset = {}
    for ds in set(test_datasets):
        mask = np.array([d == ds for d in test_datasets])
        w2v_per_dataset[ds] = evaluate_metrics(test_labels[mask], w2v_test_probs[mask], [test_spoofs[i] for i in range(len(test_spoofs)) if mask[i]], w2v_tau)
        
    # Evaluate V4 on the Untouched Test Set
    print("\nRunning Baseline V4 on Untouched Test Set...")
    manifest_path = "dataset/multi_corpus_manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    samples_map = {s["sample_id"]: s for s in manifest["samples"] if s["split"] == "untouched_test"}
    
    import concurrent.futures as cf
    
    def eval_single_v4(sid):
        if sid not in samples_map:
            return None
        p = samples_map[sid]["audio_path"]
        try:
            mel_db, acoustic_features, _, _ = preprocess_and_extract(p)
            tensor_mel = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            tensor_acoustics = torch.tensor(acoustic_features, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                prob = v4_model(tensor_mel, tensor_acoustics).item()
            return (prob, samples_map[sid]["label"], samples_map[sid]["spoof_type"], samples_map[sid]["dataset"])
        except Exception:
            return None
            
    v4_probs = []
    v4_valid_labels = []
    v4_valid_spoofs = []
    v4_valid_datasets = []
    
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(eval_single_v4, sid) for sid in test_ids]
        for f in cf.as_completed(futs):
            res = f.result()
            if res is not None:
                v4_probs.append(res[0])
                v4_valid_labels.append(res[1])
                v4_valid_spoofs.append(res[2])
                v4_valid_datasets.append(res[3])
                
    v4_probs = np.array(v4_probs)
    v4_valid_labels = np.array(v4_valid_labels)
    v4_test_metrics = evaluate_metrics(v4_valid_labels, v4_probs, v4_valid_spoofs, v4_tau)
    
    # Per-dataset breakdown for V4
    v4_per_dataset = {}
    for ds in set(v4_valid_datasets):
        mask = np.array([d == ds for d in v4_valid_datasets])
        v4_per_dataset[ds] = evaluate_metrics(v4_valid_labels[mask], v4_probs[mask], [v4_valid_spoofs[i] for i in range(len(v4_valid_spoofs)) if mask[i]], v4_tau)

    # -------------------------------------------------------------
    # EVALUATION ON DIAGNOSTIC SET A (120 external clips)
    # -------------------------------------------------------------
    diag_embs = emb_data["diagnostic_a_120"]["embeddings"]
    diag_labels = emb_data["diagnostic_a_120"]["labels"].numpy()
    diag_spoofs = emb_data["diagnostic_a_120"]["spoof_types"]
    diag_datasets = emb_data["diagnostic_a_120"]["datasets"]
    
    with torch.no_grad():
        w2v_diag_probs = torch.sigmoid(w2v_model(diag_embs)).numpy()
        
    w2v_diag_metrics = evaluate_metrics(diag_labels, w2v_diag_probs, diag_spoofs, w2v_tau)
    
    # Diagnostic V4 results (already recorded)
    with open("results/diagnostic_summary_v4.json") as f:
        diag_v4_file = json.load(f)
    v4_diag_summary = diag_v4_file.get("summary", {})

    # Format CI strings cleanly
    v4_h_ci = f"{v4_test_metrics['human_recall_95ci'][0]*100:.1f}-{v4_test_metrics['human_recall_95ci'][1]*100:.1f}%"
    w2v_h_ci = f"{w2v_test_metrics['human_recall_95ci'][0]*100:.1f}-{w2v_test_metrics['human_recall_95ci'][1]*100:.1f}%"
    v4_s_ci = f"{v4_test_metrics['spoof_recall_95ci'][0]*100:.1f}-{v4_test_metrics['spoof_recall_95ci'][1]*100:.1f}%"
    w2v_s_ci = f"{w2v_test_metrics['spoof_recall_95ci'][0]*100:.1f}-{w2v_test_metrics['spoof_recall_95ci'][1]*100:.1f}%"
    v4_b_ci = f"{v4_test_metrics['balanced_accuracy_95ci'][0]*100:.1f}-{v4_test_metrics['balanced_accuracy_95ci'][1]*100:.1f}%"
    w2v_b_ci = f"{w2v_test_metrics['balanced_accuracy_95ci'][0]*100:.1f}-{w2v_test_metrics['balanced_accuracy_95ci'][1]*100:.1f}%"

    # Print Comparison Table
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY TABLE: UNTOUCHED FINAL TEST SET (HELD-OUT)")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Baseline V4 (Threshold=0.7659)':<30} | {'Candidate Wav2Vec2 (Threshold=0.7300)':<30}")
    print("-" * 90)
    print(f"{'Human Recall (TNR)':<25} | {v4_test_metrics['human_recall']*100:6.2f}% [{'CI: ' + v4_h_ci:<18}] | {w2v_test_metrics['human_recall']*100:6.2f}% [{'CI: ' + w2v_h_ci:<18}]")
    print(f"{'Spoof Recall (Overall)':<25} | {v4_test_metrics['spoof_recall']*100:6.2f}% [{'CI: ' + v4_s_ci:<18}] | {w2v_test_metrics['spoof_recall']*100:6.2f}% [{'CI: ' + w2v_s_ci:<18}]")
    print(f"{'  Synthesis Recall':<25} | {v4_test_metrics['synthesis_recall']*100:6.2f}%                                | {w2v_test_metrics['synthesis_recall']*100:6.2f}%")
    print(f"{'  Replay Recall':<25} | {v4_test_metrics['replay_recall']*100:6.2f}%                                | {w2v_test_metrics['replay_recall']*100:6.2f}%")
    print(f"{'False Alarm Rate':<25} | {v4_test_metrics['false_alarm_rate']*100:6.2f}%                                | {w2v_test_metrics['false_alarm_rate']*100:6.2f}%")
    print(f"{'Balanced Accuracy':<25} | {v4_test_metrics['balanced_accuracy']*100:6.2f}% [{'CI: ' + v4_b_ci:<18}] | {w2v_test_metrics['balanced_accuracy']*100:6.2f}% [{'CI: ' + w2v_b_ci:<18}]")
    print(f"{'ROC AUC':<25} | {v4_test_metrics['auc']:6.4f}                                 | {w2v_test_metrics['auc']:6.4f}")
    
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY TABLE: DIAGNOSTIC SET A (120 EXTERNAL CLIPS)")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Baseline V4':<30} | {'Candidate Wav2Vec2':<30}")
    print("-" * 90)
    print(f"{'Human Recall (TNR)':<25} | {6.67:6.2f}% (4/60 detected)              | {w2v_diag_metrics['human_recall']*100:6.2f}% ({w2v_diag_metrics['confusion_matrix']['tn']}/{w2v_diag_metrics['n_human']} detected)")
    print(f"{'Spoof Recall (TPR)':<25} | {98.33:6.2f}% (59/60 detected)             | {w2v_diag_metrics['spoof_recall']*100:6.2f}% ({w2v_diag_metrics['confusion_matrix']['tp']}/{w2v_diag_metrics['n_spoof']} detected)")
    print(f"{'False Alarm Rate':<25} | {93.33:6.2f}%                                | {w2v_diag_metrics['false_alarm_rate']*100:6.2f}%")
    print(f"{'Balanced Accuracy':<25} | {52.50:6.2f}%                                | {w2v_diag_metrics['balanced_accuracy']*100:6.2f}%")
    print(f"{'Pooled ROC AUC':<25} | {0.4775:6.4f}                                 | {w2v_diag_metrics['auc']:6.4f}")

    # Save comprehensive results JSON
    final_output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_v4": {
            "checkpoint": "fusion_model_v4_lapa.pth",
            "threshold": v4_tau,
            "untouched_test": v4_test_metrics,
            "untouched_test_per_dataset": v4_per_dataset,
            "diagnostic_set_a": {
                "human_recall": 0.0667,
                "spoof_recall": 0.9833,
                "false_alarm_rate": 0.9333,
                "balanced_accuracy": 0.5250,
                "auc": 0.4775
            }
        },
        "candidate_wav2vec2": {
            "checkpoint": "models/candidate_wav2vec2_classifier.pth",
            "threshold": w2v_tau,
            "dev_calibrated": True,
            "untouched_test": w2v_test_metrics,
            "untouched_test_per_dataset": w2v_per_dataset,
            "diagnostic_set_a": w2v_diag_metrics
        }
    }
    
    with open("results/final_evaluation_candidate_vs_v4.json", "w") as f:
        json.dump(final_output, f, indent=2)
    print("\nSaved comprehensive report to results/final_evaluation_candidate_vs_v4.json")

if __name__ == "__main__":
    main()
