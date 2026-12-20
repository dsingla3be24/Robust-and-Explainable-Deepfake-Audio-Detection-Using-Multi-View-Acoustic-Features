import os
import sys
import json
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix

def generate_report():
    input_file = "results/branch_diagnosis_predictions.json"
    with open(input_file, "r") as f:
        records = json.load(f)
        
    print(f"Loaded {len(records)} predictions from {input_file}")
    
    threshold = 0.7659
    
    # Analyze by dataset and overall
    datasets = ["Fake-or-Real-mirror", "In-The-Wild", "MLAAD-tiny", "COMBINED"]
    
    summary_report = {}
    failures = []
    
    for ds in datasets:
        if ds == "COMBINED":
            subset = records
        else:
            subset = [r for r in records if r['dataset'] == ds]
            
        labels = np.array([r['true_label'] for r in subset], dtype=np.int32)
        p_cnn = np.array([r['p_cnn'] for r in subset], dtype=np.float64)
        p_feat = np.array([r['p_feat'] for r in subset], dtype=np.float64)
        p_fused = np.array([r['p_fused'] for r in subset], dtype=np.float64)
        
        # Predictions at threshold 0.7659
        preds = (p_fused >= threshold).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        
        human_recall = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        spoof_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        bal_acc = float((human_recall + spoof_recall) / 2.0)
        overall_acc = float((tn + tp) / len(labels))
        
        auc_fused = float(roc_auc_score(labels, p_fused))
        auc_cnn = float(roc_auc_score(labels, p_cnn))
        auc_feat = float(roc_auc_score(labels, p_feat))
        
        # Score distributions
        real_mask = (labels == 0)
        fake_mask = (labels == 1)
        
        ds_stats = {
            "total_clips": len(subset),
            "real_clips": int(np.sum(real_mask)),
            "fake_clips": int(np.sum(fake_mask)),
            "threshold": threshold,
            "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
            "human_recall_pct": human_recall * 100.0,
            "false_alarm_rate_pct": (1.0 - human_recall) * 100.0,
            "spoof_recall_pct": spoof_recall * 100.0,
            "missed_spoof_rate_pct": (1.0 - spoof_recall) * 100.0,
            "balanced_accuracy_pct": bal_acc * 100.0,
            "overall_accuracy_pct": overall_acc * 100.0,
            "auc": {
                "fused": auc_fused,
                "cnn_only": auc_cnn,
                "feat_mlp_only": auc_feat
            },
            "score_distributions": {
                "real": {
                    "fused_mean": float(np.mean(p_fused[real_mask])),
                    "fused_median": float(np.median(p_fused[real_mask])),
                    "cnn_mean": float(np.mean(p_cnn[real_mask])),
                    "cnn_median": float(np.median(p_cnn[real_mask])),
                    "feat_mean": float(np.mean(p_feat[real_mask])),
                    "feat_median": float(np.median(p_feat[real_mask]))
                },
                "fake": {
                    "fused_mean": float(np.mean(p_fused[fake_mask])),
                    "fused_median": float(np.median(p_fused[fake_mask])),
                    "cnn_mean": float(np.mean(p_cnn[fake_mask])),
                    "cnn_median": float(np.median(p_cnn[fake_mask])),
                    "feat_mean": float(np.mean(p_feat[fake_mask])),
                    "feat_median": float(np.median(p_feat[fake_mask]))
                }
            }
        }
        summary_report[ds] = ds_stats
        
    for r in records:
        if not r['correct']:
            failures.append({
                "dataset": r['dataset'],
                "path": r['path'],
                "true_label": r['true_label_str'],
                "predicted": "FAKE" if r['pred_fake'] else "REAL",
                "p_fused": r['p_fused'],
                "p_cnn": r['p_cnn'],
                "p_feat": r['p_feat'],
                "failure_type": "FALSE_ALARM (Real misclassified as Fake)" if r['true_label'] == 0 else "MISSED_SPOOF (Fake misclassified as Real)"
            })
            
    with open("results/diagnostic_summary_v4.json", "w") as f:
        json.dump(summary_report, f, indent=2)
        
    with open("results/diagnostic_failures_v4.json", "w") as f:
        json.dump(failures, f, indent=2)
        
    print("\nSuccessfully generated:")
    print("  - results/diagnostic_summary_v4.json")
    print("  - results/diagnostic_failures_v4.json")
    print(f"Total failures recorded: {len(failures)} / {len(records)}")
    
    # Print clean Markdown Table
    print("\n" + "=" * 95)
    print(f"{'Dataset':<20} | {'TN':<4} {'FP':<4} {'FN':<4} {'TP':<4} | {'Human Rec':<10} {'Spoof Rec':<10} {'Bal Acc':<9} | {'AUC Fused':<9} {'AUC CNN':<8} {'AUC Feat':<8}")
    print("-" * 95)
    for ds in datasets:
        s = summary_report[ds]
        cm = s['confusion_matrix']
        print(f"{ds:<20} | {cm['TN']:<4} {cm['FP']:<4} {cm['FN']:<4} {cm['TP']:<4} | {s['human_recall_pct']:<9.1f}% {s['spoof_recall_pct']:<9.1f}% {s['balanced_accuracy_pct']:<8.1f}% | {s['auc']['fused']:<9.4f} {s['auc']['cnn_only']:<8.4f} {s['auc']['feat_mlp_only']:<8.4f}")
    print("=" * 95)

if __name__ == "__main__":
    generate_report()
