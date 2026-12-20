import os
import sys
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared_utils import LateFusionModel

def eval_v4_fresh_test():
    ckpt_path = "fusion_model_v4_lapa.pth"
    if not os.path.exists(ckpt_path):
        ckpt_path = "models/fusion_model_v4_lapa.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    model = LateFusionModel(num_features=92)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    threshold = float(checkpoint.get('threshold', 0.7659))
    
    with open("results/fresh_disjoint_test_manifest.json", "r") as f:
        manifest = json.load(f)
        
    samples = manifest["samples"]
    preds, trues, domains = [], [], []
    
    for s in samples:
        d = np.load(s["cache_path"])
        tm = torch.tensor(d['mel_db'], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tf = torch.tensor(d['acoustic_features'], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            score = float(model(tm, tf).item())
        preds.append(score)
        trues.append(s["true_label"])
        domains.append(s["domain"])
        
    preds = np.array(preds)
    trues = np.array(trues)
    domains = np.array(domains)
    bin_preds = (preds >= threshold).astype(int)
    
    # LA
    la_mask = (domains == "LA")
    la_tn, la_fp, la_fn, la_tp = confusion_matrix(trues[la_mask], bin_preds[la_mask], labels=[0, 1]).ravel()
    la_hrec = float(la_tn / (la_tn + la_fp))
    la_srec = float(la_tp / (la_tp + la_fn))
    la_auc = float(roc_auc_score(trues[la_mask], preds[la_mask]))
    
    # PA
    pa_mask = (domains == "PA")
    pa_tn, pa_fp, pa_fn, pa_tp = confusion_matrix(trues[pa_mask], bin_preds[pa_mask], labels=[0, 1]).ravel()
    pa_hrec = float(pa_tn / (pa_tn + pa_fp))
    pa_srec = float(pa_tp / (pa_tp + pa_fn))
    pa_auc = float(roc_auc_score(trues[pa_mask], preds[pa_mask]))
    
    # Combined
    c_tn, c_fp, c_fn, c_tp = confusion_matrix(trues, bin_preds, labels=[0, 1]).ravel()
    c_hrec = float(c_tn / (c_tn + c_fp))
    c_srec = float(c_tp / (c_tp + c_fn))
    c_auc = float(roc_auc_score(trues, preds))
    
    res = {
        "model": "Baseline V4 (Deployed)",
        "threshold": threshold,
        "LA": {"auc": la_auc, "human_recall": la_hrec, "spoof_recall": la_srec, "bal_acc": (la_hrec + la_srec) / 2.0, "cm": {"TN": int(la_tn), "FP": int(la_fp), "FN": int(la_fn), "TP": int(la_tp)}},
        "PA": {"auc": pa_auc, "human_recall": pa_hrec, "spoof_recall": pa_srec, "bal_acc": (pa_hrec + pa_srec) / 2.0, "cm": {"TN": int(pa_tn), "FP": int(pa_fp), "FN": int(pa_fn), "TP": int(pa_tp)}},
        "Combined": {"auc": c_auc, "human_recall": c_hrec, "spoof_recall": c_srec, "bal_acc": (c_hrec + c_srec) / 2.0, "cm": {"TN": int(c_tn), "FP": int(c_fp), "FN": int(c_fn), "TP": int(c_tp)}}
    }
    
    with open("results/v4_fresh_test_summary.json", "w") as f:
        json.dump(res, f, indent=2)
        
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    eval_v4_fresh_test()
