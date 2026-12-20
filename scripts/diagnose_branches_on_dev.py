import os
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    valid = np.isfinite(thresholds)
    if not np.any(valid): return 0.5, 0.5
    fpr, fnr, thresholds = fpr[valid], 1 - tpr[valid], thresholds[valid]
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])

def evaluate_dev_branches():
    ckpt_path = "fusion_model_v4_lapa.pth"
    if not os.path.exists(ckpt_path):
        ckpt_path = "models/fusion_model_v4_lapa.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    model = LateFusionModel(num_features=92)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    threshold = float(checkpoint.get('threshold', 0.7659))
    alpha = float(torch.sigmoid(model.alpha_logit).item())
    print(f"Loaded V4: threshold={threshold:.4f}, alpha={alpha:.4f} (CNN={alpha:.1%}, Feat={1-alpha:.1%})")
    
    # Load Dev LA
    def load_dev_data(cache_dir, protocol):
        mels, feats, labels = [], [], []
        with open(protocol, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                file_id = parts[1]
                label_str = parts[4]
                label = 0.0 if label_str == 'bonafide' else 1.0
                path = os.path.join(cache_dir, f"{file_id}.npz")
                if os.path.exists(path):
                    data = np.load(path)
                    mels.append(data['mel_db'])
                    feats.append(data['acoustic_features'])
                    labels.append(label)
        return np.array(mels), np.array(feats), np.array(labels)
        
    print("Loading Dev LA...")
    la_mels, la_feats, la_labels = load_dev_data(
        "dataset/cache/dev", 
        "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
    )
    print(f"Dev LA: {len(la_labels)} samples (Bonafide: {np.sum(la_labels==0)}, Spoof: {np.sum(la_labels==1)})")
    
    print("Loading Dev PA...")
    pa_mels, pa_feats, pa_labels = load_dev_data(
        "dataset/cache/dev_pa",
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
    )
    print(f"Dev PA: {len(pa_labels)} samples (Bonafide: {np.sum(pa_labels==0)}, Spoof: {np.sum(pa_labels==1)})")
    
    def eval_data(mels, feats, labels, name):
        with torch.no_grad():
            t_mels = torch.tensor(mels, dtype=torch.float32).unsqueeze(1)
            t_feats = torch.tensor(feats, dtype=torch.float32)
            
            # Predict in batches to prevent OOM
            cnn_scores = []
            feat_scores = []
            fused_scores = []
            batch_size = 256
            for b in range(0, len(labels), batch_size):
                bm = t_mels[b:b+batch_size]
                bf = t_feats[b:b+batch_size]
                p_c = torch.sigmoid(model.cnn(bm)).numpy().flatten()
                p_f = torch.sigmoid(model.feature_model(bf)).numpy().flatten()
                p_fuse = model(bm, bf).numpy().flatten()
                cnn_scores.extend(p_c)
                feat_scores.extend(p_f)
                fused_scores.extend(p_fuse)
                
        cnn_scores = np.array(cnn_scores)
        feat_scores = np.array(feat_scores)
        fused_scores = np.array(fused_scores)
        
        auc_c = roc_auc_score(labels, cnn_scores)
        auc_f = roc_auc_score(labels, feat_scores)
        auc_fuse = roc_auc_score(labels, fused_scores)
        
        eer_c, t_c = compute_eer(labels, cnn_scores)
        eer_f, t_f = compute_eer(labels, feat_scores)
        eer_fuse, t_fuse = compute_eer(labels, fused_scores)
        
        print(f"\n--- {name} Results ---")
        print(f"CNN Branch:      AUC={auc_c:.4f}, EER={eer_c*100:.2f}% (thresh={t_c:.4f})")
        print(f"Feat MLP Branch: AUC={auc_f:.4f}, EER={eer_f*100:.2f}% (thresh={t_f:.4f})")
        print(f"Fused Network:   AUC={auc_fuse:.4f}, EER={eer_fuse*100:.2f}% (thresh={t_fuse:.4f})")
        
        # Check scores on bonafide vs spoof
        bf_mask = (labels == 0)
        sp_mask = (labels == 1)
        print(f"Bonafide mean scores: CNN={np.mean(cnn_scores[bf_mask]):.4f}, Feat={np.mean(feat_scores[bf_mask]):.4f}, Fused={np.mean(fused_scores[bf_mask]):.4f}")
        print(f"Spoof mean scores:    CNN={np.mean(cnn_scores[sp_mask]):.4f}, Feat={np.mean(feat_scores[sp_mask]):.4f}, Fused={np.mean(fused_scores[sp_mask]):.4f}")
        
    eval_data(la_mels, la_feats, la_labels, "ASVspoof 2019 Dev LA")
    eval_data(pa_mels, pa_feats, pa_labels, "ASVspoof 2019 Dev PA")
    
    comb_mels = np.concatenate([la_mels, pa_mels])
    comb_feats = np.concatenate([la_feats, pa_feats])
    comb_labels = np.concatenate([la_labels, pa_labels])
    eval_data(comb_mels, comb_feats, comb_labels, "ASVspoof 2019 Dev Combined (LA + PA)")

if __name__ == "__main__":
    evaluate_dev_branches()
