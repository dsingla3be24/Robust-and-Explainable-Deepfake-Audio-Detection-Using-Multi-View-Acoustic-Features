import os
import sys
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from collections import defaultdict
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import SpectrogramCNN, VoiceFeatureModel

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SpecAugment(nn.Module):
    def __init__(self, freq_mask_max=16, time_mask_max=24):
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.time_mask_max = time_mask_max
        
    def forward(self, mel):
        if not self.training:
            return mel
        mel_aug = mel.clone()
        B, C, F, T = mel.shape
        for i in range(B):
            if np.random.rand() < 0.6:
                f_mask = np.random.randint(2, self.freq_mask_max)
                f_zero = np.random.randint(0, F - f_mask)
                mel_aug[i, 0, f_zero:f_zero + f_mask, :] = -80.0
            if np.random.rand() < 0.6:
                t_mask = np.random.randint(2, self.time_mask_max)
                t_zero = np.random.randint(0, T - t_mask)
                mel_aug[i, 0, :, t_zero:t_zero + t_mask] = -80.0
            if np.random.rand() < 0.5:
                gain = float(np.random.uniform(-3.0, 3.0))
                mel_aug[i, 0] = torch.clamp(mel_aug[i, 0] + gain, -80.0, 0.0)
        return mel_aug

class ControlledLateFusionModel(nn.Module):
    def __init__(self, num_features=92, init_alpha=0.5, freeze_alpha=False, feat_dropout=0.2):
        super().__init__()
        self.cnn = SpectrogramCNN()
        self.feature_model = VoiceFeatureModel(num_features)
        if feat_dropout != 0.2:
            self.feature_model.fc[2] = nn.Dropout(feat_dropout)
            
        init_logit = float(np.log(init_alpha / (1.0 - init_alpha + 1e-7)))
        self.alpha_logit = nn.Parameter(torch.tensor(init_logit), requires_grad=not freeze_alpha)
        
    def forward(self, spec, feats):
        cnn_logit = self.cnn(spec)
        feat_logit = self.feature_model(feats)
        
        p_cnn = torch.sigmoid(cnn_logit)
        p_feat = torch.sigmoid(feat_logit)
        
        alpha = torch.sigmoid(self.alpha_logit)
        p_fused = alpha * p_cnn + (1.0 - alpha) * p_feat
        
        return p_fused, p_cnn, p_feat, alpha

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    valid = np.isfinite(thresholds)
    if not np.any(valid): return 0.5, 0.5
    fpr, fnr, thresholds = fpr[valid], 1.0 - tpr[valid], thresholds[valid]
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])

def evaluate_on_dev_tensors(model, dev_mels, dev_feats, dev_labels, device, batch_size=512):
    model.eval()
    all_p = []
    with torch.no_grad():
        for b in range(0, len(dev_labels), batch_size):
            bm = dev_mels[b:b+batch_size].to(device).float()
            bf = dev_feats[b:b+batch_size].to(device)
            p_fused, _, _, _ = model(bm, bf)
            all_p.extend(p_fused.cpu().numpy().flatten())
    y_true = dev_labels.numpy().flatten()
    y_scores = np.array(all_p)
    eer, thresh = compute_eer(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    return eer, thresh, auc, y_true, y_scores

def evaluate_diagnostic_subsets(model, threshold, device):
    model.eval()
    from shared_utils import preprocess_and_extract
    import csv
    
    with open("audio_dataset_subsets/labels.csv", "r") as f:
        rows = list(csv.DictReader(f))
        
    preds, trues, ds_names = [], [], []
    for r in rows:
        path = os.path.join("audio_dataset_subsets", r['path'])
        mel_db, feats, _, _ = preprocess_and_extract(path)
        tm = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        tf = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            p_fused, _, _, _ = model(tm, tf)
            score = float(p_fused.item())
        preds.append(score)
        trues.append(int(r['label']))
        ds_names.append(r['dataset'])
        
    preds = np.array(preds)
    trues = np.array(trues)
    ds_names = np.array(ds_names)
    
    overall_auc = float(roc_auc_score(trues, preds))
    bin_preds = (preds >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(trues, bin_preds, labels=[0, 1]).ravel()
    human_rec = tn / (tn + fp) if (tn + fp) > 0 else 0
    spoof_rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    bal_acc = (human_rec + spoof_rec) / 2.0
    
    # Per dataset
    per_ds = {}
    for d in set(ds_names):
        mask = (ds_names == d)
        d_trues = trues[mask]
        d_preds = preds[mask]
        d_bin = bin_preds[mask]
        d_tn, d_fp, d_fn, d_tp = confusion_matrix(d_trues, d_bin, labels=[0, 1]).ravel()
        d_hrec = d_tn / (d_tn + d_fp) if (d_tn + d_fp) > 0 else 0
        d_srec = d_tp / (d_tp + d_fn) if (d_tp + d_fn) > 0 else 0
        per_ds[d] = {
            "auc": float(roc_auc_score(d_trues, d_preds)),
            "human_recall": float(d_hrec),
            "spoof_recall": float(d_srec),
            "cm": {"TN": int(d_tn), "FP": int(d_fp), "FN": int(d_fn), "TP": int(d_tp)}
        }
        
    return {
        "overall_auc": overall_auc,
        "human_recall": float(human_rec),
        "spoof_recall": float(spoof_rec),
        "bal_acc": float(bal_acc),
        "cm": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "per_dataset": per_ds
    }

def train_experiment(exp_name, config, train_mels, train_feats, train_labels, sampler, la_val, pa_val, la_full, pa_full, device):
    set_seed(SEED)
    print(f"\n==================================================", flush=True)
    print(f"RUNNING EXPERIMENT: {exp_name}", flush=True)
    print(f"Config: {json.dumps(config, indent=2)}", flush=True)
    print(f"==================================================", flush=True)
    
    dataset = TensorDataset(train_mels, train_feats, train_labels)
    train_loader = DataLoader(dataset, batch_size=256, sampler=sampler, num_workers=0)
    
    model = ControlledLateFusionModel(
        num_features=92,
        init_alpha=config.get("init_alpha", 0.5),
        freeze_alpha=config.get("freeze_alpha", False),
        feat_dropout=config.get("feat_dropout", 0.2)
    ).to(device)
    
    spec_aug = SpecAugment() if config.get("use_spec_augment", False) else None
    feat_noise_std = config.get("feat_noise_std", 0.0)
    aux_loss_weight = config.get("aux_loss_weight", 0.0)
    weight_decay = config.get("weight_decay", 0.0)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    criterion = nn.BCELoss()
    
    epochs = 8
    best_val_eer = float('inf')
    best_weights = None
    
    for epoch in range(epochs):
        model.train()
        start = time.time()
        running_loss = 0.0
        n_batches = 0
        
        for b_mels, b_feats, b_labels in train_loader:
            b_mels = b_mels.to(device).float()
            b_feats = b_feats.to(device)
            b_labels = b_labels.to(device)
            
            if spec_aug is not None:
                b_mels = spec_aug(b_mels)
            if feat_noise_std > 0:
                noise = torch.randn_like(b_feats) * feat_noise_std
                b_feats = b_feats + noise
                
            optimizer.zero_grad()
            p_fused, p_cnn, p_feat, alpha = model(b_mels, b_feats)
            
            loss_fused = criterion(p_fused, b_labels)
            if aux_loss_weight > 0:
                loss_cnn = criterion(p_cnn, b_labels)
                loss_feat = criterion(p_feat, b_labels)
                total_loss = loss_fused + aux_loss_weight * (loss_cnn + loss_feat)
            else:
                total_loss = loss_fused
                
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            n_batches += 1
            
        elapsed = time.time() - start
        current_alpha = float(torch.sigmoid(model.alpha_logit).item())
        
        # Fast validation check on 2000 val clips
        la_e, _, la_a, _, _ = evaluate_on_dev_tensors(model, la_val[0], la_val[1], la_val[2], device)
        pa_e, _, pa_a, _, _ = evaluate_on_dev_tensors(model, pa_val[0], pa_val[1], pa_val[2], device)
        comb_e = (la_e + pa_e) / 2.0
        print(f"Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) | Loss: {running_loss/n_batches:.4f} | Alpha: {current_alpha:.3f} | Val EER: {comb_e*100:.2f}% (LA={la_e*100:.1f}%, PA={pa_e*100:.1f}%)", flush=True)
        
        if comb_e < best_val_eer:
            best_val_eer = comb_e
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    # Load best weights
    model.load_state_dict(best_weights)
    
    # Official Full Dev Set Evaluation & Frozen Threshold Selection (54,544 clips)
    print(f"\nComputing Final Official Development Threshold & Metrics (54,544 clips)...", flush=True)
    la_full_eer, _, la_full_auc, la_y, la_s = evaluate_on_dev_tensors(model, la_full[0], la_full[1], la_full[2], device)
    pa_full_eer, _, pa_full_auc, pa_y, pa_s = evaluate_on_dev_tensors(model, pa_full[0], pa_full[1], pa_full[2], device)
    
    # Calculate official shared threshold
    best_t, min_diff = 0.5, float('inf')
    for t in np.linspace(0.05, 0.95, 1000):
        la_far = np.mean(la_s[la_y == 0] >= t)
        la_frr = np.mean(la_s[la_y == 1] < t)
        pa_far = np.mean(pa_s[pa_y == 0] >= t)
        pa_frr = np.mean(pa_s[pa_y == 1] < t)
        diff = abs((la_far + pa_far) / 2.0 - (la_frr + pa_frr) / 2.0)
        if diff < min_diff:
            min_diff, best_t = diff, t
            
    comb_auc = roc_auc_score(np.concatenate([la_y, pa_y]), np.concatenate([la_s, pa_s]))
    comb_eer = (la_full_eer + pa_full_eer) / 2.0
    
    print(f"--> Official Full Dev Set: Combined EER={comb_eer*100:.2f}% (LA={la_full_eer*100:.2f}%, PA={pa_full_eer*100:.2f}%) | Combined AUC={comb_auc:.4f} | Frozen Dev Threshold={best_t:.4f}", flush=True)
    
    checkpoint = {
        "model_state_dict": best_weights,
        "threshold": float(best_t),
        "dev_eer": float(comb_eer),
        "dev_auc": float(comb_auc),
        "la_eer": float(la_full_eer),
        "pa_eer": float(pa_full_eer),
        "la_auc": float(la_full_auc),
        "pa_auc": float(pa_full_auc),
        "alpha": float(torch.sigmoid(model.alpha_logit).item()),
        "config": config,
        "exp_name": exp_name
    }
    
    os.makedirs("models", exist_ok=True)
    ckpt_path = f"models/{exp_name}.pth"
    torch.save(checkpoint, ckpt_path)
    print(f"Saved candidate checkpoint to {ckpt_path}", flush=True)
    
    # Evaluate on Diagnostic Subsets (external 120 clips)
    print(f"\nEvaluating on Diagnostic Subsets (120 external clips)...", flush=True)
    diag_metrics = evaluate_diagnostic_subsets(model, best_t, device)
    print(f"Diagnostic Subsets (External) Results:", flush=True)
    print(f"  Overall AUC: {diag_metrics['overall_auc']:.4f} | Human Recall: {diag_metrics['human_recall']*100:.1f}% | Spoof Recall: {diag_metrics['spoof_recall']*100:.1f}% | Bal Acc: {diag_metrics['bal_acc']*100:.1f}%", flush=True)
    print(f"  Confusion Matrix: {diag_metrics['cm']}", flush=True)
    for ds_k, ds_v in diag_metrics['per_dataset'].items():
        print(f"  [{ds_k}]: AUC={ds_v['auc']:.4f}, Human Rec={ds_v['human_recall']*100:.1f}%, Spoof Rec={ds_v['spoof_recall']*100:.1f}%", flush=True)
        
    checkpoint["diagnostic_subsets"] = diag_metrics
    return checkpoint

if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using compute device: {device}", flush=True)
    
    # 1. Gather file list for training
    def get_proto_files(cache_dir, proto_path, group_prefix):
        samples, labels, groups = [], [], []
        with open(proto_path, "r") as f:
            for line in f:
                p = line.strip().split()
                if not p: continue
                fid, lbl_str = p[1], p[4]
                lbl = 0.0 if lbl_str == 'bonafide' else 1.0
                path = os.path.join(cache_dir, f"{fid}.npz")
                if os.path.exists(path):
                    samples.append(path)
                    labels.append(lbl)
                    groups.append(f"{group_prefix}_{'HUMAN' if lbl == 0.0 else 'SPOOF'}")
        return samples, labels, groups
        
    la_s, la_l, la_g = get_proto_files("dataset/cache/train", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt", "LA")
    pa_s, pa_l, pa_g = get_proto_files("dataset/cache/train_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt", "PA")
    
    train_samples = la_s + pa_s
    train_labels = la_l + pa_l
    train_groups = la_g + pa_g
    
    N = len(train_samples)
    print(f"Preloading {N} training samples into RAM (float16 mels for ultra-high speed and zero paging)...", flush=True)
    start_load = time.time()
    
    train_mels = torch.zeros((N, 1, 128, 251), dtype=torch.float16)
    train_feats = torch.zeros((N, 92), dtype=torch.float32)
    train_y = torch.zeros((N, 1), dtype=torch.float32)
    
    for i, path in enumerate(train_samples):
        d = np.load(path)
        train_mels[i, 0] = torch.tensor(d['mel_db'], dtype=torch.float16)
        train_feats[i] = torch.tensor(d['acoustic_features'], dtype=torch.float32)
        train_y[i, 0] = float(train_labels[i])
        if (i + 1) % 20000 == 0:
            print(f"  Preloaded {i+1}/{N} samples ({time.time() - start_load:.1f}s)...", flush=True)
            
    print(f"Preloading complete in {time.time() - start_load:.1f}s! Memory footprint: ~5.1 GB.", flush=True)
    
    # Balanced sampler
    counts = defaultdict(int)
    for g in train_groups:
        counts[g] += 1
    weights = [1.0 / counts[g] for g in train_groups]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    
    # 2. Preload Dev data
    print("Loading Dev LA...", flush=True)
    def load_dev_split(cache_dir, proto_path):
        s, l, _ = get_proto_files(cache_dir, proto_path, "DEV")
        M = len(s)
        mels = torch.zeros((M, 1, 128, 251), dtype=torch.float16)
        feats = torch.zeros((M, 92), dtype=torch.float32)
        labels = torch.zeros((M, 1), dtype=torch.float32)
        for i, p in enumerate(s):
            d = np.load(p)
            mels[i, 0] = torch.tensor(d['mel_db'], dtype=torch.float16)
            feats[i] = torch.tensor(d['acoustic_features'], dtype=torch.float32)
            labels[i, 0] = float(l[i])
        return mels, feats, labels
        
    la_full = load_dev_split("dataset/cache/dev", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    print(f"Dev LA: {len(la_full[2])} samples loaded.", flush=True)
    pa_full = load_dev_split("dataset/cache/dev_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt")
    print(f"Dev PA: {len(pa_full[2])} samples loaded.", flush=True)
    
    # Sample validation subsets (1,000 each for instant per-epoch validation)
    rng = random.Random(SEED)
    la_val_idx = rng.sample(range(len(la_full[2])), 1000)
    pa_val_idx = rng.sample(range(len(pa_full[2])), 1000)
    la_val = (la_full[0][la_val_idx], la_full[1][la_val_idx], la_full[2][la_val_idx])
    pa_val = (pa_full[0][pa_val_idx], pa_full[1][pa_val_idx], pa_full[2][pa_val_idx])
    
    # Experiments definition
    experiments = {
        "exp1_balanced_loss": {
            "init_alpha": 0.5,
            "freeze_alpha": False,
            "aux_loss_weight": 0.5,       # Factor 1: Multi-task loss to prevent MLP domination
            "use_spec_augment": False,
            "feat_noise_std": 0.0,
            "feat_dropout": 0.2,
            "weight_decay": 0.0
        },
        "exp2_channel_noise_aug": {
            "init_alpha": 0.5,
            "freeze_alpha": False,
            "aux_loss_weight": 0.5,
            "use_spec_augment": True,     # Factor 2: SpecAugment frequency & time masking
            "feat_noise_std": 0.10,       # Factor 2: Feature jitter against mic bias
            "feat_dropout": 0.3,
            "weight_decay": 1e-4
        },
        "exp3_cnn_prioritized": {
            "init_alpha": 0.75,           # Factor 3: Prioritize CNN over sensitive MLP
            "freeze_alpha": True,         # Frozen 75% CNN / 25% MLP
            "aux_loss_weight": 0.5,
            "use_spec_augment": True,
            "feat_noise_std": 0.10,
            "feat_dropout": 0.3,
            "weight_decay": 1e-4
        }
    }
    
    summary = {}
    for exp_name, exp_cfg in experiments.items():
        res = train_experiment(
            exp_name, exp_cfg, train_mels, train_feats, train_y, sampler,
            la_val, pa_val, la_full, pa_full, device
        )
        summary[exp_name] = {
            "dev_eer": res["dev_eer"],
            "dev_auc": res["dev_auc"],
            "la_eer": res["la_eer"],
            "pa_eer": res["pa_eer"],
            "threshold": res["threshold"],
            "alpha": res["alpha"],
            "diagnostic_subsets": res["diagnostic_subsets"]
        }
        
    os.makedirs("results", exist_ok=True)
    with open("results/controlled_experiments_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print("\n" + "=" * 80, flush=True)
    print("ALL 3 CONTROLLED EXPERIMENTS SUCCESSFULLY COMPLETED!", flush=True)
    print("Results saved to results/controlled_experiments_summary.json", flush=True)
    print("=" * 80, flush=True)
