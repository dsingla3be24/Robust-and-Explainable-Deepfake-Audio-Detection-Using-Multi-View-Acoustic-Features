import os
import sys
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import SpectrogramCNN, VoiceFeatureModel

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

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

def evaluate_tensors(model, mels, feats, labels, batch_size=512):
    model.eval()
    all_p = []
    with torch.no_grad():
        for b in range(0, len(labels), batch_size):
            bm = mels[b:b+batch_size].float()
            bf = feats[b:b+batch_size]
            p_fused, _, _, _ = model(bm, bf)
            all_p.extend(p_fused.numpy().flatten())
    y_true = labels.numpy().flatten()
    y_scores = np.array(all_p)
    eer, thresh = compute_eer(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    return eer, thresh, auc, y_true, y_scores

def evaluate_diagnostic_subsets(model, threshold):
    model.eval()
    from shared_utils import preprocess_and_extract
    import csv
    
    with open("audio_dataset_subsets/labels.csv", "r") as f:
        rows = list(csv.DictReader(f))
        
    preds, trues, ds_names = [], [], []
    for r in rows:
        path = os.path.join("audio_dataset_subsets", r['path'])
        mel_db, feats, _, _ = preprocess_and_extract(path)
        tm = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tf = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)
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
    human_rec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    spoof_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bal_acc = float((human_rec + spoof_rec) / 2.0)
    
    per_ds = {}
    for d in sorted(list(set(ds_names))):
        mask = (ds_names == d)
        d_trues = trues[mask]
        d_preds = preds[mask]
        d_bin = bin_preds[mask]
        d_tn, d_fp, d_fn, d_tp = confusion_matrix(d_trues, d_bin, labels=[0, 1]).ravel()
        d_hrec = float(d_tn / (d_tn + d_fp)) if (d_tn + d_fp) > 0 else 0.0
        d_srec = float(d_tp / (d_tp + d_fn)) if (d_tp + d_fn) > 0 else 0.0
        per_ds[d] = {
            "auc": float(roc_auc_score(d_trues, d_preds)),
            "human_recall": d_hrec,
            "spoof_recall": d_srec,
            "bal_acc": float((d_hrec + d_srec) / 2.0),
            "cm": {"TN": int(d_tn), "FP": int(d_fp), "FN": int(d_fn), "TP": int(d_tp)}
        }
        
    return {
        "overall_auc": overall_auc,
        "human_recall": human_rec,
        "spoof_recall": spoof_rec,
        "bal_acc": bal_acc,
        "cm": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "per_dataset": per_ds
    }

def evaluate_fresh_test_split(model, threshold):
    model.eval()
    manifest_path = "results/fresh_disjoint_test_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    samples = manifest["samples"]
    preds = []
    trues = []
    domains = []
    
    for s in samples:
        d = np.load(s["cache_path"])
        tm = torch.tensor(d['mel_db'], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tf = torch.tensor(d['acoustic_features'], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            p_fused, _, _, _ = model(tm, tf)
            score = float(p_fused.item())
        preds.append(score)
        trues.append(s["true_label"])
        domains.append(s["domain"])
        
    preds = np.array(preds)
    trues = np.array(trues)
    domains = np.array(domains)
    
    bin_preds = (preds >= threshold).astype(int)
    
    # LA test
    la_mask = (domains == "LA")
    la_tn, la_fp, la_fn, la_tp = confusion_matrix(trues[la_mask], bin_preds[la_mask], labels=[0, 1]).ravel()
    la_hrec = float(la_tn / (la_tn + la_fp))
    la_srec = float(la_tp / (la_tp + la_fn))
    la_auc = float(roc_auc_score(trues[la_mask], preds[la_mask]))
    
    # PA test
    pa_mask = (domains == "PA")
    pa_tn, pa_fp, pa_fn, pa_tp = confusion_matrix(trues[pa_mask], bin_preds[pa_mask], labels=[0, 1]).ravel()
    pa_hrec = float(pa_tn / (pa_tn + pa_fp))
    pa_srec = float(pa_tp / (pa_tp + pa_fn))
    pa_auc = float(roc_auc_score(trues[pa_mask], preds[pa_mask]))
    
    # Combined test
    c_tn, c_fp, c_fn, c_tp = confusion_matrix(trues, bin_preds, labels=[0, 1]).ravel()
    c_hrec = float(c_tn / (c_tn + c_fp))
    c_srec = float(c_tp / (c_tp + c_fn))
    c_auc = float(roc_auc_score(trues, preds))
    
    return {
        "LA": {
            "auc": la_auc, "human_recall": la_hrec, "spoof_recall": la_srec, "bal_acc": (la_hrec + la_srec) / 2.0,
            "cm": {"TN": int(la_tn), "FP": int(la_fp), "FN": int(la_fn), "TP": int(la_tp)}
        },
        "PA": {
            "auc": pa_auc, "human_recall": pa_hrec, "spoof_recall": pa_srec, "bal_acc": (pa_hrec + pa_srec) / 2.0,
            "cm": {"TN": int(pa_tn), "FP": int(pa_fp), "FN": int(pa_fn), "TP": int(pa_tp)}
        },
        "Combined": {
            "auc": c_auc, "human_recall": c_hrec, "spoof_recall": c_srec, "bal_acc": (c_hrec + c_srec) / 2.0,
            "cm": {"TN": int(c_tn), "FP": int(c_fp), "FN": int(c_fn), "TP": int(c_tp)}
        }
    }

def run_experiment(exp_name, config, train_mels, train_feats, train_labels, dev_la, dev_pa):
    set_seed(SEED)
    print(f"\n" + "=" * 65, flush=True)
    print(f"RUNNING EXPERIMENT: {exp_name}", flush=True)
    print(f"Config: {json.dumps(config)}", flush=True)
    print("=" * 65, flush=True)
    
    train_dataset = TensorDataset(train_mels, train_feats, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
    
    model = ControlledLateFusionModel(
        num_features=92,
        init_alpha=config.get("init_alpha", 0.5),
        freeze_alpha=config.get("freeze_alpha", False),
        feat_dropout=config.get("feat_dropout", 0.2)
    )
    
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
            b_mels = b_mels.float()
            
            if spec_aug is not None:
                b_mels = spec_aug(b_mels)
            if feat_noise_std > 0:
                b_feats = b_feats + torch.randn_like(b_feats) * feat_noise_std
                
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
        
        # Fast dev evaluation
        la_e, _, _, _, _ = evaluate_tensors(model, dev_la[0], dev_la[1], dev_la[2])
        pa_e, _, _, _, _ = evaluate_tensors(model, dev_pa[0], dev_pa[1], dev_pa[2])
        dev_eer = (la_e + pa_e) / 2.0
        
        print(f"  Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) | Loss: {running_loss/n_batches:.4f} | Alpha: {current_alpha:.3f} | Dev EER: {dev_eer*100:.2f}% (LA={la_e*100:.1f}%, PA={pa_e*100:.1f}%)", flush=True)
        
        if dev_eer < best_val_eer:
            best_val_eer = dev_eer
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    # Restore best checkpoint
    model.load_state_dict(best_weights)
    
    # Official Dev threshold calculation (strictly on development data)
    la_eer, _, la_auc, la_y, la_s = evaluate_tensors(model, dev_la[0], dev_la[1], dev_la[2])
    pa_eer, _, pa_auc, pa_y, pa_s = evaluate_tensors(model, dev_pa[0], dev_pa[1], dev_pa[2])
    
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
    comb_eer = (la_eer + pa_eer) / 2.0
    print(f"--> Dev Frozen Metrics: EER={comb_eer*100:.2f}% | AUC={comb_auc:.4f} | Selected Threshold={best_t:.4f} | Alpha={float(torch.sigmoid(model.alpha_logit).item()):.3f}", flush=True)
    
    # Save checkpoint
    os.makedirs("models", exist_ok=True)
    ckpt_path = f"models/{exp_name}.pth"
    torch.save({
        "model_state_dict": best_weights,
        "threshold": float(best_t),
        "dev_eer": float(comb_eer),
        "dev_auc": float(comb_auc),
        "la_eer": float(la_eer),
        "pa_eer": float(pa_eer),
        "alpha": float(torch.sigmoid(model.alpha_logit).item()),
        "config": config,
        "exp_name": exp_name
    }, ckpt_path)
    
    # Evaluate on Diagnostic Subsets (external 120 clips)
    diag_res = evaluate_diagnostic_subsets(model, best_t)
    print(f"--> Diagnostic Subsets (120 clips): AUC={diag_res['overall_auc']:.4f} | Human Rec={diag_res['human_recall']*100:.1f}% | Spoof Rec={diag_res['spoof_recall']*100:.1f}% | Bal Acc={diag_res['bal_acc']*100:.1f}%", flush=True)
    for k, v in diag_res['per_dataset'].items():
        print(f"    [{k}]: AUC={v['auc']:.4f}, Human Rec={v['human_recall']*100:.1f}%, Spoof Rec={v['spoof_recall']*100:.1f}%", flush=True)
        
    # Evaluate on Fresh Disjoint Test Split (Rule 6: 1000 fresh clips)
    fresh_test_res = evaluate_fresh_test_split(model, best_t)
    print(f"--> Fresh Held-Out Test Split (1,000 clips):", flush=True)
    print(f"    LA: AUC={fresh_test_res['LA']['auc']:.4f}, Human Rec={fresh_test_res['LA']['human_recall']*100:.1f}%, Spoof Rec={fresh_test_res['LA']['spoof_recall']*100:.1f}%", flush=True)
    print(f"    PA: AUC={fresh_test_res['PA']['auc']:.4f}, Human Rec={fresh_test_res['PA']['human_recall']*100:.1f}%, Spoof Rec={fresh_test_res['PA']['spoof_recall']*100:.1f}%", flush=True)
    print(f"    Combined: AUC={fresh_test_res['Combined']['auc']:.4f}, Human Rec={fresh_test_res['Combined']['human_recall']*100:.1f}%, Spoof Rec={fresh_test_res['Combined']['spoof_recall']*100:.1f}%", flush=True)
    
    return {
        "dev": {"eer": comb_eer, "auc": comb_auc, "la_eer": la_eer, "pa_eer": pa_eer, "threshold": best_t, "alpha": float(torch.sigmoid(model.alpha_logit).item())},
        "diagnostic_subsets": diag_res,
        "fresh_test": fresh_test_res
    }

if __name__ == "__main__":
    torch.set_num_threads(8)
    print(f"PyTorch CPU threads: {torch.get_num_threads()}", flush=True)
    
    # 1. Load balanced training data (all bonafide speakers + matching spoofs)
    def load_balanced_data(proto_path, cache_dir, seed=SEED):
        rng = random.Random(seed)
        bf_samples, sp_samples = [], []
        with open(proto_path, "r") as f:
            for line in f:
                p = line.strip().split()
                if not p: continue
                fid, lbl_str = p[1], p[4]
                path = os.path.join(cache_dir, f"{fid}.npz")
                if os.path.exists(path):
                    if lbl_str == 'bonafide': bf_samples.append((path, 0.0))
                    else: sp_samples.append((path, 1.0))
        # Match spoofs to bonafide count
        n_bf = len(bf_samples)
        sampled_sp = rng.sample(sp_samples, n_bf)
        all_samples = bf_samples + sampled_sp
        rng.shuffle(all_samples)
        return all_samples

    print("Loading training data...", flush=True)
    t0 = time.time()
    la_train = load_balanced_data("dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt", "dataset/cache/train")
    pa_train = load_balanced_data("dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt", "dataset/cache/train_pa")
    train_pool = la_train + pa_train
    random.Random(SEED).shuffle(train_pool)
    N_tr = len(train_pool)
    print(f"Total balanced training samples: {N_tr} (LA: {len(la_train)}, PA: {len(pa_train)})", flush=True)
    
    train_mels = torch.zeros((N_tr, 1, 128, 251), dtype=torch.float16)
    train_feats = torch.zeros((N_tr, 92), dtype=torch.float32)
    train_y = torch.zeros((N_tr, 1), dtype=torch.float32)
    
    for i, (path, lbl) in enumerate(train_pool):
        d = np.load(path)
        train_mels[i, 0] = torch.tensor(d['mel_db'], dtype=torch.float16)
        train_feats[i] = torch.tensor(d['acoustic_features'], dtype=torch.float32)
        train_y[i, 0] = lbl
    print(f"Training tensors preloaded in {time.time() - t0:.1f}s (~1.0 GB RAM)!", flush=True)
    
    # 2. Load balanced development data
    print("Loading development validation data...", flush=True)
    la_dev_samples = load_balanced_data("dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt", "dataset/cache/dev")
    pa_dev_samples = load_balanced_data("dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt", "dataset/cache/dev_pa")
    
    def to_tensors(samples):
        M = len(samples)
        m = torch.zeros((M, 1, 128, 251), dtype=torch.float16)
        f = torch.zeros((M, 92), dtype=torch.float32)
        y = torch.zeros((M, 1), dtype=torch.float32)
        for i, (p, lbl) in enumerate(samples):
            d = np.load(p)
            m[i, 0] = torch.tensor(d['mel_db'], dtype=torch.float16)
            f[i] = torch.tensor(d['acoustic_features'], dtype=torch.float32)
            y[i, 0] = lbl
        return m, f, y
        
    dev_la = to_tensors(la_dev_samples)
    dev_pa = to_tensors(pa_dev_samples)
    print(f"Dev data preloaded (LA={len(la_dev_samples)}, PA={len(pa_dev_samples)}) in {time.time() - t0:.1f}s!", flush=True)
    
    # 3. Controlled Factor Experiments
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
            "feat_noise_std": 0.08,       # Factor 2: Acoustic feature noise jitter
            "feat_dropout": 0.3,
            "weight_decay": 1e-4
        },
        "exp3_cnn_prioritized": {
            "init_alpha": 0.75,           # Factor 3: Prioritize CNN over sensitive MLP
            "freeze_alpha": True,         # Frozen 75% CNN / 25% MLP
            "aux_loss_weight": 0.5,
            "use_spec_augment": True,
            "feat_noise_std": 0.08,
            "feat_dropout": 0.3,
            "weight_decay": 1e-4
        }
    }
    
    results = {}
    for exp_name, exp_cfg in experiments.items():
        results[exp_name] = run_experiment(exp_name, exp_cfg, train_mels, train_feats, train_y, dev_la, dev_pa)
        
    os.makedirs("results", exist_ok=True)
    with open("results/controlled_experiments_fast_summary.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n" + "=" * 80, flush=True)
    print("ALL CONTROLLED FACTOR EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)
    print("Results saved to results/controlled_experiments_fast_summary.json", flush=True)
    print("=" * 80, flush=True)
