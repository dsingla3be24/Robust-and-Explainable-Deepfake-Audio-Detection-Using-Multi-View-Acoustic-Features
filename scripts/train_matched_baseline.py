import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract

def evaluate_predictions(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    human_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    spoof_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    missed_spoof_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    balanced_acc = (human_recall + spoof_recall) / 2.0
    
    try:
        auc = roc_auc_score(y_true, y_probs)
    except Exception:
        auc = 0.5
        
    return {
        "human_recall": float(human_recall),
        "spoof_recall": float(spoof_recall),
        "false_alarm_rate": float(false_alarm_rate),
        "missed_spoof_rate": float(missed_spoof_rate),
        "balanced_accuracy": float(balanced_acc),
        "auc": float(auc),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }

def cache_baseline_features():
    print("=" * 80)
    print("EXTRACTING MATCHED BASELINE FEATURES (CNN SPECTROGRAM + 92 ACOUSTIC FEATURES)")
    print("=" * 80)
    
    manifest_path = "dataset/multi_corpus_manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
        
    samples = manifest["samples"]
    cache_path = "dataset/cache_baseline_features.pt"
    
    if os.path.exists(cache_path):
        print(f"Loading cached baseline features from {cache_path}...")
        return torch.load(cache_path, weights_only=False)
        
    splits = {"train": {}, "dev": {}, "untouched_test": {}}
    
    import concurrent.futures as cf
    
    def extract_single(s):
        p = s["audio_path"]
        if not os.path.exists(p):
            return None
        try:
            mel_db, acoustic_features, _, _ = preprocess_and_extract(p)
            return (mel_db, acoustic_features, s["label"], s["spoof_type"], s["dataset"], s["sample_id"])
        except Exception:
            return None

    for sp in ["train", "dev", "untouched_test"]:
        sp_samples = [s for s in samples if s["split"] == sp]
        print(f"Extracting features for split '{sp}' ({len(sp_samples)} samples in parallel)...")
        
        specs, feats, labels, spoofs, datasets, ids = [], [], [], [], [], []
        
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(extract_single, s) for s in sp_samples]
            for f in cf.as_completed(futs):
                res = f.result()
                if res is not None:
                    specs.append(res[0])
                    feats.append(res[1])
                    labels.append(res[2])
                    spoofs.append(res[3])
                    datasets.append(res[4])
                    ids.append(res[5])
                    
        print(f"  [{sp}] Extracted {len(specs)}/{len(sp_samples)} samples")
                
        splits[sp] = {
            "specs": torch.tensor(np.array(specs), dtype=torch.float32),
            "feats": torch.tensor(np.array(feats), dtype=torch.float32),
            "labels": torch.tensor(np.array(labels), dtype=torch.float32),
            "spoof_types": spoofs,
            "datasets": datasets,
            "sample_ids": ids
        }
        
    torch.save(splits, cache_path)
    print(f"Saved baseline features cache to {cache_path}")
    return splits

def train_matched_baseline():
    print("=" * 80)
    print("TRAINING MATCHED BASELINE (LATE FUSION CNN + MLP)")
    print("=" * 80)
    
    torch.manual_seed(20261011)
    np.random.seed(20261011)
    
    data = cache_baseline_features()
    
    X_train_spec = data["train"]["specs"]
    X_train_feat = data["train"]["feats"]
    y_train = data["train"]["labels"]
    
    X_dev_spec = data["dev"]["specs"]
    X_dev_feat = data["dev"]["feats"]
    y_dev = data["dev"]["labels"]
    
    print(f"Loaded Train: {len(y_train)} samples | Dev: {len(y_dev)} samples")
    
    train_dataset = TensorDataset(X_train_spec, X_train_feat, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    model = LateFusionModel(num_features=92)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
    
    best_dev_auc = 0.0
    best_state = None
    best_epoch = 0
    history = []
    
    epochs = 30
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bspec, bfeat, by in train_loader:
            optimizer.zero_grad()
            p_fused = model(bspec, bfeat).squeeze(-1)
            loss = criterion(p_fused, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
            
        scheduler.step()
        train_loss = total_loss / len(y_train)
        
        # Dev evaluation
        model.eval()
        with torch.no_grad():
            dev_probs = model(X_dev_spec, X_dev_feat).squeeze(-1).cpu().numpy()
            
        y_dev_np = y_dev.cpu().numpy()
        dev_metrics = evaluate_predictions(y_dev_np, dev_probs, threshold=0.5)
        dev_auc = dev_metrics["auc"]
        
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_auc": dev_auc,
            "dev_bacc": dev_metrics["balanced_accuracy"]
        })
        
        if dev_auc > best_dev_auc:
            best_dev_auc = dev_auc
            best_state = model.state_dict().copy()
            best_epoch = epoch
            
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Dev AUC: {dev_auc:.4f} | Dev BAcc: {dev_metrics['balanced_accuracy']:.4f}")
            
    print(f"\nBaseline Training Complete. Best Dev AUC: {best_dev_auc:.4f} at epoch {best_epoch}")
    
    model.load_state_dict(best_state)
    model.eval()
    
    # Threshold calibration on dev
    with torch.no_grad():
        dev_probs = model(X_dev_spec, X_dev_feat).squeeze(-1).cpu().numpy()
        
    thresholds = np.linspace(0.05, 0.95, 181)
    best_tau = 0.5
    best_bacc = 0.0
    best_tau_metrics = None
    
    for tau in thresholds:
        m = evaluate_predictions(y_dev_np, dev_probs, threshold=tau)
        if m["balanced_accuracy"] > best_bacc:
            best_bacc = m["balanced_accuracy"]
            best_tau = tau
            best_tau_metrics = m
            
    print(f"Matched Baseline Optimal Dev Threshold: {best_tau:.4f}")
    print(f"  Dev Human Recall : {best_tau_metrics['human_recall']*100:.2f}%")
    print(f"  Dev Spoof Recall : {best_tau_metrics['spoof_recall']*100:.2f}%")
    print(f"  Dev Balanced Acc : {best_tau_metrics['balanced_accuracy']*100:.2f}%")
    print(f"  Dev AUC          : {best_tau_metrics['auc']:.4f}")
    
    os.makedirs("models", exist_ok=True)
    baseline_save_path = "models/matched_baseline_latefusion.pth"
    torch.save({
        "model_state_dict": best_state,
        "calibrated_threshold": float(best_tau),
        "best_epoch": int(best_epoch),
        "dev_metrics": best_tau_metrics
    }, baseline_save_path)
    print(f"Saved matched baseline to {baseline_save_path}")
    
    with open("results/matched_baseline_training_summary.json", "w") as f:
        json.dump({
            "model_architecture": "LateFusionModel(SpectrogramCNN + VoiceFeatureModel 92-dim)",
            "calibrated_threshold": float(best_tau),
            "best_epoch": int(best_epoch),
            "dev_metrics": best_tau_metrics,
            "history": history
        }, f, indent=2)

if __name__ == "__main__":
    train_matched_baseline()
