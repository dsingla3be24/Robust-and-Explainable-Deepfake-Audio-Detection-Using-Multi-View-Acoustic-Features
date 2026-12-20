import os
import sys
import glob
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, CONFIG, FEATURE_NAMES

import warnings
warnings.filterwarnings('ignore')

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    
    valid = np.isfinite(thresholds)
    if not np.any(valid):
        return 0.5, 0.5 # fallback for completely degenerate cases
        
    fpr = fpr[valid]
    fnr = 1 - tpr[valid]
    thresholds = thresholds[valid]
    
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer_approx = (fpr[idx] + fnr[idx]) / 2.0
    thresh = thresholds[idx]
    return float(eer_approx), float(thresh)

class CachedDataset(Dataset):
    def __init__(self, cache_dir):
        self.files = glob.glob(os.path.join(cache_dir, "*.npz"))
        self.labels = []
        
        # Pre-load labels for balancing
        for f in self.files:
            try:
                lbl = float(np.load(f, mmap_mode='r')['label'])
                self.labels.append(lbl)
            except Exception:
                self.labels.append(1.0) # Fallback to Fake if unreadable during init
        
    def __len__(self):
        return len(self.files)
        
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        mel_db = data['mel_db']
        feats = data['acoustic_features']
        label = data['label']
        
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        feats_tensor = torch.tensor(feats, dtype=torch.float32)
        label_tensor = torch.tensor([float(label)], dtype=torch.float32)
        return mel_tensor, feats_tensor, label_tensor

def get_balanced_sampler(dataset):
    class_counts = [0, 0]
    for lbl in dataset.labels: class_counts[int(lbl)] += 1
    
    if class_counts[0] == 0 or class_counts[1] == 0:
        print("⚠️ Warning: Partition is missing one class entirely. Sampler not created.")
        return None
        
    weights = [1.0 / class_counts[0], 1.0 / class_counts[1]]
    sample_weights = np.array([weights[int(lbl)] for lbl in dataset.labels])
    sample_weights = torch.from_numpy(sample_weights)
    return WeightedRandomSampler(sample_weights, num_samples=len(dataset), replacement=True)

def evaluate_loop(model, dataloader, device, loss_function, threshold=None):
    model.eval()
    total_loss = 0
    all_labels, all_preds_fused, all_preds_cnn, all_preds_feat = [], [], [], []
    
    with torch.no_grad():
        for b_mels, b_feats, b_labels in dataloader:
            b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
            
            cnn_logit = model.cnn(b_mels)
            feat_logit = model.feature_model(b_feats)
            p_cnn = torch.sigmoid(cnn_logit)
            p_feat = torch.sigmoid(feat_logit)
            alpha = torch.sigmoid(model.alpha_logit)
            predictions = alpha * p_cnn + (1 - alpha) * p_feat
            
            loss = loss_function(predictions, b_labels)
            total_loss += loss.item()
            
            all_labels.extend(b_labels.cpu().numpy().flatten())
            all_preds_fused.extend(predictions.cpu().numpy().flatten())
            all_preds_cnn.extend(p_cnn.cpu().numpy().flatten())
            all_preds_feat.extend(p_feat.cpu().numpy().flatten())
            
    all_labels = np.array(all_labels)
    all_preds_fused = np.array(all_preds_fused)
    all_preds_cnn = np.array(all_preds_cnn)
    all_preds_feat = np.array(all_preds_feat)
    
    avg_loss = total_loss / len(dataloader)
    roc_auc_fused = roc_auc_score(all_labels, all_preds_fused)
    roc_auc_cnn = roc_auc_score(all_labels, all_preds_cnn)
    roc_auc_feat = roc_auc_score(all_labels, all_preds_feat)
    eer, eer_thresh = compute_eer(all_labels, all_preds_fused)
    
    active_thresh = threshold if threshold is not None else eer_thresh
    preds_binary = (all_preds_fused >= active_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds_binary).ravel()
    human_recall = tn / (tn + fp + 1e-9)
    fake_recall = tp / (tp + fn + 1e-9)
    
    return {
        'loss': avg_loss,
        'roc_auc_fused': roc_auc_fused,
        'roc_auc_cnn': roc_auc_cnn,
        'roc_auc_feat': roc_auc_feat,
        'eer': eer,
        'eer_thresh': eer_thresh,
        'human_recall': human_recall,
        'fake_recall': fake_recall,
        'confusion': (tn, fp, fn, tp)
    }

def extract_shap_background(dataset, sample_size=100):
    feats_list = []
    # Try to grab a balanced background representing both real and fake
    indices = np.random.choice(len(dataset), size=sample_size*2, replace=False)
    for idx in indices:
        _, feat, _ = dataset[idx]
        feats_list.append(feat.unsqueeze(0))
        if len(feats_list) >= sample_size:
            break
    if len(feats_list) == 0:
        return torch.zeros((1, 92))
    return torch.cat(feats_list, dim=0)

def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    train_cache = "dataset/cache/train"
    dev_cache = "dataset/cache/dev"
    eval_cache = "dataset/cache/eval"
    
    if not os.path.exists(train_cache) or len(os.listdir(train_cache)) < 2:
        print("Caches empty! Run 12_cache_features.py first.")
        return
        
    print("Loading datasets...")
    train_dataset = CachedDataset(train_cache)
    dev_dataset = CachedDataset(dev_cache)
    eval_dataset = CachedDataset(eval_cache)
    
    train_sampler = get_balanced_sampler(train_dataset)
    
    # Balanced train, Unbalanced Full Dev/Eval
    train_dataloader = DataLoader(train_dataset, batch_size=32, sampler=train_sampler) if train_sampler else DataLoader(train_dataset, batch_size=32, shuffle=True)
    dev_dataloader = DataLoader(dev_dataset, batch_size=32, shuffle=False)
    eval_dataloader = DataLoader(eval_dataset, batch_size=32, shuffle=False)
    
    model = LateFusionModel(num_features=CONFIG['acoustic_features_count']).to(device)
    loss_function = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    epochs = 8
    best_loss = float('inf')
    best_threshold = 0.5
    checkpoint_path = "models/fusion_model_v3_full.pth"
    metadata_path = "models/fusion_model_v3_full_metadata.json"
    shap_bg_path = "models/fusion_model_v3_shap_bg.pt"
    
    os.makedirs("models", exist_ok=True)
    
    print("\n🔥 STARTING CACHED FUSION V3 TRAINING 🔥")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for b_mels, b_feats, b_labels in train_dataloader:
            b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
            
            optimizer.zero_grad()
            predictions = model(b_mels, b_feats)
            loss = loss_function(predictions, b_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        metrics = evaluate_loop(model, dev_dataloader, device, loss_function)
        
        print(f"\n--- Epoch {epoch+1} Completed ---")
        print(f"Train Loss: {train_loss/len(train_dataloader):.4f} | Dev Loss: {metrics['loss']:.4f}")
        print(f"Dev ROC-AUC -> Fused: {metrics['roc_auc_fused']:.4f} | CNN: {metrics['roc_auc_cnn']:.4f} | Feat: {metrics['roc_auc_feat']:.4f}")
        print(f"Dev EER: {metrics['eer']:.4f} (Calculated Threshold: {metrics['eer_thresh']:.4f})")
        print(f"Human Recall: {metrics['human_recall']:.4f} | Fake Recall: {metrics['fake_recall']:.4f}")
        
        if metrics['loss'] < best_loss:
            best_loss = metrics['loss']
            best_threshold = metrics['eer_thresh']
            torch.save(model.state_dict(), checkpoint_path)
            
            # Save SHAP background from training distribution
            bg_tensor = extract_shap_background(train_dataset, sample_size=100)
            torch.save(bg_tensor, shap_bg_path)
            
            # Save Config Metadata
            with open(metadata_path, "w") as f:
                json.dump({
                    "best_dev_loss": best_loss,
                    "selected_threshold": float(best_threshold),
                    "epoch": epoch+1,
                    "config": CONFIG,
                    "feature_names": FEATURE_NAMES
                }, f)
            print(f"-> Saved new best model & metadata to {checkpoint_path}")
            
    print("\n🎯 STARTING UNTOUCHED EVALUATION 🎯")
    # Load best model
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    eval_metrics = evaluate_loop(model, eval_dataloader, device, loss_function, threshold=best_threshold)
    
    tn, fp, fn, tp = eval_metrics['confusion']
    
    print(f"\n=== FINAL EVALUATION REPORT ===")
    print(f"Frozen Threshold Used: {best_threshold:.4f}")
    print(f"Eval ROC-AUC -> Fused: {eval_metrics['roc_auc_fused']:.4f} | CNN: {eval_metrics['roc_auc_cnn']:.4f} | Feat: {eval_metrics['roc_auc_feat']:.4f}")
    print(f"Eval EER: {eval_metrics['eer']:.4f}")
    print(f"Eval Human Recall (TN/(TN+FP)): {eval_metrics['human_recall']:.4f}")
    print(f"Eval Fake Recall (TP/(TP+FN)): {eval_metrics['fake_recall']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"True Humans (TN): {tn} | False Fakes (FP): {fp}")
    print(f"False Humans (FN): {fn} | True Fakes (TP): {tp}")

if __name__ == "__main__":
    main()
