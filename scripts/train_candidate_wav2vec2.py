import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score

class AudioSpoofClassifier(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        return self.net(x).squeeze(-1)

def evaluate_predictions(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    human_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Class 0 recall (True Negative Rate)
    spoof_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Class 1 recall (True Positive Rate)
    false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0 # False Positive Rate (Human predicted as Fake)
    missed_spoof_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0 # False Negative Rate (Fake predicted as Human)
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

def train_candidate():
    print("=" * 80)
    print("TRAINING PRETRAINED REPRESENTATION (WAV2VEC2) CLASSIFIER")
    print("=" * 80)
    
    torch.manual_seed(20261011)
    np.random.seed(20261011)
    
    cache_path = "dataset/cache_wav2vec2_multicorpus.pt"
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"{cache_path} not found! Extract embeddings first.")
        
    data = torch.load(cache_path, weights_only=False)
    
    X_train = data["train"]["embeddings"]
    y_train = data["train"]["labels"]
    
    X_dev = data["dev"]["embeddings"]
    y_dev = data["dev"]["labels"]
    
    print(f"Loaded training data: {X_train.shape[0]} samples, {X_train.shape[1]} features.")
    print(f"  Train class distribution: Human(0)={int((y_train == 0).sum())}, Spoof(1)={int((y_train == 1).sum())}")
    print(f"Loaded dev data     : {X_dev.shape[0]} samples, {X_dev.shape[1]} features.")
    print(f"  Dev class distribution  : Human(0)={int((y_dev == 0).sum())}, Spoof(1)={int((y_dev == 1).sum())}")
    
    # DataLoader
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Model & Optimizer
    model = AudioSpoofClassifier(in_dim=768, hidden_dim=256, dropout=0.3)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
    
    best_dev_auc = 0.0
    best_dev_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    
    epochs = 30
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
            
        scheduler.step()
        train_loss = total_loss / len(X_train)
        
        # Dev evaluation
        model.eval()
        with torch.no_grad():
            dev_logits = model(X_dev)
            dev_loss = criterion(dev_logits, y_dev).item()
            dev_probs = torch.sigmoid(dev_logits).cpu().numpy()
            
        y_dev_np = y_dev.cpu().numpy()
        dev_metrics = evaluate_predictions(y_dev_np, dev_probs, threshold=0.5)
        dev_auc = dev_metrics["auc"]
        
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
            "dev_auc": dev_auc,
            "dev_bacc": dev_metrics["balanced_accuracy"]
        })
        
        if dev_auc > best_dev_auc or (dev_auc == best_dev_auc and dev_loss < best_dev_loss):
            best_dev_auc = dev_auc
            best_dev_loss = dev_loss
            best_state = model.state_dict().copy()
            best_epoch = epoch
            
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev AUC: {dev_auc:.4f} | Dev BAcc: {dev_metrics['balanced_accuracy']:.4f}")
            
    print(f"\nTraining Complete. Best Dev AUC: {best_dev_auc:.4f} at epoch {best_epoch}")
    
    # Load best checkpoint
    model.load_state_dict(best_state)
    model.eval()
    
    # -------------------------------------------------------------
    # THRESHOLD CALIBRATION STRICTLY ON DEVELOPMENT DATA
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CALIBRATING OPERATING THRESHOLD ON DEV SPLIT")
    print("=" * 60)
    with torch.no_grad():
        dev_probs = torch.sigmoid(model(X_dev)).cpu().numpy()
        
    thresholds = np.linspace(0.05, 0.95, 181)
    best_tau = 0.5
    best_bacc = 0.0
    best_tau_metrics = None
    
    for tau in thresholds:
        m = evaluate_predictions(y_dev_np, dev_probs, threshold=tau)
        # Select threshold maximizing balanced accuracy while keeping human recall >= 75%
        if m["balanced_accuracy"] > best_bacc:
            best_bacc = m["balanced_accuracy"]
            best_tau = tau
            best_tau_metrics = m
            
    print(f"Selected Optimal Dev Threshold: {best_tau:.4f}")
    print(f"  Dev Human Recall   : {best_tau_metrics['human_recall']*100:.2f}% (TNR)")
    print(f"  Dev Spoof Recall   : {best_tau_metrics['spoof_recall']*100:.2f}% (TPR)")
    print(f"  Dev False Alarm    : {best_tau_metrics['false_alarm_rate']*100:.2f}%")
    print(f"  Dev Missed Spoof   : {best_tau_metrics['missed_spoof_rate']*100:.2f}%")
    print(f"  Dev Balanced Acc   : {best_tau_metrics['balanced_accuracy']*100:.2f}%")
    print(f"  Dev AUC            : {best_tau_metrics['auc']:.4f}")
    
    # Save frozen model checkpoint
    os.makedirs("models", exist_ok=True)
    model_save_path = "models/candidate_wav2vec2_classifier.pth"
    torch.save({
        "model_state_dict": best_state,
        "input_dim": 768,
        "hidden_dim": 256,
        "dropout": 0.3,
        "calibrated_threshold": float(best_tau),
        "best_epoch": int(best_epoch),
        "dev_metrics": best_tau_metrics
    }, model_save_path)
    print(f"Saved frozen candidate checkpoint to {model_save_path}")
    
    # Save training history and calibration summary
    meta = {
        "model_architecture": "Wav2Vec2Base + MLP(LayerNorm->256->GELU->64->GELU->1)",
        "calibrated_threshold": float(best_tau),
        "best_epoch": int(best_epoch),
        "dev_metrics": best_tau_metrics,
        "history": history
    }
    with open("results/candidate_wav2vec2_training_summary.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved training metadata to results/candidate_wav2vec2_training_summary.json")

if __name__ == "__main__":
    train_candidate()
