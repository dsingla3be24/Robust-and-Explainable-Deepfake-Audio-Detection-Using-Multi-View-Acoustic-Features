import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_candidate_wav2vec2 import AudioSpoofClassifier

def train_and_save_balanced_candidate():
    print("=" * 80)
    print("TRAINING BALANCED SEPARATE CANDIDATE (MULTI-CORPUS REPLAY/SYNTH BALANCED)")
    print("=" * 80)
    
    emb_data = torch.load('dataset/cache_wav2vec2_multicorpus.pt', weights_only=False)
    X_tr = emb_data['train']['embeddings']
    y_tr = emb_data['train']['labels']
    tr_spoofs = emb_data['train']['spoof_types']

    X_dv = emb_data['dev']['embeddings']
    y_dv = emb_data['dev']['labels']
    dv_spoofs = emb_data['dev']['spoof_types']

    # Class/category weights: compensate replay under-representation in training embeddings
    weights = torch.ones(len(y_tr))
    for i, st in enumerate(tr_spoofs):
        if st == 'replay':
            weights[i] = 2.2
        elif st == 'synthesis':
            weights[i] = 1.2

    torch.manual_seed(42)
    np.random.seed(42)
    model = AudioSpoofClassifier(768, 256, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader(TensorDataset(X_tr, y_tr, weights), batch_size=32, shuffle=True)

    for epoch in range(25):
        model.train()
        for bx, by, bw in loader:
            optimizer.zero_grad()
            loss = nn.BCEWithLogitsLoss(weight=bw)(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()

    # Select threshold strictly on Development split
    with torch.no_grad():
        dv_probs = torch.sigmoid(model(X_dv)).numpy()
        
    y_dv_np = y_dv.numpy()
    synth_dv = [i for i, st in enumerate(dv_spoofs) if st == 'synthesis']
    replay_dv = [i for i, st in enumerate(dv_spoofs) if st == 'replay']
    human_dv = [i for i, l in enumerate(y_dv_np) if l == 0]

    best_ba, best_t = 0.0, 0.5
    for t in np.linspace(0.1, 0.9, 81):
        pred = (dv_probs >= t).astype(int)
        hr = np.mean(pred[human_dv] == 0)
        sr = np.mean(pred[y_dv_np == 1] == 1)
        ba = (hr + sr) / 2
        if ba > best_ba and hr >= 0.80 and sr >= 0.80:
            best_ba = ba
            best_t = float(t)

    pred_dv = (dv_probs >= best_t).astype(int)
    dv_hr = float(np.mean(pred_dv[human_dv] == 0))
    dv_sr = float(np.mean(pred_dv[y_dv_np == 1] == 1))
    dv_syn_r = float(np.mean(pred_dv[synth_dv] == 1))
    dv_rep_r = float(np.mean(pred_dv[replay_dv] == 1))
    dv_auc = float(roc_auc_score(y_dv_np, dv_probs))

    print(f"Optimal Dev Threshold: {best_t:.4f}")
    print(f"Dev Balanced Acc : {best_ba*100:.2f}% | AUC: {dv_auc:.4f}")
    print(f"Dev Human Recall : {dv_hr*100:.2f}% | Spoof Recall: {dv_sr*100:.2f}% (Synth: {dv_syn_r*100:.2f}%, Replay: {dv_rep_r*100:.2f}%)")

    # Save frozen checkpoint
    save_path = "models/candidate_v5_balanced.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 768,
        "hidden_dim": 256,
        "dropout": 0.2,
        "calibrated_threshold": best_t,
        "dev_metrics": {
            "balanced_accuracy": best_ba,
            "human_recall": dv_hr,
            "spoof_recall": dv_sr,
            "synthesis_recall": dv_syn_r,
            "replay_recall": dv_rep_r,
            "auc": dv_auc
        }
    }, save_path)
    print(f"Saved balanced candidate checkpoint to {save_path}")

if __name__ == "__main__":
    train_and_save_balanced_candidate()
