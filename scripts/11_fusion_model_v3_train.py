import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import os
import warnings
from sklearn.metrics import roc_auc_score, confusion_matrix
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract

warnings.filterwarnings('ignore')

def compute_eer(labels, scores):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    return eer, eer_threshold

class FusionDatasetV3(Dataset):
    def __init__(self, protocol_file, audio_dir):
        self.audio_dir = audio_dir
        self.files = []
        self.labels = []
        with open(protocol_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                file_id = parts[1]
                label_str = parts[4]
                label = 0.0 if label_str == 'bonafide' else 1.0 # 0=Human, 1=Fake
                self.files.append(f"{file_id}.flac")
                self.labels.append(label)
        
        # SANITY CHECK: Keep 25 human, 25 fake
        bonafide_idx = [i for i, l in enumerate(self.labels) if l == 0.0][:25]
        fake_idx = [i for i, l in enumerate(self.labels) if l == 1.0][:25]
        subset_idx = bonafide_idx + fake_idx
        self.files = [self.files[i] for i in subset_idx]
        self.labels = [self.labels[i] for i in subset_idx]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        audio_path = os.path.join(self.audio_dir, self.files[idx])
        mel_db, acoustic_features, y_padded, sr = preprocess_and_extract(audio_path=audio_path)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        acoustic_tensor = torch.tensor(acoustic_features, dtype=torch.float32)
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return mel_tensor, acoustic_tensor, label_tensor

if __name__ == "__main__":
    print("🔥 STARTING FUSION V3 (WITH SHARED PREPROCESSING & DEV LOOP) 🔥\n")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    train_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    train_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
    train_dataset = FusionDatasetV3(train_protocol, train_audio_dir)
    
    labels = np.array(train_dataset.labels)
    class_counts = np.bincount(labels.astype(int))
    weight_per_class = 1.0 / class_counts
    sample_weights = np.array([weight_per_class[int(l)] for l in labels])
    sample_weights = torch.from_numpy(sample_weights)
    
    train_sampler = WeightedRandomSampler(sample_weights, num_samples=50, replacement=True)
    train_dataloader = DataLoader(train_dataset, batch_size=10, sampler=train_sampler)
    
    dev_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
    dev_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_dev/flac"
    dev_dataset = FusionDatasetV3(dev_protocol, dev_audio_dir)
    dev_dataloader = DataLoader(dev_dataset, batch_size=10, shuffle=False)
    
    model = LateFusionModel(num_features=92).to(device)
    loss_function = nn.BCELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    os.makedirs("models", exist_ok=True)
    best_loss = float('inf')
    epochs = 1
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        model.train()
        train_loss = 0
        for batch_idx, (b_mels, b_feats, b_labels) in enumerate(train_dataloader):
            b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
            optimizer.zero_grad()
            predictions = model(b_mels, b_feats)
            loss = loss_function(predictions, b_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            if batch_idx % 25 == 0:
                print(f"   Batch {batch_idx}/{len(train_dataloader)} | Train Loss: {loss.item():.4f}")
        
        # Development Evaluation
        model.eval()
        dev_loss = 0
        all_labels = []
        all_preds_fused = []
        all_preds_cnn = []
        all_preds_feat = []
        with torch.no_grad():
            for batch_idx, (b_mels, b_feats, b_labels) in enumerate(dev_dataloader):
                b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
                
                cnn_logit = model.cnn(b_mels)
                feat_logit = model.feature_model(b_feats)
                p_cnn = torch.sigmoid(cnn_logit)
                p_feat = torch.sigmoid(feat_logit)
                alpha = torch.sigmoid(model.alpha_logit)
                predictions = alpha * p_cnn + (1 - alpha) * p_feat
                
                loss = loss_function(predictions, b_labels)
                dev_loss += loss.item()
                
                all_labels.extend(b_labels.cpu().numpy().flatten())
                all_preds_fused.extend(predictions.cpu().numpy().flatten())
                all_preds_cnn.extend(p_cnn.cpu().numpy().flatten())
                all_preds_feat.extend(p_feat.cpu().numpy().flatten())
                
                # Dev loop processes full dev set which is 50 clips. No need to break.
                
        all_labels = np.array(all_labels)
        all_preds_fused = np.array(all_preds_fused)
        all_preds_cnn = np.array(all_preds_cnn)
        all_preds_feat = np.array(all_preds_feat)
        
        avg_dev_loss = dev_loss / (batch_idx + 1)
        roc_auc_fused = roc_auc_score(all_labels, all_preds_fused)
        roc_auc_cnn = roc_auc_score(all_labels, all_preds_cnn)
        roc_auc_feat = roc_auc_score(all_labels, all_preds_feat)
        eer, eer_thresh = compute_eer(all_labels, all_preds_fused)
        
        preds_binary = (all_preds_fused >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(all_labels, preds_binary).ravel()
        human_recall = tn / (tn + fp + 1e-9)
        fake_recall = tp / (tp + fn + 1e-9)
        
        print(f"*** Epoch {epoch+1} Completed ***")
        print(f"Train Loss: {train_loss/len(train_dataloader):.4f} | Dev Loss: {avg_dev_loss:.4f}")
        print(f"Dev ROC-AUC -> Fused: {roc_auc_fused:.4f} | CNN alone: {roc_auc_cnn:.4f} | Feat alone: {roc_auc_feat:.4f}")
        print(f"Dev EER (Fused): {eer:.4f} | Human Recall: {human_recall:.4f} | Fake Recall: {fake_recall:.4f}")
        
        if avg_dev_loss < best_loss:
            best_loss = avg_dev_loss
            final_path = "models/fusion_model_v3.pth"
            torch.save(model.state_dict(), final_path)
            print(f"-> Saved new best model to {final_path}")
            
    print(f"\n✅ Fusion V3 Training Complete!")
