import os
import sys
sys.path.append('.')
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
from shared_utils import LateFusionModel

class SingleDomainDataset(Dataset):
    def __init__(self, cache_dir, protocol_path, domain):
        self.cache_dir = cache_dir
        self.domain = domain
        self.samples = []
        self.missing = []
        expected_count = 0
        with open(protocol_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                expected_count += 1
                file_id = parts[1]
                label_str = parts[-1]
                label = 1.0 if label_str == 'spoof' else 0.0
                cache_path = os.path.join(cache_dir, f"{file_id}.npz")
                audio_path = f"dataset/{domain}/{domain}/ASVspoof2019_{domain}_eval/flac/{file_id}.flac"
                self.samples.append((cache_path, label, file_id, audio_path))
                    
        print(f"Preloading Eval {domain} ({len(self.samples)} samples) into RAM...")
            
        self.mels = torch.zeros((len(self.samples), 1, 128, 251), dtype=torch.float32)
        self.feats = torch.zeros((len(self.samples), 92), dtype=torch.float32)
        self.labels = torch.zeros((len(self.samples), 1), dtype=torch.float32)
        
        from shared_utils import preprocess_and_extract
        import tqdm
        for i, (path, label, file_id, audio_path) in enumerate(tqdm.tqdm(self.samples, desc="Validating and Loading")):
            try:
                if not os.path.exists(path): raise FileNotFoundError("Missing cache file")
                data = np.load(path)
                mel_db = data['mel_db']
                ac = data['acoustic_features']
                if mel_db.shape != (128, 251): raise ValueError(f"Bad mel shape: {mel_db.shape}")
                if ac.shape != (92,): raise ValueError(f"Bad ac shape: {ac.shape}")
                if not np.isfinite(mel_db).all(): raise ValueError("Non-finite mel")
                if not np.isfinite(ac).all(): raise ValueError("Non-finite ac")
            except Exception as e:
                print(f"Rebuilding {file_id} due to {e}")
                mel_db, ac, _, _ = preprocess_and_extract(audio_path)
                np.savez_compressed(path, mel_db=mel_db, acoustic_features=ac)
            
            self.mels[i, 0] = torch.tensor(mel_db, dtype=torch.float32)
            self.feats[i] = torch.tensor(ac, dtype=torch.float32)
            self.labels[i, 0] = torch.tensor([label], dtype=torch.float32)
            
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        return self.mels[idx], self.feats[idx], self.labels[idx]

def detailed_eval(model, loader, threshold, device):
    all_labels = []
    all_fused = []
    all_cnn = []
    all_feat = []
    verified_first_batch = False
    
    with torch.no_grad():
        for mel, ac, labels in loader:
            mel, ac = mel.to(device), ac.to(device)
            fused = model(mel, ac)
            
            # Extract branch scores
            cnn_score = torch.sigmoid(model.cnn(mel))
            feat_score = torch.sigmoid(model.feature_model(ac))
            
            if not verified_first_batch:
                alpha = torch.sigmoid(model.alpha_logit)
                fused_manual = alpha * cnn_score + (1 - alpha) * feat_score
                assert torch.allclose(fused, fused_manual, atol=1e-5), f"Mismatch! Fused: {fused[0].item()}, Manual: {fused_manual[0].item()}"
                print("First batch manually verified: fused score == alpha * cnn + (1-alpha) * feat")
                verified_first_batch = True
            
            all_labels.extend(labels.numpy())
            all_fused.extend(fused.cpu().numpy())
            all_cnn.extend(cnn_score.cpu().numpy())
            all_feat.extend(feat_score.cpu().numpy())
            
    return np.array(all_labels), np.array(all_fused), np.array(all_cnn), np.array(all_feat)

def compute_metrics(name, labels, fused, cnn, feat, threshold):
    print(f"\n{'='*40}")
    print(f"--- {name} EVALUATION ---")
    
    total = len(labels)
    genuine = sum(labels == 0)
    spoof = sum(labels == 1)
    print(f"Total Recordings: {total} | Genuine (0): {genuine} | Spoof (1): {spoof}")
    
    preds = (fused >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    acc = accuracy_score(labels, preds)
    b_acc = balanced_accuracy_score(labels, preds)
    
    gen_recall = tn / (tn + fp)
    spf_recall = tp / (tp + fn)
    
    print(f"\nThreshold Performance (Threshold = {threshold:.4f}):")
    print(f"Accuracy: {acc*100:.2f}% | Balanced Accuracy: {b_acc*100:.2f}%")
    print(f"Genuine Recall (Specificity): {gen_recall*100:.2f}%")
    print(f"Spoof Recall (Sensitivity): {spf_recall*100:.2f}%")
    
    print(f"\nConfusion Matrix:")
    print(f"True Genuine (TN): {tn} | False Spoof (FP - Falsely flagged): {fp}")
    print(f"False Genuine (FN - Falsely accepted): {fn} | True Spoof (TP): {tp}")
    
    fused_auc = roc_auc_score(labels, fused)
    cnn_auc = roc_auc_score(labels, cnn)
    feat_auc = roc_auc_score(labels, feat)
    
    print(f"\nAUC Metrics:")
    print(f"Fused AUC: {fused_auc:.4f}")
    print(f"CNN-only AUC: {cnn_auc:.4f}")
    print(f"Feature-only AUC: {feat_auc:.4f}")
    print(f"{'='*40}")

if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = LateFusionModel(num_features=92).to(device)
    
    checkpoint = torch.load("fusion_model_v4_lapa.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    threshold = checkpoint['threshold']
    
    la_ds = SingleDomainDataset("dataset/cache/eval", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt", "LA")
    pa_ds = SingleDomainDataset("dataset/cache/eval_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt", "PA")
    
    la_loader = DataLoader(la_ds, batch_size=256, shuffle=False, num_workers=0)
    pa_loader = DataLoader(pa_ds, batch_size=256, shuffle=False, num_workers=0)
    
    la_labels, la_fused, la_cnn, la_feat = detailed_eval(model, la_loader, threshold, device)
    compute_metrics("LOGICAL ACCESS (LA)", la_labels, la_fused, la_cnn, la_feat, threshold)
    
    pa_labels, pa_fused, pa_cnn, pa_feat = detailed_eval(model, pa_loader, threshold, device)
    compute_metrics("PHYSICAL ACCESS (PA)", pa_labels, pa_fused, pa_cnn, pa_feat, threshold)
