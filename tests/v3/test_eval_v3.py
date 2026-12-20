import os
import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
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
        if not os.path.exists(protocol_path):
            print(f"[SKIP] Protocol path not found: {protocol_path}")
            return
        with open(protocol_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                expected_count += 1
                file_id = parts[1]
                label_str = parts[-1]
                label = 1.0 if label_str == 'spoof' else 0.0
                cache_path = os.path.join(cache_dir, f"{file_id}.npz")
                audio_path = os.path.join(BASE_DIR, f"dataset/{domain}/{domain}/ASVspoof2019_{domain}_eval/flac/{file_id}.flac")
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
            
    all_labels = np.array(all_labels).flatten()
    all_fused = np.array(all_fused).flatten()
    preds = (all_fused >= threshold).astype(int)
    
    auc = roc_auc_score(all_labels, all_fused)
    acc = accuracy_score(all_labels, preds)
    bal_acc = balanced_accuracy_score(all_labels, preds)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel()
    
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    hter = (far + frr) / 2.0
    
    # Calculate EER
    fpr_arr = []
    tpr_arr = []
    thresholds = np.linspace(0, 1, 1000)
    for t in thresholds:
        p = (all_fused >= t).astype(int)
        _, fp_t, fn_t, tp_t = confusion_matrix(all_labels, p, labels=[0, 1]).ravel()
        tn_t = len(all_labels) - (fp_t + fn_t + tp_t)
        fpr_arr.append(fp_t / (fp_t + tn_t) if (fp_t + tn_t) > 0 else 0.0)
        tpr_arr.append(tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0)
        
    fpr_arr = np.array(fpr_arr)
    fnr_arr = 1 - np.array(tpr_arr)
    eer_idx = np.nanargmin(np.abs(fpr_arr - fnr_arr))
    eer = (fpr_arr[eer_idx] + fnr_arr[eer_idx]) / 2.0
    
    return {
        "auc": auc, "acc": acc, "bal_acc": bal_acc,
        "far": far, "frr": frr, "hter": hter, "eer": eer,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Running V3 Evaluation on device: {device}")
    
    # Load V3 Model
    model = LateFusionModel(num_features=92).to(device)
    # V3 checkpoint
    model_path = os.path.join(BASE_DIR, "models", "fusion_model_v3_full.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, "fusion_model_v3_full.pth")
    print(f"Loading {model_path}...")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    threshold = 0.6277
    print(f"Using Frozen V3 Threshold: {threshold}")
    
    print("\n--- Starting Evaluation ---")
    
    la_eval = SingleDomainDataset(
        os.path.join(BASE_DIR, "dataset/cache/eval"),
        os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"),
        "LA"
    )
    la_loader = DataLoader(la_eval, batch_size=256, shuffle=False)

    
    print("\nEvaluating V3 on LA Eval Set...")
    la_metrics = detailed_eval(model, la_loader, threshold, device)
    
    # Free RAM before loading PA
    del la_eval
    del la_loader
    import gc
    gc.collect()
    
    pa_eval = SingleDomainDataset(
        os.path.join(BASE_DIR, "dataset/cache/eval_pa"),
        os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt"),
        "PA"
    )
    pa_loader = DataLoader(pa_eval, batch_size=256, shuffle=False)

    
    print("\nEvaluating V3 on PA Eval Set...")
    pa_metrics = detailed_eval(model, pa_loader, threshold, device)
    
    print("\n================ V3 FINAL TEST RESULTS ================")
    print("LA EVAL:")
    print(f"  EER: {la_metrics['eer']*100:.2f}%")
    print(f"  HTER: {la_metrics['hter']*100:.2f}% (FAR: {la_metrics['far']*100:.2f}%, FRR: {la_metrics['frr']*100:.2f}%)")
    print(f"  AUC: {la_metrics['auc']:.4f}")
    
    print("\nPA EVAL:")
    print(f"  EER: {pa_metrics['eer']*100:.2f}%")
    print(f"  HTER: {pa_metrics['hter']*100:.2f}% (FAR: {pa_metrics['far']*100:.2f}%, FRR: {pa_metrics['frr']*100:.2f}%)")
    print(f"  AUC: {pa_metrics['auc']:.4f}")
    
    print("\nCOMBINED AVERAGE EER:", (la_metrics['eer'] + pa_metrics['eer']) / 2.0 * 100, "%")
    print("=====================================================")
