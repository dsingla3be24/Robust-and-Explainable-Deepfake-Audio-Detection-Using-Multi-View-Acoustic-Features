import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import defaultdict
import time
import json
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel

warnings.filterwarnings('ignore')

class LAPACachedDataset(Dataset):
    def __init__(self, la_cache_dir, pa_cache_dir, la_protocol, pa_protocol):
        self.samples = []
        self.groups = []
        expected_la = 0
        expected_pa = 0
        
        # Load LA
        with open(la_protocol, "r") as f:
            for line in f:
                if not line.strip(): continue
                expected_la += 1
                file_id = line.strip().split()[1]
                label_str = line.strip().split()[4]
                label = 0.0 if label_str == 'bonafide' else 1.0
                path = os.path.join(la_cache_dir, f"{file_id}.npz")
                if os.path.exists(path):
                    self.samples.append(path)
                    self.groups.append("LA_HUMAN" if label == 0.0 else "LA_FAKE")
                    
        # Load PA
        with open(pa_protocol, "r") as f:
            for line in f:
                if not line.strip(): continue
                expected_pa += 1
                file_id = line.strip().split()[1]
                label_str = line.strip().split()[4]
                label = 0.0 if label_str == 'bonafide' else 1.0
                path = os.path.join(pa_cache_dir, f"{file_id}.npz")
                if os.path.exists(path):
                    self.samples.append(path)
                    self.groups.append("PA_HUMAN" if label == 0.0 else "PA_FAKE")
                    
        if len(self.samples) < expected_la + expected_pa:
            raise ValueError(f"Incomplete caches for LAPA: Found {len(self.samples)} / {expected_la + expected_pa}")
            
        print(f"Preloading {len(self.samples)} samples into RAM for ultra-fast training...")
        self.mels = torch.zeros((len(self.samples), 1, 128, 251), dtype=torch.float32)
        self.feats = torch.zeros((len(self.samples), 92), dtype=torch.float32)
        self.labels = torch.zeros((len(self.samples), 1), dtype=torch.float32)
        
        for i, path in enumerate(self.samples):
            data = np.load(path)
            self.mels[i, 0] = torch.tensor(data['mel_db'], dtype=torch.float32)
            self.feats[i] = torch.tensor(data['acoustic_features'], dtype=torch.float32)
            self.labels[i, 0] = torch.tensor(data['label'], dtype=torch.float32)
        print("Preloading complete! Enjoy the 100x speedup.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.mels[idx], self.feats[idx], self.labels[idx], self.groups[idx]

def get_balanced_sampler(dataset):
    counts = defaultdict(int)
    for g in dataset.groups:
        counts[g] += 1
    
    weights = []
    for g in dataset.groups:
        weights.append(1.0 / counts[g])
        
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run 100 batch benchmark")
    parser.add_argument("--smoke-test", action="store_true", help="Run 5 batches for 1 epoch to test pipeline")
    parser.add_argument("--resume", action="store_true", help="Resume from best_model_path if it exists")
    args = parser.parse_args()

    # Verify PA cache has some files
    if not os.path.exists("dataset/cache/train_pa") or len(os.listdir("dataset/cache/train_pa")) < 100:
        print("PA Train cache is still generating. Cannot run benchmark or training yet.")
        sys.exit(1)

    print("Loading LAPA Combined Dataset...")
    dataset = LAPACachedDataset(
        "dataset/cache/train", "dataset/cache/train_pa",
        "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
    )
    
    sampler = get_balanced_sampler(dataset)
    loader = DataLoader(dataset, batch_size=256, sampler=sampler, num_workers=0, pin_memory=False)
    
    if args.benchmark:
        # (Omitted benchmark for brevity, since it's already done)
        print("Run without --benchmark to start full training.")
        import sys
        sys.exit(0)
        
    print("\nLoading LAPA Dev and Eval Datasets...")
    dev_dataset = LAPACachedDataset(
        "dataset/cache/dev", "dataset/cache/dev_pa",
        "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
    )
    
    # We can use the same dataset class but evaluate LA and PA separately by filtering in the evaluation loop,
    # or we can create separate loaders. Let's create separate datasets for LA and PA dev sets by feeding empty paths to the other.
    class SingleDomainDataset(Dataset):
        def __init__(self, cache_dir, protocol_path, domain):
            self.cache_dir = cache_dir
            self.domain = domain
            self.samples = []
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
                    if os.path.exists(cache_path):
                        self.samples.append((cache_path, label))
            if len(self.samples) < expected_count:
                raise ValueError(f"Incomplete caches for {domain}: Found {len(self.samples)}/{expected_count}")
                
            print(f"Preloading {domain} ({len(self.samples)} samples) into RAM...")
            self.mels = torch.zeros((len(self.samples), 1, 128, 251), dtype=torch.float32)
            self.feats = torch.zeros((len(self.samples), 92), dtype=torch.float32)
            self.labels = torch.zeros((len(self.samples), 1), dtype=torch.float32)
            for i, (path, label) in enumerate(self.samples):
                data = np.load(path)
                self.mels[i, 0] = torch.tensor(data['mel_db'], dtype=torch.float32)
                self.feats[i] = torch.tensor(data['acoustic_features'], dtype=torch.float32)
                self.labels[i, 0] = torch.tensor([label], dtype=torch.float32)
                
        def __len__(self): return len(self.samples)
        def __getitem__(self, idx):
            return self.mels[idx], self.feats[idx], self.labels[idx]

    dev_la_ds = SingleDomainDataset("dataset/cache/dev", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt", "LA")
    dev_pa_ds = SingleDomainDataset("dataset/cache/dev_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt", "PA")
    dev_la_loader = DataLoader(dev_la_ds, batch_size=256, shuffle=False, num_workers=0)
    dev_pa_loader = DataLoader(dev_pa_ds, batch_size=256, shuffle=False, num_workers=0)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = LateFusionModel(num_features=92).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    epochs = 1 if args.smoke_test else 15
    best_combined_eer = float('inf')
    best_threshold = 0.5
    patience = 4
    patience_counter = 0
    best_model_path = "fusion_model_v4_smoke_test.pth" if args.smoke_test else "fusion_model_v4_lapa.pth"
    
    from sklearn.metrics import roc_curve, confusion_matrix
    def compute_eer(y_true, y_scores):
        fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
        valid = np.isfinite(thresholds)
        if not np.any(valid): return 0.5, 0.5
        fpr, fnr, thresholds = fpr[valid], 1 - tpr[valid], thresholds[valid]
        idx = np.nanargmin(np.abs(fpr - fnr))
        return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])

    def evaluate_loop(model, dataloader, threshold=None):
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for i, (b_mels, b_feats, b_labels) in enumerate(dataloader):
                b_mels, b_feats = b_mels.to(device), b_feats.to(device)
                preds = model(b_mels, b_feats)
                all_labels.extend(b_labels.numpy().flatten())
                all_preds.extend(preds.cpu().numpy().flatten())
                if args.smoke_test and i >= 4:
                    break
        
        all_labels, all_preds = np.array(all_labels), np.array(all_preds)
        if len(np.unique(all_labels)) < 2: return 0.5, 0.5, 0.0, 0.0, 0.0, all_labels, all_preds
        eer, eer_thresh = compute_eer(all_labels, all_preds)
        active_thresh = threshold if threshold is not None else eer_thresh
        preds_binary = (all_preds >= active_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(all_labels, preds_binary, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        hter = (far + frr) / 2.0
        return eer, eer_thresh, far, frr, hter, all_labels, all_preds

    def get_shared_threshold(la_labels, la_preds, pa_labels, pa_preds):
        best_thresh, min_diff = 0.5, float('inf')
        la_neg, la_pos = la_preds[la_labels == 0], la_preds[la_labels == 1]
        pa_neg, pa_pos = pa_preds[pa_labels == 0], pa_preds[pa_labels == 1]
        for t in np.linspace(0, 1, 2000):
            la_far = np.mean(la_neg >= t) if len(la_neg) else 0
            la_frr = np.mean(la_pos < t) if len(la_pos) else 0
            pa_far = np.mean(pa_neg >= t) if len(pa_neg) else 0
            pa_frr = np.mean(pa_pos < t) if len(pa_pos) else 0
            diff = abs((la_far + pa_far)/2.0 - (la_frr + pa_frr)/2.0)
            if diff < min_diff:
                min_diff, best_thresh = diff, t
        return float(best_thresh)

    def evaluate_at_threshold(labels, preds, threshold):
        preds_binary = (preds >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds_binary, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        return far, frr, (far + frr) / 2.0

    if args.resume and os.path.exists(best_model_path):
        print(f"Resuming from checkpoint {best_model_path}...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        best_combined_eer = checkpoint['combined_eer']
        best_threshold = checkpoint['threshold']
        start_epoch = checkpoint.get('epoch', 0)
        
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        patience_counter = checkpoint.get('patience_counter', 0)
    else:
        start_epoch = 0
        patience_counter = 0

    print(f"\nStarting Training (V4 LAPA Combined Model) on device: {device}")
    print(f"Total Training Samples: {len(dataset)} | Batches per Epoch: {len(loader)}")
    for epoch in range(start_epoch, epochs):
        model.train()
        start = time.time()
        for i, (b_mels, b_feats, b_labels, _) in enumerate(loader):
            b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
            optimizer.zero_grad()
            preds = model(b_mels, b_feats)
            loss = criterion(preds, b_labels)
            loss.backward()
            optimizer.step()
            
            if (i+1) % 100 == 0:
                print(f"  Epoch {epoch+1} Batch {i+1}/{len(loader)} | Loss: {loss.item():.4f}", flush=True)
            if args.smoke_test and i >= 4:
                break
                
        # Evaluate on LA Dev and PA Dev
        la_eer, la_t, _, _, _, la_l, la_p = evaluate_loop(model, dev_la_loader)
        pa_eer, pa_t, _, _, _, pa_l, pa_p = evaluate_loop(model, dev_pa_loader)
        
        combined_eer = (la_eer + pa_eer) / 2.0
        shared_thresh = get_shared_threshold(la_l, la_p, pa_l, pa_p)
        
        # Calculate FAR/FRR/HTER at the shared threshold
        la_far, la_frr, la_hter = evaluate_at_threshold(la_l, la_p, shared_thresh)
        pa_far, pa_frr, pa_hter = evaluate_at_threshold(pa_l, pa_p, shared_thresh)
        
        epoch_time = time.time() - start
        
        print(f"\n=== Epoch {epoch+1} Completed in {epoch_time/60:.1f}m ===")
        print(f"  LA Dev -> EER: {la_eer*100:.2f}% (Domain Thresh: {la_t:.4f}) | Shared Thresh HTER: {la_hter*100:.2f}% (FAR: {la_far*100:.1f}%, FRR: {la_frr*100:.1f}%)")
        print(f"  PA Dev -> EER: {pa_eer*100:.2f}% (Domain Thresh: {pa_t:.4f}) | Shared Thresh HTER: {pa_hter*100:.2f}% (FAR: {pa_far*100:.1f}%, FRR: {pa_frr*100:.1f}%)")
        print(f"  Avg Combined Dev EER: {combined_eer*100:.2f}% | Selected Shared Threshold: {shared_thresh:.4f}")
        
        if combined_eer < best_combined_eer:
            best_combined_eer = combined_eer
            best_threshold = shared_thresh
            patience_counter = 0
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'threshold': best_threshold,
                'combined_eer': best_combined_eer,
                'la_eer': la_eer,
                'pa_eer': pa_eer,
                'patience_counter': patience_counter,
                'model_output_type': 'probability',
                'preprocessing': 'mel_db_128_acoustic_92'
            }
            torch.save(checkpoint, best_model_path)
            print("  [✓] New Best Combined EER! Model Saved.")
        else:
            patience_counter += 1
            print(f"  [!] No improvement. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("\nEarly Stopping triggered.")
                break

    print(f"\n--- Training Finished! Best Combined Dev EER: {best_combined_eer*100:.2f}%. Thresh: {best_threshold:.4f} ---")
    
    print("\n--- Smoke Test: Reloading Checkpoint ---")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_threshold = checkpoint['threshold']
    print("  [✓] Checkpoint reloaded successfully!")
    
    if args.smoke_test:
        print("Smoke test complete.")
        sys.exit(0)

    print("\n--- Verifying Eval Caches... ---")
    import os, time
    while True:
        try:
            # Simple check if all files exist and load correctly
            eval_la_ds = SingleDomainDataset("dataset/cache/eval", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt", "LA")
            eval_pa_ds = SingleDomainDataset("dataset/cache/eval_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt", "PA")
            break
        except Exception:
            print("Waiting for Eval Caches to finish generating in background...")
            time.sleep(10)
            
    print("\n--- Final Evaluation on Official Held-out Sets (Using Selected Threshold) ---")
    
    eval_la_ds = SingleDomainDataset("dataset/cache/eval", "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt", "LA")
    eval_pa_ds = SingleDomainDataset("dataset/cache/eval_pa", "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt", "PA")
    
    eval_la_loader = DataLoader(eval_la_ds, batch_size=128, shuffle=False, num_workers=0)
    eval_pa_loader = DataLoader(eval_pa_ds, batch_size=128, shuffle=False, num_workers=0)
    
    ela_eer, _, ela_far, ela_frr, ela_hter, _, _ = evaluate_loop(model, eval_la_loader, threshold=best_threshold)
    epa_eer, _, epa_far, epa_frr, epa_hter, _, _ = evaluate_loop(model, eval_pa_loader, threshold=best_threshold)
    
    print(f"LA Eval Set (using Threshold {best_threshold:.4f}):")
    print(f"  EER: {ela_eer*100:.2f}% | HTER: {ela_hter*100:.2f}% | FAR: {ela_far*100:.2f}% | FRR: {ela_frr*100:.2f}%")
    print(f"PA Eval Set (using Threshold {best_threshold:.4f}):")
    print(f"  EER: {epa_eer*100:.2f}% | HTER: {epa_hter*100:.2f}% | FAR: {epa_far*100:.2f}% | FRR: {epa_frr*100:.2f}%")
