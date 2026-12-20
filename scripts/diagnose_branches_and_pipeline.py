import os
import sys
import json
import csv
import torch
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import LateFusionModel, preprocess_and_extract, FEATURE_NAMES, CONFIG

def run_diagnosis():
    print("=== STEP 1 & 2: PIPELINE, DECODING & BRANCH-LEVEL DIAGNOSIS ===")
    
    # Check model loading
    ckpt_path = "fusion_model_v4_lapa.pth"
    if not os.path.exists(ckpt_path):
        ckpt_path = "models/fusion_model_v4_lapa.pth"
        
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    model = LateFusionModel(num_features=92)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    threshold = float(checkpoint.get('threshold', 0.7659))
    alpha_logit = model.alpha_logit.item()
    alpha = float(torch.sigmoid(model.alpha_logit).item())
    print(f"Model V4 loaded. Threshold: {threshold:.4f}, alpha_logit: {alpha_logit:.4f}, alpha (CNN weight): {alpha:.4f}, (1-alpha) (Acoustic weight): {1-alpha:.4f}")
    
    # Inspect BatchNorm parameters in VoiceFeatureModel
    bn = model.feature_model.bn
    print(f"\nBatchNorm running_mean shape: {bn.running_mean.shape}, min: {bn.running_mean.min().item():.3f}, max: {bn.running_mean.max().item():.3f}")
    print(f"BatchNorm running_var shape: {bn.running_var.shape}, min: {bn.running_var.min().item():.3f}, max: {bn.running_var.max().item():.3f}")
    
    # Load labels
    labels_csv = "audio_dataset_subsets/labels.csv"
    if not os.path.exists(labels_csv):
        print(f"ERROR: {labels_csv} not found!")
        return
        
    items = []
    with open(labels_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append(row)
            
    print(f"Loaded {len(items)} items from {labels_csv}")
    
    # Check audio formats, sample rates, channels, durations
    print("\n--- Audio File Audio-Format Verification ---")
    sr_counts = {}
    channel_counts = {}
    subtype_counts = {}
    
    for item in items:
        audio_path = os.path.join("audio_dataset_subsets", item['path'])
        info = sf.info(audio_path)
        sr_counts[info.samplerate] = sr_counts.get(info.samplerate, 0) + 1
        channel_counts[info.channels] = channel_counts.get(info.channels, 0) + 1
        subtype_counts[info.subtype] = subtype_counts.get(info.subtype, 0) + 1
        
    print(f"Sample rates: {sr_counts}")
    print(f"Channels: {channel_counts}")
    print(f"Subtypes / encodings: {subtype_counts}")
    
    # Test feature extraction & record branch scores
    results = []
    cnn_scores_real = []
    cnn_scores_fake = []
    feat_scores_real = []
    feat_scores_fake = []
    fused_scores_real = []
    fused_scores_fake = []
    
    acoustic_features_real = []
    acoustic_features_fake = []
    
    for i, item in enumerate(items):
        audio_path = os.path.join("audio_dataset_subsets", item['path'])
        true_label = int(item['label']) # 0=real, 1=fake
        dataset_name = item['dataset']
        
        # Run preprocessing
        mel_db, acoustic_features, y_window, sr = preprocess_and_extract(audio_path)
        
        tensor_mel = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tensor_acoustics = torch.tensor(acoustic_features, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            cnn_logit = model.cnn(tensor_mel)
            p_cnn = float(torch.sigmoid(cnn_logit).item())
            
            feat_logit = model.feature_model(tensor_acoustics)
            p_feat = float(torch.sigmoid(feat_logit).item())
            
            p_fused = float(model(tensor_mel, tensor_acoustics).item())
            
        is_pred_fake = (p_fused >= threshold)
        is_correct = (int(is_pred_fake) == true_label)
        
        record = {
            "dataset": dataset_name,
            "path": item['path'],
            "true_label": true_label,
            "true_label_str": "REAL" if true_label == 0 else "FAKE",
            "p_cnn": p_cnn,
            "p_feat": p_feat,
            "p_fused": p_fused,
            "pred_fake": int(is_pred_fake),
            "correct": is_correct
        }
        results.append(record)
        
        if true_label == 0:
            cnn_scores_real.append(p_cnn)
            feat_scores_real.append(p_feat)
            fused_scores_real.append(p_fused)
            acoustic_features_real.append(acoustic_features)
        else:
            cnn_scores_fake.append(p_cnn)
            feat_scores_fake.append(p_feat)
            fused_scores_fake.append(p_fused)
            acoustic_features_fake.append(acoustic_features)
            
    # Save detailed per-file results
    os.makedirs("results", exist_ok=True)
    with open("results/branch_diagnosis_predictions.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("\nSaved branch diagnosis predictions to results/branch_diagnosis_predictions.json")
    
    # Analysis of branch distributions
    print("\n=== BRANCH SCORE DISTRIBUTIONS ===")
    print(f"REAL clips (n={len(cnn_scores_real)}):")
    print(f"  CNN score   : mean={np.mean(cnn_scores_real):.4f}, std={np.std(cnn_scores_real):.4f}, median={np.median(cnn_scores_real):.4f}, min={np.min(cnn_scores_real):.4f}, max={np.max(cnn_scores_real):.4f}")
    print(f"  Acoustic MLP: mean={np.mean(feat_scores_real):.4f}, std={np.std(feat_scores_real):.4f}, median={np.median(feat_scores_real):.4f}, min={np.min(feat_scores_real):.4f}, max={np.max(feat_scores_real):.4f}")
    print(f"  Fused score : mean={np.mean(fused_scores_real):.4f}, std={np.std(fused_scores_real):.4f}, median={np.median(fused_scores_real):.4f}, min={np.min(fused_scores_real):.4f}, max={np.max(fused_scores_real):.4f}")
    
    print(f"\nFAKE clips (n={len(cnn_scores_fake)}):")
    print(f"  CNN score   : mean={np.mean(cnn_scores_fake):.4f}, std={np.std(cnn_scores_fake):.4f}, median={np.median(cnn_scores_fake):.4f}, min={np.min(cnn_scores_fake):.4f}, max={np.max(cnn_scores_fake):.4f}")
    print(f"  Acoustic MLP: mean={np.mean(feat_scores_fake):.4f}, std={np.std(feat_scores_fake):.4f}, median={np.median(feat_scores_fake):.4f}, min={np.min(feat_scores_fake):.4f}, max={np.max(feat_scores_fake):.4f}")
    print(f"  Fused score : mean={np.mean(fused_scores_fake):.4f}, std={np.std(fused_scores_fake):.4f}, median={np.median(fused_scores_fake):.4f}, min={np.min(fused_scores_fake):.4f}, max={np.max(fused_scores_fake):.4f}")
    
    # Compute AUC per branch
    all_labels = [r['true_label'] for r in results]
    all_cnn = [r['p_cnn'] for r in results]
    all_feat = [r['p_feat'] for r in results]
    all_fused = [r['p_fused'] for r in results]
    
    auc_cnn = roc_auc_score(all_labels, all_cnn)
    auc_feat = roc_auc_score(all_labels, all_feat)
    auc_fused = roc_auc_score(all_labels, all_fused)
    
    print(f"\n=== OVERALL AUC BY BRANCH ===")
    print(f"CNN-only AUC        : {auc_cnn:.4f}")
    print(f"Acoustic-MLP-only AUC: {auc_feat:.4f}")
    print(f"Fused AUC           : {auc_fused:.4f}")
    
    # Per-dataset breakdown
    print("\n=== PER-DATASET BREAKDOWN ===")
    datasets = sorted(list(set(r['dataset'] for r in results)))
    for ds in datasets:
        ds_results = [r for r in results if r['dataset'] == ds]
        ds_labels = np.array([r['true_label'] for r in ds_results])
        ds_cnn = np.array([r['p_cnn'] for r in ds_results])
        ds_feat = np.array([r['p_feat'] for r in ds_results])
        ds_fused = np.array([r['p_fused'] for r in ds_results])
        
        real_mask = (ds_labels == 0)
        fake_mask = (ds_labels == 1)
        
        ds_auc_cnn = roc_auc_score(ds_labels, ds_cnn)
        ds_auc_feat = roc_auc_score(ds_labels, ds_feat)
        ds_auc_fused = roc_auc_score(ds_labels, ds_fused)
        
        # Compute threshold metrics for fused
        fused_preds = (ds_fused >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(ds_labels, fused_preds, labels=[0, 1]).ravel()
        real_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        fake_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        bal_acc = (real_recall + fake_recall) / 2.0
        
        print(f"\n[{ds}] (Total={len(ds_results)}, Real={np.sum(real_mask)}, Fake={np.sum(fake_mask)}):")
        print(f"  Real Clips: mean p_cnn={np.mean(ds_cnn[real_mask]):.4f}, mean p_feat={np.mean(ds_feat[real_mask]):.4f}, mean p_fused={np.mean(ds_fused[real_mask]):.4f}")
        print(f"  Fake Clips: mean p_cnn={np.mean(ds_cnn[fake_mask]):.4f}, mean p_feat={np.mean(ds_feat[fake_mask]):.4f}, mean p_fused={np.mean(ds_fused[fake_mask]):.4f}")
        print(f"  AUC: CNN={ds_auc_cnn:.4f} | Feat={ds_auc_feat:.4f} | Fused={ds_auc_fused:.4f}")
        print(f"  At Deployed Threshold {threshold:.4f}:")
        print(f"    Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"    Real Recall (1 - False Alarm): {real_recall*100:.1f}% ({tn}/{tn+fp})")
        print(f"    Fake Recall: {fake_recall*100:.1f}% ({tp}/{tp+fn})")
        print(f"    Balanced Accuracy: {bal_acc*100:.1f}%")

if __name__ == "__main__":
    run_diagnosis()
