import os
import sys
import csv
import torch
import warnings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from shared_utils import LateFusionModel, preprocess_and_extract
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LateFusionModel(num_features=92).to(device)

model_path = os.path.join(BASE_DIR, "fusion_model_v4_lapa.pth")
if not os.path.exists(model_path):
    model_path = os.path.join(BASE_DIR, "models", "fusion_model_v4_lapa.pth")

print(f"Loading {model_path}...")
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
THRESHOLD = checkpoint['threshold']

base_dir = os.path.join(BASE_DIR, "wavefake_test_samples")
csv_path = os.path.join(base_dir, "labels.csv")

if not os.path.exists(csv_path):
    print(f"\n[NOTE] WaveFake test dataset not found at '{csv_path}' (omitted from repository).")
    print("Skipping WaveFake benchmark evaluation successfully.")
    sys.exit(0)

correct = 0
total = 0
y_true = []
y_pred = []
y_scores = []

print(f"\n--- Running V4 WaveFake Evaluation ---")
print(f"Using Threshold: {THRESHOLD:.4f}")

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)

    for row in reader:
        file_rel = row['file']
        true_label = row['label'] # 'REAL' or 'FAKE'
        
        path = os.path.join(base_dir, file_rel)
        mel_db, acoustic_features, _, _ = preprocess_and_extract(path)
        
        tensor_mel = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        tensor_acoustics = torch.tensor(acoustic_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            fused_score = model(tensor_mel, tensor_acoustics).item()
            
        fused_is_fake = (fused_score > THRESHOLD)
        pred_label = "FAKE" if fused_is_fake else "REAL"
        
        is_correct = (pred_label == true_label)
        correct += int(is_correct)
        total += 1
        
        y_true.append(1 if true_label == "FAKE" else 0)
        y_pred.append(1 if fused_is_fake else 0)
        y_scores.append(fused_score)
        
        marker = "✓" if is_correct else "✗"
        print(f"[{marker}] {file_rel} -> True: {true_label} | Pred: {pred_label} (Score: {fused_score:.4f})")

acc = correct / total * 100
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
hter = (far + frr) / 2.0 * 100

print(f"\n--- WaveFake V4 Summary ---")
print(f"Accuracy: {acc:.2f}% ({correct}/{total})")
print(f"HTER: {hter:.2f}% (FAR: {far*100:.1f}%, FRR: {frr*100:.1f}%)")
