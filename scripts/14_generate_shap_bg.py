import os
import sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

train_cache_dir = "dataset/cache/train"
output_path = "models/fusion_model_v3_shap_bg.pt"
num_samples = 200

npz_files = [f for f in os.listdir(train_cache_dir) if f.endswith('.npz')]
if len(npz_files) > num_samples:
    npz_files = npz_files[:num_samples]

features_list = []
for f in npz_files:
    try:
        data = np.load(os.path.join(train_cache_dir, f))
        feats = data['acoustic_features']
        features_list.append(feats)
    except:
        pass

if features_list:
    tensor_bg = torch.tensor(np.array(features_list), dtype=torch.float32)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(tensor_bg, output_path)
    print(f"✅ Generated SHAP background tensor from {len(features_list)} training samples.")
    print(f"Saved to: {output_path}")
else:
    print("❌ Failed to load features from cache.")
