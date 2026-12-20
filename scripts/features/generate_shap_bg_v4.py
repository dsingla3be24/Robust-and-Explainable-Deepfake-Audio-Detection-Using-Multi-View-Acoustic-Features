import os
import torch
import numpy as np
import random

def create_shap_background():
    print("Generating SHAP Background for V4 from LA and PA training caches...")
    la_cache = "dataset/cache/train"
    pa_cache = "dataset/cache/train_pa"
    
    bg_features = []
    
    # Get 50 from LA
    la_files = [f for f in os.listdir(la_cache) if f.endswith('.npz')]
    random.shuffle(la_files)
    for f in la_files[:50]:
        data = np.load(os.path.join(la_cache, f))
        bg_features.append(data['acoustic_features'])
        
    # Get 50 from PA
    pa_files = [f for f in os.listdir(pa_cache) if f.endswith('.npz')]
    random.shuffle(pa_files)
    for f in pa_files[:50]:
        data = np.load(os.path.join(pa_cache, f))
        bg_features.append(data['acoustic_features'])
        
    bg_tensor = torch.tensor(np.array(bg_features), dtype=torch.float32)
    torch.save(bg_tensor, "fusion_model_v4_shap_bg.pt")
    print(f"Saved fusion_model_v4_shap_bg.pt with shape {bg_tensor.shape}")

if __name__ == "__main__":
    create_shap_background()
