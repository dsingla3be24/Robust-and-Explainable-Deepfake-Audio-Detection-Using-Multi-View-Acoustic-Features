import torch
import torch.nn as nn
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import warnings
warnings.filterwarnings('ignore')

# 1. AI Brain (Architecture)
class AudioSpoofCNN(nn.Module):
    def __init__(self):
        super(AudioSpoofCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 32 * 31, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

def get_gradcam(model, input_tensor):
    """ The 'Spy Camera' function to peek into the AI's Brain """
    features = None
    gradients = None
    
    # Hooks: Ye cameras hain jo hum layer ke andar laga rahe hain
    def forward_hook(module, inp, out):
        nonlocal features
        features = out
        
    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]
        
    # Camera attach karo 'conv2' par (Kyuki yahan sabse complex patterns detect hote hain)
    hook_f = model.conv2.register_forward_hook(forward_hook)
    hook_b = model.conv2.register_full_backward_hook(backward_hook)
    
    # 1. Forward Pass (Image dimaag mein bhejo)
    pred = model(input_tensor)
    
    # 2. Backward Pass (Uljhi hui yaadein/focus bahar nikalo)
    model.zero_grad()
    pred.backward()
    
    # Cameras hata lo
    hook_f.remove()
    hook_b.remove()
    
    # Calculate Heatmap
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    for i in range(features.shape[1]):
        features[:, i, :, :] *= pooled_gradients[i]
        
    heatmap = torch.mean(features, dim=1).squeeze().detach().cpu().numpy()
    
    # Negative values ko 0 kar do (Sirf important positive parts focus karo)
    heatmap = np.maximum(heatmap, 0)
    
    # Scale from 0 to 1
    if np.max(heatmap) > 0:
        heatmap /= np.max(heatmap)
        
    return heatmap, pred.item()

def generate_heatmap_overlay(audio_path, model_path):
    print("Step 8: Grad-CAM Explainability System Started...")
    
    # 1. Load Trained Model (10 Epoch wala master brain)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = AudioSpoofCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 2. Audio -> Spectrogram
    y, sr = librosa.load(audio_path, sr=16000)
    target_len = 16000 * 4
    if len(y) > target_len: y = y[:target_len]
    else: y = np.pad(y, (0, target_len - len(y)), 'constant')
        
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    input_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    # 3. Get the Heatmap Focus Points from the Spy Camera
    heatmap, score = get_gradcam(model, input_tensor)
    
    print(f"\nModel ne file ko dekha aur bola: {'SPOOF/FAKE' if score > 0.5 else 'REAL'}")
    
    # 4. Heatmap bohot chota hai (32x31), usko badi original image (128x126) ke size ka karo
    heatmap_resized = np.array(Image.fromarray(heatmap).resize((mel_db.shape[1], mel_db.shape[0]), Image.Resampling.BILINEAR))
    
    # 5. Overlay drawing
    plt.figure(figsize=(10, 4))
    
    # Neeche: Original Spectrogram
    librosa.display.specshow(mel_db, sr=16000, hop_length=512, x_axis='time', y_axis='mel', cmap='viridis')
    
    # Upar: Red/Yellow Heatmap (Opacity/Alpha = 0.5)
    plt.imshow(heatmap_resized, cmap='jet', alpha=0.5, aspect='auto', origin='lower', extent=[0, 4.0, 0, 8000])
    
    plt.colorbar(label="AI Focus Level (Red = Max Focus)")
    plt.title(f"Grad-CAM Heatmap (AI Prediction: {'FAKE' if score > 0.5 else 'REAL'})")
    plt.tight_layout()
    
    # Save the picture to artifacts
    plt.savefig("/Users/dhruvsingla/.gemini/antigravity-ide/brain/39969866-d3a7-4cfb-80f5-27fb9d7f26ee/gradcam_heatmap.png")
    print("AI ka dimaag read ho chuka hai aur photo save ho gayi hai!")

if __name__ == "__main__":
    # Hum ek 'dev' folder (unseen) se file uthayenge
    test_audio = "archive (4)/LA/LA/ASVspoof2019_LA_dev/flac/LA_D_1047731.flac"
    saved_model = "trained_model_epoch_10.pth"
    generate_heatmap_overlay(test_audio, saved_model)
