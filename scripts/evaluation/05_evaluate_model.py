import torch
import torch.nn as nn
import librosa
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Wahi hamara AI Brain (Model Architecture)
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

def test_unseen_audio(audio_path):
    print("Step 7: The Final Exam (Testing/Evaluation)\n")
    
    # 1. AI ko initialize karo aur Exam Mode mein set karo
    model = AudioSpoofCNN()
    
    # Load actual checkpoint instead of random weights
    checkpoint = "models/trained_model_epoch_10.pth"
    try:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        print(f"✅ Loaded checkpoint: {checkpoint}")
    except Exception as e:
        print(f"⚠️ Could not load checkpoint {checkpoint}: {e}")
        
    model.eval() # Padhai band, ab sirf test hoga.
    
    print(f"Nayi aur anjaan file test kar rahe hain: {os.path.basename(audio_path)}")
    
    # 2. Audio ko Spectrogram Image mein badlo
    y, sr = librosa.load(audio_path, sr=16000)
    target_len = 16000 * 4
    if len(y) > target_len: y = y[:target_len]
    else: y = np.pad(y, (0, target_len - len(y)), 'constant')
        
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # 3. AI ko answer mat batao aur usko guess karne do!
    with torch.no_grad(): # Iska matlab AI apni galti hone par bhi apna dimaag change NAHI karega (No Backprop)
        prediction = model(mel_tensor)
        score = prediction.item()
        
    print("\n--- AI KI REPORT ---")
    print(f"Fake hone ki Probability: {score * 100:.2f}%")
    
    if score > 0.5:
        print("Final Verdict: 🚨 FAKE (SPOOF) AUDIO DETECTED! 🚨")
    else:
        print("Final Verdict: ✅ REAL HUMAN VOICE DETECTED! ✅")

if __name__ == "__main__":
    # Hum 'dev' (Development/Testing) folder se ek aisi file uthayenge jo model ne kabhi nahi suni
    unseen_audio = "archive (4)/LA/LA/ASVspoof2019_LA_dev/flac/LA_D_1047731.flac"
    test_unseen_audio(unseen_audio)
