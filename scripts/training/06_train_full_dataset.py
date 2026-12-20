import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# 1. Hamara Brain (CNN)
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

class ASVSpoofDataset(Dataset):
    def __init__(self, protocol_file, audio_dir):
        self.audio_dir = audio_dir
        self.files = []
        self.labels = []
        
        with open(protocol_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                file_id = parts[1]
                label_str = parts[4]
                label = 0.0 if label_str == 'bonafide' else 1.0
                self.files.append(f"{file_id}.flac")
                self.labels.append(label)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        audio_path = os.path.join(self.audio_dir, self.files[idx])
        y, sr = librosa.load(audio_path, sr=16000)
        
        target_len = 16000 * 4
        if len(y) > target_len:
            y = y[:target_len]
        else:
            y = np.pad(y, (0, target_len - len(y)), 'constant')
            
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        
        return mel_tensor, label_tensor

if __name__ == "__main__":
    print("🚀 ACTUAL PROJECT PRODUCTION RUN 🚀\n")
    
    # Mac ke GPU (Metal Performance Shaders) ka use karenge speed ke liye
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Hardware Acceleration (Engine): {device}\n")
    
    protocol = "archive (4)/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    audio_dir = "archive (4)/LA/LA/ASVspoof2019_LA_train/flac"
    
    print("Loading ENTIRE Dataset (All 25,000+ files)... this will take time!")
    # Ab koi limit nahi, poora dataset use hoga
    dataset = ASVSpoofDataset(protocol, audio_dir)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True) 
    
    model = AudioSpoofCNN().to(device)
    loss_function = nn.BCELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    epochs = 10
    for epoch in range(epochs):
        print(f"Starting Epoch {epoch+1}/{epochs}...")
        total_loss = 0
        
        for batch_idx, (batch_images, batch_labels) in enumerate(dataloader):
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            predictions = model(batch_images)
            loss = loss_function(predictions, batch_labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Har 50 batches ke baad progress print karega
            if batch_idx % 50 == 0:
                print(f"   Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
        
        print(f"*** Epoch {epoch+1} Completed | Average Loss: {total_loss/len(dataloader):.4f} ***\n")
        
        # Ek Epoch hone ke baad AI ka dimaag save kar lo (Backup)
        torch.save(model.state_dict(), f"trained_model_epoch_{epoch+1}.pth")
        
    print("\n✅ Final Training Complete! AI Brain saved to disk.")
