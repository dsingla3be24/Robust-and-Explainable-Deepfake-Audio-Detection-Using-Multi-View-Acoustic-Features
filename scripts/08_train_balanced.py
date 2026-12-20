import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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
            for line in f:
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
        
        # --- DATA AUGMENTATION (The Secret Sauce for Generalization) ---
        # 1. Random Volume Scaling (simulate different mic distances)
        if np.random.rand() > 0.5:
            y = y * np.random.uniform(0.5, 1.5)
            
        # 2. Add Background White Noise (simulate laptop mic / room noise)
        if np.random.rand() > 0.5:
            noise_amp = np.random.uniform(0.001, 0.01) * np.amax(y)
            y = y + noise_amp * np.random.normal(size=y.shape[0])
            
        target_len = 16000 * 4
        if len(y) > target_len: y = y[:target_len]
        else: y = np.pad(y, (0, target_len - len(y)), 'constant')
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return mel_tensor, label_tensor

if __name__ == "__main__":
    print("🚀 BALANCED TRAINING RUN (FIXING THE FAKE BIAS) 🚀\n")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Hardware Acceleration (Engine): {device}\n")
    
    protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
    
    print("Loading Dataset paths...")
    dataset = ASVSpoofDataset(protocol, audio_dir)
    
    # 🧠 THE FIX: Implementing Class Balancing!
    print("Calculating Class Weights for perfect 50/50 Balance...")
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels.astype(int))
    weight_per_class = 1.0 / class_counts
    sample_weights = np.array([weight_per_class[int(l)] for l in labels])
    sample_weights = torch.from_numpy(sample_weights)
    
    # We will train on a fast subset of 3000 samples per epoch (guaranteed 1500 REAL, 1500 FAKE)
    samples_per_epoch = 3000
    sampler = WeightedRandomSampler(sample_weights, num_samples=samples_per_epoch, replacement=True)
    
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler) 
    
    model = AudioSpoofCNN().to(device)
    loss_function = nn.BCELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    epochs = 10
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        total_loss = 0
        model.train()
        for batch_idx, (batch_images, batch_labels) in enumerate(dataloader):
            batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
            
            optimizer.zero_grad()
            predictions = model(batch_images)
            loss = loss_function(predictions, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 20 == 0:
                print(f"   Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
                
        print(f"*** Epoch {epoch+1} Completed | Average Loss: {total_loss/len(dataloader):.4f} ***")
        
    os.makedirs("models", exist_ok=True)
    final_path = "models/trained_model_epoch_10.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\n✅ Balanced Training Complete! Smart AI Brain saved to {final_path}")
