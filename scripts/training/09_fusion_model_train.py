import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import librosa
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. NEW DUAL-BRANCH FUSION ARCHITECTURE
# ==========================================
class DualBranchFusion(nn.Module):
    def __init__(self):
        super(DualBranchFusion, self).__init__()
        
        # BRANCH 1: CNN for Mel-Spectrograms (Visual Patterns)
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.flatten = nn.Flatten()
        # CNN Output will be 32 * 32 * 31 = 31744 features
        
        # BRANCH 2: Dense Network for LFCC/MFCC Acoustic Features (80 input features)
        self.fc_features = nn.Sequential(
            nn.Linear(80, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # FUSION LAYER: Combining Vision (CNN) and Sound (Features)
        self.fc_fusion = nn.Sequential(
            nn.Linear(31744 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, spectrogram, acoustic_features):
        # Process Branch 1
        x1 = self.pool1(self.relu1(self.conv1(spectrogram)))
        x1 = self.pool2(self.relu2(self.conv2(x1)))
        x1 = self.flatten(x1)
        
        # Process Branch 2
        x2 = self.fc_features(acoustic_features)
        
        # FUSION: Concatenate both branches
        fused = torch.cat((x1, x2), dim=1)
        
        # Final Classification
        output = self.fc_fusion(fused)
        return output

# ==========================================
# 2. DATASET EXTRACTING BOTH FEATURES
# ==========================================
class FusionDataset(Dataset):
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
        
        # Data Augmentation (Light)
        if np.random.rand() > 0.7:
            y = y + np.random.normal(0, 0.005, y.shape)
            
        # Fix Length to 4 seconds
        target_len = 16000 * 4
        if len(y) > target_len: y = y[:target_len]
        else: y = np.pad(y, (0, target_len - len(y)), 'constant')
        
        # --- FEATURE 1: Mel-Spectrogram (For CNN) ---
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        
        # --- FEATURE 2: MFCCs (For Dense Branch) ---
        # Using MFCCs to capture the high-frequency/vocal tract artifacts similar to LFCC
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        acoustic_features = np.concatenate([mfcc_mean, mfcc_std])
        acoustic_tensor = torch.tensor(acoustic_features, dtype=torch.float32)
        
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return mel_tensor, acoustic_tensor, label_tensor

# ==========================================
# 3. TRAINING LOOP
# ==========================================
if __name__ == "__main__":
    print("🔥 STARTING DUAL-BRANCH FUSION TRAINING (CNN + LFCC/MFCC) 🔥\n")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Engine: {device}\n")
    
    protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
    
    dataset = FusionDataset(protocol, audio_dir)
    
    # Class Balancing
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels.astype(int))
    weight_per_class = 1.0 / class_counts
    sample_weights = np.array([weight_per_class[int(l)] for l in labels])
    sample_weights = torch.from_numpy(sample_weights)
    
    # Fast robust training on 4000 samples per epoch
    sampler = WeightedRandomSampler(sample_weights, num_samples=4000, replacement=True)
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    model = DualBranchFusion().to(device)
    loss_function = nn.BCELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    epochs = 8
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        total_loss = 0
        model.train()
        for batch_idx, (b_mels, b_feats, b_labels) in enumerate(dataloader):
            b_mels, b_feats, b_labels = b_mels.to(device), b_feats.to(device), b_labels.to(device)
            
            optimizer.zero_grad()
            predictions = model(b_mels, b_feats)
            loss = loss_function(predictions, b_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 25 == 0:
                print(f"   Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
                
        print(f"*** Epoch {epoch+1} Completed | Average Loss: {total_loss/len(dataloader):.4f} ***")
        
    os.makedirs("models", exist_ok=True)
    final_path = "models/fusion_model_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\n✅ Fusion Training Complete! Advanced Brain saved to {final_path}")
