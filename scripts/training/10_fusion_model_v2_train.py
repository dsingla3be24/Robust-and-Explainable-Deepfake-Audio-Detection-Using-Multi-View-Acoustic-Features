import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import librosa
import numpy as np
import os
import warnings
import noisereduce as nr
warnings.filterwarnings('ignore')

class DualBranchFusion(nn.Module):
    def __init__(self):
        super(DualBranchFusion, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        
        self.feature_bn = nn.BatchNorm1d(80)
        self.fc_features = nn.Sequential(
            nn.Linear(80, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.fc_fusion = nn.Sequential(
            nn.Linear(31744 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, spectrogram, acoustic_features):
        x1 = self.pool1(self.relu1(self.bn1(self.conv1(spectrogram))))
        x1 = self.pool2(self.relu2(self.bn2(self.conv2(x1))))
        x1 = self.flatten(x1)
        x2 = self.feature_bn(acoustic_features)
        x2 = self.fc_features(x2)
        fused = torch.cat((x1, x2), dim=1)
        output = self.fc_fusion(fused)
        return output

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
        
        # --- NOISE REDUCTION STEP (Matching app.py inference) ---
        y = nr.reduce_noise(y=y, sr=sr)
        # --------------------------------------------------------
        
        # --- ADVANCED DATA AUGMENTATION (WAVEFORM) ---
        # We use exclusive probability ranges so we don't stack too many heavy operations at once
        aug_prob = np.random.rand()
        
        # 1. White Noise Injection (25% chance)
        if aug_prob < 0.25:
            y = y + np.random.normal(0, 0.005, y.shape)
            
        # 2. Pitch Shifting (15% chance)
        elif 0.25 <= aug_prob < 0.40:
            n_steps = np.random.randint(-2, 3) # Shift between -2 to +2 semitones
            if n_steps != 0:
                y = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
                
        # 3. Time Stretching (15% chance)
        elif 0.40 <= aug_prob < 0.55:
            rate = np.random.uniform(0.85, 1.15) # 15% slower to 15% faster
            y = librosa.effects.time_stretch(y, rate=rate)
        # ---------------------------------------------
            
        target_len = 16000 * 4
        if len(y) > target_len: y = y[:target_len]
        else: y = np.pad(y, (0, target_len - len(y)), 'constant')
        
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        
        # --- DATA AUGMENTATION (SPECAUGMENT) ---
        # 4. Frequency/Time Masking (20% chance)
        if np.random.rand() < 0.20:
            mean_val = mel_tensor.mean().item()
            # Frequency mask
            f = np.random.randint(5, 20)
            f0 = np.random.randint(0, mel_tensor.shape[1] - f)
            mel_tensor[:, f0:f0+f, :] = mean_val
            
            # Time mask
            t = np.random.randint(10, 40)
            t0 = np.random.randint(0, mel_tensor.shape[2] - t)
            mel_tensor[:, :, t0:t0+t] = mean_val
        # ---------------------------------------
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        acoustic_features = np.concatenate([mfcc_mean, mfcc_std])
        acoustic_tensor = torch.tensor(acoustic_features, dtype=torch.float32)
        
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return mel_tensor, acoustic_tensor, label_tensor

if __name__ == "__main__":
    print("🔥 STARTING FUSION V2 (BATCH NORM + LOGITS) 🔥\n")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
    dataset = FusionDataset(protocol, audio_dir)
    
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels.astype(int))
    weight_per_class = 1.0 / class_counts
    sample_weights = np.array([weight_per_class[int(l)] for l in labels])
    sample_weights = torch.from_numpy(sample_weights)
    
    sampler = WeightedRandomSampler(sample_weights, num_samples=3000, replacement=True)
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    model = DualBranchFusion().to(device)
    loss_function = nn.BCEWithLogitsLoss() 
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
    final_path = "models/fusion_model_v2.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\n✅ Fusion V2 Training Complete! Saved to {final_path}")
