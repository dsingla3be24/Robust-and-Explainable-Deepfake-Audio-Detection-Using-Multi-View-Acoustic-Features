import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore') # Hiding irrelevant audio warnings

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

# 2. Dataset Loader (Yeh program ko auto-feed karega)
class ASVSpoofDataset(Dataset):
    def __init__(self, protocol_file, audio_dir, limit=None):
        self.audio_dir = audio_dir
        self.files = []
        self.labels = []
        
        # Text file read kar raha hai jisme answers (labels) chhupe hain
        with open(protocol_file, 'r') as f:
            lines = f.readlines()
            if limit: lines = lines[:limit] # Jaldi test karne ke liye bas thodi files uthayenge
            
            for line in lines:
                parts = line.strip().split()
                file_id = parts[1]
                label_str = parts[4]
                
                # Real (bonafide) = 0.0, Fake (spoof) = 1.0
                label = 0.0 if label_str == 'bonafide' else 1.0
                self.files.append(f"{file_id}.flac")
                self.labels.append(label)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Yeh wahi Step 3 & 4 hai (Audio -> Length Fix -> Spectrogram)
        audio_path = os.path.join(self.audio_dir, self.files[idx])
        y, sr = librosa.load(audio_path, sr=16000)
        
        target_len = 16000 * 4
        if len(y) > target_len:
            y = y[:target_len]
        else:
            y = np.pad(y, (0, target_len - len(y)), 'constant')
            
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # PyTorch Tensor mein convert kar rahe hain
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor([self.labels[idx]], dtype=torch.float32)
        
        return mel_tensor, label_tensor

if __name__ == "__main__":
    print("Step 6: Training the AI Engine\n")
    
    # 1. Data Loading setup
    print("Loading Dataset (Sirf 10 files utha rahe hain ek quick test ke liye)...")
    protocol = "archive (4)/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    audio_dir = "archive (4)/LA/LA/ASVspoof2019_LA_train/flac"
    
    dataset = ASVSpoofDataset(protocol, audio_dir, limit=10)
    # DataLoader files ko chote-chote guchhon (batches) mein AI ko dega
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True) 
    
    # 2. AI Brain aur Tools
    model = AudioSpoofCNN()
    
    # Loss Function (Galti napne wala teacher)
    loss_function = nn.BCELoss() 
    
    # Optimizer (Jo weight kam/zyada karke galti sudharta hai)
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    # 3. THE TRAINING LOOP
    print("Starting Training (3 Epochs)...\n")
    epochs = 3
    for epoch in range(epochs):
        total_loss = 0
        for batch_images, batch_labels in dataloader:
            
            optimizer.zero_grad() # Purani baatein bhool jao
            
            # Step 1: AI Guess lagayega
            predictions = model(batch_images)
            
            # Step 2: Teacher batayega ki guess kitna galat tha (Loss)
            loss = loss_function(predictions, batch_labels)
            
            # Step 3: AI apni galti se seekhega (Backpropagation)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        # Hum dekhna chahte hain ki har baar loop ghumne par Galti (Loss) kam hui ya nahi
        print(f"Epoch {epoch+1}/{epochs} | Total Galti (Loss): {total_loss:.4f}")
        
    print("\nTraining Complete! AI ka brain thoda smart ho gaya hai.")
