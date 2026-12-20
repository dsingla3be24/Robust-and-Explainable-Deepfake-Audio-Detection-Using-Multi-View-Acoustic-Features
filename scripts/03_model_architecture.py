import torch
import torch.nn as nn

# Ye hamara AI ka "Brain" (CNN) hai jo Spectrogram images dekhega
class AudioSpoofCNN(nn.Module):
    def __init__(self):
        super(AudioSpoofCNN, self).__init__()
        
        # Layer 1: Pehla Magnifying Glass (Basic lines aur edges dhoondhne ke liye)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 2: Doosra Magnifying Glass (Deep patterns aur robotic glitches dhoondhne ke liye)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Final Decision Layer (Flattening the image and voting)
        self.flatten = nn.Flatten()
        
        # After passing through 2 pools, image size (128x126) becomes (32x31)
        self.fc1 = nn.Linear(32 * 32 * 31, 128)
        self.relu3 = nn.ReLU()
        
        # Output layer: Sirf 1 number dega (Probability ki wo Real hai ya Fake)
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid() # Keeps value between 0 (Real) and 1 (Fake)

    def forward(self, x):
        # Image AI ke dimaag ke andar safar (travel) kar rahi hai
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

if __name__ == "__main__":
    print("AI Brain (CNN) Initialize ho raha hai...")
    model = AudioSpoofCNN()
    
    # Ek 'Dummy' image banate hain jiska size humare Spectrogram jaisa ho: 
    # Shape = (Batch_Size, Channels, Height, Width) -> (1, 1, 128, 126)
    dummy_spectrogram = torch.randn(1, 1, 128, 126)
    
    print("Ek test image AI ke andar daal rahe hain...")
    prediction = model(dummy_spectrogram)
    
    print(f"\nBrain ne output diya (0 se 1 ke beech): {prediction.item():.4f}")
    print("Agar output 0 ke paas hai -> REAL Voice.")
    print("Agar output 1 ke paas hai -> FAKE/SPOOF Voice.")
    print("\nSuccess! Hamara CNN architecture perfectly ban gaya hai!")
