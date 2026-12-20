import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

def process_audio_to_spectrogram(audio_path, target_sr=16000, duration_sec=4):
    """
    Loads an audio file, standardizes its length, and converts it to a Mel-Spectrogram.
    
    Args:
        audio_path (str): Path to the audio file.
        target_sr (int): Target sample rate (default 16000 Hz).
        duration_sec (int): Fixed duration for all audio files in seconds.
        
    Returns:
        np.ndarray: The generated Mel-Spectrogram in decibel scale.
    """
    # 1. Load Audio
    y, sr = librosa.load(audio_path, sr=target_sr)
    
    # 2. Standardize Length (Preprocessing)
    # Calculate the exact number of samples we need (e.g., 16000 * 4 = 64000)
    target_length = target_sr * duration_sec
    
    if len(y) > target_length:
        # If the audio is too long, cut it (truncate)
        y = y[:target_length]
    else:
        # If the audio is too short, add silence (zeros) to the end (padding)
        padding = target_length - len(y)
        y = np.pad(y, (0, padding), 'constant')
        
    # 3. Feature Extraction (Mel-Spectrogram)
    # n_mels determines the height of the image (number of frequency bands)
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
    
    # Convert raw power to Decibels (dB) because human hearing is logarithmic
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
    
    return mel_spectrogram_db

if __name__ == "__main__":
    # Test our function on the same audio file
    test_path = "archive (4)/LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac"
    
    print("Extracting features...")
    spectrogram = process_audio_to_spectrogram(test_path)
    
    # The output will be a 2D matrix (Image shape: Height x Width)
    print(f"Spectrogram shape: {spectrogram.shape}")
    
    # Visualize and save the spectrogram
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(spectrogram, sr=16000, hop_length=512, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel-Spectrogram of Audio File')
    plt.tight_layout()
    plt.savefig("/Users/dhruvsingla/.gemini/antigravity-ide/brain/39969866-d3a7-4cfb-80f5-27fb9d7f26ee/spectrogram.png")
    print("Spectrogram image successfully generated!")
