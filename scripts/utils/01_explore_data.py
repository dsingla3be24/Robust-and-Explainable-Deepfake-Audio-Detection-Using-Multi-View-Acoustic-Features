import librosa
import librosa.display
import matplotlib.pyplot as plt

print("Libraries successfully load ho gayi hain! 🎉")

# File path
audio_path = "archive (4)/LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac"

# Load the audio
audio_data, sample_rate = librosa.load(audio_path, sr=None)

print(f"Audio file mil gayi aur open ho gayi!")
print(f"Sample Rate (Quality/Speed): {sample_rate} Hz")
print(f"Total Duration (Time): {len(audio_data)/sample_rate:.2f} seconds")

# Create the plot
plt.figure(figsize=(10, 4))
librosa.display.waveshow(audio_data, sr=sample_rate, color="blue")
plt.title("Sound Wave of Audio File")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (Loudness)")
plt.tight_layout()

# Save the plot directly to our workspace artifacts so I can show it to you in the chat!
plt.savefig("/Users/dhruvsingla/.gemini/antigravity-ide/brain/39969866-d3a7-4cfb-80f5-27fb9d7f26ee/sound_wave.png")
print("Image successfully save ho gayi hai!")
