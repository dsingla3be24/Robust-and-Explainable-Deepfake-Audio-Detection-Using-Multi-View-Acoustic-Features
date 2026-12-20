"""
Realistic training-only audio augmentations for deepfake audio detection.
Preserves ground-truth labels (human=0.0, spoof=1.0) while making neural
representations invariant to microphone channels, room reflections, and codecs.
"""
import numpy as np
from scipy.signal import butter, lfilter

def apply_gain_jitter(y, prob=0.5, gain_range=(0.75, 1.25)):
    if np.random.rand() < prob:
        gain = np.random.uniform(gain_range[0], gain_range[1])
        y = y * gain
    return y

def apply_additive_noise(y, prob=0.5, snr_range_db=(15.0, 35.0)):
    if np.random.rand() < prob:
        snr_db = np.random.uniform(snr_range_db[0], snr_range_db[1])
        p_signal = np.mean(y ** 2) + 1e-9
        p_noise = p_signal / (10.0 ** (snr_db / 10.0))
        noise = np.random.normal(0, np.sqrt(p_noise), size=len(y))
        y = y + noise
    return y

def apply_room_reflection(y, sr=16000, prob=0.4):
    """
    Simulates early room reflections (typical desktop / office acoustics).
    """
    if np.random.rand() < prob:
        # Delay 1: 5ms to 20ms
        d1 = int(np.random.uniform(0.005, 0.020) * sr)
        # Delay 2: 20ms to 45ms
        d2 = int(np.random.uniform(0.020, 0.045) * sr)
        a1 = np.random.uniform(0.15, 0.30)
        a2 = np.random.uniform(0.05, 0.18)
        
        y_rev = np.copy(y)
        if len(y) > d1:
            y_rev[d1:] += a1 * y[:-d1]
        if len(y) > d2:
            y_rev[d2:] += a2 * y[:-d2]
        y = y_rev
    return y

def apply_codec_compression_simulation(y, sr=16000, prob=0.4):
    """
    Simulates audio compression, bit-rate reduction, and high-frequency roll-off
    characteristic of MP3 / AAC / web uploads.
    """
    if np.random.rand() < prob:
        # 1. Quantization bit depth reduction (8, 10, or 12 bits)
        bits = np.random.choice([8, 10, 12])
        levels = 2 ** bits
        y = np.round(y * levels) / levels
        
        # 2. High-frequency roll-off (simulating 64k-128k lossy compression cutoff)
        if np.random.rand() < 0.6:
            cutoff = np.random.uniform(5500.0, 7500.0)
            nyq = sr / 2.0
            b, a = butter(4, cutoff / nyq, btype='low')
            y = lfilter(b, a, y)
    return y

def apply_training_augmentations(y, sr=16000):
    """
    Sequentially applies realistic training-only augmentations.
    Preserves labels completely.
    """
    y = apply_gain_jitter(y)
    y = apply_additive_noise(y)
    y = apply_room_reflection(y, sr=sr)
    y = apply_codec_compression_simulation(y, sr=sr)
    y = np.clip(y, -1.0, 1.0)
    return y
