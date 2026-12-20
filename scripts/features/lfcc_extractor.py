import numpy as np
import scipy.fftpack
import librosa
import noisereduce as nr

def build_linear_filterbank(sr=16000, n_fft=1024, n_filters=40, f_min=0.0, f_max=8000.0):
    """
    Constructs a linear triangular filterbank uniformly spaced in Hertz
    from f_min to f_max (unlike Mel filterbank which compresses high frequencies).
    """
    if f_max is None:
        f_max = float(sr // 2)
        
    num_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sr // 2), num_bins)
    
    # Linear center frequencies uniformly distributed across [f_min, f_max]
    filter_freqs = np.linspace(f_min, f_max, n_filters + 2)
    
    weights = np.zeros((n_filters, num_bins), dtype=np.float32)
    
    for i in range(n_filters):
        f_left = filter_freqs[i]
        f_center = filter_freqs[i + 1]
        f_right = filter_freqs[i + 2]
        
        # Rising slope
        up_idx = np.where((fft_freqs >= f_left) & (fft_freqs <= f_center))[0]
        if len(up_idx) > 0 and (f_center - f_left) > 0:
            weights[i, up_idx] = (fft_freqs[up_idx] - f_left) / (f_center - f_left)
            
        # Falling slope
        down_idx = np.where((fft_freqs > f_center) & (fft_freqs <= f_right))[0]
        if len(down_idx) > 0 and (f_right - f_center) > 0:
            weights[i, down_idx] = (f_right - fft_freqs[down_idx]) / (f_right - f_center)
            
    return weights

def extract_lfcc(y, sr=16000, n_fft=1024, hop_length=256, win_length=512, n_lfcc=40, n_filters=40):
    """
    Computes Linear Frequency Cepstral Coefficients (LFCC) from audio waveform y:
    1. STFT Power Spectrum |X(k)|^2
    2. Linear Filterbank Energy Pooling
    3. Log-energy compression
    4. Discrete Cosine Transform (DCT-II)
    Returns: lfcc matrix of shape (n_lfcc, n_frames)
    """
    # 1. STFT Power Spectrum
    D = librosa.stft(y=y, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window='hann')
    power_spec = np.abs(D) ** 2
    
    # 2. Linear Filterbank Matrix
    fb = build_linear_filterbank(sr=sr, n_fft=n_fft, n_filters=n_filters, f_min=0.0, f_max=float(sr // 2))
    
    # 3. Filterbank Energies (n_filters, n_frames)
    fb_energies = np.dot(fb, power_spec)
    
    # 4. Log-compression with numerical floor
    log_fb = np.log(fb_energies + 1e-10)
    
    # 5. Discrete Cosine Transform (Type-II, Ortho normalized) along filter axis
    lfcc = scipy.fftpack.dct(log_fb, type=2, axis=0, norm='ortho')[:n_lfcc, :]
    
    return lfcc

def extract_lfcc_acoustic_features(y, sr=16000, custom_feats_12=None):
    """
    Extracts 92-dimensional acoustic feature vector with LFCC replacing MFCC:
    [0:12]  = 12 Custom Acoustic Features
    [12:52] = 40 LFCC Means
    [52:92] = 40 LFCC Standard Deviations
    """
    lfccs = extract_lfcc(y, sr=sr, n_fft=1024, hop_length=256, win_length=512, n_lfcc=40, n_filters=40)
    lfcc_means = np.mean(lfccs, axis=1)
    lfcc_stds = np.std(lfccs, axis=1)
    
    if custom_feats_12 is None:
        # Compute the 12 custom acoustic features if not supplied
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        valid_f0 = f0[voiced_flag] if (f0 is not None and voiced_flag is not None) else []
        pitch_mean = np.mean(valid_f0) if len(valid_f0) > 0 else 0.0
        pitch_std = np.std(valid_f0) if len(valid_f0) > 0 else 0.0
        voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
        
        rms = librosa.feature.rms(y=y)[0]
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))
        
        y_harmonic = librosa.effects.harmonic(y)
        y_noise = y - y_harmonic
        p_harm = float(np.mean(y_harmonic**2))
        p_noise = float(np.mean(y_noise**2))
        hnr = float(10 * np.log10(p_harm / (p_noise + 1e-9))) if p_noise > 0 else 30.0
        hnr = np.clip(hnr, 0.0, 45.0)
        
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        flux = librosa.onset.onset_strength(y=y, sr=sr)
        
        custom_feats_12 = np.array([
            pitch_mean, pitch_std, rms_mean, rms_std, voiced_ratio, hnr,
            np.mean(cent), np.std(cent), np.mean(flatness), np.std(flatness),
            np.mean(flux), np.std(flux)
        ])
        
    return np.concatenate([custom_feats_12, lfcc_means, lfcc_stds])

LFCC_FEATURE_NAMES = [
    "Pitch Mean", "Pitch Std", "RMS Mean", "RMS Std", "Voiced %", "HNR",
    "Centroid Mean", "Centroid Std", "Flatness Mean", "Flatness Std", "Flux Mean", "Flux Std"
] + [f"LFCC_{i}" for i in range(1, 41)] + [f"LFCC_Std_{i}" for i in range(1, 41)]

if __name__ == "__main__":
    # Smoke test on synthetic sinusoidal and noise signal
    sr = 16000
    t = np.linspace(0, 1.0, sr)
    test_signal = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(sr)
    
    lfcc_mat = extract_lfcc(test_signal, sr=sr)
    print("LFCC Matrix Shape:", lfcc_mat.shape)
    assert lfcc_mat.shape[0] == 40
    assert np.all(np.isfinite(lfcc_mat))
    
    full_feats = extract_lfcc_acoustic_features(test_signal, sr=sr)
    print("Full LFCC Feature Vector Shape:", full_feats.shape)
    assert full_feats.shape == (92,)
    assert np.all(np.isfinite(full_feats))
    print("✓ LFCC Extractor passed unit tests!")
