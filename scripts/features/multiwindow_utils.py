"""
Multi-window audio processing with consistent time-synchronized feature extraction
and configurable dev aggregation methods.
"""
import numpy as np
import librosa
import torch

def slice_audio_into_windows(y, sr=16000, window_sec=4.0, hop_sec=2.0):
    """
    Slices raw audio into window_sec-second windows with hop_sec step.
    Explicitly handles empty and short audio:
      - Empty or None -> single zero window (window_sec * sr)
      - Short (<= window_sec) -> zero-padded to window_sec * sr
      - Long -> sliding windows + terminal window covering any trailing residual speech.
    """
    win_len = int(window_sec * sr) # 64,000 samples at 16 kHz
    hop_len = int(hop_sec * sr)    # 32,000 samples at 16 kHz
    
    if y is None or len(y) == 0:
        return [np.zeros(win_len, dtype=np.float32)]
        
    total_len = len(y)
    
    if total_len <= win_len:
        y_padded = np.pad(y, (0, win_len - total_len), 'constant')
        return [y_padded]
    
    windows = []
    start = 0
    while start + win_len <= total_len:
        windows.append(y[start : start + win_len])
        start += hop_len
        
    # Trailing window coverage: if end of recording has uncovered residual samples,
    # include a terminal window aligned to the end of the recording to guarantee full coverage.
    last_end = (start - hop_len) + win_len
    if total_len > last_end:
        windows.append(y[total_len - win_len : total_len])
        
    return windows

def extract_window_features(w, sr=16000):
    """
    Extracts time-synchronized Log-Mel Spectrogram (Branch A) and 
    92 Handcrafted Acoustic Features (Branch B) on the EXACT same 4.0-second window.
    """
    # 1. Branch A: Log-Mel Spectrogram (128 mel bins, 251 frames)
    mel = librosa.feature.melspectrogram(
        y=w, sr=sr, n_fft=1024, hop_length=256, win_length=512, n_mels=128
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # 2. Branch B: 92 Handcrafted Acoustic Descriptors on w
    # Temporal & glottal features
    f0, voiced_flag, voiced_probs = librosa.pyin(
        w, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr
    )
    valid_f0 = f0[voiced_flag] if (f0 is not None and voiced_flag is not None) else []
    pitch_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
    pitch_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
    
    rms = librosa.feature.rms(y=w)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    
    # HNR Proxy
    w_harm = librosa.effects.harmonic(w)
    w_noise = w - w_harm
    p_harm = float(np.mean(w_harm ** 2))
    p_noise = float(np.mean(w_noise ** 2))
    hnr = float(10 * np.log10(p_harm / (p_noise + 1e-9))) if p_noise > 0 else 30.0
    hnr = np.clip(hnr, 0.0, 45.0)
    
    cent = librosa.feature.spectral_centroid(y=w, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=w)[0]
    flux = librosa.onset.onset_strength(y=w, sr=sr)
    
    mfccs = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=40)
    
    custom_feats = np.array([
        pitch_mean, pitch_std, rms_mean, rms_std, voiced_ratio, hnr,
        np.mean(cent), np.std(cent), np.mean(flatness), np.std(flatness),
        np.mean(flux), np.std(flux)
    ])
    
    acoustic_features = np.concatenate([
        custom_feats, np.mean(mfccs, axis=1), np.std(mfccs, axis=1)
    ])
    
    return mel_db, acoustic_features

def aggregate_scores(scores, method='mean'):
    """
    Aggregates window-level probabilities into a single recording score.
    """
    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) == 1:
        return float(scores[0])
    
    if method == 'mean':
        return float(np.mean(scores))
    elif method == 'max':
        return float(np.max(scores))
    elif method == 'median':
        return float(np.median(scores))
    elif method == 'top2_mean':
        sorted_scores = np.sort(scores)[::-1]
        top_k = min(2, len(sorted_scores))
        return float(np.mean(sorted_scores[:top_k]))
    elif method == 'trimmed_mean':
        if len(scores) >= 3:
            sorted_scores = np.sort(scores)
            return float(np.mean(sorted_scores[1:-1]))
        return float(np.mean(scores))
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

def predict_multiwindow(model, y, sr=16000, window_sec=4.0, hop_sec=2.0, agg_method='mean', device='cpu'):
    """
    Runs multi-window inference over audio y.
    """
    windows = slice_audio_into_windows(y, sr=sr, window_sec=window_sec, hop_sec=hop_sec)
    window_scores = []
    
    model.eval()
    with torch.no_grad():
        for w in windows:
            mel_db, feats = extract_window_features(w, sr=sr)
            t_mel = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
            p = model(t_mel, t_feat).item()
            window_scores.append(p)
            
    final_score = aggregate_scores(window_scores, method=agg_method)
    return final_score, window_scores
