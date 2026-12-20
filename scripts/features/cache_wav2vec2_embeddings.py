import os
import sys
import json
import time
import pathlib
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

def load_audio_16k(audio_path, target_sr=16000, max_seconds=3.0):
    """Load audio, convert to mono, resample to 16kHz, pad or truncate to max_seconds."""
    max_samples = int(target_sr * max_seconds)
    try:
        wav, sr = sf.read(audio_path, dtype="float32")
    except Exception:
        wav, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        
    if len(wav.shape) > 1:
        wav = np.mean(wav, axis=1)
        
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    elif len(wav) < max_samples:
        wav = np.pad(wav, (0, max_samples - len(wav)), mode='constant')
        
    # Standard audio zero-mean unit-variance normalization
    std = np.std(wav)
    if std > 1e-6:
        wav = (wav - np.mean(wav)) / std
        
    return wav

def extract_embeddings_for_manifest():
    print("=" * 80)
    print("EXTRACTING & CACHING WAV2VEC2 EMBEDDINGS")
    print("=" * 80)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading pretrained Wav2Vec2 model (facebook/wav2vec2-base)...")
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    model.eval()
    model.to(device)
    
    manifest_path = "dataset/multi_corpus_manifest.json"
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"{manifest_path} not found! Run scripts/prepare_diverse_corpus.py first.")
        
    with open(manifest_path) as f:
        manifest = json.load(f)
        
    samples = manifest["samples"]
    print(f"Total multi-corpus samples to extract: {len(samples)}")
    
    splits = {"train": [], "dev": [], "untouched_test": []}
    
    t0 = time.time()
    batch_size = 16
    
    for sp in ["train", "dev", "untouched_test"]:
        sp_samples = [s for s in samples if s["split"] == sp]
        print(f"\nProcessing split '{sp}' ({len(sp_samples)} samples)...")
        
        all_vecs = []
        all_labels = []
        all_spoof_types = []
        all_datasets = []
        all_sample_ids = []
        
        for i in range(0, len(sp_samples), batch_size):
            batch = sp_samples[i:i+batch_size]
            waveforms = []
            valid_batch_items = []
            
            for item in batch:
                p = item["audio_path"]
                if not os.path.exists(p):
                    print(f"Warning: Missing audio {p}, skipping.")
                    continue
                try:
                    w = load_audio_16k(p)
                    waveforms.append(w)
                    valid_batch_items.append(item)
                except Exception as e:
                    print(f"Warning: Error loading {p}: {e}")
                    continue
                    
            if not waveforms:
                continue
                
            input_tensor = torch.tensor(np.array(waveforms), dtype=torch.float32, device=device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                # Mean pool over time dimension (dim=1)
                pooled = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                
            for vec, item in zip(pooled, valid_batch_items):
                all_vecs.append(vec)
                all_labels.append(item["label"])
                all_spoof_types.append(item["spoof_type"])
                all_datasets.append(item["dataset"])
                all_sample_ids.append(item["sample_id"])
                
            if (i + batch_size) % 160 == 0 or (i + batch_size) >= len(sp_samples):
                print(f"  Processed {min(i + batch_size, len(sp_samples))}/{len(sp_samples)} [{time.time()-t0:.1f}s]")
                
        splits[sp] = {
            "embeddings": torch.tensor(np.array(all_vecs), dtype=torch.float32),
            "labels": torch.tensor(np.array(all_labels), dtype=torch.float32),
            "spoof_types": all_spoof_types,
            "datasets": all_datasets,
            "sample_ids": all_sample_ids
        }
        print(f"  Split '{sp}' extracted: {len(all_vecs)} embeddings of shape {splits[sp]['embeddings'].shape}")

    # Also extract Diagnostic Set A (120 clips)
    print("\nExtracting Diagnostic Set A (120 external clips)...")
    diag_a_path = "audio_dataset_subsets/manifest.json"
    if os.path.exists(diag_a_path):
        with open(diag_a_path) as f:
            diag_a = json.load(f)
        diag_a_samples = diag_a.get("samples", [])
        d_vecs, d_labels, d_spoof, d_ds, d_ids = [], [], [], [], []
        for s in diag_a_samples:
            p = os.path.join("audio_dataset_subsets", s["path"])
            if os.path.exists(p):
                w = load_audio_16k(p)
                inp = torch.tensor(np.array([w]), dtype=torch.float32, device=device)
                with torch.no_grad():
                    vec = model(inp).last_hidden_state.mean(dim=1).cpu().numpy()[0]
                d_vecs.append(vec)
                d_labels.append(s["label"])
                d_spoof.append("bonafide" if s["label"] == 0 else "synthesis")
                d_ds.append(s["dataset"])
                d_ids.append(s["path"])
        splits["diagnostic_a_120"] = {
            "embeddings": torch.tensor(np.array(d_vecs), dtype=torch.float32),
            "labels": torch.tensor(np.array(d_labels), dtype=torch.float32),
            "spoof_types": d_spoof,
            "datasets": d_ds,
            "sample_ids": d_ids
        }
        print(f"Diagnostic Set A extracted: {len(d_vecs)} samples.")
        
    out_cache_path = "dataset/cache_wav2vec2_multicorpus.pt"
    torch.save(splits, out_cache_path)
    print(f"\nSuccessfully saved all embeddings to {out_cache_path} ({os.path.getsize(out_cache_path) / 1e6:.1f} MB)")

if __name__ == "__main__":
    extract_embeddings_for_manifest()
