import os
import sys
import json
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_utils import preprocess_and_extract, CONFIG, FEATURE_NAMES

warnings.filterwarnings('ignore')

def process_file(args):
    line, audio_dir, cache_dir = args
    parts = line.strip().split()
    if len(parts) < 5: return None
    file_id = parts[1]
    label_str = parts[4]
    label = 0.0 if label_str == 'bonafide' else 1.0
    # Accept both .wav and .flac
    audio_path = os.path.join(audio_dir, f"{file_id}.flac")
    if not os.path.exists(audio_path):
        audio_path = os.path.join(audio_dir, f"{file_id}.wav")
    
    out_path = os.path.join(cache_dir, f"{file_id}.npz")
    config_fingerprint = json.dumps(CONFIG, sort_keys=True)
    
    # Validation step for existing cache
    if os.path.exists(out_path):
        try:
            data = np.load(out_path)
            mel_db = data['mel_db']
            feats = data['acoustic_features']
            saved_config = str(data.get('config_str', ''))
            
            if saved_config != config_fingerprint:
                raise ValueError("Config fingerprint mismatch")
            if mel_db.shape[0] != 128 or feats.shape[0] != 92 or not np.isfinite(mel_db).all() or not np.isfinite(feats).all():
                raise ValueError("Corrupt or incompatible cache file")
            return {"file_id": file_id, "label": label, "status": "success_reused"}
        except Exception:
            pass # Regenerate
            
    try:
        mel_db, acoustic_features, y, sr = preprocess_and_extract(audio_path)
        np.savez_compressed(
            out_path, mel_db=mel_db, acoustic_features=acoustic_features, 
            label=label, file_id=file_id, config_str=config_fingerprint
        )
        return {"file_id": file_id, "label": label, "status": "success_new"}
    except Exception as e:
        return {"file_id": file_id, "label": label, "status": "error", "message": str(e)}

def cache_partition(protocol_path, audio_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "config.json"), "w") as f:
        json.dump({"config": CONFIG, "feature_names": FEATURE_NAMES}, f)
        
    with open(protocol_path, 'r') as f:
        lines = f.readlines()
        
    args_list = [(line, audio_dir, cache_dir) for line in lines]
    
    num_cores = max(1, cpu_count() - 1)
    
    successes_new = 0
    successes_reused = 0
    failures = 0
    errors = []
    class_counts = {0.0: 0, 1.0: 0}
    
    with Pool(num_cores) as p:
        for res in tqdm(p.imap_unordered(process_file, args_list), total=len(args_list), desc=f"Caching {os.path.basename(protocol_path)}"):
            if res is not None:
                if res['status'] == 'success_new':
                    successes_new += 1
                    class_counts[res['label']] += 1
                elif res['status'] == 'success_reused':
                    successes_reused += 1
                    class_counts[res['label']] += 1
                else:
                    failures += 1
                    errors.append((res['file_id'], res['message']))
                    
    print(f"\n--- Cache Report for {os.path.basename(protocol_path)} ---")
    print(f"Total Success: {successes_new + successes_reused} (Newly Extracted: {successes_new}, Reused: {successes_reused}) | Failures: {failures}")
    print(f"Class Counts -> Humans (0.0): {class_counts[0.0]}, Fakes (1.0): {class_counts[1.0]}")
    if failures > 0:
        print(f"Sample Errors: {errors[:5]}")
        with open(os.path.join(cache_dir, "errors.json"), "w") as f:
            json.dump(errors, f)

if __name__ == "__main__":
    train_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    train_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_train/flac"
    train_cache_dir = "dataset/cache/train"
    
    dev_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
    dev_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_dev/flac"
    dev_cache_dir = "dataset/cache/dev"
    
    eval_protocol = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    eval_audio_dir = "dataset/LA/LA/ASVspoof2019_LA_eval/flac"
    eval_cache_dir = "dataset/cache/eval"
    
    print("Starting Train Cache...")
    cache_partition(train_protocol, train_audio_dir, train_cache_dir)
    print("Starting Dev Cache...")
    cache_partition(dev_protocol, dev_audio_dir, dev_cache_dir)
    print("Starting Eval Cache...")
    cache_partition(eval_protocol, eval_audio_dir, eval_cache_dir)
