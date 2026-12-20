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
    
    audio_path = os.path.join(audio_dir, f"{file_id}.flac")
    out_path = os.path.join(cache_dir, f"{file_id}.npz")
    config_fingerprint = json.dumps(CONFIG, sort_keys=True)
    
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        return {"file_id": file_id, "label": label, "status": "success_reused"}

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
    with open(protocol_path, 'r') as f:
        lines = f.readlines()
        
    args_list = [(line, audio_dir, cache_dir) for line in lines]
    num_cores = max(1, cpu_count() - 1)
    
    successes = 0
    failures = 0
    
    with Pool(num_cores) as p:
        for res in tqdm(p.imap_unordered(process_file, args_list), total=len(args_list)):
            if res is not None:
                if 'success' in res['status']: successes += 1
                else: failures += 1
                    
    print(f"\nFinished caching {os.path.basename(protocol_path)}: {successes} Success, {failures} Fails")

if __name__ == "__main__":
    print("Starting PA Train Cache...")
    cache_partition(
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt",
        "dataset/PA/PA/ASVspoof2019_PA_train/flac",
        "dataset/cache/train_pa"
    )
    print("Starting PA Dev Cache...")
    cache_partition(
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt",
        "dataset/PA/PA/ASVspoof2019_PA_dev/flac",
        "dataset/cache/dev_pa"
    )
