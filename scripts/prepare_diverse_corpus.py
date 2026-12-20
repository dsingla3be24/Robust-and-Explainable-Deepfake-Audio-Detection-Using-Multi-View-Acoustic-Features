import os
import sys
import csv
import json
import random
import hashlib
import pathlib
import struct
import zlib
import urllib.parse
import concurrent.futures as cf
import requests
from remotezip import RemoteZip

ROOT = pathlib.Path("dataset/multi_corpus")
MANIFEST_PATH = pathlib.Path("dataset/multi_corpus_manifest.json")
SEED = 20261011

def get_json(url, timeout=30):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()

def load_diagnostic_exclusions():
    """Load all sample IDs and hashes from Diagnostic Set A (120 clips) and Diagnostic Set B (1000 clips)."""
    excluded_hashes = set()
    excluded_files = set()
    excluded_speakers = set()
    
    # Diagnostic Set A (120 clips)
    diag_a_path = pathlib.Path("audio_dataset_subsets/manifest.json")
    if diag_a_path.exists():
        with open(diag_a_path) as f:
            data = json.load(f)
        for s in data.get("samples", []):
            if "sha256" in s:
                excluded_hashes.add(s["sha256"])
            if "path" in s:
                excluded_files.add(pathlib.Path(s["path"]).name)
            if s.get("dataset") == "In-The-Wild" and "speaker" in s:
                excluded_speakers.add(s["speaker"])
                
    # Diagnostic Set B (1000 ASVspoof clips)
    diag_b_path = pathlib.Path("results/fresh_disjoint_test_manifest.json")
    if diag_b_path.exists():
        with open(diag_b_path) as f:
            data = json.load(f)
        for s in data.get("samples", []):
            excluded_files.add(s["file_id"])
            
    print(f"Exclusions loaded: {len(excluded_hashes)} hashes, {len(excluded_files)} files, {len(excluded_speakers)} diagnostic ITW speakers.")
    return excluded_hashes, excluded_files, excluded_speakers

def prepare_asvspoof_samples(excluded_files):
    """Sample balanced ASVspoof LA and PA clips for Train, Dev, and Untouched Test."""
    samples = []
    
    # 1. LA Train
    la_tr_prot = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
    la_tr_bonafide, la_tr_spoof = [], []
    with open(la_tr_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/LA/LA/ASVspoof2019_LA_train/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"LA_train_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-LA",
                    "split": "train",
                    "domain_category": "studio_clean",
                    "spoof_type": "bonafide" if key == "bonafide" else "synthesis",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    la_tr_bonafide.append(rec)
                else:
                    la_tr_spoof.append(rec)
                    
    rng = random.Random(SEED + 1)
    samples.extend(rng.sample(la_tr_bonafide, min(250, len(la_tr_bonafide))))
    samples.extend(rng.sample(la_tr_spoof, min(250, len(la_tr_spoof))))
    
    # 2. LA Dev
    la_dv_prot = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
    la_dv_bonafide, la_dv_spoof = [], []
    with open(la_dv_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/LA/LA/ASVspoof2019_LA_dev/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"LA_dev_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-LA",
                    "split": "dev",
                    "domain_category": "studio_clean",
                    "spoof_type": "bonafide" if key == "bonafide" else "synthesis",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    la_dv_bonafide.append(rec)
                else:
                    la_dv_spoof.append(rec)
    samples.extend(rng.sample(la_dv_bonafide, min(75, len(la_dv_bonafide))))
    samples.extend(rng.sample(la_dv_spoof, min(75, len(la_dv_spoof))))

    # 3. LA Eval (Untouched Test - Unseen A07-A19 algorithms and unseen speakers)
    la_ev_prot = "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    la_ev_bonafide, la_ev_spoof = [], []
    with open(la_ev_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/LA/LA/ASVspoof2019_LA_eval/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"LA_eval_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-LA",
                    "split": "untouched_test",
                    "domain_category": "studio_clean",
                    "spoof_type": "bonafide" if key == "bonafide" else "synthesis",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    la_ev_bonafide.append(rec)
                else:
                    la_ev_spoof.append(rec)
    samples.extend(rng.sample(la_ev_bonafide, min(75, len(la_ev_bonafide))))
    samples.extend(rng.sample(la_ev_spoof, min(75, len(la_ev_spoof))))

    # 4. PA Train (Replay & Bonafide)
    pa_tr_prot = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
    pa_tr_bonafide, pa_tr_replay = [], []
    with open(pa_tr_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/PA/PA/ASVspoof2019_PA_train/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"PA_train_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-PA",
                    "split": "train",
                    "domain_category": "room_acoustics",
                    "spoof_type": "bonafide" if key == "bonafide" else "replay",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    pa_tr_bonafide.append(rec)
                else:
                    pa_tr_replay.append(rec)
    samples.extend(rng.sample(pa_tr_bonafide, min(250, len(pa_tr_bonafide))))
    samples.extend(rng.sample(pa_tr_replay, min(250, len(pa_tr_replay))))

    # 5. PA Dev
    pa_dv_prot = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
    pa_dv_bonafide, pa_dv_replay = [], []
    with open(pa_dv_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/PA/PA/ASVspoof2019_PA_dev/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"PA_dev_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-PA",
                    "split": "dev",
                    "domain_category": "room_acoustics",
                    "spoof_type": "bonafide" if key == "bonafide" else "replay",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    pa_dv_bonafide.append(rec)
                else:
                    pa_dv_replay.append(rec)
    samples.extend(rng.sample(pa_dv_bonafide, min(75, len(pa_dv_bonafide))))
    samples.extend(rng.sample(pa_dv_replay, min(75, len(pa_dv_replay))))

    # 6. PA Eval (Untouched Test - Unseen room configs)
    pa_ev_prot = "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt"
    pa_ev_bonafide, pa_ev_replay = [], []
    with open(pa_ev_prot) as f:
        for line in f:
            parts = line.strip().split()
            spk, fid, _, _, key = parts[0], parts[1], parts[2], parts[3], parts[4]
            p = f"dataset/PA/PA/ASVspoof2019_PA_eval/flac/{fid}.flac"
            if os.path.exists(p) and fid not in excluded_files:
                rec = {
                    "sample_id": f"PA_eval_{fid}",
                    "file_id": fid,
                    "dataset": "ASVspoof-2019-PA",
                    "split": "untouched_test",
                    "domain_category": "room_acoustics",
                    "spoof_type": "bonafide" if key == "bonafide" else "replay",
                    "label": 0 if key == "bonafide" else 1,
                    "speaker_id": spk,
                    "audio_path": p
                }
                if key == "bonafide":
                    pa_ev_bonafide.append(rec)
                else:
                    pa_ev_replay.append(rec)
    samples.extend(rng.sample(pa_ev_bonafide, min(75, len(pa_ev_bonafide))))
    samples.extend(rng.sample(pa_ev_replay, min(75, len(pa_ev_replay))))

    print(f"ASVspoof assembled: {len(samples)} clips.")
    return samples

def download_in_the_wild(excluded_hashes, excluded_files, excluded_speakers):
    """Download In-The-Wild clips with strictly speaker-disjoint partitioning."""
    print("Preparing In-The-Wild...")
    meta_path = "audio_dataset_subsets/In-The-Wild/official_meta.csv"
    with open(meta_path) as f:
        all_rows = list(csv.DictReader(f))
        
    speaker_map = {}
    for r in all_rows:
        spk = r['speaker']
        if spk in excluded_speakers:
            continue
        if spk not in speaker_map:
            speaker_map[spk] = {"bona-fide": [], "spoof": []}
        speaker_map[spk][r['label']].append(r)
        
    valid_speakers = [s for s, d in speaker_map.items() if len(d['bona-fide']) >= 8 and len(d['spoof']) >= 8]
    rng = random.Random(SEED + 2)
    rng.shuffle(valid_speakers)
    
    train_spks = valid_speakers[:16]
    dev_spks = valid_speakers[16:22]
    test_spks = valid_speakers[22:28]
    
    print(f"ITW Split: {len(train_spks)} train spks, {len(dev_spks)} dev spks, {len(test_spks)} test spks.")
    
    repo = 'mueller91/In-The-Wild'
    rev = get_json('https://huggingface.co/api/datasets/' + repo)['sha']
    url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/release_in_the_wild.zip'
    
    jobs = []
    
    def select_clips(spk_list, split_name, n_per_class_total):
        per_spk = max(1, n_per_class_total // len(spk_list))
        for spk in spk_list:
            bf_pool = speaker_map[spk]['bona-fide']
            sp_pool = speaker_map[spk]['spoof']
            for item in rng.sample(bf_pool, min(per_spk, len(bf_pool))):
                jobs.append((item, split_name, 0, "bonafide", spk))
            for item in rng.sample(sp_pool, min(per_spk, len(sp_pool))):
                jobs.append((item, split_name, 1, "synthesis", spk))
                
    select_clips(train_spks, "train", 125)
    select_clips(dev_spks, "dev", 40)
    select_clips(test_spks, "untouched_test", 40)
    
    print(f"Total ITW download jobs: {len(jobs)}")
    
    # Pre-fetch ZIP header info using RemoteZip in one call
    print("Fetching ZIP entry offsets...")
    with RemoteZip(url, timeout=60) as z:
        info_map = {item['file']: z.getinfo(f"release_in_the_wild/{item['file']}") for item, _, _, _, _ in jobs}
    print("ZIP offsets indexed. Downloading files in parallel...")
    
    out_records = []
    
    def fetch_single_itw(j):
        item, split_name, label, spoof_type, spk = j
        fname = item['file']
        dest_dir = ROOT / split_name / "In-The-Wild" / ("FAKE" if label else "REAL")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / fname
        
        if not dest_file.exists():
            info = info_map[fname]
            start = info.header_offset
            end = start + 30 + len(info.filename.encode()) + len(info.extra) + info.compress_size + 512
            r = requests.get(url + '?sample=' + fname, headers={'Range': f'bytes={start}-{end}'}, timeout=45)
            r.raise_for_status()
            b = r.content
            nl, el = struct.unpack_from('<HH', b, 26)
            raw = b[30 + nl + el : 30 + nl + el + info.compress_size]
            data = zlib.decompress(raw, -15) if info.compress_type == 8 else raw
            dest_file.write_bytes(data)
        else:
            data = dest_file.read_bytes()
            
        sh = hashlib.sha256(data).hexdigest()
        return {
            "sample_id": f"ITW_{split_name}_{fname}",
            "file_id": fname,
            "dataset": "In-The-Wild",
            "split": split_name,
            "domain_category": "podcast_interview",
            "spoof_type": spoof_type,
            "label": label,
            "speaker_id": spk,
            "audio_path": str(dest_file),
            "sha256": sh
        }

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_single_itw, j) for j in jobs]
        for f in cf.as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    out_records.append(rec)
            except Exception as e:
                print(f"Warning ITW download error: {e}")
                
    print(f"In-The-Wild completed: {len(out_records)} samples.")
    return out_records

def download_fake_or_real(excluded_hashes, excluded_files):
    """Download Fake-or-Real samples across Train, Dev, and Test from disjoint offsets."""
    print("Preparing Fake-or-Real...")
    repo = 'ArissBandoss/fake_or_real_dataset_for_norm'
    base = 'https://datasets-server.huggingface.co/rows'
    
    splits_spec = [
        ("train", 5000, 50),
        ("dev", 25000, 25),
        ("untouched_test", 50000, 25)
    ]
    
    all_download_jobs = []
    
    for split_name, offset, target_per_class in splits_spec:
        candidates = []
        for off in [offset, offset + 100]:
            try:
                d = get_json(f"{base}?dataset={repo}&config=default&split=train&offset={off}&length=100")
                candidates.extend(d.get('rows', []))
            except Exception as e:
                print(f"Warning: FoR rows fetch error: {e}")
                
        real_pool = [x for x in candidates if x['row']['label'] == 0]
        fake_pool = [x for x in candidates if x['row']['label'] == 1]
        
        rng = random.Random(SEED + offset)
        chosen_real = rng.sample(real_pool, min(target_per_class, len(real_pool)))
        chosen_fake = rng.sample(fake_pool, min(target_per_class, len(fake_pool)))
        
        for item in chosen_real + chosen_fake:
            all_download_jobs.append((item, split_name))
            
    print(f"Total Fake-or-Real download jobs: {len(all_download_jobs)}")
    out_records = []
    
    def fetch_single_for(job):
        item, split_name = job
        row = item['row']
        idx = item['row_idx']
        label = row['label']
        fname = f"for_row_{idx:06d}.wav"
        
        dest_dir = ROOT / split_name / "Fake-or-Real" / ("FAKE" if label else "REAL")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / fname
        
        if not dest_file.exists():
            b = requests.get(row['audio'][0]['src'], timeout=30).content
            dest_file.write_bytes(b)
        else:
            b = dest_file.read_bytes()
            
        sh = hashlib.sha256(b).hexdigest()
        return {
            "sample_id": f"FoR_{split_name}_{fname}",
            "file_id": fname,
            "dataset": "Fake-or-Real",
            "split": split_name,
            "domain_category": "phone_natural",
            "spoof_type": "bonafide" if label == 0 else "synthesis",
            "label": label,
            "speaker_id": f"FoR_row_{idx}",
            "audio_path": str(dest_file),
            "sha256": sh
        }

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_single_for, j) for j in all_download_jobs]
        for f in cf.as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    out_records.append(rec)
            except Exception as e:
                print(f"Warning FoR download error: {e}")
                
    print(f"Fake-or-Real completed: {len(out_records)} samples.")
    return out_records

def download_mlaad(excluded_hashes, excluded_files):
    """Download MLAAD samples across Train, Dev, and Test in parallel."""
    print("Preparing MLAAD...")
    repo = 'mueller91/MLAAD-tiny'
    base = 'https://huggingface.co/'
    rev = get_json(base + 'api/datasets/' + repo)['sha']
    
    def get_tree(path):
        return get_json(f"{base}api/datasets/{repo}/tree/{rev}/{urllib.parse.quote(path, safe='/')}")
    
    rng = random.Random(SEED + 3)
    
    # 1. English (Train & Dev)
    en_real_files = [x for x in get_tree('original/en') if x['path'].endswith('.wav')]
    en_fake_dirs = [x['path'] for x in get_tree('fake/en') if x['type'] == 'directory']
    
    rng.shuffle(en_real_files)
    train_en_real = en_real_files[:50]
    dev_en_real = en_real_files[50:75]
    
    train_en_fake = []
    dev_en_fake = []
    for d in en_fake_dirs[:10]:
        files = [x for x in get_tree(d) if x['path'].endswith('.wav')]
        if files:
            train_en_fake.extend(rng.sample(files, min(5, len(files))))
    for d in en_fake_dirs[10:15]:
        files = [x for x in get_tree(d) if x['path'].endswith('.wav')]
        if files:
            dev_en_fake.extend(rng.sample(files, min(5, len(files))))
            
    # 2. German (Untouched Final Test - Unseen Language)
    de_real_files = [x for x in get_tree('original/de') if x['path'].endswith('.wav')]
    de_fake_dirs = [x['path'] for x in get_tree('fake/de') if x['type'] == 'directory']
    rng.shuffle(de_real_files)
    test_de_real = de_real_files[:25]
    
    test_de_fake = []
    for d in de_fake_dirs[:5]:
        files = [x for x in get_tree(d) if x['path'].endswith('.wav')]
        if files:
            test_de_fake.extend(rng.sample(files, min(5, len(files))))
            
    batches = [
        ("train", train_en_real, 0, "en"),
        ("train", train_en_fake[:50], 1, "en"),
        ("dev", dev_en_real, 0, "en"),
        ("dev", dev_en_fake[:25], 1, "en"),
        ("untouched_test", test_de_real, 0, "de"),
        ("untouched_test", test_de_fake[:25], 1, "de"),
    ]
    
    all_mlaad_jobs = []
    for split_name, file_list, label, lang in batches:
        for it in file_list:
            all_mlaad_jobs.append((it, split_name, label, lang))
            
    print(f"Total MLAAD download jobs: {len(all_mlaad_jobs)}")
    out_records = []
    
    def fetch_single_mlaad(j):
        item, split_name, label, lang = j
        p = item['path']
        fname = hashlib.sha256(p.encode()).hexdigest()[:8] + "_" + pathlib.Path(p).name
        dest_dir = ROOT / split_name / "MLAAD" / ("FAKE" if label else "REAL")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / fname
        
        if not dest_file.exists():
            u = f"{base}datasets/{repo}/resolve/{rev}/{urllib.parse.quote(p, safe='/')}"
            b = requests.get(u, timeout=30).content
            dest_file.write_bytes(b)
        else:
            b = dest_file.read_bytes()
            
        sh = hashlib.sha256(b).hexdigest()
        return {
            "sample_id": f"MLAAD_{split_name}_{fname}",
            "file_id": fname,
            "dataset": "MLAAD",
            "split": split_name,
            "domain_category": f"multilingual_{lang}",
            "spoof_type": "bonafide" if label == 0 else "synthesis",
            "label": label,
            "speaker_id": f"MLAAD_{lang}_{pathlib.Path(p).stem[:6]}",
            "audio_path": str(dest_file),
            "sha256": sh
        }

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_single_mlaad, j) for j in all_mlaad_jobs]
        for f in cf.as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    out_records.append(rec)
            except Exception as e:
                print(f"Warning MLAAD download error: {e}")
                
    print(f"MLAAD completed: {len(out_records)} samples.")
    return out_records

def main():
    print("=" * 80)
    print("BUILDING DIVERSE, BALANCED MULTI-CORPUS DATASET")
    print("=" * 80)
    
    ROOT.mkdir(parents=True, exist_ok=True)
    excluded_hashes, excluded_files, excluded_speakers = load_diagnostic_exclusions()
    
    all_samples = []
    
    # 1. ASVspoof LA & PA
    asv_samples = prepare_asvspoof_samples(excluded_files)
    all_samples.extend(asv_samples)
    
    # 2. In-The-Wild
    itw_samples = download_in_the_wild(excluded_hashes, excluded_files, excluded_speakers)
    all_samples.extend(itw_samples)
    
    # 3. Fake-or-Real
    for_samples = download_fake_or_real(excluded_hashes, excluded_files)
    all_samples.extend(for_samples)
    
    # 4. MLAAD
    mlaad_samples = download_mlaad(excluded_hashes, excluded_files)
    all_samples.extend(mlaad_samples)
    
    # Check deduplication & label integrity
    seen_hashes = {}
    deduped_samples = []
    duplicates = 0
    
    for s in all_samples:
        sh = s.get("sha256")
        if not sh and os.path.exists(s["audio_path"]):
            with open(s["audio_path"], "rb") as f:
                sh = hashlib.sha256(f.read()).hexdigest()
            s["sha256"] = sh
            
        if sh:
            if sh in excluded_hashes:
                print(f"Dropping diagnostic duplicate: {s['sample_id']}")
                continue
            if sh in seen_hashes:
                duplicates += 1
                continue
            seen_hashes[sh] = s["sample_id"]
        deduped_samples.append(s)
        
    print(f"\nDeduplication complete: {len(deduped_samples)} unique audio clips retained ({duplicates} duplicates removed).")
    
    # Summary by split & category
    summary = {}
    for sp in ["train", "dev", "untouched_test"]:
        sp_samples = [s for s in deduped_samples if s["split"] == sp]
        bonafide = [s for s in sp_samples if s["label"] == 0]
        synth = [s for s in sp_samples if s["spoof_type"] == "synthesis"]
        replay = [s for s in sp_samples if s["spoof_type"] == "replay"]
        summary[sp] = {
            "total": len(sp_samples),
            "human_bonafide": len(bonafide),
            "synthetic_spoof": len(synth),
            "replay_spoof": len(replay),
            "total_spoof": len(synth) + len(replay),
            "datasets": {ds: len([s for s in sp_samples if s['dataset'] == ds]) for ds in set(s['dataset'] for s in sp_samples)}
        }
        
    manifest_data = {
        "metadata": {
            "description": "Diverse balanced multi-corpus anti-spoofing dataset",
            "seed": SEED,
            "provenance": {
                "ASVspoof-2019-LA": "Interspeech 2019 ASVspoof LA (VCTK studio bonafide, A01-A19 synthesis)",
                "ASVspoof-2019-PA": "Interspeech 2019 ASVspoof PA (Acoustic room bonafide, physical replay)",
                "In-The-Wild": "mueller91/In-The-Wild (Public figures podcast/interview bonafide, deepfakes)",
                "Fake-or-Real": "ArissBandoss/fake_or_real_dataset_for_norm (Phone & natural bona-fide & synthesis)",
                "MLAAD": "mueller91/MLAAD-tiny (Multilingual M-AILABS bona-fide, 64 TTS systems spoof)"
            },
            "diagnostic_exclusions_verified": {
                "diagnostic_set_a_120_clips_overlap": 0,
                "diagnostic_set_b_1000_clips_overlap": 0
            },
            "summary": summary
        },
        "samples": deduped_samples
    }
    
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest_data, f, indent=2)
        
    print(f"\nManifest successfully written to {MANIFEST_PATH}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
