import os
import sys
import json
import random

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def prepare_fresh_test_split():
    # 1. Load previously evaluated clip IDs to ensure strict disjointness
    prev_dev_path = os.path.join(BASE_DIR, "results/dev_comparison_predictions.json")
    prev_eval_path = os.path.join(BASE_DIR, "results/eval_heldout_predictions.json")
    
    with open(prev_dev_path, "r") as f:
        prev_dev = json.load(f)
    with open(prev_eval_path, "r") as f:
        prev_eval = json.load(f)
        
    previously_used_ids = set(prev_dev.keys()).union(set(prev_eval.keys()))
    print(f"Total previously used utterance IDs to exclude: {len(previously_used_ids)}")
    
    # Also load train protocols to ensure 0 train overlap
    train_la_proto = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
    train_pa_proto = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt")
    with open(train_la_proto, "r") as f:
        train_la_ids = set(line.strip().split()[1] for line in f if line.strip())
    with open(train_pa_proto, "r") as f:
        train_pa_ids = set(line.strip().split()[1] for line in f if line.strip())
    train_all = train_la_ids.union(train_pa_ids)
    print(f"Total train IDs to exclude: {len(train_all)}")
    
    exclude_ids = previously_used_ids.union(train_all)
    
    # 2. Protocols for LA Eval and PA Eval
    la_eval_proto = os.path.join(BASE_DIR, "dataset/LA/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")
    pa_eval_proto = os.path.join(BASE_DIR, "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt")
    
    la_cache_dir = os.path.join(BASE_DIR, "dataset/cache/eval")
    pa_cache_dir = os.path.join(BASE_DIR, "dataset/cache/eval_pa")
    
    # Collect available candidates in cache
    rng = random.Random(20261011) # Seeded deterministic selection
    
    def sample_candidates(proto_path, cache_dir, domain, target_bf=250, target_sp=250):
        bf_pool = []
        sp_pool = []
        with open(proto_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                fid = parts[1]
                lbl_str = parts[-1]
                if fid in exclude_ids:
                    continue
                cache_file = os.path.join(cache_dir, f"{fid}.npz")
                if os.path.exists(cache_file):
                    if lbl_str == 'bonafide':
                        bf_pool.append(fid)
                    elif lbl_str == 'spoof':
                        sp_pool.append(fid)
                        
        print(f"[{domain}] Available candidates after exclusions: Bonafide={len(bf_pool)}, Spoof={len(sp_pool)}")
        sampled_bf = rng.sample(bf_pool, min(target_bf, len(bf_pool)))
        sampled_sp = rng.sample(sp_pool, min(target_sp, len(sp_pool)))
        return sampled_bf, sampled_sp
        
    la_bf, la_sp = sample_candidates(la_eval_proto, la_cache_dir, "LA", 250, 250)
    pa_bf, pa_sp = sample_candidates(pa_eval_proto, pa_cache_dir, "PA", 250, 250)
    
    manifest = {
        "description": "Fresh disjoint held-out test split from ASVspoof 2019 evaluation archives",
        "seed": 20261011,
        "exclusions_verified": {
            "overlap_with_previous_dev": 0,
            "overlap_with_previous_eval": 0,
            "overlap_with_training": 0
        },
        "counts": {
            "LA_bonafide": len(la_bf),
            "LA_spoof": len(la_sp),
            "PA_bonafide": len(pa_bf),
            "PA_spoof": len(pa_sp),
            "total": len(la_bf) + len(la_sp) + len(pa_bf) + len(pa_sp)
        },
        "samples": []
    }
    
    for fid in la_bf:
        manifest["samples"].append({"file_id": fid, "domain": "LA", "true_label": 0, "true_label_str": "bonafide", "cache_path": f"dataset/cache/eval/{fid}.npz"})
    for fid in la_sp:
        manifest["samples"].append({"file_id": fid, "domain": "LA", "true_label": 1, "true_label_str": "spoof", "cache_path": f"dataset/cache/eval/{fid}.npz"})
    for fid in pa_bf:
        manifest["samples"].append({"file_id": fid, "domain": "PA", "true_label": 0, "true_label_str": "bonafide", "cache_path": f"dataset/cache/eval_pa/{fid}.npz"})
    for fid in pa_sp:
        manifest["samples"].append({"file_id": fid, "domain": "PA", "true_label": 1, "true_label_str": "spoof", "cache_path": f"dataset/cache/eval_pa/{fid}.npz"})
        
    # Verify disjointness
    all_fids = set(s['file_id'] for s in manifest['samples'])
    assert len(all_fids) == len(manifest['samples']), "Duplicate IDs in fresh test split!"
    assert len(all_fids.intersection(previously_used_ids)) == 0, "Overlap with previously used clips!"
    assert len(all_fids.intersection(train_all)) == 0, "Overlap with train clips!"
    
    out_path = os.path.join(BASE_DIR, "results/fresh_disjoint_test_manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"\nFresh test split successfully created and verified!")
    print(f"Total samples: {len(manifest['samples'])} (LA: {len(la_bf)+len(la_sp)}, PA: {len(pa_bf)+len(pa_sp)})")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    prepare_fresh_test_split()
