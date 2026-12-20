import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib
cache_pa = importlib.import_module("scripts.19_cache_pa")
cache_partition = cache_pa.cache_partition
if __name__ == "__main__":
    print("Starting PA Eval Cache...")
    cache_partition(
        "dataset/PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.eval.trl.txt",
        "dataset/PA/PA/ASVspoof2019_PA_eval/flac",
        "dataset/cache/eval_pa"
    )
