import time
import subprocess
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def find_log_file():
    candidates = [
        BASE_DIR / "v4_train_corrected.log",
        BASE_DIR / "logs" / "v4_train_corrected.log",
        BASE_DIR / "archive" / "historical_logs" / "v4_train_corrected.log"
    ]
    for p in candidates:
        if p.exists():
            return p
    return BASE_DIR / "v4_train_corrected.log"

print("Waiting for training to finish...")
while True:
    try:
        log_path = find_log_file()
        if log_path.exists():
            with open(log_path, "r") as f:
                log = f.read()
                if "Final Evaluation" in log or "Early Stopping" in log:
                    print("Training finished! Waiting 15 seconds to let the Eval loop finish writing to log...")
                    time.sleep(15)
                    break
    except Exception:
        pass
    time.sleep(10)

python_bin = sys.executable

print("Running Phase 2 Evaluation...")
p2_script = BASE_DIR / "scripts" / "phase2_eval.py"
p2 = subprocess.run([python_bin, str(p2_script)], cwd=BASE_DIR, capture_output=True, text=True)

print("Running WaveFake Tests...")
wf_script = BASE_DIR / "tests" / "v4" / "test_wavefake_v4.py"
if not wf_script.exists():
    wf_script = BASE_DIR / "tests" / "test_wavefake_v4.py"
result = subprocess.run([python_bin, str(wf_script)], cwd=BASE_DIR, capture_output=True, text=True)

out_log = BASE_DIR / "final_results.log"
with open(out_log, "w") as f:
    f.write(p2.stdout)
    if p2.stderr:
        f.write("\nPHASE 2 ERRORS:\n" + p2.stderr)
        
    f.write("\n--- WAVEFAKE RESULTS ---\n")
    f.write(result.stdout)
    if result.stderr:
        f.write("\nWAVEFAKE ERRORS:\n" + result.stderr)

print(f"DONE_ALL - Results saved to {out_log}")

