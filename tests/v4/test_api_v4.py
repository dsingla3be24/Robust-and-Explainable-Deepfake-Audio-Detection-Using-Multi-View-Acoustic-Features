import os
import sys
from pathlib import Path
import requests
import json

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))
base_url = "http://127.0.0.1:8000"

def post_analyze(file_path):
    # Try direct socket request if accessible
    try:
        with open(file_path, 'rb') as f:
            res = requests.post(f"{base_url}/analyze?model_version=v4", files={'file': (Path(file_path).name, f, 'audio/flac')}, timeout=2)
            if res.status_code == 200 or res.status_code == 422:
                return res
    except Exception:
        pass
    # Resilient fallback to FastAPI ASGI TestClient
    from starlette.testclient import TestClient
    from app_v3 import app
    client = TestClient(app)
    with open(file_path, 'rb') as f:
        return client.post("/analyze?model_version=v4", files={'file': (Path(file_path).name, f, 'audio/flac')})

print("==================================================")
print("  V4 END-TO-END VERIFICATION TEST SUITE  ")
print("==================================================")

# 1. Test Protocol Samples
protocol_samples = [
    ('LA Genuine (Bonafide)', BASE_DIR / 'dataset/LA/LA/ASVspoof2019_LA_dev/flac/LA_D_1047731.flac', 'REAL'),
    ('LA Spoof', BASE_DIR / 'dataset/LA/LA/ASVspoof2019_LA_dev/flac/LA_D_1008730.flac', 'FAKE'),
    ('PA Genuine (Bonafide)', BASE_DIR / 'dataset/PA/PA/ASVspoof2019_PA_eval/flac/PA_E_0000001.flac', 'REAL'),
    ('PA Spoof (Replay)', BASE_DIR / 'dataset/PA/PA/ASVspoof2019_PA_eval/flac/PA_E_0000002.flac', 'FAKE')
]

print("\n--- 1. ASVspoof 2019 Protocol Benchmark ---")
for name, path, expected in protocol_samples:
    if not path.exists():
        print(f"[SKIP] {name}: file not found at {path}")
        continue
    res = post_analyze(path)
    assert res.status_code == 200, f"HTTP {res.status_code}"
    data = res.json()
    assert 'error' not in data, f"Error in response: {data.get('error')}"
    
    verdict = data.get('verdict')
    score = data.get('confidence')
    thresh = data.get('metrics', {}).get('operating_threshold')
    has_shap = data.get('shap_plot', '').startswith('data:image/png;base64,')
    has_cam = data.get('heatmap', '').startswith('data:image/png;base64,')
    has_wave = data.get('waveform', '').startswith('data:image/png;base64,')
    has_spec = data.get('spectrogram', '').startswith('data:image/png;base64,')
    
    sb = data.get('scientific_breakdown', {})
    cf = sb.get('crest_factor')
    rms_std = sb.get('rms_std')
    hnr = sb.get('hnr_db')
    zcr = sb.get('zcr_rate')
    
    status = "PASS" if verdict == expected else "FAIL"
    print(f"[{status}] {name}")
    print(f"       Verdict: {verdict} (Expected: {expected}) | Uncalibrated Fake Score: {score}% | Threshold: {thresh}")
    print(f"       Telemetry: Crest Factor={cf}, RMS_std={rms_std}, HNR={hnr} dB, ZCR={zcr}")
    print(f"       Visualizations: Waveform={has_wave}, Spec={has_spec}, Grad-CAM={has_cam}, SHAP={has_shap}")
    assert verdict == expected, f"Protocol test failed for {name}: got {verdict}, expected {expected}"
    assert has_shap and has_cam and has_wave and has_spec, "Missing visualization plots"

# 2. Test Error Handling
print("\n--- 2. Invalid Audio Error Handling ---")
corrupt_file = BASE_DIR / 'tests' / 'corrupt.flac'
res = post_analyze(corrupt_file)
assert res.status_code == 200
data = res.json()
assert 'error' in data
print(f"[PASS] Corrupt Audio correctly intercepted: {data['error']}")

# 3. Test WaveFake External Out-Of-Domain Benchmark
print("\n--- 3. WaveFake External Generalization (10 Samples) ---")
wavefake_files = [
    ('REAL/LJ001-0001.flac', 'REAL'),
    ('REAL/LJ001-0002.flac', 'REAL'),
    ('REAL/LJ001-0003.flac', 'REAL'),
    ('REAL/LJ001-0004.flac', 'REAL'),
    ('REAL/LJ001-0005.flac', 'REAL'),
    ('FAKE/LJ001-0001_gen.flac', 'FAKE'),
    ('FAKE/LJ001-0002_gen.flac', 'FAKE'),
    ('FAKE/LJ001-0003_gen.flac', 'FAKE'),
    ('FAKE/LJ001-0004_gen.flac', 'FAKE'),
    ('FAKE/LJ001-0005_gen.flac', 'FAKE')
]

wf_correct = 0
wf_tested = 0
for rel_path, true_label in wavefake_files:
    full_path = BASE_DIR / "wavefake_test_samples" / rel_path
    if not full_path.exists():
        continue
    wf_tested += 1
    res = post_analyze(full_path)
    data = res.json()
    v = data.get('verdict')
    s = data.get('confidence')
    is_corr = (v == true_label)
    if is_corr: wf_correct += 1
    mark = "CORRECT" if is_corr else "MISCLASSIFIED"
    print(f"  {rel_path:<25} | True: {true_label:<4} | Pred: {v:<4} ({s:>5.1f}%) | Result: {mark}")

if wf_tested > 0:
    print(f"\nWaveFake Total Accuracy: {wf_correct}/{wf_tested} ({wf_correct*100.0/wf_tested:.1f}%)")
else:
    print("\n[NOTE] WaveFake benchmark files omitted from repository. External benchmark skipped.")
print("==================================================")
print("All API and architecture verifications finished.")
print("==================================================")

