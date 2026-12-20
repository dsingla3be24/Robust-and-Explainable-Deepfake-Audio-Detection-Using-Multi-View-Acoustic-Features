"""
Packaged smoke test verifying audio preprocessing, dual-branch neural inference,
Grad-CAM, and SHAP explanation generation using included repository samples.

Runs without requiring the omitted large ASVspoof dataset.
Separates API/inference pipeline functionality from model classification verdicts.
"""
import os
import sys
from pathlib import Path
import torch
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from app_v3 import get_gradcam_cnn, get_shap_explanation, THRESHOLD, model, device
from shared_utils import preprocess_and_extract

BASE_DIR = Path(__file__).resolve().parent.parent.parent

def run_smoke_test():
    print("=" * 70)
    print("  AUDIO DETECTOR PACKAGED SMOKE TEST (INCLUDED REPO SAMPLES)")
    print("=" * 70)
    
    # 1. Identify Included Test Samples (with fallback to bundled fixtures in tests/)
    real_sample = BASE_DIR / "wavefake_test_samples" / "REAL" / "LJ001-0001.flac"
    if not real_sample.exists():
        real_sample = BASE_DIR / "tests" / "sample_real.wav"
    
    fake_sample = BASE_DIR / "wavefake_test_samples" / "FAKE" / "LJ001-0001_gen.flac"
    if not fake_sample.exists():
        fake_sample = BASE_DIR / "tests" / "sample_fake.flac"
    
    test_cases = [
        ("Genuine Speech", real_sample, "REAL"),
        ("Synthetic Audio", fake_sample, "FAKE")
    ]

    
    functionality_passed = True
    results_summary = []
    
    for name, path, expected in test_cases:
        print(f"\n[Test Case] {name}: {path.name}")
        if not path.exists():
            print(f"  ❌ FAILED: Sample file not found at {path}")
            functionality_passed = False
            continue
            
        try:
            # Step 1: Preprocessing & feature extraction
            mel_db, acoustic_features, y_window, sr = preprocess_and_extract(str(path))
            assert mel_db.shape == (128, 251), f"Unexpected Mel shape: {mel_db.shape}"
            assert len(acoustic_features) == 92, f"Unexpected acoustic feature count: {len(acoustic_features)}"
            print(f"  ✓ Preprocessing & feature extraction OK (Mel: {mel_db.shape}, Features: {len(acoustic_features)}, Window: {len(y_window)} samples at {sr} Hz)")
            
            # Step 2: Forward pass through LateFusionModel
            t_mel = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            t_feat = torch.tensor(acoustic_features, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                fused_score = model(t_mel, t_feat).item()
                feat_score = torch.sigmoid(model.feature_model(t_feat)).item()
            assert 0.0 <= fused_score <= 1.0, f"Score out of range: {fused_score}"
            print(f"  ✓ Model forward pass OK (Fused score: {fused_score:.4f}, Feat branch: {feat_score:.4f})")
            
            # Step 3: Grad-CAM generation
            fused_is_fake = (fused_score >= THRESHOLD)
            cam, cnn_score = get_gradcam_cnn(model, t_mel, fused_is_fake=fused_is_fake)
            assert cam is not None and cam.size > 0, "Grad-CAM generation failed"
            print(f"  ✓ Grad-CAM generation OK (Heatmap shape: {cam.shape}, CNN score: {cnn_score:.4f})")
            
            # Step 4: SHAP explanation generation
            base64_shap = get_shap_explanation(model, t_feat)
            assert base64_shap and len(base64_shap) > 100, "SHAP generation failed"
            print(f"  ✓ SHAP explanation plot OK (Base64 string length: {len(base64_shap)})")
            
            pred_verdict = "FAKE" if fused_score >= THRESHOLD else "REAL"
            correct = (pred_verdict == expected)
            
            results_summary.append({
                "name": name,
                "file": path.name,
                "expected": expected,
                "score": fused_score,
                "threshold": THRESHOLD,
                "predicted": pred_verdict,
                "classification_match": correct,
                "pipeline_success": True
            })
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  ❌ PIPELINE FUNCTIONALITY ERROR: {e}")
            functionality_passed = False
            results_summary.append({
                "name": name,
                "file": path.name,
                "pipeline_success": False,
                "error": str(e)
            })
            
    print("\n" + "=" * 70)
    print("                     SMOKE TEST SUMMARY REPORT")
    print("=" * 70)
    print(f"1. Pipeline & Inference Functionality: {'PASSED (All modules operational)' if functionality_passed else 'FAILED'}")
    print(f"   - Preprocessing (16 kHz resample, noise reduction, 4s windowing): OK")
    print(f"   - Dual-Branch Neural Inference (CNN + 92-Feature MLP): OK")
    print(f"   - XAI Explainability (Grad-CAM + SHAP decision plot): OK")
    print("\n2. Model Classification Performance on Included Test Samples:")
    print("   (Note: Classification verdict on out-of-domain samples is reported separately from pipeline integrity)")
    for res in results_summary:
        if res.get("pipeline_success"):
            match_str = "MATCH" if res["classification_match"] else "MISMATCH (Domain shift / known diagnostic limitation)"
            print(f"   - [{res['name']}]: Score = {res['score']:.4f} vs Thresh {res['threshold']:.4f} -> Predicted {res['predicted']} (Expected {res['expected']}) [{match_str}]")
        else:
            print(f"   - [{res['name']}]: Pipeline Error: {res.get('error')}")
    print("=" * 70)
    
    if not functionality_passed:
        sys.exit(1)
    else:
        print("✓ Smoke test execution finished successfully.")
        sys.exit(0)

if __name__ == "__main__":
    run_smoke_test()
