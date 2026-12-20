import os
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
TESTS_DIR = os.path.join(BASE_DIR, "tests")

def organize():
    print("=== ORGANIZING PROJECT FOLDER: CODE (basic, v3, v4, v5) & TESTS ===")
    
    # Clean up empty folders in scripts
    for empty_dir in ["data_prep", "evaluation", "training"]:
        p = os.path.join(SCRIPTS_DIR, empty_dir)
        if os.path.exists(p) and len(os.listdir(p)) == 0:
            os.rmdir(p)
            print(f"Removed empty directory: {p}")
            
    # 1. Target subdirectories in scripts/
    script_categories = {
        "01_basic": [
            "01_explore_data.py",
            "02_feature_extraction.py",
            "03_model_architecture.py",
            "04_train_model.py",
            "05_evaluate_model.py",
            "06_train_full_dataset.py",
            "07_gradcam.py",
            "08_train_balanced.py"
        ],
        "02_v3": [
            "09_fusion_model_train.py",
            "10_fusion_model_v2_train.py",
            "11_fusion_model_v3_train.py",
            "12_cache_features.py",
            "13_fusion_model_v3_train_cached.py",
            "14_generate_shap_bg.py",
            "15_verify_cache.py",
            "phase2_eval.py",
            "phase2_eval_v3.py"
        ],
        "03_v4": [
            "17_prepare_pa.py",
            "18_verify_pa_10.py",
            "19_cache_pa.py",
            "20_fusion_model_v4_train_lapa.py",
            "21_cache_pa_eval.py",
            "22_verify_caches.py",
            "generate_shap_bg_v4.py"
        ],
        "04_v5": [
            "train_candidate_v5.py",
            "multiwindow_utils.py",
            "lfcc_extractor.py",
            "experiment_lfcc_vs_mfcc.py",
            "evaluate_factor_comparison.py",
            "wait_and_eval.py",
            "enrich_summary_with_ci.py"
        ],
        "05_experiments": [
            "audio_augmentations.py",
            "diagnose_branches_and_pipeline.py",
            "diagnose_branches_on_dev.py",
            "diagnose_feature_distributions.py",
            "generate_diagnostic_report.py",
            "prepare_fresh_disjoint_test_split.py",
            "run_lightning_controlled_experiments.py",
            "train_fast_controlled_experiments.py",
            "train_controlled_experiments.py",
            "evaluate_v4_on_fresh_test.py"
        ],
        "utils": [
            "package_project.py",
            "generate_screenshots.py",
            "make_artifact.py"
        ]
    }
    
    for cat, files in script_categories.items():
        cat_dir = os.path.join(SCRIPTS_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)
        for fname in files:
            src = os.path.join(SCRIPTS_DIR, fname)
            dst = os.path.join(cat_dir, fname)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"Copied {fname} -> scripts/{cat}/")

    # 2. Target subdirectories in tests/
    test_categories = {
        "basic": [
            "test_app.py"
        ],
        "v3": [],
        "v4": [
            "test_api_v4.py",
            "test_wavefake_v4.py",
            "verify_evaluation_integrity.py",
            "test_browser_cdp.py"
        ],
        "v5": [],
        "diagnostic": []
    }
    
    for cat, files in test_categories.items():
        cat_dir = os.path.join(TESTS_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)
        for fname in files:
            src = os.path.join(TESTS_DIR, fname)
            dst = os.path.join(cat_dir, fname)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"Copied {fname} -> tests/{cat}/")
                
    # Also add V5 factor test to tests/v5/
    v5_factor_src = os.path.join(SCRIPTS_DIR, "evaluate_factor_comparison.py")
    v5_factor_dst = os.path.join(TESTS_DIR, "v5", "test_factor_comparison_v5.py")
    if os.path.exists(v5_factor_src) and not os.path.exists(v5_factor_dst):
        shutil.copy2(v5_factor_src, v5_factor_dst)
        print(f"Created tests/v5/test_factor_comparison_v5.py")
        
    # Also add external diagnostic test to tests/diagnostic/
    diag_src = os.path.join(SCRIPTS_DIR, "generate_diagnostic_report.py")
    diag_dst = os.path.join(TESTS_DIR, "diagnostic", "test_diagnostic_subsets.py")
    if os.path.exists(diag_src) and not os.path.exists(diag_dst):
        shutil.copy2(diag_src, diag_dst)
        print(f"Created tests/diagnostic/test_diagnostic_subsets.py")

    # Also add fresh test evaluation to tests/v4/
    fresh_src = os.path.join(SCRIPTS_DIR, "evaluate_v4_on_fresh_test.py")
    fresh_dst = os.path.join(TESTS_DIR, "v4", "test_fresh_heldout_v4.py")
    if os.path.exists(fresh_src) and not os.path.exists(fresh_dst):
        shutil.copy2(fresh_src, fresh_dst)
        print(f"Created tests/v4/test_fresh_heldout_v4.py")

    # Also add V3 evaluation test to tests/v3/
    v3_src = os.path.join(SCRIPTS_DIR, "phase2_eval_v3.py")
    v3_dst = os.path.join(TESTS_DIR, "v3", "test_eval_v3.py")
    if os.path.exists(v3_src) and not os.path.exists(v3_dst):
        shutil.copy2(v3_src, v3_dst)
        print(f"Created tests/v3/test_eval_v3.py")

    print("\nOrganization structure populated successfully.")

if __name__ == "__main__":
    organize()
