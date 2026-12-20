import os
import sys
import subprocess
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(BASE_DIR, "tests")

SUITES = {
    "basic": [
        os.path.join(TESTS_DIR, "basic", "test_app.py")
    ],
    "v3": [
        os.path.join(TESTS_DIR, "v3", "test_eval_v3.py")
    ],
    "v4": [
        os.path.join(TESTS_DIR, "v4", "test_api_v4.py"),
        os.path.join(TESTS_DIR, "v4", "test_wavefake_v4.py"),
        os.path.join(TESTS_DIR, "v4", "verify_evaluation_integrity.py"),
        os.path.join(TESTS_DIR, "v4", "test_fresh_heldout_v4.py")
    ],
    "v5": [
        os.path.join(TESTS_DIR, "v5", "test_factor_comparison_v5.py")
    ],
    "diagnostic": [
        os.path.join(TESTS_DIR, "diagnostic", "test_diagnostic_subsets.py")
    ]
}

def run_suite(suite_name):
    if suite_name == "all":
        suites_to_run = list(SUITES.keys())
    elif suite_name in SUITES:
        suites_to_run = [suite_name]
    else:
        print(f"Unknown suite '{suite_name}'. Choose from: {list(SUITES.keys()) + ['all']}")
        sys.exit(1)
        
    print("=" * 75)
    print(f"RUNNING TEST SUITE: {suite_name.upper()}")
    print("=" * 75)
    
    python_bin = sys.executable
    total = 0
    passed = 0
    failed = []
    
    for s in suites_to_run:
        for script_path in SUITES[s]:
            rel_path = os.path.relpath(script_path, BASE_DIR)
            print(f"\n[RUNNING] {rel_path} ...", flush=True)
            total += 1
            ret = subprocess.run([python_bin, script_path], cwd=BASE_DIR)
            if ret.returncode == 0:
                print(f"[PASS] {rel_path}", flush=True)
                passed += 1
            else:
                print(f"[FAIL] {rel_path} (exit code {ret.returncode})", flush=True)
                failed.append(rel_path)
                
    print("\n" + "=" * 75)
    print(f"TEST SUMMARY: {passed}/{total} passed")
    if failed:
        print(f"FAILURES ({len(failed)}):")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 75)
        sys.exit(0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Test Runner")
    parser.add_argument("--suite", default="v4", choices=list(SUITES.keys()) + ["all"],
                        help="Test suite to run (default: v4)")
    args = parser.parse_args()
    run_suite(args.suite)
