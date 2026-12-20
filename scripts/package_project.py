"""
Creates a clean, production-ready zip archive containing all code, models,
templates, scripts, tests, and documentation required to deploy and run
the project online. Excludes virtual environments, massive datasets,
raw caches, and temporary log files.
"""
import os
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ZIP = BASE_DIR / "deepfake_audio_detector_v4.zip"

INCLUDED_FILES = [
    "app_v3.py",
    "shared_utils.py",
    "fusion_model_v4_lapa.pth",
    "fusion_model_v4_shap_bg.pt",
    "README.md",
    "requirements.txt"
]

INCLUDED_DIRS = [
    "src",
    "assets",
    "templates",
    "scripts",
    "tests",
    "models",
    "wavefake_test_samples",
    "screenshots",
    "results"
]

EXCLUDED_EXTENSIONS = {".pyc", ".log", ".bak", ".DS_Store"}
EXCLUDED_DIR_NAMES = {"__pycache__", ".venv", "dataset", "archive"}

def should_include_file(file_path: Path) -> bool:
    if file_path.name.startswith("archived_") or file_path.name.startswith("trained_model_epoch_"):
        return False
    if file_path.name in {"fusion_model_v2.pth", "fusion_model_final.pth"}:
        return False
    if file_path.suffix in EXCLUDED_EXTENSIONS:
        return False
    for part in file_path.parts:
        if part in EXCLUDED_DIR_NAMES:
            return False
    return True

def create_project_zip():
    print(f"Creating project package: {OUTPUT_ZIP.name}...")
    total_files = 0
    total_bytes = 0
    
    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zipf:
        # 1. Add root files
        for fname in INCLUDED_FILES:
            fpath = BASE_DIR / fname
            if fpath.is_file():
                arcname = f"deepfake_audio_detector_v4/{fname}"
                zipf.write(fpath, arcname)
                fsize = fpath.stat().st_size
                total_files += 1
                total_bytes += fsize
                print(f"  + {arcname} ({fsize / 1024:.1f} KB)")
                
        # 2. Add directories
        for dname in INCLUDED_DIRS:
            dpath = BASE_DIR / dname
            if dpath.is_dir():
                for root, dirs, files in os.walk(dpath, followlinks=True):
                    # Filter out excluded directories in-place
                    dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
                    for f in files:
                        fpath = Path(root) / f
                        if should_include_file(fpath):
                            rel_path = fpath.relative_to(BASE_DIR)
                            arcname = f"deepfake_audio_detector_v4/{rel_path}"
                            zipf.write(fpath, arcname)
                            fsize = fpath.stat().st_size
                            total_files += 1
                            total_bytes += fsize
                            print(f"  + {arcname} ({fsize / 1024:.1f} KB)")

    zip_size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print("\n" + "=" * 60)
    print(f"  PROJECT ARCHIVE CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Archive File:     {OUTPUT_ZIP}")
    print(f"Total Files:      {total_files}")
    print(f"Uncompressed:     {total_bytes / (1024 * 1024):.2f} MB")
    print(f"Compressed Size:  {zip_size_mb:.2f} MB")
    print("=" * 60)

if __name__ == "__main__":
    create_project_zip()
