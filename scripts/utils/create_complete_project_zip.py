"""
Creates an exact, complete zip clone of the VoiceGuard project folder
in the user's Downloads directory (/Users/dhruvsingla/Downloads/).

Includes:
- All source code, configs, and documentation (app_v3.py, shared_utils.py, README.md, requirements.txt, etc.)
- All active and historical PyTorch model checkpoints in models/ and root
- All templates, assets, and backend files
- All test suites (basic, v3, v4, v5, diagnostic), fixtures, and manifests
- All scripts (root and categorized across all subfolders)
- All evaluation results, metrics summaries, and reports
- All screenshots and visual evidence
- All logs (logs/, archive/historical_logs/, ffmpeg_fallbacks.log, quarantine.log)
- All archived legacy applications and superseded checkpoints in archive/

Excludes:
- The 38 GB raw dataset/ directory (per user preference)
- The 1.2 GB local virtual environment (.venv/)
- Local transient __pycache__ and .DS_Store files
- Redundant nested zip archives inside the project folder
"""

import os
import sys
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOWNLOADS_DIR = Path("/Users/dhruvsingla/Downloads")
OUTPUT_ZIP = DOWNLOADS_DIR / "VoiceGuard_Project_Complete.zip"

EXCLUDED_DIR_NAMES = {"dataset", ".venv", "__pycache__", ".git"}
EXCLUDED_EXTENSIONS = {".pyc", ".DS_Store"}
EXCLUDED_FILENAMES = {
    "voiceguard_project_no_datasets.zip",
    "deepfake_audio_detector_v4.zip",
    OUTPUT_ZIP.name
}

def create_complete_clone():
    print("=" * 70)
    print("  CREATING COMPLETE PROJECT ZIP CLONE")
    print("=" * 70)
    print(f"Source Folder:      {PROJECT_DIR}")
    print(f"Destination Zip:    {OUTPUT_ZIP}")
    print(f"Excluded:           dataset/ (38 GB), .venv/ (1.2 GB), __pycache__, nested zips\n")

    if not DOWNLOADS_DIR.exists():
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    total_files = 0
    total_uncompressed_bytes = 0
    category_counts = {}

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for root, dirs, files in os.walk(PROJECT_DIR, followlinks=False):
            # In-place directory exclusion
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
            
            for file in sorted(files):
                if file in EXCLUDED_FILENAMES:
                    continue
                file_path = Path(root) / file
                if file_path.suffix in EXCLUDED_EXTENSIONS:
                    continue
                
                rel_path = file_path.relative_to(PROJECT_DIR)
                arcname = str(rel_path)
                
                fsize = file_path.stat().st_size
                zipf.write(file_path, arcname)
                
                total_files += 1
                total_uncompressed_bytes += fsize
                
                top_dir = rel_path.parts[0] if len(rel_path.parts) > 1 else "<root>"
                category_counts[top_dir] = category_counts.get(top_dir, 0) + 1

    zip_size = OUTPUT_ZIP.stat().st_size

    print("\nFile Breakdown by Directory:")
    print("-" * 50)
    for cat, count in sorted(category_counts.items()):
        print(f"  {cat:<20}: {count:>4} files")
    print("-" * 50)
    print(f"Total Archived Files:     {total_files}")
    print(f"Uncompressed Content:     {total_uncompressed_bytes / (1024 * 1024):.2f} MB")
    print(f"Compressed Archive Size:  {zip_size / (1024 * 1024):.2f} MB")
    print(f"\n✅ Archive written successfully to:\n   {OUTPUT_ZIP}")
    print("=" * 70)

if __name__ == "__main__":
    create_complete_clone()
