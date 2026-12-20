"""VoiceGuard Offline Processing, Training, Evaluation, and Utilities.

This package provides organized submodules:
- scripts.training: Model training pipelines for V1 baseline, V3/V4 fusion, and V5 Wav2Vec2 candidates.
- scripts.features: Acoustic feature extraction (LFCC, MFCC, CQT), caching, and audio data augmentations.
- scripts.evaluation: Benchmark evaluations, statistical audits, diagnostic subsets, and score reconciliations.
- scripts.utils: Project diagnostics, screenshots, archiving, and packaging utilities.
"""
import sys
import os

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
for _sub in ["training", "features", "evaluation", "utils"]:
    _path = os.path.join(_CURR_DIR, _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)
