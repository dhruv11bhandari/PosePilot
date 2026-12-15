"""Central configuration. Values can be overridden by environment variables (PP_<NAME>)."""
from __future__ import annotations
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = Path(os.environ.get("PP_OUTPUTS_DIR", BASE_DIR / "outputs"))
MODELS_DIR = Path(os.environ.get("PP_MODELS_DIR", BASE_DIR / "models"))
UPLOADS_DIR = Path(os.environ.get("PP_UPLOADS_DIR", BASE_DIR / "outputs" / "uploads"))

for d in (OUTPUTS_DIR, MODELS_DIR, UPLOADS_DIR):
    d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = int(os.environ.get("PP_MAX_UPLOAD_MB", "500"))
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# MediaPipe
MEDIAPIPE_MODEL_COMPLEXITY = int(os.environ.get("PP_MP_COMPLEXITY", "1"))  # 0=lite,1=full,2=heavy
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = float(os.environ.get("PP_MP_MIN_DET_CONF", "0.5"))
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = float(os.environ.get("PP_MP_MIN_TRACK_CONF", "0.5"))

API_HOST = os.environ.get("PP_API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("PP_API_PORT", "8000"))
