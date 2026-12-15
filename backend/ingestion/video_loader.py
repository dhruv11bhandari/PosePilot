"""Section 5.1-5.2: accept common video formats, extract frames while preserving source
timestamps and FPS. OpenCV only - no re-encoding, no silent resampling of frame rate.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import ALLOWED_VIDEO_EXTENSIONS
from core.logging_config import get_logger
from core.models import VideoMetadata

log = get_logger(__name__)


class VideoValidationError(ValueError):
    pass


@dataclass
class Frame:
    index: int
    timestamp_sec: float
    image_bgr: np.ndarray  # OpenCV's native BGR order


def validate_video(path: str | Path) -> VideoMetadata:
    """Opens the file, checks it is actually decodable, and returns its real metadata.

    Raises VideoValidationError with a specific, explicit reason rather than failing silently
    (Section 10: "Exception handling" / Section 16: "do not silently ignore dependency errors").
    """
    path = Path(path)
    if not path.exists():
        raise VideoValidationError(f"file does not exist: {path}")
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"unsupported extension '{path.suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"OpenCV could not open '{path}' - corrupt file or missing codec")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip()

    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None:
        raise VideoValidationError(f"'{path}' opened but no frames could be decoded")
    if fps <= 0 or np.isnan(fps):
        raise VideoValidationError(f"'{path}' reports an invalid FPS ({fps}); cannot preserve timing")
    if width <= 0 or height <= 0:
        raise VideoValidationError(f"'{path}' reports invalid dimensions ({width}x{height})")

    duration_sec = frame_count / fps if frame_count > 0 else 0.0
    meta = VideoMetadata(
        path=str(path), width=width, height=height, fps=fps,
        frame_count=frame_count, duration_sec=duration_sec, codec=codec or "unknown",
    )
    log.info("validated video %s: %dx%d @ %.3f fps, %d frames (%.2fs), codec=%s",
              path.name, width, height, fps, frame_count, duration_sec, meta.codec)
    return meta


def iter_frames(path: str | Path, max_frames: int | None = None) -> Iterator[Frame]:
    """Yields frames with the *source* timestamp (frame_index / fps), not wall-clock decode time.
    OpenCV's own CAP_PROP_POS_MSEC can be unreliable on some containers, so timestamps are
    derived from the validated FPS and a running frame counter instead - deterministic and
    reproducible, matching Section 16's ban on anything that behaves non-reproducibly.
    """
    path = Path(path)
    meta = validate_video(path)  # raises with a clear message if anything is wrong
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while True:
            if max_frames is not None and idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            yield Frame(index=idx, timestamp_sec=idx / meta.fps, image_bgr=frame)
            idx += 1
    finally:
        cap.release()
