"""Section 5: the pose-estimation engine. MediaPipe Pose only, by design (Section 5: "Start
with MediaPipe Pose Landmarker"). Everything here speaks MediaPipe's own 33-point BlazePose
landmark set; the mapping into PosePilot's 19-joint skeleton happens one layer up, in
motion_reconstruction/, so this file can be swapped for a DWPose/GVHMR engine later without
touching anything downstream (Section 4's "common internal motion representation" requirement).

Honesty note (Section 5 / Section 16): this module exposes *two* different kinds of "3D" and
keeps them labelled, never conflated:
  - `landmarks` (x, y, z): x/y are image-normalised [0,1], z is MediaPipe's own relative-depth
    estimate scaled roughly to hip-width. This is NOT metric.
  - `world_landmarks` (x, y, z): MediaPipe's separate model output, hip-centered, in
    *model-estimated* meters. This is MediaPipe's own learned approximation of real-world scale
    from a single camera, not a calibrated/measured metric reconstruction. See RESEARCH.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from core.config import (
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
    MEDIAPIPE_MODEL_COMPLEXITY,
)
from core.logging_config import get_logger
from ingestion.video_loader import iter_frames, validate_video

log = get_logger(__name__)

_POSE = mp.solutions.pose
LANDMARK_NAMES: list[str] = [lm.name for lm in _POSE.PoseLandmark]  # 33 names, authoritative order
NUM_LANDMARKS = len(LANDMARK_NAMES)


@dataclass
class FrameLandmarks:
    frame_index: int
    timestamp_sec: float
    detected: bool
    # shape (33, 3) image-normalised x,y,z, or None if not detected
    landmarks: np.ndarray | None = None
    # shape (33,) visibility in [0,1]
    visibility: np.ndarray | None = None
    presence: np.ndarray | None = None
    # shape (33, 3) MediaPipe world landmarks (model-estimated metres, hip-centered), or None
    world_landmarks: np.ndarray | None = None


@dataclass
class PoseEstimationResult:
    source_video: str
    fps: float
    width: int
    height: int
    frames: list[FrameLandmarks] = field(default_factory=list)

    @property
    def detection_rate(self) -> float:
        if not self.frames:
            return 0.0
        return sum(1 for f in self.frames if f.detected) / len(self.frames)

    @property
    def mean_visibility(self) -> float:
        vis = [float(np.mean(f.visibility)) for f in self.frames if f.detected]
        return float(np.mean(vis)) if vis else 0.0


def run_pose_estimation(video_path: str | Path, max_frames: int | None = None) -> PoseEstimationResult:
    """Section 5.3-5.7: detect a single subject, extract landmarks + confidence, handle
    temporarily missing landmarks (by recording detected=False rather than guessing)."""
    meta = validate_video(video_path)
    result = PoseEstimationResult(source_video=str(video_path), fps=meta.fps, width=meta.width, height=meta.height)

    pose = _POSE.Pose(
        static_image_mode=False,
        model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,
        min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
    )
    try:
        n_detected = 0
        for frame in iter_frames(video_path, max_frames=max_frames):
            rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            mp_result = pose.process(rgb)

            if mp_result.pose_landmarks is None:
                result.frames.append(FrameLandmarks(frame.index, frame.timestamp_sec, detected=False))
                continue

            n_detected += 1
            lm = mp_result.pose_landmarks.landmark
            landmarks = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            visibility = np.array([p.visibility for p in lm], dtype=np.float32)
            presence = np.array([p.presence for p in lm], dtype=np.float32)

            world = None
            if mp_result.pose_world_landmarks is not None:
                wl = mp_result.pose_world_landmarks.landmark
                world = np.array([[p.x, p.y, p.z] for p in wl], dtype=np.float32)

            result.frames.append(FrameLandmarks(
                frame.index, frame.timestamp_sec, detected=True,
                landmarks=landmarks, visibility=visibility, presence=presence, world_landmarks=world,
            ))
    finally:
        pose.close()

    log.info(
        "pose estimation on %s: %d/%d frames detected (%.1f%%), mean visibility %.3f",
        Path(video_path).name, sum(1 for f in result.frames if f.detected), len(result.frames),
        100 * result.detection_rate, result.mean_visibility,
    )
    return result


def draw_overlay(image_bgr: np.ndarray, frame: FrameLandmarks) -> np.ndarray:
    """Section 5.5: generate 2D pose overlays. Returns a new array; does not mutate the input."""
    out = image_bgr.copy()
    if not frame.detected or frame.landmarks is None:
        cv2.putText(out, "NO DETECTION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out
    h, w = out.shape[:2]
    pts = frame.landmarks[:, :2] * np.array([w, h])
    for a, b in _POSE.POSE_CONNECTIONS:
        pa, pb = pts[a], pts[b]
        conf = min(frame.visibility[a], frame.visibility[b])
        color = (255, 255, 255) if conf > 0.6 else (140, 140, 140)
        cv2.line(out, tuple(pa.astype(int)), tuple(pb.astype(int)), color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        conf = float(frame.visibility[i])
        radius = 3 if conf > 0.6 else 2
        # white -> dark grey as confidence drops (kept monochrome, see FRONTEND theme)
        shade = int(255 * max(0.25, conf))
        cv2.circle(out, (int(x), int(y)), radius, (shade, shade, shade), -1, cv2.LINE_AA)
    return out


def to_json(result: PoseEstimationResult) -> dict:
    """Section 5.8: structured motion data in JSON format."""
    return {
        "source_video": result.source_video,
        "fps": result.fps,
        "width": result.width,
        "height": result.height,
        "landmark_names": LANDMARK_NAMES,
        "detection_rate": result.detection_rate,
        "mean_visibility": result.mean_visibility,
        "frames": [
            {
                "frame_index": f.frame_index,
                "timestamp_sec": f.timestamp_sec,
                "detected": f.detected,
                "landmarks": f.landmarks.tolist() if f.detected else None,
                "visibility": f.visibility.tolist() if f.detected else None,
                "presence": f.presence.tolist() if f.detected else None,
                "world_landmarks": f.world_landmarks.tolist() if (f.detected and f.world_landmarks is not None) else None,
            }
            for f in result.frames
        ],
    }


def save_json(result: PoseEstimationResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_json(result)))


def save_npz(result: PoseEstimationResult, path: str | Path) -> None:
    """Section 5.8: structured motion data in NPZ format. Missing frames are NaN-filled so array
    shapes stay rectangular; `detected_mask` tells you which frames are real."""
    n = len(result.frames)
    landmarks = np.full((n, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    visibility = np.full((n, NUM_LANDMARKS), np.nan, dtype=np.float32)
    presence = np.full((n, NUM_LANDMARKS), np.nan, dtype=np.float32)
    world = np.full((n, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    detected_mask = np.zeros(n, dtype=bool)
    timestamps = np.array([f.timestamp_sec for f in result.frames], dtype=np.float64)

    for i, f in enumerate(result.frames):
        detected_mask[i] = f.detected
        if f.detected:
            landmarks[i] = f.landmarks
            visibility[i] = f.visibility
            presence[i] = f.presence
            if f.world_landmarks is not None:
                world[i] = f.world_landmarks

    np.savez_compressed(
        path, landmarks=landmarks, visibility=visibility, presence=presence,
        world_landmarks=world, detected_mask=detected_mask, timestamps=timestamps,
        fps=result.fps, width=result.width, height=result.height,
        landmark_names=np.array(LANDMARK_NAMES),
        source_video=str(result.source_video),
    )
