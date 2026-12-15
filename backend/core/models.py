"""Shared Pydantic schemas. These are the data contracts between modules (Section 4: "All
modules should have well-defined input/output contracts") and between the API and the frontend.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from core.skeleton import JOINT_NAMES


# ---------------------------------------------------------------------------
# Raw video / ingestion
# ---------------------------------------------------------------------------
class VideoMetadata(BaseModel):
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str


# ---------------------------------------------------------------------------
# Pose estimation (per-frame, raw MediaPipe-space landmarks)
# ---------------------------------------------------------------------------
class RawLandmark(BaseModel):
    """A single MediaPipe landmark. x/y are image-normalised [0,1]; z is MediaPipe's
    camera-relative, roughly-hip-depth-scaled unit (NOT metric - see RESEARCH.md)."""
    x: float
    y: float
    z: float
    visibility: float = Field(ge=0.0, le=1.0)
    presence: float = Field(ge=0.0, le=1.0)


class RawFrame(BaseModel):
    frame_index: int
    timestamp_sec: float
    detected: bool
    landmarks: Optional[list[RawLandmark]] = None   # len 33 when detected, else None
    mean_visibility: float = 0.0


class RawMotionSequence(BaseModel):
    """Output of pose_estimation/. Input to motion_reconstruction/."""
    source_video: str
    fps: float
    width: int
    height: int
    frames: list[RawFrame]


# ---------------------------------------------------------------------------
# PosePilot internal skeleton (after motion_reconstruction + motion_processing)
# ---------------------------------------------------------------------------
class Vec3(BaseModel):
    x: float
    y: float
    z: float


class Quat(BaseModel):
    """w, x, y, z — normalised unit quaternion."""
    w: float
    x: float
    y: float
    z: float


class JointFrame(BaseModel):
    name: str
    position: Vec3          # camera-relative, NOT metric (see RESEARCH.md)
    confidence: float = Field(ge=0.0, le=1.0)
    local_rotation: Optional[Quat] = None   # filled in by retargeting/


class PoseFrame(BaseModel):
    frame_index: int
    timestamp_sec: float
    joints: dict[str, JointFrame]     # keyed by PosePilot joint name
    root_translation: Vec3
    root_rotation: Quat
    is_interpolated: bool = False
    foot_contact: dict[str, bool] = Field(default_factory=dict)  # per foot joint


class MotionSequence(BaseModel):
    """The common internal motion representation (Section 4)."""
    source_video: str
    fps: float
    joint_names: list[str] = Field(default_factory=lambda: list(JOINT_NAMES))
    frames: list[PoseFrame]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
class ConstraintViolation(BaseModel):
    frame_index: int
    joint: str
    kind: str          # "angle_limit" | "bone_length" | "quaternion_discontinuity"
    detail: str


class DiagnosticsReport(BaseModel):
    frame_count: int
    duration_sec: float
    mean_confidence: float
    jitter_score: float                  # see RESEARCH.md for exact definition
    mean_joint_velocity: dict[str, float]
    mean_joint_acceleration: dict[str, float]
    bone_length_cv: dict[str, float]      # coefficient of variation per bone
    discontinuity_count: int
    foot_sliding_mm_equiv: dict[str, float]   # see RESEARCH.md: normalised units, "mm_equiv" is illustrative not metric
    constraint_violations: list[ConstraintViolation]
    notes: list[str] = Field(default_factory=list)


class BeforeAfterDiagnostics(BaseModel):
    before: DiagnosticsReport
    after: DiagnosticsReport
    improvement_summary: dict[str, float]


# ---------------------------------------------------------------------------
# Processing settings (exposed to the frontend's "Motion Processing" panel)
# ---------------------------------------------------------------------------
class SmoothingMethod(str, Enum):
    none = "none"
    moving_average = "moving_average"
    savgol = "savgol"
    one_euro = "one_euro"
    butterworth = "butterworth"


class ProcessingSettings(BaseModel):
    smoothing_method: SmoothingMethod = SmoothingMethod.one_euro
    moving_average_window: int = 5
    savgol_window: int = 9
    savgol_polyorder: int = 2
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.3
    one_euro_dcutoff: float = 1.0
    butterworth_order: int = 2
    butterworth_cutoff_hz: float = 6.0
    max_interpolation_gap_frames: int = 8
    # Percentile (0-100) of a foot joint's OWN observed speed in this clip that counts as "slow
    # enough" for contact - not an absolute speed. See motion_processing/foot_contact.py for why
    # an absolute threshold was tried first and failed on the real test video.
    foot_contact_velocity_percentile: float = 25.0
    foot_contact_min_consecutive_frames: int = 3
    apply_foot_lock: bool = True
    apply_joint_constraints: bool = True
    use_ml_corrector: bool = False


# ---------------------------------------------------------------------------
# Jobs / API
# ---------------------------------------------------------------------------
class JobStatus(str, Enum):
    queued = "queued"
    extracting = "extracting"
    processing = "processing"
    retargeting = "retargeting"
    exporting = "exporting"
    done = "done"
    failed = "failed"


class Job(BaseModel):
    job_id: str
    status: JobStatus
    progress: float = 0.0       # 0..1
    message: str = ""
    video_metadata: Optional[VideoMetadata] = None
    error: Optional[str] = None
