"""Section 4: the orchestrated pipeline. This module is deliberately the ONLY place that wires
together which position stream feeds which consumer - everything else (motion_processing/,
retargeting/, export/) takes whatever array it's handed and does not know or guess where it
came from. Getting this wiring right is exactly where this build's real debugging happened (see
RESEARCH.md "Coordinate conventions" and "Why foot contact uses image space"); this file is the
one place that has to get it right, so it is kept as small and explicit as possible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.logging_config import get_logger
from core.models import DiagnosticsReport, BeforeAfterDiagnostics, ProcessingSettings, SmoothingMethod
from core.skeleton import JOINT_NAMES
from motion_processing import constraints, diagnostics, filters, foot_contact, interpolation
from motion_reconstruction.reconstruct import (
    extract_image_space_positions,
    extract_root_trajectory_image_space,
    reconstruct_sequence,
    split_root_motion,
)
from pose_estimation.mediapipe_estimator import PoseEstimationResult, run_pose_estimation
from retargeting.retarget import solve_sequence_rotations

log = get_logger(__name__)

FOOT_JOINTS = ["LeftAnkle", "LeftToe", "RightAnkle", "RightToe"]


@dataclass
class PipelineResult:
    pose_result: PoseEstimationResult
    positions_raw: np.ndarray          # (T, J, 3) hip-relative, before smoothing/interpolation
    positions_processed: np.ndarray    # (T, J, 3) after interpolation + smoothing
    confidences: np.ndarray            # (T, J)
    valid_mask: np.ndarray             # (T,) - was EVER detected (before/after share this)
    root_translation: np.ndarray       # (T, 3) image-space-derived, non-metric (see RESEARCH.md)
    rotations_raw: dict[str, np.ndarray]
    rotations_processed: dict[str, np.ndarray]
    foot_contact_result: foot_contact.FootContactResult
    diagnostics_before: DiagnosticsReport
    diagnostics_after: DiagnosticsReport
    improvement: dict[str, float]
    settings: ProcessingSettings


def _apply_smoothing(positions: np.ndarray, valid_mask: np.ndarray, fps: float,
                      settings: ProcessingSettings) -> np.ndarray:
    """Applies the chosen filter independently per joint, per coordinate (x, y, z) - Section 6.A.
    Operates only where data is valid; invalid frames stay as whatever interpolation produced
    (or NaN, if even interpolation could not fill them)."""
    if settings.smoothing_method == SmoothingMethod.none:
        return positions.copy()
    out = positions.copy()
    T, J, _ = positions.shape
    for j in range(J):
        for c in range(3):
            series = out[:, j, c]
            if np.isnan(series).any():
                continue  # unfilled gaps stay NaN; a filter should not treat NaN as a real value
            if settings.smoothing_method == SmoothingMethod.moving_average:
                out[:, j, c] = filters.moving_average(series, settings.moving_average_window)
            elif settings.smoothing_method == SmoothingMethod.savgol:
                out[:, j, c] = filters.savgol(series, settings.savgol_window, settings.savgol_polyorder)
            elif settings.smoothing_method == SmoothingMethod.one_euro:
                out[:, j, c] = filters.one_euro_sequence(
                    series, fps, settings.one_euro_min_cutoff, settings.one_euro_beta, settings.one_euro_dcutoff)
            elif settings.smoothing_method == SmoothingMethod.butterworth:
                out[:, j, c] = filters.butterworth_lowpass(series, fps, settings.butterworth_cutoff_hz,
                                                             settings.butterworth_order)
    return out


def run_pipeline(video_path: str, settings: ProcessingSettings | None = None,
                  max_frames: int | None = None) -> PipelineResult:
    settings = settings or ProcessingSettings()
    log.info("pipeline start: %s", video_path)

    # 1-2. Ingestion + pose estimation (Sections 5)
    pose_result = run_pose_estimation(video_path, max_frames=max_frames)

    # 3. Motion reconstruction (Section 5/6.E): hip-relative, metric-ish stream for shape/
    #    rotations; a SEPARATE image-space stream for anything that needs a ground-anchored
    #    frame (foot contact) or apparent on-screen movement (root trajectory).
    positions_raw, confidences, valid_mask = reconstruct_sequence(pose_result)
    root_translation, root_valid = extract_root_trajectory_image_space(pose_result)
    img_foot_positions, img_foot_valid = extract_image_space_positions(pose_result, FOOT_JOINTS)

    # Foot contact/sliding measured on the RAW (unprocessed, unlocked) stream first, so there is
    # a genuine "before" baseline - Section 6.D: "measure foot sliding before and after
    # correction" requires an actual before measurement, not an empty placeholder.
    foot_result_before = foot_contact.detect_foot_contact(
        img_foot_positions, img_foot_valid, pose_result.fps, vertical_axis=1,
        velocity_percentile=settings.foot_contact_velocity_percentile,
        min_consecutive_frames=settings.foot_contact_min_consecutive_frames,
    )
    diag_before = diagnostics.compute_diagnostics(
        positions_raw, valid_mask, confidences, pose_result.fps,
        foot_sliding=foot_result_before.sliding_distance,
    )

    # 4. Motion processing (Section 6)
    conf_mask = interpolation.confidence_mask(confidences, threshold=0.4) & valid_mask[:, None]
    positions_filled = positions_raw.copy()
    still_invalid = np.zeros((len(valid_mask), len(JOINT_NAMES)), dtype=bool)
    for j in range(len(JOINT_NAMES)):
        filled, invalid = interpolation.interpolate_gaps(
            positions_raw[:, j, :], conf_mask[:, j], settings.max_interpolation_gap_frames)
        positions_filled[:, j, :] = filled
        still_invalid[:, j] = invalid
    positions_filled[still_invalid] = np.nan

    positions_processed = _apply_smoothing(positions_filled, valid_mask, pose_result.fps, settings)

    foot_result = foot_result_before
    if settings.apply_foot_lock:
        locked_img = foot_contact.apply_foot_lock(img_foot_positions, foot_result_before)
        foot_result = foot_contact.detect_foot_contact(
            locked_img, img_foot_valid, pose_result.fps, vertical_axis=1,
            velocity_percentile=settings.foot_contact_velocity_percentile,
            min_consecutive_frames=settings.foot_contact_min_consecutive_frames,
        )

    bone_cv, bone_violations = constraints.check_bone_length_consistency(positions_processed, valid_mask)
    angle_violations = constraints.check_joint_angle_limits(positions_processed, valid_mask) \
        if settings.apply_joint_constraints else []

    # 5. Retargeting (Section 8): swing rotations, top-down, per frame
    _, local_raw = split_root_motion(positions_raw, JOINT_NAMES.index("Hips"))
    _, local_processed = split_root_motion(positions_processed, JOINT_NAMES.index("Hips"))
    rotations_raw = solve_sequence_rotations(local_raw, valid_mask)
    rotations_processed = solve_sequence_rotations(local_processed, valid_mask)
    for j in rotations_processed:
        constraints.check_quaternion_continuity(rotations_processed[j], valid_mask, j)

    diag_after = diagnostics.compute_diagnostics(
        positions_processed, valid_mask, confidences, pose_result.fps,
        foot_sliding=foot_result.sliding_distance,
    )
    improvement = diagnostics.compare_before_after(diag_before, diag_after)

    log.info("pipeline done: %s frames, detection %.1f%%, jitter reduction %.1f%%",
              len(pose_result.frames), 100 * valid_mask.mean(), improvement["jitter_reduction_pct"])

    return PipelineResult(
        pose_result=pose_result, positions_raw=positions_raw, positions_processed=positions_processed,
        confidences=confidences, valid_mask=valid_mask, root_translation=root_translation,
        rotations_raw=rotations_raw, rotations_processed=rotations_processed,
        foot_contact_result=foot_result, diagnostics_before=diag_before, diagnostics_after=diag_after,
        improvement=improvement, settings=settings,
    )
