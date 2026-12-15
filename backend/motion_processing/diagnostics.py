"""Section 6.F: animation diagnostics. Every number here is a defined, inspectable measurement
over the actual sequence - no single invented "quality score" (Section 6.F explicitly: "Do not
invent arbitrary percentages or claim objective animation quality from a single unvalidated
score"). `DiagnosticsReport.notes` is where this module writes out, in plain language, anything
a reader should know before trusting a number (e.g. "only N% of frames were detected").
"""
from __future__ import annotations

import numpy as np

from core.models import ConstraintViolation, DiagnosticsReport
from core.skeleton import JOINT_NAMES, PARENT
from motion_processing.constraints import check_bone_length_consistency, check_joint_angle_limits


def _velocity(positions: np.ndarray, valid_mask: np.ndarray, fps: float) -> np.ndarray:
    """positions: (T, J, 3). Returns (T, J) speed; 0 where the previous or current frame is
    invalid (can't compute a real velocity across a gap, so it is not reported as if measured)."""
    T, J, _ = positions.shape
    vel = np.zeros((T, J))
    dt = 1.0 / fps
    for t in range(1, T):
        if valid_mask[t] and valid_mask[t - 1]:
            vel[t] = np.linalg.norm(positions[t] - positions[t - 1], axis=-1) / dt
    return vel


def _jitter_score(positions: np.ndarray, valid_mask: np.ndarray, fps: float) -> float:
    """Defined here as the mean magnitude of the SECOND difference (discrete second derivative /
    "jerk-like" signal) of joint position, averaged over joints and valid frames. Real motion has
    smooth, usually-small second differences; sensor/tracking noise shows up as large,
    sign-flipping frame-to-frame second differences, which is what this measures. Units: the
    same length unit as `positions` per fps^2, i.e. comparable only to other reports computed on
    the same units/fps, never to an absolute "good/bad" scale - that is why RESEARCH.md and the
    frontend always show this as a before/after RATIO, never a bare number pretending to be a
    universal quality grade.
    """
    T = positions.shape[0]
    if T < 3:
        return 0.0
    accel_like = []
    for t in range(1, T - 1):
        if valid_mask[t - 1] and valid_mask[t] and valid_mask[t + 1]:
            second_diff = positions[t + 1] - 2 * positions[t] + positions[t - 1]
            accel_like.append(np.linalg.norm(second_diff, axis=-1).mean())
    return float(np.mean(accel_like)) * (fps ** 2) if accel_like else 0.0


def _discontinuity_count(positions: np.ndarray, valid_mask: np.ndarray, fps: float,
                          sigma_threshold: float = 4.0) -> int:
    """Counts frames whose overall joint displacement is a statistical outlier (> sigma_threshold
    standard deviations above the sequence's own mean displacement) - a data-driven definition
    rather than a fixed absolute distance, since what counts as "a big jump" depends on how fast
    the recorded motion generally is.
    """
    vel = _velocity(positions, valid_mask, fps)
    per_frame = vel.mean(axis=1)
    valid_vals = per_frame[valid_mask]
    if len(valid_vals) < 3:
        return 0
    mean, std = valid_vals.mean(), valid_vals.std()
    if std < 1e-9:
        return 0
    return int(np.sum(valid_mask & (per_frame > mean + sigma_threshold * std)))


def compute_diagnostics(positions: np.ndarray, valid_mask: np.ndarray, confidences: np.ndarray,
                         fps: float, foot_sliding: dict[str, np.ndarray] | None = None) -> DiagnosticsReport:
    """positions: (T, J, 3) hip-relative joint positions (the metric-ish stream - see
    motion_reconstruction.py). confidences: (T, J)."""
    T = positions.shape[0]
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    notes: list[str] = []

    detection_rate = float(valid_mask.mean()) if T else 0.0
    if detection_rate < 0.95:
        notes.append(f"only {detection_rate*100:.1f}% of frames had a detected pose; "
                      f"metrics below are computed over detected frames only.")

    vel = _velocity(positions, valid_mask, fps)
    accel = np.zeros_like(vel)
    for t in range(1, T):
        if valid_mask[t] and valid_mask[t - 1]:
            accel[t] = np.abs(vel[t] - vel[t - 1]) * fps

    mean_velocity = {name: float(vel[valid_mask, i].mean()) if valid_mask.any() else 0.0
                      for i, name in enumerate(JOINT_NAMES)}
    mean_accel = {name: float(accel[valid_mask, i].mean()) if valid_mask.any() else 0.0
                  for i, name in enumerate(JOINT_NAMES)}

    bone_cv, bone_violations = check_bone_length_consistency(positions, valid_mask)
    angle_violations = check_joint_angle_limits(positions, valid_mask)

    sliding_report: dict[str, float] = {}
    if foot_sliding:
        sliding_report = {j: float(np.sum(d)) for j, d in foot_sliding.items()}

    mean_conf = float(confidences[valid_mask].mean()) if valid_mask.any() else 0.0

    return DiagnosticsReport(
        frame_count=T,
        duration_sec=T / fps if fps else 0.0,
        mean_confidence=mean_conf,
        jitter_score=_jitter_score(positions, valid_mask, fps),
        mean_joint_velocity=mean_velocity,
        mean_joint_acceleration=mean_accel,
        bone_length_cv=bone_cv,
        discontinuity_count=_discontinuity_count(positions, valid_mask, fps),
        foot_sliding_mm_equiv=sliding_report,
        constraint_violations=bone_violations + angle_violations,
        notes=notes,
    )


def compare_before_after(report_before: DiagnosticsReport, report_after: DiagnosticsReport) -> dict[str, float]:
    """A plain percentage change per headline metric - Section 6.F "measurable indicators", not
    a single composite score. Positive = improved (less jitter/violations/sliding)."""
    def pct_change(before: float, after: float) -> float:
        if before == 0:
            return 0.0
        return (before - after) / before * 100.0

    total_sliding_before = sum(report_before.foot_sliding_mm_equiv.values())
    total_sliding_after = sum(report_after.foot_sliding_mm_equiv.values())

    return {
        "jitter_reduction_pct": pct_change(report_before.jitter_score, report_after.jitter_score),
        "discontinuity_reduction_pct": pct_change(report_before.discontinuity_count, report_after.discontinuity_count),
        "foot_sliding_reduction_pct": pct_change(total_sliding_before, total_sliding_after),
        "constraint_violation_reduction_pct": pct_change(
            len(report_before.constraint_violations), len(report_after.constraint_violations)
        ),
        "mean_bone_length_cv_before": float(np.mean(list(report_before.bone_length_cv.values()))) if report_before.bone_length_cv else 0.0,
        "mean_bone_length_cv_after": float(np.mean(list(report_after.bone_length_cv.values()))) if report_after.bone_length_cv else 0.0,
    }
