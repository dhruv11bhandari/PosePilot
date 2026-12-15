"""Section 6.C: joint constraint validation. Deliberately *validates and flags* rather than
hard-clamping by default (Section 6.C: "avoid unnecessary assumptions about human anatomy") -
the approximate angle limits in core/skeleton.py are commonly-cited ranges-of-motion, not a
clinical reference, so treating a violation as "this frame is suspicious" is more honest than
treating it as "this frame is wrong, silently force it into range."
"""
from __future__ import annotations

import numpy as np

from core.models import ConstraintViolation
from core.skeleton import JOINT_ANGLE_LIMITS, JOINT_NAMES, MIRROR_PAIRS, PARENT


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0  # degenerate (zero-length bone this frame); treat as "straight", not a violation
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def check_joint_angle_limits(positions: np.ndarray, valid_mask: np.ndarray) -> list[ConstraintViolation]:
    """positions: (T, J, 3), J ordered as core.skeleton.JOINT_NAMES. For each joint with a known
    angle limit, measures the angle between (parent->joint) and (joint->child) bone vectors and
    flags frames outside the configured [min_deg, max_deg] range. A joint with more than one
    child (there are none in this 19-joint rig) would need a convention; not an issue here.
    """
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    violations: list[ConstraintViolation] = []

    for joint, limit in JOINT_ANGLE_LIMITS.items():
        parent = PARENT[joint]
        children = [j for j, p in PARENT.items() if p == joint]
        if parent is None or not children:
            continue
        child = children[0]
        pi, ji, ci = name_to_idx[parent], name_to_idx[joint], name_to_idx[child]

        for t in range(positions.shape[0]):
            if not valid_mask[t]:
                continue
            # Interior joint angle (the standard biomechanical convention, and the one
            # core/skeleton.py's AngleLimit docstring assumes - "180 degrees = fully straight
            # limb"): the angle between the joint->PARENT vector and the joint->child vector.
            # A bug caught by this build's own test suite used parent->joint (not reversed)
            # here, which measures the SUPPLEMENT instead (0 deg for straight, 180 for fully
            # folded) - exactly backwards from what JOINT_ANGLE_LIMITS's values mean.
            v_to_parent = positions[t, pi] - positions[t, ji]   # joint -> parent (reversed)
            v_out = positions[t, ci] - positions[t, ji]          # joint -> child
            angle = _angle_between(v_to_parent, v_out)
            if angle < limit.min_deg or angle > limit.max_deg:
                violations.append(ConstraintViolation(
                    frame_index=t, joint=joint, kind="angle_limit",
                    detail=f"{angle:.1f} deg outside configured [{limit.min_deg},{limit.max_deg}]",
                ))
    return violations


def check_bone_length_consistency(positions: np.ndarray, valid_mask: np.ndarray,
                                   max_cv: float = 0.08) -> tuple[dict[str, float], list[ConstraintViolation]]:
    """Section 6.C "bone-length consistency": a rigid bone's length should not change
    frame-to-frame (it's the same physical segment). Returns the coefficient of variation (CV =
    std/mean) per bone across the whole sequence, plus individual-frame flags for bones that
    deviate by more than 15% from that bone's own median length (a per-frame glitch) even if the
    sequence-wide CV looks OK on average.
    """
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    cv_by_bone: dict[str, float] = {}
    violations: list[ConstraintViolation] = []

    for joint, parent in PARENT.items():
        if parent is None:
            continue
        ji, pi = name_to_idx[joint], name_to_idx[parent]
        lengths = np.linalg.norm(positions[:, ji] - positions[:, pi], axis=-1)
        valid_lengths = lengths[valid_mask]
        if len(valid_lengths) < 2:
            cv_by_bone[joint] = 0.0
            continue
        mean_len = float(valid_lengths.mean())
        std_len = float(valid_lengths.std())
        cv = std_len / mean_len if mean_len > 1e-9 else 0.0
        cv_by_bone[joint] = cv

        median_len = float(np.median(valid_lengths))
        for t in range(positions.shape[0]):
            if not valid_mask[t] or median_len < 1e-9:
                continue
            deviation = abs(lengths[t] - median_len) / median_len
            if deviation > 0.15:
                violations.append(ConstraintViolation(
                    frame_index=t, joint=joint, kind="bone_length",
                    detail=f"length {lengths[t]:.3f} deviates {deviation*100:.0f}% from median {median_len:.3f}",
                ))
    return cv_by_bone, violations


def check_quaternion_continuity(quats: np.ndarray, valid_mask: np.ndarray, joint_name: str,
                                 max_angle_deg: float = 90.0) -> list[ConstraintViolation]:
    """Section 6.C "sudden rotation detection" + "quaternion continuity": flags frame-to-frame
    rotation changes larger than `max_angle_deg`, which is either a genuine, very fast motion
    (worth flagging for a human to check) or a tracking glitch - this function can't tell which,
    only that it's unusual, which is exactly what a diagnostic should say rather than guessing.
    Also corrects quaternion sign flips in place (q and -q are the same rotation; without
    enforcing a consistent hemisphere, SLERP and velocity calculations downstream would see a
    fake 360-degree-ish jump that never actually happened).
    """
    violations: list[ConstraintViolation] = []
    prev_q = None
    for t in range(len(quats)):
        if not valid_mask[t]:
            continue
        q = quats[t]
        if prev_q is not None and np.dot(q, prev_q) < 0:
            quats[t] = q = -q  # hemisphere fix, in place
        if prev_q is not None:
            dot = np.clip(np.dot(q, prev_q), -1.0, 1.0)
            angle = np.degrees(2 * np.arccos(abs(dot)))
            if angle > max_angle_deg:
                violations.append(ConstraintViolation(
                    frame_index=t, joint=joint_name, kind="quaternion_discontinuity",
                    detail=f"rotated {angle:.1f} deg from previous frame (threshold {max_angle_deg})",
                ))
        prev_q = q
    return violations


def check_symmetry(positions: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """Not a hard constraint (people are not perfectly symmetric), but a useful diagnostic:
    mean relative bone-length difference between mirrored left/right bone pairs."""
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    out = {}
    for left, right in MIRROR_PAIRS:
        lp, rp = PARENT[left], PARENT[right]
        if lp is None or rp is None:
            continue
        l_len = np.linalg.norm(positions[:, name_to_idx[left]] - positions[:, name_to_idx[lp]], axis=-1)
        r_len = np.linalg.norm(positions[:, name_to_idx[right]] - positions[:, name_to_idx[rp]], axis=-1)
        l_len, r_len = l_len[valid_mask], r_len[valid_mask]
        if len(l_len) == 0:
            continue
        mean_l, mean_r = float(l_len.mean()), float(r_len.mean())
        denom = (mean_l + mean_r) / 2 or 1e-9
        out[f"{left}/{right}"] = abs(mean_l - mean_r) / denom
    return out
