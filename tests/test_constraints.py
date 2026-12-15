import numpy as np
import pytest

from core.skeleton import JOINT_NAMES
from motion_processing.constraints import (
    check_bone_length_consistency, check_joint_angle_limits, check_quaternion_continuity,
)

N = len(JOINT_NAMES)
IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


def _straight_arm_sequence(n_frames: int) -> np.ndarray:
    """A synthetic sequence with a known, fully-straight left arm (180 degree elbow) - should
    never trigger an angle-limit violation."""
    positions = np.zeros((n_frames, N, 3))
    positions[:, IDX["LeftShoulder"]] = [0, 0, 0]
    positions[:, IDX["LeftElbow"]] = [1, 0, 0]
    positions[:, IDX["LeftWrist"]] = [2, 0, 0]
    return positions


def test_straight_limb_has_no_angle_violation():
    positions = _straight_arm_sequence(5)
    mask = np.ones(5, dtype=bool)
    violations = check_joint_angle_limits(positions, mask)
    assert not any(v.joint == "LeftElbow" for v in violations)


def test_impossible_hyperextension_is_flagged():
    """Bends the elbow 'the wrong way' (past straight, into negative/reflex territory) -
    anatomically implausible, and configured as outside [30, 180] in core/skeleton.py."""
    positions = _straight_arm_sequence(3)
    positions[:, IDX["LeftWrist"]] = [0.2, 0, 0]  # wrist folds back past the shoulder's own position
    mask = np.ones(3, dtype=bool)
    violations = check_joint_angle_limits(positions, mask)
    assert any(v.joint == "LeftElbow" for v in violations)


def test_bone_length_consistency_stable_bone_has_low_cv():
    n = 50
    positions = np.zeros((n, N, 3))
    positions[:, IDX["LeftHip"]] = [0, 0, 0]
    positions[:, IDX["LeftKnee"]] = [0, -0.42, 0]  # exactly constant length every frame
    mask = np.ones(n, dtype=bool)
    cv, violations = check_bone_length_consistency(positions, mask)
    assert cv["LeftKnee"] == pytest.approx(0.0, abs=1e-9)
    assert len(violations) == 0


def test_bone_length_consistency_flags_sudden_stretch():
    n = 10
    positions = np.zeros((n, N, 3))
    positions[:, IDX["LeftHip"]] = [0, 0, 0]
    positions[:, IDX["LeftKnee"]] = [0, -0.42, 0]
    positions[5, IDX["LeftKnee"]] = [0, -0.9, 0]  # one frame, the bone suddenly "stretches"
    mask = np.ones(n, dtype=bool)
    _, violations = check_bone_length_consistency(positions, mask)
    assert any(v.frame_index == 5 and v.joint == "LeftKnee" for v in violations)


def test_quaternion_continuity_fixes_hemisphere_and_flags_real_discontinuity():
    identity = np.array([1.0, 0, 0, 0])
    flipped_identity = -identity  # same rotation, opposite sign - must NOT be flagged
    big_jump = np.array([0.0, 1.0, 0, 0])  # a genuine 180-degree change
    quats = np.array([identity, flipped_identity, big_jump])
    mask = np.ones(3, dtype=bool)
    violations = check_quaternion_continuity(quats.copy(), mask, "TestJoint", max_angle_deg=90.0)
    assert len(violations) == 1
    assert violations[0].frame_index == 2
