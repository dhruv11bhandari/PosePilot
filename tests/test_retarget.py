import numpy as np
import pytest

from core.skeleton import JOINT_NAMES
from retargeting.retarget import (
    quat_conjugate, quat_from_two_vectors, quat_multiply, quat_rotate_vector, solve_frame_rotations,
)

N = len(JOINT_NAMES)
IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


def test_quat_from_two_vectors_identity_when_already_aligned():
    v = np.array([0.0, 1.0, 0.0])
    q = quat_from_two_vectors(v, v)
    np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-6)


def test_quat_from_two_vectors_90_degrees():
    q = quat_from_two_vectors(np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    rotated = quat_rotate_vector(q, np.array([1.0, 0, 0]))
    np.testing.assert_allclose(rotated, [0, 1, 0], atol=1e-6)
    assert np.linalg.norm(q) == pytest.approx(1.0)


def test_quat_from_two_vectors_180_degrees_does_not_crash():
    """The antiparallel case needs a special branch (cross product is zero) - just needs to
    produce *some* valid 180-degree rotation, not a NaN."""
    q = quat_from_two_vectors(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]))
    assert np.linalg.norm(q) == pytest.approx(1.0)
    rotated = quat_rotate_vector(q, np.array([1.0, 0, 0]))
    np.testing.assert_allclose(rotated, [-1, 0, 0], atol=1e-5)


def test_quat_multiply_and_conjugate_invert_each_other():
    q = quat_from_two_vectors(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    identity = quat_multiply(q, quat_conjugate(q))
    np.testing.assert_allclose(identity, [1, 0, 0, 0], atol=1e-6)


def _synthetic_frame(elbow_bend_deg: float) -> np.ndarray:
    """A minimal, fully-specified synthetic pose: hips at origin, upright spine, a left arm bent
    at a KNOWN angle at the elbow. All other joints placed plausibly so the solver has what it
    needs, with a known, checkable answer for LeftElbow specifically."""
    positions = np.zeros((N, 3))
    positions[IDX["Hips"]] = [0, 0, 0]
    positions[IDX["LeftHip"]] = [0.1, 0, 0]
    positions[IDX["RightHip"]] = [-0.1, 0, 0]
    positions[IDX["Spine"]] = [0, 0.2, 0]
    positions[IDX["Chest"]] = [0, 0.4, 0]
    positions[IDX["Neck"]] = [0, 0.55, 0]
    positions[IDX["Head"]] = [0, 0.65, 0]
    positions[IDX["LeftShoulder"]] = [0.18, 0.4, 0]
    # Upper arm straight out to the side (matches REST_DIRECTION for LeftElbow: [1,0,0])
    positions[IDX["LeftElbow"]] = [0.48, 0.4, 0]
    # Forearm bent downward by `elbow_bend_deg` from straight continuation
    rad = np.radians(elbow_bend_deg)
    positions[IDX["LeftWrist"]] = positions[IDX["LeftElbow"]] + 0.3 * np.array([np.cos(rad), -np.sin(rad), 0])
    for j in ["RightShoulder", "RightElbow", "RightWrist", "LeftKnee", "LeftAnkle", "LeftToe",
              "RightKnee", "RightAnkle", "RightToe"]:
        positions[IDX[j]] = positions[IDX[PARENT_FOR_TEST[j]]] + np.array([0, -0.3, 0])
    return positions


PARENT_FOR_TEST = {
    "RightShoulder": "Chest", "RightElbow": "RightShoulder", "RightWrist": "RightElbow",
    "LeftKnee": "LeftHip", "LeftAnkle": "LeftKnee", "LeftToe": "LeftAnkle",
    "RightKnee": "RightHip", "RightAnkle": "RightKnee", "RightToe": "RightAnkle",
}


def test_solve_frame_rotations_produces_unit_quaternions():
    positions = _synthetic_frame(elbow_bend_deg=45)
    rotations = solve_frame_rotations(positions)
    assert set(rotations) == set(JOINT_NAMES)
    for name, q in rotations.items():
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-5), f"{name} not unit length"


def test_solve_frame_rotations_elbow_angle_matches_known_bend():
    """The core correctness check: a KNOWN 45-degree elbow bend should produce a LeftElbow local
    rotation whose own angle-from-rest is approximately 45 degrees."""
    positions = _synthetic_frame(elbow_bend_deg=45)
    rotations = solve_frame_rotations(positions)
    q = rotations["LeftElbow"]
    angle_deg = np.degrees(2 * np.arccos(np.clip(abs(q[0]), -1, 1)))
    assert angle_deg == pytest.approx(45.0, abs=2.0)


def test_solve_frame_rotations_straight_arm_is_near_identity():
    positions = _synthetic_frame(elbow_bend_deg=0)
    rotations = solve_frame_rotations(positions)
    q = rotations["LeftElbow"]
    angle_deg = np.degrees(2 * np.arccos(np.clip(abs(q[0]), -1, 1)))
    assert angle_deg == pytest.approx(0.0, abs=2.0)
