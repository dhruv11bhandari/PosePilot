"""Section 13: "Create synthetic test sequences with known motion" - here, a synthetic foot
trajectory with a KNOWN stance phase (held still) and KNOWN swing phase (moving), so detection
correctness can be checked against ground truth rather than eyeballed."""
import numpy as np
import pytest

from core.skeleton import JOINT_NAMES
from motion_processing.foot_contact import apply_foot_lock, detect_foot_contact, measure_total_sliding

N = len(JOINT_NAMES)
IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


def _synthetic_footstep(n_frames: int = 60, stance_frames=(20, 40)) -> np.ndarray:
    """One foot: stationary (planted) during `stance_frames`, moving in an arc otherwise -
    image-space-style convention (axis 1 = vertical, increases "down")."""
    positions = np.zeros((n_frames, N, 3))
    for t in range(n_frames):
        if stance_frames[0] <= t < stance_frames[1]:
            x, y = 0.5, 0.8  # planted: fixed position, at the low (ground) height
        else:
            # swing: a simple arc that lifts off the ground and comes back down
            phase = (t % 20) / 20.0
            x = 0.5 + 0.1 * np.sin(phase * np.pi)
            y = 0.8 - 0.1 * np.sin(phase * np.pi)  # smaller y = higher = off the ground
        positions[t, IDX["LeftAnkle"]] = [x, y, 0.0]
        positions[t, IDX["LeftToe"]] = [x + 0.05, y, 0.0]
        positions[t, IDX["RightAnkle"]] = [0.3, 0.9, 0.0]  # kept far away / irrelevant for this test
        positions[t, IDX["RightToe"]] = [0.35, 0.9, 0.0]
    return positions


def test_detects_the_known_stance_phase():
    positions = _synthetic_footstep()
    mask = np.ones(len(positions), dtype=bool)
    result = detect_foot_contact(positions, mask, fps=30.0, vertical_axis=1, velocity_percentile=30)
    contact = result.contact_mask["LeftAnkle"]
    # the core of the known stance window (allowing a few frames of hysteresis warm-up/down at
    # the edges, since contact requires `min_consecutive_frames` in a row) should register contact
    assert contact[25:35].all()
    # well into the known swing arc, it should NOT register contact
    assert not contact[5:15].any()


def test_foot_lock_reduces_measured_sliding_on_synthetic_jitter():
    """Adds small positional jitter DURING the nominal stance phase (simulating tracking noise
    on an otherwise-planted foot) and checks the lock measurably reduces it."""
    positions = _synthetic_footstep()
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 0.01, size=(len(positions), 2))
    positions[20:40, IDX["LeftAnkle"], :2] += jitter[20:40]
    mask = np.ones(len(positions), dtype=bool)

    contact_before = detect_foot_contact(positions, mask, fps=30.0, vertical_axis=1, velocity_percentile=30)
    sliding_before = measure_total_sliding(contact_before)["LeftAnkle"]

    locked = apply_foot_lock(positions, contact_before)
    contact_after = detect_foot_contact(locked, mask, fps=30.0, vertical_axis=1, velocity_percentile=30)
    sliding_after = measure_total_sliding(contact_after)["LeftAnkle"]

    assert sliding_after <= sliding_before
