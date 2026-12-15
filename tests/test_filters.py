"""Section 13: "Create synthetic test sequences with known motion so that algorithms can be
evaluated objectively." Every filter is checked against a known clean signal, not just "did it
run without raising"."""
import numpy as np
import pytest

from motion_processing.filters import (
    butterworth_lowpass, moving_average, one_euro_sequence, quat_normalize, quat_slerp,
    quat_slerp_sequence_fill_gaps, savgol,
)


@pytest.fixture
def noisy_sine():
    rng = np.random.default_rng(42)
    t = np.linspace(0, 4 * np.pi, 300)
    clean = np.sin(t)
    noisy = clean + rng.normal(0, 0.15, size=len(t))
    return clean, noisy


@pytest.mark.parametrize("filter_fn", [
    lambda x: moving_average(x, 7),
    lambda x: savgol(x, 9, 2),
    lambda x: one_euro_sequence(x, fps=50.0, mincutoff=1.0, beta=0.3),
    lambda x: butterworth_lowpass(x, fps=50.0, cutoff_hz=3.0),
])
def test_filter_reduces_rmse_vs_ground_truth(noisy_sine, filter_fn):
    clean, noisy = noisy_sine
    filtered = filter_fn(noisy)
    rmse_before = np.sqrt(np.mean((noisy - clean) ** 2))
    rmse_after = np.sqrt(np.mean((filtered - clean) ** 2))
    assert rmse_after < rmse_before
    assert len(filtered) == len(noisy)


def test_one_euro_preserves_fast_motion_better_than_moving_average():
    """Section 6.A: "Preserve fast movements instead of smoothing everything equally." A sharp
    step function is the extreme case of "fast movement": One-Euro (speed-adaptive) should track
    the step's post-transition value more closely than a plain moving average of the same
    window-equivalent smoothing strength."""
    fps = 50.0
    n = 100
    step = np.concatenate([np.zeros(50), np.ones(50)])
    rng = np.random.default_rng(0)
    noisy_step = step + rng.normal(0, 0.05, size=n)

    euro = one_euro_sequence(noisy_step, fps=fps, mincutoff=1.0, beta=2.0)
    avg = moving_average(noisy_step, 9)

    # a few frames after the step, one-euro (which speeds up its cutoff when input is moving
    # fast) should have converged closer to 1.0 than the fixed-window moving average
    settle_idx = 55
    assert abs(euro[settle_idx] - 1.0) < abs(avg[settle_idx] - 1.0)


def test_quat_slerp_midpoint_is_exact_half_angle():
    q0 = np.array([1.0, 0, 0, 0])
    angle = np.pi / 2
    q1 = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    mid = quat_slerp(q0, q1, 0.5)
    recovered_angle = 2 * np.arccos(np.clip(mid[0], -1, 1))
    assert recovered_angle == pytest.approx(np.pi / 4, abs=1e-9)
    assert np.linalg.norm(mid) == pytest.approx(1.0)


def test_quat_slerp_handles_hemisphere_flip():
    """q and -q represent the same rotation; slerp must not take the 'long way round'."""
    q0 = np.array([1.0, 0, 0, 0])
    q1_flipped = -np.array([np.cos(0.1), np.sin(0.1), 0, 0])  # same rotation as +q1, flipped sign
    mid = quat_slerp(q0, q1_flipped, 0.5)
    # the short-arc midpoint should be close to identity, not far from it
    angle_from_identity = 2 * np.arccos(np.clip(abs(mid[0]), -1, 1))
    assert angle_from_identity < 0.2


def test_quat_gap_fill_matches_analytic_interpolation():
    q0 = np.array([1.0, 0, 0, 0])
    angle = np.pi / 2
    q1 = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    quats = np.tile(q0, (10, 1)).astype(float)
    quats[9] = q1
    mask = np.array([True] * 5 + [False] * 4 + [True])
    filled, still_invalid = quat_slerp_sequence_fill_gaps(quats, mask, max_gap=5)
    assert not still_invalid.any()
    # frame 7 is 3/5 of the way from frame 4 (anchor) to frame 9 (anchor) -> 0.6 * 90deg = 54deg
    recovered_deg = np.degrees(2 * np.arccos(np.clip(filled[7][0], -1, 1)))
    assert recovered_deg == pytest.approx(54.0, abs=1e-6)


def test_quat_gap_fill_rejects_gaps_longer_than_max_gap():
    """Section 6.B: "never interpolate indefinitely through long missing sequences." """
    q0 = np.array([1.0, 0, 0, 0])
    quats = np.tile(q0, (20, 1)).astype(float)
    mask = np.array([True] + [False] * 18 + [True])
    _, still_invalid = quat_slerp_sequence_fill_gaps(quats, mask, max_gap=5)
    assert still_invalid[1:19].all()  # the 18-frame gap exceeds max_gap=5, so it stays invalid
