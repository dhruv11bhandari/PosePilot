import numpy as np
import pytest

from motion_processing.interpolation import confidence_mask, interpolate_gaps, temporal_consistency_check


def test_confidence_mask_thresholds_correctly():
    conf = np.array([[0.9, 0.3], [0.5, 0.5], [0.1, 0.95]])
    mask = confidence_mask(conf, threshold=0.4)
    expected = np.array([[True, False], [True, True], [False, True]])
    np.testing.assert_array_equal(mask, expected)


def test_interpolate_gaps_short_gap_is_linear():
    values = np.array([0.0, 0.0, np.nan, np.nan, np.nan, 10.0, 10.0])
    mask = ~np.isnan(values)
    filled, still_invalid = interpolate_gaps(np.nan_to_num(values), mask, max_gap=5)
    np.testing.assert_allclose(filled, [0, 0, 2.5, 5.0, 7.5, 10, 10])
    assert not still_invalid.any()


def test_interpolate_gaps_long_gap_stays_invalid():
    values = np.zeros(20)
    mask = np.array([True] + [False] * 18 + [True])
    _, still_invalid = interpolate_gaps(values, mask, max_gap=5)
    assert still_invalid[1:19].all()


def test_interpolate_gaps_leading_trailing_gap_stays_invalid():
    """No left anchor for a leading gap, no right anchor for a trailing one - can't interpolate
    either direction, so both must stay flagged invalid rather than silently extrapolated."""
    values = np.array([np.nan, np.nan, 1.0, 2.0, 3.0, np.nan])
    mask = np.array([False, False, True, True, True, False])
    _, still_invalid = interpolate_gaps(np.nan_to_num(values), mask, max_gap=5)
    assert still_invalid[0] and still_invalid[1] and still_invalid[5]
    assert not still_invalid[2:5].any()


def test_interpolate_gaps_3d_positions():
    """Works on (T, 3) position arrays, not just scalars."""
    values = np.zeros((5, 3))
    values[0] = [0, 0, 0]
    values[4] = [4, 8, 12]
    mask = np.array([True, False, False, False, True])
    filled, still_invalid = interpolate_gaps(values, mask, max_gap=5)
    np.testing.assert_allclose(filled[2], [2, 4, 6])
    assert not still_invalid.any()


def test_temporal_consistency_check_flags_implausible_jump():
    positions = np.array([[0, 0, 0], [0.01, 0, 0], [5.0, 5.0, 5.0], [0.02, 0, 0]], dtype=float)
    mask = np.array([True, True, True, True])
    out_mask = temporal_consistency_check(positions, mask, max_jump=0.5)
    assert out_mask[0] and out_mask[1]
    assert not out_mask[2]  # the implausible jump is demoted to invalid
    assert out_mask[3]      # distance from last VALID (frame 1), not from the rejected frame 2
