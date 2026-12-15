"""Section 6.B: missing landmark reconstruction, applied to joint *positions* (as opposed to
filters.quat_slerp_sequence_fill_gaps, which does the same job for quaternions once joints have
been retargeted). Two distinct reasons a joint can be "missing" at a frame:
  1. the whole frame had no detection at all (MediaPipe found nobody), or
  2. the frame was detected but this specific joint's confidence fell below threshold (occluded
     limb, motion blur, etc.) - "confidence-based missing-point detection."
Both are handled the same way once reduced to a per-joint validity mask.
"""
from __future__ import annotations

import numpy as np


def confidence_mask(confidences: np.ndarray, threshold: float) -> np.ndarray:
    """confidences: (T, J). Returns a bool (T, J) mask of "trust this observation"."""
    return confidences >= threshold


def interpolate_gaps(values: np.ndarray, valid_mask: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint linear interpolation across short gaps in a (T, ...) array (works for (T,) or
    (T, 3) position arrays alike, broadcasting over trailing dims). Gaps longer than `max_gap`
    frames are left invalid - Section 6.B: "never interpolate indefinitely through long missing
    sequences," because past some length linear interpolation stops being a reasonable guess
    about what the body actually did and starts being a straight-line fantasy.

    Returns (filled_values, still_invalid_mask). `still_invalid_mask` is True wherever a value
    could not be trusted even after interpolation (a leading/trailing gap with only one-sided
    data, or a gap exceeding max_gap) - callers (diagnostics, retargeting) must check this rather
    than assume every output frame is now "real."
    """
    T = len(valid_mask)
    out = values.copy().astype(np.float64)
    still_invalid = ~valid_mask.copy()
    if valid_mask.all():
        return out, still_invalid

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return out, still_invalid

    i = 0
    while i < T:
        if valid_mask[i]:
            i += 1
            continue
        gap_start = i
        while i < T and not valid_mask[i]:
            i += 1
        gap_end = i  # exclusive
        gap_len = gap_end - gap_start
        left = gap_start - 1
        right = gap_end if gap_end < T else None

        if left < 0 or right is None:
            continue  # leading/trailing gap: no two-sided anchor to interpolate from; leave invalid
        if gap_len > max_gap:
            continue  # too long to trust a straight-line guess; leave invalid

        span = right - left
        for k in range(gap_start, gap_end):
            t = (k - left) / span
            out[k] = out[left] * (1 - t) + out[right] * t
            still_invalid[k] = False
    return out, still_invalid


def temporal_consistency_check(values: np.ndarray, valid_mask: np.ndarray, max_jump: float) -> np.ndarray:
    """Section 6.B "temporal consistency checks" / "rejection of unreliable observations": a
    frame that is nominally 'detected' but whose position jumped further than physically
    plausible since the previous valid frame (a tracking glitch, not real motion) gets demoted
    back to invalid, so it does not get treated as ground truth for interpolation or diagnostics.
    Operates on a single joint's (T, 3) position array.
    """
    out_mask = valid_mask.copy()
    last_valid_pos = None
    for t in range(len(values)):
        if not out_mask[t]:
            continue
        if last_valid_pos is not None:
            jump = float(np.linalg.norm(values[t] - last_valid_pos))
            if jump > max_jump:
                out_mask[t] = False
                continue
        last_valid_pos = values[t]
    return out_mask
