"""Section 6.A: temporal motion smoothing. Four position/signal filters plus quaternion SLERP,
implemented from their original published definitions (not copied from any reference repo -
see REFERENCE_ANALYSIS.md). All operate on a single 1D signal over time; motion_pipeline.py
(further down the stack) applies them per-coordinate / per-joint.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge-safe (shrinking) windows, so the array length and
    endpoints are preserved rather than trimmed or padded with zeros."""
    if window < 2:
        return x.copy()
    n = len(x)
    out = np.empty_like(x, dtype=np.float64)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = x[lo:hi].mean()
    return out


def savgol(x: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Savitzky-Golay: fits a local polynomial per window, which is what lets it preserve fast
    motion (peaks/turns) better than a plain moving average while still rejecting noise."""
    window = min(window, len(x) if len(x) % 2 == 1 else len(x) - 1)
    if window <= polyorder:
        window = polyorder + 1 + (polyorder % 2 == 0)
    if window >= len(x):
        return x.copy()
    if window % 2 == 0:
        window += 1
    return savgol_filter(x, window_length=window, polyorder=polyorder, mode="interp")


def butterworth_lowpass(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    """Zero-phase (filtfilt) Butterworth low-pass. Zero-phase matters for animation: a causal
    filter would introduce lag, which for motion means every pose would land slightly "behind"
    where it should be - visible as a persistent delay, not just softness."""
    nyquist = fps / 2.0
    normal_cutoff = min(cutoff_hz / nyquist, 0.99)
    if normal_cutoff <= 0:
        return x.copy()
    padlen = 3 * order
    if len(x) <= padlen:
        return x.copy()  # too short to filtfilt safely; caller should fall back
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, x)


class OneEuroFilter:
    """The 1-euro filter (Casiez, Roussel & Vogel, CHI 2012: "1-euro Filter: A Simple
    Speed-based Low-pass Filter for Noisy Input in Interactive Systems"). Re-implemented here
    directly from the paper's published formulae - not copied from any reference repo.

    Key property, and the reason Section 6.A asks for it specifically: the cutoff frequency
    adapts to signal speed, so slow/held poses get heavily smoothed while fast motion (a sudden
    arm swing) is smoothed much less - "preserve fast movements instead of smoothing everything
    equally."
    """

    def __init__(self, freq: float, mincutoff: float = 1.0, beta: float = 0.0, dcutoff: float = 1.0):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, dt: float | None = None) -> float:
        dt = dt if dt is not None else 1.0 / self.freq
        dt = max(dt, 1e-6)
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.dcutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev
        cutoff = self.mincutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


def one_euro_sequence(x: np.ndarray, fps: float, mincutoff: float = 1.0, beta: float = 0.3,
                       dcutoff: float = 1.0) -> np.ndarray:
    f = OneEuroFilter(freq=fps, mincutoff=mincutoff, beta=beta, dcutoff=dcutoff)
    out = np.empty_like(x, dtype=np.float64)
    dt = 1.0 / fps
    for i, v in enumerate(x):
        out[i] = f.filter(float(v), dt)
    return out


# ---------------------------------------------------------------------------
# Quaternion SLERP
# ---------------------------------------------------------------------------
def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions [w,x,y,z]. Standard formula
    (Shoemake 1985) with (a) hemisphere correction - quaternions q and -q represent the same
    rotation, so without this, interpolation can take the "long way round" - and (b) a linear
    fallback for nearly-parallel quaternions to avoid dividing by a near-zero sine."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return quat_normalize(result)
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    q2 = q1 - q0 * dot
    q2 = quat_normalize(q2)
    return q0 * math.cos(theta) + q2 * math.sin(theta)


def quat_slerp_sequence_fill_gaps(quats: np.ndarray, valid_mask: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Fills short runs of invalid quaternions by SLERP-ing between the nearest valid
    neighbours; runs longer than `max_gap` are left invalid (Section 6.B: "never interpolate
    indefinitely through long missing sequences"). Returns (filled_quats, still_invalid_mask).
    """
    n = len(quats)
    out = quats.copy()
    still_invalid = ~valid_mask.copy()
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return out, still_invalid

    i = 0
    while i < n:
        if valid_mask[i]:
            i += 1
            continue
        gap_start = i
        while i < n and not valid_mask[i]:
            i += 1
        gap_end = i  # exclusive
        gap_len = gap_end - gap_start
        left = gap_start - 1
        right = gap_end if gap_end < n else None
        if left < 0 or right is None or gap_len > max_gap:
            continue  # leave as invalid - no two-sided anchor, or gap too long to trust
        q0, q1 = quats[left], quats[right]
        span = right - left
        for k in range(gap_start, gap_end):
            t = (k - left) / span
            out[k] = quat_slerp(q0, q1, t)
            still_invalid[k] = False
    return out, still_invalid
