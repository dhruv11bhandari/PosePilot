"""Section 7's documented fallback: a reproducible synthetic-data generation pipeline, used
because this sandbox cannot reproduce ExtendedMocap's own approach (render known Mixamo clips in
Blender, then re-detect with MediaPipe) - no Blender here (see REFERENCE_ANALYSIS.md / LIMITATIONS.md).

Three corruption modes, each targeting a specific, real failure pattern of monocular landmark
-based pose estimation (chosen from what this build's own pose_estimation/ module actually does,
not an arbitrary guess):
  1. Per-frame small rotational jitter - MediaPipe's frame-independent landmark noise.
  2. Occasional larger glitches on a few frames - brief occlusion / self-occlusion / motion blur.
  3. Short dropout runs replaced by (very) stale holds - what a tracker does while a landmark's
     confidence is briefly below threshold and the frame is skipped rather than estimated.
This is explicitly A MODEL, not a measurement of real MediaPipe error statistics; see
LIMITATIONS.md for why that distinction matters for how much to trust the trained corrector.
"""
from __future__ import annotations

import numpy as np

from motion_processing.filters import quat_normalize
from retargeting.retarget import quat_multiply


def _random_small_rotation(rng: np.random.Generator, max_angle_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    angle = np.radians(rng.uniform(0, max_angle_deg))
    return np.array([np.cos(angle / 2), *(axis * np.sin(angle / 2))])


def corrupt_sequence(clean_quats: np.ndarray, rng: np.random.Generator,
                      jitter_deg: float = 4.0, glitch_prob: float = 0.03, glitch_deg: float = 25.0,
                      dropout_prob: float = 0.02, dropout_len_range: tuple[int, int] = (2, 6)
                      ) -> np.ndarray:
    """clean_quats: (T, 4). Returns a corrupted (T, 4) copy."""
    T = len(clean_quats)
    out = clean_quats.copy()
    for t in range(T):
        noise = _random_small_rotation(rng, jitter_deg)
        out[t] = quat_normalize(quat_multiply(out[t], noise))
    t = 0
    while t < T:
        if rng.random() < dropout_prob:
            run_len = int(rng.integers(*dropout_len_range))
            hold_value = out[t].copy()
            for k in range(t, min(T, t + run_len)):
                out[k] = hold_value  # stale hold: tracker "stuck" on the last good estimate
            t += run_len
            continue
        if rng.random() < glitch_prob:
            out[t] = quat_normalize(quat_multiply(out[t], _random_small_rotation(rng, glitch_deg)))
        t += 1
    return out


def corrupt_dataset(clean: dict[str, dict[str, np.ndarray]], seed: int = 0
                     ) -> dict[str, dict[str, np.ndarray]]:
    """clean: {file: {joint: (T,4)}}. Returns the matching noisy version, one independent RNG
    stream per (file, joint) so corruption is reproducible given the same seed."""
    rng_master = np.random.default_rng(seed)
    out = {}
    for fname, joints in clean.items():
        out[fname] = {}
        for jname, quats in joints.items():
            local_rng = np.random.default_rng(rng_master.integers(0, 2**31))
            out[fname][jname] = corrupt_sequence(quats, local_rng)
    return out
