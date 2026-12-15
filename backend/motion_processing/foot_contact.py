"""Section 6.D: foot contact detection and foot-sliding measurement. Section G of the
REFERENCE_ANALYSIS notes that Kinesia and FreeClipMoCap both give this its own module
(scene/footlock.py, solver/grounding.py) rather than folding it into generic smoothing - this
file follows that same separation, implemented independently.

Units note: positions here come from `motion_reconstruction` (hip-relative, MediaPipe
world-landmark-derived). "Ground" is estimated from the data itself (a low percentile of ankle
height over the clip), not measured - there is no real floor-plane calibration available from
monocular video, so this is explicitly an estimate, consistent with Section 6.D asking for
"ground-plane estimation" rather than "ground-plane measurement."
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.skeleton import JOINT_NAMES

FOOT_PAIRS = [("LeftAnkle", "LeftToe"), ("RightAnkle", "RightToe")]


@dataclass
class FootContactResult:
    contact_mask: dict[str, np.ndarray]       # joint name -> (T,) bool
    ground_height: dict[str, float]           # joint name -> estimated ground Y (up-axis) value
    sliding_distance: dict[str, np.ndarray]   # joint name -> (T,) per-frame sliding distance while "in contact"


def _up_axis_height(positions: np.ndarray, joint_idx: int) -> np.ndarray:
    """MediaPipe world-landmark convention: +Y points DOWN in image-space-derived axes for some
    outputs, but world_landmarks follow a right-handed, roughly gravity-aligned frame where
    smaller Y is "up". Rather than hard-assume a sign, ground estimation below uses whichever
    axis has the least horizontal (walking-direction) variance relative to its own range, which
    for a person standing/walking on a floor is reliably the vertical axis. See RESEARCH.md.
    """
    return positions[:, joint_idx, :]


def estimate_vertical_axis(positions: np.ndarray, valid_mask: np.ndarray, joint_indices: list[int]) -> int:
    """Picks which of the 3 coordinate axes behaves like "up" for THIS clip: the axis on which
    the feet's minimum (the ground contact) is reached repeatedly and sharply, i.e. the axis
    with the most low-value time spent near its own 5th percentile. This avoids hard-coding a
    sign convention that could silently be wrong for a different pose-estimation engine later.
    """
    best_axis, best_score = 1, -np.inf
    for axis in range(3):
        vals = positions[valid_mask][:, joint_indices, axis].ravel()
        if len(vals) < 5:
            continue
        p5 = np.percentile(vals, 5)
        near_bottom_frac = float(np.mean(vals < p5 + 0.02))
        # the vertical axis should also have the largest usable range relative to the others
        rng = float(np.ptp(vals))
        score = near_bottom_frac * rng
        if score > best_score:
            best_score, best_axis = score, axis
    return best_axis


def detect_foot_contact(positions: np.ndarray, valid_mask: np.ndarray, fps: float,
                         velocity_percentile: float = 25.0, min_consecutive_frames: int = 3,
                         vertical_axis: int | None = None) -> FootContactResult:
    """positions: (T, J, 3), units/frame depend on the caller - see the module docstring and
    `motion_reconstruction.extract_image_space_positions` for why this should normally be called
    with IMAGE-SPACE foot positions, not hip-relative world positions.

    Ground height is estimated as the median height among a joint's own lowest-velocity frames
    (Section 6.D "ground-plane estimation"), not a fixed percentile of raw height - a fixed
    "5th percentile = ground" guess silently assumes which coordinate direction is "down", which
    differs between MediaPipe's image-space convention (y increases downward: ground = largest
    y) and its world-landmark convention. Using "the height value where the foot dwells with low
    velocity" sidesteps needing to know that sign at all: a stance phase is, by definition, a
    sustained period of near-zero foot velocity, which a brief swing-apex pause is not.

    `velocity_percentile` (NOT an absolute speed) is a real fix made during this build's own
    testing: a fixed absolute velocity cutoff was tried first and found ZERO contact frames on
    the real sample video, because normalised image-space velocity during a fast running gait's
    *slowest* instant (~0.10-0.15 units/s, measured on that clip) was still ~10x higher than a
    plausible-looking fixed threshold (0.01). That absolute number would also have been wrong in
    a different way for a different clip (different resolution, framing, or motion speed), so
    rather than re-guess a new constant, the threshold is now relative to each joint's own
    observed velocity distribution in the clip being processed - the bottom `velocity_percentile`
    percent of a foot's own speed counts as "slow enough," whatever that speed happens to be in
    absolute terms. See EXPERIMENTS.md for the measured before/after numbers on the real clip.
    """
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    foot_joint_names = [j for pair in FOOT_PAIRS for j in pair]
    foot_indices = [name_to_idx[j] for j in foot_joint_names]
    axis = vertical_axis if vertical_axis is not None else estimate_vertical_axis(positions, valid_mask, foot_indices)

    contact_mask: dict[str, np.ndarray] = {}
    ground_height: dict[str, float] = {}
    sliding: dict[str, np.ndarray] = {}

    dt = 1.0 / fps
    for joint in foot_joint_names:
        ji = name_to_idx[joint]
        height = positions[:, ji, axis]
        pos_xyz = positions[:, ji, :]

        vel = np.zeros(len(height))
        for t in range(1, len(height)):
            if valid_mask[t] and valid_mask[t - 1]:
                vel[t] = np.linalg.norm(pos_xyz[t] - pos_xyz[t - 1]) / dt

        valid_vel_idx = np.flatnonzero(valid_mask)
        if len(valid_vel_idx) < 5:
            ground_height[joint] = 0.0
            contact_mask[joint] = np.zeros(len(height), dtype=bool)
            sliding[joint] = np.zeros(len(height))
            continue

        # Adaptive speed cutoff: the bottom `velocity_percentile` of THIS joint's own observed
        # speed in THIS clip, not a hand-picked absolute number (see docstring above for why).
        valid_vels = vel[valid_vel_idx]
        speed_cutoff = float(np.percentile(valid_vels, velocity_percentile))

        # "dwelling" frames (slowest half of those already-slow frames) -> their height tells us
        # where the ground actually is, in whatever units/sign this positions array uses.
        dwell_cutoff = np.percentile(valid_vels, max(velocity_percentile / 2, 5))
        dwelling_idx = valid_vel_idx[valid_vels <= dwell_cutoff]
        ground = float(np.median(height[dwelling_idx])) if len(dwelling_idx) else float(np.median(height[valid_vel_idx]))
        ground_height[joint] = ground

        # "near ground": within the typical spread of the dwelling frames themselves (their own
        # distance-from-ground, at a generous percentile) rather than a fraction of the FULL
        # height range - the full range is dominated by the swing phase's large excursion, which
        # would otherwise make the ground band unrealistically tight relative to a joint (like
        # the ankle, which keeps rotating a little even while the foot is planted) that is never
        # perfectly still even during genuine contact.
        dwelling_height_dev = np.abs(height[dwelling_idx] - ground) if len(dwelling_idx) else np.array([0.01])
        tol = max(1e-3, float(np.percentile(dwelling_height_dev, 75)) * 1.5)
        near_ground = np.abs(height - ground) < tol
        slow = vel <= speed_cutoff

        raw_contact = near_ground & slow & valid_mask
        # hysteresis: require a run of at least min_consecutive_frames to count as "contact"
        contact = np.zeros(len(height), dtype=bool)
        run_start = None
        for t in range(len(height) + 1):
            is_on = t < len(height) and raw_contact[t]
            if is_on and run_start is None:
                run_start = t
            elif not is_on and run_start is not None:
                if t - run_start >= min_consecutive_frames:
                    contact[run_start:t] = True
                run_start = None
        contact_mask[joint] = contact

        # sliding distance: horizontal displacement while nominally "in contact" (should be ~0)
        horiz_axes = [a for a in range(3) if a != axis]
        slide = np.zeros(len(height))
        for t in range(1, len(height)):
            if contact[t] and contact[t - 1]:
                slide[t] = np.linalg.norm(pos_xyz[t, horiz_axes] - pos_xyz[t - 1, horiz_axes])
        sliding[joint] = slide

    return FootContactResult(contact_mask=contact_mask, ground_height=ground_height, sliding_distance=sliding)


def apply_foot_lock(positions: np.ndarray, contact: FootContactResult) -> np.ndarray:
    """A minimal positional IK lock (Section 6.D: "use inverse keyframe...to maintain planted
    feet"): while a foot is marked in-contact, freeze its horizontal position at the value from
    the first frame of that contact run, and only let the vertical axis still move (so a flat
    foot during a contact phase that was ever so slightly tilted doesn't get glued at an angle).
    This is a position-space correction here; retargeting/ is where the corresponding joint
    ROTATIONS get solved for a rigged character, which is the real, chain-aware IK Section 6.D
    ultimately asks for -- this function fixes the ankle/toe target positions it should solve
    towards, not the full leg chain.
    """
    out = positions.copy()
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    for pair in FOOT_PAIRS:
        for joint in pair:
            ji = name_to_idx[joint]
            mask = contact.contact_mask[joint]
            axis_guess = estimate_vertical_axis(positions, np.ones(len(positions), dtype=bool), [ji])
            horiz_axes = [a for a in range(3) if a != axis_guess]
            t = 0
            n = len(mask)
            while t < n:
                if not mask[t]:
                    t += 1
                    continue
                run_start = t
                while t < n and mask[t]:
                    t += 1
                run_end = t
                anchor = out[run_start, ji, horiz_axes]
                out[run_start:run_end, ji, horiz_axes] = anchor
    return out


def measure_total_sliding(contact: FootContactResult) -> dict[str, float]:
    return {joint: float(np.sum(dist)) for joint, dist in contact.sliding_distance.items()}
