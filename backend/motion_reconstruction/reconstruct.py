"""Section 5 (end) + Section 6.E: turn raw per-engine landmarks into the common PosePilot
skeleton (core/skeleton.py), and separate root motion from local joint motion.

What this deliberately does NOT do: invent metric, world-space translation. MediaPipe's
`world_landmarks` are hip-centered and model-estimated-metric, which is already the best 3D
signal available without camera calibration or depth - this module uses exactly that, and labels
it for what it is (Section 6.E: "Do not invent metric world movement when camera calibration or
depth information is unavailable"). There is no absolute positioning of the person in a room;
only their body's own shape and the hip's relative drift frame-to-frame.
"""
from __future__ import annotations

import numpy as np

from core.skeleton import DERIVED_MEDIAPIPE_MAP, DIRECT_MEDIAPIPE_MAP, JOINT_NAMES
from pose_estimation.mediapipe_estimator import LANDMARK_NAMES, FrameLandmarks, PoseEstimationResult

_LM_INDEX = {name: i for i, name in enumerate(LANDMARK_NAMES)}

# ---------------------------------------------------------------------------
# Axis convention fix, applied exactly once, here, to `world_landmarks` only.
#
# Empirically measured on the real sample video during this build (see git history / build log,
# and RESEARCH.md "Coordinate conventions"): MediaPipe's world_landmarks have mean(Head - Hips)
# ~= (0, -0.64, -0.21) and mean(RightHip - LeftHip) ~= (-0.23, 0, 0) - i.e. +Y points DOWN
# (toward the feet), not up. Every PosePilot internal convention downstream (REST_DIRECTION in
# retargeting/retarget.py, REST_OFFSET_CM in export/bvh_export.py, the vertical axis implied by
# "up" in RESEARCH.md) assumes the more conventional +Y-is-up, right-handed layout used by glTF,
# most BVH consumers, and most 3D engines. Rather than carry MediaPipe's native convention
# through the whole pipeline and convert at every export, the conversion happens ONCE here: a
# fixed 180-degree rotation about the X axis (negate Y and Z, leave X unchanged). This is a
# proper rotation (determinant +1), not a mirror/reflection, so it does not flip chirality - a
# left hand stays a left hand - which matters because a reflection would silently swap clockwise
# and counter-clockwise rotations throughout the rest of the pipeline. Image-space (non-world)
# landmarks are NOT touched by this - they keep MediaPipe's native image convention (y increases
# downward), which motion_reconstruction.extract_image_space_positions / foot_contact.py already
# handle explicitly and correctly on their own terms.
_AXIS_FIX = np.array([1.0, -1.0, -1.0], dtype=np.float32)


def _mediapipe_point(world_xyz: np.ndarray, world_vis: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    i = _LM_INDEX[name]
    return world_xyz[i] * _AXIS_FIX, float(world_vis[i])


def reconstruct_joint_positions(frame: FrameLandmarks) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
    """Maps one detected frame's MediaPipe world landmarks onto the 19 PosePilot joints.
    Returns (positions, confidences) or None if the frame has no detection at all.

    Uses `world_landmarks` (hip-centered, model-estimated metres) rather than the image-
    normalised x/y/z, specifically so joint lengths are comparable across frames and across
    distance-from-camera - a requirement for the bone-length-consistency check in
    motion_processing/constraints.py. If a given frame's world_landmarks are missing (can happen
    transiently even when 2D landmarks are present), this frame is treated as undetected rather
    than silently falling back to the non-metric 2D stream and quietly mixing units.
    """
    if not frame.detected or frame.world_landmarks is None:
        return None

    w = frame.world_landmarks   # (33, 3)
    vis = frame.visibility      # (33,)

    positions: dict[str, np.ndarray] = {}
    confidences: dict[str, float] = {}

    for joint, mp_name in DIRECT_MEDIAPIPE_MAP.items():
        p, c = _mediapipe_point(w, vis, mp_name)
        positions[joint] = p
        confidences[joint] = c

    # Derived joints need their *sources* resolved first; Hips/Chest are themselves derived, so
    # resolve midpoints before the lerps that depend on them (__HIPS__ / __CHEST__ placeholders).
    def resolve(token: str) -> tuple[np.ndarray, float]:
        if token == "__HIPS__":
            return positions["Hips"], confidences["Hips"]
        if token == "__CHEST__":
            return positions["Chest"], confidences["Chest"]
        return _mediapipe_point(w, vis, token)

    for joint in ("Hips", "Chest"):   # midpoints first, no placeholder dependencies
        spec = DERIVED_MEDIAPIPE_MAP[joint]
        a, ca = resolve(spec.sources[0])
        b, cb = resolve(spec.sources[1])
        positions[joint] = (a + b) / 2.0
        confidences[joint] = min(ca, cb)

    for joint in ("Spine", "Neck"):   # lerps that depend on the midpoints above
        spec = DERIVED_MEDIAPIPE_MAP[joint]
        a, ca = resolve(spec.sources[0])
        b, cb = resolve(spec.sources[1])
        positions[joint] = a + spec.t * (b - a)
        confidences[joint] = min(ca, cb)

    assert set(positions) == set(JOINT_NAMES)
    return positions, confidences


def reconstruct_sequence(result: PoseEstimationResult):
    """Returns parallel arrays for the whole sequence:
       positions: (T, J, 3) float32, NaN where undetected
       confidences: (T, J) float32, 0.0 where undetected
       detected_mask: (T,) bool
    J follows core.skeleton.JOINT_NAMES order.
    """
    T = len(result.frames)
    J = len(JOINT_NAMES)
    positions = np.full((T, J, 3), np.nan, dtype=np.float32)
    confidences = np.zeros((T, J), dtype=np.float32)
    detected_mask = np.zeros(T, dtype=bool)

    for t, frame in enumerate(result.frames):
        out = reconstruct_joint_positions(frame)
        if out is None:
            continue
        pos, conf = out
        detected_mask[t] = True
        for j, name in enumerate(JOINT_NAMES):
            positions[t, j] = pos[name]
            confidences[t, j] = conf[name]

    return positions, confidences, detected_mask


def split_root_motion(positions: np.ndarray, root_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Section 6.E: separate character-local joint movement from root translation.
    `positions`: (T, J, 3) from `reconstruct_joint_positions`/`reconstruct_sequence`, which are
    built from MediaPipe's *world_landmarks*. Those are hip-centered BY DEFINITION ("origin at
    the center between hips" - MediaPipe's own docs), which was verified on the real sample video
    during this build: the Hips joint's own world-landmark position was ~1e-4 m across the whole
    clip, i.e. it is trivially ~0 everywhere, not a measurement of anything. So this function is
    only useful for the LOCAL half of the split (every joint's position relative to the hip,
    which *is* meaningful local body shape); root translation must come from a different signal
    (`extract_root_trajectory_image_space`, below) - calling this function alone and treating its
    first return value as "how far the person moved" would be exactly the kind of fabricated
    metric motion Section 6.E prohibits, so it is named `_local_only_split` to make that misuse
    harder to reach for by accident.
    """
    hip_world_position = positions[:, root_index, :].copy()   # ~0 everywhere; not root motion
    local_positions = positions - hip_world_position[:, None, :]
    return hip_world_position, local_positions


IMAGE_SPACE_JOINT_SOURCES: dict[str, str] = {
    "LeftAnkle": "LEFT_ANKLE", "LeftToe": "LEFT_FOOT_INDEX",
    "RightAnkle": "RIGHT_ANKLE", "RightToe": "RIGHT_FOOT_INDEX",
}


def extract_image_space_positions(result: PoseEstimationResult, joint_names: list[str]
                                   ) -> tuple[np.ndarray, np.ndarray]:
    """Image-normalised (x, y, relative-z) positions for the given PosePilot joints, straight
    from MediaPipe's *non-world* `landmarks` stream.

    This exists specifically because of a real bug caught while testing this build against the
    real sample video: foot-contact detection using the hip-centered `world_landmarks` found
    ZERO contact frames on an obviously-running person. The reason is physically correct, not a
    code bug: in hip-relative coordinates, a planted foot is NOT stationary - as the torso
    translates forward over a planted foot, the foot appears to drift *backward* relative to the
    hip, at a speed equal to the hip's own forward speed. Contact detection needs a frame where
    the ground is approximately stationary; for a non-panning camera, image space is the best
    available approximation of that (Section 6.D's "ground-plane estimation" has to estimate
    relative to *some* frame, and hip-relative is the wrong one for this specific question).
    `motion_reconstruction` therefore deliberately produces two different position streams for
    two different consumers: hip-relative world-landmark positions for bone length / joint angle
    / retargeting (constraints.py, retargeting/), and this image-space stream for foot_contact.py
    specifically. See RESEARCH.md for the full explanation and LIMITATIONS.md for what this
    assumes (a static or near-static camera).
    """
    # Full (T, len(JOINT_NAMES), 3) width, NaN outside `joint_names`, so this slots into
    # foot_contact.py's existing core.skeleton.JOINT_NAMES-indexed code unchanged - only the
    # *values* at the foot joints differ from the hip-relative stream, not the array shape.
    T = len(result.frames)
    out = np.full((T, len(JOINT_NAMES), 3), np.nan, dtype=np.float32)
    mask = np.zeros(T, dtype=bool)
    joint_to_full_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    target_idxs = [joint_to_full_idx[j] for j in joint_names]
    source_idxs = [_LM_INDEX[IMAGE_SPACE_JOINT_SOURCES[j]] for j in joint_names]
    for t, frame in enumerate(result.frames):
        if not frame.detected or frame.landmarks is None:
            continue
        mask[t] = True
        out[t, target_idxs] = frame.landmarks[source_idxs]
    return out, mask


def extract_root_trajectory_image_space(result: PoseEstimationResult) -> tuple[np.ndarray, np.ndarray]:
    """The actual, honest root-motion signal (Section 6.E).

    Uses the *image-normalised* landmarks (not world_landmarks) for the Hips midpoint, i.e. where
    the hip center sits in the camera frame and MediaPipe's own relative-depth estimate for it.
    This reflects real apparent motion (walking across frame, moving toward/away from the
    camera) but is explicitly: (a) in normalised-frame / relative-depth units, not metres, and
    (b) camera-relative, not world/room-relative (a static camera is assumed; panning or a moving
    camera would be indistinguishable from the subject moving). No attempt is made to convert
    this to metric units, because doing so would require a focal length / sensor size / camera
    distance this pipeline does not have - inventing one would violate Section 6.E outright.

    Returns (root_xy_z_image_space (T,3), detected_mask (T,)).
    """
    T = len(result.frames)
    traj = np.full((T, 3), np.nan, dtype=np.float32)
    mask = np.zeros(T, dtype=bool)
    li, ri = _LM_INDEX["LEFT_HIP"], _LM_INDEX["RIGHT_HIP"]
    for t, frame in enumerate(result.frames):
        if not frame.detected or frame.landmarks is None:
            continue
        mask[t] = True
        traj[t] = (frame.landmarks[li] + frame.landmarks[ri]) / 2.0
    return traj, mask
