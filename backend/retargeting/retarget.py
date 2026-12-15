"""Section 8: "convert motion into bone rotations." This solves the SWING component of each
bone's rotation (the direction it points) from joint positions - it does not and cannot solve
the TWIST component (rotation about the bone's own long axis, e.g. forearm pronation or thigh
internal rotation) from position landmarks alone. This is a well-known limitation of
marker/landmark-based retargeting (see RESEARCH.md §5 "Swing-twist ambiguity") and is documented
rather than silently guessed at (Section 16: do not misrepresent what was actually computed).

Method: a minimal, from-scratch "shortest-arc" swing solver, computed top-down from the root so
each joint's local rotation is relative to its (possibly already-rotated) parent, exactly as a
rigged skeleton's bone hierarchy requires.
"""
from __future__ import annotations

import numpy as np

from core.skeleton import JOINT_NAMES, PARENT, ROOT_JOINT


# ---------------------------------------------------------------------------
# Quaternion helpers (w, x, y, z convention throughout, matching core/models.Quat)
# ---------------------------------------------------------------------------
def quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """The rotation that takes v_from onto v_to (shortest arc). Both are normalised internally."""
    a = v_from / (np.linalg.norm(v_from) + 1e-12)
    b = v_to / (np.linalg.norm(v_to) + 1e-12)
    d = float(np.dot(a, b))
    if d > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if d < -0.999999:
        # 180 degrees: need *a* axis perpendicular to a - pick the least-aligned world axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis) + 1e-12
        return np.array([0.0, axis[0], axis[1], axis[2]])
    axis = np.cross(a, b)
    w = 1.0 + d
    q = np.array([w, axis[0], axis[1], axis[2]])
    return q / np.linalg.norm(q)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]])
    r = quat_multiply(quat_multiply(q, qv), quat_conjugate(q))
    return r[1:]


def orthonormal_frame_from_points(origin: np.ndarray, right_hint: np.ndarray, up_hint: np.ndarray
                                   ) -> np.ndarray:
    """Builds an orthonormal (right, up, forward) frame from two non-parallel direction hints,
    via Gram-Schmidt - used for the root/pelvis orientation, which has no single bone direction
    to read off the way a limb does (Section 6.E-adjacent: deriving an orientation from points,
    a standard technique in biomechanics / motion capture, not a measurement of a real sensor).
    Returns a quaternion representing this frame relative to world axes (+X right, +Y up, +Z fwd).
    """
    right = right_hint / (np.linalg.norm(right_hint) + 1e-12)
    up_raw = up_hint - np.dot(up_hint, right) * right  # Gram-Schmidt: remove the right component
    up = up_raw / (np.linalg.norm(up_raw) + 1e-12)
    forward = np.cross(right, up)
    forward /= np.linalg.norm(forward) + 1e-12
    up = np.cross(forward, right)  # re-orthogonalize

    rot_matrix = np.column_stack([right, up, forward])
    return _quat_from_matrix(rot_matrix)


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """Standard Shepperd's-method matrix->quaternion conversion."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / (np.linalg.norm(q) + 1e-12)


# ---------------------------------------------------------------------------
# Rest pose: fixed local bone directions in a neutral standing pose (not derived from data).
# Expressed as unit vectors in the PARENT's rest-local frame. +Y is up, +X is the character's
# own left, +Z is forward - the conventional, glTF/BVH-friendly layout. MediaPipe's own
# world_landmarks do NOT use this convention natively (empirically, +Y points toward the feet,
# not the head - see git history of this build); that mismatch is corrected exactly once, at
# the point world_landmarks are read, in motion_reconstruction/reconstruct.py's `_AXIS_FIX`, so
# every PosePilot-internal module (this one, export/, motion_processing/) can consistently
# assume the standard +Y-up convention below without each one re-deriving or re-fixing it.
# ---------------------------------------------------------------------------
REST_DIRECTION: dict[str, np.ndarray] = {
    "Spine": np.array([0.0, 1.0, 0.0]), "Chest": np.array([0.0, 1.0, 0.0]),
    "Neck": np.array([0.0, 1.0, 0.0]), "Head": np.array([0.0, 1.0, 0.0]),
    "LeftShoulder": np.array([1.0, 0.0, 0.0]), "LeftElbow": np.array([1.0, 0.0, 0.0]),
    "LeftWrist": np.array([1.0, 0.0, 0.0]),
    "RightShoulder": np.array([-1.0, 0.0, 0.0]), "RightElbow": np.array([-1.0, 0.0, 0.0]),
    "RightWrist": np.array([-1.0, 0.0, 0.0]),
    "LeftHip": np.array([0.0, -1.0, 0.0]), "LeftKnee": np.array([0.0, -1.0, 0.0]),
    "LeftAnkle": np.array([0.0, -1.0, 0.0]),
    "RightHip": np.array([0.0, -1.0, 0.0]), "RightKnee": np.array([0.0, -1.0, 0.0]),
    "RightAnkle": np.array([0.0, -1.0, 0.0]),
    "LeftToe": np.array([0.0, 0.0, 1.0]), "RightToe": np.array([0.0, 0.0, 1.0]),
}


def solve_frame_rotations(local_positions: np.ndarray) -> dict[str, np.ndarray]:
    """local_positions: (J, 3) for ONE frame, hip-relative (local_positions[Hips] == 0), J
    ordered as core.skeleton.JOINT_NAMES. Returns {joint_name: local_quaternion}, each relative
    to its own parent, computed top-down so a parent's solved rotation is used when resolving its
    children's local rotation (Section 8: "use quaternion-based rotations where appropriate").
    `Hips` itself gets the 3-point root-frame orientation; every other joint gets a swing-only
    shortest-arc rotation from its rest direction to its observed direction *in its parent's
    current frame* (not world space - that distinction is what makes this hierarchical rather
    than just "33 independent angles").
    """
    idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    global_rot: dict[str, np.ndarray] = {}
    local_rot: dict[str, np.ndarray] = {}

    # Root orientation from three points: hips give "right", hips-to-chest gives an "up" hint.
    left_hip, right_hip = local_positions[idx["LeftHip"]], local_positions[idx["RightHip"]]
    chest = local_positions[idx["Chest"]]
    right_vec = right_hip - left_hip
    up_hint = chest - local_positions[idx[ROOT_JOINT]]
    if np.linalg.norm(right_vec) < 1e-6 or np.linalg.norm(up_hint) < 1e-6:
        root_q = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        root_q = orthonormal_frame_from_points(local_positions[idx[ROOT_JOINT]], right_vec, up_hint)
    global_rot[ROOT_JOINT] = root_q
    local_rot[ROOT_JOINT] = root_q  # root's "local" rotation IS its world/root-space rotation

    # Breadth-first-ish traversal: process joints only after their parent is resolved.
    remaining = [j for j in JOINT_NAMES if j != ROOT_JOINT]
    # JOINT_NAMES is already defined parent-before-child in core/skeleton.py, so a single pass
    # in that order is already a valid topological order; assert that rather than re-sort blindly.
    for joint in remaining:
        parent = PARENT[joint]
        assert parent in global_rot, f"{joint}'s parent {parent} not yet resolved - JOINT_NAMES order assumption violated"
        parent_global = global_rot[parent]

        # Find this joint's own child to read a direction from (toes/head/wrists have children
        # too few in this rig to need special-casing: every non-leaf has exactly one child here).
        children = [j for j, p in PARENT.items() if p == joint]
        if not children or joint not in REST_DIRECTION:
            # Leaf (hands/head/toes) or no rest direction defined: inherit parent's rotation
            # (i.e. this joint doesn't bend relative to its parent in this simplified rig).
            global_rot[joint] = parent_global
            local_rot[joint] = np.array([1.0, 0.0, 0.0, 0.0])
            continue

        child = children[0]
        observed_world = local_positions[idx[child]] - local_positions[idx[joint]]
        # Express the observed direction in the PARENT's current local frame (undo parent's
        # rotation), so the swing solved below is relative to the parent, not absolute world -
        # this is exactly the "local_rot[joint] = inverse(global_rot[parent]) * global_rot[joint]"
        # relationship described in RESEARCH.md.
        observed_in_parent_frame = quat_rotate_vector(quat_conjugate(parent_global), observed_world)
        rest_dir = REST_DIRECTION[joint]
        swing_q = quat_from_two_vectors(rest_dir, observed_in_parent_frame)

        local_rot[joint] = swing_q
        global_rot[joint] = quat_multiply(parent_global, swing_q)

    return local_rot


def solve_sequence_rotations(local_positions_seq: np.ndarray, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    """local_positions_seq: (T, J, 3). Returns {joint_name: (T, 4) quaternion array}, NaN rows
    where valid_mask is False (so downstream code does not mistake "never solved" for identity).
    """
    T = local_positions_seq.shape[0]
    out = {j: np.full((T, 4), np.nan) for j in JOINT_NAMES}
    for t in range(T):
        if not valid_mask[t]:
            continue
        frame_rot = solve_frame_rotations(local_positions_seq[t])
        for j, q in frame_rot.items():
            out[j][t] = q
    return out
