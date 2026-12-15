"""Section 8.10 / Section 9.F: BVH skeleton export. BVH is a plain text format, so this is a
from-scratch writer (not a library wrapper) - HIERARCHY block (bone offsets + channel order),
then a MOTION block (per-frame channel values). Rotation order is explicit (ZXY here) because
BVH has no single universal convention and silently assuming the wrong one is a classic source
of "technically valid file, visibly wrong animation" bugs (Section 8: "joint rotation order").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.skeleton import JOINT_NAMES, PARENT, ROOT_JOINT
from retargeting.retarget import quat_multiply, quat_conjugate

# BVH convention used here: Y-up, Z-forward, X-left, rotation channel order Zrotation Xrotation
# Yrotation (a common MotionBuilder-style convention). This matches the +Y-up convention that
# retargeting/retarget.py's REST_DIRECTION uses (see that module's comment for why / where the
# MediaPipe axis fix actually happens), so these offsets are simply the same rest pose, in
# centimetres instead of unit directions.
_CHANNEL_ORDER = "ZXY"

# Rest-pose bone offsets (BVH's "OFFSET" = translation from parent to this joint in rest pose),
# in centimetres for human-scale plausibility in tools that assume cm. Directions match
# RESEARCH.md's documented rest pose; magnitudes are a generic adult proportion approximation
# since no camera calibration gives a true per-subject scale (Section 6.E) - see LIMITATIONS.md.
REST_OFFSET_CM: dict[str, np.ndarray] = {
    "Hips": np.array([0.0, 0.0, 0.0]),
    "Spine": np.array([0.0, 12.0, 0.0]), "Chest": np.array([0.0, 12.0, 0.0]),
    "Neck": np.array([0.0, 10.0, 0.0]), "Head": np.array([0.0, 8.0, 0.0]),
    "LeftShoulder": np.array([10.0, 4.0, 0.0]), "LeftElbow": np.array([28.0, 0.0, 0.0]),
    "LeftWrist": np.array([25.0, 0.0, 0.0]),
    "RightShoulder": np.array([-10.0, 4.0, 0.0]), "RightElbow": np.array([-28.0, 0.0, 0.0]),
    "RightWrist": np.array([-25.0, 0.0, 0.0]),
    "LeftHip": np.array([9.0, 0.0, 0.0]), "LeftKnee": np.array([0.0, -42.0, 0.0]),
    "LeftAnkle": np.array([0.0, -42.0, 0.0]),
    "RightHip": np.array([-9.0, 0.0, 0.0]), "RightKnee": np.array([0.0, -42.0, 0.0]),
    "RightAnkle": np.array([0.0, -42.0, 0.0]),
    "LeftToe": np.array([0.0, 0.0, 14.0]), "RightToe": np.array([0.0, 0.0, 14.0]),
}


def _quat_to_euler_zxy_deg(q: np.ndarray) -> tuple[float, float, float]:
    """w,x,y,z quaternion -> intrinsic Z,X,Y Euler angles in degrees, matching _CHANNEL_ORDER."""
    w, x, y, z = q
    # Build rotation matrix then extract ZXY Euler - standard closed-form extraction.
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    sx = np.clip(-r12, -1.0, 1.0)
    x_rot = np.arcsin(sx)
    if abs(np.cos(x_rot)) > 1e-6:
        z_rot = np.arctan2(r10, r11)
        y_rot = np.arctan2(r02, r22)
    else:  # gimbal lock fallback
        z_rot = np.arctan2(-r01, r00)
        y_rot = 0.0
    return np.degrees(z_rot), np.degrees(x_rot), np.degrees(y_rot)


_END_SITE_DIRECTION: dict[str, np.ndarray] = {
    "Head": np.array([0.0, 8.0, 0.0]),
    "LeftWrist": np.array([12.0, 0.0, 0.0]), "RightWrist": np.array([-12.0, 0.0, 0.0]),
    "LeftToe": np.array([0.0, 0.0, 8.0]), "RightToe": np.array([0.0, 0.0, 8.0]),
}


def _write_joint(lines: list[str], joint: str, depth: int, children_of: dict) -> None:
    indent = "  " * depth
    tag = "ROOT" if joint == ROOT_JOINT else "JOINT"
    lines.append(f"{indent}{tag} {joint}")
    lines.append(f"{indent}{{")
    off = REST_OFFSET_CM[joint]
    lines.append(f"{indent}  OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}")
    if joint == ROOT_JOINT:
        lines.append(f"{indent}  CHANNELS 6 Xposition Yposition Zposition "
                      f"{_CHANNEL_ORDER[0]}rotation {_CHANNEL_ORDER[1]}rotation {_CHANNEL_ORDER[2]}rotation")
    else:
        lines.append(f"{indent}  CHANNELS 3 {_CHANNEL_ORDER[0]}rotation {_CHANNEL_ORDER[1]}rotation {_CHANNEL_ORDER[2]}rotation")
    kids = children_of.get(joint, [])
    if kids:
        for child in kids:
            _write_joint(lines, child, depth + 1, children_of)
    else:
        # End Site direction follows the same joint's own rest direction (Head continues
        # upward, wrists continue outward along the arm, toes continue forward) rather than a
        # single hardcoded "-Y" that would be anatomically backwards for Head specifically.
        end_dir = _END_SITE_DIRECTION.get(joint, np.array([0.0, -5.0, 0.0]))
        lines.append(f"{indent}  End Site")
        lines.append(f"{indent}  {{")
        lines.append(f"{indent}    OFFSET {end_dir[0]:.4f} {end_dir[1]:.4f} {end_dir[2]:.4f}")
        lines.append(f"{indent}  }}")
    lines.append(f"{indent}}}")


def write_bvh(path: str | Path, local_rotations: dict[str, np.ndarray], root_translation_cm: np.ndarray,
              valid_mask: np.ndarray, fps: float) -> None:
    """local_rotations: {joint: (T,4) quaternion}, from retargeting.solve_sequence_rotations.
    root_translation_cm: (T,3). Frames where valid_mask is False are DROPPED, not interpolated
    silently and not zero-filled - a BVH file with invented frames for a gap would misrepresent
    unobserved motion as observed (Section 16). Downstream tools reading the file get a shorter,
    but entirely real, animation; gap-filling (if desired) must happen explicitly upstream in
    motion_processing/interpolation.py before export, where it is visible and logged.
    """
    children_of: dict[str, list[str]] = {}
    for j, p in PARENT.items():
        if p is not None:
            children_of.setdefault(p, []).append(j)

    header = ["HIERARCHY"]
    _write_joint(header, ROOT_JOINT, 0, children_of)

    valid_frames = np.flatnonzero(valid_mask)
    motion_lines = []
    for t in valid_frames:
        values = []
        tpos = root_translation_cm[t]
        values.extend([f"{tpos[0]:.5f}", f"{tpos[1]:.5f}", f"{tpos[2]:.5f}"])
        for joint in _ordered_joints(children_of):
            q = local_rotations[joint][t]
            z, x, y = _quat_to_euler_zxy_deg(q)
            if joint == ROOT_JOINT:
                values.extend([f"{z:.5f}", f"{x:.5f}", f"{y:.5f}"])
            else:
                values.extend([f"{z:.5f}", f"{x:.5f}", f"{y:.5f}"])
        motion_lines.append(" ".join(values))

    out = header + [
        "MOTION",
        f"Frames: {len(valid_frames)}",
        f"Frame Time: {1.0/fps:.6f}",
        *motion_lines,
    ]
    Path(path).write_text("\n".join(out) + "\n")


def _ordered_joints(children_of: dict[str, list[str]]) -> list[str]:
    """DFS order matching how `_write_joint` wrote the HIERARCHY block, since MOTION values
    must appear in exactly that order."""
    order = []

    def visit(j):
        order.append(j)
        for c in children_of.get(j, []):
            visit(c)

    visit(ROOT_JOINT)
    return order


def read_bvh_frame_count(path: str | Path) -> int:
    """Used by tests/test_export.py to validate a written file by re-reading it, per the
    principle taken from Mimic/Video-to-3D-Animation in REFERENCE_ANALYSIS.md: validate an
    export by re-parsing it, not just by confirming the write call didn't raise."""
    text = Path(path).read_text()
    for line in text.splitlines():
        if line.startswith("Frames:"):
            return int(line.split(":")[1].strip())
    raise ValueError("no 'Frames:' line found - not a valid BVH motion section")
