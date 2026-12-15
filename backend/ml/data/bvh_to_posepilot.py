"""Section 7: training data preparation. Parses the real CMU Graphics Lab Motion Capture
Database clips in datasets/cmu_mocap_subset/ (see THIRD_PARTY_NOTICES.md for licence - CMU
places no restrictions on this data) into PosePilot's 19-joint skeleton, as CLEAN quaternion
sequences. These become the "ground truth" half of the (noisy, clean) training pairs - the noise
itself is added synthetically in noise_model.py, per Section 7's explicit fallback ("If a
suitable dataset is unavailable, first build the complete baseline and prepare a reproducible
synthetic-data generation pipeline") - see REFERENCE_ANALYSIS.md for why a Blender-rendered
paired dataset (ExtendedMocap's actual approach) was not reproducible in this sandbox.

Real finding from parsing the actual files (not assumed): different joints' CHANNELS lines
declare DIFFERENT rotation orders in some BVH exports (observed Z,Y,X on these CMU files vs this
project's own BVH writer using Z,X,Y) - Section 8's warning against assuming a universal
rotation order is read from each joint's own CHANNELS line, never hardcoded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from bvh import Bvh

from retargeting.retarget import quat_multiply

# CMU skeleton joint name -> PosePilot joint name. CMU's "LeftShoulder"/"RightShoulder" are
# clavicles (same naming-convention issue documented for Mixamo in core/skeleton.py), so they
# are intentionally left unmapped here and PosePilot's LeftShoulder/RightShoulder instead read
# CMU's LeftArm/RightArm (upper arm) - consistent with that same documented decision.
CMU_TO_POSEPILOT: dict[str, str] = {
    "Hips": "Hips",
    "LowerBack": "Spine", "Spine1": "Chest",
    "Neck1": "Neck", "Head": "Head",
    "LeftArm": "LeftShoulder", "LeftForeArm": "LeftElbow", "LeftHand": "LeftWrist",
    "RightArm": "RightShoulder", "RightForeArm": "RightElbow", "RightHand": "RightWrist",
    "LeftUpLeg": "LeftHip", "LeftLeg": "LeftKnee", "LeftFoot": "LeftAnkle", "LeftToeBase": "LeftToe",
    "RightUpLeg": "RightHip", "RightLeg": "RightKnee", "RightFoot": "RightAnkle", "RightToeBase": "RightToe",
}


def _euler_to_quat(order: str, angles_deg: tuple[float, float, float]) -> np.ndarray:
    """order e.g. 'ZYX' (as literally declared by that joint's own CHANNELS line - read, not
    assumed). Returns w,x,y,z. Built from elemental axis-angle quaternions composed in the
    file's declared order, which is the only way to be correct across BVH files with
    different-ordered CHANNELS lines."""
    axis_quat = {
        "X": lambda d: np.array([np.cos(d / 2), np.sin(d / 2), 0, 0]),
        "Y": lambda d: np.array([np.cos(d / 2), 0, np.sin(d / 2), 0]),
        "Z": lambda d: np.array([np.cos(d / 2), 0, 0, np.sin(d / 2)]),
    }
    rad = {ax: np.radians(val) for ax, val in zip(order, angles_deg)}
    q = np.array([1.0, 0.0, 0.0, 0.0])
    # BVH applies rotations in the order listed, each about the CURRENT local axes (intrinsic),
    # which composes as q_total = q_first * q_second * q_third applied left-to-right in order.
    for ax in order:
        q = quat_multiply(q, axis_quat[ax](rad[ax]))
    return q / np.linalg.norm(q)


def load_bvh_as_posepilot_quats(path: str | Path) -> dict[str, np.ndarray]:
    """Returns {posepilot_joint: (T, 4) quaternion array} for every joint CMU_TO_POSEPILOT
    covers that is actually present in this file (all of them, for the CMU skeleton, but this
    stays defensive in case a differently-structured BVH is ever pointed at this function)."""
    text = Path(path).read_text()
    b = Bvh(text)
    joint_names_in_file = set(b.get_joints_names())

    out: dict[str, list[np.ndarray]] = {pp: [] for pp in set(CMU_TO_POSEPILOT.values())}
    for cmu_name, pp_name in CMU_TO_POSEPILOT.items():
        if cmu_name not in joint_names_in_file:
            continue
        channels = b.joint_channels(cmu_name)
        rot_channels = [c for c in channels if c.endswith("rotation")]
        order = "".join(c[0] for c in rot_channels)  # e.g. "ZYX" - read from THIS file, THIS joint
        quats = np.zeros((b.nframes, 4))
        for t in range(b.nframes):
            vals = b.frame_joint_channels(t, cmu_name, rot_channels)
            quats[t] = _euler_to_quat(order, tuple(vals))
        out[pp_name] = quats
    return {k: np.array(v) for k, v in out.items() if len(v) > 0}


def load_dataset_dir(dir_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Returns {filename: {joint: (T,4) quats}} for every .bvh file in dir_path. Filenames are
    kept as the split key downstream (Section 7: "separate train/validation/testing data by
    source motion" - splitting by file, never by frame, is what that requires)."""
    out = {}
    for f in sorted(Path(dir_path).glob("*.bvh")):
        try:
            out[f.stem] = load_bvh_as_posepilot_quats(f)
        except Exception as e:  # noqa: BLE001 - deliberately broad: one bad file shouldn't kill the whole load
            print(f"WARNING: failed to parse {f.name}: {e}")
    return out
