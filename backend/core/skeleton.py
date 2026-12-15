"""The common internal motion representation (Section 4 of the brief).

Every pose-estimation engine (today: MediaPipe; tomorrow: DWPose, GVHMR, ...) must produce
landmarks that get mapped into this *one* reduced joint set. Everything downstream — filtering,
constraints, foot contact, retargeting, export — only ever talks to this 19-joint skeleton, never
to engine-specific landmark indices. That is the whole point of having it: swapping the pose
estimator later should not require touching motion_processing/, retargeting/, or export/ at all.

Joint positions here are *not* metric. See core/models.py and RESEARCH.md for what the numbers
actually mean (camera-relative / MediaPipe world-landmark units), and never confuse them with
real-world meters.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1. The 19-joint PosePilot skeleton
# ---------------------------------------------------------------------------
# Chosen as the smallest rig that still has a distinct spine chain, both limbs, and toes (needed
# for foot-contact / grounding). This is deliberately similar in spirit to a reduced Mixamo rig,
# since Mixamo is the one rig format Section 8 asks us to support first.

JOINT_NAMES: list[str] = [
    "Hips",            # 0  root
    "Spine",           # 1
    "Chest",           # 2
    "Neck",            # 3
    "Head",            # 4
    "LeftShoulder",    # 5
    "LeftElbow",       # 6
    "LeftWrist",       # 7
    "RightShoulder",   # 8
    "RightElbow",      # 9
    "RightWrist",      # 10
    "LeftHip",         # 11
    "LeftKnee",        # 12
    "LeftAnkle",       # 13
    "LeftToe",         # 14
    "RightHip",        # 15
    "RightKnee",       # 16
    "RightAnkle",      # 17
    "RightToe",        # 18
]

JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}
ROOT_JOINT = "Hips"

# parent[name] = parent name, or None for the root. This hierarchy is validated at import time
# below (Section 6.C "skeletal hierarchy validation" starts here: a joint whose parent isn't the
# root and isn't reachable to the root is a bug, not a pose).
PARENT: dict[str, str | None] = {
    "Hips": None,
    "Spine": "Hips",
    "Chest": "Spine",
    "Neck": "Chest",
    "Head": "Neck",
    "LeftShoulder": "Chest",
    "LeftElbow": "LeftShoulder",
    "LeftWrist": "LeftElbow",
    "RightShoulder": "Chest",
    "RightElbow": "RightShoulder",
    "RightWrist": "RightElbow",
    "LeftHip": "Hips",
    "LeftKnee": "LeftHip",
    "LeftAnkle": "LeftKnee",
    "LeftToe": "LeftAnkle",
    "RightHip": "Hips",
    "RightKnee": "RightHip",
    "RightAnkle": "RightKnee",
    "RightToe": "RightAnkle",
}

# Bones that are expected to mirror each other (used by diagnostics for a symmetry sanity check
# and by constraints for bone-length consistency between left/right).
MIRROR_PAIRS: list[tuple[str, str]] = [
    ("LeftShoulder", "RightShoulder"),
    ("LeftElbow", "RightElbow"),
    ("LeftWrist", "RightWrist"),
    ("LeftHip", "RightHip"),
    ("LeftKnee", "RightKnee"),
    ("LeftAnkle", "RightAnkle"),
    ("LeftToe", "RightToe"),
]

FOOT_JOINTS = {"LeftAnkle", "LeftToe", "RightAnkle", "RightToe"}


def children_of(joint: str) -> list[str]:
    return [j for j, p in PARENT.items() if p == joint]


def chain_to_root(joint: str) -> list[str]:
    """[joint, parent, grandparent, ..., Hips]."""
    chain = [joint]
    while PARENT[chain[-1]] is not None:
        chain.append(PARENT[chain[-1]])
    return chain


def _validate_hierarchy() -> None:
    assert set(PARENT) == set(JOINT_NAMES), "PARENT and JOINT_NAMES must describe the same joints"
    roots = [j for j, p in PARENT.items() if p is None]
    assert roots == [ROOT_JOINT], f"exactly one root expected, got {roots}"
    for j in JOINT_NAMES:
        chain = chain_to_root(j)
        assert chain[-1] == ROOT_JOINT, f"{j} cannot reach the root (cycle or orphan joint)"
        assert len(chain) == len(set(chain)), f"{j} has a cycle in its parent chain"


_validate_hierarchy()


# ---------------------------------------------------------------------------
# 2. MediaPipe Pose (33-point BlazePose topology) -> PosePilot skeleton
# ---------------------------------------------------------------------------
# Indices match mediapipe.solutions.pose.PoseLandmark (imported by name, never hard-coded, in
# pose_estimation/mediapipe_estimator.py) so a MediaPipe version bump can't silently desync this.
# Several PosePilot joints have no 1:1 MediaPipe landmark and are *synthesised* from others; this
# is flagged explicitly because it is exactly the kind of approximation Section 5 asks us not to
# quietly misrepresent as a direct measurement.

@dataclass(frozen=True)
class DerivedJoint:
    """A PosePilot joint with no direct MediaPipe landmark."""
    kind: str                      # "midpoint" | "lerp"
    sources: tuple[str, ...]       # MediaPipe landmark names involved
    t: float = 0.5                 # lerp factor for kind == "lerp": sources[0] + t*(sources[1]-sources[0])


# Direct 1:1 mapping: PosePilot joint -> MediaPipe PoseLandmark enum name
DIRECT_MEDIAPIPE_MAP: dict[str, str] = {
    "LeftShoulder": "LEFT_SHOULDER",
    "LeftElbow": "LEFT_ELBOW",
    "LeftWrist": "LEFT_WRIST",
    "RightShoulder": "RIGHT_SHOULDER",
    "RightElbow": "RIGHT_ELBOW",
    "RightWrist": "RIGHT_WRIST",
    "LeftHip": "LEFT_HIP",
    "LeftKnee": "LEFT_KNEE",
    "LeftAnkle": "LEFT_ANKLE",
    "LeftToe": "LEFT_FOOT_INDEX",
    "RightHip": "RIGHT_HIP",
    "RightKnee": "RIGHT_KNEE",
    "RightAnkle": "RIGHT_ANKLE",
    "RightToe": "RIGHT_FOOT_INDEX",
    "Head": "NOSE",
}

# Joints synthesised from more than one MediaPipe landmark, because BlazePose has no spine/chest/
# neck/pelvis landmark at all.
DERIVED_MEDIAPIPE_MAP: dict[str, DerivedJoint] = {
    "Hips":  DerivedJoint("midpoint", ("LEFT_HIP", "RIGHT_HIP")),
    "Chest": DerivedJoint("midpoint", ("LEFT_SHOULDER", "RIGHT_SHOULDER")),
    # Spine/Neck have no landmark on either side: approximate along the Hips->Chest and
    # Chest->Head lines. The 0.5 / 0.6 factors are a modelling choice, not a measurement -
    # documented in RESEARCH.md rather than presented as anatomically precise.
    "Spine": DerivedJoint("lerp", ("__HIPS__", "__CHEST__"), t=0.5),
    "Neck":  DerivedJoint("lerp", ("__CHEST__", "NOSE"), t=0.6),
}

ALL_POSEPILOT_JOINTS = set(DIRECT_MEDIAPIPE_MAP) | set(DERIVED_MEDIAPIPE_MAP)
assert ALL_POSEPILOT_JOINTS == set(JOINT_NAMES), (
    f"mapping does not cover every joint: missing={set(JOINT_NAMES) - ALL_POSEPILOT_JOINTS}"
)


# ---------------------------------------------------------------------------
# 3. PosePilot skeleton -> Mixamo bone names (Section 8: "support at least one documented rig
#    format, preferably Mixamo")
# ---------------------------------------------------------------------------
# NOTE: Mixamo's own "LeftShoulder"/"RightShoulder" bones are the *clavicles*, one level above
# what PosePilot calls LeftShoulder/RightShoulder (the gleno-humeral joint, i.e. the upper-arm
# start). To avoid silently mis-mapping the clavicle, PosePilot's LeftShoulder/RightShoulder map
# to Mixamo's LeftArm/RightArm (upper arm), and the clavicle bone is left at its rig default/bind
# rotation (untouched) rather than guessed. This is exactly the kind of naming mismatch Section 8
# warns about ("do not assume all Blender rigs use the same naming conventions") - it is
# documented here instead of silently papered over.
MIXAMO_BONE_MAP: dict[str, str] = {
    "Hips": "mixamorig:Hips",
    "Spine": "mixamorig:Spine",
    "Chest": "mixamorig:Spine2",
    "Neck": "mixamorig:Neck",
    "Head": "mixamorig:Head",
    "LeftShoulder": "mixamorig:LeftArm",
    "LeftElbow": "mixamorig:LeftForeArm",
    "LeftWrist": "mixamorig:LeftHand",
    "RightShoulder": "mixamorig:RightArm",
    "RightElbow": "mixamorig:RightForeArm",
    "RightWrist": "mixamorig:RightHand",
    "LeftHip": "mixamorig:LeftUpLeg",
    "LeftKnee": "mixamorig:LeftLeg",
    "LeftAnkle": "mixamorig:LeftFoot",
    "LeftToe": "mixamorig:LeftToeBase",
    "RightHip": "mixamorig:RightUpLeg",
    "RightKnee": "mixamorig:RightLeg",
    "RightAnkle": "mixamorig:RightFoot",
    "RightToe": "mixamorig:RightToeBase",
}
assert set(MIXAMO_BONE_MAP) == set(JOINT_NAMES)


# ---------------------------------------------------------------------------
# 4. Approximate anatomical joint-angle limits (Section 6.C)
# ---------------------------------------------------------------------------
# These are deliberately conservative, commonly-cited ranges-of-motion (degrees), used only to
# *flag* implausible frames, not to hard-clamp motion. They are an approximation for an average
# adult and are intentionally documented as such (Section 6.C: "avoid unnecessary assumptions
# about human anatomy") rather than presented as a clinical reference. Angle = angle between the
# parent-bone vector and the child-bone vector at the joint (180 degrees = fully straight limb).
@dataclass(frozen=True)
class AngleLimit:
    min_deg: float
    max_deg: float


JOINT_ANGLE_LIMITS: dict[str, AngleLimit] = {
    "LeftElbow": AngleLimit(30, 180),     # elbow flexion ~0-150 deg of bend => 180-30=150
    "RightElbow": AngleLimit(30, 180),
    "LeftKnee": AngleLimit(20, 180),      # knee flexion up to ~160 deg of bend
    "RightKnee": AngleLimit(20, 180),
    "LeftShoulder": AngleLimit(0, 180),   # shoulder is the most permissive human joint
    "RightShoulder": AngleLimit(0, 180),
    "LeftHip": AngleLimit(30, 180),
    "RightHip": AngleLimit(30, 180),
    "Neck": AngleLimit(90, 180),
    "Spine": AngleLimit(120, 180),
}
