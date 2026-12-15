"""Section 8: Blender integration.

====================  IMPORTANT - READ BEFORE RUNNING  ====================
This script was written against the Blender Python API (bpy) from documentation and prior
knowledge, but COULD NOT BE EXECUTED OR TESTED in the sandbox this project was built in: there
is no `blender` binary available there (confirmed: `which blender` found nothing), and no `bpy`
wheel is published for that sandbox's Python/platform combination (confirmed: `pip index
versions bpy` found no matching distribution). Per this project's own Section 16 rule ("do not
claim models are trained/tested when they are not"), that means: everything else in PosePilot
(pose estimation, motion processing, retargeting math, GLB/BVH/NPZ export) was run against a
real video and independently verified in that sandbox; THIS FILE WAS NOT. Treat it as a careful
first draft, not a verified component, until you have run it once in your own Blender and fixed
whatever that run surfaces. The things most likely to need a small fix on a real run: exact
`bpy.ops` argument names (these do change between Blender versions - this targets Blender 4.x),
and the rest-pose axis assumptions noted inline below.
=============================================================================

What this does, end to end:
  1. Opens a user-supplied rigged character file (.glb/.fbx/.blend).
  2. Inspects its armature and prints the bone hierarchy (Section 8.2).
  3. Maps PosePilot joint names onto that armature's bones, either via the built-in Mixamo table
     (core/skeleton.py's MIXAMO_BONE_MAP) or a user-supplied JSON override (Section 8.4 - "do not
     assume all Blender rigs use the same naming conventions").
  4. Reads a PosePilot NPZ export (export/npz_export.py) and applies the solved quaternions as
     bone-space rotations, inserting a keyframe per frame per bone (Section 8.6-8.7).
  5. Creates a named Action so the result is a normal, re-usable animation clip, not loose
     keyframes on the object (Section 8.7).
  6. Exports the result as GLB, and optionally BVH (Section 8.9-8.10).

Usage (from a terminal, with Blender installed):
    blender --background --python retarget_and_export.py -- \\
        --character path/to/character.glb \\
        --motion path/to/jogging_final.npz \\
        --bone-map mixamo \\
        --out path/to/output.glb
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import bpy
    import mathutils
except ImportError:  # running outside Blender (e.g. a lint pass, or this build's sandbox)
    bpy = None
    mathutils = None


# Keep this import-free of the rest of the backend package (Blender's bundled Python usually
# cannot see this project's venv), so the mapping table is duplicated here deliberately rather
# than imported from core/skeleton.py. If you change one, change the other - see RESEARCH.md.
JOINT_NAMES = [
    "Hips", "Spine", "Chest", "Neck", "Head",
    "LeftShoulder", "LeftElbow", "LeftWrist", "RightShoulder", "RightElbow", "RightWrist",
    "LeftHip", "LeftKnee", "LeftAnkle", "LeftToe", "RightHip", "RightKnee", "RightAnkle", "RightToe",
]
MIXAMO_BONE_MAP = {
    "Hips": "mixamorig:Hips", "Spine": "mixamorig:Spine", "Chest": "mixamorig:Spine2",
    "Neck": "mixamorig:Neck", "Head": "mixamorig:Head",
    "LeftShoulder": "mixamorig:LeftArm", "LeftElbow": "mixamorig:LeftForeArm", "LeftWrist": "mixamorig:LeftHand",
    "RightShoulder": "mixamorig:RightArm", "RightElbow": "mixamorig:RightForeArm", "RightWrist": "mixamorig:RightHand",
    "LeftHip": "mixamorig:LeftUpLeg", "LeftKnee": "mixamorig:LeftLeg", "LeftAnkle": "mixamorig:LeftFoot",
    "LeftToe": "mixamorig:LeftToeBase",
    "RightHip": "mixamorig:RightUpLeg", "RightKnee": "mixamorig:RightLeg", "RightAnkle": "mixamorig:RightFoot",
    "RightToe": "mixamorig:RightToeBase",
}


def load_character(path: str):
    """Section 8.1-8.2: load the character and return its armature object."""
    ext = Path(path).suffix.lower()
    if ext == ".glb" or ext == ".gltf":
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".blend":
        with bpy.data.libraries.load(path, link=False) as (data_from, data_to):
            data_to.objects = data_from.objects
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"unsupported character format: {ext}")

    armatures = [o for o in bpy.context.selected_objects if o.type == "ARMATURE"] or \
                [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not armatures:
        raise RuntimeError(f"no armature found in {path} - is this actually a rigged character?")
    return armatures[0]


def inspect_bone_hierarchy(armature) -> dict[str, str | None]:
    """Section 8.2: print + return {bone_name: parent_name}."""
    hierarchy = {}
    print(f"Armature '{armature.name}' has {len(armature.data.bones)} bones:")
    for bone in armature.data.bones:
        parent = bone.parent.name if bone.parent else None
        hierarchy[bone.name] = parent
        print(f"  {bone.name}  (parent: {parent})")
    return hierarchy


def resolve_bone_map(armature, bone_map_arg: str) -> dict[str, str]:
    """Section 8.3-8.4: resolve PosePilot joint -> this armature's actual bone name. `mixamo`
    uses the built-in table as-is; a path to a JSON file lets the user override individual
    entries for a rig that uses different names (checked against the armature's real bones
    rather than assumed, so a typo in a mapping fails loudly instead of silently animating
    nothing)."""
    if bone_map_arg == "mixamo":
        candidate = dict(MIXAMO_BONE_MAP)
    else:
        candidate = json.loads(Path(bone_map_arg).read_text())

    real_bone_names = {b.name for b in armature.data.bones}
    missing = {pp: bone for pp, bone in candidate.items() if bone not in real_bone_names}
    if missing:
        print("WARNING: these mapped bones do not exist on this armature and will be skipped:")
        for pp, bone in missing.items():
            print(f"    {pp} -> {bone}  (not found)")
        candidate = {pp: bone for pp, bone in candidate.items() if bone not in missing}
    return candidate


def apply_motion(armature, npz_path: str, bone_map: dict[str, str], fps: float, action_name: str):
    """Section 8.6-8.7: read PosePilot's NPZ export, apply quaternions as pose-bone rotations,
    keyframe every frame, and collect everything into one named Action.

    AXIS NOTE (the part most likely to need a fix on a real run, flagged per the file header):
    PosePilot's own export uses a +Y-up, +X-character's-own-left convention (see
    retargeting/retarget.py). Blender's default is +Z-up. The glTF import above already rotates
    incoming geometry +90 degrees about X to compensate for this for POSITION data, by Blender's
    own glTF importer convention - but pose-bone LOCAL rotations are not automatically
    compensated the same way, because a bone's local axes depend on how the rigger oriented that
    specific bone, which this script cannot know in general. `_AXIS_CORRECTION` below is a
    single, global best-effort quaternion for a "standard" Mixamo-style rig bind pose; for any
    other rig, or if the retargeted motion looks subtly wrong (e.g. elbows bending backwards),
    this is the first thing to re-derive by comparing one known pose (e.g. T-pose) rather than
    re-guessing blindly.
    """
    data = np.load(npz_path)
    rotations = data["rotations"]          # (T, J, 4) w,x,y,z
    valid_mask = data["valid_mask"]
    npz_joint_names = [str(j) for j in data["joint_names"]]
    joint_index = {j: i for i, j in enumerate(npz_joint_names)}

    _AXIS_CORRECTION = mathutils.Quaternion((0.7071068, 0.7071068, 0.0, 0.0))  # +90 deg about X

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    action = bpy.data.actions.new(name=action_name)
    armature.animation_data_create()
    armature.animation_data.action = action

    valid_frames = np.flatnonzero(valid_mask)
    for pp_joint, bone_name in bone_map.items():
        if pp_joint not in joint_index:
            continue
        pose_bone = armature.pose.bones.get(bone_name)
        if pose_bone is None:
            continue
        pose_bone.rotation_mode = "QUATERNION"
        j_idx = joint_index[pp_joint]
        for frame_i, t in enumerate(valid_frames):
            q = rotations[t, j_idx]
            blender_q = mathutils.Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            blender_q = _AXIS_CORRECTION @ blender_q
            pose_bone.rotation_quaternion = blender_q
            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame_i + 1)

    bpy.context.scene.render.fps = int(round(fps))
    bpy.context.scene.frame_end = len(valid_frames)
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"created action '{action_name}' with {len(valid_frames)} keyframed frames "
          f"on {len(bone_map)} mapped bones")


def export_result(armature, out_path: str):
    """Section 8.9-8.10: export GLB (always) and BVH (if the path ends .bvh)."""
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature

    ext = Path(out_path).suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.export_scene.gltf(filepath=out_path, use_selection=True, export_animations=True)
    elif ext == ".bvh":
        bpy.ops.export_anim.bvh(filepath=out_path, root_transform_only=True)
    else:
        raise ValueError(f"unsupported export format: {ext}")
    print(f"exported {out_path}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", required=True)
    parser.add_argument("--motion", required=True, help="PosePilot .npz export")
    parser.add_argument("--bone-map", default="mixamo", help="'mixamo' or a path to a JSON override")
    parser.add_argument("--out", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args(argv)

    if bpy is None:
        print("ERROR: this script must be run inside Blender (bpy not importable).")
        print("Example: blender --background --python retarget_and_export.py -- --character ... --motion ... --out ...")
        sys.exit(1)

    armature = load_character(args.character)
    inspect_bone_hierarchy(armature)
    bone_map = resolve_bone_map(armature, args.bone_map)
    apply_motion(armature, args.motion, bone_map, args.fps, action_name="PosePilotMotion")
    export_result(armature, args.out)


if __name__ == "__main__":
    main()
