# Rig support

PosePilot ships one documented bone-mapping table out of the box: **Mixamo** (Section 8's
"support at least one documented rig format initially, preferably Mixamo").

See `core/skeleton.py::MIXAMO_BONE_MAP` (backend) / the duplicated table at the top of
`blender/scripts/retarget_and_export.py` (Blender-side, kept dependency-free from the backend
package on purpose, since Blender's bundled Python usually can't see this project's venv).

## Known naming mismatch: shoulders are clavicles in Mixamo

Mixamo's rig has a `LeftShoulder`/`RightShoulder` bone pair that is the **clavicle**, one level
above what PosePilot calls `LeftShoulder`/`RightShoulder` (the gleno-humeral joint - where the
upper arm actually starts). To avoid silently mis-driving the wrong bone, PosePilot's
`LeftShoulder`/`RightShoulder` map onto Mixamo's `LeftArm`/`RightArm` instead, and the clavicle
bone is left at its rig default rotation (PosePilot does not estimate clavicle motion from
MediaPipe landmarks at all - there isn't a landmark for it). This is documented, not silently
"fixed", because a different rig's clavicle/shoulder naming could differ again.

## Adding another rig

Pass `--bone-map path/to/your_mapping.json` to `retarget_and_export.py` with a JSON object of
`{"PosePilotJointName": "YourArmature'sBoneName", ...}` for the 19 names in
`core/skeleton.py::JOINT_NAMES`. Any entry naming a bone that doesn't actually exist on the
loaded armature is reported and skipped (not silently ignored) when the script runs.

## Rest pose / coordinate differences

Every rig has its own idea of "rest pose" (a Mixamo character is not usually in the same
A-pose/T-pose as another asset store's character), and Blender's own up-axis (+Z) differs from
PosePilot's internal convention (+Y) - see the AXIS NOTE in `retarget_and_export.py` and
RESEARCH.md's "Coordinate conventions" section. Both are real sources of a retarget looking
subtly wrong (e.g. arms not quite hanging naturally) even when every rotation number is
individually correct, and are called out explicitly rather than quietly assumed away.
