# Limitations

Read this before you rely on anything PosePilot produces. Organised by severity: things that
affect every result, then things that affect specific components.

## Affects everything

**This is monocular, uncalibrated video.** There is no camera calibration, no depth sensor, and
no multi-camera triangulation anywhere in this pipeline. Every "3D" position in this project is
either (a) MediaPipe's own single-camera, model-estimated proportions (`world_landmarks` — see
`RESEARCH.md` §1), or (b) apparent on-screen movement with no metric scale at all. Nothing here
should be read as a measured, real-world 3D reconstruction. This is stated plainly rather than
glossed over because it's the single most important thing to understand about what kind of
"3D" this system produces.

**Single person, front-facing-ish camera, no heavy occlusion.** MediaPipe Pose is built for one
visible person. Multiple people, a person mostly out of frame, a strongly oblique camera angle,
or heavy occlusion (furniture, other people, loose clothing) will degrade or break detection, and
nothing in this pipeline compensates for that.

**No metric root/world motion.** Section 6.E explicitly asks not to invent this, and this project
doesn't — root translation is derived from apparent on-screen (image-space) movement only, in
arbitrary normalised units, never converted to metres. See `RESEARCH.md` §1-2.

## Retargeting

**Swing only, no twist.** A bone's rotation about its own long axis (forearm pronation, thigh
internal/external rotation) cannot be recovered from a single joint-position landmark — see
`RESEARCH.md` §5. This is a fundamental limitation of marker-based retargeting from sparse
position data, not something a better implementation would fix without additional input (hand/
foot orientation landmarks, or a learned prior).

**Approximate rest pose and proportions.** `retargeting/retarget.py`'s `REST_DIRECTION` and
`export/bvh_export.py`'s `REST_OFFSET_CM` are a generic adult rest pose, not derived from the
specific person in the video (there's no reliable way to recover true limb lengths without
camera calibration). The retargeted motion's *shape* (how joints move relative to each other) is
real; the exported character's *proportions* are a generic approximation.

**Mixamo clavicle/shoulder naming mismatch, handled by omission.** Mixamo's rig has a separate
clavicle bone that PosePilot does not estimate (there is no MediaPipe landmark for it) — see
`blender/rigs/README.md`. The clavicle is left at its rig default rather than guessed.

## Foot contact / IK

**Positional lock, not full IK.** `apply_foot_lock` freezes a foot's horizontal position during
a detected contact run; it does not re-solve the knee/hip chain to keep bone lengths constant
while reaching that locked target. A proper two-bone IK solve is a natural next step (see
`RESEARCH.md` §8) and is not implemented here.

**Contact detection is heuristic and clip-dependent.** The adaptive percentile-based thresholds
(see `RESEARCH.md` §4) were tuned against one real clip (a person running). They are far more
robust than the fixed-constant version that preceded them, but a very different motion (e.g.
someone mostly seated, or doing a handstand) has not been tested and may need different
`ProcessingSettings` defaults.

**Static camera assumed.** Foot-contact detection's "ground-anchored" image-space signal only
approximates the ground when the camera itself isn't moving. A panning/handheld camera would be
indistinguishable from the subject moving, and foot contact would likely mis-detect.

## Joint constraints

**Approximate, not clinical, angle limits.** `core/skeleton.py::JOINT_ANGLE_LIMITS` are commonly
cited adult ranges-of-motion, deliberately conservative, and used only to *flag* implausible
frames, not auto-correct them. They are not a substitute for a biomechanics reference and
shouldn't be treated as one.

## Machine learning (Section 7)

**Small dataset.** 19 real CMU mocap clips (a deliberately size-conscious subset — see
`THIRD_PARTY_NOTICES.md` — of a much larger database) were used, split into 11/4/4 by file. This
is small by deep-learning standards; the real test-set improvement reported in `EXPERIMENTS.md`
is genuine but was measured on only 4 held-out files.

**Synthetic noise, not measured MediaPipe error.** `ml/data/noise_model.py`'s jitter/glitch/
dropout parameters are a documented model of what monocular pose-tracking noise plausibly looks
like, not a statistical fit to MediaPipe's actual error distribution (which would require a real
paired dataset — see `REFERENCE_ANALYSIS.md` for why ExtendedMocap's own Blender-rendered
approach to this could not be reproduced in this build's sandbox). The trained model's real
numbers (`EXPERIMENTS.md` §5) are evidence it can learn to undo *this specific noise model*
better than a simple filter can; they are not evidence of how well it corrects *real* MediaPipe
tracking errors on footage the noise model wasn't fit to.

**CPU-only, short training.** 20 epochs, 80,000 of ~287,000 available training windows, a 4,836-
parameter model, 115 seconds total wall-clock time. On a GPU with the full dataset and more
epochs, this would very likely do better still — a direct, actionable next step (`README.md`'s
quick-start section covers how to retrain).

**One shared model across all 18 non-root joints**, not per-joint/per-segment models as
ExtendedMocap's own approach uses. This is a scope simplification for the amount of data
available in this build, documented in `RESEARCH.md` §7, not a claim that it's the better design
choice at scale.

## Blender integration

**Not executed.** No `blender` binary and no `bpy` wheel were available in this build's sandbox
(both were checked for, not assumed absent — see `blender/scripts/retarget_and_export.py`'s
header for the exact commands that failed). The script was written carefully against the Blender
Python API from documentation and prior knowledge, but has not been run. Treat it as a first
draft that needs one real test pass in an actual Blender install, not a verified component —
exactly the same standard this project holds everything else to, which is why this section exists
instead of staying silent about it.

## Frontend

**Builds, but not click-tested in a browser.** `npm run build` succeeds with no TypeScript or
bundler errors, and the API integration logic was written against the real, tested backend
contract (`core/models.py`) — but there is no display in this build's sandbox, so no human or
automated browser test actually clicked through the UI. The 3D viewport's rendering correctness
rests on Three.js/React Three Fiber being used as documented, not on a visual check performed
during this build.

## General

**Single sample video.** Most of the "real, tested" claims in this project were verified against
one real video (a jogging clip) plus one additional untested sample (`sample_dance.mp4`, bundled
but not run through the full pipeline during this build) and 19 real mocap clips for the ML
component. This is enough to find and fix several real bugs (documented in `EXPERIMENTS.md`) and
demonstrate the pipeline genuinely works end-to-end, but it is not the same as validation across
a representative range of body types, motions, clothing, lighting, and camera setups.

**Sandbox constraints shaped several decisions.** No GPU, 1 CPU core, ~3.7 GB RAM, ~10 GB disk,
and network access limited to a short allow-list of package registries (no access to, for
example, Hugging Face, Google's model storage, or arbitrary websites) all directly shaped what
could be built and verified here (see `README.md`'s "Hardware this was built against" and
`REFERENCE_ANALYSIS.md` for specific instances). None of these are fundamental limits of the
PosePilot design — a GPU workstation removes most of them — but they are the reason, for
example, the ML model is small and CPU-trained rather than large and GPU-trained.
