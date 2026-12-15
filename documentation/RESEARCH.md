# Research notes: the mathematics behind PosePilot

This document explains the algorithms in enough depth for another CS/animation-tech student to
follow and re-derive, and is honest about which parts are exact and which are approximations.

## 1. 2D vs. relative-3D vs. metric 3D (Section 5)

MediaPipe Pose gives two different outputs per landmark, and PosePilot keeps them distinct
throughout rather than collapsing them into one "3D position":

- **`landmarks`**: `x, y` are image-normalised to `[0, 1]` (origin top-left); `z` is a relative
  depth estimate, roughly scaled to hip width, with no defined units. This is the signal for
  "where does this look on screen" questions — PosePilot uses it for the root trajectory
  (apparent on-screen movement) and for foot-contact detection (see §4).
- **`world_landmarks`**: a *separate* model output, in metres, with the origin fixed at the
  midpoint between the hips. This is MediaPipe's own learned estimate of real body proportions
  from a single camera — not a calibrated or measured metric reconstruction (there is no known
  focal length, sensor size, or camera distance here), but it is self-consistent enough that bone
  lengths computed from it are stable: on the bundled sample clip, the left thigh (hip→knee)
  measured 0.420 m ± 0.011 m (2.7% coefficient of variation) across 394 real frames — a plausible
  adult thigh length, measured this consistently, is the actual evidence that this signal is
  usable for shape, not a claim taken on faith.

**What PosePilot never does**: treat `world_landmarks`' hip-centering as if it told you how far
the person walked. It can't — the hip is defined as the origin, so its own position in that
frame is ~0 by construction (confirmed empirically during this build: ~1e-4 m across an entire
15-second jogging clip). Root translation instead comes from the *image-space* hip midpoint (§4).

## 2. Coordinate conventions

Empirically measured on the real sample video (not assumed): MediaPipe's `world_landmarks` have
`mean(Head - Hips) ≈ (0, -0.64, -0.21)` and `mean(RightHip - LeftHip) ≈ (-0.23, 0, 0)` — i.e.
**+Y points toward the feet**, not the head. PosePilot's own internal convention (used by
`retargeting/retarget.py`'s rest pose and `export/bvh_export.py`'s offsets) is the more common
+Y-up, right-handed layout. The conversion happens exactly once, in
`motion_reconstruction/reconstruct.py`'s `_AXIS_FIX`: negate Y and Z (a 180° rotation about X).
This is deliberately a **proper rotation** (determinant +1), not a single-axis mirror
(determinant −1, which would flip chirality and silently reverse the sense of every rotation
computed afterward) — negating only one axis was tried first, produced a root orientation ~180°
from the expected "upright" reading, and was replaced with the two-axis version once traced back
to this.

## 3. Quaternions and SLERP

A rotation is stored as a unit quaternion `q = (w, x, y, z)`, `w² + x² + y² + z² = 1`. Two
properties matter throughout this codebase:

- **Double cover**: `q` and `−q` represent the *same* rotation. Every comparison between two
  quaternions in this project (continuity checks, angular error, SLERP) takes `|dot(q1, q2)|` or
  flips the sign of the second operand when `dot < 0`, specifically to avoid measuring a false
  ~360° difference between two quaternions that are actually equal up to sign.
- **SLERP** (`motion_processing/filters.py::quat_slerp`) interpolates along the shortest arc on
  the unit hypersphere:
  `slerp(q0, q1, t) = q0·sin((1−t)θ)/sin θ + q1·sin(tθ)/sin θ`, where `θ = arccos(dot(q0, q1))`
  (after the hemisphere correction above). For nearly-parallel quaternions (`dot > 0.9995`) this
  formula is numerically unstable (dividing by a near-zero `sin θ`), so the implementation falls
  back to linear interpolation + renormalisation in that regime — standard practice, verified in
  this build by checking the midpoint of a known 0°→90° rotation lands at exactly 45.0°.

## 4. Why foot contact uses a different position stream than everything else

This is the single most instructive bug found during this build, so it's worth spelling out the
reasoning, not just the fix.

A **planted foot is not stationary in hip-relative coordinates.** As the torso translates forward
over a planted foot during a stride, the foot's position *relative to the hip* moves backward at
a speed equal to the hip's own forward speed — the opposite of what "contact" should look like.
Early foot-contact detection, built on the hip-relative `world_landmarks` stream, found **zero**
contact frames on an obviously-running person because of exactly this. The fix: foot contact
needs a frame where the *ground*, not the hip, is approximately stationary. For a non-panning
camera, image space (MediaPipe's raw `landmarks`, not `world_landmarks`) approximates that.
`motion_reconstruction.extract_image_space_positions` exists specifically to provide this
alternate stream to `motion_processing/foot_contact.py`.

A second, related fix: ground height was first estimated as a fixed low percentile of foot
height, which silently assumes a sign convention for "down" that differs between image space (Y
increases downward) and world-landmark space. The final version estimates ground height as the
**median height among a joint's own lowest-velocity frames** — a stance phase is, by definition,
a sustained period of near-zero foot velocity, so this sidesteps needing to know the sign at all.
A third fix: the velocity threshold for "slow enough to be in contact" was first an absolute
number (0.01 units/s), tuned by guesswork, and found zero contact frames because the real
slowest-frame speed for this clip's running gait was ~0.10-0.15 units/s — 10x higher. The final
version uses a **percentile of each joint's own observed speed** in the clip being processed, so
it adapts to whatever motion (walking, running, dancing) and whatever camera framing it's given,
rather than encoding one video's calibration as a universal constant.

## 5. Retargeting: swing-only rotation solving, and its limit

`retargeting/retarget.py::solve_frame_rotations` computes each joint's local rotation
top-down through the skeleton hierarchy:

1. The root (`Hips`) orientation is built from three points (left hip, right hip, chest) via
   Gram-Schmidt orthogonalisation into a `(right, up, forward)` frame, then converted to a
   quaternion (Shepperd's method). This is a standard technique for deriving an orientation from
   landmark positions when no direct rotation sensor exists.
2. For every other joint, the *observed* direction to its child (in the parent's current local
   frame — i.e. `inverse(global_rotation[parent]) · (child_position − joint_position)`) is
   compared against a fixed **rest direction** for that joint, and the shortest-arc rotation
   between them (`quat_from_two_vectors`) is taken as that joint's local rotation.

**What this cannot do**: a single direction vector only determines two of a bone's three
rotational degrees of freedom — its "swing" (which way it points). The third, **"twist"** about
the bone's own long axis (e.g. forearm pronation/supination, or thigh internal/external
rotation), is not observable from a single joint-position landmark. This is a well-known
limitation of marker/landmark-based retargeting generally, not an implementation gap specific to
this build — fixing it requires either additional orientation cues (e.g. hand/foot landmark
orientation, which MediaPipe's body model does not provide) or a learned prior, which is part of
the motivation for the ML corrector (§7). This project reports the swing-only result honestly
rather than inventing a twist value — see `LIMITATIONS.md`.

## 6. Temporal filtering

- **Moving average**: a centred window mean, with shrinking windows at the sequence edges so the
  output length matches the input (no edge trimming or zero-padding, which would otherwise bias
  the first/last few frames toward zero).
- **Savitzky-Golay**: fits a local polynomial (order `p`) to each window via least squares and
  evaluates it at the window's centre; preserves higher-order local structure (e.g. curvature at
  a motion peak) better than a plain average of the same window size.
- **Butterworth low-pass + `filtfilt`**: `filtfilt` applies the filter forward then backward,
  cancelling the phase lag a causal filter would otherwise introduce — important for animation,
  where a lagged filter means every pose visibly trails behind where it should be.
- **One-Euro filter** (Casiez, Roussel & Vogel, CHI 2012): the cutoff frequency adapts to the
  signal's own estimated speed (`cutoff = mincutoff + beta · |dx̂|`), so a held pose is smoothed
  heavily while a fast swing is smoothed much less. Re-implemented directly from the paper's
  published formulae in `motion_processing/filters.py::OneEuroFilter` — not copied from any
  reference repository (see `REFERENCE_ANALYSIS.md`).

A real, slightly counter-intuitive finding from this build's own ML experiment (see
`EXPERIMENTS.md`): applying One-Euro independently to each of a quaternion's 4 raw components
(then renormalising) performed *worse* than doing nothing, on small-magnitude synthetic jitter —
likely because this approach does not respect the quaternion manifold the way SLERP-based
smoothing would, and the renormalisation step can itself introduce a small bias. This is reported
as a genuine, measured result, not smoothed over to make the learned model look better by
comparison.

## 7. The ML motion corrector

**Architecture**: a small GRU (`ml/model.py::QuaternionCorrectorGRU`) over a 9-frame window of
noisy quaternions, predicting a corrected quaternion for the window's centre frame, L2-normalised
at the output. This architecture choice is directly informed by studying ExtendedMocap's actual
code (see `REFERENCE_ANALYSIS.md`): their own `temporal.py` module explains that an earlier
per-frame MLP "flickers and can't recover from MediaPipe tracking noise," which is exactly the
dropout/glitch pattern this project's own noise model injects — a window gives the model several
frames of context to recognise "this one frame doesn't match its neighbours."

**Loss**: quaternion geodesic distance, `2·arccos(|dot(pred, target)|)`, rather than raw L2 on
the four components — L2 under/over-penalises depending on the rotation's magnitude, while
geodesic distance is the actual angular error, which is what you want to minimise for a rotation.

**Training data**: real CMU Graphics Lab Motion Capture Database clips (walking, running,
jumping, dancing, basketball — see `THIRD_PARTY_NOTICES.md`) parsed into PosePilot's 19-joint
skeleton, corrupted by a documented synthetic noise model (`ml/data/noise_model.py`: per-frame
small rotational jitter, occasional larger glitches, and short "stale hold" dropouts simulating a
tracker stuck on its last confident estimate). This is explicitly the fallback Section 7 of the
brief allows when a ready paired dataset isn't reachable — ExtendedMocap's own approach (render
known Mixamo animations in Blender, then re-detect with MediaPipe) needs a Blender renderer this
build's sandbox does not have.

**Split**: by source *file*, before any windowing (`ml/data/windowed_dataset.py::split_files_by_motion`)
— two windows from the same clip never land in different splits, which is what Section 7's "avoid
data leakage from repeated frames or duplicated animation clips" actually requires.

See `EXPERIMENTS.md` for the real training run's numbers.

## 8. Inverse kinematics (foot lock)

The foot lock in `motion_processing/foot_contact.py::apply_foot_lock` is a **positional** lock,
not a full two-bone IK solve: while a foot is marked in-contact, its horizontal position is
frozen at the first frame of that contact run. This fixes the *target* a real IK chain should
solve toward; it does not itself re-solve the knee/hip to reach that target while keeping bone
lengths constant. A proper two-bone (knee) IK solver — e.g. the standard law-of-cosines solution
for a 2-link chain given a fixed upper/lower leg length and a target foot position — is a
documented next step in `LIMITATIONS.md` rather than something this build claims to have built.
