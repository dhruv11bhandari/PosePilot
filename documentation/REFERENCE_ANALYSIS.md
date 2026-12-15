# Reference Repository Analysis

**Method note (read this first):** Every repository below was actually cloned (`git clone --depth 1`)
into the build sandbox and inspected directly — folder structure, source files, licenses, and in
several cases specific implementation files — not just the README. Where a claim below is about
something I did *not* get to read in depth, that is stated explicitly rather than implied. The
GitHub REST API (`api.github.com`) rate-limited after the first call on this sandbox's shared IP,
so repo metadata (stars, size, last push) comes from `git log` and `du` on the actual clones, not
from the API, for repos 2–8.

All 8 repositories exist, are active (most recent commits in Oct–Dec 2026), and are real,
non-trivial codebases — not placeholders.

| # | Repo | License | Size (cloned) | Last commit | Verified by |
|---|------|---------|---------------|-------------|-------------|
| A | vid2anim | MIT | 117 MB | 2026-10-19 | cloned, README + tree + samples read |
| B | Mimic | MIT | 171 MB | 2026-09-23 | cloned, README + tree + samples read |
| C | ExtendedMocap | MIT | 2.1 MB | 2026-09-02 | cloned, `models.py`/`temporal.py`/`training.py` read in full |
| D | FreeClipMoCap | **GPLv3** | 1.6 MB | 2026-11-04 | cloned, tree + doc structure read |
| E | KineTrace | Apache-2.0 | 5.7 MB | 2026-09-19 | cloned, backend file list read |
| F | BlendCap | **GPLv3** | 68 MB | 2026-12-05 | cloned, tree read (then removed to save disk) |
| G | Kinesia | **CC0 1.0** | 59 MB | 2026-12-12 | cloned, tree read (then removed to save disk) |
| H | Video-to-3D-Animation | Apache-2.0 | 7.8 MB | 2026-08-28 | cloned, tree read (then removed to save disk) |

**Licensing consequence for PosePilot (MIT):** code from the two GPLv3 repos (D, F) cannot be
copied into an MIT-licensed project without relicensing the whole project GPL — so for those two,
PosePilot only reuses *ideas/architecture* (not copyrightable) with attribution below, never
literal code. The CC0 repo (G) is effectively public domain and the Apache-2.0/MIT repos (A, B, C,
E, H) are permissive and compatible, but out of caution PosePilot still treats all of them as
"read for ideas, write our own implementation" — no code was copy-pasted from any of the eight.

---

## A. vid2anim (MIT)

**What it actually is:** a CLI + local web server (Node launcher around a Python core) that
retargets monocular video onto Mixamo/VRM/Rigify/UE5 rigs, CPU-first, with a Blender add-on.
`vid2anim/pipeline.py` and `vid2anim/core/` hold the capture→retarget chain;
`vid2anim/server.py` backs the web studio; `plugins/blender/` is the Blender integration.

**Strongest idea taken:** the project ships its own **sample videos and sample `.glb` characters**
(`samples/videos/dance_urban.mp4`, `samples/models/ybot.glb`) specifically so the pipeline can be
smoke-tested without the user's own footage. PosePilot copies this practice directly — one of
those sample clips (credited in `THIRD_PARTY_NOTICES.md`) is the real video used to validate the
CV pipeline in `EXPERIMENTS.md`, because this sandbox has no camera and no uploaded video.

**Limitation:** the full CPU-vs-GPU engine-switching (MediaPipe vs. DWPose) and the Node-based
server/launcher are beyond what's reproducible in a GPU-less, Blender-less sandbox in one sitting;
PosePilot implements the MediaPipe path only (see `LIMITATIONS.md`).

## B. Mimic (MIT)

**What it actually is:** a Docker-packaged pipeline (`mimic/pipeline.py`, `mimic/extraction/`,
`mimic/export/`) with a documented C4 architecture (`figs/c4-*.svg`) and an explicit
`interfaces/api` vs `interfaces/cli` split.

**Strongest idea taken:** `examples/render_comparisons.py` renders a side-by-side before/after GLB
comparison by **evaluating the exported animation tracks and skin weights directly**, rather than
trusting a separate renderer — i.e. the validation of an export is "does the GLB's own animation
+ skinning reproduce the intended pose," not just "did the file write without an exception."
PosePilot's export tests (`tests/test_export.py`) follow the same principle: they re-parse the
written GLB/BVH and check the actual joint transforms, not just file existence.

**Also taken:** the real `Jogging.mp4` sample clip (MIT-licensed project, stated royalty-free
source) is the primary video used for this build's real end-to-end run.

## C. ExtendedMocap (MIT) — read in the most depth, as instructed

This is the one repository whose actual training code materially changed a decision in PosePilot.

- `src/extended_mocap/models.py` defines a plain per-frame `NeuralNetwork` (Linear→BatchNorm→
  LeakyReLU→Dropout ×4, mapping a MediaPipe feature vector straight to quaternions). The module
  docstring and `temporal.py`'s docstring both say, in the authors' own words, that this per-frame
  model **"flickers and can't recover from MediaPipe tracking noise"** — which is exactly the
  failure mode Section 6/7 of the brief is worried about.
- Because of that, their actual shipped model (`temporal.py::TemporalModel`) is a **windowed GRU**
  (`nn.GRU` over `2×window+1` frames → small MLP head on the final hidden state), trained
  per body segment (`SEGMENTS = ["body", "left_hand", "right_hand"]`).
- `training.py`/`evaluation.py` split train/test **by motion**, not by animation clip or frame, so
  that repeated takes of the same motion never straddle the split — `training.py` explicitly
  imports `split_motions` for this.
- Their training data itself is generated by **rendering known Mixamo `.blend` animations in
  Blender and re-running MediaPipe on the render**, giving paired (noisy-detector-output, known-
  clean-quaternion) data without needing real mocap-to-video pairs. The processed CSVs are
  published to Hugging Face (`scripts/upload_to_hf.py`), which is outside this sandbox's allowed
  network domains, so that exact dataset could not be pulled here (see `LIMITATIONS.md`).

**Decision this produced for PosePilot:** build a **windowed GRU** quaternion corrector (matching
ExtendedMocap's own documented reason for abandoning a per-frame MLP), but since this sandbox has
no Blender to render paired data, generate the (noisy, clean) training pairs by taking real CMU
mocap BVH clips as the clean target and applying a documented, reproducible *synthetic* noise/
dropout model as the corruption — the fallback explicitly sanctioned by Section 7 of the brief
when a ready-made paired dataset isn't reachable. This is an original implementation, not copied
code; only the *architecture class* (windowed GRU, split-by-motion) is adopted, for the specific,
citable reason above.

## D. FreeClipMoCap (GPLv3 — concepts only, no code reuse)

Blender add-on with a clean `capture / solver / animation` separation and its own
`solver/one_euro_filter.py` and `solver/grounding.py`. Confirms One-Euro filtering and a dedicated
grounding/contact module are the standard shape for this kind of pipeline — PosePilot implements
its own One-Euro filter and foot-contact module from the published Casiez et al. (2012) algorithm
and its own grounding heuristic, not from FreeClipMoCap's GPL source.

## E. KineTrace (Apache-2.0)

Local-first FastAPI + React app. `backend/src/kinetrace/` cleanly separates `engines.py` (pose
backends), `kinematics.py`, `bvh.py` (export), `jobs.py` (background processing) and `api.py` (the
HTTP surface) — this module boundary is the direct model for PosePilot's own
`backend/{pose_estimation, motion_processing, export, api}` split and its `jobs.py`-style
background job runner.

## F. BlendCap (GPLv3 — concepts only, no code reuse)

Full body/hand/face Blender add-on (`operators_retarget.py`, `operators_ik.py`,
`operators_rest_pose.py`, `rig_conflicts.py`). Its existence as a *separate rest-pose detection
step before retargeting* (`operators_rest_pose.py`) directly informed PosePilot documenting that
different source rigs have different rest poses and that retargeting must account for this
(Section 8 of the brief) — implemented independently in `backend/retargeting/`.

## G. Kinesia (CC0 1.0 — public domain, read for ideas)

Multi-person 3D reconstruction project with `scene/footlock.py` and `scene/ground.py` as separate
modules, and a `scripts/benchmark_*.py` family benchmarking against named public datasets
(3DPW, BEDLAM, MuPoTS, Panoptic, etc.) — confirming that this field's norm is to benchmark against
*named, citable* datasets/metrics rather than an invented score, which is exactly what
Section 6-F of the brief asks for ("do not invent arbitrary percentages").

## H. Video-to-3D-Animation (Apache-2.0)

The most research-heavy reference (GVHMR/SAM/SMPL-X/depth-based pipeline, `pipeline/stages`,
`pipeline/bpy/`, a real `tests/` directory including `test_bvh_export.py` and `test_blender.py`).
Confirms that **BVH/GLB export correctness is normally unit-tested by re-reading the exported
file**, the same principle taken from Mimic above. The SMPL-X/GVHMR/depth stack itself needs
multi-GB checkpoints and a GPU and is out of scope for this sandbox; PosePilot documents this
gap rather than pretending to reproduce it.

---

## Repository → PosePilot module mapping actually used

| PosePilot module | Primary repos consulted | What was taken |
|---|---|---|
| `pose_estimation/` | vid2anim, Mimic | MediaPipe-first, CPU-default design |
| `motion_processing/filters.py` | FreeClipMoCap | One-Euro filter as a named, standard baseline |
| `motion_processing/foot_contact.py` | Kinesia, FreeClipMoCap | separate grounding/footlock module |
| `retargeting/` | vid2anim, BlendCap | rest-pose handling as its own step |
| `ml/` | ExtendedMocap | windowed-GRU architecture, split-by-motion evaluation |
| `export/` | Mimic, Video-to-3D-Animation | validate exports by re-parsing them, not just writing them |
| `api/` | KineTrace | FastAPI module boundaries, background job pattern |

## What PosePilot deliberately did **not** attempt from these repos

- vid2anim's DWPose engine and Node-based web server — MediaPipe-only here (no GPU model zoo
  access, and the brief asks to start with MediaPipe/OpenCV/NumPy/SciPy anyway).
- ExtendedMocap's Blender-rendered paired dataset and its Hugging Face-hosted CSVs — no Blender
  renderer and no Hugging Face access in this sandbox; replaced with a documented synthetic-noise
  pipeline over real CMU mocap (see `RESEARCH.md` §7 and `LIMITATIONS.md`).
- Video-to-3D-Animation's GVHMR/SMPL-X/SAM stack — needs multi-GB checkpoints and GPU; out of
  scope, documented as a future-work path in `LIMITATIONS.md`.
- Any GPLv3 source from FreeClipMoCap or BlendCap — read for architecture only, per the licensing
  note above.
