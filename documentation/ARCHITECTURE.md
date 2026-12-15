# Architecture

## Pipeline (Section 4 of the brief)

```
VIDEO FILE
    │
    ▼
ingestion/video_loader.py            OpenCV: validate, extract real metadata, iterate frames
    │                                 preserving source timestamps (no resampling)
    ▼
pose_estimation/mediapipe_estimator.py   MediaPipe Pose (legacy `solutions` API — see RESEARCH.md
    │                                     for why). Produces, per frame: 33 image-space landmarks
    │                                     (x,y,z,visibility,presence) AND 33 "world landmarks"
    │                                     (hip-centred, model-estimated metres). Both kept, both
    │                                     labelled — never conflated (Section 5).
    ▼
motion_reconstruction/reconstruct.py     Maps MediaPipe's 33 landmarks onto PosePilot's 19-joint
    │                                     skeleton (core/skeleton.py). Produces THREE distinct
    │                                     position streams, each for a different consumer:
    │                                       1. hip-relative "local" positions (from world
    │                                          landmarks, axis-corrected) → motion_processing,
    │                                          retargeting, diagnostics
    │                                       2. image-space root trajectory (apparent on-screen
    │                                          movement, non-metric) → root motion / GLB-BVH root
    │                                       3. image-space foot-joint positions (ground-anchored,
    │                                          for a static camera) → foot_contact.py specifically
    │                                     This three-way split exists because treating all of
    │                                     these as one stream is a real bug this build hit and
    │                                     fixed twice (see RESEARCH.md / EXPERIMENTS.md).
    ▼
motion_processing/                       filters.py, interpolation.py, constraints.py,
    │                                     foot_contact.py, diagnostics.py — Section 6, see below
    ▼
retargeting/retarget.py                  Positions → per-joint local quaternions, top-down
    │                                     through the skeleton hierarchy (swing-only; see
    │                                     RESEARCH.md "swing-twist ambiguity")
    ▼
export/                                  glb_export.py (real rigid-skinned GLB), bvh_export.py,
    │                                     npz_export.py, report_export.py
    ▼
ANIMATED GLB / BVH / NPZ / motion report
```

`core/pipeline.py::run_pipeline()` is the one place all of this is wired together — see its
module docstring for why it's kept deliberately small: it is the only file that decides which
position stream feeds which consumer, and getting that wiring wrong is exactly where this
build's real debugging happened.

## Why a 19-joint "common internal skeleton" (Section 4's requirement)

`core/skeleton.py` defines PosePilot's own joint set, independent of MediaPipe's 33-point
topology. Every module below `motion_reconstruction/` only ever sees this 19-joint
representation. The mapping from MediaPipe's landmarks into it lives in exactly one place
(`core/skeleton.py`'s `DIRECT_MEDIAPIPE_MAP` / `DERIVED_MEDIAPIPE_MAP`), so a future pose engine
(DWPose, GVHMR — Section 5) only needs its own mapping function into the same 19 joints; nothing
in `motion_processing/`, `retargeting/`, or `export/` would need to change.

## Package layout

```
backend/
  core/            skeleton.py (shared joint topology), models.py (Pydantic schemas - the
                   module/API contracts), config.py, logging_config.py, pipeline.py (orchestrator)
  ingestion/       video_loader.py
  pose_estimation/ mediapipe_estimator.py
  motion_reconstruction/  reconstruct.py
  motion_processing/      filters.py, interpolation.py, constraints.py, foot_contact.py,
                           diagnostics.py
  retargeting/     retarget.py (swing-rotation solver), skeleton mapping lives in core/skeleton.py
  export/          glb_export.py, bvh_export.py, npz_export.py, report_export.py
  ml/              data/ (bvh_to_posepilot.py, noise_model.py, windowed_dataset.py),
                   model.py, train.py
  api/             main.py, jobs.py (background job runner), routes/jobs_routes.py

frontend/src/
  components/      VideoUpload, PoseOverlay2D, ProcessingPanel, ExportPanel
  viewport/        Viewport3D.tsx (Three.js / React Three Fiber)
  timeline/        Timeline.tsx (scrubber + playback)
  diagnostics/     DiagnosticsPanel.tsx (metrics + inline SVG sparkline)
  services/        api.ts (backend client), types.ts (mirrors backend/core/models.py by hand,
                   since the frontend can't import the Python package)

blender/
  scripts/retarget_and_export.py   see its own header before running - not executed in this build
  rigs/README.md                   Mixamo bone mapping + known naming mismatches

tests/             pytest suite, 46 tests - see EXPERIMENTS.md for the real run output
```

## API surface (Section 10)

- `POST /api/videos` — upload, validated immediately (real `cv2.VideoCapture` open + frame read,
  not just an extension check)
- `POST /api/jobs?video_path=...` — starts the pipeline as a FastAPI `BackgroundTasks` job (no
  Celery/Redis — Section 10 explicitly asks to avoid unnecessary infrastructure, and this
  project's real usage pattern is one person processing one video at a time, locally)
- `GET /api/jobs/{id}` — real progress, updated as the pipeline actually reaches each stage (not
  a simulated progress bar — Section 16 explicitly forbids that)
- `GET /api/jobs/{id}/motion` — per-frame joint positions/rotations/confidences/foot-contact for
  the frontend's 2D overlay and 3D viewport
- `GET /api/jobs/{id}/diagnostics` — the full before/after `DiagnosticsReport` pair
- `GET /api/jobs/{id}/export/{glb|bvh|npz|report_json|report_md}` — file download

## Data contracts

Every module boundary is a Pydantic model in `core/models.py` (Section 4: "well-defined
input/output contracts"): `RawMotionSequence` (pose_estimation's output), `MotionSequence` /
`PoseFrame` (the common internal representation), `DiagnosticsReport` /
`BeforeAfterDiagnostics`, `ProcessingSettings`, `Job`. The frontend's `services/types.ts`
hand-mirrors these (no code generation step was set up in this build — a reasonable follow-up:
`datamodel-code-generator` or a shared OpenAPI-derived client would keep them in sync
automatically).
