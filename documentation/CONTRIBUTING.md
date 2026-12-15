# Contributing / development guide

## Setting up

```bash
# Backend
cd backend
pip install -r ../requirements.txt --break-system-packages   # or: python -m venv .venv && ...

# Frontend
cd frontend
npm install
```

Note the pinned dependency combination in `requirements.txt`: `mediapipe==0.10.15` (an older
version than PyPI's latest) with `numpy<2`. This is not arbitrary — PyPI's current MediaPipe
releases (0.10.3x+) dropped the legacy `mediapipe.solutions.pose` API in favour of a Tasks API
that requires downloading a model file from `storage.googleapis.com` at runtime, which this
project's own build sandbox could not reach. `0.10.15` is the newest version that still bundles
its pose model directly in the pip wheel, needing no network access at runtime - genuinely useful
for anyone running this offline, not just a workaround for one sandbox. If you want the newer
Tasks API instead, you'll need to supply your own `pose_landmarker_*.task` model file and update
`backend/pose_estimation/mediapipe_estimator.py` accordingly.

## Running things

```bash
# Backend dev server
cd backend && uvicorn api.main:app --reload --port 8000

# Frontend dev server
cd frontend && npm run dev

# Tests
PYTHONPATH=backend python3 -m pytest tests/ -v          # all tests
PYTHONPATH=backend python3 -m pytest tests/ -v -m "not slow"  # skip the real-video/API tests

# Retrain the ML corrector
cd backend && python3 -m ml.train
```

## Where to add things

- **A new pose-estimation engine** (DWPose, GVHMR - Section 5's stated future direction): add a
  new module under `pose_estimation/` that produces the same shape of output as
  `mediapipe_estimator.py` (or write a new `motion_reconstruction` mapping function targeting
  `core/skeleton.py`'s 19 joints directly). Nothing in `motion_processing/`, `retargeting/`, or
  `export/` should need to change - that boundary is the whole point of the common internal
  skeleton (see `documentation/ARCHITECTURE.md`).
- **A new smoothing filter**: add it to `motion_processing/filters.py` and
  `core/models.py::SmoothingMethod` / `ProcessingSettings`, then wire it into
  `core/pipeline.py::_apply_smoothing`.
- **A new export format**: add a module under `export/`, following the pattern in
  `bvh_export.py`/`glb_export.py` - write the file, then write a matching read-back/validation
  test in `tests/test_export.py` that checks the actual re-parsed structure, not just that the
  write succeeded (see `documentation/REFERENCE_ANALYSIS.md` for why this specific testing
  principle was deliberately adopted).
- **A new rig/bone mapping**: see `blender/rigs/README.md`.
- **Improving the ML corrector**: `backend/ml/train.py` is a single entry point; the most direct
  levers are more real mocap data (more files in `datasets/`, or point
  `ml/data/bvh_to_posepilot.py` at a larger download), more epochs / a larger hidden size (trivial
  on a GPU, slow on this project's own CPU-only build sandbox), and per-joint models instead of
  one shared model (matching ExtendedMocap's own approach - see `documentation/RESEARCH.md` §7).

## Code style

- Backend: standard library typing (`from __future__ import annotations`, PEP 604 unions),
  Pydantic v2 for every module boundary, `core/logging_config.py::get_logger(__name__)` instead
  of bare `print` (except in the Blender script, which can't import this project's logging setup
  - see its own header).
- Frontend: function components, hooks, no class components; types live in `services/types.ts`
  and are hand-kept in sync with `backend/core/models.py` (see `documentation/ARCHITECTURE.md`'s
  note on this - a generated client would be a reasonable improvement).
- Every new algorithmic module (filters, constraints, export formats) should get a `tests/`
  file with at least one test against a synthetic, known-answer input - this is how the real
  bugs documented in `documentation/EXPERIMENTS.md` were actually caught, not a formality.

## Before claiming something works

This project's own Section 16 rules (no fabricated benchmarks, no fake progress, no claiming a
model is trained when it isn't) are followed throughout, and are worth keeping up: run it, read
the real output, and if it's a number that goes in a doc, say where it came from and how to
reproduce it - `documentation/EXPERIMENTS.md` is written that way on purpose.
