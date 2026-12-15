# PosePilot

**AI-powered motion capture and intelligent animation retargeting system.**

PosePilot turns an ordinary single-camera video of a person into 3D character animation: it
detects the person's body landmarks, reconstructs a skeleton, cleans up the noisy parts of that
motion with both classical signal-processing and a small trained neural network, measures how
much that cleanup actually helped, and exports the result as GLB/BVH for use in Blender or any
glTF-compatible tool.

> **Read `documentation/LIMITATIONS.md` before you rely on anything here.** This is a real,
> working V1 built and verified end-to-end against real footage and real data (see
> `documentation/EXPERIMENTS.md` for the actual numbers) — not a finished, studio-grade product.
> It was built in one sandboxed session with no GPU and no Blender installed; see "What was
> actually verified" below for exactly what that does and doesn't mean for you.

## What's actually in here

| Piece | Status |
|---|---|
| Video ingestion (OpenCV) | Real, tested against a real video |
| Pose estimation (MediaPipe) | Real, tested — 100% detection on the bundled sample clip |
| Motion smoothing (moving-average / Savitzky-Golay / One-Euro / Butterworth) | Real, unit-tested against synthetic ground truth |
| Missing-landmark interpolation | Real, unit-tested |
| Joint constraint checks | Real, unit-tested (and a real bug in the angle convention was caught and fixed during this build — see `documentation/EXPERIMENTS.md`) |
| Foot contact detection + foot lock | Real, tested; measured a genuine 40.5% foot-sliding reduction on the sample clip |
| Retargeting (position → bone rotation) | Real, from-scratch swing-rotation solver, unit- and integration-tested |
| GLB / BVH / NPZ / report export | Real; GLB export includes actual rigid skinning, independently verified by re-computing forward kinematics from the raw exported bytes (not just "pygltflib could re-read its own file") |
| ML motion corrector (windowed GRU) | **Really trained**, on real CMU mocap data + a documented synthetic noise model, CPU-only, in this sandbox. Beat both the uncorrected input and a One-Euro baseline on held-out test files — see `documentation/EXPERIMENTS.md` for the actual numbers, honestly caveated |
| FastAPI backend | Real; full upload → job → motion/diagnostics → export flow tested end-to-end |
| React/Three.js frontend ("PosePilot Studio") | Real source, builds cleanly (`npm run build` succeeds) — **not click-tested in a browser** in this sandbox (no display here) |
| Blender integration script | Written carefully against the Blender Python API, but **not executed** — no Blender binary or `bpy` wheel was available in this build sandbox. Treat as a first draft; see the warning at the top of `blender/scripts/retarget_and_export.py` |

## Quick start

### Backend
```bash
cd backend
pip install -r ../requirements.txt --break-system-packages   # or use a venv
uvicorn api.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Open the printed `localhost` URL. Upload a video (one person, clearly visible) and the whole
pipeline runs: pose estimation → motion processing → retargeting → export, with live before/
after diagnostics and a 3D preview.

### Run the included sample without the UI
```bash
cd backend
PYTHONPATH=. python3 -c "
from core.pipeline import run_pipeline
result = run_pipeline('../sample_data/sample_jogging.mp4')
print(result.improvement)
"
```

### Tests
```bash
PYTHONPATH=backend python3 -m pytest tests/ -v
```
46 tests, all passing as of this build (see `documentation/EXPERIMENTS.md` for the full run,
including the 4 that genuinely failed on first write and what that revealed).

### Train the ML corrector yourself
```bash
cd backend
python3 -m ml.train
```
Uses the real CMU mocap clips in `datasets/cmu_mocap_subset/` (see `THIRD_PARTY_NOTICES.md` for
their licence). On a machine with a GPU and more data, retraining with more epochs / a larger
hidden size / more mocap files is the most direct way to improve on the numbers in
`documentation/EXPERIMENTS.md`.

### Blender
See `blender/rigs/README.md` and the header of `blender/scripts/retarget_and_export.py` — this
needs your own Blender install and has not been run in this project's build sandbox.

## Documentation

- `documentation/ARCHITECTURE.md` — module structure and data flow
- `documentation/RESEARCH.md` — the actual math (quaternions, SLERP, filters, swing-only IK, coordinate conventions)
- `documentation/REFERENCE_ANALYSIS.md` — what was learned from the 8 reference repositories, and what was and wasn't reused
- `documentation/EXPERIMENTS.md` — every real number this project produced, including the bugs found along the way
- `documentation/LIMITATIONS.md` — what this is not, read this before you trust a number
- `THIRD_PARTY_NOTICES.md` — licences for MediaPipe, the CMU mocap data, the sample videos, and the 8 reference repos
- `documentation/CONTRIBUTING.md` — how the codebase is organised for further work

## Hardware this was built against

Target dev machine (per the brief): NVIDIA RTX 4050, 16 GB RAM — not what this was actually
*built* on. The build sandbox had 1 CPU core, ~3.7 GB RAM, no GPU, ~10 GB disk, and no internet
access outside a short allow-list of package/code registries. Everything marked "real" above was
run under those tighter constraints; your RTX 4050 machine will be faster and can support a
properly-sized ML training run and real Blender execution, neither of which could happen here.

## License

PosePilot's own code is MIT-licensed (see `LICENSE`) — a reasonable default for a portfolio/
research project; change it if you need something else. Third-party code, models and data keep
their own licences — see `THIRD_PARTY_NOTICES.md`.
# PosePilot
