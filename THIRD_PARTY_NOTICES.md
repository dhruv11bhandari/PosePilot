# Third-Party Notices

PosePilot's own code is MIT-licensed (`LICENSE`). This file lists everything else it uses,
trains on, or was informed by, and that thing's own licence — checked directly against each
dependency's actual declared licence or source repository during this build, not assumed.

## Software dependencies

| Package | Licence | Used for |
|---|---|---|
| MediaPipe | Apache 2.0 | Pose landmark detection |
| OpenCV (`opencv-python`) | Apache 2.0 | Video ingestion, frame decode, overlay drawing |
| NumPy | BSD-3-Clause | Everywhere |
| SciPy | BSD-3-Clause | Savitzky-Golay / Butterworth filters |
| PyTorch | BSD-3-Clause | ML motion corrector |
| FastAPI | MIT | Backend API |
| Pydantic | MIT | Data contracts |
| pygltflib | MIT | GLB export |
| `bvh` (20tab/bvh-python) | MIT (verified directly against the source repository's `LICENSE` file during this build) | Parsing CMU mocap BVH files for ML training data |
| pytest | MIT | Test suite |
| React, Vite, Three.js, @react-three/fiber, @react-three/drei | MIT | Frontend |
| @fontsource/space-grotesk, @fontsource/ibm-plex-sans, @fontsource/ibm-plex-mono | OFL-1.1 (font files), MIT (packaging) | Self-hosted web fonts |

## Data

### CMU Graphics Lab Motion Capture Database (BVH conversion)

Used for: real motion capture data in `datasets/cmu_mocap_subset/` (19 clips: walking, running,
jumping, dancing, basketball), as the "clean" half of the ML corrector's training pairs (see
`documentation/RESEARCH.md` §7).

Source: the BVH conversion by Bruce Hahne (`sfd158/cmu-mocap` on GitHub), of the original CMU
Graphics Lab Motion Capture Database (created with funding from NSF EIA-0196217). Per the
dataset's own `READMEFIRST.txt` (bundled in full at
`datasets/cmu_mocap_subset/CMU_LICENSE_READMEFIRST.txt`): "This data was obtained from
mocap.cs.cmu.edu. That website states: 'This data is free for use in research projects... You
may include this data in commercially-sold products, but you may not resell this data directly...
We make no warranties about the data.'" Bruce Hahne's own BVH conversion states no additional
restrictions beyond the original CMU terms. Only a small, curated subset (19 of ~2,548 available
clips, chosen for motion diversity and to keep this repository's size reasonable) was included
here.

### Sample test video (`sample_data/sample_jogging.mp4`)

Obtained from the **Mimic** reference repository's own bundled sample assets
(`examples/sample_videos/Jogging.mp4`), which Mimic (MIT-licensed) states is sourced from
royalty-free creative libraries and included specifically for pipeline testing/demonstration.
Used here, with this same attribution, for the same purpose: real end-to-end pipeline testing
against real human motion (see `documentation/EXPERIMENTS.md`).

### Secondary sample video (`sample_data/sample_dance.mp4`)

Obtained the same way from the **vid2anim** reference repository's bundled sample assets
(`samples/videos/dance_urban.mp4`, MIT-licensed project, stated royalty-free source). Bundled for
further testing; not run through the full pipeline during this build (see `LIMITATIONS.md`).

## The 8 reference repositories (Section 2-3 of the brief)

See `documentation/REFERENCE_ANALYSIS.md` for what was actually studied in each. None of their
source code is copied into this project — only architectural ideas and lessons, with attribution,
per that document. Their own licences, as found on their repositories during this build:

| Repository | Licence | Note |
|---|---|---|
| vid2anim | MIT | Compatible; sample assets used (see above) |
| Mimic | MIT | Compatible; sample assets used (see above) |
| ExtendedMocap | MIT | Compatible; architecture choice (windowed GRU) informed by studying its code, re-implemented independently |
| FreeClipMoCap | **GPLv3** | Copyleft - read for architectural ideas only (One-Euro filtering, a dedicated grounding module), no code reused, to avoid any GPL/MIT licence conflict |
| KineTrace | Apache 2.0 | Compatible; informed the FastAPI module boundaries |
| BlendCap | **GPLv3** | Copyleft - read for architectural ideas only (rest-pose handling as its own step), no code reused |
| Kinesia | CC0 1.0 (public domain) | Read for ideas (separate footlock/ground modules, benchmarking against named datasets) |
| Video-to-3D-Animation | Apache 2.0 | Compatible; informed the "validate exports by re-parsing them" testing principle |

## Mathematical algorithms (not code, not subject to licence - cited for attribution)

- **One-Euro filter**: Casiez, G., Roussel, N., & Vogel, D. (2012). "1€ Filter: A Simple
  Speed-based Low-pass Filter for Noisy Input in Interactive Systems." *CHI 2012.*
  Re-implemented in `backend/motion_processing/filters.py` directly from the paper's published
  formulae.
- **SLERP**: Shoemake, K. (1985). "Animating rotation with quaternion curves." *SIGGRAPH 1985.*
- Matrix-to-quaternion conversion: Shepperd's method (standard, public-domain numerical technique).
