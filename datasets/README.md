`cmu_mocap_subset/` — 19 real motion clips (walking, running, jumping, dancing, basketball) from
the CMU Graphics Lab Motion Capture Database, BVH-converted. See `../THIRD_PARTY_NOTICES.md` for
licensing and exactly where this came from, and `../documentation/RESEARCH.md` §7 for how it's
used (as the "clean" half of the ML corrector's synthetic-noise training pairs).

This is a small, curated subset (19 of ~2,548 available clips in the full database), chosen for
motion diversity while keeping this repository a reasonable size. To train on more data, point
`backend/ml/data/bvh_to_posepilot.py::load_dataset_dir` at a larger local copy of the same
dataset.
