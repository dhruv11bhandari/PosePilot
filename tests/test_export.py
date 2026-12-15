"""Section 13: "GLB export" testing. Per REFERENCE_ANALYSIS.md (the principle taken from Mimic
and Video-to-3D-Animation): validate an export by RE-PARSING the written file and checking its
actual structure/values, never just that the write call didn't raise."""
import numpy as np
import pytest

from core.skeleton import JOINT_NAMES
from export.bvh_export import read_bvh_frame_count, write_bvh
from export.npz_export import export_npz, load_npz

gltf = pytest.importorskip("pygltflib")
from export.glb_export import export_glb  # noqa: E402


def _fake_rotations(n_frames: int) -> dict[str, np.ndarray]:
    identity = np.array([1.0, 0, 0, 0])
    return {j: np.tile(identity, (n_frames, 1)) for j in JOINT_NAMES}


def test_bvh_frame_count_roundtrips(tmp_path):
    n = 37
    rotations = _fake_rotations(n)
    root_t = np.zeros((n, 3))
    mask = np.ones(n, dtype=bool)
    out = tmp_path / "test.bvh"
    write_bvh(out, rotations, root_t, mask, fps=30.0)
    assert read_bvh_frame_count(out) == n


def test_bvh_drops_invalid_frames_rather_than_inventing_them(tmp_path):
    """Section 16: never misrepresent unobserved motion as observed."""
    n = 10
    rotations = _fake_rotations(n)
    root_t = np.zeros((n, 3))
    mask = np.array([True] * 6 + [False] * 4)
    out = tmp_path / "test_partial.bvh"
    write_bvh(out, rotations, root_t, mask, fps=30.0)
    assert read_bvh_frame_count(out) == 6


def test_bvh_hierarchy_contains_every_joint(tmp_path):
    n = 5
    rotations = _fake_rotations(n)
    out = tmp_path / "test.bvh"
    write_bvh(out, rotations, np.zeros((n, 3)), np.ones(n, dtype=bool), fps=30.0)
    text = out.read_text()
    for joint in JOINT_NAMES:
        assert joint in text, f"{joint} missing from BVH hierarchy"


def test_glb_structural_validity(tmp_path):
    n = 20
    rotations = _fake_rotations(n)
    root_t = np.tile(np.array([0.0, 0.9, 0.0]), (n, 1))
    mask = np.ones(n, dtype=bool)
    out = tmp_path / "test.glb"
    export_glb(out, rotations, root_t, mask, fps=30.0)

    g = gltf.GLTF2().load(str(out))
    assert len(g.nodes) == len(JOINT_NAMES) + 1  # 19 joints + 1 mesh node
    assert len(g.skins[0].joints) == len(JOINT_NAMES)
    assert len(g.animations[0].channels) == len(JOINT_NAMES) + 1  # rotation x19 + root translation

    blob = g.binary_blob()
    assert len(blob) == g.buffers[0].byteLength
    for bv in g.bufferViews:
        assert bv.byteOffset + bv.byteLength <= len(blob)


def test_glb_animation_frame_count_matches_valid_frames(tmp_path):
    n = 15
    rotations = _fake_rotations(n)
    mask = np.array([True] * 10 + [False] * 5)
    out = tmp_path / "partial.glb"
    export_glb(out, rotations, np.zeros((n, 3)), mask, fps=30.0)
    g = gltf.GLTF2().load(str(out))
    time_accessor = g.animations[0].samplers[0].input
    assert g.accessors[time_accessor].count == 10


def test_npz_roundtrip(tmp_path):
    n, j = 12, len(JOINT_NAMES)
    positions = np.random.default_rng(0).normal(size=(n, j, 3)).astype(np.float32)
    confidences = np.ones((n, j), dtype=np.float32)
    mask = np.ones(n, dtype=bool)
    rotations = _fake_rotations(n)
    out = tmp_path / "test.npz"
    export_npz(out, positions, confidences, mask, rotations, fps=30.0)
    loaded = load_npz(out)
    np.testing.assert_allclose(loaded["positions"], positions)
    assert loaded["rotations"].shape == (n, j, 4)
