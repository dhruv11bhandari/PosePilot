"""Section 13: "Pose landmark parsing," "Landmark confidence handling" - run against the real
sample video, since a synthetic image has no real human for MediaPipe to detect."""
import pytest


@pytest.mark.slow
def test_real_video_detection_rate(sample_video_path):
    from pose_estimation.mediapipe_estimator import run_pose_estimation
    result = run_pose_estimation(sample_video_path, max_frames=60)
    assert result.detection_rate > 0.9, "expected high detection on a clear, single-person clip"
    assert result.mean_visibility > 0.5
    assert len(result.frames) == 60


@pytest.mark.slow
def test_world_landmarks_give_plausible_bone_length(sample_video_path):
    """A real, checkable physical fact: adult thigh length should land in a plausible metre
    range, not an arbitrary one - this is the test-ified version of the sanity check performed
    live during this build (see EXPERIMENTS.md)."""
    import numpy as np
    from pose_estimation.mediapipe_estimator import run_pose_estimation
    from motion_reconstruction.reconstruct import reconstruct_sequence
    from core.skeleton import JOINT_NAMES

    result = run_pose_estimation(sample_video_path, max_frames=120)
    positions, _, mask = reconstruct_sequence(result)
    hip_i, knee_i = JOINT_NAMES.index("LeftHip"), JOINT_NAMES.index("LeftKnee")
    bone_len = np.linalg.norm(positions[mask, hip_i] - positions[mask, knee_i], axis=-1)
    assert 0.3 < bone_len.mean() < 0.55, f"implausible thigh length: {bone_len.mean():.3f} m"
    assert bone_len.std() / bone_len.mean() < 0.1, "bone length should be roughly rigid across frames"
