"""Section 8.F / Section 9.F: NPZ export of the processed motion (positions, rotations,
confidences, foot contact) for downstream tooling or re-import into PosePilot."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from core.skeleton import JOINT_NAMES


def export_npz(path: str | Path, positions: np.ndarray, confidences: np.ndarray,
                valid_mask: np.ndarray, rotations: dict[str, np.ndarray], fps: float,
                foot_contact: dict[str, np.ndarray] | None = None) -> None:
    rot_stack = np.stack([rotations[j] for j in JOINT_NAMES], axis=1)  # (T, J, 4)
    kwargs = dict(
        positions=positions, confidences=confidences, valid_mask=valid_mask,
        rotations=rot_stack, joint_names=np.array(JOINT_NAMES), fps=fps,
    )
    if foot_contact:
        for j, mask in foot_contact.items():
            kwargs[f"foot_contact_{j}"] = mask
    np.savez_compressed(path, **kwargs)


def load_npz(path: str | Path) -> dict:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}
