"""Section 7: "Separate training, validation and testing data by source motion. Avoid data
leakage from repeated frames or duplicated animation clips." Splitting happens at the FILE level
here, before any windowing - two windows from the same clip never end up in different splits.

Architecture choice (windowed GRU, not per-frame MLP): taken directly from studying
ExtendedMocap's own code during REFERENCE_ANALYSIS.md - their per-frame model's own docstring
says it "flickers and can't recover from MediaPipe tracking noise," which is exactly the
dropout/glitch corruption this project's noise_model.py injects. A window gives the model
several frames of context to recognise "this one frame doesn't match its neighbours" the way a
Savitzky-Golay or One-Euro filter implicitly does, but learned rather than fixed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

WINDOW_RADIUS = 4  # window = 2*radius+1 = 9 frames, matching ExtendedMocap's own "2*window+1" framing


def split_files_by_motion(file_names: list[str], val_frac: float = 0.2, test_frac: float = 0.2,
                           seed: int = 0) -> tuple[list[str], list[str], list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = list(file_names)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    assert set(train) & set(val) == set() and set(train) & set(test) == set() and set(val) & set(test) == set()
    return train, val, test


def build_windows(noisy: dict[str, dict[str, np.ndarray]], clean: dict[str, dict[str, np.ndarray]],
                   file_subset: list[str], radius: int = WINDOW_RADIUS) -> tuple[np.ndarray, np.ndarray]:
    """Pools windows across every joint of every file in file_subset (see module docstring in
    train.py for why a single shared model is trained rather than one per joint in this V1).
    Returns (X (N, 2*radius+1, 4), y (N, 4))."""
    xs, ys = [], []
    for fname in file_subset:
        if fname not in noisy or fname not in clean:
            continue
        for jname, clean_q in clean[fname].items():
            noisy_q = noisy[fname][jname]
            T = len(clean_q)
            for t in range(radius, T - radius):
                xs.append(noisy_q[t - radius: t + radius + 1])
                ys.append(clean_q[t])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class QuaternionWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
