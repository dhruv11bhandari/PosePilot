import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND))

import pytest


@pytest.fixture(scope="session")
def sample_video_path():
    p = Path(__file__).resolve().parent.parent / "sample_data" / "sample_jogging.mp4"
    assert p.exists(), f"sample video missing: {p}"
    return str(p)
