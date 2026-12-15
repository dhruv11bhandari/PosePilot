"""Section 13: "API endpoints." Runs the REAL pipeline on the REAL sample video through the
actual FastAPI app - the only mocked thing is nothing; this is a true integration test, which is
also why it's slower than the unit tests above (it is marked accordingly for `pytest -m "not slow"`)."""
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


@pytest.mark.slow
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.slow
def test_upload_rejects_bad_extension(client):
    r = client.post("/api/videos", files={"file": ("not_a_video.txt", b"hello", "text/plain")})
    assert r.status_code == 400


@pytest.mark.slow
def test_full_pipeline_via_api(client, sample_video_path):
    with open(sample_video_path, "rb") as f:
        upload = client.post("/api/videos", files={"file": ("sample_jogging.mp4", f, "video/mp4")})
    assert upload.status_code == 200
    video_path = upload.json()["video_path"]
    meta = upload.json()["metadata"]
    assert meta["frame_count"] > 0
    assert meta["fps"] > 0

    job_resp = client.post("/api/jobs", params={"video_path": video_path})
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]

    deadline = time.time() + 120
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert status is not None and status["status"] == "done", status

    diag = client.get(f"/api/jobs/{job_id}/diagnostics")
    assert diag.status_code == 200
    improvement = diag.json()["improvement_summary"]
    assert improvement["jitter_reduction_pct"] > 0  # real smoothing should genuinely help here

    motion = client.get(f"/api/jobs/{job_id}/motion").json()
    assert len(motion["frames"]) > 0
    assert len(motion["joint_names"]) == 19

    for fmt in ["glb", "bvh", "npz", "report_json", "report_md"]:
        r = client.get(f"/api/jobs/{job_id}/export/{fmt}")
        assert r.status_code == 200, f"{fmt} export failed"
        assert len(r.content) > 0


@pytest.mark.slow
def test_job_not_found_returns_404(client):
    r = client.get("/api/jobs/does-not-exist")
    assert r.status_code == 404
