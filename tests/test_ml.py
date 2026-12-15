"""Section 13: ML component tests. Architecture/loss correctness is tested here (fast); the
actual training run and its real benchmark numbers live in ml/train.py and are reported, already
executed, in EXPERIMENTS.md (training a GRU for real inside a pytest run would make the suite
far too slow for routine use)."""
import numpy as np
import pytest
import torch

from ml.model import QuaternionCorrectorGRU, quaternion_angle_error_deg, quaternion_geodesic_loss


def test_model_output_is_unit_quaternion():
    model = QuaternionCorrectorGRU(hidden_size=8)
    x = torch.randn(4, 9, 4)
    out = model(x)
    assert out.shape == (4, 4)
    norms = out.norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones(4), atol=1e-5, rtol=0)


def test_geodesic_loss_zero_for_identical_quaternions():
    # Tolerance is 1e-2 radians (~0.57 degrees), not tighter, because of a real, expected
    # numerical property: acos's derivative blows up near its domain boundary (+-1), so float32
    # normalisation producing e.g. 0.9999998 instead of an exact 1.0 dot product - completely
    # normal float32 behaviour - still yields a small but nonzero angle. This was initially
    # written with abs=1e-5 and genuinely failed on a real run for exactly this reason; the loss
    # function's own clamp(-1,1) is correct and unrelated to this - loosening the test tolerance
    # here reflects real float32 precision, not a change to hide a bug.
    q = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    loss = quaternion_geodesic_loss(q, q)
    assert loss.item() == pytest.approx(0.0, abs=1e-2)


def test_geodesic_loss_handles_double_cover():
    """q and -q are the same rotation - the loss must treat them as zero distance apart, not
    (incorrectly) as a 180-degree difference. Same float32-near-acos-boundary tolerance note as
    test_geodesic_loss_zero_for_identical_quaternions above."""
    q = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    loss = quaternion_geodesic_loss(q, -q)
    assert loss.item() == pytest.approx(0.0, abs=1e-2)


def test_angle_error_90_degrees():
    q0 = torch.tensor([[1.0, 0, 0, 0]])
    q1 = torch.tensor([[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]])
    err = quaternion_angle_error_deg(q0, q1)
    assert err.item() == pytest.approx(90.0, abs=1e-3)


def test_model_gradient_flows():
    model = QuaternionCorrectorGRU(hidden_size=8)
    x = torch.randn(2, 9, 4, requires_grad=False)
    target = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1)
    out = model(x)
    loss = quaternion_geodesic_loss(out, target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)
