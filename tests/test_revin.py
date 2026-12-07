"""M2 tests for RevIN (evidence: unit tests of our implementation against documented behaviour)."""
import pytest
import torch

from src.revin import RevIN


def test_roundtrip_with_random_affine():
    torch.manual_seed(0)
    m = RevIN(7)
    with torch.no_grad():
        m.gamma.uniform_(0.5, 2.0)
        m.beta.normal_()
    x = torch.randn(4, 720, 7) * 3 + 5
    xn, stats = m(x)
    assert xn.shape == x.shape
    # denormalising the *normalised input itself* must return the input
    assert torch.allclose(m.denormalize(xn, stats), x, atol=1e-4)


def test_normalised_statistics_at_init():
    x = torch.randn(3, 96, 5) * 4 - 2
    xn, _ = RevIN(5)(x)
    assert torch.allclose(xn.mean(dim=1), torch.zeros(3, 5), atol=1e-5)
    assert torch.allclose(xn.var(dim=1, unbiased=False), torch.ones(3, 5), atol=1e-3)


def test_parameter_shapes_and_count():
    m = RevIN(321)
    assert m.gamma.shape == (321, 1) and m.beta.shape == (321, 1)
    assert sum(p.numel() for p in m.parameters()) == 2 * 321


def test_horizon_may_differ_from_lookback():
    m = RevIN(7)
    _, stats = m(torch.randn(2, 720, 7))
    assert m.denormalize(torch.zeros(2, 96, 7), stats).shape == (2, 96, 7)


def test_constant_window_is_restored():
    # forward clamps var (output = beta), reverse uses unclamped sqrt(var)=0 -> returns the mean
    m = RevIN(2)
    x = torch.full((1, 50, 2), 3.0)
    xn, stats = m(x)
    assert torch.allclose(xn, torch.zeros_like(xn))
    assert torch.allclose(m.denormalize(xn, stats), x)


def test_gradients_flow_to_input_and_affine():
    m = RevIN(3)
    x = torch.randn(2, 20, 3, requires_grad=True)
    xn, stats = m(x)
    m.denormalize(xn * 2, stats).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.gamma.grad is not None and m.beta.grad is not None


def test_wrong_variate_count_raises():
    with pytest.raises(ValueError):
        RevIN(7)(torch.randn(1, 10, 6))
