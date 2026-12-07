"""M4 tests for AECCM (unit tests of our implementation against the documented released-code behaviour)."""
import pytest
import torch

from src.aeccm import AECCM


def test_parameter_count_ratio_half_is_761():
    assert sum(p.numel() for p in AECCM(512, 8, 0.5).parameters()) == 761


def test_parameter_count_ratio_quarter_differs():
    # the scripts' (ignored) ratio=0.25 would give planes=2
    assert sum(p.numel() for p in AECCM(512, 8, 0.25).parameters()) != 761


def test_flat_reshape_is_a_memory_reinterpretation():
    m = AECCM(512, 8, 0.5, "flat_reshape")
    x = torch.arange(2 * 7 * 512, dtype=torch.float32).reshape(2, 7, 512)
    x4 = m.to_2d(x)
    assert x4.shape == (2, 8, 7, 64)
    assert torch.equal(x4.reshape(2, -1), x.reshape(2, -1))          # same flat memory order
    # token 1 / feature 0 sits at flat offset 512 -> channel 512 // (7*64) = 1, position 64 -> (n=1, f=0)
    assert x4[0, 1, 1, 0] == x[0, 1, 0]
    # a "channel" therefore holds pieces of several tokens
    assert x4[0, 0, 6, 0] == x[0, 0, 384]


def test_channel_split_groups_features():
    m = AECCM(512, 8, 0.5, "channel_split")
    x = torch.randn(2, 7, 512)
    x4 = m.to_2d(x)
    assert x4.shape == (2, 8, 7, 64)
    assert torch.equal(x4[1, 3, 5], x[1, 5, 3 * 64:4 * 64])
    assert torch.equal(m.from_2d(x4), x)


@pytest.mark.parametrize("mode", ["flat_reshape", "channel_split"])
def test_output_is_input_plus_broadcast_context(mode):
    torch.manual_seed(0)
    m = AECCM(512, 8, 0.5, mode)
    x = torch.randn(3, 7, 512)
    delta = m.to_2d(m(x)) - m.to_2d(x)                                # (B, C, N, F)
    assert m(x).shape == x.shape
    assert torch.allclose(delta, delta[:, :, :1, :1].expand_as(delta), atol=1e-6)   # constant over positions


def test_context_is_attention_weighted_mean():
    m = AECCM(64, 8, 0.5)
    x4 = torch.randn(2, 8, 5, 8)
    ctx = m.context(x4)
    assert ctx.shape == (2, 8, 1, 1)
    # attention weights sum to 1 -> context lies within [min, max] of each channel
    flat = x4.reshape(2, 8, -1)
    assert torch.all(ctx.flatten(2).squeeze(-1) <= flat.amax(-1) + 1e-6)
    assert torch.all(ctx.flatten(2).squeeze(-1) >= flat.amin(-1) - 1e-6)


def test_3x3_branch_only_uses_centre_tap_on_1x1_context():
    torch.manual_seed(0)
    m = AECCM(64, 8, 0.5)
    ctx = torch.randn(2, 8, 1, 1)
    first = m.branch_3x3[0]
    ref = torch.nn.functional.conv2d(ctx, first.weight[:, :, 1:2, 1:2], first.bias)
    assert torch.allclose(first(ctx), ref, atol=1e-6)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        AECCM(100, 8)
    with pytest.raises(ValueError):
        AECCM(64, 8, mode="nope")
    with pytest.raises(ValueError):
        AECCM(64, 8, 0.05)
