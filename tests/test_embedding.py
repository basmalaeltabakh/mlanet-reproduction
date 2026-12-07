"""M2 tests for the Pyramidal RNN Embedding.

Expected values were derived by hand from the released code's behaviour (static analysis) and are asserted
exactly; a failure is a finding, not something to tweak (docs/IMPLEMENTATION_PLAN.md section 5).
"""
import pytest
import torch
from torch import nn

from src.embedding import PyramidalRNNEmbedding, concat_width, gru_widths, split_windows

SETTINGS = {  # name: (windows, d_model, L, N)
    "ETTh": ([24, 48, 72, 144], 512, 720, 7),
    "ETTm": ([4, 16, 32, 96], 512, 720, 7),
    "Weather": ([6, 24, 48, 144], 512, 720, 21),
    "Electricity": ([22, 44, 66, 88, 132], 512, 660, 321),
    "Traffic": ([24, 48, 72, 96, 144], 880, 720, 862),
}


@pytest.mark.parametrize(
    "windows, chains",
    [
        ([24, 48, 72, 144], [[24, 72, 144], [24, 48]]),
        ([6, 24, 48, 144], [[6, 24, 48, 144]]),
        ([4, 16, 32, 96], [[4, 16, 32, 96]]),
        ([22, 44, 66, 88, 132], [[22, 66, 132], [22, 44, 88]]),
        ([24, 48, 72, 96, 144], [[24, 72, 144], [24, 48, 96]]),
    ],
)
def test_split_windows(windows, chains):
    assert split_windows(windows) == chains


@pytest.mark.parametrize("bad", [[], [0, 4], [8, 4], [4, 4], [4.0, 8]])
def test_split_windows_rejects_invalid(bad):
    with pytest.raises(ValueError):
        split_windows(bad)


def test_gru_widths_etth():
    assert gru_widths([24, 48, 72, 144], 512) == {24: 64, 48: 128, 72: 128, 144: 128}


def test_gru_widths_electricity():
    assert gru_widths([22, 44, 66, 88, 132], 512) == {22: 51, 44: 102, 66: 102, 88: 102, 132: 102}


@pytest.mark.parametrize("name, width", [("ETTh", 512), ("ETTm", 512), ("Weather", 512), ("Electricity", 510), ("Traffic", 880)])
def test_concat_width(name, width):
    windows, d, _, _ = SETTINGS[name]
    assert concat_width(windows, d) == width


@pytest.mark.parametrize(
    "name, params",
    [("ETTh", 755_845), ("ETTm", 807_428), ("Weather", 807_684)],
)
def test_parameter_counts_hand_computed(name, params):
    windows, d, _, _ = SETTINGS[name]
    pre = PyramidalRNNEmbedding(windows, d)
    assert sum(p.numel() for p in pre.parameters()) == params


def _conv_lengths(pre, L, N=2):
    lengths = {}
    hooks = []
    for ci, convs in enumerate(pre.convs):
        for j, conv in enumerate(convs):
            hooks.append(conv.register_forward_hook(lambda m, i, o, key=(ci, j): lengths.__setitem__(key, o.shape[-1])))
    pre(torch.randn(1, L, N))
    for h in hooks:
        h.remove()
    return lengths


def test_etth_stage_lengths():
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTh"][:2])
    got = _conv_lengths(pre, 720)
    assert got == {(0, 0): 30, (0, 1): 10, (0, 2): 5, (1, 0): 30, (1, 1): 15}


def test_ettm_stage_lengths_and_padding_branch():
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTm"][:2])
    got = _conv_lengths(pre, 720)
    assert got == {(0, 0): 180, (0, 1): 45, (0, 2): 22, (0, 3): 7}   # 7*3=21 vs 22 and 22*2=44 vs 45 need padding
    out = pre(torch.randn(2, 720, 3))
    assert out.shape == (2, 3, 512)


def test_no_activation_or_dropout_inside_pre():
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTh"][:2])
    assert not any(isinstance(m, (nn.ReLU, nn.Dropout, nn.GELU, nn.SiLU, nn.Tanh)) for m in pre.modules())


@pytest.mark.parametrize("name", ["ETTh", "ETTm", "Weather"])
def test_output_shapes_small(name):
    windows, d, L, N = SETTINGS[name]
    out = PyramidalRNNEmbedding(windows, d)(torch.randn(2, L, N))
    assert out.shape == (2, N, d)


@pytest.mark.parametrize("name", ["Electricity", "Traffic"])
def test_output_shapes_wide(name):
    windows, d, L, N = SETTINGS[name]
    with torch.no_grad():
        out = PyramidalRNNEmbedding(windows, d).eval()(torch.randn(1, L, N))
    assert out.shape == (1, N, d)


def test_channel_independence():
    torch.manual_seed(0)
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTh"][:2]).eval()
    x = torch.randn(1, 720, 7)
    x2 = x.clone()
    x2[:, :, 3] += 5
    with torch.no_grad():
        a, b = pre(x), pre(x2)
    changed = (a - b).abs().amax(dim=-1)[0] > 1e-6
    assert changed.tolist() == [False, False, False, True, False, False, False]


def test_released_mixing_is_identically_one_and_rate_gets_no_gradient():
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTh"][:2])
    w = pre._mixing_weights()
    assert w.shape == (5, 1) and torch.equal(w, torch.ones(5, 1))
    pre(torch.randn(2, 720, 3)).sum().backward()
    assert pre.rate.grad is not None and torch.count_nonzero(pre.rate.grad) == 0


def test_intended_mixing_is_a_distribution_over_scales():
    pre = PyramidalRNNEmbedding(*SETTINGS["ETTh"][:2], mix_mode="intended")
    w = pre._mixing_weights()
    assert torch.allclose(w.sum(), torch.tensor(1.0)) and torch.allclose(w, torch.full((5, 1), 0.2))


def test_misaligned_pyramid_raises():
    # L=732 -> 24-conv gives 30 (floor), 72-conv gives 10; chain [24,72,144]: 144 -> 5; fine.
    # Construct a case with a gap of 2: windows [2, 6] and L=14 -> 7 -> 2 ; up = 2*3 = 6 vs 7 (gap 1) works,
    # L=16 -> 8 -> 2 ; up 6 vs 8 (gap 2) must raise.
    pre = PyramidalRNNEmbedding([2, 6], 16, conv_channels=4)
    pre(torch.randn(1, 14, 1))
    with pytest.raises(ValueError):
        pre(torch.randn(1, 16, 1))
