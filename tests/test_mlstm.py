"""M3 tests for the mLSTM (evidence: unit tests of our implementation against xLSTM mathematics)."""
import math

import pytest
import torch

from src.mlstm import MLSTMCell, MLSTMLayer, mlstm_parallel, mlstm_recurrent


def _rand(B=2, NH=3, S=11, DH=8, gate_scale=1.0, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)
    return r(B, NH, S, DH), r(B, NH, S, DH), r(B, NH, S, DH), r(B, NH, S, 1) * gate_scale, r(B, NH, S, 1) * gate_scale


def _unstabilised_oracle(q, k, v, i_pre, f_pre):
    """Direct xLSTM Eqs. 19-21 on the *unstabilised* matrix memory C (v_dim x k_dim), float64, explicit loops."""
    B, NH, S, DH = q.shape
    out = torch.zeros_like(q)
    for b in range(B):
        for h in range(NH):
            C = torch.zeros(DH, DH, dtype=q.dtype)
            n = torch.zeros(DH, dtype=q.dtype)
            for t in range(S):
                f = torch.sigmoid(f_pre[b, h, t, 0])
                i = torch.exp(i_pre[b, h, t, 0])
                kt = k[b, h, t] / math.sqrt(DH)
                C = f * C + i * torch.outer(v[b, h, t], kt)
                n = f * n + i * kt
                out[b, h, t] = (C @ q[b, h, t]) / torch.clamp((n @ q[b, h, t]).abs(), min=1.0)
    return out


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_both_forms_match_unstabilised_matrix_memory_oracle(scale):
    args = _rand(gate_scale=scale)
    ref = _unstabilised_oracle(*args)
    assert torch.allclose(mlstm_recurrent(*args, eps=0.0), ref, atol=1e-9, rtol=1e-9)
    assert torch.allclose(mlstm_parallel(*args, eps=0.0), ref, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("scale", [1.0, 5.0, 10.0])
def test_recurrent_equals_parallel_with_eps(scale):
    args = _rand(gate_scale=scale, S=40, seed=1)
    a, b = mlstm_recurrent(*args), mlstm_parallel(*args)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), (a - b).abs().max()


@pytest.mark.parametrize("fn", [mlstm_parallel, mlstm_recurrent])
def test_stable_for_huge_gates_float32(fn):
    # unstabilised exp(60) would overflow float32 (max ~ e^88 after products); the stabiliser must prevent NaN/Inf
    args = _rand(gate_scale=30.0, dtype=torch.float32, S=64, seed=2)
    out = fn(*args)
    assert torch.isfinite(out).all()


def test_forget_gate_decays_memory():
    # f -> 0 (very negative pre-activation): output depends only on the current key/value
    q, k, v, i_pre, f_pre = _rand(S=6, seed=3)
    f_pre = torch.full_like(f_pre, -30.0)
    i_pre = torch.zeros_like(i_pre)
    out = mlstm_parallel(q, k, v, i_pre, f_pre, eps=0.0)
    DH = q.shape[-1]
    kt = k / math.sqrt(DH)
    # single stored pair: C = v k^T, n = k -> h = v (k.q) / max(|k.q|, 1)
    kq = (kt * q).sum(-1, keepdim=True)
    expect = v * kq / kq.abs().clamp(min=1.0)
    assert torch.allclose(out, expect, atol=1e-8)


def test_cell_gate_initialisation():
    cell = MLSTMCell(inner_dim=512, num_heads=4)
    assert torch.count_nonzero(cell.fgate.weight) == 0 and torch.count_nonzero(cell.igate.weight) == 0
    assert torch.allclose(cell.fgate.bias, torch.tensor([3.0, 4.0, 5.0, 6.0]))
    assert cell.igate.bias.std() < 0.5 and cell.igate.bias.abs().max() < 0.5


def test_cell_recurrent_mode_matches_parallel_mode():
    torch.manual_seed(0)
    cell = MLSTMCell(32, 4)
    with torch.no_grad():
        cell.igate.weight.normal_(0, 0.1)
        cell.fgate.weight.normal_(0, 0.1)
    x = [torch.randn(2, 9, 32) for _ in range(3)]
    a = cell(*x)
    cell.mode = "recurrent"
    b = cell(*x)
    assert torch.allclose(a, b, atol=1e-4)


def test_headwise_norm_statistics_at_init():
    from src.mlstm import HeadwiseLayerNorm

    norm = HeadwiseLayerNorm(64)
    x = torch.randn(2, 4, 10, 16) * 3 + 1            # (B, NH, S, DH), unit-scale-independent
    heads = norm(x).transpose(1, 2)                    # (B, S, NH, DH)
    assert torch.allclose(heads.mean(-1), torch.zeros(2, 10, 4), atol=1e-5)
    assert torch.allclose(heads.var(-1, unbiased=False), torch.ones(2, 10, 4), atol=1e-3)
    assert sum(p.numel() for p in norm.parameters()) == 64     # weight only, no bias


def test_cell_output_is_zero_mean_per_head():
    cell = MLSTMCell(64, 4)
    out = cell(*[torch.randn(2, 10, 64) for _ in range(3)])
    assert torch.allclose(out.view(2, 10, 4, 16).mean(-1), torch.zeros(2, 10, 4), atol=1e-4)


@pytest.mark.parametrize(
    "E, kw, params",
    [
        (512, {}, 813_576),                                   # primary (4 heads, block 4)
        (512, {"num_heads": 8, "qkv_block": 8}, 832_016),    # A4 = 813,576 + 18,440
        (880, {}, 2_412_920),                                 # Traffic: inner dim rounds to 896
    ],
)
def test_layer_parameter_counts_hand_computed(E, kw, params):
    layer = MLSTMLayer(E, **kw)
    assert sum(p.numel() for p in layer.parameters()) == params


def test_inner_dim_rounding():
    assert MLSTMLayer(512).inner_dim == 512
    assert MLSTMLayer(880).inner_dim == 896
    assert MLSTMLayer(512, proj_factor=2.0).inner_dim == 1024


def test_layer_shape_and_finite_gradients():
    layer = MLSTMLayer(64, num_heads=4, qkv_block=4)
    x = torch.randn(2, 7, 64, requires_grad=True)
    y = layer(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert torch.isfinite(x.grad).all()


def test_layer_is_causal_over_the_sequence_axis():
    torch.manual_seed(0)
    layer = MLSTMLayer(64, dropout=0.4).eval()
    x = torch.randn(1, 12, 64)
    x2 = x.clone()
    x2[:, 7] += 3.0
    with torch.no_grad():
        d = (layer(x) - layer(x2)).abs().amax(dim=-1)[0]
    assert torch.all(d[:7] == 0)             # earlier tokens untouched (causal conv + causal mask)
    assert d[7] > 0 and torch.all(d[8:] > 0)


def test_dropout_only_in_training_mode():
    torch.manual_seed(0)
    layer = MLSTMLayer(64, dropout=0.4)
    x = torch.randn(1, 5, 64)
    layer.train()
    assert not torch.equal(layer(x), layer(x))
    layer.eval()
    assert torch.equal(layer(x), layer(x))


def test_same_module_called_twice_shares_parameters():
    layer = MLSTMLayer(64)
    n = sum(p.numel() for p in layer.parameters())
    x = torch.randn(1, 5, 64)
    _ = layer(layer(x))
    assert sum(p.numel() for p in layer.parameters()) == n


def test_invalid_head_configuration_raises():
    with pytest.raises(ValueError):
        MLSTMLayer(64, num_heads=5)
    with pytest.raises(ValueError):
        MLSTMLayer(64, qkv_block=5)
