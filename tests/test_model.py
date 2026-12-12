"""M4 tests for the assembled MLANet (unit tests of our implementation; hand-computed parameter targets)."""
import pytest
import torch

from src.model import MLANet, ModelConfig

ETTH = dict(enc_in=7, conv_windows=[24, 48, 72, 144])
ETTM = dict(enc_in=7, conv_windows=[4, 16, 32, 96])
WEATHER = dict(enc_in=21, conv_windows=[6, 24, 48, 144])


def _n(cfg):
    return sum(p.numel() for p in MLANet(cfg).parameters())


@pytest.mark.parametrize(
    "pred_len, params",
    [(96, 1_620_468), (192, 1_669_716), (336, 1_743_588), (720, 1_940_580)],
)
def test_etth1_parameter_counts_primary(pred_len, params):
    assert _n(ModelConfig(pred_len=pred_len, **ETTH)) == params


@pytest.mark.parametrize(
    "pred_len, params",
    [(96, 1_638_908), (192, 1_688_156), (336, 1_762_028), (720, 1_959_020)],
)
def test_etth1_parameter_counts_8x8_variant_matches_table4(pred_len, params):
    cfg = ModelConfig(pred_len=pred_len, mlstm_num_heads=8, mlstm_qkv_block=8, **ETTH)
    assert _n(cfg) == params


def test_ettm2_and_weather_parameter_counts():
    assert _n(ModelConfig(pred_len=96, **ETTM)) == 1_672_051
    assert _n(ModelConfig(pred_len=96, **WEATHER)) == 1_672_335
    assert _n(ModelConfig(pred_len=96, mlstm_num_heads=8, mlstm_qkv_block=8, **ETTM)) == 1_690_491
    assert _n(ModelConfig(pred_len=96, mlstm_num_heads=8, mlstm_qkv_block=8, **WEATHER)) == 1_690_775


def test_module_breakdown_etth1():
    m = MLANet(ModelConfig(pred_len=96, **ETTH))
    cnt = lambda mod: sum(p.numel() for p in mod.parameters())
    assert (cnt(m.pre), cnt(m.mlstm), cnt(m.aeccm), cnt(m.revin), cnt(m.norm), cnt(m.head)) == (
        755_845, 813_576, 761, 14, 1_024, 49_248)


def test_a1_independent_second_mlstm_adds_one_layer():
    base = _n(ModelConfig(**ETTH))
    assert _n(ModelConfig(share_weights=False, **ETTH)) == base + 813_576


def test_shared_module_is_the_same_object_in_primary():
    m = MLANet(ModelConfig(**ETTH))
    assert m.mlstm2 is None


@pytest.mark.parametrize("cfg", [ETTH, ETTM, WEATHER])
def test_output_shape_and_finite_gradients(cfg):
    m = MLANet(ModelConfig(pred_len=96, **cfg))
    x = torch.randn(2, 720, cfg["enc_in"])
    y = m(x)
    assert y.shape == (2, 96, cfg["enc_in"])
    y.abs().mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_shared_mlstm_receives_gradient_from_both_calls():
    torch.manual_seed(0)
    m = MLANet(ModelConfig(**ETTH)).eval()
    x = torch.randn(2, 720, 7)
    m(x).sum().backward()
    g_shared = m.mlstm.proj_up.weight.grad.clone()
    m.zero_grad()
    m2 = MLANet(ModelConfig(share_weights=False, **ETTH))
    m2.load_state_dict({k: v for k, v in m.state_dict().items()}, strict=False)
    m2.mlstm2.load_state_dict(m.mlstm.state_dict())
    m2.eval()(x).sum().backward()
    g_first_only = m2.mlstm.proj_up.weight.grad
    g_second_only = m2.mlstm2.proj_up.weight.grad
    assert torch.allclose(g_shared, g_first_only + g_second_only, rtol=1e-3, atol=1e-5)


def test_revin_makes_forecast_equivariant_to_affine_input_changes():
    torch.manual_seed(0)
    m = MLANet(ModelConfig(pred_len=96, **ETTH)).eval()
    x = torch.randn(2, 720, 7)
    with torch.no_grad():
        y = m(x)
        y2 = m(3.0 * x + 5.0)
    assert torch.allclose(y2, 3.0 * y + 5.0, rtol=1e-3, atol=1e-3)


def test_dropout_active_only_in_training():
    torch.manual_seed(0)
    m = MLANet(ModelConfig(**ETTH))
    x = torch.randn(1, 720, 7)
    m.train()
    assert not torch.equal(m(x), m(x))
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_ablation_flags_change_behaviour():
    torch.manual_seed(0)
    base = MLANet(ModelConfig(**ETTH)).eval()
    x = torch.randn(1, 720, 7)
    with torch.no_grad():
        y0 = base(x)
        for kw in ({"wiring": "fig1"}, {"aeccm_mode": "channel_split"}, {"pre_mix_mode": "intended"}):
            m = MLANet(ModelConfig(**ETTH, **kw)).eval()
            m.load_state_dict(base.state_dict())
            assert not torch.allclose(m(x), y0), kw


def test_context_length_check_and_unknown_keys():
    with pytest.raises(ValueError):
        MLANet(ModelConfig(enc_in=321, conv_windows=[22, 44, 66, 88, 132], seq_len=660, context_length=256))
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"nope": 1})
    with pytest.raises(ValueError):
        MLANet(ModelConfig(wiring="x", **ETTH))


@pytest.mark.parametrize(
    "kw",
    [
        dict(seq_len=660, enc_in=321, conv_windows=[22, 44, 66, 88, 132], d_model=512, context_length=512),
        dict(seq_len=720, enc_in=862, conv_windows=[24, 48, 72, 96, 144], d_model=880, context_length=880),
    ],
)
def test_wide_datasets_forward_shape(kw):
    m = MLANet(ModelConfig(pred_len=96, **kw)).eval()
    with torch.no_grad():
        y = m(torch.randn(1, kw["seq_len"], kw["enc_in"]))
    assert y.shape == (1, 96, kw["enc_in"])


# Paper Table 4 (parameters in millions, rounded to 2 decimals) -> hypothesis H-17 bookkeeping.
TABLE4 = {
    ("ETTh1", 96): 1.64, ("ETTh1", 192): 1.69, ("ETTh1", 336): 1.76, ("ETTh1", 720): 1.96,
    ("ETTm2", 96): 1.69, ("ETTm2", 192): 1.74, ("ETTm2", 336): 1.81, ("ETTm2", 720): 2.01,
    ("Weather", 96): 1.69, ("Weather", 192): 1.74, ("Weather", 336): 1.81, ("Weather", 720): 2.01,
}
DS = {"ETTh1": ETTH, "ETTm2": ETTM, "Weather": WEATHER}


def test_table4_matches_8x8_but_not_4x4_in_all_twelve_entries():
    m88 = m44 = 0
    for (ds, h), paper in TABLE4.items():
        a = _n(ModelConfig(pred_len=h, mlstm_num_heads=8, mlstm_qkv_block=8, **DS[ds]))
        b = _n(ModelConfig(pred_len=h, **DS[ds]))
        m88 += round(a / 1e6, 2) == paper
        m44 += round(b / 1e6, 2) == paper
    assert (m88, m44) == (12, 0)    # evidence for H-17 only; it does NOT change the primary configuration


def test_a6_without_aeccm_drops_only_the_aeccm_parameters():
    m = MLANet(ModelConfig(use_aeccm=False, **ETTH))
    assert m.aeccm is None
    assert _n(ModelConfig(use_aeccm=False, **ETTH)) == _n(ModelConfig(**ETTH)) - 761
    y = m.eval()(torch.randn(2, 720, 7))
    assert y.shape == (2, 96, 7) and torch.isfinite(y).all()
