"""Tests for Pion (arXiv:2605.12492) optimizer, routing, and FLOPs accounting."""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from lmhub.models.config import LMConfig
from lmhub.models.registry import build_model
from lmhub.optim import Pion
from lmhub.optim.optimizers import (
    HybridOptimizer,
    SUPPORTED_OPTIMIZERS,
    build_optimizer,
)
from lmhub.protocol.compute import (
    MUON_OPTIMIZERS,
    OPTIMIZER_COST_KEYS,
    audit_model_cost,
)
from lmhub.scaling.mup import apply_mup_scaling


def test_pion_registered_and_exported():
    assert len(SUPPORTED_OPTIMIZERS) == 30
    assert len(set(SUPPORTED_OPTIMIZERS)) == 30
    assert "pion" in SUPPORTED_OPTIMIZERS
    assert "pion" in MUON_OPTIMIZERS
    assert OPTIMIZER_COST_KEYS["pion"] == "pion"
    assert Pion.__name__ == "Pion"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weight_decay": 0.01},
        {"weight_decay": True},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"momentum": float("nan")},
        {"retraction": "qr"},
        {"ns_steps": 0},
        {"ns_steps": True},
        {"ns_steps": 2.5},
        {"eps": 0.0},
        {"eps": -1e-6},
        {"lr": 0.0},
        {"lr": -1e-3},
        {"lr": float("inf")},
        {"lr": float("nan")},
    ],
)
def test_pion_validation_rejects_invalid_hyperparams(kwargs):
    p = nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError):
        Pion([p], **kwargs)


def test_pion_validation_per_group_and_tensor_shape():
    p1 = nn.Parameter(torch.randn(4, 4))
    p2 = nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError):
        Pion([{"params": [p1]}, {"params": [p2], "weight_decay": 0.05}], lr=1e-2)
    with pytest.raises(ValueError):
        Pion([{"params": [p1], "retraction": "polar"}], lr=1e-2)

    opt = Pion([p1], lr=1e-2)
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [p2], "ns_steps": 0})

    p1d = nn.Parameter(torch.randn(4))
    opt1d = Pion([p1d], lr=1e-2)
    p1d.grad = torch.ones_like(p1d)
    with pytest.raises(ValueError, match="2D"):
        opt1d.step()

    p3d = nn.Parameter(torch.randn(2, 4, 4))
    opt3d = Pion([p3d], lr=1e-2)
    p3d.grad = torch.ones_like(p3d)
    with pytest.raises(ValueError, match="2D"):
        opt3d.step()

    p_sparse = nn.Parameter(torch.randn(4, 4))
    opt_sp = Pion([p_sparse], lr=1e-2)
    p_sparse.grad = torch.sparse_coo_tensor([[0], [0]], [1.0], (4, 4))
    with pytest.raises(ValueError, match="dense 2D"):
        opt_sp.step()


@pytest.mark.parametrize("shape", [(6, 6), (7, 4), (4, 7)])
@pytest.mark.parametrize("retraction", ["exp", "cayley"])
@pytest.mark.parametrize("use_msign", [True, False])
def test_pion_preserves_every_singular_value(shape, retraction, use_msign):
    torch.manual_seed(7)
    w = nn.Parameter(torch.randn(*shape))
    singular_init = torch.linalg.svdvals(w.detach())
    opt = Pion(
        [w],
        lr=0.05,
        momentum=0.9,
        use_msign=use_msign,
        ns_steps=5,
        retraction=retraction,
        normalize_skew=True,
    )
    for step in range(1, 5):
        w.grad = torch.randn_like(w)
        opt.step()
        assert opt.state[w]["step"] == step
        singular_now = torch.linalg.svdvals(w.detach())
        torch.testing.assert_close(singular_now, singular_init, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("retraction", ["exp", "cayley"])
@pytest.mark.parametrize("use_msign", [True, False])
@pytest.mark.parametrize("normalize_skew", [True, False])
def test_pion_strict_descent_on_orthogonal_orbit_objective(retraction, use_msign, normalize_skew):
    torch.manual_seed(42)
    m, n = 6, 4
    w0 = torch.randn(m, n)
    q_l, _ = torch.linalg.qr(torch.randn(m, m))
    q_r, _ = torch.linalg.qr(torch.randn(n, n))
    target = q_l @ w0 @ q_r

    w = nn.Parameter(w0.clone())
    opt = Pion(
        [w],
        lr=0.05,
        momentum=0.0 if not normalize_skew else 0.5,
        use_msign=use_msign,
        retraction=retraction,
        normalize_skew=normalize_skew,
    )

    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = 0.5 * (w - target).square().sum()
        losses.append(loss.item())
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0] * 0.5
    assert all(b < a for a, b in zip(losses[:4], losses[1:5]))


def test_pion_exp_and_cayley_match_to_second_order_and_zero_grad_is_noop():
    torch.manual_seed(13)
    w_exp = nn.Parameter(torch.randn(5, 4))
    w_cay = nn.Parameter(w_exp.detach().clone())
    grad = torch.randn_like(w_exp)
    w_exp.grad = grad.clone()
    w_cay.grad = grad.clone()

    lr = 1e-3
    opt_exp = Pion([w_exp], lr=lr, momentum=0.0, retraction="exp", normalize_skew=True)
    opt_cay = Pion([w_cay], lr=lr, momentum=0.0, retraction="cayley", normalize_skew=True)
    opt_exp.step()
    opt_cay.step()

    # First-order and second-order terms agree; discrepancy is O(lr^3).
    diff = (w_exp.detach() - w_cay.detach()).norm().item()
    assert diff < 1e-6

    # Zero gradient produces zero update and finite buffers without NaNs.
    w_zero = nn.Parameter(torch.randn(4, 4))
    before = w_zero.detach().clone()
    opt_zero = Pion([w_zero], lr=0.1, normalize_skew=True)
    w_zero.grad = torch.zeros_like(w_zero)
    opt_zero.step()
    torch.testing.assert_close(w_zero.detach(), before)
    assert torch.isfinite(w_zero).all()


def test_pion_fp32_state_skew_symmetry_and_state_dict_roundtrip():
    torch.manual_seed(19)
    w = nn.Parameter(torch.randn(5, 4, dtype=torch.bfloat16))
    opt = Pion([w], lr=0.02, momentum=0.9, normalize_skew=True)
    for _ in range(3):
        w.grad = torch.randn_like(w)
        opt.step()

    st = opt.state[w]
    assert st["m_out"].dtype == torch.float32
    assert st["m_in"].dtype == torch.float32
    torch.testing.assert_close(st["m_out"], -st["m_out"].T, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(st["m_in"], -st["m_in"].T, atol=1e-6, rtol=1e-6)

    # Simulate polluted half-precision checkpoint state; _FP32StateOptimizer restores FP32.
    saved = opt.state_dict()
    for entry in saved["state"].values():
        entry["m_out"] = entry["m_out"].bfloat16()
        entry["m_in"] = entry["m_in"].bfloat16()

    w2 = nn.Parameter(w.detach().clone())
    opt2 = Pion([w2], lr=0.02, momentum=0.9, normalize_skew=True)
    opt2.load_state_dict(saved)
    assert opt2.state[w2]["m_out"].dtype == torch.float32
    assert opt2.state[w2]["m_in"].dtype == torch.float32
    w2.grad = torch.randn_like(w2)
    opt2.step()
    assert torch.isfinite(w2).all()


def test_pion_normalize_skew_scales_generator_norm():
    torch.manual_seed(29)
    w = nn.Parameter(torch.randn(6, 4))
    w_unnorm = nn.Parameter(w.detach().clone())
    g = 1e-4 * torch.randn_like(w)
    w.grad = g.clone()
    w_unnorm.grad = g.clone()

    opt_norm = Pion([w], lr=0.05, momentum=0.0, use_msign=False, normalize_skew=True)
    opt_raw = Pion([w_unnorm], lr=0.05, momentum=0.0, use_msign=False, normalize_skew=False)
    opt_norm.step()
    opt_raw.step()

    delta_norm = (w.detach() - w_unnorm.detach()).norm().item()
    assert delta_norm > 1e-4
    assert math.isfinite(delta_norm)


@pytest.mark.parametrize("group_mode", ["matrix", "headwise", "joint_qk"])
def test_build_optimizer_pion_and_compute_audit(group_mode):
    torch.manual_seed(5)
    cfg = LMConfig(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=24,
    )
    model = build_model(cfg)
    opt = build_optimizer(model, name="pion", lr=1e-2, weight_decay=0.05, group_mode=group_mode, retraction="cayley")
    assert isinstance(opt, HybridOptimizer)
    if group_mode == "matrix":
        assert isinstance(opt.optimizers[0], Pion)
        assert all(g["weight_decay"] == 0.0 for g in opt.optimizers[0].param_groups)
    else:
        assert isinstance(opt.optimizers[0].optimizer, Pion)

    ids = torch.randint(0, 32, (2, 8))
    loss = model(ids, targets=ids.roll(-1, dims=1))["loss"]
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())

    audit = audit_model_cost(cfg)
    assert audit["optimizer_flops_by_name"]["pion"] > audit["optimizer_flops_by_name"]["muonr_hybrid"] > 0


def test_pion_works_with_mup_scaling():
    cfg = LMConfig(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=24,
    )
    model = build_model(cfg)
    model, opt = apply_mup_scaling(model, base_width=8, optimizer_name="pion")
    ids = torch.arange(8)[None]
    before = model.token_embedding.weight.detach().clone()
    model(ids, targets=ids)["loss"].backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, model.token_embedding.weight)
