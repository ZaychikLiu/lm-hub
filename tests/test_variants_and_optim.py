"""Causal mixer references, optional model mechanisms, and optimizer geometry."""
import pytest
import torch

from lmhub.models.config import LMConfig
from lmhub.models.lm import ModularLM
from lmhub.models.macro.moe import MoEFFN
from lmhub.models.mixers.attention import flashbias_absorb
from lmhub.models.mixers.linear import neumann_triangular_inverse
from lmhub.models.pe import DroPE
from lmhub.optim.optimizers import build_optimizer, MuonR, stiefel_tangent_projection
from lmhub.optim.precision import rht_protected_reduce, check_v_quant_causality_leak
from lmhub.protocol.compute import audit_model_cost


MIXERS = ('fox fix wall_attn multimax lfm2_conv hysparse2 rwkv7 hgrn2 mamba3 '
          'deltaproduct path mesanet log_linear mom comba rodimus ham cyfa gsa2 kla '
          'cobs entmax_attn gau_relu2 row_l2_attn mova kv_mirror').split()
OPTIMIZERS = ('contra_soft_muon transport_muon muonr_hybrid polar_adamw scion_hybrid '
              'echelon_hybrid adam_atan2 sso_hybrid soap_hybrid dion_hybrid '
              'mars_hybrid lion schedule_free').split()


def tiny(**changes):
    return LMConfig(vocab_size=24, seq_len=7, d_model=16, n_heads=2,
                    n_kv_heads=1, head_dim=8, n_layers=2, d_ff=24,
                    kv_lora_rank=8, q_lora_rank=8, rope_head_dim=4,
                    window_size=3, sparse_block_size=2, sparse_topk=2,
                    chunk_size=3, gsa_num_slots=4, engram_table_size=31,
                    engram_dim=8, pkm_num_keys=4, cartridge_len=3,
                    moe_num_experts=4, moe_top_k=2, moe_expert_dim=16,
                    loop_repeats=2).with_updates(**changes)


def assert_causal(model, ids):
    model.eval()
    with torch.no_grad():
        reference = model(ids)['logits']
        # Test every cut, including within convolution/sparse/chunk boundaries.
        for cut in range(1, ids.shape[1]):
            changed = ids.clone()
            changed[:, cut:] = (changed[:, cut:].flip(-1) + 7) % model.config.vocab_size
            torch.testing.assert_close(model(changed)['logits'][:, :cut],
                                       reference[:, :cut], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('mixer', MIXERS)
def test_mixer_causality_gradients_and_bf16(mixer):
    model = ModularLM(tiny(mixer=mixer))
    ids = torch.arange(14).reshape(2, 7)
    assert_causal(model, ids)
    for autocast in (False, True):
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
            result = model(ids, ids.roll(-1, -1))
        assert result['logits'].shape == (2, 7, 24)
        assert torch.isfinite(result['logits']).all() and torch.isfinite(result['loss'])
        result['loss'].backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert model.token_embedding.weight.grad.abs().sum() > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in model.blocks[0].mixer.parameters())


@pytest.mark.parametrize('mixer', MIXERS)
def test_mixer_fake_tensor_cost_audit(mixer):
    report = audit_model_cost(tiny(mixer=mixer, n_layers=1))
    assert report['zero_real_weight_allocation'] is True
    assert report['unknown_ops'] == {}
    assert report['forward_flops'] > 0 and report['backward_flops'] > 0


FEATURES = [
    {'canon_abcd': True}, {'use_cplm_head': True}, {'use_mtp_heads': 2},
    {'use_smear': True}, {'use_backout': True}, {'use_sps_stream': True},
    {'weight_sparsity_2_4': True}, {'ffn': 'moe', 'moe_shared_pool': True},
    {'ffn': 'moe', 'moe_balance': 'mqb'},
    {'ffn': 'moe', 'moe_balance': 'expert_choice', 'moe_expert_choice_causal': True},
    {'loop_mode': 'ut_act'}, {'loop_mode': 'discoloop'},
    *[{'memory_aug': mode} for mode in ('xgram', 'pkm', 'ple_stem', 'cartridge')],
]


@pytest.mark.parametrize('feature', FEATURES, ids=lambda x: str(x))
def test_optional_feature_execution_is_causal_and_differentiable(feature):
    model = ModularLM(tiny(**feature))
    ids = torch.arange(14).reshape(2, 7)
    assert_causal(model, ids)
    result = model(ids, ids.roll(-1, -1))
    result['loss'].backward()
    assert torch.isfinite(result['loss'])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if feature.get('canon_abcd'):
        assert all(len(block.canon) == 4 for block in model.blocks)
        assert all(p.grad is not None for block in model.blocks for p in block.canon.parameters())
    for flag, attr in [('use_cplm_head', 'copy_head'), ('use_smear', 'smear_gate'),
                       ('use_backout', 'backout'), ('use_sps_stream', 'sps_token')]:
        if feature.get(flag):
            value = getattr(model, attr)
            params = value.parameters() if isinstance(value, torch.nn.Module) else [value]
            assert all(p.grad is not None for p in params)
    if feature.get('use_mtp_heads'):
        assert len(model.mtp_heads) == 2
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mtp_heads.parameters())
    if feature.get('moe_shared_pool'):
        assert model.blocks[0].ffn.experts is model.blocks[1].ffn.experts
        assert model.blocks[0].ffn.router is not model.blocks[1].ffn.router
    if feature.get('memory_aug'):
        assert model.memory is not None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.memory.parameters())
    if feature.get('weight_sparsity_2_4'):
        sparse = [m for m in model.modules() if hasattr(m, 'parametrizations')]
        assert sparse
        for module in sparse:
            assert (module.weight.reshape(-1, 4).count_nonzero(-1) <= 2).all()
            assert module.parametrizations.weight.original.grad is not None


def test_mqb_is_prefix_and_batch_independent():
    moe = MoEFFN(tiny(ffn='moe', moe_balance='mqb'), 0).eval()
    x = torch.randn(2, 7, 16)
    whole = moe(x)[0]
    torch.testing.assert_close(moe(x[:1, :3])[0], whole[:1, :3])


@pytest.mark.parametrize('causal', [False, True])
def test_expert_choice_future_competition_is_explicit(causal):
    moe = MoEFFN(tiny(ffn='moe', moe_balance='expert_choice',
                     moe_expert_choice_causal=causal, moe_top_k=1), 0).eval()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[:, 0] = 1
    x = torch.zeros(1, 7, 16)
    x[0, :, 0] = torch.arange(7.)
    moe(x)
    original = moe.last_dispatch.clone()
    changed = x.clone()
    changed[:, 3:, 0] = -10
    moe(changed)
    if causal:
        torch.testing.assert_close(moe.last_dispatch[:3], original[:3], atol=0, rtol=0)
    else:
        assert not torch.equal(moe.last_dispatch[:3], original[:3])


def test_drope_model_set_step_switches_all_rotary_providers():
    model = ModularLM(tiny(pe='drope', drope_drop_step=3))
    providers = [m for m in model.modules() if isinstance(m, DroPE)]
    assert len(providers) == model.config.n_layers
    model.set_step(2)
    assert all(p.step == 2 and p(7)[1].abs().sum() > 0 for p in providers)
    model.set_step(3)
    for provider in providers:
        cos, sin = provider(7)
        torch.testing.assert_close(cos, torch.ones_like(cos))
        torch.testing.assert_close(sin, torch.zeros_like(sin))
    with pytest.raises(ValueError):
        model.set_step(-1)


@pytest.mark.parametrize('name', OPTIMIZERS)
def test_optimizer_protects_every_role_and_updates(name):
    model = ModularLM(tiny(ffn='moe', mixer='gdn', memory_aug='engram', tie_embeddings=False))
    roles = model.parameter_groups_by_role()
    protected = ('embedding', 'lm_head', 'router', 'norm_1d', 'gate_1d', 'memory_no_wd')
    assert all(roles[role] for role in protected)
    optimizer = build_optimizer(model, name=name, weight_decay=.2)
    owners = {}
    for opt in optimizer.optimizers:
        for group in opt.param_groups:
            for parameter in group['params']:
                assert id(parameter) not in owners
                owners[id(parameter)] = opt, group
    assert set(owners) == {id(p) for p in model.parameters() if p.requires_grad}
    for role in protected:
        for parameter in roles[role]:
            opt, group = owners[id(parameter)]
            assert isinstance(opt, torch.optim.AdamW)
            assert group['weight_decay'] == (0 if role in ('norm_1d', 'gate_1d', 'memory_no_wd') else .2)
    before = model.token_embedding.weight.detach().clone()
    ids = torch.arange(14).reshape(2, 7)
    model(ids, ids.roll(-1, -1))['loss'].backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, model.token_embedding.weight)
    optimizer.load_state_dict(optimizer.state_dict())
    optimizer.zero_grad()
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('shape', [(7, 4), (4, 7)])
def test_muonr_preserves_every_singular_value(shape):
    parameter = torch.nn.Parameter(torch.randn(shape))
    before = parameter.detach().clone()
    spectrum = torch.linalg.svdvals(before)
    optimizer = MuonR([parameter], lr=.1, momentum=0)
    for _ in range(4):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()
        torch.testing.assert_close(torch.linalg.svdvals(parameter), spectrum, atol=1e-5, rtol=1e-5)
    assert not torch.equal(parameter, before)
    with pytest.raises(ValueError):
        MuonR([parameter], weight_decay=.01)


def test_stiefel_projection_has_skew_tangent_product():
    w = torch.linalg.qr(torch.randn(8, 3)).Q
    direction = stiefel_tangent_projection(w, torch.randn_like(w), max_iters=500)
    product = w.T @ direction
    torch.testing.assert_close(product + product.T, torch.zeros_like(product), atol=1e-4, rtol=0)
    assert torch.isfinite(direction).all() and direction.norm() > 0
    with pytest.raises(ValueError):
        stiefel_tangent_projection(2 * w, direction)


def test_rht_reduce_inverse_padding_and_seed_reproducibility():
    xs = [torch.randn(3, 7) for _ in range(3)]
    actual = rht_protected_reduce(xs, mode='fp32', seed=7)
    torch.testing.assert_close(actual, sum(xs), atol=1e-6, rtol=1e-5)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(rht_protected_reduce(xs, seed=19), rht_protected_reduce(xs, seed=19), atol=0, rtol=0)
    with pytest.raises(ValueError):
        rht_protected_reduce([])
    with pytest.raises(ValueError):
        rht_protected_reduce([xs[0], torch.ones(2, 7)])


def test_value_quantization_detects_future_scale_leak():
    report = check_v_quant_causality_leak(torch.randn(1, 7, 4), torch.randn(1, 7, 4),
                                        torch.randn(1, 7, 4), block_size=4)
    assert report['leak_detected']
    assert report['naive_max_abs_diff'] > 0
    assert report['causal_max_abs_diff'] == 0


@pytest.mark.parametrize('size', [1, 3, 7, 16])
def test_neumann_inverse_matches_independent_triangular_solve(size):
    a = torch.randn(2, size, size, dtype=torch.float64).tril(-1) * .2
    identity = torch.eye(size, dtype=a.dtype).expand_as(a)
    expected = torch.linalg.solve_triangular(identity + a, identity, upper=False)
    torch.testing.assert_close(neumann_triangular_inverse(a), expected, atol=1e-12, rtol=1e-12)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert neumann_triangular_inverse(a.bfloat16()).dtype == torch.float32


def test_flashbias_absorption_preserves_scores_and_gradients():
    q, k, u, v = [torch.randn(2, n, d, dtype=torch.float64, requires_grad=True)
                  for n, d in [(5, 4), (7, 4), (5, 2), (7, 2)]]
    q_aug, k_aug = flashbias_absorb(q, k, u, v, scale=.25)
    actual = q_aug @ k_aug.mT
    expected = .25 * (q @ k.mT) + u @ v.mT
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    left = torch.autograd.grad((actual * upstream).sum(), (q, k, u, v), retain_graph=True)
    right = torch.autograd.grad((expected * upstream).sum(), (q, k, u, v))
    for lhs, rhs in zip(left, right):
        torch.testing.assert_close(lhs, rhs)
    with pytest.raises(ValueError):
        flashbias_absorb(q, k, u, v, scale=-1)
