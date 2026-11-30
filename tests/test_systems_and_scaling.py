"""Analytical systems accounting and identifiable synthetic scaling laws."""
from dataclasses import replace
import math

import numpy as np
import pytest

from lmhub.systems.hardware import HARDWARE_CATALOG
from lmhub.systems.kv_cache import ARCHITECTURES, ArchMemoryProfile, compute_cache_bytes, sweep_kv_wall
from lmhub.systems.parallelism import plan_3d_parallelism
from lmhub.systems.roofline import analyze_roofline, linear_vs_full_crossover
from lmhub.systems.serving import simulate_pd_disaggregation, simulate_speculative_decoding
from lmhub.scaling.isoflop import (
    fit_chinchilla_power_law, fit_coupled_nd_law, moe_effective_params,
    verify_scaling_ladder,
)


@pytest.mark.parametrize('hw_id', tuple(HARDWARE_CATALOG))
def test_hardware_specs_and_ridge_points(hw_id):
    assert len(HARDWARE_CATALOG) == len({hw.id for hw in HARDWARE_CATALOG.values()})
    hw = HARDWARE_CATALOG[hw_id]
    assert hw.id == hw_id
    assert hw.memory_gb > 0 and hw.hbm_bw_tb_s > 0 and hw.bf16_tflops > 0
    for precision in ('bf16', 'fp8', 'fp4'):
        peak = getattr(hw, precision + '_tflops')
        assert peak >= 0
        assert getattr(hw, 'ridge_' + precision) == pytest.approx(peak * 1e12 / (hw.hbm_bw_tb_s * 1e12))


@pytest.mark.parametrize('arch', ARCHITECTURES)
def test_cache_layout_exact_counts_and_batch_scaling(arch):
    assert len(ARCHITECTURES) == 12
    p = ArchMemoryProfile(arch_name=arch, n_layers=12, n_heads=8, n_kv_heads=2,
                          d_model=128, head_dim=16, kv_lora_rank=24,
                          rope_head_dim=8, window_size=32)
    length = 64
    full, gqa, mla, state = 2 * 8 * 16 * 2 * length, 2 * 2 * 16 * 2 * length, 32 * 2 * length, 8 * 16**2 * 4
    expected = {
        'mha': (12 * full, 0), 'gqa': (12 * gqa, 0),
        'mqa': (12 * full / 8, 0), 'mla': (12 * mla, 0),
        'gva_kv': (12 * 3 * 16 * 2 * length, 0), 'swa': (12 * gqa / 2, 0),
        'gdn': (0, 12 * state), 'kda': (0, 12 * state),
        'hybrid_3_1_gdn_full': (3 * gqa, 9 * state),
        'hybrid_3_1_kda_mla': (3 * mla, 9 * state),
        'hybrid_5_1_swa_full': (2 * full + 10 * gqa / 2, 0),
        'yoco': (gqa, 6 * state),
    }
    kv, recurrent = expected[arch]
    one, three = compute_cache_bytes(p, length), compute_cache_bytes(p, length, 3)
    assert one['kv_bytes'] == kv
    assert one['recurrent_state_bytes'] == recurrent
    assert one['total_bytes'] == kv + recurrent
    assert one['bytes_per_token_effective'] == (kv + recurrent) / length
    assert three['total_bytes'] == 3 * one['total_bytes']
    assert three.max_concurrency_on_hw('h100_sxm', 14) == one.max_concurrency_on_hw('h100_sxm', 14)
    assert one.max_concurrency_on_hw('h100_sxm', 81) == 0
    replay = compute_cache_bytes(p, length, replay_ssm=True)
    assert replay['kv_bytes'] == kv
    assert replay['recurrent_state_bytes'] == recurrent * length


def test_cache_crossovers_are_actual_equalities():
    result = sweep_kv_wall((1024, 4096), model_scale='7b')
    assert set(result['curves']) == set(ARCHITECTURES)
    profile = ArchMemoryProfile(n_layers=32, d_model=4096, n_heads=32, n_kv_heads=8)
    for pair, crossing in result['crossovers'].items():
        linear, attention = pair.split('_vs_')
        state = compute_cache_bytes(replace(profile, arch_name=linear), 1)['total_bytes']
        slope = compute_cache_bytes(replace(profile, arch_name=attention), 1)['total_bytes']
        assert crossing['equal_seq_len'] * slope == pytest.approx(state)
        first = crossing['first_smaller_seq_len']
        assert first * slope > state
        assert (first - 1) * slope <= state
    assert compute_cache_bytes(replace(profile, arch_name='gdn'), 1)['total_bytes'] == compute_cache_bytes(replace(profile, arch_name='gdn'), 100000)['total_bytes']


def test_roofline_units_residency_and_throughput():
    args = dict(hw_id='h100_sxm', arch='gqa', params_active_b=7, params_total_b=7,
                n_layers=32, n_heads=32, n_kv_heads=4, head_dim=128, seq_len=1024, batch_size=3)
    result = analyze_roofline(**args)
    assert result['prefill_flops'] == 2 * 7e9 * 3 * 1024 + 4 * 3 * 32 * 128 * 32 * (1024 * 1025 / 2)
    assert result['prefill_ai'] == pytest.approx(result['prefill_flops'] / result['prefill_hbm_bytes'])
    assert result['decode_ai'] == pytest.approx(result['decode_flops'] / result['decode_hbm_bytes'])
    assert result['tps_per_user'] * result['tpot_ms'] == pytest.approx(1000)
    assert result['agg_tps'] == pytest.approx(3 * result['tps_per_user'])
    assert result['gqa_tensor_core_eligible']
    assert result['fits_in_hbm']
    oversized = analyze_roofline(**{**args, 'params_total_b': 100})
    assert not oversized['fits_in_hbm'] and oversized['warnings']
    assert oversized['weight_read_bytes'] == result['weight_read_bytes']
    with pytest.raises(ValueError, match='Unsupported precision'):
        analyze_roofline(**{**args, 'hw_id': 'a100_80gb', 'precision': 'fp8'})


def test_illustrative_linear_prefill_crossover_between_8k_and_16k():
    rows = linear_vs_full_crossover(seq_lens=(4096, 8192, 16384, 32768))
    assert not rows[0]['linear_prefill_faster']
    assert rows[2]['linear_prefill_faster'] and rows[3]['linear_prefill_faster']
    first = next(row['seq_len'] for row in rows if row['linear_prefill_faster'])
    assert 8192 <= first <= 16384  # Analytical efficiency assumptions, not a measured result.


@pytest.mark.parametrize('alpha', (0., .25, .8, 1. - 1e-12, 1.))
@pytest.mark.parametrize('gamma', (0, 4))
def test_speculative_tau_is_finite_geometric_sum(alpha, gamma):
    result = simulate_speculative_decoding(alpha, gamma, 4)
    assert result['tau'] == pytest.approx(sum(alpha**i for i in range(gamma + 1)), rel=1e-12)
    assert result['speedup'] * result['relative_step_cost'] == pytest.approx(result['tau'])
    assert result['expert_union'] == 0


@pytest.mark.parametrize('top_k', (2, 8))
def test_moe_speculative_expert_union(top_k):
    result = simulate_speculative_decoding(.8, 3, 2, is_moe=True, moe_top_k=top_k, moe_experts=8)
    expected = 8 * (1 - (1 - top_k / 8)**8)
    baseline = 8 * (1 - (1 - top_k / 8)**2)
    assert result['expert_union'] == pytest.approx(expected)
    assert result['baseline_expert_union'] == pytest.approx(baseline)
    assert result['expert_union_inflation'] == pytest.approx(expected / baseline)
    assert top_k <= baseline <= expected <= 8


def test_pd_prefix_reuse_and_transfer_accounting():
    miss = simulate_pd_disaggregation(128, 32, 0., 3)
    hit = simulate_pd_disaggregation(128, 32, 1., 3)
    assert [r['context_tokens'] for r in hit['turns']] == [128, 288, 448]
    assert [r['prefill_tokens'] for r in hit['turns']] == [128] * 3
    assert hit['total_kv_transfer_bytes'] < miss['total_kv_transfer_bytes']
    assert hit['total_kv_transfer_ms'] == pytest.approx(hit['total_kv_transfer_bytes'] / 400e9 * 1000)
    assert hit['total_kv_transfer_bytes'] == sum(r['kv_transfer_bytes'] for r in hit['turns'])
    for name, strategy in hit['strategies'].items():
        assert strategy['total_latency_ms'] == pytest.approx(sum(r[name + '_ms'] for r in hit['turns']))
        assert strategy['output_tps'] * strategy['total_latency_ms'] == pytest.approx(3 * 32 * 1000)
    recurrent = simulate_pd_disaggregation(128, 32, 1., 3, arch='gdn')
    assert len({row['kv_transfer_bytes'] for row in recurrent['turns']}) == 1
    assert recurrent['total_kv_transfer_bytes'] > 0  # State must transfer even on a prefix hit.


def test_parallel_optimizer_memory_and_ulysses_guardrail():
    args = dict(params_total_b=8, params_active_b=8, n_layers=32, d_model=4096,
                n_heads=32, n_kv_heads=2, seq_len=1024, global_batch_tokens=32768, n_gpus=8)
    adam = plan_3d_parallelism(**args, optimizer='adamw')
    muon = plan_3d_parallelism(**args, optimizer='muon_hybrid')
    assert adam['dp'] == 8
    assert adam['optim_gb'] == pytest.approx(12)
    assert muon['optim_gb'] == pytest.approx(8.4)
    assert adam['total_gb'] - muon['total_gb'] == pytest.approx(3.6)
    assert muon['weights_gb'] == muon['grads_gb'] == 2
    assert 0 < muon['mfu'] <= 1
    warning = plan_3d_parallelism(**args, cp=4, cp_mode='ulysses')
    assert any('CP <= n_kv_heads' in message for message in warning['warnings'])
    valid = plan_3d_parallelism(**args, cp=2, cp_mode='ulysses')
    assert not any('Ulysses' in message for message in valid['warnings'])
    with pytest.raises(ValueError, match='divisible'):
        plan_3d_parallelism(**args, tp=3)


def test_moe_effective_params_and_invalid_inputs():
    assert moe_effective_params(4, 64) == pytest.approx(16)
    assert moe_effective_params(7, 7) == pytest.approx(7)
    for active, total in ((0, 1), (2, 1), (1, math.inf), (math.nan, 2)):
        with pytest.raises(ValueError):
            moe_effective_params(active, total)


@pytest.mark.parametrize('coupled', (False, True))
def test_scaling_fit_recovers_known_law_and_compute_frontier(coupled):
    truth = dict(E=1., A=3., B=4., alpha=.4, beta=.3, G=2. if coupled else 0.)
    def loss(n, d):
        return truth['E'] + truth['A'] * n**-.4 + truth['B'] * d**-.3 + truth['G'] * n**-.4 * d**-.3
    points = [{'N': n, 'D': d, 'loss': loss(n, d)} for n in (2, 8, 32, 128) for d in (3, 12, 48, 192)]
    fit = (fit_coupled_nd_law if coupled else fit_chinchilla_power_law)(points, fixed_E=1.)
    assert fit['r2'] > .999999
    assert fit['mape'] < .001
    for key in ('A', 'B', 'alpha', 'beta') + (('G',) if coupled else ()):
        assert fit[key] == pytest.approx(truth[key], rel=.001)
    np.testing.assert_allclose(fit['predicted_losses'], [p['loss'] for p in points], rtol=1e-5)
    optimum = fit['optimal_allocation'](60000.)
    assert 6 * optimum['N'] * optimum['D'] == pytest.approx(60000.)
    assert optimum['loss'] <= loss(optimum['N'] * 1.1, optimum['D'] / 1.1)
    assert optimum['loss'] <= loss(optimum['N'] / 1.1, optimum['D'] * 1.1)
    assert len(fit['frontier']) == 20
    assert all(a['loss'] > b['loss'] for a, b in zip(fit['frontier'], fit['frontier'][1:]))


def test_scaling_fit_rejects_unidentifiable_data():
    with pytest.raises(ValueError, match='Both N and D'):
        fit_chinchilla_power_law([{'N': 1, 'D': d, 'loss': 2 + 1 / d} for d in range(1, 7)])


def test_scaling_ladder_sorted_compute_spacing_and_loss():
    good = [{'N': 4, 'D': 8, 'loss': 1.}, {'N': 2, 'D': 4, 'loss': 3.}, {'N': 4, 'D': 4, 'loss': 2.}]
    result = verify_scaling_ladder(good)
    assert result['valid'] and result['passed']
    assert result['spacing_ratios'] == [2., 2.]
    assert result['loss_gains'] == [1., 1.]
    for bad in (good[:2], [{'C': c, 'loss': l} for c, l in ((10, 3), (15, 2), (30, 1))],
                [{'C': c, 'loss': l} for c, l in ((10, 3), (20, 3), (40, 1))]):
        assert not verify_scaling_ladder(bad)['valid']
