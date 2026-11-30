"""Allocation-free executed-graph FLOPs accounting (one multiply-add = 2 FLOPs).

Activation bytes count produced tensor traffic, not peak live allocator memory.
Unknown arithmetic is surfaced so admission can fail closed rather than silently
substituting a dense-Transformer formula for an unfamiliar architecture.
"""
from __future__ import annotations
from collections import Counter
from typing import Any
import math
import time
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch._subclasses.fake_tensor import FakeTensorMode
from lmhub.models.config import LMConfig


# Analytical update proxies distinguish matrix factorizations and NS iterations.
MUON_OPTIMIZERS = frozenset({
    'muon_hybrid', 'normuon_hybrid', 'sso_hybrid', 'dion_hybrid',
    'contra_soft_muon', 'transport_muon', 'muonr_hybrid', 'polar_adamw',
    'scion_hybrid', 'echelon_hybrid',
})
OPTIMIZER_COST_KEYS = {name: name for name in MUON_OPTIMIZERS}
OPTIMIZER_COST_KEYS.update({name: name for name in ('adamw', 'adam_atan2',
    'cautious_adamw', 'hyperball_hybrid', 'soap_hybrid', 'mars_hybrid',
    'galore_hybrid', 'lion', 'schedule_free')})


LINEAR_MIXERS = frozenset({
        'deltaformer', 'retnet', 'gla', 'deltanet', 'gdn', 'kda', 'gdn2', 'stable_gdn2', 'mamba2', 'mamba3',
        'rwkv7', 'hgrn2', 'deltaproduct', 'path', 'mesanet', 'log_linear', 'elu_linear',
        'elu_norm', 'elu_qknorm', 'gsa', 'ttt_linear', 'ttt_mlp', 'titans', 'lact',
        'mom', 'comba', 'rodimus', 'ham', 'cyfa', 'gsa2', 'kla', 'eda',
        'lightning', 'mlstm',
    })

def _tensors(value):
    return [x for x in tree_flatten(value)[0] if isinstance(x, torch.Tensor)]


class CostLedger(TorchDispatchMode):
    """Count ATen operations without touching tensor values or real storage."""
    ZERO = set('view _unsafe_view reshape transpose t permute contiguous alias detach detach_ expand expand_as squeeze unsqueeze slice select narrow split split_with_sizes unbind chunk as_strided clone copy_ _to_copy to lift_fresh empty empty_like empty_strided zeros zeros_like ones ones_like full full_like new_empty new_zeros new_ones new_full arange scalar_tensor eye rand randn randint uniform_ normal_ fill_ zero_ bernoulli_ tril triu tril_ triu_ masked_fill masked_fill_ where cat stack index index_select gather scatter scatter_ scatter_add scatter_add_ index_put index_put_ index_add index_add_ embedding embedding_dense_backward _local_scalar_dense sym_size size is_same_size eq ne lt le gt ge bitwise_and bitwise_or logical_and logical_and_ logical_or logical_not isnan isinf isfinite nonzero repeat repeat_interleave roll resolve_conj resolve_neg sort_values'.split())
    ZERO.update('device slice_backward select_backward squeeze_ unsqueeze_ squeeze_backward unsqueeze_backward bitwise_not flip constant_pad_nd _assert_async _assert_scalar any all argmax argmin'.split())
    ELEMENT = {'add':1, 'add_':1, 'sub':1, 'sub_':1, 'mul':1, 'mul_':1, 'div':1, 'div_':1, 'true_divide':1, 'neg':1, 'abs':1, 'exp':1, 'exp_':1, 'log':1, 'log2':1, 'expm1':2, 'log1p':2, 'erf':4, 'atan2':4, 'hypot':3, 'silu':4, 'sigmoid':3, 'tanh':6, 'rsqrt':2, 'sqrt':1, 'pow':1, 'square':1, 'reciprocal':1, 'rsub':1, 'floor_divide':1, 'remainder':1, 'softplus':4, 'softplus_backward':5, 'cos':1, 'sin':1, 'relu':1, 'relu_':1, 'clamp':2, 'clamp_min':1, 'clamp_max':1, 'maximum':1, 'minimum':1, 'silu_backward':8, 'sigmoid_backward':3, 'tanh_backward':3, 'threshold_backward':1, 'gelu':8, 'gelu_backward':12, 'lerp':3, 'lerp_':3}
    ZERO.update('diag_embed diagonal diagonal_copy diagonal_backward view_as_real view_as_complex conj _conj mT movedim broadcast_to unflatten flatten unflatten_dense_tensors new_empty_strided resize_ _reshape_alias unfold index_copy index_copy_ nan_to_num _linalg_check_errors _efficientzerotensor'.split())
    ZERO.update('copy view_copy transpose_copy permute_copy slice_copy select_copy squeeze_copy unsqueeze_copy expand_copy reshape_copy t_copy alias_copy detach_copy split_copy split_with_sizes_copy unbind_copy narrow_copy as_strided_copy sum_to_size _copy_from _copy_from_and_resize fill zero sym_numel sym_storage_offset sym_stride set_ _unsafe_view_copy item lift_fresh_copy'.split())
    ELEMENT.update({
        'elu': 4, 'elu_backward': 5, 'logaddexp': 5, 'logaddexp2': 5,
        'addcmul': 3, 'addcmul_': 3, 'addcdiv': 3, 'addcdiv_': 3,
        'fmod': 1, 'trunc': 1, 'floor': 1, 'ceil': 1, 'round': 1,
        'sign': 1, 'sgn': 1, 'hardtanh': 2, 'hardtanh_backward': 2,
        'leaky_relu': 2, 'leaky_relu_backward': 2, 'xlogy': 2,
        'log_sigmoid': 4, 'log_sigmoid_backward': 5,
        'mul_': 1, 'div_': 1, 'sub_': 1, 'neg_': 1, 'abs_': 1,
        'sqrt_': 1, 'rsqrt_': 2, 'exp2': 1, 'log10': 1, 'pow_': 1,
        'rms_norm': 8, '_fused_rms_norm': 8, 'gelu_tanh': 8,
    })

    def __init__(self):
        super().__init__()
        self.matrix_flops = 0
        self.vector_flops = 0
        self.theory_flops = 0
        self.activation_bytes = 0
        self.weight_bytes = 0
        self.op_counts = Counter()
        self.unknown_ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split('::')[-1]
        if name == 'device':
            return func(*args, **kwargs)
        out = func(*args, **kwargs)
        self.op_counts[name] += 1
        ts, outs = _tensors(args), _tensors(out)
        n = sum(t.numel() for t in outs)
        if name not in self.ZERO:
            self.activation_bytes += sum(t.numel() * t.element_size() for t in outs)
        matrix = vector = 0
        # Composite einsum/tensordot/matmul dispatch their constituent ATen
        # matrix operations here; counting the wrapper too would double-count.
        if name in ('mm', 'bmm', 'addmm', 'baddbmm', '_scaled_mm'):
            offset = 1 if name in ('addmm', 'baddbmm') else 0
            a, b = args[offset:offset+2]
            matrix = 2 * math.prod(a.shape[:-1]) * a.shape[-1] * b.shape[-1]
            if offset:
                vector = n
        elif 'scaled_dot_product' in name and 'backward' not in name:
            q, k, v = args[:3]
            tq, tk = q.shape[-2], k.shape[-2]
            causal_index = 4 if 'flash_attention' in name else 5
            causal = kwargs.get('is_causal', args[causal_index] if len(args) > causal_index else False)
            edges = sum(min(i + 1, tk) for i in range(tq)) if causal else tq * tk
            heads = math.prod(q.shape[:-2])
            matrix = 2 * heads * edges * (q.shape[-1] + v.shape[-1])
            vector = 5 * heads * edges
        elif 'scaled_dot_product' in name and 'backward' in name:
            # Fused backward signatures begin grad_out, q, k, v.
            q, k, v = args[1:4]
            tq, tk = q.shape[-2], k.shape[-2]
            causal = kwargs.get('is_causal', False)
            # CPU flash backward has is_causal at position 7.
            if 'cpu' in name and len(args) > 7:
                causal = args[7]
            edges = sum(min(i + 1, tk) for i in range(tq)) if causal else tq * tk
            h = math.prod(q.shape[:-2])
            matrix = 4 * h * edges * (q.shape[-1] + v.shape[-1])
            vector = 9 * h * edges
        elif name == 'convolution':
            x, w = args[:2]
            matrix = 2 * (x.numel() if args[6] else outs[0].numel()) * w.shape[1] * math.prod(w.shape[2:])
            vector = outs[0].numel() if args[2] is not None else 0
        elif name == 'convolution_backward':
            grad, x, w = args[:3]
            base = 2 * (x.numel() if args[7] else grad.numel()) * w.shape[1] * math.prod(w.shape[2:])
            mask = args[10]
            matrix = base * (int(mask[0]) + int(mask[1]))
            vector = grad.numel() if mask[2] else 0
        elif name == 'linalg_solve_triangular':
            a, b = args[:2]
            matrix = math.prod(a.shape[:-2]) * a.shape[-1] ** 2 * (b.shape[-1] if kwargs.get('left', True) else b.shape[-2])
        elif name in ('linalg_cholesky', 'linalg_cholesky_ex', 'cholesky'):
            a = args[0]
            matrix = math.prod(a.shape[:-2]) * a.shape[-1] ** 3 / 3
        elif name == 'cholesky_inverse':
            a = args[0]
            matrix = math.prod(a.shape[:-2]) * 2 * a.shape[-1] ** 3 / 3
        elif name in ('linalg_solve', 'linalg_solve_ex', '_linalg_solve_ex',
                      'linalg_inv_ex', 'inverse'):
            a = args[0]
            dim = a.shape[-1]
            solution = outs[0]
            vector_rhs = name in ('linalg_solve', 'linalg_solve_ex', '_linalg_solve_ex') and (
                args[1].ndim == 1 or args[1].ndim == a.ndim - 1)
            batches = math.prod(solution.shape[:-1] if vector_rhs else solution.shape[:-2])
            matrix = batches * (2 * dim ** 3 / 3) + 2 * dim * solution.numel()
        elif name in ('linalg_lu_factor_ex', 'linalg_lu_factor', '_lu_with_info'):
            a = args[0]
            m, k = a.shape[-2:]
            small = min(m, k)
            matrix = math.prod(a.shape[:-2]) * (m * k * small - small ** 3 / 3)
        elif name == 'linalg_lu_solve':
            a, _, b = args[:3]
            matrix = 2 * a.shape[-1] * outs[0].numel()
        elif name in ('linalg_matrix_exp', 'matrix_exp'):
            a = args[0]
            # Fixed degree-18 Taylor estimate (six products). Scaling/squaring
            # depends on tensor values and cannot be measured with FakeTensor.
            matrix = 12 * math.prod(a.shape[:-2]) * a.shape[-1] ** 3
            vector = 18 * a.numel()
        elif name in ('linalg_qr', 'qr', 'linalg_svd', 'svd', '_linalg_svd', 'linalg_eigh', 'linalg_inv'):
            a = args[0]
            m, k_dim = a.shape[-2], a.shape[-1]
            matrix = math.prod(a.shape[:-2]) * 4 * max(m, k_dim) * (min(m, k_dim) ** 2)
        elif name in ('cumprod', 'logcumsumexp'):
            vector = 2 * ts[0].numel()
        elif name in ('linalg_vector_norm', 'linalg_matrix_norm', 'norm', 'std', 'var', 'var_mean'):
            vector = (5 if name in ('std', 'var', 'var_mean') else 3) * ts[0].numel()
        elif name == 'logsumexp':
            vector = 3 * ts[0].numel() + n
        elif name == 'cumsum':
            vector = ts[0].numel() - ts[0].numel() // max(1, ts[0].shape[args[1]])
        elif 'softmax' in name or name == 'softmin':
            vector = (5 if 'backward' not in name else 4) * (outs[0].numel() if outs else 0)
        elif name == 'log_sigmoid_forward':
            vector = 4 * ts[0].numel()
        elif name in self.ELEMENT:
            vector = self.ELEMENT[name] * n
        elif name in ('sum', 'mean', 'amax', 'amin', 'max', 'min', 'prod', 'argmax', 'argmin', 'topk', 'sort'):
            vector = ts[0].numel() * (2 if name == 'mean' else 1)
        elif name in ('native_layer_norm', 'native_layer_norm_backward', 'native_group_norm', 'native_batch_norm', 'native_batch_norm_backward'):
            vector = ts[0].numel() * (8 if 'backward' not in name else 16)
        elif name in ('nll_loss_forward', 'nll_loss_backward', 'nll_loss2d_forward', 'nll_loss2d_backward'):
            vector = ts[1].numel() * 2
        elif name not in self.ZERO:
            self.unknown_ops[name] += 1
        self.matrix_flops += int(matrix)
        self.vector_flops += int(vector)
        self.theory_flops += int(matrix + vector)
        return out

    def as_dict(self):
        return {key: (dict(value) if isinstance(value, Counter) else value)
                for key, value in vars(self).items() if key in
                ('matrix_flops','vector_flops','theory_flops','activation_bytes','weight_bytes','op_counts','unknown_ops')}


def _optimizer_flops(model, name='adamw'):
    """Analytical update cost; NS uses the smaller Gram dimension, FP32."""
    roles = model.parameter_groups_by_role()
    matrix_ids = {id(p) for p in roles.get('matrix_muon', [])}
    total = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if name in MUON_OPTIMIZERS and id(p) in matrix_ids and p.ndim == 2:
            m, n = sorted(p.shape)
            # Per NS step: XX^T, A^2, polynomial times X; plus vector ops.
            if name in {'muon_hybrid', 'normuon_hybrid'}:
                total += 5 * (4*m*m*n + 2*m*m*m + 3*m*m + 3*m*n) + 10*p.numel()
            elif name == 'muonr_hybrid':
                # Two skew generators, two matrix exponentials, and two-sided
                # transport; use the same degree-18 proxy as the trace ledger.
                total += 6*m*n*(m+n) + 12*(m**3+n**3) + 18*(m*m+n*n) + 10*m*n
            elif name == 'sso_hybrid':
                total += 8 * (4*m*m*n + 2*m*m*m + 3*m*m + 3*m*n) + 8*m*m*n + 20*p.numel()
            else:
                # Reduced SVD plus reconstruction; factorization refreshes are
                # conservatively charged on every optimizer update.
                total += 8*m*m*n + 20*p.numel()
        elif id(p) in matrix_ids and p.ndim == 2 and name in ('soap_hybrid', 'galore_hybrid', 'hyperball_hybrid'):
            m, n = sorted(p.shape)
            # Default-hyperparameter analytical proxies. Refresh factorizations
            # are charged every step, conservatively bounding periodic updates.
            if name == 'soap_hybrid':
                total += 6*m*n*(m+n) + 4*(m**3+n**3) + 30*m*n
            elif name == 'galore_hybrid':
                r = min(8, m)
                total += 4*n*m*m + 4*m*n*r + 20*n*r + 4*m*n
            else:
                total += 5*(4*m*m*n+2*m*m*m+3*m*m+3*m*n)+20*m*n
        elif id(p) in matrix_ids and name in ('cautious_adamw', 'mars_hybrid', 'lion', 'schedule_free'):
            total += {'cautious_adamw': 22, 'mars_hybrid': 23, 'lion': 10, 'schedule_free': 25}[name]*p.numel()
        else:
            total += (18 if name == 'adam_atan2' and id(p) in matrix_ids else 15) * p.numel()
    return int(total)


def audit_model_cost(
    config: LMConfig,
    seq_len: int | None = None,
    batch_size: int = 1,
    optimizer_step_tokens: int | None = None,
) -> dict[str, Any]:
    """Trace actual forward/backward using fake weights, inputs, and gradients.

    When ``optimizer_step_tokens`` is provided (e.g., ``train_batch_size * seq_len``),
    per-step optimizer FLOPs are amortized over the true optimizer step token budget
    even when the FakeTensor trace executes a single-sequence micro-batch.
    Exceptions propagate (calibration/admission must not trust partial traces).
    """
    from lmhub.models.registry import build_model
    start = time.perf_counter()
    config.validate()
    length = config.seq_len if seq_len is None else seq_len
    if length < 1 or batch_size < 1:
        raise ValueError('seq_len and batch_size must be positive')
    if optimizer_step_tokens is not None and optimizer_step_tokens < 1:
        raise ValueError('optimizer_step_tokens must be positive')
    forward, backward = CostLedger(), CostLedger()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(config)
        model.train()
        from lmhub.models.macro.moe import MoEFFN
        discounts = []
        handles = []
        seen_experts = set()
        for module in model.modules():
            if isinstance(module, MoEFFN):
                fraction = (module.num_experts - module.top_k) / module.num_experts
                for expert in module.experts:
                    if id(expert) in seen_experts:
                        continue
                    seen_experts.add(id(expert))
                    for ledger, pre_register, post_register in (
                        (forward, expert.register_forward_pre_hook, expert.register_forward_hook),
                        (backward, expert.register_full_backward_pre_hook, expert.register_full_backward_hook),
                    ):
                        starts = []
                        def start_scope(mod, args, ledger=ledger, starts=starts):
                            starts.append(ledger.matrix_flops)
                        def end_scope(mod, args, output, ledger=ledger, starts=starts, fraction=fraction):
                            discounts.append((ledger.matrix_flops - starts.pop()) * fraction)
                        handles.append(pre_register(start_scope))
                        handles.append(post_register(end_scope))
        tokens = torch.zeros((batch_size, length), dtype=torch.long)
        with forward:
            result = model(tokens, targets=tokens, collect_telemetry=False)
            loss = result.get('loss')
            if loss is None:
                loss = torch.nn.functional.cross_entropy(result['logits'].flatten(0, 1), tokens.flatten())
        with backward:
            loss.backward()
        for handle in handles:
            handle.remove()
        params = model.count_params()
        total_params = sum(p.numel() for p in model.parameters())
        weight_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
        adamw = _optimizer_flops(model, 'adamw')
        muon = _optimizer_flops(model, 'muon_hybrid')
        optimizer_costs = {'adamw': adamw, 'muon_hybrid': muon,
                           'adam_atan2': _optimizer_flops(model, 'adam_atan2')}
        optimizer_costs.update({name: _optimizer_flops(model, name) for name in OPTIMIZER_COST_KEYS})
        plugin_stages = getattr(model, 'plugin_stages', None)
    count = batch_size * length
    opt_tokens = optimizer_step_tokens or count
    f, b = forward.theory_flops, backward.theory_flops
    combined = Counter(forward.op_counts) + Counter(backward.op_counts)
    unknown = Counter(forward.unknown_ops) + Counter(backward.unknown_ops)
    kv_bytes = state_bytes = 0
    cached_layers = set()
    mixers = config.resolved_layer_mixers()
    for layer_idx, step in model.loop.execution_plan():
        kind = mixers[layer_idx]
        mixer = model.blocks[layer_idx].mixer
        heads = getattr(mixer, 'n_heads', config.n_heads)
        dim = getattr(mixer, 'head_dim', config.head_dim)
        if kind in LINEAR_MIXERS:
            copies = {'titans': 2, 'lact': 3, 'ttt_mlp': 3, 'mesanet': 2}.get(kind, 1)
            copies = getattr(mixer, 'num_memories', copies) if kind == 'mom' else copies
            elements = heads * dim * dim * copies
            if kind in {'gsa', 'gsa2'}:
                elements = 2 * heads * config.gsa_num_slots * dim
            state_bytes += 4 * elements
            if config.use_short_conv:
                state_bytes += 4 * heads * dim * max(0, config.conv_kernel_size - 1) * sum((config.conv_on_q, config.conv_on_k, config.conv_on_v))
            continue
        if kind == 'lfm2_conv':
            state_bytes += 4 * config.d_model * max(0, config.conv_kernel_size - 1)
            continue
        if kind == 'yoco' and layer_idx >= config.n_layers // 2:
            # The midpoint cache aliases the final self-decoder KV.
            continue
        share = (config.loop_share_global_kv or config.loop_mode == 'plt') and kind != 'swa'
        if share and layer_idx in cached_layers:
            continue
        cached_layers.add(layer_idx)
        if kind == 'mla':
            kv_bytes += 4 * (mixer.kv_down.out_features + mixer.rope_dim)
        else:
            kv_heads = getattr(mixer, 'n_kv_heads', config.n_kv_heads)
            kv_bytes += (4 if config.kv_equal or kind == 'gva' else 8) * kv_heads * dim
    sparse_discount = sum(discounts)
    algorithmic = max(0, f + b - sparse_discount)
    def parameter_count(*keys, default):
        return next((int(params[k]) for k in keys if k in params), default)
    return dict(plugin_stages=plugin_stages, optimizer_cost_semantics="analytical default-hyperparameter update proxies; periodic factorizations charged each step", matrix_flops=forward.matrix_flops+backward.matrix_flops,
                vector_flops=forward.vector_flops+backward.vector_flops,
                theory_flops=f+b+muon, forward_flops=f, backward_flops=b,
                optimizer_flops=muon, optimizer='muon_hybrid', optimizer_flops_by_name=optimizer_costs,
                flops_per_token=(f+b+muon)/count if opt_tokens == count else (f+b)/count + muon/opt_tokens,
                flops_per_token_by_optimizer={
                    name: (f+b+cost)/count if opt_tokens == count else (f+b)/count + cost/opt_tokens
                    for name, cost in optimizer_costs.items()
                },
                executed_reference_flops_per_token=(f+b+muon)/count if opt_tokens == count else (f+b)/count + muon/opt_tokens,
                algorithmic_flops_per_token=(algorithmic+muon)/count if opt_tokens == count else algorithmic/count + muon/opt_tokens,
                algorithmic_flops_per_token_by_optimizer={name: (algorithmic+cost)/count if opt_tokens == count else algorithmic/count + cost/opt_tokens for name, cost in optimizer_costs.items()},
                sparse_discount_ratio=sparse_discount/max(1, f+b),
                effective_depth=len(model.loop.execution_plan()),
                params_active_non_embedding=parameter_count('params_active_non_embedding', default=total_params),
                optimizer_step_tokens=opt_tokens, forward_flops_per_token=f/count,
                backward_flops_per_token=b/count, matrix_share=(forward.matrix_flops+backward.matrix_flops)/max(1,f+b),
                activation_bytes=forward.activation_bytes+backward.activation_bytes,
                activation_bytes_semantics='sum of produced non-view tensor bytes, not peak memory',
                weight_bytes=weight_bytes, op_counts=dict(combined), unknown_ops=dict(unknown),
                params_total=total_params,
                params_active=parameter_count('params_active','active', default=total_params),
                params_dense_equiv=parameter_count('params_dense_equiv','dense_equiv', default=total_params),
                kv_or_state_bytes_per_token=kv_bytes, fixed_state_bytes=state_bytes,
                state_bytes_semantics='FP32 persistent mixer state per sequence, includes short-convolution history; KV estimate follows executed depth and configured sharing',
                config_fingerprint=config.fingerprint, seq_len=length, batch_size=batch_size,
                zero_real_weight_allocation=True, elapsed_seconds=time.perf_counter()-start,
                forward=forward.as_dict(), backward=backward.as_dict())
