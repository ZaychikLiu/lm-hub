"""Cost-calibrated, paired micro ablations of composable model mechanisms.

Each ordinary suite varies one categorical mechanism; compound levels such as
Smear+Backout are explicitly bundles, not estimates of their individual effects.
Calibration changes FFN capacity and, for optimizers when needed, model width
as recorded nuisance adjustments. The
AttnRes factorial is deliberately different: its causal contrasts are the twelve
edges changing one bit, not all eight cells against a single reference cell.

These are synthetic reference-implementation measurements. Failed cost matches
remain visible as descriptive rows; triple alignment is never implied by FLOPs
admission alone. Runtime includes real calibration and training for every arm.
"""
from __future__ import annotations

from itertools import product
import math
import time
from typing import Any

from lmhub.protocol.calibrate import calibrate_triple_aligned
from lmhub.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
from .runner import (_calibrate_micro_config, _config, _cpu_run, _json_value,
                     _train, _triple_alignment, make_multitask_dataset)


def _suite(title, axis, description, base, arms, source):
    return dict(title=title, axis=axis, description=description,
                anchor_arm=next(iter(arms)), source_provenance=source,
                base=base, arms=arms)


ABLATION_SUITES: dict[str, dict[str, Any]] = {
    "short_conv_placement": _suite(
        "GDN short convolution", "short_convolution", "Vary convolution placement or operator on the same GDN shell.",
        dict(mixer="gdn", pe="nope", use_short_conv=True, conv_on_q=False, conv_on_k=False, conv_on_v=False),
        {"None": {}, "Q-only": dict(conv_on_q=True), "K-only": dict(conv_on_k=True),
         "K+V": dict(conv_on_k=True, conv_on_v=True),
         "Tied-KV": dict(conv_on_k=True, conv_on_v=True, conv_tie_kv=True),
         "Q+K+V": dict(conv_on_q=True, conv_on_k=True, conv_on_v=True),
         "Dynamic-Conv": dict(conv_on_k=True, conv_on_v=True, use_dynamic_short_conv=True)},
        'Short-convolution placement ablation across Q/K/V projections'),
    "hybrid_ratio": _suite(
        "GDN / GQA layer ratio", "layer_mixers", "Eight fixed layers make 7:1 exact; all layers use NoPE.",
        dict(n_layers=8, pe="nope", hybrid_global_pe="nope"),
        {"Pure GDN": dict(layer_mixers=("gdn",)*8),
         "7:1": dict(layer_mixers=("gdn",)*7+("gqa",)),
         "3:1": dict(layer_mixers=(("gdn",)*3+("gqa",))*2),
         "1:1": dict(layer_mixers=("gdn", "gqa")*4),
         "Pure GQA": dict(layer_mixers=("gqa",)*8)},
        'Inter-layer recurrent/full attention ratio study'),
    "attention_modifiers": _suite(
        "Attention modifier packages", "attention_modifier", "One modifier package at a time; Smear+Backout is a joint package.",
        dict(qk_norm=False, n_heads=4),
        {"Dense GQA": {}, "+QK-Norm": dict(qk_norm=True), "+LearnableSink": dict(learnable_sink=True),
         "+HeadwiseGate": dict(output_gate="headwise"), "+XSA": dict(use_xsa=True),
         "+DiffAttnV2": dict(use_diff_attn_v2=True), "+CanonABCD": dict(canon_abcd=True),
         "+Smear+Backout": dict(use_smear=True, use_backout=True),
         "+PairedHead+KeyOffset": dict(paired_heads=True, key_offset=True),
         "+ISRU-Softcap": dict(logit_softcap=15.0, softcap_mode="isru")}, 'Composable attention modifier mechanisms'),
    "residual_highways": _suite(
        "Residual highways", "residual", "Fixed dense shell and normalization; vary the depth-routing mechanism.", {},
        {**{title: dict(residual=value) for title, value in (
            ("PreNorm", "prenorm"), ("PeriNorm", "perinorm"), ("HC", "hc"), ("mHC", "mhc"),
            ("mHC-lite", "mhc_lite"), ("SimpleHC", "simple_hc"), ("AttnRes", "attnres"),
            ("Block-AttnRes", "block_attnres"), ("MHAR", "mhar"), ("nGPT", "ngpt"), ("MUDD", "mudd"))},
         "Model Carving": dict(carving_gates=True)},
        'Residual highway mechanisms across depth'),
    "attnres_2x2x2_factorial": _suite(
        "AttnRes 2 × 2 × 2 factorial", "attnres_factorial",
        "Eight cells and twelve single-factor edges; anchor deltas alone are not causal main effects.",
        dict(residual="attnres"),
        {f"embed={embed},init={init},separate={separate}":
         dict(attnres_include_embed=embed, attnres_init_mode=init, attnres_separate_sublayers=separate)
         for embed, init, separate in product((True, False), ("zero", "prev_focus"), (True, False))},
        '2x2x2 AttnRes architectural factorial (embedding, init, sublayer separation)'),
    "moe_balancing": _suite(
        "MoE balancing and sharing", "moe_routing_policy", "Fixed expert inventory; Shared-Pool toggles sharing against Aux-Loss.",
        dict(ffn="moe", moe_balance="aux_loss"),
        {"Aux-Loss": {}, "Loss-Free Bias": dict(moe_balance="aux_free"),
         "Quantile Balance": dict(moe_balance="quantile"), "Causal MQB": dict(moe_balance="mqb"),
         "Hash": dict(moe_balance="hash"), "Zero-Expert Top-P": dict(moe_balance="zero_expert_top_p"),
         "Shared-Pool": dict(moe_shared_pool=True),
         "No-ReNorm Softmax": dict(moe_balance="aux_loss", moe_renorm=False)}, 'MoE routing and load-balancing policies'),
    "loop_depth_triple_aligned": _suite(
        "Loop depth and SMELT gaps", "loop_mode", "Two repeats per arm except URM (four, final two differentiated); loop_mode=none executes once. URM is a bundled intervention. Report parameter/cache gaps.",
        dict(loop_repeats=2, huginn_mean=2.0, huginn_sigma=0.0),
        {**{title: dict(loop_mode=value) for title, value in (
            ("Dense (1x)", "none"), ("ABCABC (2x)", "abcabc"), ("Huginn P-R-C (2x)", "prc"),
            ("Ouro Multi-Exit", "ouro"), ("DeepLoop", "deeploop"), ("UT-ACT", "ut_act"),
            ("PLT", "plt"), ("DiscoLoop", "discoloop"))},
         "Untied Depth-Matched Dense (6 layers)": dict(n_layers=6, loop_mode="none"),
         "URM (ConvSwiGLU+TBPTL)": dict(ffn="conv_swiglu", loop_mode="fixed_recursive",
                                        loop_repeats=4, loop_truncate_bptt=2)}, 'Looped-depth mechanism and SMELT alignment study'),
    "optimizer_comparison": _suite(
        "Optimizer comparison", "optimizer", "Optimizer-inclusive IsoFLOP comparison with matched seed, batches and token budget; FFN capacity and bounded model-width changes are recorded nuisance adjustments.", {},
        {title: dict(optimizer=value) for title, value in (
            ("AdamW", "adamw"), ("Muon", "muon_hybrid"), ("NorMuon", "normuon_hybrid"),
            ("Contra→Soft-Muon", "contra_soft_muon"), ("Hyperball", "hyperball_hybrid"),
            ("SSO", "sso_hybrid"), ("SOAP", "soap_hybrid"), ("Dion", "dion_hybrid"),
            ("MARS", "mars_hybrid"), ("PolarAdamW", "polar_adamw"), ("Scion", "scion_hybrid"),
            ("Adam-atan2", "adam_atan2"), ("ANVIL", "anvil_hybrid"),
            ("Streaming-Muon", "streaming_muon"), ("Cautious AdamW", "cautious_adamw"),
            ("GaLore", "galore_hybrid"), ("Lion", "lion"), ("Schedule-Free", "schedule_free"),
            ("Transport-Muon", "transport_muon"), ("MuonR", "muonr_hybrid"),
            ("Echelon", "echelon_hybrid"), ("MuonClip", "muon_clip"),
            ("Cautious Muon", "cautious_muon"), ("AdEMAMix", "ademamix"),
            ("PSGD-Kron", "psgd_kron"), ("Shampoo", "shampoo_hybrid"),
            ("Polar-Express", "polar_express_hybrid"), ("Newton-Muon", "newton_muon"))}, 'Optimizer geometry comparison with cost-calibrated Dense GQA capacity'),
    "linear_families_isoflop": _suite(
        "Linear mixer families", "mixer_mechanism", "Common NoPE shell; QKVO-RoPE is an explicit DeltaNet variant.", dict(pe="nope"),
        {title: dict(mixer=mixer, **options) for title, mixer, options in (
            ("GDN", "gdn", {}), ("Stable GDN-2", "stable_gdn2", {}), ("KDA", "kda", {}), ("DeltaNet", "deltanet", {}),
            ("Stable GDN-2 (D-Clamp)", "stable_gdn2", dict(stable_gdn2_mode="d_clamp")),
            ("Stable GDN-2 (j-Proj)", "stable_gdn2", dict(stable_gdn2_mode="j_proj")),
            ("DeltaNet+QKVO-RoPE", "deltanet", dict(use_qkvo_rope=True)), ("GLA", "gla", {}),
            ("Mamba-2", "mamba2", {}), ("Mamba-3", "mamba3", {}), ("RWKV-7", "rwkv7", {}),
            ("HGRN2", "hgrn2", {}), ("DeltaProduct", "deltaproduct", {}), ("MoM/SSE", "mom", {}),
            ("Comba", "comba", {}), ("GSA2", "gsa2", {}), ("ELU-QKNorm", "elu_qknorm", {}),
            ("TTT-MLP", "ttt_mlp", {}), ("LaCT", "lact", {}))}, 'Linear and fast-weight recurrent mixer mechanisms'),
    "sparse_and_kv_families": _suite(
        "Sparse and KV mixer families", "mixer_mechanism", "Common NoPE shell and disabled QK norm permit valid MLA comparison; IndexCache toggles DSA sharing.",
        dict(pe="nope", qk_norm=False, mla_qk_norm=False),
        {title: dict(mixer=mixer, **options) for title, mixer, options in (
            ("GQA", "gqa", {}), ("MLA", "mla", {}), ("YOCO", "yoco", {}),
            ("HySparse2", "hysparse2", {}), ("DSA", "dsa", {}),
            ("IndexCache", "dsa", dict(dsa_share_indexer=True)), ("NSA", "nsa", {}),
            ("MoBA", "moba", {}), ("QSA", "qsa", {}), ("Seer", "seer", {}),
            ("COBS", "cobs", {}), ("WallAttn", "wall_attn", {}), ("FoX", "fox", {}),
            ("Entmax", "entmax_attn", {}))}, 'Sparse and KV-compressed attention mechanisms'),

    # A common larger compute budget makes integer expert-width calibration
    # resolvable at the same 1.5% tolerance, before observing any training loss.
    "loop_moe_2x2_factorial": _suite(
        "Sparse experts × recurrent depth", "loop_moe_factorial",
        "Dense/MoE × one pass/PRC two repeats, with untied six-layer controls. Width calibration is a recorded nuisance adjustment.",
        dict(d_ff=512, loop_repeats=2, moe_expert_dim=64),
        {"Dense (1x)": {}, "MoE (1x)": dict(ffn="moe"),
         "Dense PRC (2x)": dict(loop_mode="prc"),
         "MoE PRC (2x)": dict(ffn="moe", loop_mode="prc"),
         "Untied Depth-Matched Dense": dict(n_layers=6),
         "Untied Depth-Matched MoE": dict(n_layers=6, ffn="moe")},
        "Factorial sparse-expert and recurrent-depth mechanism controls"),
    "looped_moe_design_space": _suite(
        "Looped expert design space", "loop_moe_design",
        "Paired recurrent expert packages; bundled router, normalization and depth changes are explicitly descriptive.",
        dict(ffn="moe", loop_mode="prc", loop_repeats=2, moe_expert_dim=64),
        {"PRC-MoE (Shared Router)": {},
         "LOOM (Per-Step Router + PostNorm)": dict(moe_loop_router_mode="per_step", moe_post_norm=True),
         "Step-Conditioned Router": dict(moe_loop_router_mode="step_conditioned"),
         "LoopMoE (IterAdaLN)": dict(loop_iter_adaln=True),
         "FOIL": dict(loop_mode="foil"),
         "Shared-Pool PRC-MoE": dict(moe_shared_pool=True),
         "LatentMoE-PRC": dict(ffn="latent_moe"),
         "Ouro-MoE": dict(loop_mode="ouro"),
         "MoR-MoE": dict(loop_mode="mor"),
         "YOCO-U-MoE": dict(loop_mode="yoco_u")},
        "Recurrent sparse-expert routing, normalization and sharing mechanisms"),
    "residual_highways_x_looped_moe": _suite(
        "Residual highways over recurrent experts", "loop_moe_residual",
        "Fixed PRC sparse-expert core; residual routing or the declared Canon convolution package varies.",
        dict(ffn="moe", loop_mode="prc", loop_repeats=2, moe_expert_dim=64),
        {"PreNorm": {}, "DeepLoop": dict(loop_mode="deeploop"),
         "mHC": dict(residual="mhc"), "mHC-lite": dict(residual="mhc_lite"),
         "SimpleHC": dict(residual="simple_hc"),
         "Block-AttnRes (Tied Q)": dict(residual="block_attnres"),
         "Block-AttnRes (Untied Q)": dict(residual="block_attnres", loop_untie_attnres_queries=True),
         "MSAR": dict(residual="msar"), "Canon ABCD": dict(canon_abcd=True)},
        "Residual conditioning and recurrent expert depth study"),
    "cross_axis_hybrid_and_memory_loop_moe": _suite(
        "Hybrid mixers and memory over recurrent experts", "loop_moe_cross_axis",
        "Declared mixer/memory packages over a PRC expert core; Engram one-pass control isolates recurrence.",
        dict(ffn="moe", loop_mode="prc", loop_repeats=2, moe_expert_dim=64,
             pe="nope", qk_norm=False, mla_qk_norm=False),
        {"GQA PRC-MoE": {}, "+SharedKV": dict(loop_share_global_kv=True),
         "KDA+MLA PRC-MoE (+SharedKV)": dict(layer_mixers=("kda", "kda", "kda", "mla"), loop_share_global_kv=True),
         "GDN+DSA PRC-MoE": dict(layer_mixers=("gdn", "gdn", "gdn", "dsa")),
         "Engram + MoE (1x)": dict(memory_aug="engram", loop_mode="none"),
         "Engram + PRC-MoE": dict(memory_aug="engram"),
         "Over-Embedding + PRC-MoE": dict(memory_aug="oe"),
         "PRC-MoE + HeadwiseGate + XSA": dict(output_gate="headwise", use_xsa=True)},
        "Cross-axis hybrid attention, recurrent experts and external memory controls"),
}


def _run_suite(suite_name, *, fast, steps, batch_size, seq_len, width, seed):
    if suite_name not in ABLATION_SUITES:
        raise KeyError(f"Unknown ablation suite {suite_name!r}; choose from {tuple(ABLATION_SUITES)}")
    if width < 16 or width % 4:
        raise ValueError("width must be >=16 and divisible by four")
    if fast:
        batch_size, seq_len = 2, 32
    steps = (3 if fast else 36) if steps is None else steps
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    spec = ABLATION_SUITES[suite_name]
    base = _config("dense_gqa", seq_len, width, vocab_size=32).with_updates(**spec["base"])
    configs = {name: base.with_updates(**{k: v for k, v in options.items() if k != "optimizer"})
               for name, options in spec["arms"].items()}
    step_tokens = batch_size * seq_len
    algorithmic = any(c.ffn in ("moe", "latent_moe") or c.loop_mode == "foil" for c in configs.values())
    cost_mode = "algorithmic" if algorithmic else "executed"
    cost_key = "algorithmic_flops_per_token" if algorithmic else "flops_per_token"
    anchor_audit = audit_model_cost(configs[spec["anchor_arm"]], optimizer_step_tokens=step_tokens)
    if anchor_audit.get("unknown_ops"):
        raise ValueError(f"Cost trace has unknown operations: {sorted(anchor_audit['unknown_ops'])}")
    if not math.isfinite(anchor_audit["flops_per_token"]) or anchor_audit["flops_per_token"] <= 0:
        raise ValueError("invalid audited anchor cost")
    optimizer_suite = suite_name == "optimizer_comparison"
    anchor_optimizer = spec["arms"][spec["anchor_arm"]].get("optimizer", "muon_hybrid")
    anchor_cost = anchor_audit["flops_per_token_by_optimizer"][OPTIMIZER_COST_KEYS[anchor_optimizer]] if optimizer_suite else anchor_audit[cost_key]
    if optimizer_suite:
        anchor_audit = dict(anchor_audit)
        anchor_key = OPTIMIZER_COST_KEYS[anchor_optimizer]
        anchor_audit["optimizer"] = anchor_optimizer
        anchor_audit["optimizer_flops"] = anchor_audit["optimizer_flops_by_name"][anchor_key]
        anchor_audit["theory_flops"] = (anchor_audit["forward_flops"] + anchor_audit["backward_flops"]
                                        + anchor_audit["optimizer_flops"])
        anchor_audit["flops_per_token"] = anchor_cost
        anchor_audit["executed_reference_flops_per_token"] = anchor_cost
        anchor_audit["algorithmic_flops_per_token"] = anchor_audit["algorithmic_flops_per_token_by_optimizer"][anchor_key]
    candidates = []
    # Finish ALL cost-only decisions before validation is evaluated.
    for name, config in configs.items():
        if optimizer_suite and name != spec["anchor_arm"]:
            calibrated, calibration = _calibrate_micro_config(
                config, anchor_cost, optimizer_step_tokens=step_tokens,
                tolerance=0.015, optimizer=spec["arms"][name]["optimizer"], cost_mode=cost_mode)
            calibration["triple_alignment"] = _triple_alignment(
                calibration["audit"], anchor_audit, calibration["matched"])
        elif name == spec["anchor_arm"]:
            # The anchor already has an exact audit and needs no width search.
            calibrated = config
            calibration = dict(matched=True, rel_error=0.0, tolerance=0.015,
                               anchor_flops_per_token=anchor_cost,
                               adjusted_field="moe_expert_dim" if config.ffn in ("moe", "latent_moe") else "d_ff",
                               evaluations=0, audit=anchor_audit, reasons=[],
                               triple_alignment=dict(flops_rel_err=0.0, active_param_ratio=1.0,
                                                     cache_bytes_ratio=1.0, triple_aligned=True))
            field = calibration["adjusted_field"]
            calibration["original_width"] = calibration["calibrated_width"] = getattr(config, field)
        else:
            calibrated, calibration = calibrate_triple_aligned(
                config, anchor_audit, optimizer_step_tokens=step_tokens, tolerance=0.015,
                step=1, min_mult=0.03125, max_mult=16.0, cost_mode=cost_mode)
        calibration["cost_basis"] = "algorithmic_top_k" if algorithmic else "executed_reference"
        candidates.append((name, config, calibrated, calibration))
    data = make_multitask_dataset(vocab_size=32, seq_len=seq_len, n_train=max(64, batch_size),
                                  n_val=16, seed=seed)
    data["metadata"]["probe_loss_weight"] = 4.0
    results = []
    for name, original, config, calibration in candidates:
        optimizer = spec["arms"][name].get("optimizer", "muon_hybrid")
        trained = _train(config, data, optimizer, steps, batch_size, seed, state_tracking=True, preflight_tolerance=0.015,
                         lr_schedule="cosine", lr=3e-3, min_lr=3e-4, probe_loss_weight=4.0)
        audit = calibration["audit"]
        error = calibration["rel_error"]
        results.append({**trained, "arm": name, "factor_settings": spec["arms"][name],
                        "uncalibrated_config": original.to_dict(), "calibration": calibration,
                        "admitted": bool(calibration["matched"] and error <= 0.015 and error <= 0.02),
                        "rel_flops_err": error, "cumulative_flops_err": error,
                        "triple_alignment": calibration["triple_alignment"],
                        "flops_per_token": audit[cost_key],
                        "algorithmic_flops_per_token": audit["algorithmic_flops_per_token"],
                        "executed_reference_flops_per_token": audit["executed_reference_flops_per_token"],
                        "cost_basis": "algorithmic_top_k" if algorithmic else "executed_reference",
                        "comparison_basis": "iso_flops",
                        "params_dense_equiv": audit["params_dense_equiv"],
                        "effective_depth": audit["effective_depth"],
                        "params_total": audit["params_total"], "params_active": audit["params_active"],
                        "params_effective": math.sqrt(audit["params_total"] * audit["params_active"]),
                        "fixed_state_bytes": audit["fixed_state_bytes"],
                        "kv_or_state_bytes_per_token": audit["kv_or_state_bytes_per_token"] + audit["fixed_state_bytes"] / seq_len,
                        "comparison_status": "admitted" if calibration["matched"] and error <= 0.015 and error <= 0.02 else "descriptive_only: cost tolerance not met"})
    anchor = next(row for row in results if row["arm"] == spec["anchor_arm"])
    for row in results:
        row["delta_val_bpb"] = row["val_bpb"] - anchor["val_bpb"]
        row["delta_mqar_acc"] = row["mqar_acc"] - anchor["mqar_acc"]
    contrasts = []
    if suite_name == "attnres_2x2x2_factorial":
        for i, left in enumerate(results):
            for right in results[i + 1:]:
                changed = [key for key in left["factor_settings"]
                           if left["factor_settings"][key] != right["factor_settings"][key]]
                if len(changed) == 1:
                    contrasts.append(dict(factor=changed[0], reference_arm=left["arm"], arm=right["arm"],
                                          delta_val_bpb=right["val_bpb"] - left["val_bpb"],
                                          delta_mqar_acc=right["mqar_acc"] - left["mqar_acc"],
                                          admitted=left["admitted"] and right["admitted"]))
    interaction = None
    if suite_name == "loop_moe_2x2_factorial":
        cells = {row["arm"]: row for row in results}
        interaction = ((cells["MoE PRC (2x)"]["val_bpb"] - cells["MoE (1x)"]["val_bpb"])
                       - (cells["Dense PRC (2x)"]["val_bpb"] - cells["Dense (1x)"]["val_bpb"]))
    return _json_value({"suite": suite_name, **{k: spec[k] for k in
                       ("title", "axis", "description", "anchor_arm", "source_provenance")},
                       "results": results, "single_factor_contrasts": contrasts,
                       "delta_interaction": interaction,
                       "comparison_basis": "iso_flops",
                       "dataset": data["metadata"], "seed": seed, "steps": steps,
                       "batch_size": batch_size, "seq_len": seq_len, "width": width,
                       "preflight_tolerance": 0.015, "cumulative_tolerance": 0.02,
                       "scope": "synthetic mechanism study; calibration width changes are recorded nuisance adjustments"})


def run_ablation_suite(suite_name: str, *, fast: bool = False, steps: int | None = None,
                       batch_size: int = 4, seq_len: int = 64, width: int = 32, seed: int = 42) -> dict:
    """Train all arms on identical synthetic data and report paired anchor deltas."""
    with _cpu_run(seed):
        started = time.perf_counter()
        result = _run_suite(suite_name, fast=fast, steps=steps, batch_size=batch_size,
                            seq_len=seq_len, width=width, seed=seed)
        result["elapsed_seconds"] = time.perf_counter() - started
        return result


def run_all_ablation_suites(*, fast: bool = False, seed: int = 42) -> dict:
    """Run the fourteen suites with one CPU thread and finite-metric validation."""
    with _cpu_run(seed):
        started = time.perf_counter()
        suites = {name: _run_suite(name, fast=fast, steps=None, batch_size=4,
                                  seq_len=64, width=32, seed=seed) for name in ABLATION_SUITES}
        return _json_value({"suites": suites, "fast": fast, "seed": seed,
                            "elapsed_seconds": time.perf_counter() - started})
