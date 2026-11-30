"""Private child-process entry point for bounded synthetic research checks."""
from __future__ import annotations

GATES = ("construction", "numerical", "causal", "checkpoint", "cost_coverage")


def main(stage):
    import io
    import json
    import math
    from pathlib import Path
    import torch
    from lmhub.models.registry import build_model, get_preset
    from lmhub.optim.optimizers import build_optimizer
    from lmhub.protocol.spec import Protocol
    from lmhub.protocol.audit import build_run_audit
    from .server import GymController

    torch.set_num_threads(1)
    request = json.loads(Path("request.json").read_text())
    args = request["arguments"]
    protocol = Protocol(**request["protocol"])
    torch.manual_seed(protocol.seed)
    steps = args.get("steps", 2)
    gates = args.get("validate_gates", list(GATES))
    if stage == "prepare":
        controller = GymController(protocol=protocol)
        try:
            original = controller._config(args)
            if Path("architecture.json").exists():
                if json.loads(Path("architecture.json").read_text()) != original.to_dict():
                    raise ValueError("packaged architecture differs from configuration")
            config, report = controller._calibrate(original)
        finally:
            controller.close()
        cost = report["audit"]
        # Training deliberately uses AdamW on one sequence per step. Calibration
        # retains the frozen protocol optimizer; execution costs use the actual one.
        training = int(cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"])
        validation_forwards = 1 + 2 * ("causal" in gates) + 2 * ("checkpoint" in gates)
        charge = steps * training + validation_forwards * int(cost["forward_flops"])
        audit = build_run_audit(config, protocol, cost, {"benchmark_complete": False,
            "dataset": "deterministic synthetic byte-token split", "execution_optimizer": "adamw",
            "training_steps": steps, "training_tokens": steps * config.seq_len,
            "validation_forward_passes": validation_forwards})
        prepared = {"config": config.to_dict(), "calibration": report, "audit": audit,
                    "charged_flops": charge}
        Path("prepared.json").write_text(json.dumps(prepared, allow_nan=False))
        return
    if stage != "train":
        raise ValueError("unknown worker stage")
    prepared = json.loads(Path("prepared.json").read_text())
    values = dict(prepared["config"])
    name = values.pop("name")
    values.pop("description", None)
    config = get_preset(name, **values)
    model = build_model(config)
    optimizer = build_optimizer(model, name="adamw", lr=protocol.lr,
                                weight_decay=protocol.weight_decay, betas=protocol.betas, eps=protocol.eps)
    # Token IDs 0..255 each stand for one byte; dev_bpb has a literal byte denominator.
    generator = torch.Generator().manual_seed(protocol.seed + 1)
    data = torch.randint(min(256, config.vocab_size), (steps + 1, config.seq_len + 1), generator=generator)
    losses = []
    model.train()
    for row in data[:steps]:
        optimizer.zero_grad(set_to_none=True)
        result = model(row[:-1][None], targets=row[1:][None], collect_telemetry=False)
        loss = result["loss"]
        assert bool(torch.isfinite(loss)), "nonfinite training loss"
        loss.backward()
        assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None), "nonfinite gradient"
        optimizer.step()
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters()), "nonfinite weights"
        losses.append(float(loss.detach()))
    model.eval()
    x, y = data[-1:, :-1], data[-1:, 1:]
    with torch.no_grad():
        evaluation = model(x, targets=y, collect_telemetry=False)
        ce = torch.nn.functional.cross_entropy(evaluation["logits"].float().reshape(-1, config.vocab_size), y.reshape(-1))
        dev_bpb = float(ce) / math.log(2)
        assert math.isfinite(dev_bpb)
        if "causal" in gates:
            original = model(x, targets=y, collect_telemetry=False)["logits"]
            changed = x.clone()
            midpoint = config.seq_len // 2
            changed[:, midpoint:] = (changed[:, midpoint:] + 1) % config.vocab_size
            altered = model(changed, targets=y, collect_telemetry=False)["logits"]
            torch.testing.assert_close(original[:, :midpoint], altered[:, :midpoint], atol=1e-5, rtol=1e-5)
        if "checkpoint" in gates:
            checkpoint = io.BytesIO()
            torch.save(model.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored = build_model(config)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            restored.eval()
            before = model(x, targets=y, collect_telemetry=False)["logits"]
            after = restored(x, targets=y, collect_telemetry=False)["logits"]
            torch.testing.assert_close(before, after, atol=0, rtol=0)
    if "cost_coverage" in gates:
        assert not prepared["calibration"]["audit"]["unknown_ops"], "uncovered operations"
    result = {"steps": steps, "train_losses": losses, "dev_bpb": dev_bpb,
              "dev_bytes": config.seq_len, "optimizer": "adamw", "gates": {g: True for g in gates},
              "benchmark_complete": False}
    Path("result.json").write_text(json.dumps(result, allow_nan=False))
