# Signed Research Gym (`lmhub/gym/`)

LM Hub provides an isolated autonomous-research harness (`GymController`) designed for AI agents running bounded architectural experiments under strict compute and fairness guardrails.

## Guarantees

1. **Hard Compute Budget Envelopes**: Agents reserve FLOPs quotas before executing candidates (`get_budget`, `submit_candidate_run`). Over-budget runs are rejected cleanly.
2. **Protocol Parity Pre-Check**: Candidate configurations cannot alter the tokenizer, dataset split, evaluation points, or baseline tolerances.
3. **HMAC-Signed Evidence Bundles**: Completed runs emit cryptographically verifiable receipts (`verify_evidence`) binding `config_fingerprint`, `protocol_fingerprint`, step telemetry, and check status.

## Smoke Verification

```bash
python3 -m lmhub gym-demo
```
