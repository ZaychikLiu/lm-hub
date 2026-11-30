# Engineering Playbook (7 Principles & 31 Rules)

LM Hub encodes seven design principles and thirty-one empirical stability rules into both automated tests and the Observatory's `#docs` reader (`lmhub/experiments/export_data.py`).

## Seven Design Principles

1. **Memory Capacity Before Perplexity**: Pair language modeling loss with associative recall (`MQAR`) and induction tasks.
2. **Hybrid Recurrent & Global Attention**: Quantify retrieval accuracy alongside fixed-state and KV byte footprints.
3. **Fair Sparse & Recurrent Comparisons**: Align compute, active/effective parameters, KV storage, and throughput together.
4. **Observe Numerical Stability**: Monitor max attention logits, entropy, tail `NLL P99`, and recurrent drift continuously.
5. **Separate Optimizer Roles**: Apply orthogonalized matrix optimizers (`Muon`, `NorMuon`, `Hyperball`) strictly to 2D hidden matrices; keep embeddings, norms, and routers on role-appropriate schedules.
6. **Serving-Aware Architecture Choices**: Weigh HBM bandwidth, TP/EP communication, prefill/decode intensity, and prefix caching early.
7. **Reproducible Evidence**: Freeze protocols, fingerprint configs/sources, enforce compute tolerances, and state failure boundaries candidly.

See the interactive searchable rule table inside **Observatory -> 06 Docs & Playbook -> 31 Engineering Rules** for all 31 domain-tagged failure modes and verification rules (including symmetric erase & decay-constrained writes for $O(\sqrt{T})$ linear state bounds, static carving vs batched early-exit utilization, and pretokenization normalization + `int64` pair counting in tokenizers).
