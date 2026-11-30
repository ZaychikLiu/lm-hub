# Signed Research Gym (`lmhub/gym/`)

Local JSON-RPC / MCP + HTTP sandboxed experimentation controller backed by SQLite FLOPs accounting and HMAC-SHA256 evidence signing.

## Exposed Tools (`GymController`)

- `list_methods` — list registered presets and discovered plugins
- `audit_candidate` — run fail-closed `FakeTensorMode` cost accounting
- `calibrate_candidate` — match candidate flops/token within `1%` of `dense_gqa`
- `submit_candidate_run` — reserve budget, validate candidate config/package inside `ExecutionSandbox`, sign receipt, and settle SQLite `BudgetLedger`
- `get_budget` — inspect remaining FLOPs and run quota
- `verify_evidence` — authenticate an HMAC-SHA256 `lmhub-gym-evidence-v1` receipt

```bash
python3 -m lmhub gym-demo
```

See [Arena & Gym Docs](../../docs/src/content/docs/arena/gym.md) for security boundaries, sandbox modes (`subprocess_rlimit` / Linux `bwrap`), and disclosure rules.

Submissions execute 1–8 deterministic AdamW steps (default 2), evaluate held-out synthetic byte-token BPB, and check construction, finite gradients, causality, checkpoint restoration, and cost coverage. Receipts disclose the synthetic scope and actual execution optimizer; calibration still uses the frozen protocol optimizer. Training and validation forward costs settle as exact integers under the analytical cost contract. Failed workers retain the full reservation.

Packages may contain `architecture.json` or one `plugin/<name>/` directory with `method.json` and `__init__.py`. AST screening precedes execution. Uploaded plugins are available only to child processes through a temporary `LMHUB_METHOD_PATHS`; the controller never imports them. `none` and `subprocess_rlimit` remain trusted-code modes, not filesystem or network isolation. Linux `bwrap` binds required runtime directories read-only plus a private workspace, without exposing the host root.
