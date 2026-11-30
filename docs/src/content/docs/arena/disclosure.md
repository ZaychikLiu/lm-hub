---
title: Arena Disclosure Contract
description: L0–L3 human-involvement taxonomy and lmhub-arena-card-v1 disclosure schema.
---

Every entry in `results/arena/*.json` follows `/docs/arena/card.template.json` (`lmhub-arena-card-v1`).

## Human-Involvement Tiers (`L0`–`L3`)

| Tier | Definition |
|---|---|
| `L0` | Purely human-designed & tuned; no LLM search |
| `L1` | Human-directed architecture with LLM coding/editing assistance |
| `L2` | Co-designed / iterative search with autonomous coding agents under human review |
| `L3` | Autonomous research loop inside isolated Gym/sandbox environment from specification to submission |

See `results/arena/attnres_canon.json` and `results/arena/loop_urm.json` for concrete examples inspectable interactively inside Observatory `#arena`.
