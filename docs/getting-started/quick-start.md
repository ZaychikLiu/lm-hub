# Quick Start

LM Hub runs cleanly on both CPU workstations (for unit verification, cost auditing, and deterministic IsoFLOP / systems experiments) and GPU clusters.

## 1. Install

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git
cd lm-hub
pip install -e ".[dev]"
```

Run the full test suite to verify your installation:

```bash
python3 -m pytest -q
```

## 2. Inspect Presets & Plugin Contracts

```bash
python3 -m lmhub list
python3 -m lmhub audit --preset hybrid_kda_mla_3_1
python3 -m lmhub audit --preset attnres_full_canon_abcd
python3 -m lmhub plugins --audit
```

## 3. Run Calibration, Parity, Scaling & Systems Tools

```bash
python3 -m lmhub calibrate --preset moe_aux_free
python3 -m lmhub parity --preset gdn
python3 -m lmhub mup-check --preset dense_gqa
python3 -m lmhub roofline --hw h100_sxm --arch gqa --seq-len 8192
python3 -m lmhub parallelism --params-total 671 --params-active 37 --n-gpus 64
python3 -m lmhub bench --fast
```

## 4. Export Observatory Telemetry & Launch the Web UI

```bash
python3 -m lmhub export-site --out-dir website/src/data
cd website
npm install
npm run typecheck && npm run build
npm run preview
```

Open `http://127.0.0.1:4173` in your browser to explore the six-tab Observatory (`#results`, `#leaderboard`, `#ablations`, `#scaling`, `#atlas`, `#docs`).
