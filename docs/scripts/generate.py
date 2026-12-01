"""Regenerate synchronized Starlight docs, SVG result charts, and README summary blocks.

    python3 docs/scripts/generate.py           # write generated files & sync READMEs
    python3 docs/scripts/generate.py --check   # exit 1 if anything is out of date or EN/ZH parity drifts
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/src/data"
DOCS = ROOT / "docs/src/content/docs"
ASSETS = ROOT / "docs/public/charts"
OBSERVATORY_URL = "https://zaychikliu.github.io/lm-hub/"
SITE = OBSERVATORY_URL
DOCS_SITE = "https://zaychikliu.github.io/lm-hub/docs/"

FAMILY_ORDER = [
    "baseline",
    "linear",
    "sparse",
    "hybrid",
    "kv_friendly",
    "looped",
    "residual",
    "moe",
    "memory",
    "others",
]

FAMILY_TITLES = {
    "baseline": ("Baseline", "稠密基线", "#5E6268"),
    "linear": ("Linear / SSM", "线性 / 状态空间", "#416590"),
    "sparse": ("Sparse", "稀疏注意力", "#935661"),
    "hybrid": ("Hybrid", "混合架构", "#A85C49"),
    "kv_friendly": ("KV-Friendly", "KV 高效", "#3F6F65"),
    "looped": ("Looped", "循环深度", "#6F5D88"),
    "residual": ("Residual", "残差通道", "#2F3C62"),
    "moe": ("MoE", "混合专家", "#52598C"),
    "memory": ("Memory", "外部记忆", "#8F5E38"),
    "others": ("Modifiers & PE", "位置与修饰算子", "#84621C"),
}


SUITE_ZH_DESCRIPTIONS = {
    "short_conv_placement": "在同一 GDN 骨架上仅改变短卷积位置或算子（Q/K/V/输出投影与动态门控）。",
    "hybrid_ratio": "固定 8 层全使用 NoPE，使 7:1 混合比例精确落地。",
    "attention_modifiers": "每次仅加入单一注意力修饰包；Smear+Backout 作为联合包测试。",
    "residual_highways": "固定稠密骨架与归一化，对比不同深度残差通道机制。",
    "attnres_2x2x2_factorial": "8 个析因单元与 12 条单因子边；相对锚点差值不等同于主效应因果。",
    "moe_balancing": "固定专家容量；在 Aux-Loss 基线上切换无辅助损失与共享专家池。",
    "loop_depth_triple_aligned": "固定 4 物理层参数预算，沿等效深度 R 与三重对齐维度扫描循环策略。",
    "moe_routing_policy": "固定专家容量与路由策略对照。",
    "optimizer_comparison": "固定 Dense GQA 骨架，在等预算下对照核心矩阵与一阶优化器。",
    "linear_families_isoflop": "在等 FLOPs 约束下横向比较主要线性注意力与状态空间家族。",
    "sparse_and_kv_families": "在等算力约束下横向比较稀疏注意力、MLA、TPA 与跨层 KV 共享机制。",
    "looped_moe_design_space": "探索循环深度与混合专家正交组合的设计空间及三重对齐边界。",
    "loop_moe_2x2_factorial": "循环步数、MoE 路由共享与激活参数的 2x2 析因对照。",
    "residual_highways_x_looped_moe": "在循环 MoE 骨架上交叉测试残差通道机制。",
    "cross_axis_hybrid_and_memory_loop_moe": "跨轴测试混合层比例、外部记忆与循环 MoE 的协同与干扰效应。",
    "moe_residual_240tpp": "在 240 TPP 高令牌比例与等 FLOPs 预算下对比 MoE 骨架上的残差通道设计。",
    "canon_shortconv_ablation": "对照位置化 Canon ABCD 卷积与短卷积（包括输出投影卷积及动态门控）对线性/注意力的收益。",
    "pe_longctx_ablation": "在固定骨架与等 FLOPs 约束下，对比 RoPE、iRoPE、SSMax、YaRN mscale 与 NoPE 的长上下文位置外推表现。",
    "norm_ffn_ablation": "在等 FLOPs 约束下对比 RMSNorm、GatedNorm 与 SwiGLU、ReLU²、SiTU-GLU、PowLU 等归一化与前馈组合。",
    "precision_kv_quant_ablation": "对照 FP32、FP8、MXFP8、MXFP4+RHT、NVFP4 与因果 KV 量化对输出失真、饱和率及困惑度的影响。",
    "optimizer_pion_horizon_ablation": "在等步数与不同训练时程下对比 Pion 保谱正交优化器与 MuonH、Muon 及 AdamW 的收敛与权重范数轨迹。",
}

VERDICT_ZH = {
    "verified": "已验证",
    "mechanism_demonstrated": "机制已验证",
    "mixed": "结果分化",
    "inconclusive": "尚无定论",
    "refuted": "已证伪",
}


def load_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def clean_cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def zoo_page(atlas: dict, *, zh: bool) -> str:
    presets = atlas["presets"]
    by_family: dict[str, list[dict]] = {f: [] for f in FAMILY_ORDER}
    for p in presets:
        by_family.setdefault(p["family"], []).append(p)

    sections: list[str] = []
    for fam in FAMILY_ORDER:
        items = sorted(by_family.get(fam, []), key=lambda x: x["name"])
        if not items:
            continue
        en_name, zh_name, _ = FAMILY_TITLES[fam]
        heading = f"{zh_name} (`{fam}`, {len(items)})" if zh else f"{en_name} (`{fam}`, {len(items)})"
        if zh:
            lines = [
                f"## {heading}\n",
                "| 预设 (`id`) | 层级 | 核心轴 (`mixer` / `pe` / `residual` / `ffn` / `loop`) | 关键机制 | arXiv |",
                "|---|---|---|---|---|",
            ]
        else:
            lines = [
                f"## {heading}\n",
                "| Preset (`id`) | Tier | 5-Axis Spec (`mixer` / `pe` / `residual` / `ffn` / `loop`) | Key Mechanism | arXiv |",
                "|---|---|---|---|---|",
            ]
        for p in items:
            cs = p["config_summary"]
            tier = clean_cell(p.get("tier") or "study")
            axes = f"`{cs['mixer']}` / `{cs['pe']}` / `{cs['residual']}` / `{cs['ffn']}` / `{cs['loop_mode']}`"
            raw_id = str(p["arxiv_id"]).removeprefix("arXiv:").strip() if p.get("arxiv_id") else ""
            ref = f"[arXiv:{raw_id}](https://arxiv.org/abs/{raw_id})" if raw_id else "—"
            lines.append(f"| [`{p['name']}`]({OBSERVATORY_URL}#atlas?preset={p['name']}) ({clean_cell(p['title'])}) | `{tier}` | {axes} | {clean_cell(p['tagline'])} | {ref} |")
        sections.append("\n".join(lines))

    if zh:
        header = f"""---
title: 模型预设目录（{len(presets)} 个架构）
description: 按 {len(by_family)} 大家族分类的 {len(presets)} 个规范五轴架构预设清单。
---

本页由 `website/src/data/research_atlas.json` 自动生成，覆盖全部 **{len(by_family)} 个架构家族、{len(presets)} 个规范预设**。在[观测台图谱]({SITE}#atlas)可按家族筛选、预览架构图或载入五轴设计器。

"""
    else:
        header = f"""---
title: Model Zoo ({len(presets)} Presets)
description: Complete catalog of {len(presets)} five-axis architecture presets across {len(by_family)} families.
---

Auto-generated from `website/src/data/research_atlas.json`, covering all **{len(by_family)} architecture families and {len(presets)} canonical presets**. Inspect diagrams, cost audits, and side-by-side curves in the [Interactive Atlas]({SITE}#atlas).

"""
    return header + "\n\n".join(sections) + "\n"


def leaderboard_page(bench: dict, atlas: dict, *, zh: bool) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_family = {p["name"]: p["family"] for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")
    has_fairness = any(isinstance(r.get("fairness"), dict) for r in runs)

    if zh:
        cols = "| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR 召回 ↑ | 归纳 ↑ | 激活参数 | 状态/KV/tok | 算力误差 |"
        sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"
        if has_fairness:
            cols += " 公平准入 |"
            sep += "---|"
        rows = [cols, sep]
    else:
        cols = "| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params | State/KV/tok | FLOPs Err |"
        sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"
        if has_fairness:
            cols += " Fairness |"
            sep += "---|"
        rows = [cols, sep]
    for rank, r in enumerate(runs, 1):
        fam = preset_family.get(r["preset"], "others")
        d_bpb = r["val_bpb"] - base["val_bpb"]
        state_str = f"{int(r['kv_or_state_bytes_per_token'])} B/tok · {int(r['fixed_state_bytes'])} B"
        row = (
            f"| {rank} | [`{r['preset']}`]({OBSERVATORY_URL}#results?run={r['preset']}) | `{fam}` | {r['val_bpb']:.3f} | {d_bpb:+.3f} | "
            f"{100 * r['mqar_acc']:.1f}% | {100 * r['induction_acc']:.1f}% | "
            f"{int(r['params_active']):,} | {state_str} | {100 * r['rel_flops_err']:.2f}% |"
        )
        if has_fairness:
            f_verdict = clean_cell((r.get("fairness") or {}).get("badge", "—"))
            row += f" `{f_verdict}` |"
        rows.append(row)

    if zh:
        return f"""---
title: T0 IsoFLOP 排行榜（{len(runs)} 条运行）
description: 同构计算预算、统一数据与双指标（Val BPB + MQAR）的 T0 微型基准排行榜。
---

:::note
以下全部运行属于 **T0 Micro-CPU Reference（60 步、合成序列，非大规模 GPU 50B 训练结果）**，仅用于在同一算力锚点下对比结构机制表现与数值稳定性。
:::

所有运行以 `dense_gqa` 为算力锚点（`{round(bench['isoflop']['anchor_flops_per_token']):,}` FLOPs/tok），预检误差均小于 1%、累计误差小于 2%，并同步报告三维度对齐参数。图表示意图见 [SVG 图表](/lm-hub/docs/charts/isoflop-results-zh.svg)，交互回放见[排行榜页面]({SITE}#leaderboard)。

{chr(10).join(rows)}
"""
    return f"""---
title: T0 IsoFLOP Leaderboard ({len(runs)} Runs)
description: Compute-matched T0 Micro-CPU benchmark rankings combining Val BPB, MQAR recall, induction, and triple alignment.
---

:::note
**Tier disclosure:** All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks)** and demonstrate protocol fairness and architectural mechanism behavior—not large-scale GPU pretraining.
:::

Every run is calibrated against `dense_gqa` (`{round(bench['isoflop']['anchor_flops_per_token']):,}` FLOPs/token, &lt; 1% preflight, &lt; 2% cumulative FLOPs error). See the [SVG chart](/lm-hub/docs/charts/isoflop-results-en.svg) and [interactive leaderboard & replay]({SITE}#leaderboard).

{chr(10).join(rows)}
"""


def labs_page(bench: dict, *, zh: bool) -> str:
    raw = bench["conjectures"]["labs"]
    labs = list(raw.values()) if isinstance(raw, dict) else list(raw)

    if zh:
        rows = [
            "| 编号 | 分类 | 标题 | CLI 运行命令 | 结论 |",
            "|---|---|---|---|---|",
        ]
    else:
        rows = [
            "| ID | Category | Title | CLI Flag | Verdict |",
            "|---|---|---|---|---|",
        ]
    for lab in labs:
        cmd = f"`python3 -m lmhub conjectures --lab {lab['id']}`"
        title_text = clean_cell(lab.get("zh_title", lab["title"])) if zh else clean_cell(lab["title"])
        raw_verdict = str(lab["verdict"])
        verdict_text = clean_cell(VERDICT_ZH.get(raw_verdict, raw_verdict)) if zh else clean_cell(raw_verdict)
        rows.append(
            f"| [`{lab['id']}`]({OBSERVATORY_URL}#ablations?lab={lab['id']}) | `{clean_cell(lab['category'])}` | {title_text} | {cmd} | {verdict_text} |"
        )

    if zh:
        return f"""---
title: 假设验证实验室（{len(labs)} 项）
description: 可由 CLI 单独触发并复现的 {len(labs)} 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图]({SITE}#ablations)）：

```bash
python3 -m lmhub conjectures --all
```

{chr(10).join(rows)}
"""
    return f"""---
title: Verification Labs ({len(labs)} Labs)
description: Complete index of {len(labs)} deterministic hypothesis-testing labs runnable individually via CLI.
---

Run all {len(labs)} labs deterministically on CPU, or inspect interactive visualizations in the [Observatory Ablations & Labs view]({SITE}#ablations):

```bash
python3 -m lmhub conjectures --all
```

{chr(10).join(rows)}
"""


def ablations_page(bench: dict, *, zh: bool) -> str:
    raw = bench["ablations"]["suites"]
    suites = list(raw.values()) if isinstance(raw, dict) else list(raw)
    title = f"消融实验（{len(suites)} 组）" if zh else f"Ablation Suites ({len(suites)} Suites)"
    intro = ("本页直接读取导出的基准数据。合成任务用于机制验证；宽度校准属于需记录的干扰变量，不能据此推断规模训练排名。"
             if zh else "Generated directly from the benchmark export. Synthetic tasks probe mechanisms; width calibration is a recorded nuisance adjustment and does not establish rankings at scale.")
    sections = [f"---\ntitle: {title}\ndescription: {title}\n---\n\n{intro}\n"]
    for suite in suites:
        sid = suite["suite"]
        desc = suite.get("zh_description") or SUITE_ZH_DESCRIPTIONS.get(sid, suite["description"]) if zh else suite["description"]
        rows = [f"## [{sid}]({OBSERVATORY_URL}#ablations?suite={sid})\n",
                clean_cell(desc), "",
                f"`axis={suite['axis']}` · `anchor={suite['anchor_arm']}` · `comparison={suite['comparison_basis']}`",
                f"`steps={suite['steps']}` · `seed={suite['seed']}` · `preflight={suite['preflight_tolerance']:.1%}` · `cumulative={suite['cumulative_tolerance']:.1%}`", "",
                "| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |" if zh else "| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |",
                "|---|---:|---:|---:|---:|---|"]
        for row in suite["results"]:
            rows.append(f"| `{clean_cell(row['arm'])}` | {row['val_bpb']:.4f} | {row['mqar_acc']:.2%} | {row['rel_flops_err']:.2%} | {row['cumulative_flops_err']:.2%} | {row['admitted']} |")
        sections.append("\n".join(rows))
    return "\n\n".join(sections) + "\n"


def playbook_page(atlas: dict, *, zh: bool) -> str:
    timeline = atlas["design_timeline"]
    rules = atlas["engineering_rules"]

    if zh:
        p_rows = ["| 阶段 | 原则 | 规范摘要 |", "|---:|---|---|"]
        for item in timeline:
            p_rows.append(f"| {item['stage']} | {clean_cell(item['zh_title'])} | {clean_cell(item['zh_rule'])} |")
        r_rows = ["| # | 领域 | 常见失效模式 | 工程验证规范 |", "|---:|---|---|---|"]
        for r in rules:
            r_rows.append(
                f"| {r['rank']} | {clean_cell(r.get('zh_domain', r['domain']))} | "
                f"{clean_cell(r.get('zh_pitfall', r['pitfall']))} | {clean_cell(r.get('zh_rule', r['rule']))} |"
            )
        return f"""---
title: 工程规范与稳定训练手册（{len(rules)} 条规则）
description: 涵盖 7 项设计准则与 {len(rules)} 条可执行数值、系统与公平性规则。
---

## 7 项核心设计原则

{chr(10).join(p_rows)}

## {len(rules)} 条验证规则

{chr(10).join(r_rows)}
"""
    p_rows = ["| Stage | Principle | Summary Rule |", "|---:|---|---|"]
    for item in timeline:
        p_rows.append(f"| {item['stage']} | {clean_cell(item['title'])} | {clean_cell(item['rule'])} |")
    r_rows = ["| # | Domain | Failure Mode | Verification Rule |", "|---:|---|---|---|"]
    for r in rules:
        r_rows.append(
            f"| {r['rank']} | {clean_cell(r['domain'])} | {clean_cell(r['pitfall'])} | {clean_cell(r['rule'])} |"
        )
    return f"""---
title: Engineering Playbook ({len(rules)} Rules)
description: Seven core benchmark principles and {len(rules)} executable verification & stability rules.
---

## 7 Core Principles

{chr(10).join(p_rows)}

## {len(rules)} Verification Rules

{chr(10).join(r_rows)}
"""


def render_svg_chart(bench: dict, atlas: dict, *, zh: bool) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_meta = {p["name"]: p for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")

    width, top, row_h = 960, 98, 28
    height = top + len(runs) * row_h + 44
    label_x, bpb_left, bpb_right = 216, 232, 540
    mqar_left, mqar_right = 665, 865

    bpbs = [r["val_bpb"] for r in runs]
    bpb_lo = max(0.0, min(bpbs) - 0.15)
    bpb_hi = max(bpbs) + 0.15

    def map_bpb(v: float) -> float:
        return bpb_left + ((v - bpb_lo) / max(1e-6, bpb_hi - bpb_lo)) * (bpb_right - bpb_left)

    def map_mqar(v: float) -> float:
        return mqar_left + max(0.0, min(1.0, v)) * (mqar_right - mqar_left)

    title = (
        f"T0 IsoFLOP 微型参考基准（{len(runs)} 条等算力运行 · 60 步）"
        if zh
        else f"T0 IsoFLOP Micro-CPU Reference ({len(runs)} Compute-Matched Runs · 60 Steps)"
    )
    sub = (
        "同步汇报验证 BPB（越短越好）与 MQAR 关联召回（越长越好）· 算力锚点：dense_gqa"
        if zh
        else "Dual Evaluation: Val BPB (lower/shorter is better) + MQAR Recall (higher is better) · Anchor: dense_gqa"
    )
    h1 = "模型 / 家族" if zh else "Model / Family"
    h2 = "Val BPB ↓（vs Dense）" if zh else "Val BPB ↓ (vs Dense)"
    h3 = "MQAR 召回 ↑" if zh else "MQAR Recall ↑"

    font = "'Avenir Next','Segoe UI',-apple-system,'PingFang SC','Microsoft YaHei',sans-serif"
    body: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" rx="18" fill="#FFFEFD" stroke="#E6E2E3"/>',
        f'<text x="28" y="36" font-family="{font}" font-size="18" font-weight="700" fill="#2C343A">{html.escape(title)}</text>',
        f'<text x="28" y="57" font-family="{font}" font-size="12.5" fill="#5C6672">{html.escape(sub)}</text>',
        f'<text x="{label_x}" y="82" text-anchor="end" font-family="{font}" font-size="11.5" font-weight="700" fill="#5C6672">{html.escape(h1)}</text>',
        f'<text x="{bpb_left}" y="82" font-family="{font}" font-size="11.5" font-weight="700" fill="#5C6672">{html.escape(h2)}</text>',
        f'<text x="{mqar_left}" y="82" font-family="{font}" font-size="11.5" font-weight="700" fill="#5C6672">{html.escape(h3)}</text>',
        f'<line x1="{map_bpb(base["val_bpb"]):.1f}" y1="88" x2="{map_bpb(base["val_bpb"]):.1f}" y2="{height - 26}" stroke="#9CA6B2" stroke-dasharray="4 4"/>',
    ]

    for i, r in enumerate(runs):
        y = top + i * row_h
        fam = preset_meta.get(r["preset"], {}).get("family", "others")
        color = FAMILY_TITLES.get(fam, ("Others", "其他", "#526B85"))[2]
        bw = max(6.0, map_bpb(r["val_bpb"]) - bpb_left)
        mw = max(2.0, map_mqar(r["mqar_acc"]) - mqar_left)
        d_bpb = r["val_bpb"] - base["val_bpb"]
        is_base = r["preset"] == "dense_gqa"
        weight = "700" if is_base else "600"
        body.append(
            f'<text x="{label_x}" y="{y + 15}" text-anchor="end" font-family="ui-monospace,monospace" font-size="12" font-weight="{weight}" fill="#2C343A">{html.escape(r["preset"])}</text>'
            f'<rect x="{bpb_left}" y="{y + 4}" width="{bw:.1f}" height="14" rx="4" fill="{color}" opacity="0.88"/>'
            f'<text x="{bpb_left + bw + 6:.1f}" y="{y + 15}" font-family="ui-monospace,monospace" font-size="11.5" fill="#454B50">{r["val_bpb"]:.3f} ({d_bpb:+.3f})</text>'
            f'<rect x="{mqar_left}" y="{y + 4}" width="{mw:.1f}" height="14" rx="4" fill="#3F6F65" opacity="0.82"/>'
            f'<text x="{mqar_right + 10}" y="{y + 15}" font-family="ui-monospace,monospace" font-size="11.5" fill="#3F6F65">{100 * r["mqar_acc"]:.1f}%</text>'
        )

    body.append("</svg>\n")
    return "\n".join(body)


def readme_leaderboard_block(bench: dict, atlas: dict, *, zh: bool) -> str:
    runs = sorted(bench["isoflop"]["results"], key=lambda r: (r["val_bpb"], r["preset"]))
    preset_meta = {p["name"]: p for p in atlas["presets"]}
    base = next(r for r in runs if r["preset"] == "dense_gqa")

    if zh:
        lines = [
            f'<a href="{SITE}#leaderboard"><img src="https://zaychikliu.github.io/lm-hub/docs/charts/isoflop-results-zh.svg" alt="T0 IsoFLOP 微型参考基准图" width="100%"></a>\n',
            "> **Tier 披露**：下表全部运行属于 **T0 Micro-CPU Reference（60 步、合成序列，非 50B GPU 训练成绩）**。每行均与 `dense_gqa` 完成 1% 预检 / 2% 累计 FLOPs 对齐。\n",
            "| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR ↑ | 归纳 ↑ | 激活参数 |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            f'<a href="{SITE}#leaderboard"><img src="https://zaychikliu.github.io/lm-hub/docs/charts/isoflop-results-en.svg" alt="T0 IsoFLOP Micro-CPU Benchmark Results" width="100%"></a>\n',
            "> **Tier disclosure**: All runs below belong to the **T0 Micro-CPU Reference suite (60 steps, synthetic byte-token tasks; not full-scale 50B GPU pretraining)**, matched within 1% preflight / 2% cumulative FLOPs.\n",
            "| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ | Active Params |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    for rank, r in enumerate(runs, 1):
        fam = preset_meta.get(r["preset"], {}).get("family", "others")
        d_bpb = r["val_bpb"] - base["val_bpb"]
        lines.append(
            f"| {rank} | [`{r['preset']}`]({OBSERVATORY_URL}#results?run={r['preset']}) | `{fam}` | {r['val_bpb']:.3f} | {d_bpb:+.3f} | "
            f"{100 * r['mqar_acc']:.1f}% | {100 * r['induction_acc']:.1f}% | {int(r['params_active']):,} |"
        )
    lines.append("")
    if zh:
        lines.append(f"[查看完整排行榜文档]({DOCS_SITE}zh-cn/results/leaderboard/) · [在观测台交互回放]({SITE}#leaderboard)")
    else:
        lines.append(f"[Full T0 leaderboard]({DOCS_SITE}results/leaderboard/) · [Interactive training replay]({SITE}#leaderboard)")
    return "\n".join(lines)


def readme_zoo_block(atlas: dict, *, zh: bool) -> str:
    by_family: dict[str, list[dict]] = {f: [] for f in FAMILY_ORDER}
    for p in atlas["presets"]:
        by_family.setdefault(p["family"], []).append(p)

    n_presets = len(atlas["presets"])
    header = (
        f"| 家族 | 数量 | 代表预设（全部 {n_presets} 项完整清单元于文档） |"
        if zh
        else f"| Family | Count | Representative Presets (all {n_presets} in Docs) |"
    )
    rows = [header, "|---|---:|---|"]
    for fam in FAMILY_ORDER:
        items = by_family.get(fam, [])
        en_n, zh_n, color = FAMILY_TITLES[fam]
        label = zh_n if zh else en_n
        badge = f'<img src="https://img.shields.io/badge/{label.replace(" ", "%20")}-{color.lstrip("#")}?style=flat-square" alt="{label}">'
        reps = " · ".join(f"`{p['name']}`" for p in items[:6])
        if len(items) > 6:
            reps += f" · (+{len(items) - 6})"
        rows.append(f"| {badge} | {len(items)} | {reps} |")
    return "\n".join(rows)


def replace_block(text: str, marker: str, replacement: str) -> str:
    start = f"<!-- generated:{marker} -->"
    end = f"<!-- /generated:{marker} -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    new_block = f"{start}\n{replacement}\n{end}"
    if not pattern.search(text):
        raise ValueError(f"Missing generated markers for {marker}")
    return pattern.sub(lambda _: new_block, text, count=1)


def check_parity() -> list[str]:
    en_files = {
        p.relative_to(DOCS).as_posix()
        for p in DOCS.rglob("*")
        if p.is_file() and p.suffix in {".md", ".mdx"} and "zh-cn" not in p.parts
    }
    zh_dir = DOCS / "zh-cn"
    zh_files = {
        p.relative_to(zh_dir).as_posix()
        for p in zh_dir.rglob("*")
        if p.is_file() and p.suffix in {".md", ".mdx"}
    }
    missing_zh = sorted(en_files - zh_files)
    missing_en = sorted(zh_files - en_files)
    errs: list[str] = []
    for m in missing_zh:
        errs.append(f"Missing zh-cn doc for: {m}")
    for m in missing_en:
        errs.append(f"Missing EN doc for zh-cn/{m}")
    for relative in sorted(en_files & zh_files):
        def heading_count(path: Path) -> int:
            # Fenced examples do not contribute navigation headings.
            body = re.sub(r"(?ms)^```.*?^```[^\n]*", "", path.read_text(encoding="utf-8"))
            return len(re.findall(r"^##\s+", body, re.MULTILINE))
        en_count = heading_count(DOCS / relative)
        zh_count = heading_count(zh_dir / relative)
        if en_count != zh_count:
            errs.append(f"Heading parity mismatch: {relative}: EN={en_count}, ZH={zh_count}")
    atlas = load_json("research_atlas.json")
    bench = load_json("benchmark_data.json")
    optimizers_meta = bench.get("optimizers")
    landscape_meta = atlas.get("landscape") if isinstance(atlas.get("landscape"), dict) else {}
    optimizer_count: int | None = None
    if isinstance(atlas.get("optimizer_count"), int):
        optimizer_count = atlas["optimizer_count"]
    elif isinstance(landscape_meta.get("optimizer_count"), int):
        optimizer_count = landscape_meta["optimizer_count"]
    elif isinstance(atlas.get("optimizers"), list):
        optimizer_count = len(atlas["optimizers"])
    elif isinstance(landscape_meta.get("optimizers"), list) and landscape_meta["optimizers"]:
        optimizer_count = len(landscape_meta["optimizers"])
    elif isinstance(optimizers_meta, dict):
        if isinstance(optimizers_meta.get("optimizer_count"), int):
            optimizer_count = optimizers_meta["optimizer_count"]
        elif isinstance(optimizers_meta.get("results"), list) and optimizers_meta["results"]:
            optimizer_count = len(optimizers_meta["results"])
        elif isinstance(optimizers_meta.get("rows"), list) and optimizers_meta["rows"]:
            optimizer_count = len(optimizers_meta["rows"])
    if optimizer_count is None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from lmhub.optim.optimizers import SUPPORTED_OPTIMIZERS
            optimizer_count = len(SUPPORTED_OPTIMIZERS)
        except Exception:
            optimizer_count = None
    counts: dict[str, int] = {
        "architecture": len(atlas["presets"]),
        "lab": len(bench["conjectures"]["labs"]),
        "suite": len(bench["ablations"]["suites"]),
    }
    if optimizer_count is not None:
        counts["optimizer"] = optimizer_count
    document = (ROOT / "website/index.html").read_text(encoding="utf-8")
    metadata = " ".join(re.findall(r"<title\b[^>]*>.*?</title>|<meta\b[^>]*>", document, re.IGNORECASE | re.DOTALL))
    for number, plus, category in re.findall(
        r"(\d+)(\+?)\s+(?:LLM\s+|verification\s+|ablation\s+|registered\s+)?(architectures?|presets?|labs?|suites?|optimizers?)\b",
        metadata, re.IGNORECASE,
    ):
        cat = category.lower()
        if cat.startswith(("architecture", "preset")):
            key = "architecture"
        elif cat.startswith("lab"):
            key = "lab"
        elif cat.startswith("suite"):
            key = "suite"
        else:
            key = "optimizer"
        if key not in counts:
            continue
        claimed, actual = int(number), counts[key]
        if (plus and claimed > actual) or (not plus and claimed != actual):
            errs.append(f"Website metadata count mismatch: {category} claims {number}{plus}, export has {actual}")
    valid_tabs = {"results", "leaderboard", "ablations", "arena", "scaling", "atlas", "benchmarks", "architectures"}
    link_paths = [*sorted(DOCS.rglob("*.md")), *sorted(DOCS.rglob("*.mdx"))]
    for readme_name in ("README.md", "README.zh-CN.md"):
        candidate = ROOT / readme_name
        if candidate.is_file():
            link_paths.append(candidate)
    for path in link_paths:
        body = re.sub(r"(?ms)^```.*?^```[^\n]*", "", path.read_text(encoding="utf-8"))
        tabs = set(re.findall(r"(?:https?://zaychikliu\.github\.io)?/lm-hub/#([A-Za-z0-9_-]+)", body))
        tabs.update(re.findall(r"#([A-Za-z0-9_-]+)\?", body))
        for tab in sorted(tabs - valid_tabs):
            rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
            errs.append(f"Invalid Observatory deep-link tab #{tab} in {rel}")
    return list(dict.fromkeys(errs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any generated file or EN/ZH parity is out of date")
    args = parser.parse_args()

    atlas = load_json("research_atlas.json")
    bench = load_json("benchmark_data.json")

    targets: dict[Path, str] = {
        DOCS / "methods/zoo.md": zoo_page(atlas, zh=False),
        DOCS / "zh-cn/methods/zoo.md": zoo_page(atlas, zh=True),
        DOCS / "results/leaderboard.md": leaderboard_page(bench, atlas, zh=False),
        DOCS / "zh-cn/results/leaderboard.md": leaderboard_page(bench, atlas, zh=True),
        DOCS / "experiments/ablations.md": ablations_page(bench, zh=False),
        DOCS / "zh-cn/experiments/ablations.md": ablations_page(bench, zh=True),
        DOCS / "experiments/verification-labs.md": labs_page(bench, zh=False),
        DOCS / "zh-cn/experiments/verification-labs.md": labs_page(bench, zh=True),
        DOCS / "guides/engineering-playbook.md": playbook_page(atlas, zh=False),
        DOCS / "zh-cn/guides/engineering-playbook.md": playbook_page(atlas, zh=True),
        ASSETS / "isoflop-results-en.svg": render_svg_chart(bench, atlas, zh=False),
        ASSETS / "isoflop-results-zh.svg": render_svg_chart(bench, atlas, zh=True),
    }

    for readme_path, is_zh in ((ROOT / "README.md", False), (ROOT / "README.zh-CN.md", True)):
        if readme_path.exists():
            txt = readme_path.read_text(encoding="utf-8")
            txt = replace_block(txt, "leaderboard", readme_leaderboard_block(bench, atlas, zh=is_zh))
            txt = replace_block(txt, "model-zoo", readme_zoo_block(atlas, zh=is_zh))
            targets[readme_path] = txt

    drift: list[str] = []
    for path, content in targets.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current != content:
            if args.check:
                drift.append(path.relative_to(ROOT).as_posix())
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

    parity_errs = check_parity()
    if parity_errs:
        for err in parity_errs:
            print(err, file=sys.stderr)
        return 1
    if drift:
        print("Out-of-date generated files:", ", ".join(drift), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
