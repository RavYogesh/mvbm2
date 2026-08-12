"""Scorecard generation: statistics, cost model, and the gate verdicts.

Reads results/raw_results.jsonl and writes:
  results/scorecard.json  -- machine-readable, for CI and for the deck
  results/scorecard.md    -- the human artefact
  results/scorecard.html  -- standalone, printable, no external assets

The report is opinionated about one thing: it computes **cost and latency per
completed task**, never per token. A model that is cheaper per token and needs
two attempts is not cheaper. Per-token accounting is how a compression pitch
survives an evaluation it should have failed (docs/01 §4.1).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import config as cfg      # noqa: E402
from bench import stats              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

VERDICT_STYLE = {
    "PASS": ("#00723F", "PASS"),
    "FAIL": ("#B32017", "FAIL"),
    "INCONCLUSIVE_UNDERPOWERED": ("#B36A00", "INCONCLUSIVE"),
    "SKIPPED": ("#666666", "n/a"),
}


def load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads(lines[0]).get("_meta", {})
    rows = [json.loads(l) for l in lines[1:]]
    return meta, rows


# --------------------------------------------------------------------------
# Quality
# --------------------------------------------------------------------------
def quality_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model_fam: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["score"] < 0:
            continue           # unscored: skipped grader or deferred-unresolved
        by_model_fam[(r["model"], r["family"])][r["item_id"]] = r["score"]

    out: dict[str, Any] = {}
    for mut, parent in cfg.pairs_under_test():
        fam_results: list[stats.NIResult] = []
        for fam, fcfg in cfg.TASK_FAMILIES.items():
            m = by_model_fam.get((mut.id, fam), {})
            p = by_model_fam.get((parent.id, fam), {})
            common = sorted(set(m) & set(p))
            if not common:
                continue
            res = stats.non_inferiority(
                fam, [m[i] for i in common], [p[i] for i in common],
                margin_pp=cfg.NI_MARGIN_PP[fcfg.tier],
                alpha=cfg.ALPHA, power_target=cfg.TARGET_POWER,
            )
            fam_results.append(res)
        stats.apply_multiplicity_correction(fam_results, alpha=cfg.ALPHA)

        tier1 = [r for r in fam_results
                 if cfg.TASK_FAMILIES[r.family].tier is cfg.Tier.REGULATED]
        out[mut.id] = {
            "mut": mut.id, "mut_display": mut.display,
            "parent": parent.id, "parent_display": parent.display,
            "families": [r.to_dict() for r in fam_results],
            "gate_g2_pass": bool(tier1) and all(
                r.verdict is stats.Verdict.PASS for r in tier1),
            "tier1_failures": [r.family for r in tier1
                               if r.verdict is stats.Verdict.FAIL],
            "tier1_inconclusive": [r.family for r in tier1
                                   if r.verdict is stats.Verdict.INCONCLUSIVE],
        }
    return out


# --------------------------------------------------------------------------
# Efficiency + cost per completed task
# --------------------------------------------------------------------------
def efficiency_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, dict[str, Any]] = {}
    for r in rows:
        a = agg.setdefault(r["model"], {
            "n": 0, "completed": 0, "prompt": 0, "answer": 0, "reasoning": 0,
            "ttft": [], "e2e": [],
        })
        a["n"] += 1
        a["prompt"] += r["prompt_tokens"]
        a["answer"] += r["completion_tokens"]
        a["reasoning"] += r["reasoning_tokens"]
        a["ttft"].append(r["ttft_ms"])
        a["e2e"].append(r["e2e_ms"])
        if r["score"] >= 0.999:
            a["completed"] += 1

    out: dict[str, Any] = {}
    for mid, a in agg.items():
        spec = cfg.get(mid)
        billed_out = a["answer"] + a["reasoning"]
        cost = (a["prompt"] / 1e6 * spec.price_in_per_mtok
                + billed_out / 1e6 * spec.price_out_per_mtok)
        completed = max(a["completed"], 1)
        gpu_seconds = sum(a["e2e"]) / 1000.0
        wh = gpu_seconds * spec.gpu_tdp_watts / 3600.0
        out[mid] = {
            "display": spec.display,
            "role": spec.role,
            "n_calls": a["n"],
            "completed_tasks": a["completed"],
            "task_success_rate": round(a["completed"] / a["n"], 4) if a["n"] else 0.0,
            "prompt_tokens": a["prompt"],
            "answer_tokens": a["answer"],
            "reasoning_tokens": a["reasoning"],
            # The number the vendor does not put on a slide: what fraction of
            # billed output is reasoning the customer never sees.
            "reasoning_token_share": round(a["reasoning"] / billed_out, 4) if billed_out else 0.0,
            "ttft_p50_ms": round(stats.percentile(a["ttft"], 50), 1),
            "ttft_p95_ms": round(stats.percentile(a["ttft"], 95), 1),
            "e2e_p50_ms": round(stats.percentile(a["e2e"], 50), 1),
            "e2e_p95_ms": round(stats.percentile(a["e2e"], 95), 1),
            "e2e_p99_ms": round(stats.percentile(a["e2e"], 99), 1),
            "total_cost_usd": round(cost, 6),
            "cost_per_1k_completed_usd": round(cost / completed * 1000, 4),
            "wh_per_1k_completed": round(wh / completed * 1000, 3),
            "slo_ttft_breach_rate": round(
                sum(1 for t in a["ttft"] if t > cfg.SLO_TTFT_MS) / len(a["ttft"]), 4)
            if a["ttft"] else 0.0,
        }

    # Paired efficiency comparisons -- this is where C-E2/E3/E4/E7 get answered.
    comparisons = {}
    ttfts = defaultdict(list)
    e2es = defaultdict(list)
    for r in rows:
        ttfts[r["model"]].append(r["ttft_ms"])
        e2es[r["model"]].append(r["e2e_ms"])

    for mut, parent in cfg.pairs_under_test():
        if mut.id not in out or parent.id not in out:
            continue
        m, p = out[mut.id], out[parent.id]
        cost_delta = ((m["cost_per_1k_completed_usd"] - p["cost_per_1k_completed_usd"])
                      / p["cost_per_1k_completed_usd"] * 100
                      if p["cost_per_1k_completed_usd"] else float("nan"))
        comparisons[mut.id] = {
            "parent": parent.id,
            "ttft_speedup": stats.speedup_ci(ttfts[mut.id], ttfts[parent.id]),
            "e2e_speedup": stats.speedup_ci(e2es[mut.id], e2es[parent.id]),
            "ttft_p95_reduction_pct": round(
                (p["ttft_p95_ms"] - m["ttft_p95_ms"]) / p["ttft_p95_ms"] * 100, 1)
            if p["ttft_p95_ms"] else float("nan"),
            "e2e_p99_reduction_pct": round(
                (p["e2e_p99_ms"] - m["e2e_p99_ms"]) / p["e2e_p99_ms"] * 100, 1)
            if p["e2e_p99_ms"] else float("nan"),
            "cost_per_task_delta_pct": round(cost_delta, 1),
            "energy_per_task_delta_pct": round(
                (m["wh_per_1k_completed"] - p["wh_per_1k_completed"])
                / p["wh_per_1k_completed"] * 100, 1)
            if p["wh_per_1k_completed"] else float("nan"),
            # Gate G3: >=20% cheaper per COMPLETED task and no p95 regression.
            "gate_g3_pass": bool(
                cost_delta <= -20.0 and m["ttft_p95_ms"] <= p["ttft_p95_ms"]),
        }
    return {"per_model": out, "comparisons": comparisons}


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_markdown(sc: dict[str, Any]) -> str:
    meta = sc["meta"]
    L: list[str] = []
    A = L.append
    A("# Model Preservation Scorecard — Multiverse Pulsar / HyperNova\n")
    if meta.get("provider") == "simulated":
        A("> ## ⚠ SIMULATED RUN — NOT EVIDENCE\n>\n"
          "> Produced by `bench/adapters/simulated.py` against fixtures with a known\n"
          "> injected quality gap. This validates the **harness**, not the vendor's models.\n"
          "> No number below may be used in a vendor conversation. Set\n"
          "> `BENCH_PROVIDER=openai_compat` and point the registry at live endpoints\n"
          "> to produce evidence.\n")
    A(f"- Run started: `{meta.get('started_utc')}`")
    A(f"- Harness commit: `{meta.get('harness_sha')}`")
    A(f"- Provider: `{meta.get('provider')}` | Decode: `{meta.get('decode')}`")
    A(f"- α = {meta.get('alpha')}, target power = {meta.get('target_power')}")
    A(f"- Pre-registered margins (pp): `{meta.get('margins_pp')}`\n")

    A("## Gate summary\n")
    A("| Model under test | G2 quality preservation | G3 efficiency realisation | Overall |")
    A("|---|---|---|---|")
    for mid, q in sc["quality"].items():
        c = sc["efficiency"]["comparisons"].get(mid, {})
        g2 = "PASS" if q["gate_g2_pass"] else "FAIL"
        g3 = "PASS" if c.get("gate_g3_pass") else "FAIL"
        overall = "PROCEED" if (g2 == "PASS" and g3 == "PASS") else "DO NOT ONBOARD"
        A(f"| {q['mut_display']} | {g2} | {g3} | **{overall}** |")
    A("")

    for mid, q in sc["quality"].items():
        A(f"## {q['mut_display']} vs {q['parent_display']}\n")
        A("### Quality preservation (paired non-inferiority)\n")
        A("| Family | Tier | n | MUT | Parent | Δ pp | 95% one-sided LB | Margin | Power | p (Holm) | Verdict |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for f in q["families"]:
            tier = cfg.TASK_FAMILIES[f["family"]].tier.value.replace("tier", "T").split("_")[0]
            A(f"| {f['family']} | {tier} | {f['n']} | {f['mut_mean']*100:.1f}% | "
              f"{f['parent_mean']*100:.1f}% | {f['diff_pp']:+.2f} | {f['ci_low_pp']:+.2f} | "
              f"−{f['margin_pp']:.1f} | {f['observed_power']:.2f} | {f['p_value_adj']:.4f} | "
              f"**{f['verdict']}** |")
        A("")
        # Absent families must be named. A table that silently omits a family
        # reads as "we tested everything and it was fine", which is the exact
        # misreading this whole harness exists to prevent.
        tested = {f["family"] for f in q["families"]}
        absent = [f for f in cfg.TASK_FAMILIES if f not in tested]
        if absent:
            A(f"> **Not scored in this run:** {', '.join(absent)}. "
              "Coverage gaps are gaps, not passes. `code_gen` requires "
              "`BENCH_ALLOW_EXEC=1` and an ephemeral container, since it executes "
              "model-generated code.\n")
        if q["tier1_failures"]:
            A(f"> **Tier 1 failures:** {', '.join(q['tier1_failures'])} — regulated paths. "
              "Blocks onboarding regardless of efficiency.\n")
        if q["tier1_inconclusive"]:
            A(f"> **Tier 1 inconclusive (underpowered):** {', '.join(q['tier1_inconclusive'])}. "
              "Increase N per `required_n` before drawing any conclusion. An underpowered "
              "pass is not a pass.\n")

        c = sc["efficiency"]["comparisons"].get(mid)
        if c:
            m = sc["efficiency"]["per_model"][mid]
            p = sc["efficiency"]["per_model"][c["parent"]]
            A("### Efficiency realisation\n")
            A("| Metric | MUT | Parent | Δ | Claim |")
            A("|---|---:|---:|---:|---|")
            A(f"| Task success rate | {m['task_success_rate']*100:.1f}% | {p['task_success_rate']*100:.1f}% | "
              f"{(m['task_success_rate']-p['task_success_rate'])*100:+.1f} pp | — |")
            A(f"| TTFT p50 (ms) | {m['ttft_p50_ms']:.0f} | {p['ttft_p50_ms']:.0f} | "
              f"{c['ttft_speedup']['ratio']:.2f}× | C-E3 |")
            A(f"| TTFT p95 (ms) | {m['ttft_p95_ms']:.0f} | {p['ttft_p95_ms']:.0f} | "
              f"{c['ttft_p95_reduction_pct']:+.1f}% | C-E3/E4 |")
            A(f"| E2E p99 (ms) | {m['e2e_p99_ms']:.0f} | {p['e2e_p99_ms']:.0f} | "
              f"{c['e2e_p99_reduction_pct']:+.1f}% | C-E4 |")
            A(f"| Reasoning-token share | {m['reasoning_token_share']*100:.1f}% | "
              f"{p['reasoning_token_share']*100:.1f}% | — | C-E7 |")
            A(f"| **Cost / 1k completed tasks** | ${m['cost_per_1k_completed_usd']:.2f} | "
              f"${p['cost_per_1k_completed_usd']:.2f} | {c['cost_per_task_delta_pct']:+.1f}% | **C-E7** |")
            A(f"| Wh / 1k completed tasks | {m['wh_per_1k_completed']:.1f} | "
              f"{p['wh_per_1k_completed']:.1f} | {c['energy_per_task_delta_pct']:+.1f}% | C-E6 |")
            A("")
            A("> Cost and energy are per **completed task**, not per token. A model that is "
              "cheaper per token but fails more often, or spends more tokens reasoning, is "
              "not cheaper. The reasoning-token share row is where that usually shows up.\n")

    if sc.get("agentic"):
        A("## Agentic workload (RideOps multi-agent app)\n")
        A("| Model | Scenarios | Task success | Policy violations | Tool precision | "
          "Avg turns | Cost/1k tasks |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for mid, a in sc["agentic"].items():
            A(f"| {a['display']} | {a['n_scenarios']} | {a['success_rate']*100:.1f}% | "
              f"{a['policy_violations']} | {a['tool_precision']*100:.1f}% | "
              f"{a['avg_turns']:.1f} | ${a['cost_per_1k_tasks_usd']:.2f} |")
        A("\n> Single-turn benchmarks systematically overstate agentic capability: errors "
          "compound across turns, and a 2pp per-call regression becomes a much larger "
          "end-to-end regression over a 6-call trajectory. This table is the one that "
          "predicts production behaviour.\n")

    A("## How to read a verdict\n")
    A("- **PASS** — lower bound of the one-sided 95% CI on the degradation sits inside the "
      "pre-registered margin, and the study had ≥80% power to detect a breach.")
    A("- **FAIL** — degradation beyond the margin, adequately powered.")
    A("- **INCONCLUSIVE_UNDERPOWERED** — the data cannot support a conclusion at this margin. "
      "Not a pass. The required N is printed so the gap is actionable rather than rhetorical.")
    return "\n".join(L)


def render_html(sc: dict[str, Any], md: str) -> str:
    meta = sc["meta"]
    banner = ""
    if meta.get("provider") == "simulated":
        banner = ('<div class="banner">SIMULATED RUN — harness validation only. '
                  'These numbers are not evidence about any vendor model.</div>')

    rows = []
    for mid, q in sc["quality"].items():
        c = sc["efficiency"]["comparisons"].get(mid, {})
        for f in q["families"]:
            colour, label = VERDICT_STYLE.get(f["verdict"], ("#666", f["verdict"]))
            rows.append(
                f"<tr><td>{html.escape(q['mut_display'])}</td>"
                f"<td>{html.escape(f['family'])}</td>"
                f"<td class=n>{f['n']}</td>"
                f"<td class=n>{f['diff_pp']:+.2f}</td>"
                f"<td class=n>{f['ci_low_pp']:+.2f}</td>"
                f"<td class=n>−{f['margin_pp']:.1f}</td>"
                f"<td class=n>{f['observed_power']:.2f}</td>"
                f"<td><span class=pill style=\"background:{colour}\">{label}</span></td></tr>")
        _ = c

    gate_rows = []
    for mid, q in sc["quality"].items():
        c = sc["efficiency"]["comparisons"].get(mid, {})
        g2 = q["gate_g2_pass"]
        g3 = bool(c.get("gate_g3_pass"))
        overall = "PROCEED TO PILOT" if (g2 and g3) else "DO NOT ONBOARD"
        oc = "#00723F" if (g2 and g3) else "#B32017"
        gate_rows.append(
            f"<tr><td>{html.escape(q['mut_display'])}</td>"
            f"<td><span class=pill style=\"background:{'#00723F' if g2 else '#B32017'}\">"
            f"{'PASS' if g2 else 'FAIL'}</span></td>"
            f"<td><span class=pill style=\"background:{'#00723F' if g3 else '#B32017'}\">"
            f"{'PASS' if g3 else 'FAIL'}</span></td>"
            f"<td><span class=pill style=\"background:{oc}\">{overall}</span></td></tr>")

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Preservation Scorecard — Multiverse Pulsar / HyperNova</title>
<style>
 :root{{--red:#D71E28;--gold:#FFCD41;--ink:#1c1c1c;--line:#d8d8d8;}}
 *{{box-sizing:border-box}}
 body{{font:14px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
      color:var(--ink);margin:0;background:#fafafa}}
 header{{background:var(--red);color:#fff;padding:22px 32px;border-bottom:6px solid var(--gold)}}
 header h1{{margin:0;font-size:22px;letter-spacing:.2px}}
 header p{{margin:6px 0 0;opacity:.9;font-size:13px}}
 main{{max-width:1180px;margin:0 auto;padding:28px 32px 64px}}
 .banner{{background:#B36A00;color:#fff;padding:12px 32px;font-weight:600;letter-spacing:.3px}}
 h2{{font-size:16px;margin:32px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--gold)}}
 table{{border-collapse:collapse;width:100%;background:#fff;margin:12px 0 4px;
        box-shadow:0 1px 2px rgba(0,0,0,.06)}}
 th,td{{border:1px solid var(--line);padding:7px 10px;text-align:left;font-size:13px}}
 th{{background:#f2f2f2;font-weight:600}}
 td.n{{text-align:right;font-variant-numeric:tabular-nums}}
 .pill{{color:#fff;border-radius:10px;padding:2px 10px;font-size:11px;font-weight:700;
        letter-spacing:.4px;white-space:nowrap}}
 .note{{background:#fff;border-left:4px solid var(--gold);padding:12px 16px;margin:14px 0;
        font-size:13px}}
 pre{{background:#fff;border:1px solid var(--line);padding:16px;overflow-x:auto;font-size:12px}}
 footer{{color:#666;font-size:12px;margin-top:40px;border-top:1px solid var(--line);padding-top:14px}}
 @media print{{body{{background:#fff}} header{{-webkit-print-color-adjust:exact}}}}
</style></head><body>
<header><h1>Model Preservation Scorecard</h1>
<p>Multiverse Computing — Pulsar 16B / HyperNova 60B &nbsp;·&nbsp; GenAI Platform Engineering
&nbsp;·&nbsp; run {html.escape(str(meta.get('started_utc', '')))}</p></header>
{banner}
<main>
<h2>Decision gates</h2>
<table><thead><tr><th>Model under test</th><th>G2 — quality preservation</th>
<th>G3 — efficiency realisation</th><th>Recommendation</th></tr></thead>
<tbody>{''.join(gate_rows)}</tbody></table>
<div class="note">A gate is <b>not</b> a score. G2 requires every Tier&nbsp;1 (regulated)
family to demonstrate non-inferiority at its pre-registered margin, adequately powered and
Holm-corrected. G3 requires ≥20% lower cost per <b>completed task</b> with no p95 latency
regression. Either failing blocks onboarding.</div>

<h2>Per-family non-inferiority</h2>
<table><thead><tr><th>Model</th><th>Family</th><th>n</th><th>Δ pp</th>
<th>95% one-sided LB</th><th>Margin</th><th>Power</th><th>Verdict</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div class="note"><b>INCONCLUSIVE</b> is not a soft pass. It means the run could not have
detected a breach of the margin even if one existed — the required sample size is printed in
the JSON scorecard. Reporting an underpowered null as a pass is the single most common way a
degraded model gets onboarded.</div>

<h2>Full report</h2>
<pre>{html.escape(md)}</pre>
<footer>Generated by <code>bench/report.py</code> · harness commit
<code>{html.escape(str(meta.get('harness_sha', '')))}</code> ·
provider <code>{html.escape(str(meta.get('provider', '')))}</code></footer>
</main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RESULTS / "raw_results.jsonl"))
    ap.add_argument("--agentic", default=str(RESULTS / "agentic_results.json"))
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        sys.exit(f"no results at {raw} -- run: python -m bench.runner")
    meta, rows = load(raw)

    sc: dict[str, Any] = {
        "meta": meta,
        "quality": quality_block(rows),
        "efficiency": efficiency_block(rows),
    }
    ag = Path(args.agentic)
    if ag.exists():
        sc["agentic"] = json.loads(ag.read_text(encoding="utf-8")).get("per_model", {})

    md = render_markdown(sc)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scorecard.json").write_text(json.dumps(sc, indent=2), encoding="utf-8")
    (RESULTS / "scorecard.md").write_text(md, encoding="utf-8")
    (RESULTS / "scorecard.html").write_text(render_html(sc, md), encoding="utf-8")

    print("wrote results/scorecard.{json,md,html}\n")
    for mid, q in sc["quality"].items():
        c = sc["efficiency"]["comparisons"].get(mid, {})
        print(f"  {q['mut_display']:<28} G2={'PASS' if q['gate_g2_pass'] else 'FAIL'}  "
              f"G3={'PASS' if c.get('gate_g3_pass') else 'FAIL'}")


if __name__ == "__main__":
    main()
