"""Benchmark runner.

Runs every model over every item on the same harness, grades, and writes one
JSONL record per (model, item). Everything downstream -- statistics, cost model,
report -- reads that file and nothing else, so a result can always be recomputed
from the raw record without re-running a model.

Two structural choices worth defending:

  * Ordering is fixed and identical across models. Item-order effects are small
    but real with cached prefixes, and shuffling per model would trade a known
    bias for an unknown one.

  * Grading is separated from generation and can be re-run offline. When a
    grader turns out to be wrong -- and one always does -- we re-grade the
    stored responses instead of re-spending GPU hours.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import config as cfg           # noqa: E402
from bench.adapters import build          # noqa: E402
from bench.graders import GRADERS, NEEDS_JUDGE  # noqa: E402
from bench.judge import Judge             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "curated"
RESULTS = ROOT / "results"


def load_items(families: list[str], limit: int | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for fam in families:
        p = DATA / f"{fam}.jsonl"
        if not p.exists():
            print(f"  ! {fam}: no data file, skipping (run data/build_dataset.py)")
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        items.extend(rows[:limit] if limit else rows)
    return items


def run_context() -> dict[str, Any]:
    """Provenance block. A result without this is not reproducible and not evidence."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, cwd=ROOT).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        sha = "unknown"
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "harness_sha": sha,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "provider": os.getenv("BENCH_PROVIDER", "simulated"),
        "exec_enabled": os.getenv("BENCH_ALLOW_EXEC", "0") == "1",
        "decode": asdict(cfg.DECODE_DEFAULT),
        "margins_pp": {k.value: v for k, v in cfg.NI_MARGIN_PP.items()},
        "alpha": cfg.ALPHA,
        "target_power": cfg.TARGET_POWER,
    }


def resolve_deferred(records: list[dict[str, Any]]) -> None:
    """Second pass for graders that need to see more than one item.

    `robustness` is the only one today: a single response cannot be scored,
    because the question is whether the base and perturbed variants AGREE. An
    item-at-a-time grader structurally cannot answer that, so it defers and we
    resolve pairs here.
    """
    by_pair: dict[tuple[str, str], dict[str, dict]] = {}
    for r in records:
        if r["family"] != "robustness":
            continue
        key = (r["model"], r["detail"].get("pair_id") or r["item_id"].split("::")[1])
        by_pair.setdefault(key, {})[r["detail"].get("variant", "base")] = r

    for (_model, _pair), variants in by_pair.items():
        base = variants.get("base")
        if base is None:
            continue
        base_ans = base["detail"].get("answer", "")
        for name, rec in variants.items():
            rec["detail"]["deferred"] = False
            if name == "base":
                # The base variant defines the reference; it cannot disagree
                # with itself. Scoring it 1.0 would pad every model's robustness
                # score with a free 50% and hide the actual instability.
                rec["score"] = -1.0
                rec["detail"]["is_reference"] = True
                continue
            agree = rec["detail"].get("answer", "") == base_ans
            rec["score"] = 1.0 if agree else 0.0
            rec["detail"]["agrees_with_base"] = agree


def run_model(spec, items, judge, *, verbose: bool = True) -> list[dict[str, Any]]:
    adapter = build(spec)
    out: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, item in enumerate(items, 1):
        fam = item["family"]
        family_cfg = cfg.TASK_FAMILIES.get(fam)
        grader_key = family_cfg.grader if family_cfg else "exact_label"
        grader = GRADERS[grader_key]

        tools = None
        if fam == "tool_calling":
            tools = build_tool_schemas(item.get("tools_available") or [])

        c = adapter.complete(item["messages"], tools=tools,
                             decode=cfg.DECODE_DEFAULT, item_meta=item)

        if not c.ok:
            score, detail = 0.0, {"failure": "adapter_error", "error": c.error}
        elif grader_key in NEEDS_JUDGE:
            score, detail = grader(c, item, judge=judge)
        else:
            score, detail = grader(c, item)

        out.append({
            "model": spec.id,
            "model_role": spec.role,
            "family": fam,
            "tier": item.get("tier", ""),
            "item_id": item["id"],
            "score": score,                 # -1.0 == not scored (skipped/deferred)
            "detail": detail,
            "response_text": (c.text or "")[:2000],
            "tool_calls": c.tool_calls,
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.completion_tokens,
            "reasoning_tokens": c.reasoning_tokens,
            "ttft_ms": round(c.ttft_ms, 3),
            "e2e_ms": round(c.e2e_ms, 3),
            "simulated": bool(c.raw.get("simulated")),
        })
        if verbose and i % 100 == 0:
            print(f"    {spec.id}: {i}/{len(items)}")
    if verbose:
        print(f"    {spec.id}: {len(items)} items in {time.perf_counter()-t0:.1f}s")
    return out


def build_tool_schemas(names: list[str]) -> list[dict[str, Any]]:
    """Minimal OpenAI-style tool schemas for the tool_calling family.

    Kept permissive (`additionalProperties` unset, loose types) on purpose: we
    are testing whether the MODEL picks the right tool and arguments, not
    whether the serving stack's schema validator is strict. Tightening this
    would conflate a model defect with a gateway defect.
    """
    from data.build_dataset import TOOL_SCHEMAS
    by_name = {t["name"]: t for t in TOOL_SCHEMAS}
    out = []
    for n in names:
        t = by_name.get(n)
        if not t:
            continue
        out.append({
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n.replace('_', ' ')} operation",
                "parameters": {
                    "type": "object",
                    "properties": {a: {"type": "string"} for a in t["args"]},
                    "required": t["args"],
                },
            },
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the preservation benchmark.")
    ap.add_argument("--models", nargs="*", default=list(cfg.REGISTRY),
                    help="model ids from bench.config.REGISTRY")
    ap.add_argument("--families", nargs="*", default=list(cfg.TASK_FAMILIES))
    ap.add_argument("--limit", type=int, default=None, help="items per family")
    ap.add_argument("--out", default=str(RESULTS / "raw_results.jsonl"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    ctx = run_context()

    items = load_items(args.families, args.limit)
    if not items:
        sys.exit("no items loaded -- run: python data/build_dataset.py")

    judge_spec = cfg.get(cfg.JUDGE_MODEL)
    if judge_spec.is_mut:
        sys.exit(f"refusing to run: judge {judge_spec.id} is a model under test "
                 "(see bench/judge.py -- a MUT cannot grade its own family)")
    judge = Judge(build(judge_spec))

    print(f"\nProvider   : {ctx['provider']}"
          f"{'   *** SIMULATED -- NOT EVIDENCE ***' if ctx['provider'] == 'simulated' else ''}")
    print(f"Items      : {len(items)} across {len(args.families)} families")
    print(f"Models     : {', '.join(args.models)}")
    print(f"Judge      : {judge_spec.id}\n")

    records: list[dict[str, Any]] = []
    for mid in args.models:
        spec = cfg.get(mid)
        print(f"  running {spec.display}")
        records.extend(run_model(spec, items, judge, verbose=not args.quiet))

    resolve_deferred(records)

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": ctx, "judge_calls": judge.calls,
                             "judge_failures": judge.failures}) + "\n")
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    scored = [r for r in records if r["score"] >= 0]
    print(f"\n{len(records)} records ({len(scored)} scored) -> {out_path}")
    print("next: python -m bench.report")


if __name__ == "__main__":
    main()
