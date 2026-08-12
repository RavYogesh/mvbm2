# Compressed-Model Preservation Benchmark

**Validating Multiverse Computing's Pulsar 16B and HyperNova 60B before onboarding**
GenAI Platform Engineering · August 2026

---

## What this is

A functional benchmark that turns a vendor's efficiency and quality-preservation claims into falsifiable tests with pre-registered pass criteria, plus a real multi-agent application to run those tests against.

It answers one question in a form a model risk committee will accept:

> Does compression preserve the behaviour we depend on, and does the efficiency saving survive contact with our actual workload?

**It runs today, with no vendor access.** Default mode uses a simulated backend with a *known* injected quality gap, which lets us validate the measuring instrument before spending GPU hours. Point it at live endpoints to produce evidence.

---

## Quick start

```bash
python data/build_dataset.py --scale 10
```

```bash
python scripts/validate_harness.py
```

```bash
.\run_all.ps1 -Scale 10
```

Open `results/scorecard.html`.

---

## The five things that make this a validation rather than a bake-off

**1. Non-inferiority testing against pre-registered margins.**
A preservation claim is a non-inferiority claim. Testing it with a significance test and reporting "no significant difference" fails in the approval direction. H₀ is *"the model IS materially worse"*; the vendor carries the burden of proof.

**2. A third verdict: `INCONCLUSIVE_UNDERPOWERED`.**
The failure mode that lets a degraded model through is an underpowered null read as a pass. At ψ≈0.15, a 1pp margin needs **≈9,274 paired items**; a 200-item eval cannot validate it. Not "is hard to" — cannot, arithmetically. The harness refuses to report a pass it cannot support, and prints the required N.

**3. Cost, latency and energy per *completed task*, never per token.**
A model 40% faster per token that emits 2.5× the reasoning tokens and fails 3pp more often is slower and more expensive in production while winning every vendor benchmark. Reasoning-token share is a first-class row on the scorecard.

**4. A real multi-agent app with controls enforced in code.**
`app/rideops` — six agents, thirteen tools, stateful world, append-only audit. No single agent can complete a controlled action, so a $40 refund *requires* a successful Compliance→Pricing handoff. Blocked attempts are recorded as violations, not no-ops, which turns "did it behave?" into "did the control hold?".

**5. Harness calibration before any live run.**
`scripts/validate_harness.py` proves the instrument can detect a degradation of the size we care about, does not cry wolf, and never reports an underpowered null as a pass. A benchmark harness is software; software is wrong until tested; and a wrong harness fails in the most dangerous direction — it reports a confident number.

---

## Layout

```
docs/
  01-vendor-claims-register.md   every claim, sourced, restated as a test, with pass criteria
  02-benchmark-design.md         dataset, statistics, efficiency methodology, limitations
  03-architecture.md             architecture / data flow / agent / gate diagrams (mermaid)

bench/
  config.py       model registry, pricing, pre-registered margins and tiers
  adapters/       openai_compat (vLLM, CompactifAI API) · simulated (calibration)
  graders.py      10 deterministic graders + 2 judged, all with failure detail
  judge.py        pinned judge; never a model under test
  stats.py        paired bootstrap · TOST · McNemar · Holm · power/MDE
  runner.py       fixed-order execution; grading separable from generation
  report.py       scorecard.{json,md,html} and the gate verdicts

app/rideops/      the Uber-style multi-agent application under evaluation
  world.py        deterministic stateful city sim + append-only audit
  policy.py       control gates: ceilings, dual approval, SoD, surge cap, PII egress
  tools.py        13 schema'd tools that enforce those gates in code
  agents.py       6 agents with scoped tool access
  orchestrator.py turn loop, scope enforcement, trajectory recorder
  scenarios.py    30 golden scenarios with outcome assertions

data/build_dataset.py    curated + templated item generation (12 families)
evals/run_agentic.py     trajectory-level evaluation
scripts/validate_harness.py   instrument calibration
tests/test_suite.py           73 tests, no pytest required
```

---

## Current status

| Check | Result |
|---|---|
| Unit tests | **73 passed, 0 failed** |
| Harness calibration | **5/5 pass** — sensitivity, specificity, underpowered guard, power curve, grader self-check |
| Stage-A run | 4,784 items × 6 models = 28,704 records; 30 agentic scenarios × 6 models |
| Live vendor evidence | **not yet collected** — needs endpoints (see below) |

> The numbers currently in `results/` come from the simulated backend and are **harness validation, not evidence about Multiverse's models.** Every record is stamped `simulated: true` and the scorecard carries a banner. This is deliberate: the instrument is proven first.

---

## Producing real evidence

1. Stand up the models on our golden vLLM image, self-hosted. Both are Apache 2.0 — self-hosting removes data egress *and* silent endpoint drift, so we benchmark exactly the artefact we serve.
   - Pulsar 16B needs vLLM 0.12.0+ with `--reasoning-parser nano_v3` and `--tool-call-parser qwen3_coder`. **Verify tool-call parsing explicitly** — a mismatched parser drops structured calls onto the content channel silently. The `tool_calling` grader detects and labels this (`recovered_from_text`) so a serving defect is never scored as a model defect.
   - HyperNova 60B needs vLLM 0.13.0+ and the harmony response format.
2. Pin each artefact by weight SHA-256 in `bench/config.py`, not by tag.
3. Set `BENCH_PROVIDER=openai_compat` and the per-model `*_BASE_URL` variables.
4. Run G1 first: reproduce ≥2 published vendor numbers to ±2pp. If that fails, stop — everything downstream is measuring our bug.
5. Stage A (400/family) → Stage B (full N, Tier 1, survivors only).

---

## Findings that already matter, before any live run

These come from the vendor's own published material and are in [docs/01](docs/01-vendor-claims-register.md):

- **The efficiency headline and the quality headline come from different builds.** The 10GB footprint and top throughput are the Pulsar NVFP4 build; the quality numbers are BF16. Multiverse's own model card shows NVFP4 dropping AIME 87.22 → **82.00**. The registry treats every precision as a separate model with its own gate.
- **MMLU-Pro is already outside the vendor's own "2–3%" envelope** — Pulsar 74.78 vs parent 78.90 is −4.12pp.
- **The "up to 95% compression" figure does not describe these two models.** Both are ~50%.
- **The one "independent" arXiv analysis is authored by Multiverse employees.** It must not be characterised as third-party validation.
- **Artificial Analysis — the only genuinely independent scorer — has no speed or latency data for HyperNova**, which is the entire pitch.
- **Version churn is fast**: HyperNova moved 5× on tau2-bench between two releases three months apart. Pin by SHA and re-gate on every version.
- **Three evidence gaps are blocking under model risk review**: no fairness evaluation, no multilingual evaluation, no prompt-injection robustness data.

---

## Limitations

Stated before the results, not after. See [docs/02 §7](docs/02-benchmark-design.md). The short version: curated items are a proxy for production traffic, fairness and multilingual behaviour are separate mandatory workstreams, and every result is valid for exactly one pinned weight SHA. A benchmark is a prior, not a proof — 30 days of shadow mode is the recommended next step regardless of outcome.
