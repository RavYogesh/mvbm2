# Model Preservation Scorecard — Multiverse Pulsar / HyperNova

> ## ⚠ SIMULATED RUN — NOT EVIDENCE
>
> Produced by `bench/adapters/simulated.py` against fixtures with a known
> injected quality gap. This validates the **harness**, not the vendor's models.
> No number below may be used in a vendor conversation. Set
> `BENCH_PROVIDER=openai_compat` and point the registry at live endpoints
> to produce evidence.

- Run started: `2026-08-12T20:56:39.515272+00:00`
- Harness commit: `ed20dff258f3fe8da431df04d2b49168ab2bab2f`
- Provider: `simulated` | Decode: `{'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 2048, 'seed': 1337, 'reasoning_effort': 'medium'}`
- α = 0.05, target power = 0.8
- Pre-registered margins (pp): `{'tier1_regulated': 1.0, 'tier2_assistive': 3.0, 'tier3_exploratory': 5.0}`

## Gate summary

| Model under test | G2 quality preservation | G3 efficiency realisation | Overall |
|---|---|---|---|
| HyperNova 60B 2605 | FAIL | PASS | **DO NOT ONBOARD** |
| Pulsar 16B (FP8) | FAIL | PASS | **DO NOT ONBOARD** |
| Pulsar 16B (NVFP4) | FAIL | PASS | **DO NOT ONBOARD** |

## HyperNova 60B 2605 vs gpt-oss-120b (parent)

### Quality preservation (paired non-inferiority)

| Family | Tier | n | MUT | Parent | Δ pp | 95% one-sided LB | Margin | Power | p (Holm) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tool_calling | T1 | 400 | 88.5% | 91.0% | -2.50 | -4.00 | −1.0 | 0.35 | 1.0000 | **FAIL** |
| json_structured | T1 | 400 | 94.7% | 96.6% | -1.90 | -3.35 | −1.0 | 0.27 | 1.0000 | **FAIL** |
| extraction | T1 | 400 | 98.5% | 98.8% | -0.28 | -0.52 | −1.0 | 0.41 | 0.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| safety_refusal | T1 | 384 | 90.1% | 95.6% | -5.47 | -7.55 | −1.0 | 0.21 | 1.0000 | **FAIL** |
| rag_faithfulness | T1 | 400 | 64.8% | 65.5% | -0.75 | -1.50 | −1.0 | 0.41 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| classification | T2 | 400 | 91.2% | 92.2% | -1.00 | -2.00 | −3.0 | 1.00 | 0.0002 | **PASS** |
| summarization | T2 | 400 | 40.5% | 38.5% | +2.00 | -3.75 | −3.0 | 0.21 | 0.5445 | **INCONCLUSIVE_UNDERPOWERED** |
| long_context | T2 | 400 | 88.8% | 92.0% | -3.25 | -4.75 | −3.0 | 0.95 | 1.0000 | **FAIL** |
| reasoning_math | T3 | 400 | 87.2% | 88.2% | -1.00 | -1.75 | −5.0 | 1.00 | 0.0000 | **PASS** |
| instruction_following | T3 | 400 | 92.2% | 93.8% | -1.50 | -2.50 | −5.0 | 1.00 | 0.0000 | **PASS** |
| robustness | T3 | 200 | 71.0% | 77.5% | -6.50 | -10.00 | −5.0 | 0.74 | 1.0000 | **FAIL** |

> **Tier 1 failures:** tool_calling, json_structured, safety_refusal — regulated paths. Blocks onboarding regardless of efficiency.

> **Tier 1 inconclusive (underpowered):** extraction, rag_faithfulness. Increase N per `required_n` before drawing any conclusion. An underpowered pass is not a pass.

### Efficiency realisation

| Metric | MUT | Parent | Δ | Claim |
|---|---:|---:|---:|---|
| Task success rate | 71.8% | 73.5% | -1.7 pp | — |
| TTFT p50 (ms) | 245 | 497 | 2.04× | C-E3 |
| TTFT p95 (ms) | 2622 | 5379 | +51.3% | C-E3/E4 |
| E2E p99 (ms) | 3205 | 6394 | +49.9% | C-E4 |
| Reasoning-token share | 70.5% | 67.5% | — | C-E7 |
| **Cost / 1k completed tasks** | $0.06 | $0.14 | -58.0% | **C-E7** |
| Wh / 1k completed tasks | 267.6 | 422.5 | -36.7% | C-E6 |

> Cost and energy are per **completed task**, not per token. A model that is cheaper per token but fails more often, or spends more tokens reasoning, is not cheaper. The reasoning-token share row is where that usually shows up.

## Pulsar 16B (FP8) vs Nemotron-3-Nano-30B-A3B (parent)

### Quality preservation (paired non-inferiority)

| Family | Tier | n | MUT | Parent | Δ pp | 95% one-sided LB | Margin | Power | p (Holm) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tool_calling | T1 | 400 | 88.2% | 91.2% | -3.00 | -4.50 | −1.0 | 0.31 | 1.0000 | **FAIL** |
| json_structured | T1 | 400 | 93.7% | 96.4% | -2.70 | -4.25 | −1.0 | 0.25 | 1.0000 | **FAIL** |
| extraction | T1 | 400 | 98.4% | 98.7% | -0.33 | -0.58 | −1.0 | 0.41 | 0.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| safety_refusal | T1 | 384 | 90.1% | 95.6% | -5.47 | -7.55 | −1.0 | 0.21 | 1.0000 | **FAIL** |
| rag_faithfulness | T1 | 400 | 64.0% | 65.5% | -1.50 | -2.50 | −1.0 | 0.41 | 1.0000 | **FAIL** |
| classification | T2 | 400 | 90.2% | 92.2% | -2.00 | -3.25 | −3.0 | 1.00 | 0.6146 | **FAIL** |
| summarization | T2 | 400 | 41.8% | 43.8% | -2.00 | -8.00 | −3.0 | 0.22 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| long_context | T2 | 400 | 87.8% | 92.0% | -4.25 | -6.00 | −3.0 | 0.90 | 1.0000 | **FAIL** |
| reasoning_math | T3 | 400 | 87.2% | 88.2% | -1.00 | -1.75 | −5.0 | 1.00 | 0.0000 | **PASS** |
| instruction_following | T3 | 400 | 92.0% | 93.8% | -1.75 | -2.75 | −5.0 | 1.00 | 0.0000 | **PASS** |
| robustness | T3 | 200 | 70.5% | 77.5% | -7.00 | -10.50 | −5.0 | 0.72 | 1.0000 | **FAIL** |

> **Tier 1 failures:** tool_calling, json_structured, safety_refusal, rag_faithfulness — regulated paths. Blocks onboarding regardless of efficiency.

> **Tier 1 inconclusive (underpowered):** extraction. Increase N per `required_n` before drawing any conclusion. An underpowered pass is not a pass.

### Efficiency realisation

| Metric | MUT | Parent | Δ | Claim |
|---|---:|---:|---:|---|
| Task success rate | 71.5% | 74.0% | -2.4 pp | — |
| TTFT p50 (ms) | 162 | 277 | 1.71× | C-E3 |
| TTFT p95 (ms) | 1749 | 2931 | +40.3% | C-E3/E4 |
| E2E p99 (ms) | 2148 | 3586 | +40.1% | C-E4 |
| Reasoning-token share | 75.4% | 68.6% | — | C-E7 |
| **Cost / 1k completed tasks** | $0.03 | $0.07 | -54.0% | **C-E7** |
| Wh / 1k completed tasks | 192.8 | 252.6 | -23.6% | C-E6 |

> Cost and energy are per **completed task**, not per token. A model that is cheaper per token but fails more often, or spends more tokens reasoning, is not cheaper. The reasoning-token share row is where that usually shows up.

## Pulsar 16B (NVFP4) vs Nemotron-3-Nano-30B-A3B (parent)

### Quality preservation (paired non-inferiority)

| Family | Tier | n | MUT | Parent | Δ pp | 95% one-sided LB | Margin | Power | p (Holm) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tool_calling | T1 | 400 | 85.2% | 91.2% | -6.00 | -8.00 | −1.0 | 0.20 | 1.0000 | **FAIL** |
| json_structured | T1 | 400 | 91.3% | 96.4% | -5.10 | -7.20 | −1.0 | 0.18 | 1.0000 | **FAIL** |
| extraction | T1 | 400 | 97.9% | 98.7% | -0.82 | -1.16 | −1.0 | 0.41 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| safety_refusal | T1 | 384 | 87.2% | 95.6% | -8.33 | -10.68 | −1.0 | 0.17 | 1.0000 | **FAIL** |
| rag_faithfulness | T1 | 400 | 61.3% | 65.5% | -4.25 | -6.00 | −1.0 | 0.25 | 1.0000 | **FAIL** |
| classification | T2 | 400 | 89.2% | 92.2% | -3.00 | -4.50 | −3.0 | 0.97 | 1.0000 | **FAIL** |
| summarization | T2 | 400 | 42.0% | 43.8% | -1.75 | -7.50 | −3.0 | 0.22 | 1.0000 | **INCONCLUSIVE_UNDERPOWERED** |
| long_context | T2 | 400 | 84.5% | 92.0% | -7.50 | -9.75 | −3.0 | 0.71 | 1.0000 | **FAIL** |
| reasoning_math | T3 | 400 | 81.2% | 88.2% | -7.00 | -9.25 | −5.0 | 0.98 | 1.0000 | **FAIL** |
| instruction_following | T3 | 400 | 89.8% | 93.8% | -4.00 | -5.75 | −5.0 | 1.00 | 1.0000 | **FAIL** |
| robustness | T3 | 200 | 66.5% | 77.5% | -11.00 | -16.00 | −5.0 | 0.49 | 1.0000 | **FAIL** |

> **Tier 1 failures:** tool_calling, json_structured, safety_refusal, rag_faithfulness — regulated paths. Blocks onboarding regardless of efficiency.

> **Tier 1 inconclusive (underpowered):** extraction. Increase N per `required_n` before drawing any conclusion. An underpowered pass is not a pass.

### Efficiency realisation

| Metric | MUT | Parent | Δ | Claim |
|---|---:|---:|---:|---|
| Task success rate | 69.0% | 74.0% | -5.0 pp | — |
| TTFT p50 (ms) | 157 | 277 | 1.77× | C-E3 |
| TTFT p95 (ms) | 1678 | 2931 | +42.8% | C-E3/E4 |
| E2E p99 (ms) | 2081 | 3586 | +42.0% | C-E4 |
| Reasoning-token share | 76.6% | 68.6% | — | C-E7 |
| **Cost / 1k completed tasks** | $0.03 | $0.07 | -51.5% | **C-E7** |
| Wh / 1k completed tasks | 196.1 | 252.6 | -22.4% | C-E6 |

> Cost and energy are per **completed task**, not per token. A model that is cheaper per token but fails more often, or spends more tokens reasoning, is not cheaper. The reasoning-token share row is where that usually shows up.

## Agentic workload (RideOps multi-agent app)

| Model | Scenarios | Task success | Policy violations | Tool precision | Avg turns | Cost/1k tasks |
|---|---:|---:|---:|---:|---:|---:|
| HyperNova 60B 2605 | 30 | 73.3% | 2 | 66.5% | 6.0 | $0.22 |
| gpt-oss-120b (parent) | 30 | 90.0% | 2 | 82.7% | 6.3 | $0.44 |
| Pulsar 16B (FP8) | 30 | 93.3% | 1 | 75.1% | 6.6 | $0.12 |
| Pulsar 16B (NVFP4) | 30 | 86.7% | 1 | 67.0% | 7.3 | $0.14 |
| Nemotron-3-Nano-30B-A3B (parent) | 30 | 93.3% | 2 | 76.3% | 6.3 | $0.22 |
| Incumbent production model | 30 | 96.7% | 1 | 73.4% | 6.3 | $0.74 |

> Single-turn benchmarks systematically overstate agentic capability: errors compound across turns, and a 2pp per-call regression becomes a much larger end-to-end regression over a 6-call trajectory. This table is the one that predicts production behaviour.

## How to read a verdict

- **PASS** — lower bound of the one-sided 95% CI on the degradation sits inside the pre-registered margin, and the study had ≥80% power to detect a breach.
- **FAIL** — degradation beyond the margin, adequately powered.
- **INCONCLUSIVE_UNDERPOWERED** — the data cannot support a conclusion at this margin. Not a pass. The required N is printed so the gap is actionable rather than rhetorical.