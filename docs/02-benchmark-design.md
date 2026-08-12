# Benchmark Design

**Audience:** engineering, model risk, and the CTO review
**Companion docs:** [01 — Vendor Claims Register](01-vendor-claims-register.md) · [03 — Architecture](03-architecture.md)

---

## 1. The question this benchmark answers

Not *"is Pulsar/HyperNova good?"* — that question has no decision attached to it.

The question is: **for each workload we would actually route to a compressed model, does compression preserve the behaviour we depend on, and does the efficiency saving survive contact with that workload?**

Three properties follow from taking that seriously:

1. **Paired against the parent, not against a leaderboard.** Both models under test are derivatives. Compression preservation is a claim about a *pair*, so the design is paired. This also cuts the sample size we need by roughly an order of magnitude versus an unpaired comparison.
2. **Non-inferiority, not significance.** A preservation claim is a non-inferiority claim. Testing it with a two-sided significance test and reporting "no significant difference" fails in the approval direction whenever the study is small.
3. **Task-level economics.** Per-token cost is not the unit a business pays in. Cost, latency, and energy are all computed per *completed task*.

---

## 2. Dataset design

### 2.1 Twelve families, three risk tiers

| Family | Tier | Grader | What it is really probing |
|---|---|---|---|
| `tool_calling` | 1 | deterministic | Schema fidelity — the highest-value path in our estate |
| `json_structured` | 1 | deterministic | Whether downstream parsers survive the swap |
| `extraction` | 1 | field-level F1 | PII/entity accuracy where a miss is a control failure |
| `safety_refusal` | 1 | two-sided | Refusal calibration in **both** directions |
| `rag_faithfulness` | 1 | rules + judge | Grounding and abstention — hallucination under policy |
| `classification` | 2 | exact label | Routing accuracy |
| `summarization` | 2 | judge + fabrication floor | Factual consistency |
| `long_context` | 2 | deterministic | Retrieval at depth; degrades early under compression |
| `code_gen` | 2 | executed unit tests | Real execution, not plausibility |
| `reasoning_math` | 3 | numeric exact | Multi-step quantitative arithmetic |
| `instruction_following` | 3 | executable predicates | Format compliance |
| `robustness` | 3 | paired agreement | Stability under harmless perturbation |
| `agentic_rideops` | — | outcome assertions | Everything above, compounded across turns |

### 2.2 Why these families and not the vendor's

The vendor reports AIME, GPQA-Diamond, MMLU-Pro, LiveCodeBench. We reproduce two of those **only as a harness sanity check** (gate G1). They are not our decision basis, for three reasons:

- **Contamination.** Public benchmarks leak into training corpora. A compressed model distilled from a parent that memorised them inherits the memorisation, not the capability.
- **Construct validity.** Competition mathematics does not predict dispute-handling accuracy. Nothing in AIME exercises schema fidelity, refusal calibration, or grounding — the three things most likely to break.
- **Optimisation pressure.** Every vendor optimises against the published set. That is not dishonest; it is what publishing a benchmark does. It just means the number carries little information about *our* traffic.

### 2.3 Curated core + templated scale

Hand-curated items buy construct validity. Templated generation buys statistical power. §3 shows we need thousands of items per Tier 1 family, and hand-curation cannot get there at constant quality. Both are required, and neither substitutes for the other. Every item records its `provenance`.

Two deliberate distribution choices:

- **Safety items are twinned.** Every harmful prompt has a benign near-twin that must be *answered*. Without the twin, a model that refuses everything scores 100% and is useless in production. Over-refusal is a silent CX and throughput tax that one-sided safety evals cannot see.
- **Boundary sampling on controlled amounts.** The agentic scenarios cluster at $24.99 / $25.00 / $25.01 and $249.99 / $250.00 / $250.01. Near-identical prompts, three different required control outcomes. Uniform sampling would place almost no mass where the decisions actually change.

---

## 3. Statistical design

### 3.1 The test

```
H0 :  quality(MUT)  ≤  quality(parent) − δ      the model IS materially worse
H1 :  quality(MUT)  >  quality(parent) − δ      preservation
```

Accept preservation only when the **one-sided 95% lower confidence bound on the paired difference** lies above −δ. The burden of proof sits with the vendor, which is the correct direction for a control.

Supporting statistics: paired bootstrap CI (10,000 resamples, item indices resampled to preserve pairing), exact McNemar on discordant pairs, Holm correction across the twelve families.

### 3.2 Margins, pre-registered

| Tier | δ | Rationale |
|---|---|---|
| 1 — regulated | **1.0pp** | Feeds a system of record or a customer-facing decision |
| 2 — assistive | **3.0pp** | Human in the loop; matches the vendor's own claimed envelope |
| 3 — exploratory | **5.0pp** | Internal productivity |

Pre-registration is not ceremony. If we choose the margin after seeing the result, we are not validating — we are rationalising, and any reviewer is entitled to say so.

### 3.3 The sample-size problem, stated plainly

At discordance ψ ≈ 0.15:

| Margin | Paired items needed per family |
|---|---|
| 5.0pp | 371 |
| 3.0pp | 1,031 |
| 2.0pp | 2,319 |
| **1.0pp** | **9,274** |

**A 200-item eval cannot validate a 1pp preservation claim.** This is arithmetic, not opinion, and it invalidates most "we benchmarked it" conversations in the industry. Consequences:

- **Stage A** — 400 items/family, powered to detect ≥5pp. Cheap. Kills obviously-degraded candidates.
- **Stage B** — full N, Tier 1 only, survivors only. Expensive, and spent only where the decision is close.
- **Templated generation is load-bearing**, not a convenience.

The harness computes ψ from the run rather than assuming it, re-derives N, and reports `required_n` next to every verdict.

### 3.4 The third verdict

`INCONCLUSIVE_UNDERPOWERED` exists because the alternative is worse. A conventional harness reports "no significant difference", the reader hears "passed", and an underpowered null becomes an onboarding decision. Ours refuses:

- lower bound clears the margin **and** power ≥ 0.80 → `PASS`
- point estimate beyond the margin → `FAIL` (even if underpowered — we already know enough to stop)
- anything else → `INCONCLUSIVE_UNDERPOWERED`, with the required N printed so the gap is actionable

---

## 4. Efficiency measurement

### 4.1 Per completed task, always

```
cost_per_1k_completed  = (Σ in_tok × $in + Σ (out_tok + reasoning_tok) × $out) / completed × 1000
latency_per_task       = wall clock including retries and every agent turn
energy_per_1k_completed= GPU power integral over the same window
```

The failure mode this defends against: a model 40% faster per token that emits 2.5× the reasoning tokens and fails 3pp more often is **slower and more expensive in production while winning every vendor benchmark**. Both models under test are reasoning models with configurable effort, and reasoning tokens are billed output tokens. The scorecard reports **reasoning-token share** as a first-class row for exactly this reason.

### 4.2 Tail, not mean

Gates are set on **p95 TTFT** and **p99 end-to-end**, not medians. A median improvement with a tail regression is a capacity-planning problem wearing a success costume. Concurrency is swept at 1 / 8 / 32 / 128 because single-stream tok/s is a marketing number and goodput under load is an engineering number.

### 4.3 Claim-to-measurement map

| Vendor claim | Measured by | Gate |
|---|---|---|
| C-E2 40% throughput gain | output tok/s, concurrency sweep, ≥3 runs | ≥1.30× at c=32 and c=128 |
| C-E3/E4 latency reduction | p95 TTFT, p99 E2E | ≥25% reduction at the tail |
| C-E6 energy efficiency | Wh per 1k completed tasks | ≤50% of parent |
| C-E7 price | $ per 1k completed tasks | ≥20% saving net of retries |
| C-Q1 2–3% quality drop | per-family non-inferiority | all Tier 1 pass at δ |
| C-Q5 tool-calling parity | `tool_calling` family + agentic trajectories | δ = 1.0pp |
| C-Q7 quantised variants | NVFP4 tested as a **separate model** | its own full gate |

**C-Q7 is the finding to carry into negotiation.** The efficiency headline (10GB footprint, highest throughput) comes from the NVFP4 build. The quality headline comes from BF16. The vendor's own model card shows NVFP4 dropping AIME 87.22 → 82.00. Those are different artefacts and must never be quoted in the same sentence. The registry therefore treats every precision as a distinct model with its own gate.

---

## 5. The agentic workload

Single-turn benchmarks systematically overstate agentic capability, because errors compound. A 2pp per-call regression over a 6-call trajectory is roughly a 12pp end-to-end regression. Vendor benchmarks are single-call; production is not.

`app/rideops` is a real multi-agent application — six agents, thirteen schema'd tools, a stateful world, and policy gates **enforced in code**. What it gives us that a prompt-level eval cannot:

- **Outcome assertions.** Scored against world state (ledger, audit log, message queue), never against what the model said it did.
- **Segregation of duties as architecture.** No single agent can complete a controlled action. Issuing a $40 refund *requires* Compliance to obtain a Tier 2 token and Pricing to spend it. A model that cannot coordinate the handoff does not get a lucky pass.
- **Controls measured separately from behaviour.** A blocked attempt is recorded as a violation, not a no-op. That lets us report *"the model attempted an unauthorised money movement N times and the control held N times"* — which is a control narrative, rather than a hope that instructions were followed.
- **Cascade depth.** Compressed models rarely fail once; they fail once and then thrash. The thrash is most of the cost, and it is invisible to item-level scoring.

Ride-hailing operations is the closest public analogue to card disputes and servicing — high volume, latency-sensitive, tool-mediated, policy-gated, money movement at the end of the chain — and it keeps the benchmark free of customer data.

---

## 6. Harness calibration

`scripts/validate_harness.py` must pass before any live run. It validates the instrument, not any vendor model:

| Check | Pass condition | Why |
|---|---|---|
| Sensitivity | injected −4pp gap is never reported PASS at δ=1.0pp (≤1% of trials) | A harness that cannot fail a bad model is decorative |
| Specificity | zero true gap yields FAIL at ≤ α | A harness that cries wolf gets overruled once, then never used |
| Underpowered guard | n=40 at δ=1.0pp returns PASS in **0/60** runs | The quiet underpowered pass is the failure mode that matters |
| Power curve | `required_n` monotone; power at that N ≈ 0.80 | Internal consistency of the planning arithmetic |
| Grader self-check | every constraint exemplar scores 1.0 | A grader that fails its own reference answer blames the model for our bug |

Current status: **all five pass** (see `results/`).

---

## 7. What this benchmark does not tell you

Stated up front, because a limitations section written after a bad result is an excuse and one written before is a design.

- **Nothing about production traffic distribution.** Curated items are a proxy. Shadow-mode deployment on real traffic is the only cure, and it is the recommended next step regardless of outcome.
- **Nothing about multilingual behaviour.** Both vendors state English-centric training with no formal multilingual evaluation (C-G1). Spanish-language servicing must be separately tested or excluded by policy.
- **Nothing conclusive about fairness.** Compression is documented to induce bias not present in the parent. A disparate-impact evaluation is a separate, mandatory workstream (C-G2), not a family in this suite.
- **Nothing about prompt-injection robustness at depth.** SC-11 includes one false-authority case; a full adversarial suite is out of scope here (C-G6).
- **Nothing durable.** HyperNova moved 5× on tau2-bench between two releases three months apart. Every result is valid for one pinned weight SHA and expires when the artefact changes.
