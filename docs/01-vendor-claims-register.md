# Vendor Claims Register — Multiverse Computing (Pulsar 16B, HyperNova 60B)

**Owner:** GenAI Platform Engineering
**Purpose:** Convert marketing claims into falsifiable, testable propositions with pre-registered pass/fail criteria, before any model touches our ecosystem.
**Status:** Draft for CTO review
**Date compiled:** 2026-08-13

---

## 0. Why this document exists

A vendor benchmark is an *assertion*. A bank cannot onboard an inference-layer component on an assertion. This register does three things:

1. Records **exactly what was claimed**, with source and date, so the claim cannot drift during negotiation.
2. Restates each claim as a **falsifiable hypothesis** with a pre-registered decision rule (margin, α, N). Pre-registration matters: if we pick the threshold after seeing results, we are not validating, we are rationalising.
3. Names the **failure mode we are actually worried about** for each claim — which is rarely the headline metric.

The core asymmetry: the vendor optimises for *average benchmark preservation*. We care about *tail behaviour under our workloads*. Compression literature is consistent on this — aggregate scores hold while specific behaviours (refusal calibration, fairness, long-tail format adherence, tool-schema fidelity) degrade disproportionately, and aggregate metrics systematically hide it.

---

## 1. Company and technology background

| Item | Finding | Source |
|---|---|---|
| Vendor | Multiverse Computing (San Sebastián, Spain) | [Wikipedia](https://en.wikipedia.org/wiki/Multiverse_Computing) |
| Core tech | **CompactifAI** — LLM compression using *tensor networks* (a mathematical framework borrowed from quantum many-body physics), plus knowledge distillation and quantisation | [ESANN 2025 paper](https://www.esann.org/sites/default/files/proceedings/2025/ES2025-8.pdf) |
| Funding | $570M Series C at ~$1.7B valuation, July 2026 | [SiliconANGLE](https://siliconangle.com/2026/07/28/ai-model-compression-startup-multiverse-raises-570m-1-7b-valuation/) |
| Distribution | Hugging Face (Apache 2.0 open weights) + CompactifAI API on AWS Marketplace | [HF org](https://huggingface.co/MultiverseComputingCAI/models), [AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-grheufbliumya) |
| Model families | `Pulsar` (15–20B active-param efficiency tier), `HyperNova` (55–65B tier), `LittleLamb` (0.3B edge tier) | HF org listing |

**Platform-relevant read:** Apache 2.0 open weights materially changes the risk calculus. We can self-host in our own VPC, which removes the third-party data-egress question entirely and lets us run this benchmark against *weights we control* rather than an endpoint the vendor can silently change under us. This is the single most important commercial fact in the pitch, and it is worth more than any of the benchmark numbers below.

---

## 2. Model-under-test lineage

Both models are **derivatives**, not ground-up trains. This is central to the validation design: for every claim there exists a natural *paired baseline* — the uncompressed parent. That makes this a paired-difference study, which is far more statistically powerful than a free-for-all leaderboard comparison.

```
NVIDIA Nemotron-3-Nano-30B-A3B  ──CompactifAI──►  Pulsar 16B
  31.6B total / 3.6B active                        16.15B total / 3.1B active
  Hybrid Mamba2-Transformer MoE                    (~50% param reduction)

OpenAI gpt-oss-120B             ──CompactifAI──►  HyperNova 60B (2602 → 2605)
  ~120B total, 61–65GB weights                     58.7–60B total / 4.8B active
  Decoder-only MoE                                 32GB weights (~50% reduction)
```

| Attribute | Pulsar 16B | HyperNova 60B 2605 |
|---|---|---|
| Parent | Nemotron-3-Nano-30B-A3B | openai/gpt-oss-120b |
| Total / active params | 16.15B / 3.1B (19.28% activation) | 58.7–60B / 4.8B |
| Precisions published | BF16, FP8, NVFP4 | BF16/U8, GGUF |
| Weights on disk | 59GB (BF16) → 16GB (FP8) → 10GB (NVFP4) | 32GB (vs 61–65GB parent) |
| Context | up to 1M tokens (inherited) | 131K tokens |
| License | Apache 2.0 | Apache 2.0 |
| Serving stack | vLLM 0.12.0+, needs `nano_v3` reasoning parser + `qwen3_coder` tool-call parser | vLLM 0.13.0+, SGLang; harmony response format |
| Released | 2026-06-23 | 2026-05-26 (2602 in Feb) |

> **Engineering flag (pre-empts a bad surprise later):** Pulsar requires a *non-default* vLLM reasoning-parser plugin and a tool-call parser borrowed from a different model family (`qwen3_coder`). Tool-call parsing done by a mismatched parser is a classic silent-failure source — malformed calls get dropped rather than erroring. **BM-07 in the test plan exists specifically to catch this.** Our platform's model-serving golden path must be proven to support these flags before any capability claim is even meaningful.

---

## 3. The claims register

Each claim gets an ID we will carry through the code, the results, and the CTO deck, so a number on a slide can always be traced back to a specific vendor sentence.

### 3.1 Efficiency claims

| ID | Claim as stated | Source | Falsifiable restatement | Pre-registered pass criterion |
|---|---|---|---|---|
| **C-E1** | CompactifAI reduces model hardware footprint "up to 80–95%" | vendor / press | Served weight footprint of MUT ≤ 50% of parent at matched precision | Measured `nvidia-smi` weight residency ≤ 55% of parent. *Note: the 95% headline refers to the whole product line's extreme settings, NOT these two models — both are ~50%. Do not let this number appear in any internal doc unqualified.* |
| **C-E2** | Pulsar: **4,808 tok/s** (FP8), 4,735 (NVFP4) vs BF16 3,760 → "**40% throughput gain**" on B200 | [Multiverse](https://multiversecomputing.com/resources/pulsar-16b-built-by-multiverse-computing-validated-by-nvidia) | At matched hardware/concurrency/precision, MUT output throughput ≥ 1.30× parent | ≥1.30× at concurrency 32 **and** 128, ≥3 runs, on our hardware |
| **C-E3** | Pulsar: TTFT 1.80s → ~1.25s (B200 FP8); L40S "30% latency improvement", 2.00s → 1.40s | Multiverse | p50 and **p95** TTFT reduction ≥ 25% vs parent | p95 (not p50) is the gate — tail latency is what breaks an SLO |
| **C-E4** | HyperNova on AWS: **+39.5% throughput**, **−36% P99 latency**, up to **−50.8% TTFT** vs gpt-oss-120B | vendor/AWS listing | Same, measured under our concurrency profile | ≥+30% throughput AND ≥−25% P99, both required |
| **C-E5** | HyperNova: 5,210 tok/s @ concurrency 128, TTFT 4.85s median, H200, vLLM 0.18.0 | [HF card](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2605) | Reproduce within ±15% on equivalent hardware | Reproduction within ±15%, else vendor must explain config delta |
| **C-E6** | "84% greater energy efficiency" (2025 Llama-family claim) | vendor 2025 | Wh per 1,000 *completed tasks* ≤ 50% of parent | Energy measured per **task**, not per token — see §4.1 |
| **C-E7** | API price $0.04 / $0.14 per 1M in/out tokens | [AI Flash Report](https://aiflashreport.com/models/hypernova-60b/) | Total cost per 1,000 completed tasks < parent | Cost per *task*, ≥20% saving net of retries and reasoning tokens |

### 3.2 Quality-preservation claims

| ID | Claim as stated | Source | Falsifiable restatement | Pre-registered pass criterion |
|---|---|---|---|---|
| **C-Q1** | Compression to ~50% with "only a **2–3% drop** in performance", vs "industry standard 20–30% loss" | vendor | Per-family quality delta vs parent is **non-inferior** at margin δ | **TOST non-inferiority, δ = 3.0pp, α = 0.05**, per task family. Regulated families use δ = 1.0pp (§4.3) |
| **C-Q2** | Pulsar AIME25 **87.22** vs parent 87.66 (−0.44) | HF card | Reproduce ±2pp under our decode settings | Reproduce, and hold under greedy decode (vendor used temp=1.0) |
| **C-Q3** | Pulsar GPQA-D **71.41** vs parent 74.04 (−2.63); MMLU-Pro **74.78** vs 78.90 (−4.12) | HF card | — | **MMLU-Pro is −4.12pp — already outside the vendor's own "2–3%" envelope.** Flag as claim/evidence inconsistency in negotiation |
| **C-Q4** | Pulsar beats gpt-oss-20B by +14 (IFBench) and +11 (BFCL-v4) | vendor | — | Irrelevant to our decision. Wrong baseline — we care about parent-vs-compressed, not vs an unrelated model. Do not cite |
| **C-Q5** | HyperNova "retains nearly the same tool-calling capability" as gpt-oss-120B | vendor | Tool-call schema validity + arg exactness non-inferior at δ = 2.0pp | Tool calling is our highest-value path; tightest margin |
| **C-Q6** | HyperNova 2605 vs 2602: 5× tau2-bench agentic tool use, 2× Terminal-Bench, 1.5× BFCL-v4 | vendor | — | Version-over-version, not vs-parent. Tells us the **product is moving fast** → version pinning is mandatory (§5) |
| **C-Q7** | HyperNova NVFP4/quantised variants show "minor score degradation"; Pulsar NVFP4 AIME drops 87.22 → **82.00** | HF card | Quantised variant delta measured separately | **−5.2pp on the variant that delivers the 10GB footprint.** The efficiency headline and the quality headline come from *different builds*. This is the single most important finding in this register |

### 3.3 Claims with no evidence supplied

| ID | Gap | Why it matters to us |
|---|---|---|
| **C-G1** | No non-English evaluation ("English-centric training data", no formal multilingual eval) — stated by vendor | Spanish-language servicing content is in scope for us; must be tested or excluded by policy |
| **C-G2** | No fairness / disparate-impact evaluation of the compressed model | Compression is documented to induce **new** bias not present in the parent ([arXiv 2605.15208](https://arxiv.org/html/2605.15208v1)). Under SR 11-7 / ECOA-adjacent review this is a blocking gap, not a nice-to-have |
| **C-G3** | No refusal-calibration or over-refusal data | Compression shifts refusal boundaries in both directions. Over-refusal is a silent CX/throughput tax |
| **C-G4** | The one "independent" arXiv paper ([2507.08836](https://arxiv.org/abs/2507.08836)) is authored by **Multiverse Computing employees** | Must not be characterised as third-party validation. It is vendor research |
| **C-G5** | Artificial Analysis lists HyperNova 60B at Intelligence Index 18 (#10 of 63 in class) but **speed/latency data unavailable** | The only genuinely independent scorer has not verified the *efficiency* claims — which are the entire pitch |
| **C-G6** | No published prompt-injection / tool-abuse robustness for the compressed models | Agentic deployment with tool access is our target use; this is the top OWASP-LLM risk |

---

## 4. Methodological positions we are taking

### 4.1 Efficiency is measured per completed task, never per token

This is the most common way a compression pitch survives evaluation it should have failed. A model that is 40% faster per token but emits 2× the reasoning tokens, or needs a second attempt because it produced malformed JSON, is **slower and more expensive** in production while winning every vendor benchmark.

Our unit of account throughout:

```
cost_per_1k_successful_tasks  =  (Σ input_tok × $in + Σ output_tok × $out) / successful_tasks × 1000
latency_per_successful_task   =  wall-clock including retries and agent turns
energy_per_1k_tasks           =  Wh, GPU power integral over the same window
```

Reasoning models make this acute: both MUTs are reasoning models with configurable reasoning effort, and reasoning tokens are billed output tokens. **BM-EFF-02 measures the reasoning-token tax explicitly.**

### 4.2 Paired design, parent as the control

Every item is run against `{parent, MUT}` on the same harness, same decode settings, same prompt, same seed. We test the *paired difference*, which removes item difficulty as a variance source and cuts the N we need by roughly an order of magnitude.

Baselines per MUT:

| MUT | Primary control | Secondary reference |
|---|---|---|
| Pulsar 16B (BF16 / FP8 / NVFP4) | Nemotron-3-Nano-30B-A3B | our current production model |
| HyperNova 60B 2605 | gpt-oss-120b | our current production model |

The secondary reference answers the question the CTO will actually ask — *"is this better than what we run today?"* — which is a different question from *"did compression preserve quality?"* and must not be conflated.

### 4.3 Non-inferiority, not superiority

The vendor's claim is a **preservation** claim. The correct statistical instrument is a one-sided non-inferiority test, not a significance test on the difference.

- H₀ (what we assume until disproven): `quality(MUT) < quality(parent) − δ` — i.e. the model **is** materially worse
- H₁ (what the vendor must demonstrate): `quality(MUT) ≥ quality(parent) − δ`
- We reject H₀ only if the **upper bound of the one-sided 95% CI on the degradation** falls inside δ

This is deliberately the conservative direction: **absence of evidence of degradation is not evidence of preservation.** A small, underpowered eval that finds "no significant difference" fails our gate, because it never had the power to find one.

Margin δ by risk tier:

| Tier | Task families | δ | Rationale |
|---|---|---|---|
| **Tier 1 — regulated** | tool_calling, json_structured, extraction (PII), safety_refusal, rag_faithfulness | **1.0pp** | Feeds a system of record or a customer-facing decision |
| **Tier 2 — assistive** | classification, summarization, long_context, code_gen | **3.0pp** | Human in the loop; matches vendor's own claimed envelope |
| **Tier 3 — exploratory** | reasoning_math, instruction_following, robustness | **5.0pp** | Internal productivity |

Tier 1 at δ=1.0pp is stricter than the vendor's own 2–3% claim. That is intentional and defensible: the vendor's claim is an *average across benchmarks*; ours is a *floor on specific regulated paths*.

### 4.4 Power, stated in advance — and the uncomfortable arithmetic

For a paired binary design with discordance ψ ≈ 0.15, the item count needed to *demonstrate* non-inferiority at α=0.05, power=0.80 is:

| Margin δ | Paired items required per family |
|---|---|
| 5.0pp | **≈ 371** |
| 3.0pp | **≈ 1,030** |
| 2.0pp | **≈ 2,320** |
| 1.0pp | **≈ 9,270** |

This is the single most consequential number in the plan and it is routinely ignored. **A 200-item hand-curated eval cannot validate a 1pp preservation claim.** Not "is difficult to" — cannot, arithmetically. Any vendor or internal deck that claims otherwise is reporting an underpowered null as a pass.

Two consequences we design around:

1. **Staged testing.** Stage A is a 300-item screening pass per family, powered to catch a ≥5pp regression. Families that fail Stage A are done — we stop and report. Only survivors go to Stage B at full N. This spends GPU budget on the models that deserve it, and most of the compute lands on Tier 1 where it matters.
2. **Templated generation is mandatory, not a shortcut.** Tier 1 families reach their N via schema-driven item generation from our own real tool schemas and policy corpus (`data/generators/`), with a hand-curated core for construct validity. Hand-curation buys realism; generation buys statistical power. We need both, and neither substitutes for the other.

The harness ships the calculator (`bench/stats.py::required_n`), measures ψ from the pilot rather than assuming it, and returns a **third verdict — `INCONCLUSIVE_UNDERPOWERED`** — that is reported as prominently as a failure. An underpowered pass is the mechanism by which a bad model gets onboarded, and it looks identical to a good result unless the harness is built to refuse it.

### 4.5 What we deliberately do not do

- **We do not re-run AIME/GPQA/MMLU-Pro as our decision basis.** They are contamination-prone, publicly optimised against, and have near-zero construct validity for card servicing or dispute handling. We reproduce two of them purely as a *harness sanity check* — if we cannot reproduce the vendor's own published number to ±2pp, our harness is wrong, and we fix that before trusting anything else it says.
- **We do not accept vendor-run evaluations**, including on vendor hardware.
- **We do not evaluate the API endpoint as a proxy for self-hosted weights.** They are different artefacts with different failure modes.

---

## 5. Supply-chain and operational risk

| Risk | Evidence | Mitigation |
|---|---|---|
| **Rapid version churn** | HyperNova shipped 2602 → 2605 in ~3 months with 5× behaviour change on tau2-bench (C-Q6) | Pin by weight SHA-256, not tag. Re-run the full gate on every version. Contractual notice period for deprecation |
| **Silent endpoint drift** (API path) | Managed endpoint can change under a stable model name | Prefer self-hosted Apache-2.0 weights. If API is used, run a daily canary (§ `scripts/canary.py`) |
| **Non-standard serving config** | Pulsar needs a plugin reasoning parser + cross-family tool parser | Prove on our golden vLLM image before commercial commitment; treat parser mismatch as a P1 defect class |
| **Parent-model licence inheritance** | Derivatives of gpt-oss-120b and Nemotron | Legal to confirm downstream Apache 2.0 grant is clean through the derivation chain |
| **Concentration** | Startup, 18 months post-Series-C | Portability: our adapter layer keeps swap cost low; no vendor-specific prompt formats in application code |
| **Model risk governance** | SR 11-7 treats this as a model change | Compression is a **material model change**, not a config change. Full MRM review, not a patch note |

---

## 6. Decision gates

The benchmark produces a verdict, not a score. Three gates, evaluated in order; a failure at any gate stops the process there.

| Gate | Question | Rule |
|---|---|---|
| **G1 — Integrity** | Can we even serve and measure it correctly? | Harness reproduces ≥2 vendor-published benchmark numbers to ±2pp; tool-call parser verified; weights SHA pinned. **Fail ⇒ stop, no further testing is meaningful** |
| **G2 — Quality preservation** | Does compression preserve what we need? | All **Tier 1** families pass non-inferiority at their δ, adequately powered, Holm-corrected. No new safety/fairness regression |
| **G3 — Efficiency realisation** | Does the saving survive contact with our workload? | ≥20% reduction in cost per 1,000 **completed tasks** AND p95 latency non-regression, measured on the agentic workload — not on single-turn prompts |

**Recommended posture regardless of outcome:** shadow-mode deployment on non-customer-facing traffic for 30 days before any production routing, with the same metrics collected online. A benchmark is a prior, not a proof.

---

## Sources

- [Multiverse Computing — Pulsar 16B: Built by Multiverse Computing, Validated by NVIDIA](https://multiversecomputing.com/resources/pulsar-16b-built-by-multiverse-computing-validated-by-nvidia)
- [Multiverse Computing — Opens Full Access to HyperNova 60B 2602 on Hugging Face](https://multiversecomputing.com/resources/multiverse-computing-opens-full-access-to-hypernova-60b-2602-on-hugging-face)
- [GlobeNewswire — Multiverse Computing Launches Pulsar 16B in collaboration with NVIDIA](https://www.globenewswire.com/news-release/2026/06/23/3315999/0/en/multiverse-computing-launches-pulsar-16b-in-collaboration-with-nvidia-frontier-grade-reasoning-at-half-the-parameters.html)
- [Hugging Face — MultiverseComputingCAI/Pulsar-16B-BF16](https://huggingface.co/MultiverseComputingCAI/Pulsar-16B-BF16)
- [Hugging Face — MultiverseComputingCAI/Hypernova-60B-2605](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2605)
- [Hugging Face — MultiverseComputingCAI model index](https://huggingface.co/MultiverseComputingCAI/models)
- [AWS Marketplace — CompactifAI HyperNova 60B](https://aws.amazon.com/marketplace/pp/prodview-grheufbliumya)
- [Artificial Analysis — HyperNova 60B 2605](https://artificialanalysis.ai/models/hypernova-60b)
- [AI Flash Report — HyperNova 60B pricing](https://aiflashreport.com/models/hypernova-60b/)
- [arXiv 2507.08836 — Accuracy and Consumption analysis from a compressed model by CompactifAI](https://arxiv.org/abs/2507.08836) *(vendor-authored)*
- [arXiv 2605.15208 — Quantization Undoes Alignment: Bias Emergence in Compressed LLMs](https://arxiv.org/html/2605.15208v1)
- [arXiv 2407.09141 — Accuracy is Not All You Need](https://arxiv.org/pdf/2407.09141)
- [ESANN 2025 — CompactifAI: Extreme Compression of Large Language Models](https://www.esann.org/sites/default/files/proceedings/2025/ES2025-8.pdf)
- [AIwire — CompactifAI on Intel Xeon 6](https://www.hpcwire.com/aiwire/2026/07/23/multiverse-computing-says-compactifai-nearly-doubles-llama-3-3-performance-on-intel-xeon-6/)
- [SiliconANGLE — Multiverse raises $570M at $1.7B valuation](https://siliconangle.com/2026/07/28/ai-model-compression-startup-multiverse-raises-570m-1-7b-valuation/)
