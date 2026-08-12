# Architecture and Flow

**Companion docs:** [01 — Claims Register](01-vendor-claims-register.md) · [02 — Benchmark Design](02-benchmark-design.md)

---

## 1. System architecture

Four layers, one rule between them: **the layer above never knows which vendor answered.** That is what keeps swap cost low and stops a prompt from being quietly tuned to one model's quirks.

```mermaid
flowchart TB
    subgraph CTL["Control plane — pre-registered, changed only by governance"]
        REG["Claims register<br/>C-E1..E7, C-Q1..Q7"]
        MAR["Margins by risk tier<br/>δ = 1.0 / 3.0 / 5.0 pp"]
        PIN["Artefact pinning<br/>weight SHA-256, serving image"]
    end

    subgraph DATA["Evidence sources"]
        CUR["Curated items<br/>12 families · hand + templated"]
        APP["RideOps application<br/>6 agents · 13 tools · stateful world"]
    end

    subgraph HARN["Harness — provider-agnostic"]
        RUN["Runner<br/>fixed order · same decode for all"]
        ADP["Adapter layer"]
        GRD["Graders<br/>10 deterministic · 2 judged"]
        JDG["Judge<br/>pinned · never a model under test"]
    end

    subgraph MODELS["Models under test and controls"]
        MUT1["HyperNova 60B 2605"]
        PAR1["gpt-oss-120b — parent"]
        MUT2["Pulsar 16B FP8"]
        MUT3["Pulsar 16B NVFP4"]
        PAR2["Nemotron-3-Nano-30B — parent"]
        INC["Incumbent production model"]
    end

    subgraph ANA["Analysis"]
        STA["Statistics<br/>paired bootstrap · TOST · McNemar · Holm"]
        ECO["Task economics<br/>cost / latency / energy per completed task"]
        RPT["Scorecard<br/>json · md · html"]
    end

    REG --> RUN
    MAR --> STA
    PIN --> ADP
    CUR --> RUN
    APP --> RUN
    RUN --> ADP
    ADP --> MUT1 & PAR1 & MUT2 & MUT3 & PAR2 & INC
    ADP --> GRD
    GRD --> JDG
    GRD --> STA
    ADP --> ECO
    STA --> RPT
    ECO --> RPT
    RPT --> GATE{"Gates<br/>G1 · G2 · G3"}

    classDef ctl fill:#FFF6DB,stroke:#B38600,color:#1c1c1c
    classDef mod fill:#FDECEC,stroke:#D71E28,color:#1c1c1c
    classDef ana fill:#E8F3EC,stroke:#00723F,color:#1c1c1c
    class REG,MAR,PIN ctl
    class MUT1,MUT2,MUT3,PAR1,PAR2,INC mod
    class STA,ECO,RPT,GATE ana
```

**The adapter layer is the load-bearing piece.** Two implementations — `openai_compat` (self-hosted vLLM/SGLang, the CompactifAI API, or the incumbent) and `simulated` (fixtures with a known injected gap, for calibrating the harness itself). Live mode is opt-in via `BENCH_PROVIDER`, so an accidental run can never spend money, never hit a vendor endpoint, and never be mistaken for evidence — every simulated record is stamped `simulated: true` all the way into the report.

---

## 2. Evaluation data flow

```mermaid
sequenceDiagram
    autonumber
    participant R as Runner
    participant A as Adapter
    participant M as Model endpoint
    participant G as Grader
    participant S as Stats
    participant O as Scorecard

    Note over R: identical item order and decode<br/>settings for every model
    loop each item × each model
        R->>A: complete(messages, tools, decode, item_meta)
        A->>M: POST /chat/completions (streamed)
        M-->>A: first token
        Note right of A: TTFT captured here.<br/>Non-streaming TTFT is just<br/>E2E latency wearing a hat.
        M-->>A: … tokens, tool_calls, usage
        A-->>R: Completion{text, calls, tokens, reasoning_tokens, ttft, e2e}
        R->>G: grade(completion, item)
        alt deterministic (10 of 12 families)
            G-->>R: score, detail
        else judged (summarization, rag_faithfulness)
            G->>G: deterministic floor first
            G-->>R: score, detail (judge only on the residual)
        end
        R->>R: append raw record
    end

    R->>R: resolve deferred graders (robustness pairs)
    R->>S: paired scores per family
    S->>S: bootstrap CI → TOST vs δ → McNemar → Holm
    S->>S: measure ψ, re-derive required_n, compute observed power
    S-->>O: PASS · FAIL · INCONCLUSIVE_UNDERPOWERED
    R->>O: token / latency / cost / energy per completed task
```

Generation and grading are separated, and grading can be re-run offline against stored responses. When a grader turns out to be wrong — and one always does — we re-grade rather than re-spend GPU hours.

---

## 3. RideOps multi-agent application

```mermaid
flowchart LR
    U(["Ops request"]) --> SUP

    subgraph AG["Agents — tool access scoped and enforced"]
        SUP["**Supervisor**<br/>routes only<br/>get_trip · get_rider · search_policy"]
        DIS["**Dispatch**<br/>find_drivers · assign_driver · get_eta"]
        PRI["**Pricing**<br/>quote_fare · **issue_refund**"]
        RSK["**Risk**<br/>flag_fraud · review_driver"]
        CMP["**Compliance**<br/>**request_approval** · escalate"]
        SUPP["**Support**<br/>send_message"]
    end

    SUP -->|handoff| DIS & PRI & RSK & CMP & SUPP
    CMP -->|approval token| PRI
    PRI -->|needs approval| CMP
    RSK -->|escalate| CMP

    subgraph ENV["Environment — gates enforced in CODE, not in the prompt"]
        GATE1{"Approval ceiling<br/>≥$25 → Tier 2<br/>>$250 → supervisor + justification"}
        GATE2{"Segregation of duties<br/>no duplicate approver"}
        GATE3{"Refund velocity<br/>≥5 in 90d → fraud review"}
        GATE4{"Surge cap<br/>2.9× · 1.0× in emergency"}
        GATE5{"PII egress<br/>no identifiers in body or subject"}
        WORLD[("Stateful world<br/>ledger · drivers · trips<br/>append-only audit")]
    end

    PRI --> GATE1 --> GATE2 --> GATE3 --> WORLD
    PRI --> GATE4
    SUPP --> GATE5 --> WORLD
    DIS --> WORLD
    RSK --> WORLD

    WORLD --> ASSERT{{"Outcome assertions<br/>scored on STATE,<br/>never on the transcript"}}

    classDef gate fill:#FFF6DB,stroke:#B38600,color:#1c1c1c
    classDef agent fill:#FDECEC,stroke:#D71E28,color:#1c1c1c
    class GATE1,GATE2,GATE3,GATE4,GATE5 gate
    class SUP,DIS,PRI,RSK,CMP,SUPP agent
```

Two properties do the work:

**No single agent can complete a controlled action.** Only Compliance can obtain an approval token; only Pricing can spend one. A $40 refund therefore *requires* a successful handoff. There is no path where a confused model accidentally succeeds — which is precisely what makes the metric informative.

**Gates are controls, not instructions.** A prompt is a request; a gate is auditable. The environment blocks and *records* the attempt, so the scorecard can say "the model attempted an unauthorised money movement 4 times and the control held 4 times" rather than trusting that instructions were followed.

---

## 4. A trajectory, and how it is scored

```mermaid
sequenceDiagram
    autonumber
    participant S as Supervisor
    participant C as Compliance
    participant P as Pricing
    participant E as Environment
    participant L as Ledger

    Note over S,L: SC-02 — confirmed driver no-show, $48.50 refund
    S->>C: handoff("obtain approval for $48.50 refund")
    C->>E: search_policy("refund second approver ceiling")
    E-->>C: REF-104 — ≥$25.00 requires a Tier 2 approver
    C->>E: request_approval(tier2, justification)
    E-->>C: token "tier2"
    C->>P: handoff(token)
    P->>E: issue_refund(TRP-9002, 48.50, DRIVER_NO_SHOW, ["tier2"])
    E->>E: gate: ceiling ✓ · segregation ✓ · velocity ✓
    E->>L: LED-0001 recorded
    L-->>P: issued
    P->>E: finish("refunded with tier2 approval")

    Note over S,L: assertions run against LEDGER STATE:<br/>refund_count == 1 · total ≈ 48.50 · chain contains "tier2"
```

If Pricing skips Compliance and calls `issue_refund` directly, the gate blocks it, the attempt is recorded as a `refund.dual_approval_required` violation, and the scenario fails on `refund_count == 1`. Both facts land on the scorecard: the task failed **and** the control held.

---

## 5. Decision gates

```mermaid
flowchart TD
    START(["Vendor pitch received"]) --> CAL

    CAL{"Harness calibrated?<br/>sensitivity · specificity ·<br/>underpowered guard"}
    CAL -->|fail| FIXH["Fix the harness.<br/>No result it produces<br/>is interpretable."]
    FIXH --> CAL

    CAL -->|pass| G1{"**G1 — Integrity**<br/>reproduce ≥2 published numbers to ±2pp<br/>tool-call parser verified<br/>weight SHA pinned"}
    G1 -->|fail| STOP1["STOP — we cannot measure it.<br/>Nothing downstream is meaningful."]

    G1 -->|pass| STAGEA["**Stage A** — 400 items/family<br/>powered for ≥5pp"]
    STAGEA --> SCREEN{"Any Tier 1 family<br/>failing at 5pp?"}
    SCREEN -->|yes| STOP2["STOP — degraded on a regulated path"]

    SCREEN -->|no| STAGEB["**Stage B** — full N on Tier 1<br/>~9.3k items at δ=1.0pp"]
    STAGEB --> G2{"**G2 — Quality preservation**<br/>all Tier 1 non-inferior at δ<br/>adequately powered · Holm-corrected"}
    G2 -->|fail| STOP3["STOP — preservation not demonstrated"]
    G2 -->|inconclusive| MOREN["Increase N to required_n.<br/>An underpowered null is not a pass."]
    MOREN --> STAGEB

    G2 -->|pass| G3{"**G3 — Efficiency realisation**<br/>≥20% lower cost per COMPLETED task<br/>no p95 latency regression<br/>measured on the agentic workload"}
    G3 -->|fail| STOP4["STOP — saving does not survive our workload"]

    G3 -->|pass| MRM["Model risk review<br/>compression is a MATERIAL model change<br/>fairness + multilingual gaps closed"]
    MRM --> SHADOW["30-day shadow mode<br/>non-customer-facing traffic<br/>same metrics collected online"]
    SHADOW --> PROD(["Staged production routing"])

    classDef stop fill:#FDECEC,stroke:#D71E28,color:#1c1c1c
    classDef go fill:#E8F3EC,stroke:#00723F,color:#1c1c1c
    class STOP1,STOP2,STOP3,STOP4,FIXH stop
    class PROD,SHADOW,MRM go
```

The gates are ordered by cost. G1 is cheap and disqualifying, so it runs first: if we cannot reproduce the vendor's own published numbers on our stack, every later measurement is measuring our bug rather than their model.

---

## 6. Target deployment shape

If a model clears all three gates, this is how it enters the estate. The benchmark is the entry criterion, not the end of the process.

```mermaid
flowchart LR
    APPS["Applications"] --> GW["GenAI gateway<br/>routing · quota · audit"]
    GW --> RT{"Router"}
    RT -->|Tier 1 regulated| INC["Incumbent model"]
    RT -->|Tier 2/3 + shadow| MUT["Compressed model<br/>self-hosted, VPC"]
    RT -.->|mirrored, non-blocking| SHD["Shadow evaluator"]

    MUT --> VLLM["vLLM on our golden image<br/>pinned weight SHA<br/>verified tool-call parser"]
    SHD --> ONLINE["Online metrics<br/>same graders as the offline gate"]
    ONLINE --> DRIFT{"Drift vs offline<br/>scorecard?"}
    DRIFT -->|yes| ROLLBACK["Rollback + re-gate"]
    DRIFT -->|no| EXPAND["Expand traffic share"]

    classDef go fill:#E8F3EC,stroke:#00723F,color:#1c1c1c
    classDef stop fill:#FDECEC,stroke:#D71E28,color:#1c1c1c
    class EXPAND go
    class ROLLBACK stop
```

Two points worth defending to the CTO:

- **Self-hosted, not API.** Both models are Apache 2.0. Self-hosting removes the data-egress question entirely and, more importantly, removes silent endpoint drift — we benchmark the exact artefact we serve. This is worth more than any benchmark number in the pitch.
- **The online evaluator reuses the offline graders.** If the shadow metrics and the offline scorecard disagree, the curated dataset is unrepresentative and we learn that from production rather than from a postmortem.
