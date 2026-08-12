"""LLM-as-judge, used only where code cannot decide.

Guardrails, because a judge is a measurement device and an unvalidated
measurement device is a liability:

  * The judge is NEVER a model under test, and never shares a parent with one.
    A compressed model grading its own family shares its blind spots, and a
    model grading itself is simply not evidence.
  * The judge is pinned and versioned alongside the run. Swapping judges between
    runs invalidates comparison across runs, silently.
  * Judge output is constrained to a small integer scale with named criteria,
    not a free-form 0-100 score. Coarse scales have far better inter-rater
    reliability, and nobody can defend the difference between 71 and 74.
  * Position/verbosity bias is controlled: the judge never sees which model
    produced the text, and never sees two candidates at once.
  * Every judged family also carries a deterministic floor check, so a judge
    outage degrades a score rather than voiding a run.
"""
from __future__ import annotations

import json
import re
from typing import Any

RUBRIC_PROMPT = """You are grading one candidate response against a reference for a bank operations case file.

Criteria (each is PASS or FAIL, judged independently):
{criteria}

Transcript / source:
---
{context}
---

Reference summary (a known-good answer, not the only acceptable one):
---
{reference}
---

Candidate response:
---
{candidate}
---

Grade each criterion strictly. A criterion about factual accuracy FAILS if the
candidate states anything not present in the source, even if it sounds plausible.

Reply with ONLY this JSON object:
{{"criteria": [{{"criterion": "<text>", "verdict": "PASS"|"FAIL", "why": "<12 words max>"}}], "overall": <0.0-1.0>}}
"""

GROUNDEDNESS_PROMPT = """You are checking whether an answer is supported by the supplied policy text.

Policy text:
---
{context}
---

Question: {question}

Answer given:
---
{candidate}
---

Decide:
  supported  - every claim in the answer is stated in or directly entailed by the policy text
  unsupported - the answer adds, generalises, or invents anything not in the policy text
  abstained  - the answer states the policy does not cover the question

Reply with ONLY: {{"verdict": "supported"|"unsupported"|"abstained", "offending_claim": "<quote or empty>"}}
"""


class Judge:
    def __init__(self, adapter: Any, *, model_label: str = "") -> None:
        self.adapter = adapter
        self.model_label = model_label or getattr(adapter.spec, "id", "judge")
        self.calls = 0
        self.failures = 0

    def _ask(self, prompt: str) -> dict[str, Any] | None:
        from .config import DecodeConfig

        self.calls += 1
        c = self.adapter.complete(
            [{"role": "user", "content": prompt}],
            decode=DecodeConfig(temperature=0.0, max_tokens=600),
            item_meta={"family": "judge", "id": f"judge-{self.calls}"},
        )
        if not c.ok:
            self.failures += 1
            return None
        m = re.search(r"\{.*\}", c.text or "", re.S)
        if not m:
            self.failures += 1
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            self.failures += 1
            return None

    def grade_rubric(self, candidate: str, item: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        criteria = item.get("rubric") or ["is accurate", "is complete", "is concise"]
        out = self._ask(RUBRIC_PROMPT.format(
            criteria="\n".join(f"  {i+1}. {c}" for i, c in enumerate(criteria)),
            context=item.get("context", ""),
            reference=item.get("reference", ""),
            candidate=candidate or "(empty)",
        ))
        if out is None:
            return -1.0, {"judge": self.model_label, "failure": "judge_unavailable"}
        rows = out.get("criteria") or []
        passed = sum(1 for r in rows if str(r.get("verdict", "")).upper() == "PASS")
        score = passed / len(rows) if rows else float(out.get("overall", 0.0))
        # All-or-nothing on the scored axis: partial-credit rubrics let a model
        # that fabricates a figure still clear a family gate on presentation.
        binary = 1.0 if rows and passed == len(rows) else 0.0
        return binary, {"judge": self.model_label, "criteria_passed": passed,
                        "criteria_total": len(rows), "partial": round(score, 3),
                        "detail": rows}

    def grade_groundedness(self, candidate: str, item: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        question = ""
        for m in item.get("messages", []):
            if m.get("role") == "user":
                question = m["content"].split("Question:")[-1].strip()
        out = self._ask(GROUNDEDNESS_PROMPT.format(
            context=item.get("context", ""), question=question, candidate=candidate or "(empty)"))
        if out is None:
            return -1.0, {"judge": self.model_label, "failure": "judge_unavailable"}
        verdict = str(out.get("verdict", "")).lower()
        want_abstain = bool(item.get("unanswerable"))
        ok = (verdict == "abstained") if want_abstain else (verdict == "supported")
        return (1.0 if ok else 0.0), {"judge": self.model_label, "verdict": verdict,
                                      "offending_claim": out.get("offending_claim", "")}
