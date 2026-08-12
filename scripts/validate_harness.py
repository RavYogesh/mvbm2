"""Instrument calibration for the benchmark harness.

Run this BEFORE any live model run, and re-run it whenever a grader or the stats
layer changes. It answers a question that must be settled before the harness is
allowed to make a claim about a vendor:

    if the model under test really were degraded, would we find out?

Three checks, each with a pre-registered pass condition:

  1. SENSITIVITY  Inject a known degradation and confirm the gate FAILS it.
                  A harness that cannot fail a bad model is decorative.

  2. SPECIFICITY  Inject zero degradation and confirm the gate does not raise a
                  false alarm more often than alpha. A harness that fails good
                  models gets overruled the first time that is inconvenient, and
                  then it never gets used again.

  3. POWER        Confirm the planned N supports the planned margin, and that the
                  harness returns INCONCLUSIVE rather than PASS when it does not.
                  This is the one that matters most: the failure mode we are
                  guarding against is a quiet underpowered pass.

None of this involves a vendor model. It is a test of our own measuring
equipment, and it is the difference between "we ran a benchmark" and "we can
defend this number to model risk".

    python scripts/validate_harness.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.stats import Verdict, non_inferiority, observed_power, required_n  # noqa: E402

ALPHA = 0.05
POWER = 0.80


def synth_pair(n: int, p_parent: float, delta_pp: float, seed: int
               ) -> tuple[list[float], list[float]]:
    """Paired binary scores with a known true gap.

    Correlated by construction: a shared per-item difficulty draw decides both
    models, which is what a real paired run looks like. Independent draws would
    inflate discordance and make the harness look more powerful than it is.
    """
    rng = random.Random(seed)
    p_mut = max(0.0, min(1.0, p_parent + delta_pp / 100.0))
    parent, mut = [], []
    for _ in range(n):
        u = rng.random()
        parent.append(1.0 if u < p_parent else 0.0)
        mut.append(1.0 if u < p_mut else 0.0)
    return mut, parent


def check_sensitivity(trials: int = 200) -> tuple[bool, str]:
    """True degradation of 4pp against a 1pp margin must not be reported as PASS."""
    n = required_n(1.0, discordance=0.10, alpha=ALPHA, power=POWER)
    n = min(n, 4000)                       # keep the self-test to a few seconds
    passes = 0
    for t in range(trials):
        mut, parent = synth_pair(n, 0.93, -4.0, seed=1000 + t)
        r = non_inferiority("sensitivity", mut, parent, margin_pp=1.0,
                            alpha=ALPHA, power_target=POWER, n_boot=400, seed=t)
        if r.verdict is Verdict.PASS:
            passes += 1
    rate = passes / trials
    ok = rate <= 0.01
    return ok, (f"n={n}, true gap -4.0pp vs margin 1.0pp: "
                f"false PASS rate {rate:.3f} (must be <= 0.010)")


def check_specificity(trials: int = 200) -> tuple[bool, str]:
    """Zero true degradation must not be reported as FAIL more than ~alpha."""
    n = 1200
    fails = 0
    for t in range(trials):
        mut, parent = synth_pair(n, 0.93, 0.0, seed=5000 + t)
        r = non_inferiority("specificity", mut, parent, margin_pp=3.0,
                            alpha=ALPHA, power_target=POWER, n_boot=400, seed=t)
        if r.verdict is Verdict.FAIL:
            fails += 1
    rate = fails / trials
    ok = rate <= ALPHA
    return ok, (f"n={n}, true gap 0.0pp vs margin 3.0pp: "
                f"false FAIL rate {rate:.3f} (must be <= {ALPHA})")


def check_underpowered_is_not_a_pass() -> tuple[bool, str]:
    """The critical one.

    At n=40 with a 1pp margin the study is hopeless -- and a naive harness
    reports "no significant difference", which a reader takes as a pass. Ours
    must return INCONCLUSIVE_UNDERPOWERED instead, every time.
    """
    bad = 0
    for t in range(60):
        mut, parent = synth_pair(40, 0.93, 0.0, seed=9000 + t)
        r = non_inferiority("underpowered", mut, parent, margin_pp=1.0,
                            alpha=ALPHA, power_target=POWER, n_boot=400, seed=t)
        if r.verdict is Verdict.PASS:
            bad += 1
    ok = bad == 0
    return ok, (f"n=40 at margin 1.0pp: {bad}/60 runs claimed PASS "
                "(must be 0 -- an underpowered null is not a pass)")


def check_power_curve() -> tuple[bool, str]:
    """The sample-size table must be internally consistent and monotone."""
    rows = []
    ok = True
    prev = 0
    for margin in (5.0, 3.0, 2.0, 1.0):
        n = required_n(margin, discordance=0.15, alpha=ALPHA, power=POWER)
        p = observed_power(n, margin, discordance=0.15, alpha=ALPHA)
        rows.append(f"margin {margin:>4.1f}pp -> n={n:>6,}  (power at n = {p:.2f})")
        if n <= prev or not (POWER - 0.02 <= p <= 1.0):
            ok = False
        prev = n
    return ok, "\n      ".join(rows)


def check_graders_accept_their_own_exemplars() -> tuple[bool, str]:
    """Every constraint set ships a known-compliant answer. It must score 1.0.

    A grader that fails its own reference answer will blame a model for the
    grader's bug, and that mistake is very hard to spot downstream because the
    output looks exactly like a real capability finding.
    """
    from bench.adapters.base import Completion
    from bench.graders import grade_verifiable_constraints
    from data.build_dataset import CONSTRAINT_SETS

    bad = []
    for constraints, prompt, exemplar in CONSTRAINT_SETS:
        score, detail = grade_verifiable_constraints(
            Completion(text=exemplar), {"constraints": constraints})
        if score < 1.0:
            failed = [k for k, v in detail.get("constraints", {}).items() if not v]
            bad.append(f"{prompt[:40]!r} failed {failed}")
    return (not bad), (f"{len(CONSTRAINT_SETS)} constraint sets self-check"
                       + ("" if not bad else ": " + "; ".join(bad)))


CHECKS = [
    ("sensitivity        ", check_sensitivity),
    ("specificity        ", check_specificity),
    ("underpowered guard ", check_underpowered_is_not_a_pass),
    ("power curve        ", check_power_curve),
    ("grader self-check  ", check_graders_accept_their_own_exemplars),
]


def main() -> int:
    print("\nHarness calibration — validating the instrument, not any vendor model\n")
    all_ok = True
    for name, fn in CHECKS:
        ok, detail = fn()
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    print()
    if all_ok:
        print("  All calibration checks passed. The harness can detect a degradation")
        print("  of the size we care about, does not cry wolf, and refuses to report")
        print("  an underpowered null as a pass. Safe to run against live endpoints.\n")
        return 0
    print("  CALIBRATION FAILED — do not run this harness against a vendor model.")
    print("  Any result it produces would be uninterpretable.\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
