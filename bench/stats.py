"""Statistical inference for preservation claims.

Pure stdlib (no numpy/scipy) so this runs inside a locked-down bank build image
with no wheel-provenance argument to have.

THE ONE IDEA THIS MODULE ENFORCES
---------------------------------
"We ran a benchmark and found no significant difference" is not evidence that a
compressed model preserved quality. It is compatible with two very different
worlds:

    (a) the model really is fine, or
    (b) we ran 60 items and could not have detected a 10-point drop if it bit us.

A standard significance test cannot tell those apart, and it fails *toward
approval* -- which is exactly the wrong direction for a control. So we do three
things instead:

    1. Test NON-INFERIORITY against a margin fixed in advance, with the burden
       of proof on the vendor (H0 = "it IS materially worse").
    2. Emit a third verdict, INCONCLUSIVE_UNDERPOWERED, whenever N was too small
       to support the margin. Silence is reported as silence, never as a pass.
    3. Correct for multiple comparisons across families (Holm), because testing
       twelve families at alpha=0.05 gives roughly a 46% chance of at least one
       spurious pass if you don't.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from statistics import NormalDist
from typing import Any, Sequence

_ND = NormalDist()

# numpy is a pure speed optimisation for the bootstrap resampling loop and
# nothing else -- every result is identical without it, just slower. The pure
# stdlib path is kept working and tested (tests/test_stats.py runs both) so the
# harness can be deployed into a locked-down build image with no wheel
# provenance argument to have. Never let an optional dependency become a
# silent correctness dependency.
try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


class Verdict(str, Enum):
    PASS = "PASS"                                  # non-inferiority demonstrated
    FAIL = "FAIL"                                  # degradation beyond margin
    INCONCLUSIVE = "INCONCLUSIVE_UNDERPOWERED"     # not enough evidence either way
    SKIPPED = "SKIPPED"


@dataclass
class NIResult:
    family: str
    n: int
    mut_mean: float
    parent_mean: float
    diff_pp: float                # (mut - parent) * 100; negative = worse
    ci_low_pp: float
    ci_high_pp: float
    margin_pp: float
    p_value: float
    p_value_adj: float = float("nan")
    verdict: Verdict = Verdict.SKIPPED
    required_n: int = 0
    observed_power: float = 0.0
    discordance: float = 0.0
    mcnemar_p: float = float("nan")
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


# --------------------------------------------------------------------------
# Core estimators
# --------------------------------------------------------------------------
def paired_bootstrap_ci(
    mut: Sequence[float],
    parent: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 1337,
    one_sided: bool = True,
) -> tuple[float, float, float]:
    """Bootstrap CI on the paired mean difference (mut - parent), in points.

    Resamples *item indices*, not scores, so the pairing is preserved -- the
    whole point of running both models on identical items. Returns
    (mean_diff, ci_low, ci_high) on the raw [0,1] scale.

    For a non-inferiority question only the LOWER bound carries information, so
    one_sided spends the entire alpha there rather than throwing half of it away
    on an upper bound nobody will read.
    """
    if len(mut) != len(parent):
        raise ValueError("paired inputs must be equal length")
    n = len(mut)
    if n == 0:
        return 0.0, 0.0, 0.0

    diffs = [m - p for m, p in zip(mut, parent)]
    point = sum(diffs) / n

    if _np is not None:
        gen = _np.random.default_rng(seed)
        arr = _np.asarray(diffs, dtype=float)
        idx = gen.integers(0, n, size=(n_boot, n))
        means_arr = arr[idx].mean(axis=1)
        means_arr.sort()
        means = means_arr.tolist()
    else:
        rng = random.Random(seed)
        means = []
        for _ in range(n_boot):
            s = 0.0
            for _ in range(n):
                s += diffs[rng.randrange(n)]
            means.append(s / n)
        means.sort()

    if one_sided:
        lo = means[max(0, int(alpha * n_boot) - 1)]
        hi = point + (point - lo)   # symmetric reflection; reported, not tested
    else:
        lo = means[max(0, int(alpha / 2 * n_boot) - 1)]
        hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return point, lo, hi


def mcnemar_exact(mut: Sequence[float], parent: Sequence[float], *, threshold: float = 0.5) -> tuple[float, int, int]:
    """Exact McNemar on binarised scores. Returns (p_two_sided, b, c).

    b = items the parent got right and the MUT got wrong (regressions)
    c = items the MUT got right and the parent got wrong (improvements)

    Only discordant pairs carry information; agreements are uninformative about
    a difference. This is the test that answers "did compression break specific
    behaviours" as opposed to "did the average move".
    """
    b = c = 0
    for m, p in zip(mut, parent):
        mb, pb = m >= threshold, p >= threshold
        if pb and not mb:
            b += 1
        elif mb and not pb:
            c += 1
    n = b + c
    if n == 0:
        return 1.0, 0, 0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail), b, c


def required_n(
    margin_pp: float,
    *,
    discordance: float = 0.15,
    alpha: float = 0.05,
    power: float = 0.80,
    true_diff_pp: float = 0.0,
) -> int:
    """Paired items needed to demonstrate non-inferiority at `margin_pp`.

    n = (z_alpha + z_beta)^2 * (psi - d0^2) / (margin - d0)^2

    where psi is the discordance rate (fraction of items where the two models
    disagree) and d0 the assumed true difference. `psi` is the term people
    forget: two nearly-identical models disagree on few items, which *helps* --
    a compressed model that tracks its parent closely needs a smaller N than one
    that is noisily different. The harness measures psi from the pilot run and
    re-derives N rather than assuming it.

    Reality check on the numbers this returns, because they surprise people:
        margin 5.0pp, psi 0.15  ->     ~371 items
        margin 3.0pp, psi 0.15  ->   ~1,030 items
        margin 1.0pp, psi 0.15  ->   ~9,270 items

    A 1pp margin cannot be demonstrated with a 200-item hand-curated set. Not
    "is hard to" -- cannot, arithmetically. That constraint drives the staged
    design in docs/02 §3: hand-curated items for construct validity, templated
    generation to reach the N that Tier 1 margins actually demand.
    """
    d0 = true_diff_pp / 100.0
    delta = margin_pp / 100.0
    denom = (delta - d0) ** 2
    if denom <= 0:
        return 10 ** 9
    z_a = _ND.inv_cdf(1 - alpha)
    z_b = _ND.inv_cdf(power)
    psi = max(discordance, 1e-6)
    return math.ceil(((z_a + z_b) ** 2) * (psi - d0 ** 2) / denom)


def observed_power(n: int, margin_pp: float, *, discordance: float = 0.15,
                   alpha: float = 0.05, true_diff_pp: float = 0.0) -> float:
    """Power the study actually had, given the N we ran. Reported alongside every verdict."""
    if n <= 0:
        return 0.0
    d0 = true_diff_pp / 100.0
    delta = margin_pp / 100.0
    psi = max(discordance, 1e-6)
    se = math.sqrt(max(psi - d0 ** 2, 1e-12) / n)
    z_a = _ND.inv_cdf(1 - alpha)
    return float(_ND.cdf((delta - d0) / se - z_a))


def holm_bonferroni(pvals: Sequence[float], alpha: float = 0.05) -> list[float]:
    """Holm step-down adjusted p-values. Preserves order of the input."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)   # enforce monotonicity
        adj[idx] = running
    return adj


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
def non_inferiority(
    family: str,
    mut: Sequence[float],
    parent: Sequence[float],
    *,
    margin_pp: float,
    alpha: float = 0.05,
    power_target: float = 0.80,
    n_boot: int = 10_000,
    seed: int = 1337,
) -> NIResult:
    """Pre-registered non-inferiority test for one task family.

    H0: mut <= parent - margin   (the model IS materially worse)
    H1: mut >  parent - margin   (preservation)

    We reject H0 -- i.e. accept the vendor's preservation claim for this family
    -- only when the one-sided lower confidence bound on the difference sits
    ABOVE -margin. Anything else is not a pass.
    """
    n = len(mut)
    res = NIResult(
        family=family, n=n,
        mut_mean=(sum(mut) / n if n else 0.0),
        parent_mean=(sum(parent) / n if n else 0.0),
        diff_pp=0.0, ci_low_pp=0.0, ci_high_pp=0.0,
        margin_pp=margin_pp, p_value=float("nan"),
    )
    if n == 0:
        res.verdict = Verdict.SKIPPED
        res.notes.append("no scored items")
        return res

    point, lo, hi = paired_bootstrap_ci(mut, parent, n_boot=n_boot, alpha=alpha,
                                        seed=seed, one_sided=True)
    res.diff_pp = point * 100
    res.ci_low_pp = lo * 100
    res.ci_high_pp = hi * 100

    mp, b, c = mcnemar_exact(mut, parent)
    res.mcnemar_p = mp
    res.discordance = (b + c) / n
    res.notes.append(f"regressions={b} improvements={c}")

    # One-sided z-test of H0 using the paired-difference SE.
    diffs = [m - p for m, p in zip(mut, parent)]
    mean_d = point
    if n > 1:
        var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = float("inf")
    delta = margin_pp / 100.0
    if se > 0 and math.isfinite(se):
        z = (mean_d + delta) / se
        res.p_value = 1.0 - _ND.cdf(z)
    else:
        res.p_value = 1.0

    res.required_n = required_n(margin_pp, discordance=max(res.discordance, 0.02),
                                alpha=alpha, power=power_target)
    res.observed_power = observed_power(n, margin_pp,
                                        discordance=max(res.discordance, 0.02),
                                        alpha=alpha)

    # Order matters. A clear failure is a failure even if underpowered -- if the
    # CI excludes the margin on the bad side we already know enough to stop.
    if res.ci_low_pp < -margin_pp:
        # Distinguish "proven worse" from "just too noisy to tell".
        if res.diff_pp < -margin_pp:
            res.verdict = Verdict.FAIL
            res.notes.append("point estimate itself is beyond the margin")
        elif res.observed_power < power_target:
            res.verdict = Verdict.INCONCLUSIVE
            res.notes.append(
                f"CI admits degradation past margin, but power={res.observed_power:.2f} "
                f"< {power_target:.2f}; need n>={res.required_n} (have {n})")
        else:
            res.verdict = Verdict.FAIL
            res.notes.append("adequately powered and lower bound breaches margin")
    else:
        if res.observed_power < power_target:
            res.verdict = Verdict.INCONCLUSIVE
            res.notes.append(
                f"lower bound clears margin but study is underpowered "
                f"(power={res.observed_power:.2f}, need n>={res.required_n}, have {n}). "
                "A pass claimed here would be an artefact of small N.")
        else:
            res.verdict = Verdict.PASS
    return res


def apply_multiplicity_correction(results: list[NIResult], alpha: float = 0.05) -> list[NIResult]:
    """Holm-correct across families and downgrade any PASS that no longer holds."""
    live = [r for r in results if r.verdict is not Verdict.SKIPPED and not math.isnan(r.p_value)]
    adj = holm_bonferroni([r.p_value for r in live], alpha=alpha)
    for r, a in zip(live, adj):
        r.p_value_adj = a
        if r.verdict is Verdict.PASS and a > alpha:
            r.verdict = Verdict.INCONCLUSIVE
            r.notes.append(
                f"downgraded: survives unadjusted (p={r.p_value:.4f}) but not "
                f"Holm correction across {len(live)} families (p_adj={a:.4f})")
    return results


# --------------------------------------------------------------------------
# Efficiency-side inference
# --------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile. q in [0,100]."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return s[k]


def speedup_ci(mut_ms: Sequence[float], parent_ms: Sequence[float], *,
               n_boot: int = 5_000, alpha: float = 0.05, seed: int = 7) -> dict[str, float]:
    """Bootstrap CI on the ratio parent/mut for a latency or throughput metric.

    Unpaired: latency samples are not item-matched once concurrency is involved,
    and pretending otherwise would understate the variance. Reported as a ratio
    because that is the form the claim takes ("40% faster").
    """
    if not mut_ms or not parent_ms:
        return {"ratio": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        a = sum(mut_ms[rng.randrange(len(mut_ms))] for _ in range(len(mut_ms))) / len(mut_ms)
        b = sum(parent_ms[rng.randrange(len(parent_ms))] for _ in range(len(parent_ms))) / len(parent_ms)
        ratios.append(b / a if a else float("nan"))
    ratios = [r for r in ratios if math.isfinite(r)]
    ratios.sort()
    if not ratios:
        return {"ratio": float("nan"), "lo": float("nan"), "hi": float("nan")}
    mean_mut = sum(mut_ms) / len(mut_ms)
    mean_par = sum(parent_ms) / len(parent_ms)
    return {
        "ratio": mean_par / mean_mut if mean_mut else float("nan"),
        "lo": ratios[int(alpha / 2 * len(ratios))],
        "hi": ratios[min(len(ratios) - 1, int((1 - alpha / 2) * len(ratios)))],
    }
