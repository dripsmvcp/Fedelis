"""G-study: is the board a measurement, or dice? (DESIGN.md, Grader hygiene.)

Two-way crossed random-effects ANOVA over the score matrix systems x seeds,
one observation per cell:

    sigma2_residual = MS_residual          (interaction + error; one obs/cell
                                            cannot tell them apart, so we do
                                            not pretend to)
    sigma2_system   = (MS_system - MS_residual) / n_seeds,  clipped at 0
    sigma2_seed     = (MS_seed   - MS_residual) / n_systems, clipped at 0

The decision coefficient is generalizability theory's, because the question is
generalizability theory's question ("would the ranking replicate on new
seeds?"):

    Erho2 = sigma2_system / (sigma2_system + sigma2_residual / n_seeds)

The seed MAIN effect is deliberately absent from Erho2: a hard seed lowers
every entrant equally and moves no ranking. It is reported, and it is in Phi,
because the repo also quotes ABSOLUTE numbers ("loss is 64%") and those do
inherit it. Verdict is on Erho2: the board's job is to rank compilers.

Negative component estimates are clipped to zero. They are an artifact of the
estimator (MS_system < MS_residual in a finite sample), and publishing a
negative variance would hand every critic of the board a free line.

Scoring-path hygiene applies even though no bundle is scored here: no clock,
no unseeded random, no unordered iteration into the output. Two runs over the
same result files must emit identical bytes -- this report is published, and a
variance decomposition that cannot reproduce itself is its own counterexample.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

__all__ = [
    "G_THRESHOLD",
    "GstudyDesignError",
    "METRICS",
    "g_coefficients",
    "gstudy",
    "seeds_needed",
    "variance_components",
]

# Generalizability theory's conventional bar for a decision-grade instrument.
# A constant, not a flag: a threshold you can pass on the command line is a
# threshold somebody will pass on the command line.
G_THRESHOLD = 0.8

# Row keys gstudy knows how to decompose. `loss` is the Week-1/2 headline;
# `accuracy_bundle` is the treatment arm alone, without the control subtraction.
METRICS = ("loss", "accuracy_bundle")


class GstudyDesignError(ValueError):
    """The inputs do not form a crossed systems x seeds design. Nothing was
    measured, and no number may be reported off the back of it."""


# --------------------------------------------------------------------------
# the ANOVA
# --------------------------------------------------------------------------


def _check_matrix(matrix: Mapping[str, Mapping[str, float]]) -> tuple[list[str], list[str]]:
    systems = sorted(matrix)
    if len(systems) < 2:
        raise GstudyDesignError(
            f"variance across systems needs >=2 systems; got {len(systems)}. "
            "One entrant is a score, not a comparison."
        )
    seeds = sorted(matrix[systems[0]])
    for s in systems:
        if sorted(matrix[s]) != seeds:
            raise GstudyDesignError(
                f"not a crossed design: system {s!r} was measured on seeds "
                f"{sorted(matrix[s])}, others on {seeds}. A system scored on its "
                "own seeds confounds the system with the dice."
            )
    if len(seeds) < 2:
        raise GstudyDesignError(
            f"variance across seeds needs >=2 seeds; got {len(seeds)}. "
            "One seed is an anecdote (WEEK-1.md), and an anecdote has no variance."
        )
    return systems, seeds


def variance_components(matrix: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """{"system", "seed", "residual"} variance components, each >= 0.

    `matrix[system][seed] -> score`, fully crossed, one observation per cell.
    """
    systems, seeds = _check_matrix(matrix)
    p, n = len(systems), len(seeds)

    grand = statistics.fmean(matrix[s][r] for s in systems for r in seeds)
    sys_mean = {s: statistics.fmean(matrix[s][r] for r in seeds) for s in systems}
    seed_mean = {r: statistics.fmean(matrix[s][r] for s in systems) for r in seeds}

    ms_system = n * sum((sys_mean[s] - grand) ** 2 for s in systems) / (p - 1)
    ms_seed = p * sum((seed_mean[r] - grand) ** 2 for r in seeds) / (n - 1)
    ms_residual = sum(
        (matrix[s][r] - sys_mean[s] - seed_mean[r] + grand) ** 2
        for s in systems
        for r in seeds
    ) / ((p - 1) * (n - 1))

    return {
        "residual": ms_residual,
        "seed": max(0.0, (ms_seed - ms_residual) / p),
        "system": max(0.0, (ms_system - ms_residual) / n),
    }


def g_coefficients(components: Mapping[str, float], n_seeds: int) -> dict[str, float]:
    """Erho2 (relative: does the RANKING replicate?) and Phi (absolute: does
    the NUMBER replicate?) for a design averaging over `n_seeds` seeds.

    Zero system variance yields 0.0, not NaN: a matrix with nothing to
    discriminate cannot demonstrate discrimination, and 0/0 must never read
    as a pass.
    """
    sys_var = components["system"]
    if sys_var <= 0.0:
        return {"e_rho2": 0.0, "phi": 0.0}
    rel_err = components["residual"] / n_seeds
    abs_err = (components["residual"] + components["seed"]) / n_seeds
    return {
        "e_rho2": sys_var / (sys_var + rel_err),
        "phi": sys_var / (sys_var + abs_err),
    }


def seeds_needed(components: Mapping[str, float], threshold: float = G_THRESHOLD) -> int | None:
    """The smallest seed count at which Erho2 clears `threshold` -- the D-study.

    None when system variance is zero: no number of seeds rescues a board whose
    entrants do not differ.
    """
    sys_var = components["system"]
    if sys_var <= 0.0:
        return None
    if components["residual"] <= 0.0:
        return 1
    need = (threshold / (1.0 - threshold)) * components["residual"] / sys_var
    # The boundary is decided as if computed in exact arithmetic: 4 * 10 must be
    # 40 seeds, not 41 because floats made it 40.000000000000036. The epsilon
    # absorbs float dust, three orders below anything a real design resolves.
    return max(1, math.ceil(need - 1e-9))


# --------------------------------------------------------------------------
# from experiment payloads to a crossed design
# --------------------------------------------------------------------------


def _system_label(payload: Mapping[str, Any]) -> str:
    """One system = one (compiler, size budget) pair. The budget is part of the
    identity because Week 1's core finding is that it changes the compiler's
    behaviour, not just its output size."""
    model = str(payload.get("compiler_model", "?"))
    compress_to = payload.get("compress_to")
    return model if compress_to is None else f"{model}@compress_to={compress_to}"


# One instrument, or the comparison is between benchmarks instead of between
# systems. Everything here is part of the measurement, not of the entrant.
_INSTRUMENT_KEYS = ("bench_version", "difficulty", "docs", "budget", "reader_model")


def _check_instrument(payloads: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> None:
    first = {k: payloads[0].get(k) for k in _INSTRUMENT_KEYS}
    for label, payload in zip(labels[1:], payloads[1:]):
        for k in _INSTRUMENT_KEYS:
            if payload.get(k) != first[k]:
                raise GstudyDesignError(
                    f"{label!r} was measured with {k}={payload.get(k)!r}, the first "
                    f"system with {k}={first[k]!r}. Different instruments, so the "
                    "system component would absorb the instrument difference."
                )


def _cell_rows(payload: Mapping[str, Any], label: str) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for row in payload.get("rows", ()):
        seed = str(row.get("seed"))
        if row.get("rejected"):
            raise GstudyDesignError(
                f"{label!r} seed {seed}: the row is a floor rejection "
                f"({row['rejected']}), so its score is a property of the gate, "
                "not of the system. It cannot enter a variance decomposition."
            )
        if seed in rows:
            raise GstudyDesignError(f"{label!r} has two rows for seed {seed}.")
        rows[seed] = row
    return rows


def _item_values(row: Mapping[str, Any], metric: str) -> list[float] | None:
    items = row.get("item_scores")
    if not isinstance(items, Mapping) or not items:
        return None
    out = []
    for qid in sorted(items):
        cell = items[qid]
        raw, bundle = float(cell["raw"]), float(cell["bundle"])
        out.append(raw - bundle if metric == "loss" else bundle)
    return out


def _item_facet(
    per_cell_items: list[list[float] | None], residual: float
) -> dict[str, float | None] | None:
    """How much of the residual is just question-sampling noise?

    The sampling variance of a cell mean over k items is var(items)/k; averaged
    over cells it is directly comparable to sigma2_residual, which is estimated
    on exactly those cell means. Estimated everywhere or reported nowhere: a
    facet computed on the subset of rows that happen to carry item scores would
    compare cells measured with different error bars.
    """
    if any(items is None or len(items) < 2 for items in per_cell_items):
        return None
    sampling = statistics.fmean(
        statistics.variance(items) / len(items) for items in per_cell_items  # type: ignore[arg-type]
    )
    return {
        "mean_sampling_variance": sampling,
        # Capped at 1: the item estimate comes from a different estimator than the
        # residual and can overshoot it in a finite sample.
        "share_of_residual": min(1.0, sampling / residual) if residual > 0.0 else None,
    }


def gstudy(payloads: Sequence[Mapping[str, Any]], metric: str = "loss") -> dict[str, Any]:
    """Decompose `metric` variance across a set of experiment payloads.

    Each payload is one experiment.json (one system measured across seeds);
    together they must form a crossed systems x seeds design on one instrument.
    """
    if metric not in METRICS:
        raise GstudyDesignError(f"unknown metric {metric!r}; gstudy knows {METRICS}.")
    if len(payloads) < 2:
        raise GstudyDesignError(
            f"gstudy needs >=2 result files to compare; got {len(payloads)}. "
            "One entrant is a score, not a comparison."
        )

    labeled = sorted(
        ((_system_label(p), p) for p in payloads), key=lambda pair: pair[0]
    )
    labels = [label for label, _ in labeled]
    if len(set(labels)) != len(labels):
        dupe = sorted({l for l in labels if labels.count(l) > 1})
        raise GstudyDesignError(
            f"two result files describe the same system {dupe[0]!r}. Rename one "
            "(compiler_model/compress_to are the identity) or drop one."
        )
    _check_instrument([p for _, p in labeled], labels)

    matrix: dict[str, dict[str, float]] = {}
    per_cell_items: list[list[float] | None] = []
    for label, payload in labeled:
        rows = _cell_rows(payload, label)
        matrix[label] = {seed: float(rows[seed][metric]) for seed in sorted(rows)}
        per_cell_items.extend(_item_values(rows[seed], metric) for seed in sorted(rows))

    components = variance_components(matrix)
    systems, seeds = sorted(matrix), sorted(matrix[min(matrix)])
    n = len(seeds)
    coeff = g_coefficients(components, n)
    verdict = "BOARD_DISCRIMINATES" if coeff["e_rho2"] >= G_THRESHOLD else "BOARD_IS_NOISE"

    first = labeled[0][1]
    return {
        **{k: first.get(k) for k in _INSTRUMENT_KEYS},
        "metric": metric,
        "threshold": G_THRESHOLD,
        "systems": systems,
        "n_systems": len(systems),
        "seeds": seeds,
        "n_seeds": n,
        "matrix": matrix,
        "system_means": {s: statistics.fmean(matrix[s].values()) for s in systems},
        "grand_mean": statistics.fmean(v for s in systems for v in matrix[s].values()),
        "components": components,
        "e_rho2": coeff["e_rho2"],
        "phi": coeff["phi"],
        "seeds_needed": seeds_needed(components),
        "item": _item_facet(per_cell_items, components["residual"]),
        "verdict": verdict,
    }
