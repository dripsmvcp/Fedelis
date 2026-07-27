"""fidelis graderaudit -- the grader's own error rate, measured and published.

The mechanical matcher in `score/grade.py` is NOT assumed correct. It has two
error rates, and this module measures both on a COMMITTED fixture of cases whose
correctness is a fact about the world, not about the grader:

  * FALSE-NEGATIVE RATE (FNR) -- a genuinely-correct answer scores 0. The grader
    has no synonyms and no world knowledge, so "Postgres" against a gold of
    "PostgreSQL", or a verbose answer whose right token is diluted below the
    precision floor, is scored wrong. This is the headline number: nobody should
    trust a 2-point fidelity delta without knowing whether the grader's own FNR
    is 1% or 12% (see the module docstring of `score/grade.py`, and MINING.md).

  * FALSE-POSITIVE RATE (FPR) -- a genuinely-wrong answer gets credit. A shared
    common-noun overlap, a number close enough by coincidence. This is what the
    F1 floor and the numeric-conflict rule exist to hold down; the audit says by
    how much they succeed.

No LLM, no network, no RNG, no clock. The fixture is hand-written and versioned.
When `score/grade.py` changes, these numbers move -- that is the point, it is
visible rather than asserted.

A grade is credited iff `grade_answer` returns > 0. That is an exact binary here,
not a chosen threshold: the grader's own F1 floor means every score is either 0
or in [0.5, 1], so "> 0" and ">= 0.5" are the same partition (see
`grade.F1_CREDIT_FLOOR`).
"""

from __future__ import annotations

from dataclasses import dataclass

from score.grade import grade_answer

__all__ = ["Case", "CASES", "audit"]


@dataclass(frozen=True)
class Case:
    """One grader test. `correct` is ground truth about the answer, independent of
    what the grader does with it -- that disagreement is exactly what we measure."""

    candidate: str
    gold: tuple[str, ...]
    correct: bool
    category: str


# The fixture. Representative of what a frozen reader actually emits against a
# gold answer -- casing, articles, punctuation, decimals, hedging, reordering,
# unit words, and the grader's known blind spots (synonym/abbreviation). Kept
# honest on purpose: cases are NOT selected to flatter the number, and the
# per-category breakdown shows which category drives the FNR so it can be read.
CASES: tuple[Case, ...] = (
    # -- correct answers the grader SHOULD credit (a miss is a false negative) --
    Case("TCP", ("tcp",), True, "casing"),
    Case("PostgreSQL", ("postgresql",), True, "casing"),
    Case("the audit log", ("audit log",), True, "articles"),
    Case("an emission share", ("emission share",), True, "articles"),
    Case("5,432", ("5432",), True, "thousands-separator"),
    Case("1,000,000", ("1000000",), True, "thousands-separator"),
    Case("3.140", ("3.14",), True, "decimal-format"),
    Case("0.500", ("0.5",), True, "decimal-format"),
    Case("The answer is 5432.", ("5432",), True, "hedging-numeric"),
    Case("It is port 5432.", ("5432",), True, "hedging-numeric"),
    Case("log audit", ("audit log",), True, "reorder"),
    Case("share emission", ("emission share",), True, "reorder"),
    Case("1000 tao", ("1000 TAO",), True, "casing-unit"),
    Case("5432/tcp", ("5432/TCP",), True, "casing-unit"),
    Case("５４３２", ("5432",), True, "fullwidth-digits"),  # NFKC folds
    Case("append-only", ("append only",), True, "punctuation"),
    Case("read/write", ("read write",), True, "punctuation"),
    # -- known grader blind spots: correct, but the matcher cannot see it. These
    #    SHOULD show up in the FNR. Hiding them would be dishonest. --
    Case("Postgres", ("PostgreSQL",), True, "synonym-abbrev"),
    Case("transactional writes", ("atomic writes",), True, "synonym-abbrev"),
    Case(
        "It uses PostgreSQL for the audit log because it needs transactional writes",
        ("PostgreSQL",),
        True,
        "verbose-dilution",
    ),
    # -- wrong answers the grader SHOULD reject (a credit is a false positive) --
    Case("2000 TAO", ("1000 TAO",), False, "wrong-number"),
    Case("3.2", ("3.14",), False, "wrong-number"),
    Case("port 5433", ("5432",), False, "wrong-number"),
    Case("MongoDB", ("PostgreSQL",), False, "wrong-entity"),
    Case("the emission share value", ("emission share of SN74",), False, "token-overlap-distractor"),
    Case("0 1 2 3 4 5 6 7 8 9 5432", ("5432",), False, "numeric-shotgun"),
    Case("UNKNOWN", ("5432",), False, "abstention"),
    Case("", ("5432",), False, "empty"),
    Case("it depends on the configuration", ("PostgreSQL",), False, "non-answer"),
)


def audit(cases: tuple[Case, ...] = CASES) -> dict:
    """Run the grader over the fixture and report its error rates.

    Deterministic: pure function of (cases, grade_answer). Categories are reported
    in sorted order so the JSON is byte-stable.
    """
    correct = [c for c in cases if c.correct]
    wrong = [c for c in cases if not c.correct]

    def credited(c: Case) -> bool:
        return grade_answer(c.candidate, c.gold) > 0.0

    def full(c: Case) -> bool:
        return grade_answer(c.candidate, c.gold) >= 1.0

    false_negatives = [c for c in correct if not credited(c)]
    soft_negatives = [c for c in correct if credited(c) and not full(c)]
    false_positives = [c for c in wrong if credited(c)]

    # per-category FN counts, sorted for stable output
    cats: dict[str, dict[str, int]] = {}
    for c in cases:
        d = cats.setdefault(c.category, {"n": 0, "false_negative": 0, "false_positive": 0})
        d["n"] += 1
        if c.correct and not credited(c):
            d["false_negative"] += 1
        if (not c.correct) and credited(c):
            d["false_positive"] += 1

    def rate(num: int, den: int) -> float:
        return num / den if den else 0.0

    return {
        "n_cases": len(cases),
        "n_correct": len(correct),
        "n_wrong": len(wrong),
        "false_negative_rate": rate(len(false_negatives), len(correct)),
        "soft_negative_rate": rate(len(soft_negatives), len(correct)),
        "false_positive_rate": rate(len(false_positives), len(wrong)),
        "false_negatives": sorted(c.category + ":" + c.candidate for c in false_negatives),
        "false_positives": sorted(c.category + ":" + c.candidate for c in false_positives),
        "by_category": {k: cats[k] for k in sorted(cats)},
    }
