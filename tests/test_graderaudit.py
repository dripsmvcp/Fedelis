"""The grader audit is itself audited: its fixture must stay honest and its
invariants must hold, or a regression in `score/grade.py` slips by unpublished."""

from __future__ import annotations

from score.grade import grade_answer
from score.graderaudit import CASES, audit


def test_audit_is_deterministic():
    assert audit() == audit()


def test_counts_partition():
    r = audit()
    assert r["n_correct"] + r["n_wrong"] == r["n_cases"] == len(CASES)
    assert r["n_cases"] > 0


def test_rates_are_fractions():
    r = audit()
    for k in ("false_negative_rate", "soft_negative_rate", "false_positive_rate"):
        assert 0.0 <= r[k] <= 1.0


def test_case_labels_are_ground_truth_not_grader_output():
    # Every `correct` flag must be an assertion about the answer, never a mirror
    # of what the grader happens to return -- otherwise the audit measures nothing.
    # We assert this structurally: there is at least one correct case the grader
    # misses (a real FN) and at least one wrong case it credits (a real FP), which
    # is only possible if the labels are independent of the grader.
    r = audit()
    assert r["false_negatives"], "fixture has no false negatives -- labels may be echoing the grader"
    assert r["false_positives"], "fixture has no false positives -- fixture is too easy to be a floor"


def test_mechanical_variations_are_never_false_negatives():
    # The grader's whole reason to exist is that these are handled deterministically.
    # If casing/articles/punctuation/decimals/reordering ever start failing, this
    # is where it surfaces -- before it silently inflates every compiler's loss.
    mechanical = {
        "casing", "articles", "thousands-separator", "decimal-format",
        "hedging-numeric", "reorder", "casing-unit", "fullwidth-digits", "punctuation",
    }
    for c in CASES:
        if c.correct and c.category in mechanical:
            assert grade_answer(c.candidate, c.gold) >= 1.0, (
                f"mechanical variation regressed to a false negative: {c.candidate!r}"
            )


def test_known_blind_spots_are_recorded_not_hidden():
    # The judge-free grader has no synonyms and no world knowledge. "Postgres" for
    # "PostgreSQL" MUST read as a false negative -- if this flips, someone added a
    # lexicon/judge and must update the audit deliberately, not by accident.
    assert grade_answer("Postgres", ("PostgreSQL",)) == 0.0


def test_wrong_numbers_never_credited():
    # The numeric-conflict rule is load-bearing for FP; pin it.
    for c in CASES:
        if c.category == "wrong-number":
            assert grade_answer(c.candidate, c.gold) == 0.0, f"wrong number credited: {c.candidate!r}"


def test_by_category_covers_every_case():
    r = audit()
    assert sum(v["n"] for v in r["by_category"].values()) == len(CASES)
