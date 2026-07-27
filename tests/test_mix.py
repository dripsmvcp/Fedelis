"""Tests for the question-mix floor (docs/METRIC-DESIGN.md).

A corpus that is all single-fact lookup questions silently rewards flashcard
decks and mis-ranks compilers, and nobody can see it from the leaderboard. The
mix check makes that property visible and gateable: minimum fraction of
non-lookup questions, and every probing kind present.
"""

from __future__ import annotations

from gen import build_corpus
from gen.faults import ALIASING, CONTRADICTION, SUPERSESSION
from gen.mix import (
    MIN_NONLOOKUP_FRACTION,
    REQUIRED_KINDS,
    check_question_mix,
    question_mix,
)
from gen.questions import MULTIHOP
from spec.types import Question

SEED = "a3f19c0b7e5d4482"


def _q(qid: str, kind: str) -> Question:
    return Question(qid=qid, text="t?", gold=("v",), fact_id="f0000", kind=kind)


def test_question_mix_counts_by_kind() -> None:
    qs = [_q("q0", "lookup"), _q("q1", "lookup"), _q("q2", MULTIHOP), _q("q3", CONTRADICTION)]
    assert question_mix(qs) == {CONTRADICTION: 1, "lookup": 2, MULTIHOP: 1}


def test_required_kinds_are_the_probing_kinds() -> None:
    assert set(REQUIRED_KINDS) == {CONTRADICTION, SUPERSESSION, ALIASING, MULTIHOP}


def test_all_lookup_corpus_is_rejected() -> None:
    qs = [_q(f"q{i}", "lookup") for i in range(10)]
    violations = check_question_mix(qs)
    assert violations
    # every missing kind is named, and the fraction violation is stated
    text = "\n".join(violations)
    for kind in REQUIRED_KINDS:
        assert kind in text
    assert any("fraction" in v for v in violations)


def test_fraction_floor_is_enforced_at_the_boundary() -> None:
    # 1 non-lookup in 10 = 0.10 < floor; all kinds present otherwise not tested here
    qs = [_q(f"q{i}", "lookup") for i in range(9)] + [_q("q9", MULTIHOP)]
    violations = check_question_mix(qs, min_nonlookup=0.2, required=(MULTIHOP,))
    assert any("fraction" in v for v in violations)

    # exactly at the floor passes the fraction check
    qs = [_q(f"q{i}", "lookup") for i in range(8)] + [_q("q8", MULTIHOP), _q("q9", MULTIHOP)]
    assert not check_question_mix(qs, min_nonlookup=0.2, required=(MULTIHOP,))


def test_empty_question_set_is_a_violation() -> None:
    assert check_question_mix([])


def test_generated_default_and_hard_corpora_pass_the_gate() -> None:
    """The generator's own default/hard output must clear the gate it is asking
    contributors to clear. `easy` is a dev knob and is allowed to fail."""
    for difficulty in ("default", "hard"):
        corpus = build_corpus(SEED, difficulty=difficulty)
        violations = check_question_mix(corpus.questions)
        assert not violations, (difficulty, violations)


def test_default_floor_is_declared() -> None:
    assert 0.0 < MIN_NONLOOKUP_FRACTION < 1.0
