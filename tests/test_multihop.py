"""Tests for the multihop question kind (docs/METRIC-DESIGN.md).

A multihop question joins two facts: the dependency edge of one service
(hop 1: `S1 depends_on S2`) and a property of the service it depends on
(hop 2: `S2 predicate V`). The question names S1 only; answering it requires
resolving S2 first. This is the question kind that makes connective structure
pay for its tokens -- a pile of atoms forces the reader to do the join at read
time, a compiler that pre-connects them does it once at compile time.

The gold answer is still a short string at a planted byte span, because the
grader is mechanical and there is no LLM judge anywhere in the scoring path.
"""

from __future__ import annotations

import pytest

from gen import build_corpus
from gen.facts import is_alt
from gen.questions import MULTIHOP

# The shared generator test seed (tests/test_gen.py). Probed to contain clean
# cross-document dependency pairs at every difficulty; multihop presence is
# seed-dependent, so a test seed must be one where the capability can show up.
SEED = "a3f19c0b7e5d4482"


def _multihop(corpus):
    return [q for q in corpus.questions if q.kind == MULTIHOP]


def _bases(corpus):
    return {f.fact_id: f for f in corpus.facts if not is_alt(f.fact_id)}


@pytest.mark.parametrize("difficulty", ["easy", "default", "hard"])
def test_multihop_questions_exist(difficulty: str) -> None:
    corpus = build_corpus(SEED, difficulty=difficulty)
    assert _multihop(corpus), (
        f"no multihop questions at difficulty={difficulty} despite eligible "
        "dependency pairs in the fact graph"
    )


def test_multihop_anchor_is_the_target_fact() -> None:
    """The question anchors to hop 2 (where the answer's bytes live), and its
    gold is exactly the planted surface form at that span."""
    corpus = build_corpus(SEED, difficulty="default")
    raw_of = {d.doc_id: d.raw for d in corpus.documents}
    bases = _bases(corpus)

    for q in _multihop(corpus):
        assert not is_alt(q.fact_id), q
        target = bases[q.fact_id]
        assert target.predicate != "depends_on", q
        assert target.fault is None, "multihop must not ride a faulted fact"
        assert q.gold[0] == target.obj
        sliced = raw_of[target.doc_id][target.start : target.end].decode("utf-8")
        assert q.gold[0] == sliced


def test_multihop_rides_a_clean_cross_document_edge() -> None:
    """For every multihop question there is a fault-free depends_on fact whose
    object is the target's subject, planted in a DIFFERENT document. That edge is
    the hop; same-document pairs would let a reader answer from one page."""
    corpus = build_corpus(SEED, difficulty="default")
    bases = _bases(corpus)

    for q in _multihop(corpus):
        target = bases[q.fact_id]
        edges = [
            f
            for f in bases.values()
            if f.predicate == "depends_on"
            and f.fault is None
            and f.obj == target.subject
            and f.doc_id != target.doc_id
            and f.subject in q.text
        ]
        assert edges, f"{q.qid}: no clean cross-document dependency edge backs it"


def test_multihop_text_leaks_neither_intermediate_nor_answer() -> None:
    """The question names the START of the hop only. If it named the target
    service, the hop would be decoration; if it contained the value, it would be
    its own answer."""
    corpus = build_corpus(SEED, difficulty="hard")
    bases = _bases(corpus)

    for q in _multihop(corpus):
        target = bases[q.fact_id]
        assert target.subject not in q.text, f"{q.qid} names the intermediate"
        assert target.obj not in q.text, f"{q.qid} contains its own answer"


def test_multihop_qids_extend_the_base_numbering() -> None:
    """Multihop questions are ADDITIONAL: every base fact keeps its own
    question, so coverage of the graph is not traded away for joins."""
    corpus = build_corpus(SEED, difficulty="default")
    base_count = len(_bases(corpus))
    assert len(corpus.questions) == base_count + len(_multihop(corpus))
    qids = [q.qid for q in corpus.questions]
    assert len(qids) == len(set(qids))


def test_multihop_is_deterministic_across_rebuilds() -> None:
    a = build_corpus(SEED, difficulty="default")
    b = build_corpus(SEED, difficulty="default")
    assert [q.to_json() for q in _multihop(a)] == [q.to_json() for q in _multihop(b)]


def test_multihop_target_predicate_is_held_by_two_entities() -> None:
    """If only one fact in the corpus carries the target predicate, the
    question is answerable by finding the unique {label} sentence anywhere and
    the hop is decoration. Such targets must never be chosen."""
    for difficulty in ("easy", "default", "hard"):
        corpus = build_corpus(SEED, difficulty=difficulty)
        bases = _bases(corpus)
        for q in _multihop(corpus):
            target = bases[q.fact_id]
            holders = {f.subject for f in bases.values() if f.predicate == target.predicate}
            assert len(holders) >= 2, (
                f"{q.qid}: target predicate {target.predicate} is unique "
                "corpus-wide; the join is not load-bearing"
            )


def test_version_zero_regenerates_without_multihop() -> None:
    """bench_version "0" predates multihop (docs/WEEK-1-RESULT.md, reproduction
    pin). Regenerating it on newer code must reproduce the version-0 answer
    key -- base questions only. Otherwise the published Week-1 rows stop being
    reproducible while their document hashes still match, which is the worst
    kind of contract violation: an undetectable one."""
    v0 = build_corpus(SEED, bench_version="0", difficulty="default")
    assert not _multihop(v0)
    assert len(v0.questions) == len(_bases(v0))

    v1 = build_corpus(SEED, bench_version="1", difficulty="default")
    # Same seed, same facts, and v0's questions are exactly v1's base prefix:
    # the epoch gate adds multihop at the end and changes nothing else.
    assert [q.to_json() for q in v0.questions] == [
        q.to_json() for q in v1.questions[: len(v0.questions)]
    ]
    assert _multihop(v1)
