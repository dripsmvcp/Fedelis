"""The grep baseline arm -- the floor ROADMAP.md's Week-4 kill-criterion names.

No live ollama here: the grep context builder is a pure function, and the arm is
tested with a small oracle reader that answers iff grep surfaced the gold. The
`headtohead` command itself needs a reader for its control arm and is covered by
the live path (FIDELIS_LIVE_OLLAMA), not by CI.
"""

from __future__ import annotations

from cli import _containment, _grep_arm, _grep_context, _query_terms, _select_kinds
from spec.tokens import count_tokens
from spec.types import Corpus, Document, Question


def _doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, raw=text.encode("utf-8"))


def _corpus(*docs: Document, questions: tuple[Question, ...] = ()) -> Corpus:
    return Corpus(
        seed="test", bench_version="0",
        documents=tuple(docs), facts=(), questions=tuple(questions),
    )


class _GoldReader:
    """An oracle over retrieval: returns the gold answer iff a gold surface form
    is present in the context, else UNKNOWN. So the arm's accuracy reflects whether
    grep SURFACED the fact, not the model's luck -- exactly what the baseline measures.
    """

    def __init__(self, questions):
        self._gold = {q.text: q.gold for q in questions}

    def answer(self, context: str, question: str) -> str:
        for g in self._gold.get(question, ()):
            if g.lower() in context.lower():
                return g
        return "UNKNOWN"


# -- _query_terms ----------------------------------------------------------


def test_query_terms_drops_stopwords_and_short_tokens_in_order():
    assert _query_terms("What is the emission share of sparkinfer?") == [
        "emission", "share", "sparkinfer",
    ]


def test_query_terms_dedupes_preserving_first_seen_order():
    assert _query_terms("fee fee FEE cap fee") == ["fee", "cap"]


# -- _grep_context ---------------------------------------------------------


def test_grep_context_selects_lines_that_match_query_terms():
    corpus = _corpus(_doc(
        "d0",
        "the sky is blue\nsparkinfer emission share is 32 percent\nunrelated filler line",
    ))
    ctx = _grep_context(corpus, "What is sparkinfer's emission share?", budget=4096, n=5)
    assert "sparkinfer emission share is 32 percent" in ctx
    assert "the sky is blue" not in ctx


def test_grep_context_keeps_at_most_top_n_by_match_count():
    corpus = _corpus(_doc(
        "d0",
        "fee cap rate all three here\n"   # 3 distinct terms
        "fee cap only two\n"              # 2
        "fee only one\n"                  # 1
        "nothing relevant\n",             # 0
    ))
    ctx = _grep_context(corpus, "fee cap rate", budget=4096, n=2)
    assert ctx.split("\n") == ["fee cap rate all three here", "fee cap only two"]
    assert "fee only one" not in ctx


def test_grep_context_returns_lines_in_source_order_not_rank_order():
    corpus = _corpus(_doc(
        "d0",
        "fee only one\n"               # line 0, score 1
        "fee cap rate all three\n",    # line 1, score 3
    ))
    # top-2 by score is [line1, line0]; the context must read in SOURCE order.
    ctx = _grep_context(corpus, "fee cap rate", budget=4096, n=2)
    assert ctx == "fee only one\nfee cap rate all three"


def test_grep_context_empty_when_nothing_matches():
    corpus = _corpus(_doc("d0", "totally unrelated text\nmore of the same"))
    assert _grep_context(corpus, "sparkinfer emission share", budget=4096, n=5) == ""


def test_grep_context_truncates_to_budget():
    corpus = _corpus(_doc("d0", "fee " * 400))  # one long matching line
    ctx = _grep_context(corpus, "fee", budget=10, n=5)
    assert count_tokens(ctx) <= 10


def test_grep_context_is_deterministic():
    # Same inputs, same bytes -- the determinism contract. The `seen` set used
    # inside _query_terms must not leak into output order.
    corpus = _corpus(_doc("d0", "alpha beta\nbeta gamma\ngamma alpha\n"))
    a = _grep_context(corpus, "alpha beta gamma", budget=4096, n=2)
    b = _grep_context(corpus, "alpha beta gamma", budget=4096, n=2)
    assert a == b


def test_grep_context_ranks_across_documents():
    corpus = _corpus(
        _doc("d0", "fee mentioned once"),
        _doc("d1", "fee cap rate all three present"),
    )
    ctx = _grep_context(corpus, "fee cap rate", budget=4096, n=1)
    assert ctx == "fee cap rate all three present"


# -- _grep_arm -------------------------------------------------------------


def test_grep_arm_scores_a_hit_when_grep_surfaces_the_gold():
    q = Question(
        qid="q0", text="What is sparkinfer's emission share?",
        gold=("32 percent",), fact_id="f0",
    )
    corpus = _corpus(
        _doc("d0", "intro line\nsparkinfer emission share is 32 percent\ntail line"),
        questions=(q,),
    )
    arm = _grep_arm(_GoldReader([q]), corpus, [q], budget=4096, n=5)
    assert arm["arm"] == "grep"
    assert arm["citation_integrity"] is None  # n/a, not 0.0
    assert arm["accuracy"] == 1.0
    assert arm["context_tokens"] > 0
    assert arm["empty_contexts"] == 0
    assert arm["fidelity"] == 1.0 / (arm["context_tokens"] / 1000)


def test_grep_arm_misses_and_does_not_divide_by_zero_when_grep_finds_nothing():
    q = Question(
        qid="q0", text="What is sparkinfer's emission share?",
        gold=("32 percent",), fact_id="f0",
    )
    corpus = _corpus(_doc("d0", "totally unrelated\nmore unrelated"), questions=(q,))
    arm = _grep_arm(_GoldReader([q]), corpus, [q], budget=4096, n=5)
    assert arm["accuracy"] == 0.0
    assert arm["empty_contexts"] == 1
    assert arm["context_tokens"] == 0
    assert arm["fidelity"] == 0.0  # guarded: no matching lines -> no division


# -- _select_kinds ---------------------------------------------------------


def _q(qid: str, kind: str) -> Question:
    return Question(qid=qid, text=f"q {qid}?", gold=("x",), fact_id=f"f{qid}", kind=kind)


_MIXED = (_q("0", "lookup"), _q("1", "multihop"), _q("2", "aliasing"), _q("3", "lookup"))


def test_select_kinds_empty_spec_returns_all():
    assert [q.qid for q in _select_kinds(_MIXED, "")] == ["0", "1", "2", "3"]
    assert [q.qid for q in _select_kinds(_MIXED, "   ")] == ["0", "1", "2", "3"]


def test_select_kinds_single_kind_filters_and_preserves_order():
    assert [q.qid for q in _select_kinds(_MIXED, "lookup")] == ["0", "3"]


def test_select_kinds_multi_kind_comma_separated_with_whitespace():
    got = [q.qid for q in _select_kinds(_MIXED, " multihop , aliasing ")]
    assert got == ["1", "2"]


def test_select_kinds_unknown_kind_selects_nothing():
    # A typo'd or absent kind yields an empty selection; the command turns that
    # into a clear error listing the kinds actually present.
    assert _select_kinds(_MIXED, "multihopp") == []


# -- _containment -----------------------------------------------------------


def test_containment_counts_gold_in_grep_context_per_kind():
    corpus = _corpus(_doc(
        "d0",
        "the throughput ceiling is 950 rps\nunrelated filler line\n"
        "the retention window is 30 days",
    ))
    qs = (
        Question(qid="q0", text="What is the throughput ceiling?",
                 gold=("950 rps",), fact_id="f0", kind="lookup"),
        Question(qid="q1", text="What is the retention window?",
                 gold=("30 days",), fact_id="f1", kind="lookup"),
        # Multihop-shaped: the gold is a COMPOSED value that appears on no
        # single source line, so grep can never contain it.
        Question(qid="q2", text="What is the throughput ceiling times the retention window?",
                 gold=("28500",), fact_id="f2", kind="multihop"),
    )
    probe = _containment(corpus, qs, budget=4096, n=5)
    assert probe["per_kind"]["lookup"] == {"contained": 2, "total": 2, "rate": 1.0}
    assert probe["per_kind"]["multihop"] == {"contained": 0, "total": 1, "rate": 0.0}
    assert probe["overall"] == {"contained": 2, "total": 3, "rate": 2 / 3}
    assert probe["misses"] == ["q2"]


def test_containment_normalises_both_sides():
    # The grader's normalise, not raw string equality: case and punctuation on
    # either side must not turn a surfaced gold into a miss.
    corpus = _corpus(_doc("d0", "The Throughput Ceiling is 950 RPS."))
    qs = (
        Question(qid="q0", text="What is the throughput ceiling?",
                 gold=("950 rps",), fact_id="f0", kind="lookup"),
    )
    probe = _containment(corpus, qs, budget=4096, n=5)
    assert probe["overall"]["rate"] == 1.0
    assert probe["misses"] == []
