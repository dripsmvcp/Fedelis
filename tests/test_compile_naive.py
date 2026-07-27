"""The baseline compiler must stay bad in the specific ways the experiment needs.

These tests are guardrails against someone "fixing" compile_naive: they assert it
emits no receipts, that it drops a chunk the model fumbles instead of retrying it,
and that chunking is stable. Never a live ollama -- the LLM is always a stub.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compile_naive import (
    LLMError,
    NaiveConfig,
    chunk_corpus,
    chunk_document,
    cluster_pages,
    compile_corpus,
    parse_page,
    strip_think,
)
from compile_naive.compile import Chunk, Extraction
from spec.okf import read_bundle
from spec.tokens import count_tokens
from spec.types import Corpus, Document

CFG = NaiveConfig(chunk_tokens=40, target_pages=3)


def _doc(doc_id: str, paragraphs: int = 6) -> Document:
    body = "\n\n".join(
        f"Paragraph {i} of {doc_id}. The emission share of subnet 74 is {i} percent."
        for i in range(paragraphs)
    )
    return Document(doc_id=doc_id, raw=body.encode("utf-8"))


def _corpus(n_docs: int = 2) -> Corpus:
    return Corpus(
        seed="0" * 16,
        bench_version="0",
        documents=tuple(_doc(f"doc-{i}") for i in range(n_docs)),
        facts=(),
        questions=(),
    )


class Recorder:
    """A stubbed LLM. Records every prompt so we can prove there was no retry."""

    def __init__(self, responses: list[str] | None = None, default: str | None = None) -> None:
        self.responses = list(responses or [])
        self.default = default if default is not None else json.dumps(
            {"title": "Emissions", "claims": ["Subnet 74 pays graded label multipliers."]}
        )
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.responses:
            reply = self.responses.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return reply
        return self.default


def _md_files(bundle: Path) -> list[Path]:
    return sorted(bundle.rglob("*.md"))


# --------------------------------------------------------------------------
# It writes a bundle, and the bundle is OKF
# --------------------------------------------------------------------------


def test_compile_corpus_writes_a_bundle(tmp_path: Path) -> None:
    llm = Recorder()
    bundle = compile_corpus(_corpus(), CFG, tmp_path, client=llm)

    assert bundle.is_dir()
    assert (bundle / "index.md").is_file()  # OKF-reserved (SPEC.md §2)
    assert _md_files(bundle), "bundle contains no markdown pages"
    assert llm.prompts, "the LLM was never called"


def test_report_is_written_outside_the_bundle(tmp_path: Path) -> None:
    bundle = compile_corpus(_corpus(), CFG, tmp_path, client=Recorder())
    report_path = tmp_path / "naive_report.json"

    assert report_path.is_file()
    # Bundle bytes are measured against the compression floor and are the only
    # thing the reader sees. Our bookkeeping must not land inside them.
    assert report_path.parent != bundle
    assert bundle not in report_path.parents


# --------------------------------------------------------------------------
# It carries NO receipts. This is the property the whole baseline exists for.
# --------------------------------------------------------------------------


def test_claims_carry_no_receipts(tmp_path: Path) -> None:
    pages = cluster_pages(
        [
            Extraction(
                chunk=Chunk("doc-0", 0, "text"),
                title="Emissions",
                claim_texts=("A.", "B."),
            )
        ],
        target_pages=3,
    )

    assert pages
    for page in pages:
        assert page.claims
        for claim in page.claims:
            assert claim.receipts == ()


def test_bundle_round_trips_through_okf_with_no_receipts(tmp_path: Path) -> None:
    bundle = compile_corpus(_corpus(), CFG, tmp_path, client=Recorder())

    claims, text = read_bundle(bundle)  # the scorer's own reader, not a re-parse
    assert claims
    for claim in claims:
        # citation_integrity is 0.0 by construction: nothing here can be verified.
        assert claim.receipts == ()
    assert text.strip(), "the reader would see an empty bundle"

    for md in _md_files(bundle):
        page = md.read_text(encoding="utf-8")
        # A receipt is (source, start, end, quote) -- SPEC.md §1. None of it can
        # appear, because this compiler never located a span to begin with.
        assert "sha256:" not in page
        assert "quote:" not in page

    report = json.loads((tmp_path / "naive_report.json").read_text(encoding="utf-8"))
    assert report["receipts"] == 0
    assert report["claims"] == len(claims)


# --------------------------------------------------------------------------
# Chunking is stable
# --------------------------------------------------------------------------


def test_chunking_is_stable() -> None:
    corpus = _corpus()
    assert chunk_corpus(corpus, CFG.chunk_tokens) == chunk_corpus(corpus, CFG.chunk_tokens)


def test_chunks_cover_the_document_and_respect_the_budget() -> None:
    doc = _doc("doc-0", paragraphs=12)
    chunks = chunk_document(doc, chunk_tokens=40)

    assert len(chunks) > 1
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.doc_id == "doc-0" for c in chunks)
    # The budget is exact, not approximate: whitespace is free under spec/tokens.py.
    for chunk in chunks:
        assert count_tokens(chunk.text) <= 40
    joined = " ".join(c.text for c in chunks)
    assert "Paragraph 11 of doc-0." in joined


def test_a_paragraph_larger_than_the_budget_is_split_not_dropped() -> None:
    long_para = " ".join(f"word{i}" for i in range(500))
    doc = Document(doc_id="doc-0", raw=long_para.encode("utf-8"))
    chunks = chunk_document(doc, chunk_tokens=40)

    assert len(chunks) > 1
    for chunk in chunks:
        assert count_tokens(chunk.text) <= 40
    # Every word survives chunking. Facts are lost downstream, at the model --
    # never here, or the loss number measures our chunker instead of the compiler.
    assert " ".join(c.text for c in chunks).split() == long_para.split()


def test_chunk_has_no_byte_offsets() -> None:
    # If someone adds provenance here, the baseline stops being the baseline.
    chunk = chunk_document(_doc("doc-0"), chunk_tokens=40)[0]
    assert not hasattr(chunk, "start")
    assert not hasattr(chunk, "end")


# --------------------------------------------------------------------------
# <think> traces
# --------------------------------------------------------------------------


def test_think_trace_is_stripped() -> None:
    response = (
        "<think>The user wants a wiki page. Let me consider...</think>\n"
        '{"title": "Emissions", "claims": ["Subnet 74 pays graded multipliers."]}'
    )
    title, claims = parse_page(response)

    assert title == "Emissions"
    assert claims == ("Subnet 74 pays graded multipliers.",)


def test_dangling_close_think_tag_is_stripped() -> None:
    response = 'reasoning with no open tag</think>{"title": "T", "claims": ["C."]}'
    assert parse_page(response) == ("T", ("C.",))


def test_unterminated_think_trace_is_a_failure() -> None:
    with pytest.raises(LLMError):
        strip_think("<think>I ran out of tokens while thinking about")


# --------------------------------------------------------------------------
# Garbage in: RECORDED, never retried into success
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "garbage",
    [
        "I'm sorry, I can't help with that.",
        "{not json at all}",
        '{"title": "T"}',
        '{"title": "", "claims": ["C."]}',
        '{"title": "T", "claims": []}',
        '["not", "an", "object"]',
        "",
    ],
)
def test_garbage_response_raises(garbage: str) -> None:
    with pytest.raises(LLMError):
        parse_page(garbage)


def test_llm_failure_is_recorded_not_retried(tmp_path: Path) -> None:
    corpus = _corpus(n_docs=1)
    n_chunks = len(chunk_corpus(corpus, CFG.chunk_tokens))
    assert n_chunks >= 2

    good = json.dumps({"title": "Emissions", "claims": ["Subnet 74 pays multipliers."]})
    responses = ["I'm sorry, I cannot do that."] + [good] * (n_chunks - 1)
    llm = Recorder(responses=responses)

    compile_corpus(corpus, CFG, tmp_path, client=llm)
    report = json.loads((tmp_path / "naive_report.json").read_text(encoding="utf-8"))

    # One call per chunk. Not one more. A retry loop would hide the loss we are
    # here to measure.
    assert len(llm.prompts) == n_chunks
    assert report["chunks"] == n_chunks
    assert report["extracted"] == n_chunks - 1
    assert len(report["failures"]) == 1

    failure = report["failures"][0]
    assert failure["doc_id"] == "doc-0"
    assert failure["chunk_index"] == 0
    assert failure["reason"]
    assert "sorry" in failure["response_head"]


def test_transport_error_is_recorded_not_retried(tmp_path: Path) -> None:
    corpus = _corpus(n_docs=1)
    n_chunks = len(chunk_corpus(corpus, CFG.chunk_tokens))
    llm = Recorder(responses=[LLMError("URLError: connection refused")])  # type: ignore[list-item]

    bundle = compile_corpus(corpus, CFG, tmp_path, client=llm)
    report = json.loads((tmp_path / "naive_report.json").read_text(encoding="utf-8"))

    assert len(llm.prompts) == n_chunks
    assert len(report["failures"]) == 1
    assert "connection refused" in report["failures"][0]["reason"]
    assert bundle.is_dir()  # a partial bundle is still emitted; the loss is the datapoint


def test_every_chunk_failing_still_emits_a_bundle(tmp_path: Path) -> None:
    corpus = _corpus(n_docs=1)
    n_chunks = len(chunk_corpus(corpus, CFG.chunk_tokens))
    llm = Recorder(default="total garbage, no JSON here")

    bundle = compile_corpus(corpus, CFG, tmp_path, client=llm)
    report = json.loads((tmp_path / "naive_report.json").read_text(encoding="utf-8"))

    assert len(llm.prompts) == n_chunks
    assert report["extracted"] == 0
    assert report["claims"] == 0
    assert len(report["failures"]) == n_chunks
    assert bundle.is_dir()


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------


def test_cluster_respects_the_page_cap_without_dropping_claims() -> None:
    extractions = [
        Extraction(
            chunk=Chunk("doc-0", i, "t"),
            title=f"Topic {i}",
            claim_texts=(f"Claim {i}.",),
        )
        for i in range(10)
    ]
    pages = cluster_pages(extractions, target_pages=3)

    assert len(pages) <= 3
    texts = {c.text for p in pages for c in p.claims}
    assert texts == {f"Claim {i}." for i in range(10)}


def test_cluster_merges_identical_titles_and_dedupes_claims() -> None:
    extractions = [
        Extraction(chunk=Chunk("doc-0", 0, "t"), title="Emissions", claim_texts=("A.", "B.")),
        Extraction(chunk=Chunk("doc-1", 0, "t"), title="emissions!", claim_texts=("A.", "C.")),
    ]
    pages = cluster_pages(extractions, target_pages=8)

    assert len(pages) == 1
    assert [c.text for c in pages[0].claims] == ["A.", "B.", "C."]
    assert len({c.id for c in pages[0].claims}) == 3


def test_cluster_of_nothing_is_no_pages() -> None:
    assert cluster_pages([], target_pages=8) == ()
