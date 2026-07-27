"""The verified compiler: every claim it emits must carry a receipt that
verifies, and every claim that cannot be pinned to source bytes must die.

The LLM is always a stub. The properties under test are the compiler's, not a
model's: chunk offsets are byte-true, locate never invents bytes, the requote
loop is bounded and counted, and the emitted bundle passes the repo's own
verifier at citation_integrity 1.0 -- by construction, not by luck.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compile import (
    CompileConfig,
    chunk_corpus,
    chunk_document,
    compile_verified,
    locate,
)
from compile.extract import LLMError, parse_extraction, parse_requote
from compile.locate import candidate_keys
from score.verify import verify_bundle, verify_receipt
from spec.okf import read_bundle
from spec.tokens import count_tokens
from spec.types import Corpus, Document

CFG = CompileConfig(chunk_tokens=40, target_pages=3, compress_to=None)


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


def _excerpt_of(prompt: str) -> str:
    # Both PROMPT and REQUOTE_PROMPT end with "Excerpt:\n{excerpt}\n".
    return prompt.rsplit("Excerpt:\n", 1)[1].rstrip("\n")


class QuotingClient:
    """Extracts one claim per chunk whose quote is copied EXACTLY from the
    excerpt -- the model behaving itself."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        first_line = _excerpt_of(prompt).split("\n", 1)[0]
        return json.dumps(
            {
                "title": "Emissions",
                "claims": [
                    {"text": f"Compiled: {first_line}", "quote": first_line},
                ],
            }
        )


class ParaphrasingClient:
    """Neither the quote nor the claim text nor the requote exists in any
    source. Every claim must be discarded, and the bundle must be empty."""

    def __init__(self) -> None:
        self.requote_prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        if "was NOT an exact substring" in prompt:
            self.requote_prompts.append(prompt)
            return json.dumps({"quote": "still not in any source, zzz"})
        return json.dumps(
            {
                "title": "Vibes",
                "claims": [
                    {
                        "text": "A paraphrase that appears in no source at all.",
                        "quote": "words the model made up entirely, zzz",
                    }
                ],
            }
        )


class RepentantClient:
    """Paraphrases on the first pass, then copies exactly when the requote
    loop confronts it with the excerpt. The claim must survive via requote."""

    def __call__(self, prompt: str) -> str:
        excerpt = _excerpt_of(prompt)
        first_line = excerpt.split("\n", 1)[0]
        if "was NOT an exact substring" in prompt:
            return json.dumps({"quote": first_line})
        return json.dumps(
            {
                "title": "Emissions",
                "claims": [
                    {
                        "text": "The subnet pays out emission share to repos.",
                        "quote": "a paraphrase that is not in the excerpt, zzz",
                    }
                ],
            }
        )


# --------------------------------------------------------------------------
# Chunking keeps byte offsets, and they are true
# --------------------------------------------------------------------------


def test_chunk_offsets_are_byte_true() -> None:
    doc = _doc("doc-0")
    for chunk in chunk_document(doc, CFG.chunk_tokens):
        assert doc.raw[chunk.start : chunk.end].decode("utf-8") == chunk.text
        assert chunk.source == doc.source
        assert count_tokens(chunk.text) <= CFG.chunk_tokens


def test_chunk_offsets_are_byte_true_with_multibyte_text() -> None:
    body = "Le café coûte €5 aujourd'hui.\n\n" + "Ære være — æøå. " * 8
    doc = Document(doc_id="uni", raw=body.encode("utf-8"))
    chunks = chunk_document(doc, 20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert doc.raw[chunk.start : chunk.end].decode("utf-8") == chunk.text


def test_chunks_are_ordered_and_disjoint() -> None:
    doc = _doc("doc-0", paragraphs=10)
    chunks = chunk_document(doc, 30)
    for a, b in zip(chunks, chunks[1:]):
        assert a.end <= b.start


def test_chunk_corpus_covers_every_document() -> None:
    corpus = _corpus(3)
    assert {c.doc_id for c in chunk_corpus(corpus, 40)} == {d.doc_id for d in corpus.documents}


# --------------------------------------------------------------------------
# locate: literal bytes or nothing
# --------------------------------------------------------------------------

RAW = "The floor is 0.25 exactly.\nA claim with zero receipts does not exist.\n".encode("utf-8")


def _verifies(located, raw: bytes) -> None:
    ok, reason = verify_receipt(located.receipt, {located.receipt.source: raw})
    assert ok, reason


def test_locate_exact_span() -> None:
    found = locate("A claim with zero receipts", RAW)
    assert found is not None and found.method == "exact"
    assert RAW[found.receipt.start : found.receipt.end] == b"A claim with zero receipts"
    _verifies(found, RAW)


def test_locate_returns_first_occurrence() -> None:
    raw = b"same sentence here. filler. same sentence here."
    found = locate("same sentence here", raw)
    assert found is not None and found.receipt.start == 0


def test_locate_prefers_the_hinted_chunk() -> None:
    raw = b"same sentence here. filler. same sentence here."
    found = locate("same sentence here", raw, hint_start=20, hint_end=len(raw))
    assert found is not None and found.receipt.start == 28


def test_locate_survives_whitespace_reflow() -> None:
    # The model reflows the source's newline into a space; the receipt must
    # quote the SOURCE bytes, newline included.
    found = locate("0.25 exactly. A claim", RAW)
    assert found is not None and found.method == "tokens"
    assert "\n" in found.receipt.quote
    _verifies(found, RAW)


def test_locate_unwraps_quotation_marks_and_trailing_punctuation() -> None:
    found = locate('"The floor is 0.25 exactly,"'.replace(",", ""), RAW)
    assert found is not None and found.method == "exact"
    keys = candidate_keys('"The floor is 0.25"')
    assert 'The floor is 0.25' in keys


def test_locate_multibyte_offsets_are_bytes_not_chars() -> None:
    raw = "Prix: le café coûte €5 — vraiment.".encode("utf-8")
    found = locate("le café coûte €5", raw)
    assert found is not None
    r = found.receipt
    assert r.end - r.start == len("le café coûte €5".encode("utf-8"))
    _verifies(found, raw)


def test_locate_refuses_absent_and_degenerate_keys() -> None:
    assert locate("this text is nowhere in the source", RAW) is None
    assert locate("is", RAW, min_chars=10) is None
    assert locate("", RAW) is None


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def test_parse_extraction_accepts_mappings_and_bare_strings() -> None:
    title, proposals = parse_extraction(
        json.dumps(
            {
                "title": "T",
                "claims": [
                    {"text": "a fact", "quote": "its quote"},
                    "a bare string claim",
                ],
            }
        )
    )
    assert title == "T"
    assert proposals[0].quote == "its quote"
    assert proposals[1] == type(proposals[1])(text="a bare string claim", quote="")


def test_parse_extraction_rejects_the_unusable() -> None:
    with pytest.raises(LLMError):
        parse_extraction("no json here")
    with pytest.raises(LLMError):
        parse_extraction(json.dumps({"claims": [{"text": "x", "quote": "y"}]}))
    with pytest.raises(LLMError):
        parse_extraction(json.dumps({"title": "T", "claims": []}))


def test_parse_requote_strips_think_traces() -> None:
    assert parse_requote('<think>hmm</think>{"quote": "the bytes"}') == "the bytes"
    with pytest.raises(LLMError):
        parse_requote('{"quote": ""}')


# --------------------------------------------------------------------------
# End to end: the bundle passes its own gate
# --------------------------------------------------------------------------


def test_compile_verified_emits_only_verifying_receipts(tmp_path: Path) -> None:
    corpus = _corpus()
    bundle = compile_verified(corpus, CFG, tmp_path, client=QuotingClient())

    claims, text = read_bundle(bundle)
    assert claims, "a compliant model must produce a non-empty bundle"
    assert all(c.receipts for c in claims)

    kept, report = verify_bundle(claims, corpus.source_map())
    assert report.citation_integrity == 1.0
    assert len(kept) == len(claims)

    written = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    assert written["discarded_unlocatable"] == 0
    assert written["citation_integrity"] == 1.0
    assert written["claims"] == len(claims)
    assert written["receipts"] == sum(len(c.receipts) for c in claims)


def test_compile_verified_discards_what_it_cannot_pin(tmp_path: Path) -> None:
    corpus = _corpus()
    client = ParaphrasingClient()
    bundle = compile_verified(corpus, CFG, tmp_path, client=client)

    claims, _ = read_bundle(bundle)
    assert claims == []  # a claim that cannot quote its source is never published

    written = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    assert written["proposed_claims"] > 0
    assert written["discarded_unlocatable"] == written["proposed_claims"]
    assert written["citation_integrity"] is None
    # The requote loop ran, was bounded, and was counted.
    assert written["requote_calls"] == written["proposed_claims"] * CFG.requote_attempts
    assert client.requote_prompts


def test_compile_verified_recovers_via_the_requote_loop(tmp_path: Path) -> None:
    corpus = _corpus(1)
    bundle = compile_verified(corpus, CFG, tmp_path, client=RepentantClient())

    claims, _ = read_bundle(bundle)
    assert claims
    kept, report = verify_bundle(claims, corpus.source_map())
    assert report.citation_integrity == 1.0 and len(kept) == len(claims)

    written = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    assert written["located_after_requote"] >= 1
    assert written["discarded_unlocatable"] == 0


def test_compile_verified_falls_back_to_the_claim_text_as_key(tmp_path: Path) -> None:
    corpus = _corpus(1)
    verbatim = corpus.documents[0].raw.decode("utf-8").split("\n", 1)[0]

    def client(prompt: str) -> str:
        return json.dumps(
            {
                "title": "T",
                # The quote is a paraphrase, but the claim text itself is
                # verbatim source -- locate must fall back to it.
                "claims": [{"text": verbatim, "quote": "not in the source, zzz"}],
            }
        )

    bundle = compile_verified(corpus, CFG, tmp_path, client=client)
    claims, _ = read_bundle(bundle)
    assert [c.text for c in claims] == [verbatim]
    _, report = verify_bundle(claims, corpus.source_map())
    assert report.citation_integrity == 1.0


def test_compile_verified_deduplicates_claim_text(tmp_path: Path) -> None:
    corpus = _corpus(1)
    quote = "The emission share of subnet 74 is 0 percent."

    def client(prompt: str) -> str:
        return json.dumps(
            {
                "title": "Emissions",
                "claims": [
                    {"text": "One sentence, said twice.", "quote": quote},
                    {"text": "One sentence, said twice.", "quote": quote},
                ],
            }
        )

    bundle = compile_verified(corpus, CFG, tmp_path, client=client)
    claims, _ = read_bundle(bundle)
    assert [c.text for c in claims] == ["One sentence, said twice."]


def test_compile_verified_newline_quotes_survive_the_frontmatter_roundtrip(tmp_path: Path) -> None:
    """A tokens-tier receipt quotes the SOURCE's spacing, which can include a
    paragraph break. That newline must survive write_bundle -> read_bundle ->
    byte verification, or the whitespace repair tier is unshippable."""
    doc = Document(doc_id="d", raw=b"Alpha beta gamma.\n\nDelta epsilon zeta.")
    corpus = Corpus(
        seed="0" * 16, bench_version="0", documents=(doc,), facts=(), questions=()
    )

    def client(prompt: str) -> str:
        # The model reflows the paragraph break into a single space.
        return json.dumps(
            {
                "title": "T",
                "claims": [
                    {"text": "Gamma leads into delta.", "quote": "beta gamma. Delta epsilon"}
                ],
            }
        )

    bundle = compile_verified(corpus, CFG, tmp_path, client=client)
    claims, _ = read_bundle(bundle)
    assert len(claims) == 1
    assert "\n\n" in claims[0].receipts[0].quote  # the source's bytes, not the model's
    _, report = verify_bundle(claims, corpus.source_map())
    assert report.citation_integrity == 1.0


def test_compile_verified_trims_to_the_size_target_with_the_scorers_ruler(tmp_path: Path) -> None:
    """The first three real runs shipped at content_compression 0.30-0.32 and
    were floor-rejected: the byte-budget HEURISTIC cannot guarantee the gate.
    The trim pass must: the written bundle, measured with the scorer's own
    functions (read_pages + render_pages), lands under compress_to * corpus."""
    corpus = _corpus(2)
    cfg = CompileConfig(chunk_tokens=40, target_pages=3, compress_to=0.20)

    bundle = compile_verified(corpus, cfg, tmp_path, client=QuotingClient())

    from spec.okf import read_pages, render_pages

    visible = len(render_pages(read_pages(bundle)).encode("utf-8"))
    target = int(0.20 * corpus.total_bytes())
    assert visible <= target

    written = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    assert written["trimmed_for_budget"] > 0  # QuotingClient ignores the claim budget
    assert written["detail"]["reader_visible_bytes"] == visible

    # What survived the trim still verifies -- trimming must not corrupt receipts.
    claims, _ = read_bundle(bundle)
    if claims:
        _, report = verify_bundle(claims, corpus.source_map())
        assert report.citation_integrity == 1.0


def test_trim_is_deterministic(tmp_path: Path) -> None:
    corpus = _corpus(2)
    cfg = CompileConfig(chunk_tokens=40, target_pages=3, compress_to=0.20)
    a = compile_verified(corpus, cfg, tmp_path / "a", client=QuotingClient())
    b = compile_verified(corpus, cfg, tmp_path / "b", client=QuotingClient())
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*.md"))
    files_b = sorted(p.relative_to(b).as_posix() for p in b.rglob("*.md"))
    assert files_a == files_b
    for rel in files_a:
        assert (a / rel).read_bytes() == (b / rel).read_bytes()


def test_compile_verified_counts_chunk_failures_without_dying(tmp_path: Path) -> None:
    corpus = _corpus(1)
    calls = {"n": 0}

    def flaky(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMError("TimeoutError: simulated")
        return QuotingClient()(prompt)

    compile_verified(corpus, CFG, tmp_path, client=flaky)
    written = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    assert len(written["chunk_failures"]) == 1
    assert written["chunk_failures"][0]["reason"].startswith("TimeoutError")
