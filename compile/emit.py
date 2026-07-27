"""Orchestration: chunk -> extract -> locate (with requote loop) -> pages ->
write the bundle -> run the repo's OWN verifier over what was written.

The last step is the compiler eating its own gate. Every receipt emitted here
verifies by construction (locate cuts quotes from source bytes), so a failure
in the post-write check means a bug in this package -- and the answer to a bug
in a citation compiler is to refuse to ship, loudly, not to ship and let the
scorer strip the evidence. compile/ importing score.verify is the same
read-only use of the public gate any miner makes before opening a PR; the
forbidden direction is score/ importing compile/, and that never happens.

The requote loop is the "retrieve-then-quote" loop docs/DESIGN.md predicts:
propose -> locate -> (on failure) ask the model to re-copy the quote exactly
-> locate again -> give up and DISCARD. Bounded, counted, and reported --
`discarded_unlocatable` in the compile report is the honest price of the gate,
and it should be watched: a rising discard rate is the compiler telling you
its extraction prompt and its locate tiers have drifted apart.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from compile.chunk import Chunk, chunk_corpus
from compile.extract import (
    COMPRESSED_PROMPT,
    PROMPT,
    REQUOTE_PROMPT,
    Client,
    ExtractConfig,
    LLMError,
    Proposal,
    ollama_client,
    parse_extraction,
    parse_requote,
)
from compile.locate import Located, locate
from compile.pages import CitedClaim, cluster_pages
from score.verify import verify_bundle
from spec.okf import Page, read_bundle, read_pages, render_pages, write_bundle
from spec.types import Corpus


@dataclass(frozen=True)
class CompileConfig:
    model: str = "qwen3.5:4b"
    chunk_tokens: int = 800
    target_pages: int = 8
    host: str = "http://localhost:11434"
    timeout_s: int = 600
    # Target reader-visible-bytes / corpus-bytes ratio, handed to the MODEL as
    # a claim budget exactly as in compile_naive. The SPEC floor rejects
    # content_compression >= 0.25, so the product default aims under it with
    # margin. None = unbounded (useful for experiments, unmergeable on the
    # board).
    compress_to: float | None = 0.20
    # Bytes one claim costs the READER-VISIBLE view, measured, not guessed: the
    # first three real runs averaged ~125-130 bytes per claim once page titles
    # and the index page are amortised in (the naive baseline's 90 counted the
    # sentence alone, and all three runs overshot the floor to 0.30-0.32).
    # Only used to turn the byte budget into a claim budget for the prompt; the
    # trim pass below is what actually guarantees the target.
    bytes_per_claim: int = 130
    num_predict: int = 640
    # How many times to ask the model to re-copy an unfindable quote before the
    # claim is discarded. 0 = the baseline behaviour plus locate's repairs.
    requote_attempts: int = 1
    # Shorter search keys than this are rejected before searching: a receipt
    # for "it" or "3" is technically true and evidentially worthless.
    min_quote_chars: int = 10

    def extract_config(self) -> ExtractConfig:
        return ExtractConfig(
            model=self.model,
            host=self.host,
            timeout_s=self.timeout_s,
            num_predict=self.num_predict,
        )


@dataclass(frozen=True)
class ChunkFailure:
    doc_id: str
    chunk_index: int
    reason: str
    response_head: str

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "reason": self.reason,
            "response_head": self.response_head,
        }


@dataclass(frozen=True)
class Discard:
    """One claim that could not be pinned to source bytes. Kept in the report
    (never the bundle) because the discard rate is the gate's visible cost."""

    doc_id: str
    chunk_index: int
    text: str
    proposed_quote: str
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "text": self.text[:200],
            "proposed_quote": self.proposed_quote[:200],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CompileReport:
    """Written NEXT TO the bundle, never inside it (bundle bytes are scored)."""

    model: str
    documents: int
    chunks: int
    extracted_chunks: int
    proposed_claims: int
    located_exact: int
    located_tokens: int
    located_after_requote: int
    requote_calls: int
    discarded_unlocatable: int
    trimmed_for_budget: int
    pages: int
    claims: int
    receipts: int
    citation_integrity: float | None  # None iff the bundle has no receipts
    chunk_failures: tuple[ChunkFailure, ...] = ()
    discards: tuple[Discard, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "documents": self.documents,
            "chunks": self.chunks,
            "extracted_chunks": self.extracted_chunks,
            "proposed_claims": self.proposed_claims,
            "located_exact": self.located_exact,
            "located_tokens": self.located_tokens,
            "located_after_requote": self.located_after_requote,
            "requote_calls": self.requote_calls,
            "discarded_unlocatable": self.discarded_unlocatable,
            "trimmed_for_budget": self.trimmed_for_budget,
            "pages": self.pages,
            "claims": self.claims,
            "receipts": self.receipts,
            "citation_integrity": self.citation_integrity,
            "chunk_failures": [f.to_json() for f in self.chunk_failures],
            "discards": [d.to_json() for d in self.discards],
            "detail": self.detail,
        }


def _locate_proposal(
    proposal: Proposal,
    chunk: Chunk,
    raw: bytes,
    cfg: CompileConfig,
    call: Client,
    counters: dict[str, int],
) -> tuple[Located | None, str]:
    """The retrieve-then-quote loop for ONE claim.

    Search keys, in order: the model's quote, then the claim text itself (the
    model sometimes writes a verbatim sentence as the claim and paraphrases the
    quote), then up to `requote_attempts` fresh quotes from the model. Returns
    (located, how) where `how` is "" when located is None.
    """
    for key in (proposal.quote, proposal.text):
        found = locate(
            key,
            raw,
            hint_start=chunk.start,
            hint_end=chunk.end,
            min_chars=cfg.min_quote_chars,
        )
        if found:
            return found, found.method

    for _ in range(max(0, cfg.requote_attempts)):
        counters["requote_calls"] += 1
        try:
            response = call(REQUOTE_PROMPT.format(claim=proposal.text, excerpt=chunk.text))
            quote = parse_requote(response)
        except LLMError:
            continue
        found = locate(
            quote,
            raw,
            hint_start=chunk.start,
            hint_end=chunk.end,
            min_chars=cfg.min_quote_chars,
        )
        if found:
            return found, "requote"
    return None, ""


def _reader_visible_bytes(bundle_path: Path) -> int:
    """THE SCORER'S OWN RULER, called on the written bundle. score_bundle
    measures `render_pages(read_pages(bundle))` -- reserved pages, titles and
    all -- and gates on it (SPEC.md §3 step 2). The first three real runs
    proved that estimating this number instead of measuring it overshoots the
    floor: the compiler must use the same two functions, or it is calibrating
    against a ruler nobody scores with."""
    return len(render_pages(read_pages(bundle_path)).encode("utf-8"))


def _write(bundle_path: Path, pages: tuple[Page, ...]) -> None:
    # write_bundle never deletes, so a page emptied by the trim pass would
    # leave its old file behind and the reader would still see it.
    if bundle_path.exists():
        shutil.rmtree(bundle_path)
    write_bundle(bundle_path, pages, title="fidelis bundle", log="")


def _trim_to_target(
    bundle_path: Path, pages: tuple[Page, ...], target_bytes: int
) -> tuple[tuple[Page, ...], int]:
    """Drop claims, longest text first, until the written bundle measures under
    `target_bytes` on the scorer's ruler. Returns (pages, dropped).

    Longest-first is a stated editorial policy, not a law of nature: fidelity
    pays per token, so the longest claim frees the most bytes per fact lost.
    A contributor with a better trim policy is welcome to beat this number --
    that is the game. Deterministic: ties break toward the later page and the
    later claim, so two runs trim identically.
    """
    trimmed = 0
    while _reader_visible_bytes(bundle_path) > target_bytes:
        best: tuple[int, int, int] | None = None
        for pi, page in enumerate(pages):
            for ci, claim in enumerate(page.claims):
                key = (len(claim.text.encode("utf-8")), pi, ci)
                if best is None or key > best:
                    best = key
        if best is None:
            break  # nothing left to drop; the scaffolding alone is over target
        _, pi, ci = best
        page = pages[pi]
        new_claims = page.claims[:ci] + page.claims[ci + 1 :]
        if new_claims:
            new_page = Page(path=page.path, title=page.title, body=page.body, claims=new_claims)
            pages = pages[:pi] + (new_page,) + pages[pi + 1 :]
        else:
            pages = pages[:pi] + pages[pi + 1 :]
        trimmed += 1
        _write(bundle_path, pages)
    return pages, trimmed


def compile_verified(
    corpus: Corpus,
    cfg: CompileConfig,
    out_dir: Path,
    *,
    client: Client | None = None,
) -> Path:
    """Compile the corpus into an OKF bundle in which EVERY claim carries at
    least one verifying receipt. Returns the bundle path; the compile report
    lands beside it as `compile_report.json`."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    call = client if client is not None else ollama_client(cfg.extract_config())

    raw_by_doc = {d.doc_id: d.raw for d in corpus.documents}
    chunks = chunk_corpus(corpus, cfg.chunk_tokens)

    # Byte budget -> per-chunk claim budget for the prompt, as in the baseline.
    per_chunk_claims = 0
    if cfg.compress_to is not None and chunks:
        target_bytes = cfg.compress_to * corpus.total_bytes()
        total_claims = max(1, int(target_bytes / cfg.bytes_per_claim))
        per_chunk_claims = max(1, total_claims // len(chunks))

    def _prompt_for(chunk: Chunk) -> str:
        if per_chunk_claims:
            return COMPRESSED_PROMPT.format(max_claims=per_chunk_claims, excerpt=chunk.text)
        return PROMPT.format(excerpt=chunk.text)

    counters = {
        "proposed": 0,
        "exact": 0,
        "tokens": 0,
        "requote": 0,
        "requote_calls": 0,
    }
    failures: list[ChunkFailure] = []
    discards: list[Discard] = []
    extractions: list[tuple[str, list[CitedClaim]]] = []

    for chunk in chunks:
        try:
            response = call(_prompt_for(chunk))
        except LLMError as exc:
            failures.append(ChunkFailure(chunk.doc_id, chunk.index, str(exc), ""))
            continue
        except Exception as exc:  # noqa: BLE001 -- an exotic client failure is still a datapoint
            failures.append(
                ChunkFailure(chunk.doc_id, chunk.index, f"{type(exc).__name__}: {exc}", "")
            )
            continue

        try:
            title, proposals = parse_extraction(response)
        except LLMError as exc:
            failures.append(ChunkFailure(chunk.doc_id, chunk.index, str(exc), response[:200]))
            continue

        raw = raw_by_doc[chunk.doc_id]
        cited: list[CitedClaim] = []
        for proposal in proposals:
            counters["proposed"] += 1
            found, how = _locate_proposal(proposal, chunk, raw, cfg, call, counters)
            if found is None:
                discards.append(
                    Discard(
                        doc_id=chunk.doc_id,
                        chunk_index=chunk.index,
                        text=proposal.text,
                        proposed_quote=proposal.quote,
                        reason="no literal span found for any search key",
                    )
                )
                continue
            counters[how] += 1
            cited.append(CitedClaim(text=proposal.text, receipts=(found.receipt,)))
        if cited:
            extractions.append((title, cited))

    pages = cluster_pages(extractions, cfg.target_pages)
    bundle_path = out_dir / "bundle"
    _write(bundle_path, pages)

    # Enforce the size target on the written bundle, with the scorer's ruler.
    # The prompt budget above is advisory (the model ignores it freely); this
    # is the part that makes the bundle actually mergeable under the floor.
    trimmed = 0
    if cfg.compress_to is not None:
        target_bytes = int(cfg.compress_to * corpus.total_bytes())
        pages, trimmed = _trim_to_target(bundle_path, pages, target_bytes)

    # The compiler eats its own gate: re-read what was WRITTEN (not what was
    # meant) and verify every receipt. Anything less than 100% is a bug here.
    written_claims, _text = read_bundle(bundle_path)
    kept, verify_report = verify_bundle(written_claims, corpus.source_map())
    integrity: float | None
    if verify_report.total_receipts == 0:
        integrity = None
    else:
        integrity = verify_report.citation_integrity
        if integrity < 1.0 or len(kept) != len(written_claims):
            raise RuntimeError(
                "compiler bug: the emitted bundle fails its own verification "
                f"(citation_integrity {integrity:.3f}, "
                f"{len(written_claims) - len(kept)} claims would be stripped). "
                "Refusing to ship it. First failures:\n  "
                + "\n  ".join(verify_report.failures[:5])
            )

    report = CompileReport(
        model=cfg.model,
        documents=len(corpus.documents),
        chunks=len(chunks),
        extracted_chunks=len(extractions),
        proposed_claims=counters["proposed"],
        located_exact=counters["exact"],
        located_tokens=counters["tokens"],
        located_after_requote=counters["requote"],
        requote_calls=counters["requote_calls"],
        discarded_unlocatable=len(discards),
        trimmed_for_budget=trimmed,
        pages=len(pages),
        claims=sum(len(p.claims) for p in pages),
        receipts=sum(len(c.receipts) for p in pages for c in p.claims),
        citation_integrity=integrity,
        chunk_failures=tuple(failures),
        discards=tuple(discards),
        detail={
            "per_chunk_claims": per_chunk_claims,
            "compress_to": cfg.compress_to,
            "requote_attempts": cfg.requote_attempts,
            "min_quote_chars": cfg.min_quote_chars,
            # The number the floor will actually gate on, measured with the
            # scorer's own functions on the shipped bytes.
            "reader_visible_bytes": _reader_visible_bytes(bundle_path),
            "corpus_bytes": corpus.total_bytes(),
        },
    )
    (out_dir / "compile_report.json").write_text(
        json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return bundle_path
