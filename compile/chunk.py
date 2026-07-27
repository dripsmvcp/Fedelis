"""Chunking that never loses track of where the bytes came from.

The naive baseline (compile_naive) deliberately discards provenance at the
first step -- its Chunk has no offsets, which is exactly why it cannot emit a
receipt. This chunker is the opposite: every Chunk carries `(doc_id, source,
start, end)` and the invariant

    doc.raw[chunk.start:chunk.end].decode("utf-8") == chunk.text

so anything the model quotes from a chunk can be searched for in the raw bytes
it actually saw, and a receipt's offsets are grounded from the moment of birth.

All slicing happens on BYTES and all boundaries fall on ASCII whitespace
(paragraph breaks, word gaps), which can never split a multi-byte UTF-8
sequence -- so the decode above cannot fail on a valid-UTF-8 source, and byte
offsets stay honest even when the text contains multi-byte characters.

The packing arithmetic is exact for the same reason as in compile_naive:
spec/tokens.py charges only non-space runs, so a chunk that spans several
paragraphs (blank lines included) costs exactly the sum of its paragraphs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from spec.tokens import count_tokens
from spec.types import Corpus, Document

# Paragraph separator: a blank line. \s in a bytes pattern matches ASCII
# whitespace only, so this can never bisect a multi-byte character.
_PARA_SEP = re.compile(rb"\n\s*\n")
_WORD = re.compile(rb"\S+")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A byte-addressed slice of one document.

    `source` is the document's content address (sha256 of its raw bytes) --
    the same string a Receipt carries, kept here so locate never has to
    recompute or, worse, guess which document a claim came from.
    """

    doc_id: str
    source: str
    index: int
    start: int  # byte offset into the document's raw bytes, inclusive
    end: int    # byte offset, exclusive
    text: str   # raw[start:end], decoded


def _strip_span(raw: bytes, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) past surrounding ASCII whitespace."""
    while start < end and raw[start : start + 1].isspace():
        start += 1
    while end > start and raw[end - 1 : end].isspace():
        end -= 1
    return start, end


def _paragraph_spans(raw: bytes) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _PARA_SEP.finditer(raw):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(raw)))

    out: list[tuple[int, int]] = []
    for s, e in spans:
        s, e = _strip_span(raw, s, e)
        if e > s:
            out.append((s, e))
    return out


def _cost(raw: bytes, span: tuple[int, int]) -> int:
    return count_tokens(raw[span[0] : span[1]].decode("utf-8", errors="replace"))


def _split_oversized(raw: bytes, span: tuple[int, int], budget: int) -> list[tuple[int, int]]:
    """Split one over-budget paragraph on word boundaries, keeping offsets."""
    words = [(m.start(), m.end()) for m in _WORD.finditer(raw, span[0], span[1])]
    pieces: list[tuple[int, int]] = []
    buf: list[tuple[int, int]] = []
    size = 0
    for w in words:
        cost = _cost(raw, w)
        if buf and size + cost > budget:
            pieces.append((buf[0][0], buf[-1][1]))
            buf, size = [], 0
        buf.append(w)
        size += cost
    if buf:
        pieces.append((buf[0][0], buf[-1][1]))
    return pieces


def chunk_document(doc: Document, chunk_tokens: int) -> tuple[Chunk, ...]:
    """Pack paragraphs into chunks of at most `chunk_tokens` tokens.

    No overlap, same as the baseline: a fact that straddles a boundary is a
    real failure mode and it stays in. The difference is that a chunk here is a
    contiguous byte span of the document -- the model sees the actual bytes,
    blank lines and all, so what it copies out can be found again.
    """
    budget = max(1, chunk_tokens)
    raw = doc.raw

    units: list[tuple[int, int]] = []
    for span in _paragraph_spans(raw):
        if _cost(raw, span) > budget:
            units.extend(_split_oversized(raw, span, budget))
        else:
            units.append(span)

    packed: list[tuple[int, int]] = []
    buf: list[tuple[int, int]] = []
    size = 0
    for span in units:
        cost = _cost(raw, span)
        if buf and size + cost > budget:
            packed.append((buf[0][0], buf[-1][1]))
            buf, size = [], 0
        buf.append(span)
        size += cost
    if buf:
        packed.append((buf[0][0], buf[-1][1]))

    source = doc.source
    return tuple(
        Chunk(
            doc_id=doc.doc_id,
            source=source,
            index=i,
            start=s,
            end=e,
            text=raw[s:e].decode("utf-8", errors="replace"),
        )
        for i, (s, e) in enumerate(packed)
    )


def chunk_corpus(corpus: Corpus, chunk_tokens: int) -> tuple[Chunk, ...]:
    out: list[Chunk] = []
    for doc in corpus.documents:
        out.extend(chunk_document(doc, chunk_tokens))
    return tuple(out)
