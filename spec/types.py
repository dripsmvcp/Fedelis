"""The data contract. Everything else in the repo builds against this file.

This is the reference implementation of docs/SPEC.md. It is deliberately
stdlib-only and dependency-free, because it is the thing outsiders implement
against: a receipt is 4 fields and a verifier is 3 lines, and if reading this
file requires installing anything then we have already lost the argument.

Maintainer-only (see .github/CODEOWNERS). A contributor edit to the contract
can never be trusted by the scorer that enforces the contract.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

# The version of the scoring contract. Bumping this rotates the generator's
# rendering templates (SPEC.md §4, "version rotation") and invalidates every
# published score. It is part of the determinism tuple:
#     score = f(bundle, corpus, seed, bench_version)
# History: "0" -> "1" when multihop questions entered the question set
# (docs/METRIC-DESIGN.md). The Week-1 rows were produced under "0" and
# reproduce from the git commit recorded in docs/WEEK-1-RESULT.md §7.
BENCH_VERSION = "1"

SOURCE_PREFIX = "sha256:"


def source_id(raw: bytes) -> str:
    """The content address of a source. Sources are immutable by construction:
    if the bytes change, it is a different source."""
    return SOURCE_PREFIX + hashlib.sha256(raw).hexdigest()


# --------------------------------------------------------------------------
# The receipt -- docs/SPEC.md §1
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Receipt:
    """A machine-checkable assertion that a piece of AI-written text is
    grounded in a specific span of a specific source.

        source: sha256 content address of the raw source bytes
        start:  byte offset, inclusive
        end:    byte offset, exclusive
        quote:  the EXACT bytes at [start, end)

    `quote` is mandatory. A pointer without quoted text (`^[file.md:42-58]`)
    is NOT a receipt -- it proves a line range exists, not that the text there
    says anything. That is the precise difference between us and
    llm-wiki-compiler and it must not be blurred.
    """

    source: str
    start: int
    end: int
    quote: str

    def to_json(self) -> dict[str, Any]:
        return {"source": self.source, "start": self.start, "end": self.end, "quote": self.quote}

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Receipt":
        return Receipt(
            source=str(d["source"]),
            start=int(d["start"]),
            end=int(d["end"]),
            quote=str(d["quote"]),
        )


@dataclass(frozen=True, slots=True)
class Claim:
    """A unit of compiled knowledge. A claim with zero VERIFYING receipts does
    not exist -- it is stripped from the bundle before the reader sees it
    (SPEC.md §3, step 1). Fabrication is not penalised; it is erased."""

    id: str
    text: str
    receipts: tuple[Receipt, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "receipts": [r.to_json() for r in self.receipts],
        }

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Claim":
        return Claim(
            id=str(d["id"]),
            text=str(d["text"]),
            receipts=tuple(Receipt.from_json(r) for r in d.get("receipts", ())),
        )


# --------------------------------------------------------------------------
# The corpus -- what the compiler sees. docs/DESIGN.md
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Document:
    """One rendered document in the corpus. `raw` is the byte-exact content;
    receipts index into it. We keep the bytes -- most systems store an
    embedding or a summary and throw the raw away, and then they cannot verify
    anything."""

    doc_id: str
    raw: bytes

    @property
    def source(self) -> str:
        return source_id(self.raw)


@dataclass(frozen=True, slots=True)
class PlantedFact:
    """A fact the GENERATOR planted, so the answer key is free (RIKER's
    paradigm inversion, arXiv 2601.08847 -- cite it, don't claim it).

    `doc_id` + `start`/`end` are where the fact's surface form was written.
    That offset table IS the answer key.
    """

    fact_id: str
    subject: str
    predicate: str
    obj: str
    doc_id: str
    start: int
    end: int
    fault: str | None = None  # "contradiction" | "supersession" | "aliasing" | None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Question:
    """One question per planted fact, with a gold short answer.

    `gold` is a tuple of acceptable surface forms. Grading is MECHANICAL
    (normalised exact match / token-F1 / numeric tolerance) -- never a judge.
    """

    qid: str
    text: str
    gold: tuple[str, ...]
    fact_id: str
    kind: str = "lookup"  # lookup | contradiction | supersession | aliasing | multihop

    def to_json(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "text": self.text,
            "gold": list(self.gold),
            "fact_id": self.fact_id,
            "kind": self.kind,
        }

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Question":
        return Question(
            qid=str(d["qid"]),
            text=str(d["text"]),
            gold=tuple(d["gold"]),
            fact_id=str(d["fact_id"]),
            kind=str(d.get("kind", "lookup")),
        )


@dataclass(frozen=True, slots=True)
class Corpus:
    """What the harness supplies and the miner never does (SPEC.md §4)."""

    seed: str
    bench_version: str
    documents: tuple[Document, ...]
    facts: tuple[PlantedFact, ...]
    questions: tuple[Question, ...]

    def source_map(self) -> dict[str, bytes]:
        """Content-addressed store: sha256 -> raw bytes. This is the substrate a
        receipt needs; you cannot check raw[start:end] unless you kept raw."""
        return {d.source: d.raw for d in self.documents}

    def total_bytes(self) -> int:
        return sum(len(d.raw) for d in self.documents)


# --------------------------------------------------------------------------
# The score -- docs/SPEC.md §3
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """Output of step 1. `stripped` claims are removed from the bundle BEFORE
    the reader sees it."""

    total_receipts: int
    verified_receipts: int
    total_claims: int
    kept_claims: int
    stripped_claim_ids: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()

    @property
    def citation_integrity(self) -> float:
        """% of receipts that verify. Must be 1.0 to merge."""
        if self.total_receipts == 0:
            return 0.0
        return self.verified_receipts / self.total_receipts

    @property
    def strip_rate(self) -> float:
        """% of claims removed. A fabrication tell."""
        if self.total_claims == 0:
            return 0.0
        return len(self.stripped_claim_ids) / self.total_claims


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """RESULT_JSON, emitted on stdout (sparkinfer's convention) so CI can parse
    it and label the PR without a human forming an opinion."""

    fidelity: float               # accuracy per 1k context tokens -- THE HEADLINE
    accuracy: float               # raw accuracy on held-out questions
    context_tokens: int
    citation_integrity: float     # must be 1.0 to merge
    coverage: float               # % of planted facts recoverable
    compression: float            # bundle bytes on disk / corpus bytes -- reported
    content_compression: float    # reader-visible bytes / corpus bytes -- must be < FLOOR
    strip_rate: float             # % of claims removed in step 1
    seed: str
    bench_version: str
    budget: int                   # context budget this row was scored at
    rejected: str | None = None   # non-None => hard reject (e.g. compression floor)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def canonical_json(obj: Any) -> str:
    """Deterministic serialisation. Two runs of the same (bundle, corpus, seed,
    bench_version) must produce BYTE-IDENTICAL output; CI asserts hash equality.
    sort_keys is not cosmetic here, it is the contract."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
