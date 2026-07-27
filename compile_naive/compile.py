"""Chunk -> ask an LLM to write wiki pages -> cluster -> emit an OKF bundle.

No verification. No receipts. No retries. See __init__.py before you touch this.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from spec.okf import Page, write_bundle
from spec.tokens import count_tokens
from spec.types import Claim, Corpus, Document

# `chunk_tokens` is counted in the tokens the scorer charges for (spec/tokens.py),
# so the knob means the same thing here as it does in the denominator. One-way
# dependency: compile_naive imports spec, never the reverse.

PROMPT = """You are compiling a knowledge wiki from a set of source documents.

Read the excerpt below and write the wiki content it belongs on.

Return ONLY a JSON object and nothing else:
{{"title": "<short page title>", "claims": ["<one self-contained factual sentence>", "..."]}}

Excerpt:
{excerpt}
"""

# The COMPRESSED variant. Same compiler, same blindness (no receipts, no
# verification) -- the only thing added is a SIZE BUDGET, which is what a real
# wiki lives under and what SPEC.md's compression floor demands.
#
# This is the regime WiCER's claim is actually about: a large corpus squeezed
# into a COMPACT knowledge base. Without a budget the compiler simply restates
# every sentence (measured: compression 1.3x, coverage 1.00) and there is no
# compilation to lose anything.
#
# CRITICAL, and the reason this is a fair test rather than a rigged one: WE DO
# NOT CHOOSE WHAT TO DROP. The budget is imposed; the MODEL decides what to keep.
# Any fact loss is the model's editorial judgement, which is exactly the
# phenomenon under test. A compiler that writes terse fact statements can fit
# every planted fact inside this budget (facts are ~4% of corpus bytes), so the
# budget is achievable LOSSLESSLY. Losing facts here is a choice, not a
# arithmetic necessity.
COMPRESSED_PROMPT = """You are compiling a COMPACT knowledge wiki from a set of source documents.

Read the excerpt below and write the wiki content it belongs on.

HARD BUDGET: at most {max_claims} claims for this excerpt. Each claim must be a
short, self-contained factual sentence. You cannot fit everything -- keep what
matters most and drop the rest. Be terse.

Return ONLY a JSON object and nothing else:
{{{{"title": "<short page title>", "claims": ["<short factual sentence>", "..."]}}}}

Excerpt:
{excerpt}
"""

Client = Callable[[str], str]


class LLMError(RuntimeError):
    """The model failed, or returned something unusable. This is RECORDED and
    the chunk is DROPPED. It is never retried: a retry loop would quietly
    convert the model's failures into successes, and those failures are exactly
    what this experiment exists to count."""


@dataclass(frozen=True)
class NaiveConfig:
    model: str = "qwen3.5:4b"
    chunk_tokens: int = 800
    target_pages: int = 8
    host: str = "http://localhost:11434"
    timeout_s: int = 600
    # Target bundle/corpus byte ratio. None = unbounded (the compiler restates
    # everything and compresses nothing -- measured 1.3x, coverage 1.00).
    # Set it to put the compiler under the size pressure a real wiki lives under
    # (SPEC.md's compression floor). The budget is passed to the MODEL, which
    # decides what to keep; nothing is truncated on our side.
    compress_to: float | None = None
    # Bytes a terse claim costs in the emitted bundle (sentence + YAML overhead).
    # Only used to turn a byte budget into a claim budget for the prompt.
    bytes_per_claim: int = 90
    # Bound the compiler's output. Ollama's default num_predict is unlimited, so
    # on a CPU-only box the model can generate until natural stop and blow past
    # the timeout -- which then reads as a fabricated ~100% fact loss rather than
    # a real compilation. A cap is also faithful to a real blind compiler: they
    # write bounded summaries, they do not reproduce the source. This is NOT a
    # knob to make the compiler artificially lossy -- 640 tokens is ample for the
    # JSON list of claim sentences this prompt asks for.
    num_predict: int = 640


@dataclass(frozen=True)
class Chunk:
    """A slice of one document's text.

    There are deliberately no byte offsets here. A compiler that tracks where a
    span came from can emit a receipt; this one cannot, which is the point. The
    provenance is thrown away at the first step, exactly as it is in the tools
    this baseline stands in for.
    """

    doc_id: str
    index: int
    text: str


@dataclass(frozen=True)
class Extraction:
    chunk: Chunk
    title: str
    claim_texts: tuple[str, ...]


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
class NaiveReport:
    """Written next to the bundle, never inside it.

    Two reasons it is outside: bundle bytes are scored against the compression
    floor (SPEC.md §3 step 2), and the reader must see only compiled pages.
    """

    model: str
    documents: int
    chunks: int
    extracted: int
    pages: int
    claims: int
    receipts: int  # always 0 -- if this is ever non-zero, someone "improved" the baseline
    failures: tuple[ChunkFailure, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "documents": self.documents,
            "chunks": self.chunks,
            "extracted": self.extracted,
            "pages": self.pages,
            "claims": self.claims,
            "receipts": self.receipts,
            "failures": [f.to_json() for f in self.failures],
        }


# --------------------------------------------------------------------------
# The reader-side LLM. Not in the scoring path, so it may call a model freely.
# --------------------------------------------------------------------------


def ollama_client(cfg: NaiveConfig) -> Client:
    """stdlib urllib against a local ollama. Any transport or protocol problem
    becomes an LLMError, which the caller records rather than retries."""

    url = cfg.host.rstrip("/") + "/api/generate"

    def call(prompt: str) -> str:
        body = json.dumps(
            {
                "model": cfg.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": cfg.num_predict},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(payload, dict):
            raise LLMError("ollama returned a non-object payload")
        return str(payload.get("response", ""))

    return call


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def _pack(units: Sequence[tuple[str, int]], budget: int, joiner: str) -> list[str]:
    """Greedy first-fit. Whitespace costs no tokens (spec/tokens.py charges only
    non-space runs), so a joined group costs exactly the sum of its parts and the
    budget arithmetic is exact rather than approximate."""

    packed: list[str] = []
    buf: list[str] = []
    size = 0
    for text, cost in units:
        if buf and size + cost > budget:
            packed.append(joiner.join(buf))
            buf, size = [], 0
        buf.append(text)
        size += cost
    if buf:
        packed.append(joiner.join(buf))
    return packed


def _split_oversized(paragraph: str, budget: int) -> list[str]:
    words = [(w, count_tokens(w)) for w in paragraph.split()]
    return _pack(words, budget, " ")


def chunk_document(doc: Document, chunk_tokens: int) -> tuple[Chunk, ...]:
    """Pack paragraphs into chunks of at most `chunk_tokens` tokens.

    No overlap. A fact that straddles a boundary is cut in half and one side of it
    is lost -- a real failure mode of blind chunking, and it stays in.
    """

    budget = max(1, chunk_tokens)
    text = doc.raw.decode("utf-8", errors="replace")

    units: list[tuple[str, int]] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        cost = count_tokens(para)
        if cost > budget:
            units.extend((piece, count_tokens(piece)) for piece in _split_oversized(para, budget))
        else:
            units.append((para, cost))

    packed = _pack(units, budget, "\n\n")
    return tuple(Chunk(doc_id=doc.doc_id, index=i, text=t) for i, t in enumerate(packed))


def chunk_corpus(corpus: Corpus, chunk_tokens: int) -> tuple[Chunk, ...]:
    out: list[Chunk] = []
    for doc in corpus.documents:
        out.extend(chunk_document(doc, chunk_tokens))
    return tuple(out)


# --------------------------------------------------------------------------
# Parsing what the model said
# --------------------------------------------------------------------------

_THINK_PAIR = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(response: str) -> str:
    """Reasoning models emit a trace before the answer. Remove it.

    An unterminated trace means the model hit its token budget mid-thought and
    never produced an answer. That is a failure and it is reported as one; it is
    not repaired and it is not re-rolled.
    """

    text = _THINK_PAIR.sub("", response)
    lowered = text.lower()
    if "</think>" in lowered:
        # Some models emit only the closing tag. Keep whatever follows the last one.
        text = text[lowered.rindex("</think>") + len("</think>") :]
    if "<think" in text.lower():
        raise LLMError("unterminated <think> trace")
    return text.strip()


def parse_page(response: str) -> tuple[str, tuple[str, ...]]:
    """Model output -> (page title, claim sentences). Exactly one attempt."""

    text = strip_think(response)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("no JSON object in response")
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise LLMError(f"unparseable JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise LLMError("JSON payload is not an object")

    title = str(obj.get("title") or "").strip()
    if not title:
        raise LLMError("missing title")

    raw_claims = obj.get("claims")
    if not isinstance(raw_claims, list):
        raise LLMError("missing claims list")
    claims = tuple(c.strip() for c in raw_claims if isinstance(c, str) and c.strip())
    if not claims:
        raise LLMError("no usable claims")

    return title, claims


# --------------------------------------------------------------------------
# Clustering and emission
# --------------------------------------------------------------------------


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "page"


def _claim_id(slug: str, ordinal: int) -> str:
    return f"{slug}-{ordinal:04d}"


def cluster_pages(extractions: Sequence[Extraction], target_pages: int) -> tuple[Page, ...]:
    """Bucket claims by the title the model gave them, then cap the page count.

    Overflow buckets are merged into one page rather than dropped. Dropping them
    would inflate the measured loss with a bookkeeping artifact, and the number
    has to be the model's loss, not ours.
    """

    buckets: dict[str, list[str]] = {}
    titles: dict[str, str] = {}
    for ex in extractions:
        slug = _slug(ex.title)
        titles.setdefault(slug, ex.title)
        bucket = buckets.setdefault(slug, [])
        for text in ex.claim_texts:
            bucket.append(text)

    if not buckets:
        return ()

    order = sorted(buckets, key=lambda s: (-len(buckets[s]), s))
    cap = max(1, target_pages)
    if len(order) > cap:
        kept = order[: max(1, cap - 1)]
        overflow = order[max(1, cap - 1) :]
        spill_slug = "other" if "other" not in kept else "other-topics"
        titles.setdefault(spill_slug, "Other")
        spill: list[str] = []
        for slug in overflow:
            spill.extend(buckets[slug])
        buckets = {s: buckets[s] for s in kept}
        buckets[spill_slug] = buckets.get(spill_slug, []) + spill
        order = kept + [spill_slug]

    pages: list[Page] = []
    for slug in order:
        seen: set[str] = set()
        claims: list[Claim] = []
        for text in buckets[slug]:
            if text in seen:
                continue
            seen.add(text)
            claims.append(
                # receipts=() -- THE POINT. This compiler cannot say where any of
                # this came from. Under SPEC.md §3 step 1 every one of these claims
                # is stripped, which is why an unverified compiler scores 0.0 on
                # citation_integrity. Stripping is a caller-controlled flag in the
                # scorer; it is DISABLED for the Week-1 fact-loss measurement.
                Claim(id=_claim_id(slug, len(claims)), text=text, receipts=())
            )
        if claims:
            # body="" on purpose: okf.render_pages already shows claim text to the
            # reader, so prose repeating it would bill the reader twice for the same
            # knowledge and depress fidelity for a formatting reason.
            pages.append(
                Page(
                    path=f"concepts/{slug}.md",
                    title=titles.get(slug, slug),
                    body="",
                    claims=tuple(claims),
                )
            )

    return tuple(pages)


def compile_corpus(
    corpus: Corpus,
    cfg: NaiveConfig,
    out_dir: Path,
    *,
    client: Client | None = None,
) -> Path:
    """Compile the corpus into an OKF bundle with no receipts. Returns the
    bundle path. Failures are counted in `naive_report.json` beside it."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    call = client if client is not None else ollama_client(cfg)

    chunks = chunk_corpus(corpus, cfg.chunk_tokens)
    extractions: list[Extraction] = []
    failures: list[ChunkFailure] = []

    # Turn the byte budget into a per-chunk claim budget for the PROMPT. The model
    # chooses what to keep; we never truncate its output -- if it blows the budget
    # that shows up as a high `compression` in the score, which is the honest signal.
    per_chunk_claims = 0
    if cfg.compress_to is not None and chunks:
        target_bytes = cfg.compress_to * corpus.total_bytes()
        total_claims = max(1, int(target_bytes / cfg.bytes_per_claim))
        per_chunk_claims = max(1, total_claims // len(chunks))

    def _prompt_for(chunk: Chunk) -> str:
        if per_chunk_claims:
            return COMPRESSED_PROMPT.format(max_claims=per_chunk_claims, excerpt=chunk.text)
        return PROMPT.format(excerpt=chunk.text)

    for chunk in chunks:
        try:
            response = call(_prompt_for(chunk))
        except LLMError as exc:
            failures.append(ChunkFailure(chunk.doc_id, chunk.index, str(exc), ""))
            continue
        except Exception as exc:  # a client that blows up in some other way is still a datapoint
            failures.append(
                ChunkFailure(chunk.doc_id, chunk.index, f"{type(exc).__name__}: {exc}", "")
            )
            continue

        try:
            title, claim_texts = parse_page(response)
        except LLMError as exc:
            # Recorded, not retried. The chunk's facts are now gone. That loss is
            # the measurement.
            failures.append(
                ChunkFailure(chunk.doc_id, chunk.index, str(exc), response[:200])
            )
            continue

        extractions.append(Extraction(chunk=chunk, title=title, claim_texts=claim_texts))

    pages = cluster_pages(extractions, cfg.target_pages)
    bundle_path = out_dir / "bundle"
    # log="" -- the failure log stays OUT of the bundle. Anything written inside it
    # is charged against the compression floor and shown to the reader.
    write_bundle(bundle_path, pages, title="naive bundle", log="")

    report = NaiveReport(
        model=cfg.model,
        documents=len(corpus.documents),
        chunks=len(chunks),
        extracted=len(extractions),
        pages=len(pages),
        claims=sum(len(p.claims) for p in pages),
        receipts=0,
        failures=tuple(failures),
    )
    (out_dir / "naive_report.json").write_text(
        json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return bundle_path
