"""Extraction: the LLM proposes claims, each with a supporting quote.

The model is asked for `{text, quote}` pairs where `quote` is an exact
substring of the excerpt it was shown. It will not always comply -- models
paraphrase, "fix" typos, and reflow whitespace -- and that is fine, because the
quote is only a SEARCH KEY. compile/locate.py either finds the literal span in
the raw bytes or the claim dies. Nothing the model says is ever trusted into a
receipt directly.

Unlike compile_naive, a failed quote here MAY be retried (REQUOTE_PROMPT):
the baseline is a measurement instrument whose failures are the data, while
this package is the product, and a product is allowed to try again. The retry
count is bounded by config and every retry is counted in the compile report.

The LLM plumbing (ollama client, <think> stripping, JSON fishing) is a
deliberate copy of compile_naive's, not an import from it: the baseline is
frozen as the Week-1 instrument, and the product must be able to evolve
without touching it.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

Client = Callable[[str], str]


class LLMError(RuntimeError):
    """The model failed or returned something unusable for one call."""


PROMPT = """You are compiling a CITED knowledge wiki from a set of source documents.

Read the excerpt below and extract the important facts as claims. For EVERY
claim you must also copy a supporting quote: an EXACT, contiguous,
character-for-character substring of the excerpt. Do not paraphrase the quote.
Do not fix typos in it. Do not shorten words. Copy it.

Return ONLY a JSON object and nothing else:
{{"title": "<short page title>", "claims": [{{"text": "<one self-contained factual sentence>", "quote": "<exact substring of the excerpt>"}}, ...]}}

Excerpt:
{excerpt}
"""

# The size-budget variant, mirroring compile_naive's COMPRESSED_PROMPT: the
# budget is handed to the MODEL, which decides what to keep. Nothing is
# truncated on our side -- an overrun shows up in `content_compression`.
COMPRESSED_PROMPT = """You are compiling a COMPACT, CITED knowledge wiki from a set of source documents.

Read the excerpt below and extract the facts that matter most as claims.

HARD BUDGET: at most {max_claims} claims for this excerpt. Each claim must be a
short, self-contained factual sentence. You cannot fit everything -- keep what
matters most and drop the rest. Be terse.

For EVERY claim you must also copy a supporting quote: an EXACT, contiguous,
character-for-character substring of the excerpt. Do not paraphrase the quote.
Copy it.

Return ONLY a JSON object and nothing else:
{{{{"title": "<short page title>", "claims": [{{{{"text": "<short factual sentence>", "quote": "<exact substring of the excerpt>"}}}}, ...]}}}}

Excerpt:
{excerpt}
"""

REQUOTE_PROMPT = """The claim below was extracted from the excerpt, but the quote offered for it
was NOT an exact substring of the excerpt. Find the passage in the excerpt that
best supports the claim and copy it EXACTLY, character for character, including
its original punctuation and spacing.

Return ONLY a JSON object and nothing else:
{{"quote": "<exact substring of the excerpt>"}}

Claim:
{claim}

Excerpt:
{excerpt}
"""


@dataclass(frozen=True, slots=True)
class Proposal:
    """One claim as the model proposed it. `quote` is a search key, not a
    receipt; it may be empty (the claim text itself is then the only key)."""

    text: str
    quote: str


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    model: str = "qwen3.5:4b"
    host: str = "http://localhost:11434"
    timeout_s: int = 600
    # Bound the output. Ollama's default num_predict is unlimited; on a
    # CPU-only box an unbounded generation blows the timeout and reads as a
    # failed chunk. 640 tokens is ample for a JSON list of terse claims.
    num_predict: int = 640


def ollama_client(cfg: ExtractConfig) -> Client:
    """stdlib urllib against a local ollama, T=0. Transport and protocol
    problems become LLMError, which the caller counts and moves past."""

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
# Parsing what the model said
# --------------------------------------------------------------------------

_THINK_PAIR = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(response: str) -> str:
    text = _THINK_PAIR.sub("", response)
    lowered = text.lower()
    if "</think>" in lowered:
        text = text[lowered.rindex("</think>") + len("</think>") :]
    if "<think" in text.lower():
        raise LLMError("unterminated <think> trace")
    return text.strip()


def _json_object(response: str) -> dict:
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
    return obj


def parse_extraction(response: str) -> tuple[str, tuple[Proposal, ...]]:
    """Model output -> (page title, proposed claims).

    A claims entry may be a {text, quote} mapping or -- models drift -- a bare
    string, which is kept with an empty quote so locate can still try the claim
    text itself as a search key. Tolerating the drift here is free; rejecting
    it would convert a recoverable answer into a lost chunk.
    """
    obj = _json_object(response)

    title = str(obj.get("title") or "").strip()
    if not title:
        raise LLMError("missing title")

    raw_claims = obj.get("claims")
    if not isinstance(raw_claims, list):
        raise LLMError("missing claims list")

    proposals: list[Proposal] = []
    for entry in raw_claims:
        if isinstance(entry, str):
            text, quote = entry.strip(), ""
        elif isinstance(entry, dict):
            text = str(entry.get("text") or "").strip()
            quote = str(entry.get("quote") or "").strip()
        else:
            continue
        if text:
            proposals.append(Proposal(text=text, quote=quote))
    if not proposals:
        raise LLMError("no usable claims")

    return title, tuple(proposals)


def parse_requote(response: str) -> str:
    """Model output of REQUOTE_PROMPT -> the re-proposed quote."""
    obj = _json_object(response)
    quote = str(obj.get("quote") or "").strip()
    if not quote:
        raise LLMError("missing quote")
    return quote
