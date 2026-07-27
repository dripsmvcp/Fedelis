"""The hard part: pin a proposed quote to an exact byte span, or say no.

LLMs paraphrase; receipts demand literal bytes (SPEC.md §1: byte-for-byte,
no normalisation, no folding). This module is the bridge, and its one design
rule keeps the bridge sound:

    THE PROPOSED QUOTE IS ONLY A SEARCH KEY. THE RECEIPT'S QUOTE IS ALWAYS
    CUT FROM THE SOURCE BYTES THAT WERE FOUND.

So a receipt emitted here verifies by construction -- the only question locate
answers is WHERE, never WHETHER-ISH. When no span can be found, it returns
None and the caller discards the claim (docs/DESIGN.md: "if no exact span can
be found, drop the claim").

Everything here is deterministic string math. The repair tiers, in the order
they are tried (first hit wins; ties broken by lowest byte offset, chunk
before whole document):

    exact   -- the key's bytes appear verbatim in the source
    tokens  -- the key's whitespace-separated tokens appear as a consecutive
               token run in the source; the span snaps to [first token start,
               last token end) and the quote becomes the REAL bytes there,
               original newlines and spacing included

Before searching, a few deterministic variants of the key are tried: stripped,
unwrapped from one layer of quotation marks, trailing sentence punctuation
removed. These repair the model's most common copy errors (adding quotes,
appending a period, reflowing a line) without ever inventing bytes -- a variant
that does not literally occur in the source still finds nothing.

No fuzzy matching. A similarity threshold is a judgement call, and a receipt
found by judgement is a receipt nobody can re-derive. If the model cannot
produce something findable, the claim is not published.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from spec.types import Receipt, source_id

_WORD = re.compile(rb"\S+")

# One layer of symmetric quotation is unwrapped. Straight, curly, backtick.
_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("`", "`"))

_TRAILING_PUNCT = ".!?…"


@dataclass(frozen=True, slots=True)
class Located:
    """A found span plus HOW it was found, for the compile report. `method` is
    "exact" or "tokens"; the receipt is valid either way, by construction."""

    receipt: Receipt
    method: str


def candidate_keys(proposed: str) -> tuple[str, ...]:
    """Deterministic repair variants of the model's proposed quote, most
    faithful first. Order matters and is part of the compiler's behaviour."""
    out: list[str] = []

    def add(key: str) -> None:
        key = key.strip()
        if key and key not in out:
            out.append(key)

    add(proposed)
    stripped = proposed.strip()
    for open_q, close_q in _QUOTE_PAIRS:
        if (
            stripped.startswith(open_q)
            and stripped.endswith(close_q)
            and len(stripped) > len(open_q) + len(close_q)
        ):
            add(stripped[len(open_q) : len(stripped) - len(close_q)])
    for base in list(out):
        add(base.rstrip(_TRAILING_PUNCT))
    return tuple(out)


def _find_exact(key: bytes, raw: bytes, lo: int, hi: int) -> tuple[int, int] | None:
    i = raw.find(key, lo, hi)
    if i < 0:
        return None
    return i, i + len(key)


def _find_tokens(key: str, raw: bytes, lo: int, hi: int) -> tuple[int, int] | None:
    """Whitespace-insensitive: the key's tokens as a consecutive run of the
    source's tokens. Returns the byte span of the run in the SOURCE, so the
    caller quotes the source's own spacing, not the key's."""
    key_tokens = [t.encode("utf-8") for t in key.split()]
    if not key_tokens:
        return None
    words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(raw, lo, hi)]
    n = len(key_tokens)
    for i in range(len(words) - n + 1):
        if all(words[i + j][0] == key_tokens[j] for j in range(n)):
            return words[i][1], words[i + n - 1][2]
    return None


def locate(
    proposed: str,
    raw: bytes,
    *,
    hint_start: int = 0,
    hint_end: int | None = None,
    min_chars: int = 1,
) -> Located | None:
    """Find the literal span for a proposed quote in one document's raw bytes.

    `[hint_start, hint_end)` is the chunk the model was actually shown; it is
    searched before the whole document so that a phrase occurring in several
    places resolves to the occurrence the model plausibly meant. Both searches
    are first-occurrence, so the result is deterministic either way.

    `min_chars` rejects degenerate keys ("it", "3") whose receipts would be
    technically true and evidentially worthless. Policy belongs to the caller;
    the default rejects only the empty string.
    """
    hi = len(raw) if hint_end is None else min(hint_end, len(raw))
    lo = max(0, hint_start)
    src = source_id(raw)

    keys = [k for k in candidate_keys(proposed) if len(k) >= max(1, min_chars)]

    # Tier-major: an exact hit for ANY repair variant beats a token-run hit for
    # the most faithful one -- exact is the stronger evidence of what was meant.
    attempts: list[tuple[str, str, tuple[int, int] | None]] = []
    for key in keys:
        kb = key.encode("utf-8")
        attempts.append(("exact", key, _find_exact(kb, raw, lo, hi)))
        attempts.append(("exact", key, _find_exact(kb, raw, 0, len(raw))))
    for key in keys:
        attempts.append(("tokens", key, _find_tokens(key, raw, lo, hi)))
        attempts.append(("tokens", key, _find_tokens(key, raw, 0, len(raw))))

    for method, _key, span in attempts:
        if span is None:
            continue
        start, end = span
        try:
            quote = raw[start:end].decode("utf-8")
        except UnicodeDecodeError:
            # A span that is not valid UTF-8 cannot be carried in a JSON quote
            # field without lying about the bytes. Not locatable.
            continue
        return Located(receipt=Receipt(source=src, start=start, end=end, quote=quote), method=method)
    return None
