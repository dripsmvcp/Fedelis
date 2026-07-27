"""The fidelity denominator: context tokens consumed.

    score = accuracy(held_out | verified_bundle) / context_tokens   (SPEC.md §3)

We commit our own tokenizer here, in the spec package, rather than asking the
reader for its token count. Two structural reasons:

1. **The number must not move when the reader is swapped.** If the denominator
   came out of the reader's BPE vocabulary, then pinning a new frozen reader
   would silently rescore every published run, and the leaderboard would be
   comparing rows measured with two different rulers. `fidelity` is a ratio
   between entrants; the unit only has to be the *same* unit for everyone, not
   the reader's unit.

2. **It must be computable without loading a model.** Scoring is stdlib-only,
   CPU-only, offline, and finishes in seconds on ubuntu-latest (SPEC.md §5).
   A denominator that needs a vocab file to compute is a dependency in the
   scoring path, and a dependency in the scoring path is one more thing a
   stranger has to trust before they believe the number.

So: a token is what `_TOKEN_RE` says it is. A fidelis token is not a GPT token
and we never claim it is. It sits within a small constant factor of a BPE count
on English prose, which is all the 4k/16k/64k budget curve needs in order to
mean something, and it is stable, inspectable, and identical on every machine.

Determinism: pure function of the input string. No model, no network, no state.

THE UNICODE DB IS PART OF THE REPRODUCTION ENVIRONMENT. `_TOKEN_RE`'s letter class
(the "run of unicode letters" branch) leans on the interpreter's notion of what a
letter and a digit are, and that is decided by the interpreter's Unicode database,
which changes between CPython releases (3.11 ships Unicode 14, 3.12 ships 15, 3.13 ships
15.1, 3.14 ships 16). So `count_tokens` -- the fidelity DENOMINATOR -- is only
bit-identical between two runs that share a Unicode DB. This is not "fixed" here:
it is made EXPLICIT and RECORDED, via `unicode_env()`, so two runs that claim to
match (SPEC.md §5, "bit-identical, reproducible by a stranger") can be checked to
have been on the same Unicode DB. score/grade.py's NFKC/casefold has the identical
dependency. Bundling a frozen Unicode table is a Week-2 hardening item, out of
scope for Week 1; recording the dependency is the Week-1 fix.
"""

from __future__ import annotations

import re
import sys
import unicodedata

__all__ = ["tokenize", "count_tokens", "truncate_to_budget", "unicode_env"]


def unicode_env() -> dict[str, str]:
    """The parts of the reproduction environment that decide tokenisation and
    grading normalisation. Goes into RESULT_JSON's `detail` so two runs that claim
    to match can be checked to have been on the same Unicode DB.

        unidata_version -- the interpreter's Unicode database version. `_TOKEN_RE`
                           (this file) and NFKC/casefold (score/grade.py) both read
                           it; it moves between CPython releases.
        python          -- interpreter major.minor. The Unicode DB is pinned to the
                           interpreter, so this is the other half of the pin.

    Determinism: reads two constants of the running interpreter. No clock, no RNG.
    """
    return {
        "unidata_version": unicodedata.unidata_version,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }

_TOKEN_RE = re.compile(
    r"""
      \d+(?:[.,]\d+)*   # 3 | 3.14 | 1,000 -- one token. A number is not split by
                        # the punctuation inside it, so "3.14" costs what it looks
                        # like it costs, and grade.py can compare it as a unit.
    | [^\W\d_]+         # a run of unicode letters
    | [^\s]             # everything else non-space, one character at a time:
                        # punctuation, symbols, underscore, emoji, CJK
    """,
    re.VERBOSE,
)


def tokenize(text: str) -> list[str]:
    """Split text into the tokens the scorer charges for."""
    return _TOKEN_RE.findall(text)


def count_tokens(text: str) -> int:
    """The denominator. Never zero-divide on this: callers must guard empty text."""
    return sum(1 for _ in _TOKEN_RE.finditer(text))


def truncate_to_budget(text: str, budget: int) -> str:
    """Longest prefix of `text` that costs at most `budget` tokens.

    Cuts on a token boundary, never mid-token, and returns a genuine *prefix* of
    the original string -- receipts index into raw bytes, so a truncation that
    rewrote or re-joined the text would invalidate every offset downstream.

    Under budget, the text is returned unchanged (not stripped, not re-spaced).
    """
    if budget <= 0:
        return ""
    end = 0
    seen = 0
    for m in _TOKEN_RE.finditer(text):
        seen += 1
        if seen > budget:
            return text[:end]
        end = m.end()
    return text
