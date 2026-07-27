"""Mechanical answer matching -- SPEC.md §3, step 4.

NO LLM JUDGE. Not here, not anywhere in score/. This module is the reason the
project has a differentiator at all: a grade is a string comparison and an
integer division, it runs in microseconds, and a stranger can re-run it and get
the same float. The moment a model is asked whether an answer is "close enough",
the number stops being reproducible and we are arXiv 2606.09877's counterexample
(judge AUROC 0.90 -> 0.53 off-distribution) instead of the alternative to it.

The frozen reader ANSWERS. It never JUDGES. Everything below is regex, sets and
arithmetic.

THE GRADER IS NOT ASSUMED CORRECT, IT IS MEASURED. A mechanical matcher has a
false-negative rate: it marks correct answers wrong (paraphrase, unit suffix,
extra hedging). That rate is a PUBLISHED metric -- `fidelis graderaudit`,
docs/MINING.md -- computed on known-correct answers and reported alongside every
score. Nobody should trust a 2-point fidelity delta without knowing whether the
grader's own FNR is 1% or 12%. If you tighten or loosen anything in this file,
the audit number moves and that is the point: it is visible.

Determinism: pure functions of (pred, gold). No clock, no RNG, no model, no
network, no dict-iteration-order dependence in any output.

THE UNICODE DB IS PART OF THE REPRODUCTION ENVIRONMENT. `normalise` runs
`unicodedata.normalize("NFKC", s).casefold()`, and both NFKC and casefold are
defined by the interpreter's Unicode database, which changes between CPython
releases. So a grade is only bit-identical between two runs that share a Unicode
DB -- the same dependency spec/tokens.py's tokenizer has on the fidelity
denominator. It is not eliminated here (bundling a frozen Unicode table is a
Week-2 hardening item); it is made EXPLICIT and RECORDED via spec.tokens
`unicode_env()`, which the report writes into RESULT_JSON's `detail` so two runs
that claim to match (SPEC.md §5) can be checked to have been on the same DB.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from spec.tokens import tokenize
from spec.types import Question

__all__ = [
    "UNKNOWN",
    "F1_CREDIT_FLOOR",
    "MAX_PRED_NUMBERS",
    "normalise",
    "exact_match",
    "token_f1",
    "numeric_match",
    "grade_answer",
    "grade_all",
]

# The abstention token. score/read.py instructs the frozen reader to emit exactly
# this string when the context does not contain the answer, and grade_answer()
# scores it 0.0 before any lexical matching runs -- an abstention is a protocol
# signal, not a candidate answer, so it can never accidentally token-F1-match a
# gold string that happens to contain the word.
#
# CONSTRAINT ON gen/: no gold answer may normalise to "unknown". Such a question
# is unscoreable by construction, because a correct answer and an abstention are
# then the same bytes.
UNKNOWN = "UNKNOWN"

# Below this token-F1, partial credit is 0.0. Stated, not hidden: overlap under a
# half is mostly common-noun and entity-name noise ("the emission share of SN74"
# shares tokens with almost every gold answer in the corpus), and paying for it
# rewards padding the answer with likely tokens. At or above it, the F1 value
# itself is the score -- continuous, no cliff, no second magic number.
F1_CREDIT_FLOOR = 0.5

# A prediction that enumerates more than this many numbers is treated as carrying
# no numeric evidence. This is the numeric twin of F1's precision term: a bundle
# can inject text into the reader's context, so an answer that shotguns "0 1 2 3
# 4 ..." must not be able to brute-force a numeric gold. F1 already penalises
# lexical shotgunning through precision; numeric_match has no length penalty of
# its own, so it needs this.
MAX_PRED_NUMBERS = 8

_ARTICLES = frozenset({"a", "an", "the"})

# Strip every punctuation/symbol/underscore character, EXCEPT a decimal point
# between two digits -- "3.14" must not normalise to "314". Thousands separators
# are removed outright, so "1,000" and "1000" are the same answer.
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d)")
_PUNCT_RE = re.compile(r"(?P<decimal>(?<=\d)\.(?=\d))|[^\w\s]|_")

# Numbers are read off the RAW prediction, never off normalise() -- normalise
# strips punctuation, which would eat the sign and turn "-5" into "5".
# The lookbehind blocks a match that starts mid-number ("3.14" is one number, not
# 3 and 14) but deliberately allows a digit run that follows a letter, so "SN74"
# yields 74. That is a trade: it can also read the "3" out of "gpt3". The cost is
# a false positive rate on the grader, which is exactly what `fidelis graderaudit`
# publishes -- measured, not asserted.
_NUMBER_RE = re.compile(
    r"(?<![\d.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
)
_STRICT_NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def normalise(s: str) -> str:
    """Lowercase, strip articles, strip punctuation, collapse whitespace.

    NFKC first, so fullwidth digits and compatibility forms from the reader fold
    onto the ASCII the generator planted. (NFKC is a pure function of Python's
    Unicode table, which is pinned with the interpreter in CI -- it is part of the
    environment, like the reader digest.)
    """
    s = unicodedata.normalize("NFKC", s).casefold()
    s = _THOUSANDS_RE.sub("", s)
    s = _PUNCT_RE.sub(lambda m: "." if m.lastgroup == "decimal" else " ", s)
    return " ".join(w for w in s.split() if w not in _ARTICLES)


def exact_match(pred: str, gold: tuple[str, ...]) -> bool:
    """True iff the normalised prediction equals any normalised gold variant."""
    p = normalise(pred)
    if not p:
        return False
    return any(p == normalise(g) for g in gold)


def token_f1(pred: str, gold: tuple[str, ...]) -> float:
    """Max token-F1 over the gold variants. Multiset overlap, SQuAD-style.

    Precision is what stops an answer from winning by listing every plausible
    token: the longer the prediction, the more it pays for each token that is not
    in the gold.
    """
    p_toks = tokenize(normalise(pred))
    if not p_toks:
        return 0.0
    best = 0.0
    for g in gold:
        g_toks = tokenize(normalise(g))
        if not g_toks:
            continue
        overlap = sum((Counter(p_toks) & Counter(g_toks)).values())
        if overlap == 0:
            continue
        precision = overlap / len(p_toks)
        recall = overlap / len(g_toks)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best:
            best = f1
    return best


def _to_float(tok: str) -> float | None:
    """Parse a token that must be a number IN WHOLE. Returns None otherwise."""
    tok = unicodedata.normalize("NFKC", tok).strip().replace(",", "")
    if not _STRICT_NUMBER_RE.fullmatch(tok):
        return None
    try:
        v = float(tok)
    except ValueError:
        return None
    # inf/nan are not answers; they are how a matcher gets fooled.
    return v if math.isfinite(v) else None


def _numbers_in(s: str) -> list[float]:
    """Every number stated anywhere in a string."""
    s = unicodedata.normalize("NFKC", s)
    out: list[float] = []
    for m in _NUMBER_RE.finditer(s):
        v = _to_float(m.group(0))
        if v is not None:
            out.append(v)
    return out


def _close(a: float, b: float, rel_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0)


def numeric_match(pred: str, gold: tuple[str, ...], rel_tol: float = 1e-6) -> bool | None:
    """Numeric comparison with relative tolerance.

    APPLICABILITY is narrow on purpose: it returns None unless some gold variant
    is a number *in whole*. A gold of "1000 TAO" is a text answer that happens to
    contain a number -- the unit word carries meaning, and answering "1000 RAO"
    is not correct -- so it is graded as text. (grade_answer still refuses to hand
    out word-credit for a wrong number inside it; see the numeric-conflict rule.)

    None  = not applicable, caller falls through to string matching.
    False = a numeric gold exists and the prediction states no number within
            `rel_tol` of any of them.

    Tolerance is relative (math.isclose, abs_tol=0), so 3.14 == 3.140000001 and
    3.14 != 3.2, at every magnitude.
    """
    gold_nums = [v for v in (_to_float(g) for g in gold) if v is not None]
    if not gold_nums:
        return None
    pred_nums = _numbers_in(pred)
    if not pred_nums or len(pred_nums) > MAX_PRED_NUMBERS:
        return False
    return any(_close(p, g, rel_tol) for p in pred_nums for g in gold_nums)


def _numeric_conflict(pred: str, gold_variant: str, rel_tol: float = 1e-6) -> bool:
    """True iff both sides state numbers and none of them agree.

    This is what stops a wrong number from collecting partial credit for the words
    around it: "2000 TAO" against a gold of "1000 TAO" shares half its tokens, but
    the number WAS the answer.
    """
    g_nums = _numbers_in(gold_variant)
    if not g_nums:
        return False
    p_nums = _numbers_in(pred)
    if not p_nums:
        return False
    return not any(_close(p, g, rel_tol) for p in p_nums for g in g_nums)


def _is_unknown(pred: str) -> bool:
    return normalise(pred) == normalise(UNKNOWN)


def grade_answer(pred: str, gold: tuple[str, ...]) -> float:
    """Composite score in [0, 1].

    Precedence, in order:

      0. ABSTENTION. `pred` is the UNKNOWN token -> 0.0, immediately. Checked
         before any matching, so an abstention can never collect F1 credit.
      1. NUMERIC, if applicable (some gold variant is a number in whole). A hit
         scores 1.0 -- this is what lets 3.140000001 answer 3.14. A miss is NOT a
         veto: it falls through, because gold may carry a non-numeric variant too
         (gold = ("3.14", "pi") and pred = "pi" is correct).
      2. EXACT. Normalised exact match against any gold variant -> 1.0.
      3. TOKEN-F1, over the gold variants the prediction does not numerically
         CONTRADICT. Partial credit, but only at or above F1_CREDIT_FLOOR (0.5);
         below that the score is 0.0. See the constant for why.

    The numeric-conflict filter in step 3 is the deliberate asymmetry: a gold
    variant whose number the prediction contradicts pays nothing, not even for the
    words it got right. "2000 TAO" is not 60% of "1000 TAO" -- the number WAS the
    answer. A gold variant with no number in it is never filtered, so a symbolic
    answer to a numeric question still lands (gold ("3.14", "pi"), pred "pi").
    """
    if _is_unknown(pred):
        return 0.0

    if numeric_match(pred, gold) is True:
        return 1.0

    if exact_match(pred, gold):
        return 1.0

    usable = tuple(g for g in gold if not _numeric_conflict(pred, g))
    if not usable:
        return 0.0

    f1 = token_f1(pred, usable)
    return f1 if f1 >= F1_CREDIT_FLOOR else 0.0


def grade_all(
    preds: dict[str, str], questions: list[Question]
) -> tuple[float, dict[str, float]]:
    """Grade a whole question set.

    Returns (accuracy, {qid: score}). A MISSING prediction scores 0.0 -- silence
    is not abstention and abstention is not credit; both are zero.

    Predictions for qids not in `questions` are ignored: the harness supplies the
    question set, and the reader does not get to widen it.

    Determinism: questions are graded in sorted-qid order and the mean is summed
    in that order, so the returned float is bit-identical no matter what order the
    caller's list or dict happened to be in. Float addition is not associative;
    this is not decoration.
    """
    ordered = sorted(questions, key=lambda q: q.qid)
    seen: set[str] = set()
    for q in ordered:
        if q.qid in seen:
            raise ValueError(f"duplicate qid in question set: {q.qid!r}")
        seen.add(q.qid)

    scores: dict[str, float] = {}
    for q in ordered:
        pred = preds.get(q.qid)
        scores[q.qid] = 0.0 if pred is None else grade_answer(pred, q.gold)

    if not scores:
        return 0.0, {}
    total = 0.0
    for qid in scores:  # insertion order == sorted qid order, by construction above
        total += scores[qid]
    return total / len(scores), scores
