"""Tests for score/verify.py -- the one file the whole project rests on.

WEEK-1.md definition of done: "score/verify.py catches a deliberately corrupted
quote". That is `test_corrupted_quote_one_byte_flip`, and everything else here
exists to stop a fix for one degenerate case from quietly breaking another.
"""

from __future__ import annotations

import ast
import sys
import unicodedata
from dataclasses import asdict
from pathlib import Path

import pytest

from spec.types import Claim, Receipt, canonical_json, source_id
from score.verify import verify_bundle, verify_claim, verify_receipt

ROOT = Path(__file__).resolve().parent.parent

ASCII_DOC = (
    b"Gittensor SN74 pays graded label multipliers.\n"
    b"defaultLabelMultiplier: 0\n"
    b"RIKER calls this a paradigm inversion: generate documents from ground truth.\n"
)

# Multi-byte on purpose: 2-byte (e-acute), 3-byte (CJK + corner brackets),
# 4-byte (emoji). This is where a char-vs-byte bug hides, so the tests below
# assert on the byte/char offset divergence directly, not just on pass/fail.
UTF8_DOC = (
    "Le taux d'émission de Gittensor est fixé à 32 %.\n"
    "サブネット74は「パラダイム反転」を採用した。\n"
    "Mango [VLAB] said: ship it \U0001f680\U0001f680 -- receipts or it did not happen.\n"
).encode("utf-8")

# Whitespace and case, deliberately load-bearing: padded spans, a tab, a CRLF.
# The exactness tests below build quotes that differ from the span ONLY in ways
# a normalising verifier would forgive, at IDENTICAL byte length, so the length
# guard cannot mask the bug.
WS_DOC = b"line one\n SN74 \nGittensor pays\ttabbed\ncrlf ending\r\n"


def store(*docs: bytes) -> dict[str, bytes]:
    return {source_id(d): d for d in docs}


def receipt_for(raw: bytes, quote: str) -> Receipt:
    """Build a receipt that MUST verify: byte offsets located in the raw bytes."""
    qb = quote.encode("utf-8")
    start = raw.index(qb)
    return Receipt(source=source_id(raw), start=start, end=start + len(qb), quote=quote)


def claim(cid: str, *receipts: Receipt) -> Claim:
    return Claim(id=cid, text=f"text of {cid}", receipts=tuple(receipts))


# --------------------------------------------------------------------------
# The happy path
# --------------------------------------------------------------------------


def test_receipt_verifies_against_a_real_source():
    r = receipt_for(ASCII_DOC, "defaultLabelMultiplier: 0")
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is True
    assert reason is None  # failure_reason is None iff ok


def test_receipt_verifies_at_the_very_start_and_very_end_of_a_source():
    head = Receipt(source=source_id(ASCII_DOC), start=0, end=9, quote="Gittensor")
    tail = Receipt(
        source=source_id(ASCII_DOC),
        start=len(ASCII_DOC) - len(b"ground truth.\n"),
        end=len(ASCII_DOC),  # flush with the end: end is exclusive, so this is in bounds
        quote="ground truth.\n",
    )
    assert verify_receipt(head, store(ASCII_DOC))[0] is True
    assert verify_receipt(tail, store(ASCII_DOC))[0] is True


# --------------------------------------------------------------------------
# WEEK-1 definition of done: a corrupted quote is caught
# --------------------------------------------------------------------------


def test_corrupted_quote_one_byte_flip():
    """WEEK-1 DoD. Flip exactly one byte of the quote; length is unchanged, so
    ONLY the byte comparison can catch it."""
    good = receipt_for(ASCII_DOC, "paradigm inversion")
    qb = bytearray(good.quote.encode("utf-8"))
    qb[3] ^= 0x01  # ASCII 'a' (0x61) -> '`' (0x60): still valid utf-8, same byte length
    bad = Receipt(
        source=good.source, start=good.start, end=good.end, quote=bytes(qb).decode("utf-8")
    )
    assert bad.quote != good.quote

    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start  # the length guard cannot save us
    ok, reason = verify_receipt(bad, store(ASCII_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_corrupted_quote_in_a_multibyte_source():
    good = receipt_for(UTF8_DOC, "パラダイム反転")
    bad = Receipt(
        source=good.source,
        start=good.start,
        end=good.end,
        # Same character count AND same utf-8 byte length (all 3-byte CJK).
        quote="パラダイム反麻",
    )
    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start
    ok, reason = verify_receipt(bad, store(UTF8_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


# --------------------------------------------------------------------------
# The store itself is untrusted
# --------------------------------------------------------------------------


def test_flipped_byte_in_the_source_fails_the_sha256_check():
    """Tampered store: the key still claims to be sha256(value), but the value
    was swapped. The flipped byte is OUTSIDE the quoted span, so raw[start:end]
    still equals the quote -- only the hash check can catch this."""
    good = receipt_for(ASCII_DOC, "defaultLabelMultiplier: 0")
    tampered = bytearray(ASCII_DOC)
    victim = ASCII_DOC.index(b"paradigm")  # outside [start, end)
    assert not (good.start <= victim < good.end)
    tampered[victim] ^= 0x01

    bad_store = {source_id(ASCII_DOC): bytes(tampered)}
    assert bytes(tampered)[good.start : good.end] == good.quote.encode("utf-8")

    ok, reason = verify_receipt(good, bad_store)
    assert ok is False
    assert "tampered store" in reason


def test_unknown_source_fails():
    other = b"a document that is not in the store"
    r = Receipt(source=source_id(other), start=0, end=1, quote="a")
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False
    assert "unknown source" in reason


def test_source_id_is_matched_exactly_not_by_prefix():
    r = receipt_for(ASCII_DOC, "Gittensor")
    truncated = Receipt(source=r.source[: len(r.source) - 1], start=r.start, end=r.end, quote=r.quote)
    ok, reason = verify_receipt(truncated, store(ASCII_DOC))
    assert ok is False
    assert "unknown source" in reason


# --------------------------------------------------------------------------
# Off-by-one
# --------------------------------------------------------------------------


def test_off_by_one_on_start_fails():
    good = receipt_for(ASCII_DOC, "paradigm inversion")
    for start in (good.start - 1, good.start + 1):
        bad = Receipt(source=good.source, start=start, end=good.end, quote=good.quote)
        ok, reason = verify_receipt(bad, store(ASCII_DOC))
        assert ok is False, f"start={start} must not verify"
        assert reason


def test_off_by_one_on_end_fails():
    good = receipt_for(ASCII_DOC, "paradigm inversion")
    for end in (good.end - 1, good.end + 1):
        bad = Receipt(source=good.source, start=good.start, end=end, quote=good.quote)
        ok, reason = verify_receipt(bad, store(ASCII_DOC))
        assert ok is False, f"end={end} must not verify"
        assert reason


def test_window_shifted_by_one_fails_on_bytes_not_on_length():
    """The nastiest off-by-one: the span keeps the right LENGTH but slides one
    byte. Only the byte comparison catches it."""
    good = receipt_for(ASCII_DOC, "paradigm inversion")
    bad = Receipt(source=good.source, start=good.start - 1, end=good.end - 1, quote=good.quote)
    ok, reason = verify_receipt(bad, store(ASCII_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


# --------------------------------------------------------------------------
# Degenerate spans. Python's slice semantics make every one of these a silent
# pass unless it is guarded before the slice.
# --------------------------------------------------------------------------


def test_empty_quote_never_verifies():
    src = source_id(ASCII_DOC)
    for start, end in ((0, 0), (5, 5), (len(ASCII_DOC), len(ASCII_DOC))):
        r = Receipt(source=src, start=start, end=end, quote="")
        ok, reason = verify_receipt(r, store(ASCII_DOC))
        assert ok is False, "a zero-width receipt proves nothing"
        assert "empty quote" in reason


def test_negative_offsets_fail_even_when_python_would_slice_them_happily():
    # raw[-15:-1] is a REAL slice of the tail. A verifier that just slices passes this.
    tail = ASCII_DOC[-15:-1]
    r = Receipt(source=source_id(ASCII_DOC), start=-15, end=-1, quote=tail.decode("utf-8"))
    assert ASCII_DOC[r.start : r.end] == r.quote.encode("utf-8")  # Python says yes
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False  # we say no
    assert "negative offset" in reason


def test_start_greater_than_end_fails():
    r = Receipt(source=source_id(ASCII_DOC), start=30, end=10, quote="Gittensor")
    assert ASCII_DOC[r.start : r.end] == b""  # Python happily returns empty
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False
    assert "start > end" in reason


def test_end_beyond_source_length_fails():
    r = Receipt(
        source=source_id(ASCII_DOC),
        start=0,
        end=len(ASCII_DOC) + 10,
        quote=ASCII_DOC.decode("utf-8"),
    )
    assert ASCII_DOC[r.start : r.end] == ASCII_DOC  # Python silently truncates
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False
    assert "beyond source length" in reason


def test_start_beyond_source_length_fails():
    n = len(ASCII_DOC)
    r = Receipt(source=source_id(ASCII_DOC), start=n + 1, end=n + 4, quote="SN74")
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False
    assert reason


def test_quote_length_must_equal_the_span_length():
    src = source_id(ASCII_DOC)
    short = Receipt(source=src, start=0, end=9, quote="Git")           # 3 bytes into a 9-byte span
    long_ = Receipt(source=src, start=0, end=3, quote="Gittensor")     # 9 bytes into a 3-byte span
    for r in (short, long_):
        ok, reason = verify_receipt(r, store(ASCII_DOC))
        assert ok is False
        assert "utf-8 bytes but span" in reason


def test_lone_surrogate_quote_fails_instead_of_crashing():
    # json.loads('"\\ud800"') produces exactly this. It is not utf-8 encodable.
    r = Receipt(source=source_id(ASCII_DOC), start=0, end=3, quote="\ud800")
    ok, reason = verify_receipt(r, store(ASCII_DOC))
    assert ok is False
    assert "not encodable as utf-8" in reason


# --------------------------------------------------------------------------
# Exactness: no normalisation, no trimming, no unicode folding (SPEC.md §1).
# Every quote below has the SAME byte length as its span and differs only in a
# way a "helpful" verifier would forgive. Relaxing any of these is how a
# judgement call gets smuggled into the one place that must not have one.
# --------------------------------------------------------------------------


def test_surrounding_whitespace_is_not_trimmed():
    good = receipt_for(WS_DOC, " SN74 ")
    assert verify_receipt(good, store(WS_DOC))[0] is True

    bad = Receipt(source=good.source, start=good.start, end=good.end, quote="\tSN74\t")
    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start
    assert bad.quote.strip() == good.quote.strip()  # a .strip()-ing verifier would pass this
    ok, reason = verify_receipt(bad, store(WS_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_case_is_not_folded():
    good = receipt_for(WS_DOC, "Gittensor")
    bad = Receipt(source=good.source, start=good.start, end=good.end, quote="GITTENSOR")
    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start
    assert bad.quote.lower() == good.quote.lower()  # a .lower()-ing verifier would pass this
    ok, reason = verify_receipt(bad, store(WS_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_inner_whitespace_is_not_collapsed():
    good = receipt_for(WS_DOC, "pays\ttabbed")
    bad = Receipt(source=good.source, start=good.start, end=good.end, quote="pays tabbed")
    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start  # tab and space are both 1 byte
    ok, reason = verify_receipt(bad, store(WS_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_unicode_compatibility_forms_are_not_folded():
    """Halfwidth katakana NFKC-folds to the fullwidth form the source actually
    contains, at IDENTICAL utf-8 byte length (3 bytes each). So a verifier that
    normalises would accept this quote, and only a raw byte comparison rejects
    it. SPEC.md §1: no unicode folding."""
    good = receipt_for(UTF8_DOC, "ネット")
    assert verify_receipt(good, store(UTF8_DOC))[0] is True

    halfwidth = "ﾈｯﾄ"
    assert unicodedata.normalize("NFKC", halfwidth) == good.quote  # folds to the same string
    assert halfwidth.encode("utf-8") != good.quote.encode("utf-8")  # but not to the same bytes

    bad = Receipt(source=good.source, start=good.start, end=good.end, quote=halfwidth)
    assert len(bad.quote.encode("utf-8")) == bad.end - bad.start  # the length guard cannot save us
    ok, reason = verify_receipt(bad, store(UTF8_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_crlf_is_not_normalised_to_lf():
    """The real bug this catches: reading the source with open(path) instead of
    open(path, "rb"), so universal newlines silently eat the \\r."""
    good = receipt_for(WS_DOC, "ending\r\n")
    assert verify_receipt(good, store(WS_DOC))[0] is True

    bad = Receipt(source=good.source, start=good.start, end=good.end, quote="ending\n")
    ok, reason = verify_receipt(bad, store(WS_DOC))
    assert ok is False
    assert "utf-8 bytes but span" in reason  # 7 bytes offered for an 8-byte span


# --------------------------------------------------------------------------
# BYTE offsets, not character offsets. The char-vs-byte bug lives here.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "émission",                                    # 2-byte e-acute
        "fixé à 32 %",                            # 2-byte, mid-line
        "「パラダイム反転」",  # 3-byte CJK + brackets
        "\U0001f680\U0001f680",                             # 4-byte emoji pair
        "receipts or it did not happen.",                   # pure ASCII, but far past multibyte text
    ],
)
def test_multibyte_quotes_verify_at_byte_offsets(quote):
    r = receipt_for(UTF8_DOC, quote)
    ok, reason = verify_receipt(r, store(UTF8_DOC))
    assert ok is True, reason


@pytest.mark.parametrize(
    "quote",
    [
        "\U0001f680\U0001f680",
        "receipts or it did not happen.",
        "「パラダイム反転」",
    ],
)
def test_character_offsets_do_not_verify(quote):
    """The bug this catches: computing offsets on the decoded str. For these
    quotes the char offset is strictly LESS than the byte offset, so a
    char-offset receipt points at the wrong bytes and must fail."""
    text = UTF8_DOC.decode("utf-8")
    char_start = text.index(quote)
    byte_start = UTF8_DOC.index(quote.encode("utf-8"))
    assert char_start < byte_start, "test is not exercising the byte/char divergence"

    r = Receipt(
        source=source_id(UTF8_DOC),
        start=char_start,
        end=char_start + len(quote),  # character length, the bug
        quote=quote,
    )
    ok, reason = verify_receipt(r, store(UTF8_DOC))
    assert ok is False
    assert reason


def test_span_starting_mid_codepoint_fails():
    """Correct byte LENGTH, but the window starts one byte inside a 4-byte
    emoji. The sliced bytes are not even valid utf-8, so they cannot equal the
    encoding of any str."""
    emoji = "\U0001f680"
    start = UTF8_DOC.index(emoji.encode("utf-8"))
    r = Receipt(source=source_id(UTF8_DOC), start=start + 1, end=start + 5, quote=emoji)
    assert r.end - r.start == len(emoji.encode("utf-8"))  # length guard cannot save us
    with pytest.raises(UnicodeDecodeError):
        UTF8_DOC[r.start : r.end].decode("utf-8")  # (proving the slice is mid-codepoint)

    ok, reason = verify_receipt(r, store(UTF8_DOC))
    assert ok is False
    assert "does not match source bytes" in reason


def test_multibyte_offsets_are_byte_exact_across_the_whole_document():
    """Sweep: every planted quote in the multi-byte doc must verify at its byte
    offset and fail one byte either side of it."""
    src = store(UTF8_DOC)
    for quote in ("émission", "サブネット74", "\U0001f680", "32 %"):
        good = receipt_for(UTF8_DOC, quote)
        assert verify_receipt(good, src)[0] is True
        for delta in (-1, 1):
            slid = Receipt(
                source=good.source,
                start=good.start + delta,
                end=good.end + delta,
                quote=good.quote,
            )
            assert verify_receipt(slid, src)[0] is False, f"{quote!r} shifted {delta} must fail"


# --------------------------------------------------------------------------
# Claims: survive iff >= 1 verifying receipt
# --------------------------------------------------------------------------


def test_claim_with_one_good_receipt_survives():
    c = claim("c1", receipt_for(ASCII_DOC, "graded label multipliers"))
    survives, reasons = verify_claim(c, store(ASCII_DOC))
    assert survives is True
    assert reasons == []


def test_claim_survives_when_one_of_two_receipts_fails():
    good = receipt_for(ASCII_DOC, "graded label multipliers")
    bad = Receipt(source=good.source, start=0, end=9, quote="Gittensox")  # one byte off
    c = claim("c1", bad, good)

    survives, reasons = verify_claim(c, store(ASCII_DOC))
    assert survives is True, ">= 1 verifying receipt is enough"
    assert len(reasons) == 1  # but the failure is still reported


def test_claim_with_zero_verifying_receipts_is_stripped():
    src = source_id(ASCII_DOC)
    c = claim(
        "c1",
        Receipt(source=src, start=0, end=9, quote="Gittensox"),
        Receipt(source=src, start=0, end=0, quote=""),
    )
    survives, reasons = verify_claim(c, store(ASCII_DOC))
    assert survives is False
    assert len(reasons) == 2


def test_claim_with_no_receipts_at_all_does_not_survive():
    survives, reasons = verify_claim(claim("c1"), store(ASCII_DOC))
    assert survives is False
    assert reasons == []  # no RECEIPT failed; there were none. verify_bundle reports the claim.


# --------------------------------------------------------------------------
# Bundles: strip, don't penalise. And the reported metrics.
# --------------------------------------------------------------------------


def _mixed_bundle() -> list[Claim]:
    src = source_id(ASCII_DOC)
    good_a = receipt_for(ASCII_DOC, "graded label multipliers")
    good_b = receipt_for(ASCII_DOC, "defaultLabelMultiplier: 0")
    bad = Receipt(source=src, start=0, end=9, quote="Gittensox")
    fabricated = Receipt(source=src, start=1000, end=1010, quote="0123456789")
    return [
        claim("c1", good_a),                 # 1 receipt,  1 verifies -> kept
        claim("c2", good_b, bad),            # 2 receipts, 1 verifies -> kept
        claim("c3", bad, fabricated),        # 2 receipts, 0 verify   -> stripped
        claim("c4"),                         # 0 receipts             -> stripped
    ]


def test_verify_bundle_strips_and_keeps_the_right_claims():
    kept, report = verify_bundle(_mixed_bundle(), store(ASCII_DOC))

    assert [c.id for c in kept] == ["c1", "c2"]  # input order preserved
    assert report.stripped_claim_ids == ("c3", "c4")
    assert report.kept_claims == 2
    assert report.total_claims == 4


def test_citation_integrity_and_strip_rate():
    _, report = verify_bundle(_mixed_bundle(), store(ASCII_DOC))

    assert report.total_receipts == 5      # 1 + 2 + 2 + 0
    assert report.verified_receipts == 2   # good_a, good_b
    assert report.citation_integrity == pytest.approx(2 / 5)
    assert report.strip_rate == pytest.approx(2 / 4)


def test_a_clean_bundle_scores_full_citation_integrity_and_zero_strip_rate():
    claims = [
        claim("c1", receipt_for(ASCII_DOC, "graded label multipliers")),
        claim("c2", receipt_for(UTF8_DOC, "\U0001f680\U0001f680")),
    ]
    kept, report = verify_bundle(claims, store(ASCII_DOC, UTF8_DOC))

    assert len(kept) == 2
    assert report.citation_integrity == 1.0  # the merge gate
    assert report.strip_rate == 0.0
    assert report.failures == ()


def test_a_fully_fabricated_bundle_is_emptied_not_penalised():
    src = source_id(ASCII_DOC)
    claims = [claim(f"c{i}", Receipt(source=src, start=0, end=5, quote="WRONG")) for i in range(3)]
    kept, report = verify_bundle(claims, store(ASCII_DOC))

    assert kept == []  # the fabricator deleted their own content
    assert report.strip_rate == 1.0
    assert report.citation_integrity == 0.0


def test_failures_are_attributed_to_their_claim():
    _, report = verify_bundle(_mixed_bundle(), store(ASCII_DOC))

    assert len(report.failures) == 4  # 3 failing receipts + 1 receiptless claim
    assert sum(f.startswith("c2: ") for f in report.failures) == 1
    assert sum(f.startswith("c3: ") for f in report.failures) == 2
    assert "c4: claim has no receipts" in report.failures
    # A receiptless claim contributes a failure LINE but no receipt, so it cannot
    # drag citation_integrity down. Only real receipts move that number.
    assert report.total_receipts == 5


def test_empty_bundle_is_degenerate_but_does_not_crash():
    kept, report = verify_bundle([], store(ASCII_DOC))
    assert kept == []
    assert report.total_claims == 0
    assert report.total_receipts == 0
    assert report.citation_integrity == 0.0
    assert report.strip_rate == 0.0


def test_verify_bundle_does_not_mutate_its_inputs():
    claims = _mixed_bundle()
    before = canonical_json([c.to_json() for c in claims])
    sources = store(ASCII_DOC)
    keys_before = sorted(sources)

    verify_bundle(claims, sources)

    assert canonical_json([c.to_json() for c in claims]) == before
    assert sorted(sources) == keys_before
    assert len(claims) == 4


def test_kept_claims_are_returned_unchanged():
    kept, _ = verify_bundle(_mixed_bundle(), store(ASCII_DOC))
    c2 = next(c for c in kept if c.id == "c2")
    assert len(c2.receipts) == 2  # a surviving claim keeps every receipt it shipped


# --------------------------------------------------------------------------
# The contract: determinism, and no third-party code in the scoring path
# --------------------------------------------------------------------------


def test_verification_is_deterministic():
    claims = _mixed_bundle()
    sources = store(ASCII_DOC)

    kept_a, report_a = verify_bundle(claims, sources)
    kept_b, report_b = verify_bundle(claims, sources)

    # score = f(bundle, corpus, seed, bench_version), bit-identical on re-run.
    assert canonical_json(asdict(report_a)) == canonical_json(asdict(report_b))
    assert [c.id for c in kept_a] == [c.id for c in kept_b]


def test_report_is_insensitive_to_source_store_insertion_order():
    claims = [
        claim("c1", receipt_for(ASCII_DOC, "graded label multipliers")),
        claim("c2", receipt_for(UTF8_DOC, "\U0001f680\U0001f680")),
    ]
    forward = {source_id(ASCII_DOC): ASCII_DOC, source_id(UTF8_DOC): UTF8_DOC}
    reverse = {source_id(UTF8_DOC): UTF8_DOC, source_id(ASCII_DOC): ASCII_DOC}

    _, a = verify_bundle(claims, forward)
    _, b = verify_bundle(claims, reverse)
    assert canonical_json(asdict(a)) == canonical_json(asdict(b))


def test_scoring_path_imports_nothing_third_party():
    """House rule: spec/, score/, gen/ are stdlib-only. A dependency in the
    scoring path is a dependency a stranger has to trust."""
    allowed = set(sys.stdlib_module_names) | {"spec", "score", "gen"}
    tree = ast.parse((ROOT / "score" / "verify.py").read_text(encoding="utf-8"))

    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append(node.module.split(".")[0])

    assert roots, "expected at least the spec.types import"
    assert set(roots) <= allowed, f"third-party import in the scoring path: {sorted(set(roots) - allowed)}"
