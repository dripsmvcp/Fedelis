"""Step 1 of the score: receipt verification. docs/SPEC.md §1 and §3.

    raw = sources[receipt.source]
    assert sha256(raw) == receipt.source
    assert raw[start:end] == receipt.quote.encode("utf-8")

That is the entire check. No model, no embedding, no judge. This module is the
differentiator of the project, so it is pure string math and integer arithmetic,
it runs in microseconds, and a stranger can re-run it.

Claims with zero VERIFYING receipts are STRIPPED from the bundle before the
reader sees it. They are not penalised with a deduction: fabrication deletes
your own content, which is a strictly stronger disincentive than a penalty.

The quote must match EXACTLY -- byte for byte. No whitespace normalisation, no
trimming, no unicode folding. Wanting to relax that is wanting to smuggle a
judgement call into the one place that must not have one (SPEC.md §1).
"""

from __future__ import annotations

from spec.types import Claim, Receipt, VerifyReport, source_id

# Failure reasons are diagnostic strings, not data. They are truncated so that a
# 40kB fabricated quote cannot turn the report into a denial-of-service.
_PREVIEW = 48


def _clip(b: bytes) -> str:
    return repr(b[:_PREVIEW]) + ("..." if len(b) > _PREVIEW else "")


def verify_receipt(receipt: Receipt, sources: dict[str, bytes]) -> tuple[bool, str | None]:
    """Check one receipt against the content-addressed source store.

    Returns (ok, failure_reason); failure_reason is None iff ok.
    """
    raw = sources.get(receipt.source)
    if raw is None:
        return False, f"unknown source {receipt.source!r}"

    # The store is untrusted input. Its keys CLAIM to be the sha256 of their
    # values; recompute and check. Skip this and a swapped-bytes store makes
    # every receipt indexed into it pass.
    if source_id(raw) != receipt.source:
        return False, f"source {receipt.source!r} does not hash to its own id (tampered store)"

    start, end = receipt.start, receipt.end
    if not isinstance(start, int) or not isinstance(end, int):
        return False, f"non-integer offsets [{start!r}:{end!r}] in {receipt.source!r}"

    # Every bound is checked BEFORE the slice, because Python slicing is
    # forgiving in exactly the ways a fabricated receipt needs it to be:
    # raw[9:4] is b"", raw[-5:-1] silently wraps around to the tail, and
    # raw[0:10**9] silently truncates. A guardless verifier passes all three.
    if start < 0 or end < 0:
        return False, f"negative offset [{start}:{end}] in {receipt.source!r}"
    if start > end:
        return False, f"start > end [{start}:{end}] in {receipt.source!r}"
    if end > len(raw):
        return False, f"end {end} is beyond source length {len(raw)} in {receipt.source!r}"

    if not receipt.quote:
        return False, f"empty quote in {receipt.source!r}: a zero-width receipt proves nothing"

    try:
        quote = receipt.quote.encode("utf-8")
    except UnicodeEncodeError:
        # json.loads will happily hand us a lone surrogate ("\ud800"), which is
        # not encodable. That is a bad receipt, not a scorer crash.
        return False, f"quote is not encodable as utf-8 in {receipt.source!r}"

    # BYTE offsets, not character offsets. len(quote) is the utf-8 byte length.
    if len(quote) != end - start:
        return False, (
            f"quote is {len(quote)} utf-8 bytes but span [{start}:{end}] is "
            f"{end - start} bytes in {receipt.source!r}"
        )

    if raw[start:end] != quote:
        return False, (
            f"quote does not match source bytes at [{start}:{end}] in {receipt.source!r}: "
            f"source has {_clip(raw[start:end])}, receipt claims {_clip(quote)}"
        )

    return True, None


def verify_claim(claim: Claim, sources: dict[str, bytes]) -> tuple[bool, list[str]]:
    """A claim survives iff it has >= 1 VERIFYING receipt (SPEC.md §1).

    Returns (survives, failure_reasons). The reasons are RECEIPT-level and are
    returned even when the claim survives: a failing receipt on a surviving
    claim still counts against citation_integrity, which must be 1.0 to merge.

    Invariant relied on by verify_bundle:
        len(failure_reasons) == number of receipts that failed
    so a claim with no receipts at all yields (False, []).
    """
    reasons: list[str] = []
    verified = 0
    for receipt in claim.receipts:  # tuple order -- deterministic, never sorted
        ok, reason = verify_receipt(receipt, sources)
        if ok:
            verified += 1
        else:
            assert reason is not None  # failure_reason is None iff ok
            reasons.append(reason)
    return verified >= 1, reasons


def verify_bundle(
    claims: list[Claim], sources: dict[str, bytes]
) -> tuple[list[Claim], VerifyReport]:
    """Step 1 of the score. Returns (kept_claims, report).

    Stripped claims are REMOVED from the bundle, not penalised. Kept claims are
    returned unchanged and in input order -- a surviving claim keeps every
    receipt it shipped, including any that failed, because the report already
    accounts for them and citation_integrity must be 1.0 to merge anyway.
    """
    kept: list[Claim] = []
    stripped_ids: list[str] = []
    failures: list[str] = []
    total_receipts = 0
    verified_receipts = 0

    for claim in claims:  # input order -- no set, no dict, no sort
        total_receipts += len(claim.receipts)
        survives, reasons = verify_claim(claim, sources)
        verified_receipts += len(claim.receipts) - len(reasons)
        failures.extend(f"{claim.id}: {reason}" for reason in reasons)

        if survives:
            kept.append(claim)
        else:
            stripped_ids.append(claim.id)
            if not claim.receipts:
                # Claim-level, not receipt-level: it contributes a failure line
                # but no receipt, so it cannot move citation_integrity. A claim
                # with zero receipts does not exist (SPEC.md §1).
                failures.append(f"{claim.id}: claim has no receipts")

    report = VerifyReport(
        total_receipts=total_receipts,
        verified_receipts=verified_receipts,
        total_claims=len(claims),
        kept_claims=len(kept),
        stripped_claim_ids=tuple(stripped_ids),
        failures=tuple(failures),
    )
    return kept, report
