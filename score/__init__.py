"""The scorer. SPEC.md §3, in the order the spec mandates.

    1. verify  -- check every receipt by byte comparison; STRIP failing claims
    2. floor   -- reject outright if the bundle is too large for the corpus
    3. read    -- frozen local reader, T=0, sees ONLY the verified bundle
    4. grade   -- normalised exact match / token-F1 / numeric tolerance vs gold

    fidelity = accuracy / (context_tokens / 1000)

THE ORDER IS LOAD-BEARING AND MUST NOT BE REARRANGED.

  * Verify BEFORE read, or a fabricated claim gets to influence an answer it was
    never entitled to. Stripping is the whole disincentive: fabrication does not
    cost you points, it deletes your own content.
  * Floor BEFORE read, and it REJECTS -- it does not deduct. A bundle that copied
    the corpus in never reaches the reader, so it cannot post a number at all
    (SPEC.md §3 step 2: "reject the submission outright"). Scoring it and then
    subtracting something would leave a copy-everything submission on the
    leaderboard with a real fidelity next to it.
  * Grade AFTER read, mechanically. There is no model in this path that exercises
    judgement, and there never will be (CLAUDE.md, house rules).

Determinism: score = f(bundle, corpus, seed, bench_version). Nothing here reads a
clock, draws an unseeded random number, or iterates an unordered container into
the output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from score.grade import grade_all, normalise
from score.read import Reader, answer_questions
from score.report import emit_result_json, print_result, write_result
from score.verify import verify_bundle
from spec.okf import bundle_bytes, filter_claims, read_pages, render_pages
from spec.tokens import count_tokens, truncate_to_budget, unicode_env
from spec.types import Corpus, ScoreResult, VerifyReport

__all__ = [
    "FLOOR",
    "MAX_REPORTED_FAILURES",
    "score_bundle",
    "emit_result_json",
    "print_result",
    "write_result",
]

# SPEC.md §3 step 2: "FLOOR is a config constant; start at 0.25 and calibrate."
FLOOR = 0.25

# The report is data, not a log. A bundle with ten thousand broken receipts must
# not be able to turn RESULT_JSON into a megabyte.
MAX_REPORTED_FAILURES = 20


def _coverage(corpus: Corpus, text: str) -> float:
    """% of planted facts recoverable from the bundle -- reported, never gated.

    Mechanical by construction: a fact counts as present iff its planted surface
    form appears in the bundle's reader-visible text, compared after the same
    normalisation the grader uses. No model, no embedding, no similarity.

    Measured on the FULL verified text, before the budget truncation: coverage is
    a property of what the compiler wrote, not of how much of it we could afford
    to show the reader. The budget's cost shows up in `fidelity`, where it belongs.

    This is an UPPER BOUND and is documented as one. A substring test cannot tell
    that "3" appeared as a replica count rather than inside a port number, so it
    can only ever over-report. That is acceptable for a reported metric and would
    not be acceptable for a gated one, which is why coverage is not gated:
    `fidelity` is, and fidelity is measured by asking questions, not by grepping.
    """
    if not corpus.facts:
        return 0.0
    haystack = normalise(text)
    if not haystack:
        return 0.0
    found = sum(1 for f in corpus.facts if normalise(f.obj) in haystack)
    return found / len(corpus.facts)


def _detail(
    report: VerifyReport,
    *,
    bundle_size: int,
    corpus_size: int,
    content_bytes: int,
    floor: float,
    strip: bool,
    scores: dict[str, float],
    reader: Reader | None,
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "bundle_bytes": bundle_size,
        "corpus_bytes": corpus_size,
        # `content_compression` (a top-level ScoreResult field, and THE GATED
        # metric) is reader-visible prose bytes / corpus. `compression` -- total
        # on-disk bytes / corpus -- is reported, because it charges the bundle for
        # fixed OKF scaffolding and for receipt quote bytes the reader never sees:
        # the scale-up measured the honest max-squeeze bundle at 0.34-0.36 on disk
        # vs 0.19-0.21 reader-visible on a 17 KB corpus, and the gap does not
        # close at any realistic scale (docs/FLOOR-CALIBRATION.md, the flip).
        "content_bytes": content_bytes,
        "floor": floor,
        "strip": strip,
        "total_claims": report.total_claims,
        "kept_claims": report.kept_claims,
        "total_receipts": report.total_receipts,
        "verified_receipts": report.verified_receipts,
        "stripped_claim_ids": list(report.stripped_claim_ids[:MAX_REPORTED_FAILURES]),
        "verify_failures": list(report.failures[:MAX_REPORTED_FAILURES]),
        "n_verify_failures": len(report.failures),
        "n_questions": len(scores),
        "scores": scores,  # {qid: score}, already in sorted-qid order
        # The Unicode DB decides both the token DENOMINATOR (spec/tokens.py) and the
        # grading normalisation (score/grade.py). It moves between CPython releases,
        # so score = f(bundle, corpus, seed, bench_version) is only bit-identical
        # WITHIN a Unicode DB. Recording it here makes the dependency explicit and
        # checkable (SPEC.md §5). Known Week-2 hardening item: bundle a frozen table.
        "unicode_env": unicode_env(),
    }
    # A score is meaningless without the identity of the reader that produced it.
    spec = getattr(reader, "spec", None)
    if spec is not None:
        detail["reader"] = {
            "model": getattr(spec, "model", ""),
            "digest": getattr(spec, "digest", ""),
            "options": getattr(spec, "resolved_options", dict)(),
        }
    return detail


def score_bundle(
    bundle_path: str | Path,
    corpus: Corpus,
    seed: str,
    budget: int,
    reader: Reader,
    floor: float = FLOOR,
    strip: bool = True,
) -> ScoreResult:
    """Score one bundle at one context budget. SPEC.md §3.

    `strip` is a CALLER-CONTROLLED flag and it defaults to True, which is the
    spec. It exists as a flag for exactly one reason: the Week-1 falsification
    test measures WiCER's blind-compilation loss with an UNRECEIPTED baseline
    compiler, and under strip=True such a bundle strips to nothing and the loss
    reads a meaningless 100%. The experiment therefore runs with strip=False and
    citation_integrity 0.0, and says so. Every leaderboard row runs with the
    default.
    """
    seed = str(seed)
    if corpus.seed != seed:
        # score = f(bundle, corpus, seed, bench_version). A corpus that was not
        # built from this seed makes that tuple a lie, and the failure is silent:
        # the questions simply do not match the documents.
        raise ValueError(
            f"corpus was built from seed {corpus.seed!r}, scoring was asked for seed {seed!r}"
        )

    questions = list(corpus.questions)

    # -- Step 1: verify, and strip what does not verify -------------------------
    pages = read_pages(bundle_path)
    claims = [c for p in pages for c in p.claims]
    kept, report = verify_bundle(claims, corpus.source_map())

    if strip:
        # Strip by object identity, NOT by `c.id`. Claim ids are miner-controlled
        # and not unique, so an id-set membership test would let a fabricated claim
        # that reuses a verified claim's id survive stripping and reach the reader
        # (SPEC.md §3 step 1). `kept` holds the exact Claim objects that verified.
        pages = filter_claims(pages, kept)
    text = render_pages(pages)
    # Reader-visible prose only: excludes frontmatter, receipts and the OKF-reserved
    # files, so it is the basis for the overhead-free `content_compression` reported
    # below. Measured on the full verified text, like coverage, not the truncated view.
    content_bytes = len(text.encode("utf-8"))

    # -- Step 2: compression floor. REJECT, do not deduct. ----------------------
    # The floor is measured on READER-VISIBLE bytes (the verified prose the reader
    # will be handed), not on disk. The cheat the floor exists for -- hand the
    # reader the corpus -- is only possible through reader-visible text: corpus
    # pasted into claim text pays full price here, while bytes smuggled into
    # receipts or frontmatter never reach the reader and can buy no accuracy.
    # An on-disk floor would instead charge the bundle for its own citations
    # (each receipt carries a copy of its quote) and for fixed OKF scaffolding,
    # which is exactly what FLOOR-CALIBRATION.md measured: honest max-squeeze
    # bundles at 0.34-0.61 on disk vs 0.19-0.28 reader-visible, at every corpus
    # scale tried. On-disk `compression` is still reported -- it is the honest
    # cost-of-storage number -- it just does not gate.
    bundle_size = bundle_bytes(bundle_path)
    corpus_size = corpus.total_bytes()
    compression = bundle_size / corpus_size if corpus_size else 0.0
    content_compression = content_bytes / corpus_size if corpus_size else 0.0

    if content_compression >= floor:
        # The reader is NOT run. SPEC.md §3 step 2 says reject outright, and a
        # rejected submission must not be able to post a fidelity number at all.
        return ScoreResult(
            fidelity=0.0,
            accuracy=0.0,
            context_tokens=0,
            citation_integrity=report.citation_integrity,
            coverage=0.0,
            compression=compression,
            content_compression=content_compression,
            strip_rate=report.strip_rate,
            seed=seed,
            bench_version=corpus.bench_version,
            budget=budget,
            rejected="compression_floor",
            detail=_detail(
                report,
                bundle_size=bundle_size,
                corpus_size=corpus_size,
                content_bytes=content_bytes,
                floor=floor,
                strip=strip,
                scores={},
                reader=None,
            ),
        )

    # -- Step 3: read. The reader sees the verified bundle and nothing else. ----
    context = truncate_to_budget(text, budget)
    context_tokens = count_tokens(context)
    preds = answer_questions(reader, context, questions)

    # -- Step 4: grade. Mechanical. --------------------------------------------
    accuracy, scores = grade_all(preds, questions)

    # accuracy per 1k context tokens. An empty bundle answers nothing, so the
    # zero-token case is 0.0 and not an infinity -- a bundle that says nothing is
    # not infinitely efficient.
    fidelity = accuracy / (context_tokens / 1000) if context_tokens else 0.0

    return ScoreResult(
        fidelity=fidelity,
        accuracy=accuracy,
        context_tokens=context_tokens,
        citation_integrity=report.citation_integrity,
        coverage=_coverage(corpus, text),
        compression=compression,
        content_compression=content_compression,
        strip_rate=report.strip_rate,
        seed=seed,
        bench_version=corpus.bench_version,
        budget=budget,
        rejected=None,
        detail=_detail(
            report,
            bundle_size=bundle_size,
            corpus_size=corpus_size,
            content_bytes=content_bytes,
            floor=floor,
            strip=strip,
            scores=scores,
            reader=reader,
        ),
    )
