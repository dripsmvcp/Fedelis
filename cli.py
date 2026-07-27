"""fidelis -- the command line.

    fidelis gen        --seed HEX [--out DIR] [--docs N] [--difficulty D]
    fidelis verify     --bundle DIR --corpus DIR
    fidelis score      --bundle DIR --corpus DIR --seed HEX [--budget 4096]
    fidelis experiment --seed HEX [--seeds N]        <- THE WEEK-1 FALSIFICATION TEST
    fidelis headtohead --seed HEX [--bundle DIR]     <- THE KILL-CRITERION: beat grep or die
    fidelis commit     --bundle DIR                  <- hash-commit BEFORE the seed exists
    fidelis reveal     --bundle DIR --commitment HEX --beacon HEX
    fidelis graderaudit                              <- the grader's own error rate
    fidelis gstudy RESULTS...                        <- is the board a measurement or dice?

`experiment` is the one that matters. It is allowed to kill the project, and it
prints the verdict that does it, unsoftened. Everything else here is plumbing.

This file is NOT in the scoring path (spec/, score/, gen/ are). It may print, it
may parse arguments, it may construct a reader. It still does not read a clock or
draw an unseeded random number, because its output lands in files that a stranger
has to be able to reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Sequence

from compile import CompileConfig, compile_verified
from compile_naive import NaiveConfig, compile_corpus, ollama_client
from gen import BENCH_VERSION, DIFFICULTIES, build_corpus, read_corpus, write_corpus
from gen.mix import check_question_mix, question_mix
from score import FLOOR, score_bundle
from score.ablate import ablate_pages
from score.grade import grade_all, normalise
from score.read import (
    DEFAULT_HOST,
    GREEDY_OPTIONS,
    Reader,
    ReaderError,
    ReaderSpec,
    answer_questions,
    load_reader,
    resolve_digest,
)
from score.report import print_result, write_result
from score.verify import verify_bundle
from spec.okf import read_pages, write_bundle
from spec.tokens import count_tokens, tokenize, truncate_to_budget
from spec.types import Corpus, canonical_json

# The reader is the same one for every arm of every run. Swapping it rescores
# everything, so it is a default in one place, not a habit spread across call sites.
DEFAULT_READER_MODEL = "qwen3:1.7b"

# The naive compiler is deliberately NOT the reader: a compiler that shares the
# reader's weights could encode knowledge in phrasing the reader happens to like,
# and we would be measuring a private channel instead of compilation.
DEFAULT_COMPILER_MODEL = "qwen3.5:4b"

# WEEK-1.md decision gate. These are the thresholds the project agreed to be
# killed by, written down before the number was known.
THESIS_HOLDS = 0.30
THESIS_DEAD = 0.10

# WEEK-1.md, definition of done: "the control arm answers >=80% of its own
# questions from the raw corpus". Below this, the generator is the suspect.
CONTROL_ARM_MIN = 0.80

# A compiler chunk can fail two ways, and only ONE of them is a real measurement.
# TRANSPORT failures (timeout, dropped connection) mean the model never answered:
# the chunk's facts are lost to OPS, not to compilation. PARSE failures (the model
# answered but returned unusable text) are legitimate blind-compiler loss. If a run
# is dominated by transport failures we are measuring the environment, and reporting
# its ~100% "loss" would FALSELY CONFIRM the thesis -- the exact failure WEEK-1.md
# forbids. So a transport-heavy or empty compile is refused, like a floor rejection.
_INFRA_FAILURE_PREFIXES = (
    "TimeoutError", "URLError", "HTTPError", "OSError", "ConnectionError",
    "ConnectionResetError", "RemoteDisconnected", "IncompleteRead", "socket.timeout",
)
# Above this share of chunks lost to transport, the run measures ops, not compilation.
_INFRA_ABORT_RATE = 0.20


def _is_infra_failure(reason: str) -> bool:
    return any(reason.startswith(p) for p in _INFRA_FAILURE_PREFIXES)


def _check_compile_health(seed_dir: Path, seed: str) -> dict:
    """Refuse to turn a compiler/infrastructure failure into a fake loss number.

    An empty bundle (0 claims) or a transport-dominated compile is not a
    measurement of blind-compilation fact loss; it is a measurement of a crash.
    Scoring it would report ~100% loss and falsely satisfy the decision gate.
    """
    report = json.loads((seed_dir / "naive_report.json").read_text(encoding="utf-8"))
    chunks = int(report.get("chunks", 0))
    claims = int(report.get("claims", 0))
    failures = report.get("failures", [])
    n_infra = sum(1 for f in failures if _is_infra_failure(str(f.get("reason", ""))))
    infra_rate = (n_infra / chunks) if chunks else 1.0

    if claims == 0:
        detail = (
            f"{n_infra} of {chunks} chunks hit transport/timeout errors; raise "
            "--compiler-timeout, reduce load, or use a faster compiler model."
            if n_infra
            else f"the model returned unusable output on all {chunks} chunks; check the "
            "compiler model."
        )
        raise SystemExit(
            f"seed {seed}: the naive compiler produced an EMPTY bundle (0 claims from "
            f"{chunks} chunks). Nothing to measure. This is an infrastructure failure, "
            f"not compilation loss -- scoring it would report ~100% loss and FALSELY "
            f"CONFIRM the thesis. {detail}"
        )
    if infra_rate > _INFRA_ABORT_RATE:
        raise SystemExit(
            f"seed {seed}: {n_infra}/{chunks} compiler chunks failed on transport/timeout "
            f"({infra_rate:.0%} > {_INFRA_ABORT_RATE:.0%}). This run measures the environment, "
            "not compilation loss. Raise --compiler-timeout, reduce load, or use a faster "
            "compiler model. Do not report this run."
        )
    return {"chunks": chunks, "claims": claims, "n_infra_failures": n_infra,
            "n_parse_failures": len(failures) - n_infra}


# --------------------------------------------------------------------------
# reader construction
# --------------------------------------------------------------------------


def _num_ctx(budget: int) -> int:
    """The reader's context window, sized from the scored budget.

    ollama SILENTLY truncates a prompt longer than num_ctx. A truncated context
    measures the runtime, not the compiler, and it fails in the direction that
    flatters us -- the bundle looks smaller than it is. Headroom of 2x covers the
    prompt scaffolding and the gap between a fidelis token (spec/tokens.py) and a
    BPE token.
    """
    return max(int(GREEDY_OPTIONS["num_ctx"]), 2 * budget)


def _reader(args: argparse.Namespace, budget: int):
    model = args.reader_model
    host = args.host
    # No --reader-digest: resolve what the runtime is actually serving and PIN to
    # it for the run, recording it in RESULT_JSON. With --reader-digest: the pin is
    # asserted, and a runtime serving something else raises before a question is
    # asked. The second form is what a published row must use.
    digest = args.reader_digest or resolve_digest(model, host=host)
    spec = ReaderSpec(model=model, digest=digest, options={"num_ctx": _num_ctx(budget)})
    return load_reader(spec, host=host)


def _raw_context(corpus: Corpus, budget: int) -> str:
    """The control arm's context: the raw corpus, exactly as the compiler saw it.

    Documents in doc-id order, which is generation order. No headers, no summary,
    no retrieval -- the control arm is "what could a reader answer if compilation
    had never happened", and anything we add here is a compiler we did not admit
    to writing.
    """
    text = "\n\n".join(d.raw.decode("utf-8") for d in corpus.documents)
    return truncate_to_budget(text, budget)


# --------------------------------------------------------------------------
# grep -- the baseline the compiler has to beat (ROADMAP.md Week-4 kill-criterion)
# --------------------------------------------------------------------------

# A tiny, hand-fixed stopword set. Deliberately small: a big NLTK-style list is a
# dependency and a moving target, and the baseline only has to be an honest floor,
# not a good IR system. grep, the tool people actually reach for, has no stopwords
# at all -- this just keeps "what/is/the" from matching every line.
_GREP_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "did", "for",
    "from", "how", "in", "is", "it", "its", "many", "much", "of", "on", "or",
    "that", "the", "to", "was", "were", "what", "which", "who", "whom", "whose",
    "why", "with", "when", "where",
})


def _query_terms(question: str) -> list[str]:
    """Distinct lowercased content terms of a question, in first-seen order.

    Deterministic: tokenises with the scorer's own tokenizer, drops stopwords and
    sub-3-char tokens, de-duplicates preserving order. The output order comes from
    the ordered scan, never from iterating the `seen` set, so it is stable across
    hash seeds (the determinism contract, SPEC.md §5).
    """
    terms: list[str] = []
    seen: set[str] = set()
    for tok in tokenize(question.lower()):
        if len(tok) < 3 or tok in _GREP_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return terms


def _grep_context(corpus: Corpus, question: str, budget: int, n: int) -> str:
    """The grep baseline's context for one question: the top-N source lines that
    match the question's terms, returned in source reading order, truncated to
    budget.

    This is the floor ROADMAP.md's Week-4 kill-criterion names -- `grep` over the
    raw documents, a line ranked by how many distinct query terms it contains,
    ties broken by document then line order (never by score-iteration order, so
    it is stable across hash seeds). Every line is a verbatim substring of a
    source, so the arm needs no receipts and can invent nothing: it can only
    surface text already in the corpus.
    """
    terms = _query_terms(question)
    if not terms:
        return ""
    # (-score, doc_idx, line_idx, line): negative score so a plain ascending sort
    # puts the best matches first, with deterministic tie-breaks after it.
    ranked: list[tuple[int, int, int, str]] = []
    for doc_idx, doc in enumerate(corpus.documents):
        text = doc.raw.decode("utf-8", errors="replace")
        for line_idx, line in enumerate(text.split("\n")):
            stripped = line.strip()
            if not stripped:
                continue
            low = stripped.lower()
            score = sum(1 for t in terms if t in low)
            if score:
                ranked.append((-score, doc_idx, line_idx, stripped))
    if not ranked:
        return ""
    ranked.sort(key=lambda r: (r[0], r[1], r[2]))
    chosen = ranked[:n]
    # Re-order the chosen lines back into (doc, line) order so the context reads
    # like the source, not like a relevance ranking.
    chosen.sort(key=lambda r: (r[1], r[2]))
    return truncate_to_budget("\n".join(r[3] for r in chosen), budget)


def _grep_arm(
    reader: Reader, corpus: Corpus, questions: Sequence, budget: int, n: int
) -> dict:
    """The grep baseline arm: answer each question from its own top-N grep
    context, scored on the same ruler as every other arm.

    The denominator is the MEAN per-question context. grep pays its context cost
    once per question (it retrieves per question) where a compiled bundle pays it
    once for all of them; reporting the mean keeps "accuracy per 1k context
    tokens" meaning the same thing -- tokens the reader consumed to earn that
    accuracy -- for an arm whose context is not shared. citation_integrity is
    None (n/a): a retrieval baseline carries no receipts, and a 0.0 there would
    read as "every receipt failed" rather than "there were none" (bench/leaderboard.md).
    """
    contexts = {q.qid: _grep_context(corpus, q.text, budget, n) for q in questions}
    preds = {q.qid: reader.answer(contexts[q.qid], q.text) for q in questions}
    accuracy, scores = grade_all(preds, questions)
    per_q_tokens = [count_tokens(contexts[q.qid]) for q in questions]
    mean_tokens = round(statistics.fmean(per_q_tokens)) if per_q_tokens else 0
    empties = sum(1 for t in per_q_tokens if t == 0)
    fidelity = accuracy / (mean_tokens / 1000) if mean_tokens else 0.0
    return {
        "arm": "grep",
        "accuracy": accuracy,
        "context_tokens": mean_tokens,
        "fidelity": fidelity,
        "citation_integrity": None,
        "top_n": n,
        "empty_contexts": empties,
        "scores": scores,
    }


# --------------------------------------------------------------------------
# gen
# --------------------------------------------------------------------------


def cmd_gen(args: argparse.Namespace) -> int:
    corpus = build_corpus(
        args.seed, bench_version=args.bench_version, n_docs=args.docs, difficulty=args.difficulty
    )
    write_corpus(corpus, args.out)
    print(
        f"corpus: {len(corpus.documents)} documents, {corpus.total_bytes()} bytes, "
        f"{len(corpus.facts)} planted facts, {len(corpus.questions)} questions"
    )
    mix = question_mix(corpus.questions)
    print("question mix: " + ", ".join(f"{k}={n}" for k, n in mix.items()))
    violations = check_question_mix(corpus.questions)
    for v in violations:
        # A warning here, a hard failure at the corpus merge gate
        # (docs/METRIC-DESIGN.md): a weak mix silently rewards flashcard decks,
        # so it must at least be impossible not to see.
        print(f"  MIX WARNING: {v}")
    print(f"wrote {args.out}/documents/ and {args.out}/answer_key.json")
    print("the answer key is the harness's. It is never published (SPEC.md §4).")
    if violations and args.strict_mix:
        return 1
    return 0


# --------------------------------------------------------------------------
# compile -- THE PRODUCT
# --------------------------------------------------------------------------


def cmd_compile(args: argparse.Namespace) -> int:
    corpus = read_corpus(args.corpus)
    cfg = CompileConfig(
        model=args.model,
        chunk_tokens=args.chunk_tokens,
        target_pages=args.target_pages,
        host=args.host,
        timeout_s=args.timeout,
        compress_to=args.compress_to if args.compress_to > 0 else None,
        requote_attempts=args.requote_attempts,
    )
    out = Path(args.out)
    bundle = compile_verified(corpus, cfg, out)
    report = json.loads((out / "compile_report.json").read_text(encoding="utf-8"))

    print(f"chunks:   {report['chunks']}  extracted {report['extracted_chunks']}  "
          f"failed {len(report['chunk_failures'])}")
    print(f"claims:   {report['proposed_claims']} proposed -> {report['claims']} published  "
          f"(exact {report['located_exact']}, whitespace-repaired {report['located_tokens']}, "
          f"requoted {report['located_after_requote']})")
    print(f"discards: {report['discarded_unlocatable']} -- a claim that cannot quote its "
          "source is never published (docs/DESIGN.md)")
    if report["trimmed_for_budget"]:
        print(f"trimmed:  {report['trimmed_for_budget']} claims dropped (longest first) to fit "
              f"the size target -- measured with the scorer's own ruler")
    detail = report["detail"]
    if detail.get("corpus_bytes"):
        ratio = detail["reader_visible_bytes"] / detail["corpus_bytes"]
        print(f"content:  {detail['reader_visible_bytes']} reader-visible bytes / "
              f"{detail['corpus_bytes']} corpus = {ratio:.2f} (SPEC floor rejects >= {FLOOR})")
    print(f"bundle:   {bundle}  ({report['pages']} pages, {report['receipts']} receipts)")

    if report["claims"] == 0:
        print("the bundle is EMPTY: nothing the model proposed could be pinned to source "
              "bytes. There is nothing to score. Check the compiler model.")
        return 1
    # compile_verified already re-read the written bundle and verified every
    # receipt, refusing to ship otherwise -- so this is a statement, not a hope.
    print(f"citation_integrity: {report['citation_integrity']} -- every published claim "
          "carries a receipt that verifies byte-for-byte.")
    return 0


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------


def cmd_verify(args: argparse.Namespace) -> int:
    corpus = read_corpus(args.corpus)
    pages = read_pages(args.bundle)
    claims = [c for p in pages for c in p.claims]
    kept, report = verify_bundle(claims, corpus.source_map())

    print(f"claims:   {report.total_claims}  kept {report.kept_claims}  "
          f"stripped {len(report.stripped_claim_ids)}")
    print(f"receipts: {report.total_receipts}  verified {report.verified_receipts}")
    for failure in report.failures[:20]:
        print(f"  FAIL {failure}")
    if len(report.failures) > 20:
        print(f"  ... and {len(report.failures) - 20} more")

    if report.total_receipts == 0:
        # Not a zero -- an n/a. A compiler that emits no receipts at all is
        # reported as such rather than as a 0.0 that looks rigged
        # (bench/leaderboard.md). It still cannot merge.
        print("citation_integrity: n/a -- this bundle contains NO receipts.")
        print("Nothing here is checkable. Under SPEC.md §3 step 1 every claim is stripped.")
        return 1

    print(f"citation_integrity: {report.citation_integrity}")
    if report.citation_integrity < 1.0:
        print("citation_integrity must be 1.0 to merge (SPEC.md §3). It is not.")
        return 1
    print("every receipt verifies: the quote is at that offset in that source.")
    print("NOTE: this does NOT prove the quote supports the claim. Nothing does, "
          "mechanically. SPEC.md §6.")
    return 0


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------


def cmd_score(args: argparse.Namespace) -> int:
    corpus = read_corpus(args.corpus)
    reader = _reader(args, args.budget)
    result = score_bundle(
        args.bundle,
        corpus,
        seed=args.seed,
        budget=args.budget,
        reader=reader,
        floor=args.floor,
        strip=not args.no_strip,
    )
    print_result(result)
    if args.results_dir:
        dest = write_result(result, args.results_dir, args.entrant)
        print(f"appended {dest}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------
# experiment -- THE WEEK-1 FALSIFICATION TEST
# --------------------------------------------------------------------------


def derive_seeds(base: str, n: int) -> list[str]:
    """N seeds from one, deterministically. The first IS the base seed, so
    `--seed X --seeds 1` and `--seed X` measure the same corpus."""
    seeds = [str(base)]
    for i in range(1, n):
        seeds.append(hashlib.sha256(f"{base}|seed|{i}".encode("utf-8")).hexdigest()[:16])
    return seeds


def parse_seeds(seed: str, seeds_arg: str) -> list[str]:
    """--seeds takes EITHER a count (3) OR an explicit comma-separated list
    (deadbeef,cafebabe,f1de1157). Both callers exist: the task spec passes a
    count, the Makefile passes a list. Supporting one would have silently broken
    the other."""
    if "," in seeds_arg:
        return [s.strip() for s in seeds_arg.split(",") if s.strip()]
    if seeds_arg.isdigit():
        return derive_seeds(seed, int(seeds_arg))
    return [seeds_arg.strip()]


def _run_seed(args: argparse.Namespace, seed: str, out: Path) -> dict:
    """One seed: control arm, treatment arm, loss."""
    corpus = build_corpus(
        seed, bench_version=args.bench_version, n_docs=args.docs, difficulty=args.difficulty
    )
    questions = list(corpus.questions)
    reader = _reader(args, args.budget)

    # -- CONTROL: the frozen reader over the RAW CORPUS ------------------------
    raw_full = "\n\n".join(d.raw.decode("utf-8") for d in corpus.documents)
    raw_context = _raw_context(corpus, args.budget)
    raw_tokens = count_tokens(raw_context)
    full_tokens = count_tokens(raw_full)
    if full_tokens > args.budget:
        # A truncated control arm cannot answer questions about the tail of the
        # corpus, those questions get DROPPED as unanswerable, and the drop is then
        # blamed on the generator. The loss number survives, but it is computed on a
        # biased subset -- so say it out loud rather than let it happen quietly.
        print(
            f"  WARNING: the raw corpus is {full_tokens} tokens and the budget is "
            f"{args.budget}. The control arm sees a TRUNCATED corpus, and every fact "
            "past the cut will be dropped as 'unanswerable' when it is really just "
            f"unseen. Raise --budget above {full_tokens}."
        )
    raw_preds = answer_questions(reader, raw_context, questions)
    raw_all_accuracy, raw_scores = grade_all(raw_preds, questions)

    # *** THE DROP. WEEK-1.md: "if the control arm can't answer it from the raw
    # source, the question is bad and must be dropped -- that failure belongs to
    # the generator, not to the compiler." Without this we measure our own
    # generator's bugs and call it compilation loss. ***
    answerable = [q for q in questions if raw_scores[q.qid] > 0.0]
    dropped = [q.qid for q in questions if raw_scores[q.qid] <= 0.0]
    control_rate = len(answerable) / len(questions) if questions else 0.0

    if not answerable:
        raise SystemExit(
            f"seed {seed}: the control arm could answer NOTHING from the raw corpus. "
            "There is no question left to measure the compiler against. This is a "
            "generator or reader failure, not a result -- do not report it as one."
        )

    # Both arms are scored on the SAME surviving question set.
    scored = Corpus(
        seed=corpus.seed,
        bench_version=corpus.bench_version,
        documents=corpus.documents,
        facts=corpus.facts,
        questions=tuple(answerable),
    )
    accuracy_raw = sum(raw_scores[q.qid] for q in answerable) / len(answerable)

    # -- TREATMENT: naive compiler -> bundle -> the same frozen reader ----------
    seed_dir = out / f"seed-{seed}"
    write_corpus(corpus, seed_dir / "corpus")
    cfg = NaiveConfig(
        model=args.compiler_model,
        host=args.host,
        timeout_s=args.compiler_timeout,
        compress_to=args.compress_to,
    )
    bundle_path = compile_corpus(corpus, cfg, seed_dir, client=ollama_client(cfg))

    # Refuse to score a crash. An empty or transport-dominated compile is an ops
    # failure, not compilation loss; scoring it fakes a ~100% loss (WEEK-1.md).
    health = _check_compile_health(seed_dir, seed)
    if health["n_infra_failures"]:
        print(
            f"  note: {health['n_infra_failures']} chunk(s) lost to transport/timeout "
            f"(ops, not compilation); below the {_INFRA_ABORT_RATE:.0%} abort line, so "
            "included -- but the loss number carries that small bias."
        )

    # strip=False, deliberately. The naive compiler emits NO receipts, so under
    # SPEC.md §3 step 1 the whole bundle strips to empty and the loss reads a
    # meaningless 100%. We are measuring WiCER's blind-compilation loss, which is
    # what the tools everyone actually ships would score. citation_integrity is
    # 0.0 for this compiler by construction, and that is the correct number for it.
    result = score_bundle(
        bundle_path,
        scored,
        seed=seed,
        budget=args.budget,
        reader=reader,
        floor=args.floor,
        strip=False,
    )
    print_result(result)

    if result.rejected:
        # A floor rejection scores accuracy 0.0, which would enter the table as a
        # 100% loss. That is not a measurement of the compiler, it is a measurement
        # of our own gate, and reporting it would be the exact failure WEEK-1.md
        # warns about ("otherwise you're measuring your generator's bugs and calling
        # it compilation loss"). Die instead.
        raise SystemExit(
            f"seed {seed}: the treatment bundle was REJECTED ({result.rejected}) at "
            f"content compression {result.content_compression:.2f} >= floor {args.floor}. "
            "The reader never ran, so its accuracy is 0.0 by construction and the loss "
            "would read 100%.\n"
            "That number would be an artifact of the gate, not a result. Raise --floor "
            "(the floor is an anti-cheat for the leaderboard, not part of the falsification "
            "test) or shrink the bundle. Do not report this run."
        )
    if result.content_compression >= FLOOR:
        # Visible, not hidden: this bundle measures a real fact-loss number AND
        # would not merge on the leaderboard at the SPEC floor (which gates the
        # reader-visible view -- SPEC.md §3 step 2).
        print(
            f"  note: content compression {result.content_compression:.2f} >= the SPEC "
            f"floor of {FLOOR}. This bundle is measurable but would be REJECTED as a "
            "leaderboard entry."
        )

    accuracy_bundle = result.accuracy
    loss = accuracy_raw - accuracy_bundle

    return {
        "seed": seed,
        "accuracy_raw": accuracy_raw,
        "accuracy_bundle": accuracy_bundle,
        "loss": loss,
        # Both arms, per question, on the kept set only -- the facet must cover
        # exactly the questions the loss is computed on. This is what lets
        # `fidelis gstudy` split residual variance into question-sampling noise
        # vs everything else, so record it even though this summary never uses it.
        "item_scores": {
            q.qid: {"raw": raw_scores[q.qid], "bundle": result.detail["scores"][q.qid]}
            for q in answerable
        },
        "questions_total": len(questions),
        "questions_kept": len(answerable),
        "questions_dropped": len(dropped),
        "dropped_qids": dropped,
        "control_answer_rate": control_rate,
        "control_accuracy_all_questions": raw_all_accuracy,
        "raw_context_tokens": raw_tokens,
        "bundle_context_tokens": result.context_tokens,
        "coverage": result.coverage,
        "compression": result.compression,
        "content_compression": result.content_compression,
        "citation_integrity": result.citation_integrity,
        "rejected": result.rejected,
        "bundle": str(bundle_path),
    }


def _verdict(mean_loss: float) -> tuple[str, list[str]]:
    """docs/WEEK-1.md, the decision gate. Unsoftened, by design: this harness is
    allowed to kill the project, and a gate that cannot is decoration."""
    if mean_loss >= THESIS_HOLDS:
        return "THESIS_HOLDS", [
            "THESIS HOLDS. Blind compilation really does destroy knowledge.",
            "",
            f"Measured loss {mean_loss:.1%} >= 30%. Proceed to Week 2.",
            "Publish the reproduction: it is the foundation of the entire pitch.",
            "Quote OUR number, not WiCER's. Never quote a number you did not reproduce.",
        ]
    if mean_loss >= THESIS_DEAD:
        return "THESIS_WEAKER", [
            "REAL, BUT SMALLER THAN WiCER CLAIMS.",
            "",
            f"Measured loss {mean_loss:.1%} is in the 10-30% band. Proceed --",
            "and REWRITE EVERY CLAIM IN THE REPO TO THIS NUMBER.",
            "WiCER's 53-60% is not ours and must not be quoted as if it were.",
        ]
    return "THESIS_DEAD", [
        "*** THESIS IS DEAD. STOP. ***",
        "",
        f"Measured loss {mean_loss:.1%} <= 10%. Blind compilation works fine.",
        "Nobody needs a fidelity gate. DO NOT BUILD THE COMPILER.",
        "",
        "Write up the negative result -- a credible refutation of a cited paper is",
        "genuinely valuable -- and pick a different project.",
        "",
        "Do not rationalise past this gate. The temptation is to say 'the corpus was",
        "too easy' or 'a harder fault class would show it'. Maybe. Sweep --difficulty",
        "hard and find out. If loss stays low across the sweep, that is a real answer",
        "and the answer is no.",
    ]


def cmd_experiment(args: argparse.Namespace) -> int:
    seeds = parse_seeds(args.seed, args.seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("WEEK-1 FALSIFICATION TEST")
    print(f"  reader   {args.reader_model} (frozen, T=0, local)")
    print(f"  compiler {args.compiler_model} (naive: chunk -> LLM -> pages, NO receipts)")
    print(f"  corpus   {args.docs} docs, difficulty={args.difficulty}, budget={args.budget}")
    print(f"  seeds    {', '.join(seeds)}")
    if len(seeds) < 3:
        # WEEK-1.md: "Repeat across >=3 seeds. One seed is an anecdote."
        print("  WARNING: fewer than 3 seeds. One seed is an anecdote, not a result.")
    print()

    rows = [_run_seed(args, seed, out) for seed in seeds]

    losses = [r["loss"] for r in rows]
    mean_loss = statistics.fmean(losses)
    # Population variance: these seeds are the whole experiment, not a sample of it.
    variance = statistics.pvariance(losses) if len(losses) > 1 else 0.0
    stdev = variance**0.5
    control_rate = statistics.fmean([r["control_answer_rate"] for r in rows])

    print()
    print("  seed              acc_raw   acc_bundle      loss   dropped")
    for r in rows:
        print(
            f"  {r['seed']:<16} {r['accuracy_raw']:>7.3f} {r['accuracy_bundle']:>12.3f} "
            f"{r['loss']:>9.3f} {r['questions_dropped']:>9d}/{r['questions_total']}"
        )
    print()
    print("  loss = accuracy(raw corpus) - accuracy(compiled bundle)")
    print(f"  MEAN LOSS {mean_loss:.4f}   VARIANCE {variance:.6f}   STDEV {stdev:.4f}   "
          f"n={len(rows)} seeds")
    print()
    print(f"  control arm answered {control_rate:.1%} of its own questions from the raw corpus")
    if control_rate < CONTROL_ARM_MIN:
        # Not a footnote. If the control arm is weak, the questions it DID answer
        # are a biased subset and the loss number inherits that bias.
        print(f"  WARNING: below the {CONTROL_ARM_MIN:.0%} floor in WEEK-1.md's definition of done.")
        print("  The generator or the reader is the suspect, not the compiler.")
        print("  Fix that before believing the loss number above.")

    verdict, lines = _verdict(mean_loss)
    print()
    print("=" * 72)
    for line in lines:
        print(line)
    print("=" * 72)
    print()

    payload = {
        "bench_version": args.bench_version,
        "budget": args.budget,
        "compiler_model": args.compiler_model,
        "compress_to": args.compress_to,
        "control_answer_rate": control_rate,
        "difficulty": args.difficulty,
        "docs": args.docs,
        "mean_loss": mean_loss,
        "n_seeds": len(rows),
        "reader_model": args.reader_model,
        "seeds": seeds,
        "stdev": stdev,
        "variance": variance,
        "verdict": verdict,
        "rows": rows,
    }
    line = canonical_json(payload)
    (out / "experiment.json").write_bytes((line + "\n").encode("utf-8"))
    print(f"EXPERIMENT_JSON {line}")
    return 0


# --------------------------------------------------------------------------
# headtohead -- THE KILL-CRITERION: beat grep on accuracy-per-token or die
# --------------------------------------------------------------------------


def _select_kinds(questions: Sequence, spec: str) -> list:
    """Filter questions to a comma-separated set of kinds (e.g. "multihop,aliasing").

    Empty spec means every kind (the default). This is how the head-to-head is
    pointed at the question classes line-grep structurally cannot answer --
    multihop (the answer spans lines), aliasing (the query terms never match the
    source surface form), contradiction/supersession (which of two conflicting
    lines is current). That is the regime where a compiler that resolves and
    merges is supposed to beat retrieval, as opposed to raw corpus size, which
    does not disadvantage per-question grep at all (its context is a fixed few
    lines however large the corpus grows).
    """
    if not spec.strip():
        return list(questions)
    want = {k.strip() for k in spec.split(",") if k.strip()}
    return [q for q in questions if q.kind in want]


def cmd_headtohead(args: argparse.Namespace) -> int:
    """ROADMAP.md's Week-4 kill-criterion, wired: does a compiled bundle beat plain
    grep on accuracy per token?

    Three arms, one frozen reader, one corpus, ONE question set: the whole-file
    control, the grep baseline, and (with --bundle) the compiled bundle. Every
    arm is scored only on the questions the control arm can answer from the raw
    corpus, so a badly-generated question cannot be charged to any arm -- the same
    drop the Week-1 experiment makes. The verdict compares
    fidelity = accuracy / (context_tokens / 1000).

    This wires ROADMAP.md's Week-4 kill-criterion: the compiled bundle must beat
    grep on accuracy per token -- especially once the corpus grows past the
    context budget, the one regime where a compiler is supposed to earn its keep
    and grep starts to lose; if it cannot, the compiler thesis is wrong. One
    budget is not the sweep -- the honest test drives --budget down (or --docs up)
    until the corpus no longer fits.
    """
    corpus = build_corpus(
        args.seed, bench_version=args.bench_version, n_docs=args.docs, difficulty=args.difficulty
    )
    questions = _select_kinds(corpus.questions, args.kinds)
    if not questions:
        raise SystemExit(
            f"--kinds {args.kinds!r} selected no questions; kinds present in this "
            f"corpus: {sorted({q.kind for q in corpus.questions})}."
        )
    reader = _reader(args, args.budget)

    # -- CONTROL: whole-file. Its answerable set is the shared ruler for every arm.
    raw_context = _raw_context(corpus, args.budget)
    raw_full = "\n\n".join(d.raw.decode("utf-8") for d in corpus.documents)
    if count_tokens(raw_full) > args.budget:
        # Same failure the experiment guards: a truncated control arm blames unseen
        # tail facts on every arm as "unanswerable". Say it, do not hide it.
        print(
            f"  WARNING: the raw corpus is {count_tokens(raw_full)} tokens and the budget is "
            f"{args.budget}. The control arm sees a TRUNCATED corpus, and facts past the cut "
            f"are dropped as 'unanswerable' when they are just unseen. Raise --budget above "
            f"{count_tokens(raw_full)} for a clean control -- OR keep it low on purpose, since "
            "the whole point is the regime where the corpus does not fit.",
            file=sys.stderr,
        )
    raw_preds = answer_questions(reader, raw_context, questions)
    _raw_all, raw_scores = grade_all(raw_preds, questions)
    answerable = [q for q in questions if raw_scores[q.qid] > 0.0]
    dropped = [q.qid for q in questions if raw_scores[q.qid] <= 0.0]
    if not answerable:
        raise SystemExit(
            f"seed {args.seed}: the control arm answered NOTHING from the raw corpus. There "
            "is no question left to compare arms on -- a generator or reader failure, not a "
            "result. Do not report it as one."
        )
    raw_tokens = count_tokens(raw_context)
    accuracy_raw = sum(raw_scores[q.qid] for q in answerable) / len(answerable)
    arms: list[dict] = [{
        "arm": "whole_file",
        "accuracy": accuracy_raw,
        "context_tokens": raw_tokens,
        "fidelity": accuracy_raw / (raw_tokens / 1000) if raw_tokens else 0.0,
        "citation_integrity": None,
    }]

    # -- GREP: top-N line retrieval per question, on the same answerable set.
    grep = _grep_arm(reader, corpus, answerable, args.budget, args.top_n)
    grep.pop("scores", None)
    arms.append(grep)

    # -- BUNDLE (optional): the product, on the same answerable set.
    bundle = None
    if args.bundle:
        scored = Corpus(
            seed=corpus.seed, bench_version=corpus.bench_version,
            documents=corpus.documents, facts=corpus.facts, questions=tuple(answerable),
        )
        result = score_bundle(
            args.bundle, scored, seed=args.seed, budget=args.budget,
            reader=reader, floor=args.floor, strip=not args.no_strip,
        )
        if result.rejected:
            print(
                f"  note: the bundle was REJECTED ({result.rejected}); its accuracy is 0.0 by "
                "construction, so the fidelity below is a floor artifact, not a measurement. "
                "Raise --floor (a diagnostic, not the leaderboard gate) to measure it anyway.",
                file=sys.stderr,
            )
        bundle = {
            "arm": "compiled_bundle",
            "accuracy": result.accuracy,
            "context_tokens": result.context_tokens,
            "fidelity": result.fidelity,
            "citation_integrity": result.citation_integrity,
            "rejected": result.rejected,
        }
        arms.append(bundle)

    print()
    print("  arm               accuracy   ctx_tokens   fidelity   cite")
    for a in arms:
        cite = "n/a" if a.get("citation_integrity") is None else f"{a['citation_integrity']:.2f}"
        print(
            f"  {a['arm']:<16} {a['accuracy']:>8.3f} {a['context_tokens']:>12d} "
            f"{a['fidelity']:>10.3f}   {cite}"
        )
    print()
    print(
        "  fidelity = accuracy / (context_tokens / 1000). grep's ctx_tokens is the MEAN "
        "per-question retrieval context; whole_file and the bundle share one context."
    )
    print(
        f"  scored on {len(answerable)}/{len(questions)} questions the control arm could "
        f"answer from the raw corpus ({len(dropped)} dropped as generator/reader failures)."
    )

    verdict = None
    if bundle is not None:
        beats = bundle["fidelity"] > grep["fidelity"]
        verdict = "BUNDLE_BEATS_GREP" if beats else "GREP_WINS"
        print()
        if beats:
            print(
                f"  BUNDLE_BEATS_GREP: compiled fidelity {bundle['fidelity']:.3f} > grep "
                f"{grep['fidelity']:.3f} at budget {args.budget}. The compiler earns its place "
                "here -- now push the corpus past the budget and confirm it still does."
            )
        else:
            print(
                f"  GREP_WINS: grep fidelity {grep['fidelity']:.3f} >= compiled "
                f"{bundle['fidelity']:.3f} at budget {args.budget}. ROADMAP.md's kill-criterion: "
                "if this holds as the corpus grows past the budget, the compiler thesis is "
                "wrong. Sweep --budget down / --docs up before concluding either way."
            )

    payload = {
        "arms": arms,
        "bench_version": args.bench_version,
        "budget": args.budget,
        "difficulty": args.difficulty,
        "docs": args.docs,
        "dropped_qids": dropped,
        "kinds": args.kinds or None,
        "questions_dropped": len(dropped),
        "questions_kept": len(answerable),
        "questions_total": len(questions),
        "reader_model": args.reader_model,
        "seed": args.seed,
        "top_n": args.top_n,
        "verdict": verdict,
    }
    line = canonical_json(payload)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"headtohead-{args.seed}.json").write_bytes((line + "\n").encode("utf-8"))
    print()
    print(f"HEADTOHEAD_JSON {line}")
    return 0


def _containment(corpus: Corpus, questions: Sequence, budget: int, n: int) -> dict:
    """Per-kind gold-containment of the grep arm's context: for each question,
    is some normalised gold alternative a substring of the normalised top-N
    grep context?

    Pure string math on both sides (the grader's own `normalise`), no reader,
    no LLM -- so it separates RETRIEVAL failure from READER failure, which the
    graded arms cannot do on their own. Containment is an upper bound on
    extractive answering from that context, not an accuracy prediction (the
    grader gives partial credit and the reader can compose); its value is the
    per-kind zeros -- a kind whose gold is never IN the grep context is a class
    retrieval structurally cannot surface, i.e. the ground a compiler has to win.
    """
    per_kind: dict[str, dict[str, float]] = {}
    misses: list[str] = []
    for q in questions:
        ctx = normalise(_grep_context(corpus, q.text, budget, n))
        found = any(normalise(g) in ctx for g in q.gold)
        row = per_kind.setdefault(q.kind, {"contained": 0, "total": 0})
        row["contained"] += int(found)
        row["total"] += 1
        if not found:
            misses.append(q.qid)
    for row in per_kind.values():
        row["rate"] = row["contained"] / row["total"]
    contained = sum(r["contained"] for r in per_kind.values())
    total = sum(r["total"] for r in per_kind.values())
    return {
        "overall": {"contained": contained, "total": total, "rate": contained / total},
        "per_kind": per_kind,
        "misses": misses,
    }


def cmd_containment(args: argparse.Namespace) -> int:
    """The mechanical probe UNDER the head-to-head: run it at any corpus scale
    in seconds to see what the grep baseline can even surface, before spending
    reader-hours on the graded comparison.

    This is how the docs-axis was shown to be retrieval-neutral (containment
    invariant from hard/20 to hard/60 while raw tokens grow 1.9x): distractor
    mass that never collides with query terms costs grep nothing, so "grow the
    corpus past the budget" squeezes the whole-file arm and the bundle's
    ratio-pinned size, but not per-question grep.
    """
    corpus = build_corpus(
        args.seed, bench_version=args.bench_version, n_docs=args.docs, difficulty=args.difficulty
    )
    questions = _select_kinds(corpus.questions, args.kinds)
    if not questions:
        raise SystemExit(
            f"--kinds {args.kinds!r} selected no questions; kinds present in this "
            f"corpus: {sorted({q.kind for q in corpus.questions})}."
        )
    probe = _containment(corpus, questions, args.budget, args.top_n)

    print()
    print("  kind             contained/total   rate")
    order = list(dict.fromkeys(q.kind for q in questions))
    for kind in order:
        row = probe["per_kind"][kind]
        print(f"  {kind:<16} {row['contained']:>9d}/{row['total']:<7d} {row['rate']:>6.2f}")
    o = probe["overall"]
    print(f"  {'ALL':<16} {o['contained']:>9d}/{o['total']:<7d} {o['rate']:>6.2f}")
    print()
    print(
        "  containment = the normalised gold appears verbatim in the top-"
        f"{args.top_n} grep context. An upper bound on extractive answering, not an "
        "accuracy prediction; the per-kind ZEROS are the signal."
    )

    payload = {
        "bench_version": args.bench_version,
        "budget": args.budget,
        "difficulty": args.difficulty,
        "docs": args.docs,
        "kinds": args.kinds or None,
        "misses": probe["misses"],
        "overall": probe["overall"],
        "per_kind": probe["per_kind"],
        "seed": args.seed,
        "top_n": args.top_n,
    }
    line = canonical_json(payload)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"containment-{args.seed}.json").write_bytes((line + "\n").encode("utf-8"))
    print()
    print(f"CONTAINMENT_JSON {line}")
    return 0


# --------------------------------------------------------------------------
# commit / reveal -- SPEC.md §4, DittoBench's mechanism (credited, not claimed)
# --------------------------------------------------------------------------


def cmd_commit(args: argparse.Namespace) -> int:
    from spec.commit import CommitError, bundle_commitment

    try:
        commitment = bundle_commitment(args.bundle)
    except CommitError as e:
        print(f"commit: {e}", file=sys.stderr)
        return 2
    print(f"COMMIT_JSON {canonical_json({'bundle': str(args.bundle), 'commitment': commitment})}")
    print(
        "  publish this commitment BEFORE the beacon block exists. The seed is\n"
        "  derived from (commitment, beacon), so a bundle edited after the beacon\n"
        "  cannot match, and a seed known before the beacon cannot exist.",
        file=sys.stderr,
    )
    return 0


def cmd_reveal(args: argparse.Namespace) -> int:
    from spec.commit import CommitError, bundle_commitment, derive_seed

    try:
        actual = bundle_commitment(args.bundle)
        seed = derive_seed(args.commitment, args.beacon)
    except CommitError as e:
        print(f"reveal: {e}", file=sys.stderr)
        return 2
    if actual != args.commitment.strip().lower().removeprefix("0x"):
        # No REVEAL_JSON here: a failed reveal must not hand tooling a seed to
        # score with. The bundle on disk is not the bundle that was committed.
        print(
            f"reveal: REFUSED. The bundle hashes to {actual}, the commitment "
            f"says {args.commitment}. This is not the committed bundle -- it was "
            "edited after the commit, or it is the wrong directory.",
            file=sys.stderr,
        )
        return 1
    payload = {
        "beacon": args.beacon.strip().lower().removeprefix("0x"),
        "bundle": str(args.bundle),
        "commitment": actual,
        "seed": seed,
    }
    print(f"REVEAL_JSON {canonical_json(payload)}")
    print(
        f"  the committed bundle verifies. Score it against seed {seed}:\n"
        f"  fidelis gen --seed {seed} && fidelis score --seed {seed} ...",
        file=sys.stderr,
    )
    return 0


# --------------------------------------------------------------------------
# Week 2 -- grader hygiene
# --------------------------------------------------------------------------


def cmd_graderaudit(args: argparse.Namespace) -> int:
    from score.graderaudit import audit

    report = audit()
    line = canonical_json(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((line + "\n").encode("utf-8"))
    print(f"GRADERAUDIT_JSON {line}")
    # Human-readable tail on stderr so the stdout line stays machine-clean.
    print(
        f"  false-negative rate {report['false_negative_rate']:.1%}"
        f"  (soft {report['soft_negative_rate']:.1%}),"
        f"  false-positive rate {report['false_positive_rate']:.1%},"
        f"  over {report['n_cases']} cases.",
        file=sys.stderr,
    )
    print("  per-category and the offending answers are in the JSON.", file=sys.stderr)
    return 0


def cmd_ablationguard(args: argparse.Namespace) -> int:
    """docs/METRIC-DESIGN.md, the structure-ablation guard.

    Scores a structured bundle against its own mechanically-shredded twin. If
    the shredded twin scores as well or better on fidelity, the QUESTION SET is
    the defect -- it does not reward structure, so the board cannot distinguish
    a compiler from a shredder. Exit 1 means "fix the corpus, not the bundle",
    and the board must not go live over it.
    """
    corpus = read_corpus(args.corpus)
    pages = read_pages(args.bundle)
    ablated = ablate_pages(pages, seed=args.seed)
    if not ablated:
        print(
            "ablationguard: the bundle contains no receipted claims, so its "
            "ablation is empty and the comparison is meaningless. Nothing was "
            "measured.",
            file=sys.stderr,
        )
        return 2

    # The twin must be scored from a directory this run wrote in full. A dirty
    # --out folds pre-existing files into the twin's context and byte count
    # (score reads EVERY file under a bundle), and an --out inside --bundle (or
    # vice versa) corrupts the structured arm before it is scored. Refuse both:
    # a guard whose verdict depends on filesystem state is not a guard.
    bundle_dir = Path(args.bundle).resolve()
    ablated_dir = Path(args.out).resolve()
    if (
        bundle_dir == ablated_dir
        or ablated_dir.is_relative_to(bundle_dir)
        or bundle_dir.is_relative_to(ablated_dir)
    ):
        print(
            f"ablationguard: --out {args.out} overlaps --bundle {args.bundle}; "
            "writing the twin there would corrupt the structured arm. Nothing "
            "was measured.",
            file=sys.stderr,
        )
        return 2
    if ablated_dir.exists() and any(ablated_dir.iterdir()):
        print(
            f"ablationguard: --out {args.out} exists and is not empty; the twin "
            "would be scored together with files this run did not write. "
            "Refusing (deleting a user-supplied path is worse). Nothing was "
            "measured.",
            file=sys.stderr,
        )
        return 2
    write_bundle(ablated_dir, ablated, title="ablated")

    reader = _reader(args, args.budget)
    structured = score_bundle(
        args.bundle, corpus, seed=args.seed, budget=args.budget,
        reader=reader, floor=args.floor,
    )
    stripped = score_bundle(
        ablated_dir, corpus, seed=args.seed, budget=args.budget,
        reader=reader, floor=args.floor,
    )
    if structured.rejected or stripped.rejected:
        # A floor rejection zeroes accuracy by construction; comparing it would
        # measure the gate, not the question set (same refusal as cmd_experiment).
        print(
            f"ablationguard: a bundle was rejected before the reader ran "
            f"(structured={structured.rejected}, ablated={stripped.rejected}). "
            "That is a floor result, not a question-set result. Do not report it.",
            file=sys.stderr,
        )
        return 2

    if structured.accuracy == 0.0 and stripped.accuracy == 0.0:
        # Nothing about the QUESTION SET was measured: a reader that answers
        # zero questions either way is a reader/bundle/corpus pairing failure,
        # and calling it QUESTION_SET_TOO_EASY would send someone to fix the
        # wrong thing. Same refusal as the empty-ablation and floor cases.
        print(
            "ablationguard: neither arm answered a single question (both "
            "accuracies 0.0). That measures the reader or the bundle/corpus "
            "pairing, not the question set. Nothing was measured.",
            file=sys.stderr,
        )
        return 2

    ok = structured.fidelity > stripped.fidelity
    payload = {
        "ablated": {"fidelity": stripped.fidelity, "accuracy": stripped.accuracy,
                    "context_tokens": stripped.context_tokens},
        "structured": {"fidelity": structured.fidelity, "accuracy": structured.accuracy,
                       "context_tokens": structured.context_tokens},
        "bench_version": corpus.bench_version,
        "budget": args.budget,
        "seed": args.seed,
        "verdict": "STRUCTURE_PAYS" if ok else "QUESTION_SET_TOO_EASY",
    }
    print(f"ABLATIONGUARD_JSON {canonical_json(payload)}")
    if ok:
        print(
            f"  structure pays: structured fidelity {structured.fidelity:.3f} > "
            f"ablated {stripped.fidelity:.3f}. The question set discriminates.",
            file=sys.stderr,
        )
        return 0
    print(
        f"  QUESTION SET TOO EASY: ablated fidelity {stripped.fidelity:.3f} >= "
        f"structured {structured.fidelity:.3f}. The questions do not reward "
        "structure, so the board cannot distinguish a compiler from a shredder.\n"
        "  This is a benchmark bug, not a compiler result. It blocks the board "
        "(docs/METRIC-DESIGN.md).",
        file=sys.stderr,
    )
    return 1


def cmd_gstudy(args: argparse.Namespace) -> int:
    from score.gstudy import GstudyDesignError, gstudy

    try:
        payloads = [
            json.loads(Path(f).read_text(encoding="utf-8")) for f in args.results
        ]
        report = gstudy(payloads, metric=args.metric)
    except GstudyDesignError as e:
        # No GSTUDY_JSON on an invalid design: a machine line that tooling might
        # ingest must never be emitted for a run that measured nothing.
        print(f"gstudy: {e}", file=sys.stderr)
        return 2

    line = canonical_json(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((line + "\n").encode("utf-8"))
    print(f"GSTUDY_JSON {line}")
    c = report["components"]
    print(
        f"  {report['metric']} variance: system {c['system']:.6f}, seed {c['seed']:.6f}, "
        f"residual {c['residual']:.6f}  ({report['n_systems']} systems x "
        f"{report['n_seeds']} seeds)",
        file=sys.stderr,
    )
    print(
        f"  Erho2 {report['e_rho2']:.4f} (ranking), Phi {report['phi']:.4f} (absolute), "
        f"bar {report['threshold']}; seeds needed for the bar: {report['seeds_needed']}",
        file=sys.stderr,
    )
    print(f"  {report['verdict']}", file=sys.stderr)
    if report["verdict"] != "BOARD_DISCRIMINATES":
        # ROADMAP Week 2: "Fix it or admit it." Exit 1 is the admission, and it
        # is loud enough to fail a CI step that gates the board on it.
        print(
            "  Seed variance swamps system variance: a ranking on this design "
            "would not replicate on new seeds. The board must not go live on it.",
            file=sys.stderr,
        )
        return 1
    return 0


# --------------------------------------------------------------------------
# argv
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fidelis", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def reader_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--reader-model", default=DEFAULT_READER_MODEL)
        p.add_argument("--reader-digest", default="",
                       help="pin the reader by sha256. Required for a published row.")
        p.add_argument("--host", default=DEFAULT_HOST,
                       help="the LOCAL reader. Loopback only; a hosted API is not reproducible.")

    g = sub.add_parser("gen", help="generate a corpus + answer key from a seed")
    g.add_argument("--seed", required=True)
    g.add_argument("--out", default="out/corpus")
    g.add_argument("--docs", type=int, default=20)
    g.add_argument("--difficulty", default="default", choices=sorted(DIFFICULTIES))
    g.add_argument("--bench-version", default=BENCH_VERSION)
    g.add_argument("--strict-mix", action="store_true",
                   help="exit 1 on a question-mix violation. This is the corpus "
                        "merge gate's setting (docs/METRIC-DESIGN.md).")
    g.set_defaults(fn=cmd_gen)

    c = sub.add_parser(
        "compile",
        help="THE PRODUCT: corpus -> cited OKF bundle. Claims that cannot quote "
             "their source are DISCARDED, so the output verifies at 100%% by construction.",
    )
    c.add_argument("--corpus", required=True)
    c.add_argument("--out", default="out/compiled")
    c.add_argument("--model", default=DEFAULT_COMPILER_MODEL)
    c.add_argument("--host", default=DEFAULT_HOST,
                   help="the LOCAL compiler LLM. The compiler is miner-side and MAY call a "
                        "model -- only the scoring path may not.")
    c.add_argument("--timeout", type=int, default=CompileConfig.timeout_s,
                   help="seconds per compiler LLM call")
    c.add_argument("--chunk-tokens", type=int, default=CompileConfig.chunk_tokens)
    c.add_argument("--target-pages", type=int, default=CompileConfig.target_pages)
    c.add_argument("--compress-to", type=float, default=0.20,
                   help="target reader-visible-bytes / corpus-bytes ratio, handed to the "
                        "MODEL as a claim budget. Default 0.20 sits under the SPEC floor "
                        "(0.25) with margin. 0 disables the budget (unmergeable).")
    c.add_argument("--requote-attempts", type=int, default=CompileConfig.requote_attempts,
                   help="how often to ask the model to re-copy an unfindable quote "
                        "before the claim is discarded")
    c.set_defaults(fn=cmd_compile)

    v = sub.add_parser("verify", help="check every receipt in a bundle against the corpus bytes")
    v.add_argument("--bundle", required=True)
    v.add_argument("--corpus", required=True)
    v.set_defaults(fn=cmd_verify)

    s = sub.add_parser("score", help="score a bundle: verify -> floor -> read -> grade")
    s.add_argument("--bundle", required=True)
    s.add_argument("--corpus", required=True)
    s.add_argument("--seed", required=True)
    s.add_argument("--budget", type=int, default=4096)
    s.add_argument("--floor", type=float, default=FLOOR)
    s.add_argument("--no-strip", action="store_true",
                   help="do NOT strip unverified claims. Off-spec; for the Week-1 baseline only.")
    s.add_argument("--entrant", default="fidelis")
    s.add_argument("--results-dir", default="",
                   help="append RESULT_JSON to <dir>/<bench_version>-<seed>-<entrant>.json")
    reader_flags(s)
    s.set_defaults(fn=cmd_score)

    e = sub.add_parser("experiment", help="THE WEEK-1 FALSIFICATION TEST. It may kill the project.")
    e.add_argument("--seed", default="deadbeef")
    e.add_argument("--seeds", default="3",
                   help="a COUNT (3) or an explicit comma-separated list (a,b,c). >=3 or it is an anecdote.")
    e.add_argument("--out", default="out/experiment")
    e.add_argument("--docs", type=int, default=20)
    e.add_argument("--difficulty", default="default", choices=sorted(DIFFICULTIES))
    e.add_argument("--budget", type=int, default=8192,
                   help="big enough that neither arm is truncated: a truncated control arm "
                        "would report the truncation as compilation loss.")
    # NOT the SPEC floor, deliberately, and this is the one place in the repo where
    # that constant is not used. The compression floor is an ANTI-CHEAT for the
    # leaderboard ("do not win by copying the corpus in"). The falsification test
    # asks a different question -- how many facts does blind compilation lose? -- and
    # a bundle rejected by the floor never reaches the reader, so its accuracy is 0.0
    # and the loss reads a fake 100%. Measured on the generated corpus, even a
    # RECEIPTLESS bundle runs at compression 0.36-0.55, i.e. the naive compiler would
    # be rejected by the SPEC floor before it could be measured at all. The run still
    # PRINTS its compression and says whether it would merge; it just does not let
    # the gate fabricate the number the experiment exists to find.
    e.add_argument("--floor", type=float, default=1.0)
    e.add_argument("--compiler-model", default=DEFAULT_COMPILER_MODEL)
    e.add_argument("--compiler-timeout", type=int, default=NaiveConfig.timeout_s,
                   help="seconds per compiler LLM call. On a CPU-only box, long-form "
                        "generation is slow; too low a timeout reads as fake fact loss.")
    e.add_argument("--compress-to", type=float, default=None,
                   help="put the compiler under a bundle/corpus SIZE BUDGET (e.g. 0.25, the "
                        "SPEC floor). Unset, the compiler restates every sentence "
                        "(compression ~1.3x, coverage 1.00) and there is no compilation to "
                        "lose anything -- which is NOT the regime WiCER's claim is about. "
                        "The budget goes to the MODEL; we never truncate its output.")
    e.add_argument("--bench-version", default=BENCH_VERSION)
    reader_flags(e)
    e.set_defaults(fn=cmd_experiment)

    h = sub.add_parser(
        "headtohead",
        help="THE KILL-CRITERION: whole-file vs grep (vs --bundle) on accuracy-per-token",
    )
    h.add_argument("--seed", required=True)
    h.add_argument("--bundle", default="",
                   help="a compiled bundle to include as the third arm; omit to compare "
                        "whole-file vs grep only (the two receiptless baselines)")
    h.add_argument("--budget", type=int, default=4096,
                   help="context budget. Drive this DOWN (or --docs up) until the corpus does "
                        "not fit -- that is the regime the compiler is supposed to win.")
    h.add_argument("--docs", type=int, default=20)
    h.add_argument("--difficulty", default="default", choices=sorted(DIFFICULTIES))
    h.add_argument("--top-n", type=int, default=5,
                   help="grep lines kept per question (the retrieval depth of the baseline)")
    h.add_argument("--kinds", default="",
                   help="comma-separated question kinds to keep (lookup,multihop,aliasing,"
                        "contradiction,supersession); empty = all. Point this at the classes "
                        "grep cannot answer -- multihop,aliasing,contradiction,supersession -- "
                        "for the test corpus size does not run, since per-question grep is "
                        "corpus-size-invariant.")
    h.add_argument("--floor", type=float, default=1.0,
                   help="bundle compression floor; 1.0 disables it. This is a diagnostic, not "
                        "the leaderboard gate, so the floor does not fabricate a 0.0.")
    h.add_argument("--no-strip", action="store_true",
                   help="do NOT strip unverified claims from the bundle arm (off-spec).")
    h.add_argument("--out", default="",
                   help="also write HEADTOHEAD_JSON to <dir>/headtohead-<seed>.json")
    h.add_argument("--bench-version", default=BENCH_VERSION)
    reader_flags(h)
    h.set_defaults(fn=cmd_headtohead)

    cn = sub.add_parser(
        "containment",
        help="mechanical probe under headtohead: is the gold IN the top-N grep "
             "context at all? No LLM; seconds at any scale.",
    )
    cn.add_argument("--seed", required=True)
    cn.add_argument("--budget", type=int, default=4096)
    cn.add_argument("--docs", type=int, default=20)
    cn.add_argument("--difficulty", default="default", choices=sorted(DIFFICULTIES))
    cn.add_argument("--top-n", type=int, default=5,
                    help="grep lines kept per question (match the headtohead arm)")
    cn.add_argument("--kinds", default="",
                    help="comma-separated question kinds to keep; empty = all")
    cn.add_argument("--out", default="",
                    help="also write CONTAINMENT_JSON to <dir>/containment-<seed>.json")
    cn.add_argument("--bench-version", default=BENCH_VERSION)
    cn.set_defaults(fn=cmd_containment)

    cm = sub.add_parser(
        "commit",
        help="hash-commit a bundle BEFORE the seed exists (SPEC.md §4, DittoBench's mechanism)",
    )
    cm.add_argument("--bundle", required=True)
    cm.set_defaults(fn=cmd_commit)

    rv = sub.add_parser(
        "reveal",
        help="verify a revealed bundle against its commitment and derive the scoring seed",
    )
    rv.add_argument("--bundle", required=True)
    rv.add_argument("--commitment", required=True,
                    help="the hash published before the beacon block existed")
    rv.add_argument("--beacon", required=True,
                    help="an on-chain block hash fixed AFTER the commit. Hex, either case.")
    rv.set_defaults(fn=cmd_reveal)

    ga = sub.add_parser("graderaudit", help="publish the grader's own false-negative rate")
    ga.add_argument("--out", default="", help="write GRADERAUDIT_JSON to this path as well as stdout")
    ga.set_defaults(fn=cmd_graderaudit)

    ab = sub.add_parser(
        "ablationguard",
        help="score a bundle against its mechanically-shredded twin; exit 1 if "
             "the question set cannot tell them apart (docs/METRIC-DESIGN.md)",
    )
    ab.add_argument("--bundle", required=True)
    ab.add_argument("--corpus", required=True)
    ab.add_argument("--seed", required=True)
    ab.add_argument("--out", default="out/ablated",
                    help="where the ablated twin bundle is written")
    ab.add_argument("--budget", type=int, default=4096)
    ab.add_argument("--floor", type=float, default=FLOOR)
    reader_flags(ab)
    ab.set_defaults(fn=cmd_ablationguard)

    gs = sub.add_parser(
        "gstudy",
        help="variance decomposition over experiment results: is the board a "
             "measurement or dice? Exit 1 means it is dice, and says so.",
    )
    gs.add_argument("results", nargs="+",
                    help="experiment.json files, one per system, crossed on the same seeds")
    gs.add_argument("--metric", default="loss", choices=["loss", "accuracy_bundle"])
    gs.add_argument("--out", default="",
                    help="write GSTUDY_JSON to this path as well as stdout")
    gs.set_defaults(fn=cmd_gstudy)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except ReaderError as e:
        # The reader is the one thing that needs a machine outside this repo. Say so
        # in one line instead of a traceback that buries it.
        print(f"reader: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
