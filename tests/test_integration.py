"""End-to-end, on a tiny corpus, with a FAKE reader. No ollama, no network.

The reader is faked on purpose. What is under test here is the PIPELINE -- that
verify strips before the reader sees anything, that the floor rejects before the
reader is even constructed, that RESULT_JSON parses, that the four steps happen in
the order SPEC.md §3 mandates. None of that is a property of the model, and a test
that needed a 1.7B model running on the machine to check it would be a test nobody
runs.

The fake reader is EXTRACTIVE: it answers a question iff the gold string is
literally present in the context it was handed, and abstains otherwise. That makes
it a lower bound on a real reader and, more usefully, it makes the pipeline's
content-loss visible: strip a claim, and the answer that depended on it goes to
UNKNOWN. A fake reader that answered from a lookup table REGARDLESS of context
would pass a pipeline that never showed the reader anything at all.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from gen import build_corpus, read_corpus, write_corpus
from score import FLOOR, score_bundle
from score.grade import UNKNOWN
from score.report import RESULT_PREFIX, emit_result_json, print_result, write_result
from spec.okf import Page, write_bundle
from spec.types import Claim, Corpus, Document, PlantedFact, Question, Receipt

ROOT = Path(__file__).resolve().parent.parent

# gen/render.py's fixed layout is 1 registry + N audit + N changelog docs before a
# single primary document exists, so `easy` cannot render into 3 docs. The 3-doc
# corpus below is therefore hand-built (it is also the only way to control the
# exact bytes a receipt indexes into); the generated corpus is used for the
# full-pipeline arm.
TINY_DOCS = 3
GEN_DOCS = 5

# MEASURED, not guessed: on the generated corpus an honestly-cited bundle runs at
# compression 0.94 (20 docs) to 1.42 (5 docs), because the OKF envelope (index.md,
# log.md, per-page frontmatter) is a fixed cost and every receipt carries a copy of
# its quote. The production floor is 0.25 (SPEC.md §3 step 2, "start at 0.25 and
# calibrate") and NOTHING can get under it at this corpus scale -- see the note in
# score/__init__.py. So the pipeline tests set the floor explicitly instead of
# quietly relying on a value that would reject every bundle they build; the floor
# tests below are the ones that exercise the gate, and they use the real constant.
TOY_FLOOR = 2.0


class ExtractiveReader:
    """Answers iff the answer is in the context. Otherwise UNKNOWN.

    This is the honest fake: it cannot answer from its own weights, which is
    exactly the property score/read.py's UNKNOWN protocol exists to enforce on the
    real reader.
    """

    def __init__(self, questions: list[Question]) -> None:
        self.gold = {q.text: q.gold for q in questions}
        self.seen: list[str] = []

    def answer(self, context: str, question: str) -> str:
        self.seen.append(question)
        for form in self.gold.get(question, ()):
            if form in context:
                return form
        return UNKNOWN


class ExplodingReader:
    """Fails the test if it is ever called. The compression floor must REJECT
    before the reader runs (SPEC.md §3 step 2: "reject outright")."""

    def answer(self, context: str, question: str) -> str:  # pragma: no cover
        raise AssertionError(
            "the reader ran on a bundle that failed the compression floor. "
            "Step 2 rejects OUTRIGHT; it does not deduct and then score."
        )


# --------------------------------------------------------------------------
# a 3-document corpus whose bytes we control exactly
# --------------------------------------------------------------------------


def tiny_corpus() -> Corpus:
    # The prose around each fact is not padding for its own sake. A corpus that is
    # nothing but its facts cannot be compressed -- the OKF envelope alone (index.md,
    # log.md, frontmatter) outweighs it, compression comes out above 4.0, and the
    # floor rejects everything including a perfect bundle. Real documents are mostly
    # prose with a few facts in them, and that ratio is what makes the compression
    # floor mean anything at all.
    raw = [
        b"# Calyx Gate\n\nThis document records the published configuration of the "
        b"gateway tier. Values not listed here are inherited from the platform "
        b"defaults and are not restated.\n\n"
        b"The request timeout for calyx-gate is 450 ms.\n\n"
        b"The gateway is reviewed each quarter by the platform engineering group. "
        b"Amendments are published as separate revisions and are never edited in "
        b"place.\n",
        b"# Calyx Ledger\n\nThe ledger tier is documented here for the on-call "
        b"engineer. Read this before taking the pager; the settings below are the "
        b"ones you will be asked about first.\n\n"
        b"calyx-ledger listens on TCP port 8451.\n\n"
        b"If a value here surprises you, trust the register and raise it afterwards. "
        b"Do not amend this page during an incident.\n",
        b"# Calyx Relay\n\nThe relay tier is deployed from the same profile as the "
        b"gateway, with the exceptions noted in this document. Nothing here overrides "
        b"an approved amendment.\n\n"
        b"The primary region for calyx-relay is eu-west-2.\n\n"
        b"Capacity is reviewed on the usual cycle. Questions about this document "
        b"should be raised through the usual channel.\n",
    ]
    docs = tuple(Document(doc_id=f"doc-{i:02d}", raw=r) for i, r in enumerate(raw))

    def span(i: int, needle: bytes) -> tuple[int, int]:
        at = raw[i].index(needle)
        return at, at + len(needle)

    facts = []
    questions = []
    plan = [
        (0, b"450", "calyx-gate", "timeout_ms", "450", "What is the request timeout for calyx-gate, in milliseconds?"),
        (1, b"8451", "calyx-ledger", "port", "8451", "Which port does calyx-ledger listen on?"),
        (2, b"eu-west-2", "calyx-relay", "region", "eu-west-2", "What is the primary region for calyx-relay?"),
    ]
    for i, (doc_i, needle, subj, pred, obj, text) in enumerate(plan):
        start, end = span(doc_i, needle)
        fid = f"f{i:04d}"
        facts.append(
            PlantedFact(
                fact_id=fid, subject=subj, predicate=pred, obj=obj,
                doc_id=docs[doc_i].doc_id, start=start, end=end,
            )
        )
        questions.append(Question(qid=f"q{i:04d}", text=text, gold=(obj,), fact_id=fid))

    return Corpus(
        seed="cafebabe",
        bench_version="0",
        documents=docs,
        facts=tuple(facts),
        questions=tuple(questions),
    )


def receipt_for(corpus: Corpus, fact: PlantedFact) -> Receipt:
    """The receipt a HONEST compiler would emit for a planted fact: the exact
    bytes at the exact offset in the document that actually contains them."""
    doc = next(d for d in corpus.documents if d.doc_id == fact.doc_id)
    quote = doc.raw[fact.start : fact.end].decode("utf-8")
    return Receipt(source=doc.source, start=fact.start, end=fact.end, quote=quote)


def cited_bundle(tmp_path: Path, corpus: Corpus, *, corrupt: str | None = None) -> Path:
    """A bundle that cites its sources. `corrupt` names a claim whose receipt is
    rewritten to quote something that is NOT at that offset."""
    claims = []
    for i, fact in enumerate(corpus.facts):
        cid = f"c{i:04d}"
        receipt = receipt_for(corpus, fact)
        if corrupt == cid:
            # Same offsets, different bytes. This is fabrication: the claim points
            # at a real span of a real source and misquotes it.
            receipt = replace(receipt, quote="0" * (fact.end - fact.start))
        claims.append(
            Claim(
                id=cid,
                text=f"The {fact.predicate} of {fact.subject} is {fact.obj}.",
                receipts=(receipt,),
            )
        )
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/services.md", title="Services", claims=tuple(claims))])
    return bundle


# --------------------------------------------------------------------------
# the pipeline runs
# --------------------------------------------------------------------------


def test_pipeline_runs_end_to_end(tmp_path):
    corpus = tiny_corpus()
    assert len(corpus.documents) == TINY_DOCS
    bundle = cited_bundle(tmp_path, corpus)
    reader = ExtractiveReader(list(corpus.questions))

    result = score_bundle(bundle, corpus, seed=corpus.seed, budget=4096, reader=reader, floor=TOY_FLOOR)

    assert result.rejected is None
    assert result.citation_integrity == 1.0
    assert result.strip_rate == 0.0
    assert result.accuracy == 1.0
    assert result.coverage == 1.0
    assert result.context_tokens > 0
    assert result.fidelity == result.accuracy / (result.context_tokens / 1000)
    assert len(reader.seen) == len(corpus.questions)


def test_content_compression_is_first_class_and_below_total(tmp_path):
    # The GATED compression view (reader-visible prose / corpus) is a top-level
    # ScoreResult field, and must be strictly below the reported total-bytes
    # `compression`: frontmatter, receipts and the OKF-reserved files are real
    # bundle bytes the reader never sees.
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus)
    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), floor=TOY_FLOOR,
    )
    d = result.detail
    assert d["content_bytes"] > 0
    assert d["content_bytes"] < d["bundle_bytes"]
    assert result.content_compression < result.compression
    assert result.content_compression == d["content_bytes"] / d["corpus_bytes"]


def test_result_json_parses_and_is_one_line(tmp_path, capsys):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus)
    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), floor=TOY_FLOOR,
    )

    print_result(result)
    out = capsys.readouterr().out.strip()

    assert "\n" not in out  # CI greps one line out of stdout
    prefix, _, payload = out.partition(" ")
    assert prefix == RESULT_PREFIX
    parsed = json.loads(payload)
    assert parsed["accuracy"] == 1.0
    assert parsed["seed"] == corpus.seed
    assert parsed["bench_version"] == corpus.bench_version
    assert parsed["rejected"] is None
    assert parsed["detail"]["n_questions"] == len(corpus.questions)


def test_result_json_is_byte_identical_across_runs(tmp_path):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus)
    lines = {
        emit_result_json(
            score_bundle(
                bundle, corpus, seed=corpus.seed, budget=4096,
                reader=ExtractiveReader(list(corpus.questions)), floor=TOY_FLOOR,
            )
        )
        for _ in range(3)
    }
    # score = f(bundle, corpus, seed, bench_version). SPEC.md §5.
    assert len(lines) == 1


def test_write_result_uses_the_leaderboard_filename(tmp_path):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus)
    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), floor=TOY_FLOOR,
    )
    dest = write_result(result, tmp_path / "results", "fidelis")
    assert dest.name == f"{corpus.bench_version}-{corpus.seed}-fidelis.json"
    assert json.loads(dest.read_text())["accuracy"] == 1.0


# --------------------------------------------------------------------------
# a corrupted receipt strips its claim -- and the knowledge goes with it
# --------------------------------------------------------------------------


def test_corrupted_receipt_strips_its_claim(tmp_path):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus, corrupt="c0000")
    reader = ExtractiveReader(list(corpus.questions))

    result = score_bundle(bundle, corpus, seed=corpus.seed, budget=4096, reader=reader, floor=TOY_FLOOR)

    assert result.citation_integrity == 2 / 3
    assert result.strip_rate == 1 / 3
    assert result.detail["kept_claims"] == 2
    assert "c0000" in result.detail["stripped_claim_ids"]
    # The claim is not merely marked bad -- it is GONE. The reader never saw the
    # 450 ms fact, so the question it answered is now unanswerable. Fabrication
    # deletes your own content (SPEC.md §3 step 1).
    assert result.accuracy == 2 / 3
    assert result.detail["scores"]["q0000"] == 0.0
    assert result.detail["scores"]["q0001"] == 1.0


def test_stripping_can_be_disabled_for_the_week1_baseline(tmp_path):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus, corrupt="c0000")

    kept = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), strip=False, floor=TOY_FLOOR,
    )
    # With stripping off the text survives, so the reader can still answer -- but
    # citation_integrity still reports the fabrication. The flag hides nothing.
    assert kept.accuracy == 1.0
    assert kept.citation_integrity == 2 / 3
    assert kept.strip_rate == 1 / 3


def test_receiptless_bundle_strips_to_nothing(tmp_path):
    """What the naive compiler produces. Under the spec it is worth zero, and the
    Week-1 experiment therefore runs with strip=False -- see cli.cmd_experiment."""
    corpus = tiny_corpus()
    bundle = tmp_path / "bundle"
    write_bundle(
        bundle,
        [Page(
            path="concepts/services.md",
            title="Services",
            claims=tuple(
                Claim(id=f"c{i}", text=f"The {f.predicate} of {f.subject} is {f.obj}.", receipts=())
                for i, f in enumerate(corpus.facts)
            ),
        )],
    )
    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), floor=TOY_FLOOR,
    )
    assert result.strip_rate == 1.0
    assert result.citation_integrity == 0.0
    assert result.accuracy == 0.0


# --------------------------------------------------------------------------
# the compression floor rejects a bundle that copies the corpus in
# --------------------------------------------------------------------------


def test_compression_floor_rejects_a_copy_of_the_corpus(tmp_path):
    corpus = tiny_corpus()
    # The oldest cheat: paste the corpus into the bundle and answer everything.
    # Every claim here VERIFIES -- the quotes are real, at real offsets. Verification
    # cannot catch this, which is exactly why the floor exists.
    claims = []
    for i, doc in enumerate(corpus.documents):
        text = doc.raw.decode("utf-8")
        claims.append(
            Claim(
                id=f"copy-{i}",
                text=text,
                receipts=(Receipt(source=doc.source, start=0, end=len(doc.raw), quote=text),),
            )
        )
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/everything.md", title="Everything", claims=tuple(claims))])

    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096, reader=ExplodingReader(), floor=FLOOR
    )

    assert result.rejected == "compression_floor"
    assert result.compression >= FLOOR
    assert result.accuracy == 0.0
    assert result.fidelity == 0.0
    assert result.context_tokens == 0
    # It cited perfectly and it still does not get a number. That is the point.
    assert result.citation_integrity == 1.0


def test_floor_gates_on_reader_visible_content_not_on_disk_bytes(tmp_path):
    """The gate flip FLOOR-CALIBRATION.md measured its way to: a receipt
    legitimately carries a COPY of its quote, and OKF scaffolding is a fixed
    cost, so an on-disk floor charges the bundle for its own citations --
    at 17 KB the honest max-squeeze bundle still measured 0.34-0.36 on disk
    vs 0.19-0.21 reader-visible (bench/results/hard-20docs-3seeds.json).
    The floor exists to stop the reader being handed the corpus; it must be
    measured on what the reader is handed."""
    corpus = tiny_corpus()
    claims = []
    for i, doc in enumerate(corpus.documents):
        text = doc.raw.decode("utf-8")
        claims.append(
            Claim(id=f"c{i}", text="See the cited source.",
                  receipts=(Receipt(source=doc.source, start=0, end=len(doc.raw), quote=text),))
        )
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/cited.md", title="Cited", claims=tuple(claims))])

    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096,
        reader=ExtractiveReader(list(corpus.questions)), floor=FLOOR,
    )
    # On disk this bundle carries a full copy of the corpus -- in its RECEIPTS,
    # where the reader never sees it and it can buy no accuracy.
    assert result.compression >= FLOOR
    assert result.content_compression < FLOOR
    assert result.rejected is None


def test_copy_smuggled_into_claim_text_still_rejects(tmp_path):
    # The anti-cheat the flip must NOT lose: corpus text pasted into CLAIM text
    # is reader-visible, so the content view charges full price for it.
    corpus = tiny_corpus()
    claims = [
        Claim(id=f"copy-{i}", text=doc.raw.decode("utf-8"), receipts=())
        for i, doc in enumerate(corpus.documents)
    ]
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/all.md", title="All", claims=tuple(claims))])

    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096, reader=ExplodingReader(),
        floor=FLOOR, strip=False,
    )
    assert result.content_compression >= FLOOR
    assert result.rejected == "compression_floor"


def test_floor_is_a_boundary_not_a_vibe(tmp_path):
    corpus = tiny_corpus()
    bundle = cited_bundle(tmp_path, corpus)
    reader = ExtractiveReader(list(corpus.questions))

    loose = score_bundle(bundle, corpus, seed=corpus.seed, budget=4096, reader=reader, floor=TOY_FLOOR)
    assert loose.rejected is None

    tight = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=4096, reader=ExplodingReader(), floor=0.0
    )
    assert tight.rejected == "compression_floor"


# --------------------------------------------------------------------------
# the generated corpus, through the whole thing
# --------------------------------------------------------------------------


def test_generated_corpus_round_trips_through_disk(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    write_corpus(corpus, tmp_path / "corpus")
    back = read_corpus(tmp_path / "corpus")

    # The BYTES must survive, not an approximation of them: every receipt indexes
    # into raw[start:end].
    assert back.documents == corpus.documents
    assert back.questions == corpus.questions
    assert back.facts == corpus.facts
    assert back.source_map() == corpus.source_map()


def test_read_corpus_refuses_an_edited_document(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    write_corpus(corpus, tmp_path / "corpus")
    doc = sorted((tmp_path / "corpus" / "documents").glob("*.md"))[0]
    doc.write_bytes(doc.read_bytes() + b"\nAn extra sentence nobody planted.\n")

    with pytest.raises(ValueError, match="not the corpus the key was written for"):
        read_corpus(tmp_path / "corpus")


def test_full_pipeline_on_a_generated_corpus(tmp_path):
    """gen -> a compiler that cites correctly -> verify -> floor -> read -> grade."""
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")

    # A compiler that emits ONE claim per planted fact, each with a real receipt.
    # Nothing here is smart; it is the honest baseline, and it is what the naive
    # compiler in compile_naive/ deliberately is not.
    claims = tuple(
        Claim(
            id=f"c{i:04d}",
            text=f"{f.subject} {f.predicate}: {f.obj}",
            receipts=(receipt_for(corpus, f),),
        )
        for i, f in enumerate(corpus.facts)
    )
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/facts.md", title="Facts", claims=claims)])

    reader = ExtractiveReader(list(corpus.questions))
    result = score_bundle(
        bundle, corpus, seed=corpus.seed, budget=16384, reader=reader, floor=TOY_FLOOR
    )

    assert result.rejected is None
    assert result.citation_integrity == 1.0  # every receipt is a real span of a real source
    assert result.strip_rate == 0.0
    assert result.compression < TOY_FLOOR
    assert result.accuracy > 0.0
    assert result.fidelity > 0.0
    # Contradiction questions want BOTH values ("450 and 900"); a bundle of bare
    # facts does not hand the reader that sentence, so 1.0 is not expected and not
    # claimed. What is asserted is that the pipeline is measuring content, not luck.
    assert 0 < result.accuracy <= 1.0


def test_score_refuses_a_corpus_from_another_seed(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/x.md", title="X", claims=())])
    with pytest.raises(ValueError, match="another|seed"):
        score_bundle(
            bundle, corpus, seed="cafebabe", budget=4096,
            reader=ExtractiveReader(list(corpus.questions)),
        )


# --------------------------------------------------------------------------
# the CLI surface
# --------------------------------------------------------------------------


def run_cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), *argv],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_cli_gen_writes_a_corpus(tmp_path):
    out = tmp_path / "corpus"
    proc = run_cli("gen", "--seed", "deadbeef", "--out", str(out), "--docs", str(GEN_DOCS),
                   "--difficulty", "easy")
    assert proc.returncode == 0, proc.stderr
    assert (out / "answer_key.json").is_file()
    assert sorted(p.name for p in (out / "documents").glob("*.md"))
    # The gen output tree carries the corpus and the key and NOTHING else --
    # `make determinism` sha256s every file under it, so a log line or a timestamp
    # written here would fail the contract.
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert names == ["answer_key.json"] + [
        f"documents/doc-{i:02d}.md" for i in range(GEN_DOCS)
    ]


def test_cli_gen_is_deterministic(tmp_path):
    for name in ("a", "b"):
        assert run_cli("gen", "--seed", "deadbeef", "--out", str(tmp_path / name),
                       "--docs", str(GEN_DOCS), "--difficulty", "easy").returncode == 0
    a = sorted((tmp_path / "a").rglob("*"))
    b = sorted((tmp_path / "b").rglob("*"))
    assert [p.name for p in a] == [p.name for p in b]
    for pa, pb in zip(a, b):
        if pa.is_file():
            assert pa.read_bytes() == pb.read_bytes()


def test_cli_verify_passes_a_cited_bundle(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    write_corpus(corpus, tmp_path / "corpus")
    claims = tuple(
        Claim(id=f"c{i:04d}", text=f"{f.subject}: {f.obj}", receipts=(receipt_for(corpus, f),))
        for i, f in enumerate(corpus.facts)
    )
    write_bundle(tmp_path / "bundle", [Page(path="concepts/f.md", title="F", claims=claims)])

    proc = run_cli("verify", "--bundle", str(tmp_path / "bundle"), "--corpus", str(tmp_path / "corpus"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "citation_integrity: 1.0" in proc.stdout


def test_cli_verify_fails_a_fabricated_receipt(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    write_corpus(corpus, tmp_path / "corpus")
    fact = corpus.facts[0]
    doc = next(d for d in corpus.documents if d.doc_id == fact.doc_id)
    bad = Receipt(source=doc.source, start=fact.start, end=fact.end, quote="x" * (fact.end - fact.start))
    write_bundle(
        tmp_path / "bundle",
        [Page(path="concepts/f.md", title="F",
              claims=(Claim(id="c0", text="A fabrication.", receipts=(bad,)),))],
    )

    proc = run_cli("verify", "--bundle", str(tmp_path / "bundle"), "--corpus", str(tmp_path / "corpus"))
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout


def test_cli_verify_reports_no_receipts_as_na(tmp_path):
    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    write_corpus(corpus, tmp_path / "corpus")
    write_bundle(
        tmp_path / "bundle",
        [Page(path="concepts/f.md", title="F",
              claims=(Claim(id="c0", text="Unsupported.", receipts=()),))],
    )
    proc = run_cli("verify", "--bundle", str(tmp_path / "bundle"), "--corpus", str(tmp_path / "corpus"))
    assert proc.returncode == 1
    # n/a, not 0.0: a zero that looks rigged is worse than an honest n/a
    # (bench/leaderboard.md).
    assert "citation_integrity: n/a" in proc.stdout


def test_gstudy_without_result_files_fails_loudly():
    # gstudy graduated from the Week-2 stub (tests/test_gstudy.py covers the
    # real behaviour); bare invocation must still refuse with a usage error,
    # never emit a GSTUDY_JSON line for a run that measured nothing.
    proc = run_cli("gstudy")
    assert proc.returncode == 2
    assert "GSTUDY_JSON" not in proc.stdout


def test_graderaudit_runs_and_emits_machine_line():
    proc = run_cli("graderaudit")
    assert proc.returncode == 0
    assert proc.stdout.startswith("GRADERAUDIT_JSON ")
    report = json.loads(proc.stdout.partition(" ")[2])
    assert report["n_cases"] > 0
    assert 0.0 <= report["false_negative_rate"] <= 1.0


def test_cli_help_lists_the_whole_surface():
    proc = run_cli("--help")
    assert proc.returncode == 0
    for verb in ("gen", "compile", "verify", "score", "experiment", "commit", "reveal",
                 "graderaudit", "gstudy"):
        assert verb in proc.stdout


# --------------------------------------------------------------------------
# the experiment's own arithmetic (the model-driven part is not unit-testable)
# --------------------------------------------------------------------------


def test_experiment_rows_carry_item_scores_for_gstudy(tmp_path, monkeypatch):
    """gstudy's item facet exists only if experiment rows record per-question
    scores for BOTH arms. The reader and compiler are faked (this is the row
    contract under test, not the models): the compiler emits a bundle holding
    the gold for every other question, so the two arms measurably disagree."""
    import argparse

    import cli

    corpus = build_corpus("deadbeef", n_docs=GEN_DOCS, difficulty="easy")
    monkeypatch.setattr(
        cli, "_reader", lambda args, budget: ExtractiveReader(list(corpus.questions))
    )
    monkeypatch.setattr(cli, "ollama_client", lambda cfg: None)

    def fake_compile(corpus, cfg, seed_dir, client=None):
        held = " ".join(q.gold[0] for q in corpus.questions[::2])
        bundle = seed_dir / "bundle"
        write_bundle(
            bundle,
            [Page(path="concepts/half.md", title="Half",
                  claims=(Claim(id="c0", text=held, receipts=()),))],
        )
        (seed_dir / "naive_report.json").write_text(
            json.dumps({"chunks": 1, "claims": 1, "failures": []}), encoding="utf-8"
        )
        return bundle

    monkeypatch.setattr(cli, "compile_corpus", fake_compile)

    args = argparse.Namespace(
        bench_version=corpus.bench_version, docs=GEN_DOCS, difficulty="easy",
        budget=8192, floor=1.0, compiler_model="fake", compiler_timeout=1,
        compress_to=None, host="", reader_model="fake", reader_digest="",
    )
    row = cli._run_seed(args, "deadbeef", tmp_path)

    items = row["item_scores"]
    answerable = row["questions_kept"]
    assert len(items) == answerable > 0
    # The facet must cover exactly the questions the loss was computed on.
    mean_loss = sum(v["raw"] - v["bundle"] for v in items.values()) / answerable
    assert mean_loss == pytest.approx(row["loss"])
    # Both arms per item, and they disagree somewhere (the bundle held half).
    assert any(v["raw"] != v["bundle"] for v in items.values())


def test_seed_derivation_is_deterministic_and_starts_at_the_base():
    import cli

    assert cli.derive_seeds("deadbeef", 3) == cli.derive_seeds("deadbeef", 3)
    assert cli.derive_seeds("deadbeef", 3)[0] == "deadbeef"
    assert len(set(cli.derive_seeds("deadbeef", 5))) == 5


def test_seeds_flag_takes_a_count_or_a_list():
    import cli

    # The task spec passes a count; the Makefile passes a list. Both callers exist.
    assert cli.parse_seeds("deadbeef", "3") == cli.derive_seeds("deadbeef", 3)
    assert cli.parse_seeds("x", "a,b,c") == ["a", "b", "c"]


def test_the_verdict_is_the_one_written_in_week1_md():
    import cli

    assert cli._verdict(0.55)[0] == "THESIS_HOLDS"
    assert cli._verdict(0.30)[0] == "THESIS_HOLDS"
    assert cli._verdict(0.20)[0] == "THESIS_WEAKER"
    assert cli._verdict(0.10)[0] == "THESIS_WEAKER"
    # The gate is allowed to kill the project, and it says so in words.
    assert cli._verdict(0.05)[0] == "THESIS_DEAD"
    assert "THESIS IS DEAD" in "\n".join(cli._verdict(0.05)[1])
    assert "STOP" in "\n".join(cli._verdict(0.0)[1])


def test_reader_context_window_covers_the_scored_budget():
    import cli

    # ollama silently truncates past num_ctx, and a truncated context measures the
    # runtime instead of the compiler.
    for budget in (4096, 16384, 65536):
        assert cli._num_ctx(budget) >= budget
