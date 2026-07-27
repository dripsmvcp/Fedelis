"""Bug 2 regression: the Unicode DB that decides the fidelity denominator
(spec/tokens.py `_TOKEN_RE`) and the grading normalisation (score/grade.py NFKC/
casefold) is part of the reproduction environment, and it moves between CPython
releases (3.11 -> U14, 3.12 -> U15, 3.13 -> U15.1, 3.14 -> U16). Two runs that
claim to match under SPEC.md §5 must therefore also record the Unicode DB they
ran on, or "bit-identical, reproducible by a stranger" cannot be checked.

One interpreter runs one test, so this cannot demonstrate the cross-version drift
directly. What it asserts is the fix: `unicode_env()` reports the running
interpreter's values, and a scored RESULT_JSON carries them in `detail`. Before
the fix, `unicode_env` does not exist and `detail` has no such key -- both
assertions fail.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

from score import score_bundle
from score.grade import UNKNOWN
from score.report import emit_result_json
from spec.tokens import unicode_env
from spec.okf import Page, write_bundle
from spec.types import Claim, Corpus, Document, PlantedFact, Question, Receipt

SEED = "cafebabe"


class QuietReader:
    def answer(self, context: str, question: str) -> str:
        return UNKNOWN


def _corpus_and_bundle(tmp_path: Path) -> tuple[Corpus, Path]:
    raw = (
        b"# Calyx Gate\n\nThis records the gateway configuration.\n\n"
        b"The request timeout for calyx-gate is 450 ms.\n\n"
        b"Reviewed each quarter.\n"
    )
    doc = Document(doc_id="doc-00", raw=raw)
    at = raw.index(b"450")
    start, end = at, at + 3
    fact = PlantedFact(fact_id="f0", subject="calyx-gate", predicate="timeout_ms",
                       obj="450", doc_id=doc.doc_id, start=start, end=end)
    question = Question(qid="q0", text="Timeout for calyx-gate?", gold=("450",), fact_id="f0")
    corpus = Corpus(seed=SEED, bench_version="0", documents=(doc,),
                    facts=(fact,), questions=(question,))
    claim = Claim(id="c0", text="The timeout of calyx-gate is 450.",
                  receipts=(Receipt(source=doc.source, start=start, end=end, quote="450"),))
    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/gate.md", title="Gate", claims=(claim,))])
    return corpus, bundle


def test_unicode_env_reports_the_running_interpreter():
    env = unicode_env()
    assert env["unidata_version"] == unicodedata.unidata_version
    assert env["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"


def test_result_json_detail_records_the_unicode_env(tmp_path):
    corpus, bundle = _corpus_and_bundle(tmp_path)
    result = score_bundle(bundle, corpus, seed=SEED, budget=4096,
                          reader=QuietReader(), floor=100.0)

    env = result.detail["unicode_env"]
    assert env["unidata_version"] == unicodedata.unidata_version
    assert env["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"

    # And it survives the canonical-JSON round trip CI actually parses.
    payload = json.loads(emit_result_json(result))
    assert payload["detail"]["unicode_env"]["unidata_version"] == unicodedata.unidata_version
    assert payload["detail"]["unicode_env"]["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"


def test_rejected_result_still_records_the_unicode_env(tmp_path):
    # A compression-floor rejection returns early through the SAME _detail(); the
    # environment pin must be recorded on losses too (the leaderboard is append-only).
    corpus, bundle = _corpus_and_bundle(tmp_path)
    result = score_bundle(bundle, corpus, seed=SEED, budget=4096,
                          reader=QuietReader(), floor=0.0)
    assert result.rejected == "compression_floor"
    assert result.detail["unicode_env"]["unidata_version"] == unicodedata.unidata_version
