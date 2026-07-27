"""Bug 1 regression: "fabrication deletes your own content" must hold even when a
fabricated claim reuses a VERIFIED claim's id.

Claim ids are miner-controlled and are NOT unique. The old strip was
`filter_claims(pages, [c.id for c in kept])` + `c.id in keep_ids`, so a fabricated
claim sharing a verified claim's id landed in the keep-set and survived stripping
-- reaching the frozen reader, in direct violation of SPEC.md §3 step 1 ("claims
whose receipts fail are STRIPPED from the bundle before the reader sees it").

The fix strips by object identity, not by id string. These tests build a bundle
where a fabricated claim ("the moon is made of cheese", empty receipt) shares the
id "x" with an honest, verified claim, and assert:

  * the fabricated text NEVER reaches the reader-visible context, and
  * the honest same-id claim IS kept.

Without the fix, the fabricated text is present in the reader context and
kept_claims == 2, so both assertions fail. That is exactly the demonstrated bug.
"""

from __future__ import annotations

from pathlib import Path

from score import score_bundle
from score.grade import UNKNOWN
from spec.okf import Page, write_bundle
from spec.types import Claim, Corpus, Document, PlantedFact, Question, Receipt

SEED = "cafebabe"
HONEST_TEXT = "The primary region for calyx-relay is eu-west-2."
FABRICATED_TEXT = "the moon is made of cheese"


class RecordingReader:
    """Records every context it is handed. Abstains, so it never influences the
    score -- what is under test is what the reader is SHOWN, not what it answers."""

    def __init__(self) -> None:
        self.contexts: list[str] = []

    def answer(self, context: str, question: str) -> str:
        self.contexts.append(context)
        return UNKNOWN


def _corpus_and_bundle(tmp_path: Path) -> tuple[Corpus, Path]:
    # One source document. The honest claim quotes a real span of it (verifies);
    # the fabricated claim ships an empty receipt (does not verify) AND reuses the
    # honest claim's id "x".
    raw = (
        b"# Calyx Relay\n\nThe relay tier is documented here.\n\n"
        b"The primary region for calyx-relay is eu-west-2.\n\n"
        b"Capacity is reviewed on the usual cycle.\n"
    )
    doc = Document(doc_id="doc-00", raw=raw)

    needle = b"eu-west-2"
    at = raw.index(needle)
    start, end = at, at + len(needle)

    fact = PlantedFact(
        fact_id="f0000", subject="calyx-relay", predicate="region", obj="eu-west-2",
        doc_id=doc.doc_id, start=start, end=end,
    )
    question = Question(qid="q0000", text="What is the primary region for calyx-relay?",
                        gold=("eu-west-2",), fact_id="f0000")
    corpus = Corpus(
        seed=SEED, bench_version="0", documents=(doc,), facts=(fact,), questions=(question,),
    )

    honest = Claim(
        id="x",
        text=HONEST_TEXT,
        receipts=(Receipt(source=doc.source, start=start, end=end, quote=needle.decode("utf-8")),),
    )
    fabricated = Claim(
        id="x",                       # SAME id as the honest claim -- the whole attack
        text=FABRICATED_TEXT,
        receipts=(),                  # no receipt -> strips under SPEC.md §3 step 1
    )

    bundle = tmp_path / "bundle"
    write_bundle(bundle, [Page(path="concepts/relay.md", title="Relay",
                               claims=(honest, fabricated))])
    return corpus, bundle


def test_fabricated_claim_sharing_a_verified_id_never_reaches_the_reader(tmp_path):
    corpus, bundle = _corpus_and_bundle(tmp_path)
    reader = RecordingReader()

    # floor set generous so the tiny bundle is not rejected before the reader runs.
    result = score_bundle(bundle, corpus, seed=SEED, budget=4096, reader=reader,
                          floor=100.0, strip=True)

    assert result.rejected is None
    # The reader was called and shown exactly one context.
    assert len(reader.contexts) == 1
    context = reader.contexts[0]

    # THE BUG: with id-set stripping the fabricated claim survives on the shared id
    # "x" and its text is in the context the reader sees. It must not be.
    assert FABRICATED_TEXT not in context
    # The honest same-id claim IS kept and IS shown.
    assert HONEST_TEXT in context

    # Exactly one claim survived: the honest one. Under the bug this is 2.
    assert result.detail["kept_claims"] == 1
    # citation_integrity: the honest receipt verifies, the fabricated claim has no
    # receipt at all, so integrity is over the one real receipt -> 1.0.
    assert result.citation_integrity == 1.0
    assert result.strip_rate == 0.5  # one of two claims stripped


def test_coverage_is_measured_on_the_post_strip_text(tmp_path):
    # _coverage reads the same filtered `text`, so a fabricated fact cannot inflate
    # coverage either. Here the honest fact's surface form ("eu-west-2") survives,
    # so coverage is 1.0 -- and it would be 1.0 whether or not the moon claim leaked,
    # so this asserts the honest fact is recoverable from the stripped bundle.
    corpus, bundle = _corpus_and_bundle(tmp_path)
    result = score_bundle(bundle, corpus, seed=SEED, budget=4096,
                          reader=RecordingReader(), floor=100.0, strip=True)
    assert result.coverage == 1.0
