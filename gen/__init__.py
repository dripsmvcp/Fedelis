"""The corpus generator. Seeded, deterministic, no LLM, no clock, no network.

    seed ──► fact_graph ──► documents ──► corpus/     (what the compiler sees)
               │
               └──────────► answer_key + questions    (the harness keeps; never published)

Paradigm inversion (RIKER, arXiv 2601.08847 -- cite it, do not claim it): the
documents are generated FROM known ground truth instead of ground truth being
extracted from documents, so the answer key costs nothing. Two prior attempts at
this project died trying to curate a corpus by hand (docs/DESIGN.md); this is
how we get past the step that killed them.

The determinism contract (SPEC.md §5): the corpus regenerates BYTE-IDENTICALLY
from `(seed, bench_version, n_docs, difficulty)`. CI asserts it and
tests/test_gen.py asserts it. Every RNG in this package is seeded from the seed
argument and nothing else -- no wall clock, no process entropy, no iteration over
an unordered container in anything that reaches the output.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gen.facts import build_fact_graph
from gen.faults import plan_faults
from gen.questions import make_questions
from gen.render import render_documents
from spec.types import (
    BENCH_VERSION,
    Corpus,
    Document,
    PlantedFact,
    Question,
    canonical_json,
)

__all__ = [
    "BENCH_VERSION",
    "DIFFICULTIES",
    "Difficulty",
    "answer_key",
    "build_corpus",
    "read_corpus",
    "write_corpus",
]


@dataclass(frozen=True, slots=True)
class Difficulty:
    """The knob. WEEK-1.md: "if you want to preempt 'the corpus was too easy',
    build the generator so difficulty is a knob, and sweep it. If loss stays low
    across the whole sweep, that's a real answer." """

    n_entities: int
    facts_per_entity: int
    n_contradictions: int
    n_supersessions: int
    n_aliases: int
    n_distractor_docs: int  # near-duplicate prose about services that are not facts
    cross_doc_rate: float  # fraction of facts written in some other entity's document


DIFFICULTIES: dict[str, Difficulty] = {
    "easy": Difficulty(
        n_entities=5, facts_per_entity=4,
        n_contradictions=1, n_supersessions=1, n_aliases=1,
        n_distractor_docs=0, cross_doc_rate=0.0,
    ),
    "default": Difficulty(
        n_entities=8, facts_per_entity=5,
        n_contradictions=3, n_supersessions=3, n_aliases=3,
        n_distractor_docs=2, cross_doc_rate=0.25,
    ),
    "hard": Difficulty(
        n_entities=12, facts_per_entity=7,
        n_contradictions=6, n_supersessions=6, n_aliases=6,
        n_distractor_docs=5, cross_doc_rate=0.5,
    ),
}


def _rng(seed: str, stream: str) -> random.Random:
    """One RNG per stage, each derived from (seed, stage name).

    Per-stage streams are not a flourish: with a single shared RNG, adding a draw
    to an early stage silently shifts every later stage, and a corpus that was
    supposed to be pinned by its seed changes underneath a published score.

    `bench_version` is deliberately NOT mixed in here. It rotates the rendering
    templates (SPEC.md §4) and nothing else, so a version bump changes the prose
    while holding the knowledge fixed. If it also reseeded the fact graph, a
    compiler's drop across a rotation could not be attributed: you would not know
    whether it failed to generalise past one surface form, or simply got a
    different corpus.
    """
    h = hashlib.sha256(f"{seed}|{stream}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h, "big"))


def build_corpus(
    seed: str | int,
    bench_version: str = BENCH_VERSION,
    n_docs: int = 20,
    difficulty: str = "default",
) -> Corpus:
    """The whole generator. `seed` is a string in production -- it comes from an
    on-chain block hash fixed AFTER the miner's commitment (SPEC.md §4)."""
    seed = str(seed)
    if difficulty not in DIFFICULTIES:
        raise ValueError(
            f"unknown difficulty {difficulty!r}; "
            f"expected one of {sorted(DIFFICULTIES)}"
        )
    cfg = DIFFICULTIES[difficulty]

    facts = build_fact_graph(
        _rng(seed, "facts"),
        cfg.n_entities,
        cfg.n_entities * cfg.facts_per_entity,
    )
    faults = plan_faults(
        _rng(seed, "faults"),
        facts,
        cfg.n_contradictions,
        cfg.n_supersessions,
        cfg.n_aliases,
    )
    documents, planted = render_documents(
        _rng(seed, "render"),
        facts,
        faults,
        bench_version,
        n_docs=n_docs,
        n_distractor_docs=cfg.n_distractor_docs,
        cross_doc_rate=cfg.cross_doc_rate,
    )
    questions = make_questions(planted, _rng(seed, "questions"), bench_version)

    return Corpus(
        seed=seed,
        bench_version=bench_version,
        documents=tuple(documents),
        facts=tuple(planted),
        questions=tuple(questions),
    )


def answer_key(corpus: Corpus) -> dict[str, Any]:
    """What the harness keeps and NEVER publishes (SPEC.md §4).

    Faults are recorded here twice over, and both are machine-readable: each
    planted fact carries `fault`, and a contradiction/supersession counterpart is
    stored under `<fact_id>~contra` / `<fact_id>~super`, so the pair is
    recoverable from the ids alone (gen/facts.py, `base_id`).
    """
    return {
        "bench_version": corpus.bench_version,
        "seed": corpus.seed,
        "documents": [
            {"doc_id": d.doc_id, "source": d.source, "bytes": len(d.raw)}
            for d in corpus.documents
        ],
        "facts": [f.to_json() for f in corpus.facts],
        "questions": [q.to_json() for q in corpus.questions],
    }


def write_corpus(corpus: Corpus, out_dir: str | Path) -> None:
    """Documents to `out_dir/documents/`, answer key to `out_dir/answer_key.json`.

    The documents are what a compiler is allowed to see. The answer key is not:
    .gitignore refuses to commit it, and the harness regenerates it from the seed
    at scoring time.
    """
    out = Path(out_dir)
    docs = out / "documents"
    docs.mkdir(parents=True, exist_ok=True)
    for d in corpus.documents:  # already in doc-id order; no glob, no directory scan
        (docs / f"{d.doc_id}.md").write_bytes(d.raw)
    (out / "answer_key.json").write_bytes(
        canonical_json(answer_key(corpus)).encode("utf-8")
    )


def read_corpus(out_dir: str | Path) -> Corpus:
    """The inverse of write_corpus: a corpus directory back into a Corpus.

    `fidelis score --corpus DIR` needs the BYTES that were on disk, not a
    regenerated approximation of them: a receipt indexes into raw[start:end], so
    scoring against re-derived documents would verify receipts against bytes the
    compiler never saw.

    The answer key's per-document `source` is re-checked against the bytes read
    back. It is the same untrusted-store argument score/verify.py makes: a
    content-addressed store whose keys are taken on faith is not content-addressed.
    """
    out = Path(out_dir)
    key_path = out / "answer_key.json"
    if not key_path.is_file():
        raise FileNotFoundError(
            f"{key_path} not found. The harness supplies the corpus AND the answer key "
            "(SPEC.md §4); a corpus directory without a key cannot be scored."
        )
    key = json.loads(key_path.read_bytes().decode("utf-8"))

    documents: list[Document] = []
    # sorted(): directory order is not a contract (SPEC.md §5).
    for f in sorted((out / "documents").glob("*.md")):
        documents.append(Document(doc_id=f.stem, raw=f.read_bytes()))

    expected = {d["doc_id"]: d["source"] for d in key["documents"]}
    for d in documents:
        want = expected.get(d.doc_id)
        if want is None:
            raise ValueError(f"{d.doc_id} is not in the answer key: the corpus has been edited")
        if d.source != want:
            raise ValueError(
                f"{d.doc_id} hashes to {d.source}, answer key says {want}. The corpus on "
                "disk is not the corpus the key was written for; every byte offset in it "
                "is now meaningless."
            )
    if len(documents) != len(expected):
        raise ValueError(
            f"corpus has {len(documents)} documents, answer key has {len(expected)}"
        )

    return Corpus(
        seed=str(key["seed"]),
        bench_version=str(key["bench_version"]),
        documents=tuple(documents),
        facts=tuple(PlantedFact(**f) for f in key["facts"]),
        questions=tuple(Question.from_json(q) for q in key["questions"]),
    )
