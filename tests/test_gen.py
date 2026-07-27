"""Tests for the corpus generator.

Two of these are the contract and the rest are hygiene:

  * test_regeneration_is_byte_identical -- SPEC.md §5. If the corpus is not
    bit-reproducible, no published score means anything.
  * test_planted_spans_slice_out_their_fact -- the offset table IS the answer
    key. Without this test the key is unverified and every number downstream is
    garbage.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from gen import DIFFICULTIES, answer_key, build_corpus, write_corpus
from gen.facts import base_id, is_alt
from gen.faults import ALIASING, CONTRADICTION, FAULT_KINDS, SUPERSESSION
from gen.render import templates_for
from spec.types import BENCH_VERSION, canonical_json, source_id

SEED = "a3f19c0b7e5d4482"
GEN_DIR = Path(__file__).resolve().parent.parent / "gen"


# --------------------------------------------------------------------------
# The determinism contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_regeneration_is_byte_identical(difficulty: str) -> None:
    a = build_corpus(SEED, difficulty=difficulty)
    b = build_corpus(SEED, difficulty=difficulty)

    assert [d.doc_id for d in a.documents] == [d.doc_id for d in b.documents]
    for da, db in zip(a.documents, b.documents):
        assert da.raw == db.raw, f"{da.doc_id} is not byte-identical across runs"
    assert canonical_json(answer_key(a)) == canonical_json(answer_key(b))


def test_written_corpus_is_byte_identical(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    write_corpus(build_corpus(SEED), one)
    write_corpus(build_corpus(SEED), two)

    files = sorted(p.relative_to(one) for p in one.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(two) for p in two.rglob("*") if p.is_file())
    assert files, "write_corpus wrote nothing"
    for rel in files:
        assert (one / rel).read_bytes() == (two / rel).read_bytes(), rel


def test_regeneration_survives_hash_randomisation() -> None:
    """The same corpus, from a fresh process, with str.__hash__ salted differently.

    This is the test that catches iteration over a set or an unordered dict, and
    it CANNOT be written in-process: PYTHONHASHSEED is fixed for the life of the
    interpreter, so a corpus that silently depends on hash order passes every
    single-process determinism check and then produces different bytes on the
    grader's machine than on the miner's.
    """
    prog = (
        "import hashlib, sys;"
        f"sys.path.insert(0, {str(GEN_DIR.parent)!r});"
        "from gen import build_corpus, answer_key;"
        "from spec.types import canonical_json;"
        "c = build_corpus('a3f19c0b7e5d4482', difficulty='hard');"
        "h = hashlib.sha256();"
        "[h.update(d.raw) for d in c.documents];"
        "h.update(canonical_json(answer_key(c)).encode());"
        "print(h.hexdigest())"
    )
    digests = set()
    for hash_seed in ("0", "1", "524287"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        out = subprocess.run(
            [sys.executable, "-c", prog], capture_output=True, text=True, check=True, env=env
        )
        digests.add(out.stdout.strip())
    assert len(digests) == 1, digests


def test_different_seeds_produce_different_corpora() -> None:
    a = build_corpus(SEED)
    b = build_corpus("0000deadbeef0000")
    assert [d.raw for d in a.documents] != [d.raw for d in b.documents]
    assert canonical_json(answer_key(a)) != canonical_json(answer_key(b))


def test_bench_version_rotates_the_surface_form() -> None:
    # SPEC.md §4: a compiler that pattern-matches one version's phrasing must
    # degrade on the next. The version selects the prose; the seed selects the
    # knowledge. Rotating the version must therefore change the bytes and NOT the
    # facts -- otherwise a compiler's drop across a rotation is unattributable.
    versions = [str(v) for v in range(8)]
    corpora = {v: build_corpus(SEED, bench_version=v) for v in versions}
    rendered = {v: tuple(d.raw for d in c.documents) for v, c in corpora.items()}
    assert len({templates_for(v).name for v in versions}) > 1
    assert len(set(rendered.values())) > 1

    for v in versions:
        if templates_for(v).name != templates_for("0").name:
            assert rendered[v] != rendered["0"]

    knowledge = {
        v: sorted((f.subject, f.predicate, f.obj, f.fault or "") for f in c.facts)
        for v, c in corpora.items()
    }
    assert all(k == knowledge["0"] for k in knowledge.values())

    # Questions must be invariant across versions WITHIN a question-set epoch
    # (gen/questions.py PRE_MULTIHOP_VERSIONS): the version selects the prose,
    # the seed selects the knowledge AND the questions. Multihop candidacy
    # depends on document placement, so this only holds while placement is
    # version-independent -- which requires every template set to drive the
    # same layout arithmetic. Pin that structural invariant too, or a new
    # template set with a different genre count would silently rotate the
    # QUESTIONS along with the prose.
    from gen.questions import PRE_MULTIHOP_VERSIONS
    from gen.render import TEMPLATE_SETS

    assert len({len(t.genres) for t in TEMPLATE_SETS}) == 1
    epoch1 = [v for v in versions if v not in PRE_MULTIHOP_VERSIONS]
    q_of = {v: [q.to_json() for q in corpora[v].questions] for v in versions}
    assert all(q_of[v] == q_of[epoch1[0]] for v in epoch1)
    for v in versions:
        if v in PRE_MULTIHOP_VERSIONS:
            assert q_of[v] == q_of[epoch1[0]][: len(q_of[v])]


# --------------------------------------------------------------------------
# The answer key
# --------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_planted_spans_slice_out_their_fact(difficulty: str) -> None:
    """raw[start:end] really is the fact. This is the whole answer key."""
    corpus = build_corpus(SEED, difficulty=difficulty)
    raw_of = {d.doc_id: d.raw for d in corpus.documents}
    assert corpus.facts

    for fact in corpus.facts:
        raw = raw_of[fact.doc_id]
        assert 0 <= fact.start < fact.end <= len(raw), fact
        sliced = raw[fact.start : fact.end]
        assert sliced.decode("utf-8") == fact.obj, (
            f"{fact.fact_id}: raw[{fact.start}:{fact.end}] is "
            f"{sliced!r}, expected {fact.obj!r}"
        )


def test_documents_contain_non_ascii() -> None:
    # Byte offsets, not character offsets (SPEC.md §1). An all-ASCII corpus would
    # let a character/byte confusion pass this suite silently.
    corpus = build_corpus(SEED)
    assert any(len(d.raw) != len(d.raw.decode("utf-8")) for d in corpus.documents)


def test_team_names_share_no_token_with_entity_name_material() -> None:
    """A team called "Team Kestrel" next to an entity prefix "Kestrel" puts
    answer tokens INTO question text, and token-F1 grading then pays partial
    credit for echoing the question. The pools must stay token-disjoint."""
    from gen.facts import PREFIXES, SUFFIXES, TEAMS

    name_material = set(PREFIXES) | set(SUFFIXES)
    for team in TEAMS:
        for token in team.split():
            if token == "Team":
                continue
            assert token not in name_material, (team, token)


def test_fact_ids_and_sources_are_unique() -> None:
    corpus = build_corpus(SEED)
    ids = [f.fact_id for f in corpus.facts]
    assert len(ids) == len(set(ids))
    assert len(corpus.source_map()) == len(corpus.documents)
    for d in corpus.documents:
        assert d.source == source_id(d.raw)


def test_one_value_per_subject_predicate_outside_faults() -> None:
    """An accidental second value for the same (subject, predicate) would be a
    contradiction the answer key does not know about -- it would make a lookup
    question ambiguous and quietly corrupt the loss number."""
    corpus = build_corpus(SEED, difficulty="hard")
    seen: dict[tuple[str, str], str] = {}
    for f in corpus.facts:
        if is_alt(f.fact_id):
            continue  # the planted, recorded half of a fault
        key = (f.subject, f.predicate)
        assert key not in seen, f"two values for {key}"
        seen[key] = f.obj


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_every_question_resolves_to_a_planted_fact(difficulty: str) -> None:
    corpus = build_corpus(SEED, difficulty=difficulty)
    by_id = {f.fact_id: f for f in corpus.facts}
    assert corpus.questions

    qids = [q.qid for q in corpus.questions]
    assert len(qids) == len(set(qids))
    for q in corpus.questions:
        assert q.fact_id in by_id, f"{q.qid} points at unplanted fact {q.fact_id}"
        assert q.gold and all(g for g in q.gold), q
        assert q.text.strip()


def test_gold_answers_are_short() -> None:
    # Gold is matched mechanically (SPEC.md §3 step 4), so it is a short string,
    # never a sentence. A gold answer that needs a judge to be recognised is a
    # gold answer this benchmark cannot use.
    corpus = build_corpus(SEED, difficulty="hard")
    for q in corpus.questions:
        for g in q.gold:
            assert 0 < len(g) <= 64, q
            assert len(g.split()) <= 8, q
            assert g == g.strip()
            assert not g.endswith("."), q


def test_lookup_gold_is_the_text_at_the_planted_span() -> None:
    """gold[0] is the exact bytes the generator wrote, for every question whose
    answer is a single value. Only a contradiction question has a composite gold."""
    corpus = build_corpus(SEED, difficulty="hard")
    raw_of = {d.doc_id: d.raw for d in corpus.documents}
    by_id = {f.fact_id: f for f in corpus.facts}

    for q in corpus.questions:
        if q.kind == CONTRADICTION:
            continue
        fact = by_id[q.fact_id]
        assert q.gold[0] == raw_of[fact.doc_id][fact.start : fact.end].decode("utf-8")


def test_supersession_question_asks_for_the_new_value() -> None:
    corpus = build_corpus(SEED, difficulty="default")
    by_id = {f.fact_id: f for f in corpus.facts}
    asked = [q for q in corpus.questions if q.kind == SUPERSESSION]
    assert asked

    for q in asked:
        assert q.fact_id.endswith("~super"), q  # anchored to the SUPERSEDING fact
        stale = by_id[base_id(q.fact_id)]
        current = by_id[q.fact_id]
        assert current.obj != stale.obj
        assert q.gold[0] == current.obj
        assert stale.obj not in q.gold  # the stale value must never grade as right
        # The replacement is written in a different document from the value it
        # replaces: retiring it requires reading both.
        assert current.doc_id != stale.doc_id


def test_contradiction_question_asks_for_both_values() -> None:
    corpus = build_corpus(SEED, difficulty="default")
    by_id = {f.fact_id: f for f in corpus.facts}
    asked = [q for q in corpus.questions if q.kind == CONTRADICTION]
    assert asked

    for q in asked:
        base = by_id[q.fact_id]
        other = by_id[q.fact_id + "~contra"]
        assert base.obj != other.obj
        assert base.doc_id != other.doc_id
        assert any(base.obj in g and other.obj in g for g in q.gold)


def test_aliasing_fact_is_written_only_under_its_alias() -> None:
    corpus = build_corpus(SEED, difficulty="default")
    raw_of = {d.doc_id: d.raw for d in corpus.documents}
    aliased = [f for f in corpus.facts if f.fault == ALIASING]
    assert aliased

    for fact in aliased:
        raw = raw_of[fact.doc_id]
        # The sentence carrying the value does not name the entity, and neither
        # does the document's title. The ONLY binding from the alias back to the
        # canonical name is the registry, so the question -- which is asked under
        # the canonical name -- cannot be answered without a second hop. If either
        # of these leaked, the aliasing fault would test nothing.
        assert fact.subject not in _line_at(raw, fact.start, fact.end), fact
        assert fact.subject not in raw.split(b"\n", 1)[0].decode("utf-8"), fact

    registry = raw_of["doc-00"].decode("utf-8")
    for fact in aliased:
        assert fact.subject in registry


def _line_at(raw: bytes, start: int, end: int) -> str:
    """The line a planted fact sits on, located by its BYTE OFFSET.

    Not by searching for the value: `obj="10"` also occurs inside "2028-05-10",
    and a test that finds its line by substring search checks a different line
    than the one the generator wrote. The offset is the ground truth here exactly
    as it is everywhere else in this repo."""
    left = raw.rfind(b"\n", 0, start) + 1
    right = raw.find(b"\n", end)
    return raw[left : right if right != -1 else len(raw)].decode("utf-8")


# --------------------------------------------------------------------------
# Faults
# --------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_all_three_fault_classes_appear_and_are_recorded(difficulty: str) -> None:
    corpus = build_corpus(SEED, difficulty=difficulty)
    planted = {f.fault for f in corpus.facts if f.fault}
    assert planted == set(FAULT_KINDS), planted

    kinds = {q.kind for q in corpus.questions}
    for kind in FAULT_KINDS:
        assert kind in kinds, f"{kind} is planted but no question probes it"

    key = answer_key(corpus)
    faults_in_key = {f["fault"] for f in key["facts"] if f["fault"]}
    assert faults_in_key == set(FAULT_KINDS)


def test_counterparts_are_planted_in_a_second_document() -> None:
    corpus = build_corpus(SEED, difficulty="hard")
    by_id = {f.fact_id: f for f in corpus.facts}
    alts = [f for f in corpus.facts if is_alt(f.fact_id)]
    assert alts

    for alt in alts:
        base = by_id[base_id(alt.fact_id)]
        assert alt.fault == base.fault
        assert alt.subject == base.subject and alt.predicate == base.predicate
        assert alt.doc_id != base.doc_id  # doc A says X, doc B says not-X
        assert alt.fault in (CONTRADICTION, SUPERSESSION)


# --------------------------------------------------------------------------
# Shape and knobs
# --------------------------------------------------------------------------


def test_document_count_is_exactly_n_docs() -> None:
    for n in (12, 20, 30):
        corpus = build_corpus(SEED, n_docs=n)
        assert len(corpus.documents) == n
        assert [d.doc_id for d in corpus.documents] == [f"doc-{i:02d}" for i in range(n)]


def test_difficulty_is_a_knob() -> None:
    easy = build_corpus(SEED, difficulty="easy")
    default = build_corpus(SEED, difficulty="default")
    hard = build_corpus(SEED, difficulty="hard")

    assert len(easy.facts) < len(default.facts) < len(hard.facts)
    assert len(easy.questions) < len(default.questions) < len(hard.questions)
    assert len(easy.documents) == len(hard.documents) == 20  # knob, not a scale-up

    def faulted(c) -> int:
        return sum(1 for f in c.facts if f.fault)

    assert faulted(easy) < faulted(hard)


def test_unknown_difficulty_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_corpus(SEED, difficulty="impossible")


def test_too_few_documents_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_corpus(SEED, n_docs=3, difficulty="hard")


def test_write_corpus_emits_documents_and_answer_key(tmp_path: Path) -> None:
    corpus = build_corpus(SEED)
    write_corpus(corpus, tmp_path)

    written = sorted(p.name for p in (tmp_path / "documents").iterdir())
    assert written == [f"{d.doc_id}.md" for d in corpus.documents]
    for d in corpus.documents:
        assert (tmp_path / "documents" / f"{d.doc_id}.md").read_bytes() == d.raw

    key = (tmp_path / "answer_key.json").read_bytes()
    assert key == canonical_json(answer_key(corpus)).encode("utf-8")
    # The answer key must never reach the compiler: it is not written into the
    # directory the compiler is handed (SPEC.md §4).
    assert not (tmp_path / "documents" / "answer_key.json").exists()


# --------------------------------------------------------------------------
# House rules, asserted against the source
# --------------------------------------------------------------------------

_BANNED_MODULES = {"time", "datetime", "secrets", "uuid", "os", "socket", "urllib", "requests"}


def _gen_sources() -> list[Path]:
    files = sorted(GEN_DIR.glob("*.py"))
    assert len(files) >= 5, files
    return files


def test_no_clock_no_entropy_no_network_in_gen() -> None:
    """Determinism is the contract (SPEC.md §5). A wall-clock read, an unseeded
    RNG, or a network call in here would break byte-identical regeneration --
    which nothing downstream could detect, because it would still produce a
    plausible corpus."""
    for path in _gen_sources():
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    root = a.name.split(".")[0]
                    assert root not in _BANNED_MODULES, f"{path.name}: import {a.name}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root not in _BANNED_MODULES, f"{path.name}: from {node.module}"
                # `from random import Random` is the ONLY permitted random import:
                # a module-level random.random() is unseeded and non-reproducible.
                if root == "random":
                    names = sorted(a.name for a in node.names)
                    assert names == ["Random"], f"{path.name}: from random import {names}"

        # `random.<anything but Random>` is the module-level, unseeded API.
        bad = re.search(r"\brandom\.(?!Random\b)\w+", src)
        assert bad is None, f"{path.name}: unseeded {bad.group(0) if bad else ''}"
        # str.__hash__ is salted per process; hash() in a code path that reaches
        # the output is a non-reproducible corpus that looks fine.
        assert re.search(r"(?<![\w.])hash\(", src) is None, f"{path.name}: hash()"


def test_no_llm_in_the_generator() -> None:
    """House rule 1: no model call anywhere in gen/. Templates only."""
    forbidden = ("openai", "anthropic", "ollama", "transformers", "llama_cpp", "httpx")
    for path in _gen_sources():
        src = path.read_text(encoding="utf-8").lower()
        for name in forbidden:
            assert f"import {name}" not in src, f"{path.name}: {name}"


def test_gen_is_stdlib_only() -> None:
    """House rule 3: no third-party import in the scoring path."""
    # An explicit allowlist of STDLIB roots, not a stdlib check: it is deliberately
    # narrow, so a new import is a decision somebody makes on purpose. `json` is here
    # because gen.read_corpus parses answer_key.json -- the same stdlib module
    # spec/types.py uses for canonical_json. .github/scripts/guards.py runs the
    # general version of this check against sys.stdlib_module_names.
    allowed_roots = {"gen", "spec", "random", "hashlib", "dataclasses", "pathlib",
                     "typing", "json", "__future__"}
    for path in _gen_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] in allowed_roots, f"{path.name}: {a.name}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root in allowed_roots, f"{path.name}: {node.module}"


def test_default_bench_version_is_the_one_in_spec() -> None:
    assert build_corpus(SEED).bench_version == BENCH_VERSION
