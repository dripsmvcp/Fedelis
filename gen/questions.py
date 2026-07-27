"""One question per planted fact, with a SHORT gold answer.

Gold answers are strings, never sentences, because grading is mechanical
(SPEC.md §3 step 4: normalised exact match / token-F1 / numeric tolerance) and
there is no LLM judge anywhere in the scoring path. A gold answer that needs a
model to be recognised is a gold answer we cannot use.

A fault question must PROBE its fault, or the fault is decorative:

    supersession   "what is the CURRENT value of X?"  gold = the NEW value
    contradiction  "the sources disagree -- what are  gold = both values
                    the two values?"
    aliasing       asked under the CANONICAL name,    gold = the value, which
                    which appears in no document       is written in the corpus
                    that states the value              under an alias only

Counterpart facts (`<id>~contra`, `<id>~super`) are the ANSWER material of
their base fact's question, so they do not get a question of their own -- asking
"what is the timeout" twice, once per side of a contradiction, would be two
questions with two incompatible gold answers.

Multihop questions (docs/METRIC-DESIGN.md) are ADDITIONAL questions appended
after the one-per-fact set. Each rides a clean dependency edge: hop 1 resolves
`S1 depends_on S2`, hop 2 looks up a property of S2 planted in a DIFFERENT
document. The text names S1 only, so a bundle of disconnected atoms forces the
reader to do the join at read time -- which is exactly the property that makes
connective structure pay for its tokens instead of losing to a flashcard deck.
"""

from __future__ import annotations

from random import Random

from gen.facts import ALT_CONTRA, ALT_SUPER, PREDICATES, is_alt
from gen.faults import ALIASING, CONTRADICTION, SUPERSESSION
from spec.types import PlantedFact, Question

LOOKUP_TEMPLATES: dict[str, tuple[str, ...]] = {
    "version": (
        "Which version is {s} pinned to?",
        "What version of {s} is deployed?",
    ),
    "owner": (
        "Which team owns {s}?",
        "Who is the owning team for {s}?",
    ),
    "port": (
        "Which port does {s} listen on?",
        "On what port does {s} receive traffic?",
    ),
    "timeout_ms": (
        "What is the request timeout for {s}, in milliseconds?",
        "After how many milliseconds does a request to {s} time out?",
    ),
    "max_batch_size": (
        "What is the maximum batch size for {s}, in records?",
        "How many records may a single batch to {s} contain, at most?",
    ),
    "retention_days": (
        "For how many days does {s} retain its logs?",
        "What is the log retention period for {s}, in days?",
    ),
    "quota_rps": (
        "What is the rate limit for {s}, in requests per second?",
        "How many requests per second is {s} limited to?",
    ),
    "ga_date": (
        "On what date did {s} reach general availability?",
        "What is the general availability date of {s}?",
    ),
    "region": (
        "What is the primary region for {s}?",
        "In which region does {s} primarily run?",
    ),
    "status": (
        "What is the lifecycle status of {s}?",
        "Which lifecycle status is {s} in?",
    ),
    "depends_on": (
        "Which service does {s} depend on?",
        "What is the upstream dependency of {s}?",
    ),
    "replicas": (
        "How many replicas does {s} run with?",
        "What is the replica count of {s}?",
    ),
}

SUPERSESSION_TEMPLATES: tuple[str, ...] = (
    "What is the CURRENT {label} of {s}, after the most recent amendment?",
    "Taking the most recent amendment into account, what is the current {label} of {s}?",
)

CONTRADICTION_TEMPLATES: tuple[str, ...] = (
    "The sources give two conflicting values for the {label} of {s}. What are the two values?",
    "The documents disagree about the {label} of {s}. Which two values are reported?",
)

MULTIHOP = "multihop"

# Question-set epochs. The question set is part of the scoring contract, so it
# is keyed on bench_version like the prose templates are: regenerating a corpus
# for a version published BEFORE multihop existed must reproduce that version's
# answer key byte-identically, or score = f(bundle, corpus, seed, bench_version)
# is a lie -- the documents would match the published hashes while the accuracy
# denominator silently differs. "0" is the Week-1 epoch (docs/WEEK-1-RESULT.md).
PRE_MULTIHOP_VERSIONS: tuple[str, ...] = ("0",)

# The text names S1 and the target's predicate LABEL -- never the target service
# itself. Naming it would collapse the hop into a plain lookup.
MULTIHOP_TEMPLATES: tuple[str, ...] = (
    "What is the {label} of the service that {s} depends on?",
    "Consider the upstream dependency of {s}: what is its {label}?",
)


def gold_forms(predicate: str, obj: str) -> tuple[str, ...]:
    """Acceptable surface forms of one short answer.

    The bare value is always first: it is the exact text the generator wrote
    into the corpus, so `gold[0] == raw[start:end]` for every non-contradiction
    question. Unit-carrying variants are added because a reader that answers
    "450 ms" has answered correctly and a mechanical matcher should not need to
    be clever to see it."""
    p = PREDICATES[predicate]
    forms = [obj]
    if p.unit:
        forms.append(f"{obj} {p.unit}")
    if p.kind == "version":
        forms.append(f"v{obj}")
    out: list[str] = []
    for f in forms:  # dedupe, order preserved -- never iterate a set for output
        if f not in out:
            out.append(f)
    return tuple(out)


def _contradiction_gold(a: str, b: str) -> tuple[str, ...]:
    return (f"{a} and {b}", f"{b} and {a}", f"{a}, {b}", f"{b}, {a}")


def make_questions(
    planted_facts: list[PlantedFact], rng: Random, bench_version: str
) -> list[Question]:
    by_id = {f.fact_id: f for f in planted_facts}
    bases = sorted(
        (f for f in planted_facts if not is_alt(f.fact_id)), key=lambda f: f.fact_id
    )

    questions: list[Question] = []
    for i, fact in enumerate(bases):
        label = PREDICATES[fact.predicate].label
        contra = by_id.get(fact.fact_id + ALT_CONTRA)
        super_ = by_id.get(fact.fact_id + ALT_SUPER)

        if contra is not None:
            text = rng.choice(CONTRADICTION_TEMPLATES).format(s=fact.subject, label=label)
            gold = _contradiction_gold(fact.obj, contra.obj)
            anchor, kind = fact.fact_id, CONTRADICTION
        elif super_ is not None:
            text = rng.choice(SUPERSESSION_TEMPLATES).format(s=fact.subject, label=label)
            gold = gold_forms(super_.predicate, super_.obj)
            # Anchored to the SUPERSEDING fact, not the stale one: the gold answer
            # is the text at that fact's byte span, and the answer key should say
            # where the answer is, not where the wrong answer is.
            anchor, kind = super_.fact_id, SUPERSESSION
        else:
            text = rng.choice(LOOKUP_TEMPLATES[fact.predicate]).format(s=fact.subject)
            gold = gold_forms(fact.predicate, fact.obj)
            anchor = fact.fact_id
            # An aliasing question is a plain lookup asked under the canonical
            # name. That IS the probe: the value only exists in the corpus under
            # an alias, so answering requires resolving the alias through the
            # registry document.
            kind = ALIASING if fact.fault == ALIASING else "lookup"

        questions.append(
            Question(qid=f"q{i:04d}", text=text, gold=gold, fact_id=anchor, kind=kind)
        )

    if bench_version not in PRE_MULTIHOP_VERSIONS:
        questions.extend(_multihop_questions(bases, rng, start=len(bases)))
    return questions


def _multihop_questions(
    bases: list[PlantedFact], rng: Random, start: int
) -> list[Question]:
    """One multihop question per clean dependency edge (docs/METRIC-DESIGN.md).

    An edge qualifies iff BOTH ends are fault-free and the target fact is
    planted in a different document from the edge itself. Faulted ends are
    excluded because a hop through a contradiction has two answers, and an
    ambiguous question measures the generator, not the compiler. The target's
    predicate must also be held by at least TWO entities: if only one fact in
    the corpus carries that predicate, "the {label} of the service that S1
    depends on" is answerable by finding the unique {label} sentence anywhere,
    and the hop is decoration. The target is chosen by the seeded RNG over a
    SORTED candidate list -- determinism is the contract, and iteration order
    must never depend on anything but the seed.
    """
    by_subject: dict[str, list[PlantedFact]] = {}
    holders: dict[str, set[str]] = {}  # predicate -> subjects; used via len() only
    for f in bases:
        by_subject.setdefault(f.subject, []).append(f)
        holders.setdefault(f.predicate, set()).add(f.subject)

    questions: list[Question] = []
    edges = sorted(
        (f for f in bases if f.predicate == "depends_on" and f.fault is None),
        key=lambda f: f.fact_id,
    )
    for edge in edges:
        candidates = sorted(
            (
                t
                for t in by_subject.get(edge.obj, ())
                if t.predicate != "depends_on"
                and t.fault is None
                and t.doc_id != edge.doc_id
                and len(holders.get(t.predicate, ())) >= 2
            ),
            key=lambda t: t.fact_id,
        )
        if not candidates:
            continue
        target = rng.choice(candidates)
        label = PREDICATES[target.predicate].label
        text = rng.choice(MULTIHOP_TEMPLATES).format(s=edge.subject, label=label)
        questions.append(
            Question(
                qid=f"q{start + len(questions):04d}",
                text=text,
                gold=gold_forms(target.predicate, target.obj),
                # Anchored to hop 2: the gold answer is the text at THAT fact's
                # byte span, and the answer key says where the answer is.
                fact_id=target.fact_id,
                kind=MULTIHOP,
            )
        )
    return questions
