"""The fact graph. Everything downstream is derived from this.

Paradigm inversion (RIKER, arXiv 2601.08847 -- cite it, do not claim it):
generate the documents FROM known ground truth rather than extracting ground
truth from documents. Because the generator plants every fact, the answer key
is free: no annotation, no judgement, no LLM.

Two prior attempts at this project died trying to CURATE a corpus by hand
(docs/DESIGN.md). This module is the reason we do not.

The domain is a fictional service mesh operated by a fictional org. It is
invented on purpose: nothing here can leak into a reader model's pretraining,
so a correct answer must have come from the corpus.

Every value is a SHORT, unambiguous surface form, because grading is
mechanical (SPEC.md §3 step 4) and a gold answer is a string, never a
sentence.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

# Fact-id suffix convention. A fault needs TWO surface forms in TWO documents
# (doc A says X, doc B says not-X). Both are planted, both are located, and the
# pair is recoverable from the ids alone -- `base_id("f0012~contra") ==
# "f0012"`. This is how the answer key records a fault without needing a field
# that spec/types.py does not have.
ALT_CONTRA = "~contra"
ALT_SUPER = "~super"


def is_alt(fact_id: str) -> bool:
    return "~" in fact_id


def base_id(fact_id: str) -> str:
    return fact_id.split("~", 1)[0]


@dataclass(frozen=True, slots=True)
class Entity:
    index: int
    name: str
    aliases: tuple[str, ...]  # slug, code, project -- see build_entities


@dataclass(frozen=True, slots=True)
class Fact:
    """A pre-rendering fact. It becomes a spec.types.PlantedFact once render.py
    has written it and knows its byte offset."""

    fact_id: str
    subject: str  # canonical entity name, ALWAYS -- even when rendered as an alias
    subject_aliases: tuple[str, ...]
    predicate: str
    obj: str


@dataclass(frozen=True, slots=True)
class Predicate:
    name: str
    label: str  # how a question and an audit note refer to it
    unit: str  # "" if unitless; used only to widen the gold surface forms
    kind: str  # version | date | entity | enum | int
    pool: tuple[str, ...] = ()  # candidate values for kind == "int" | "enum"


# Name material. Prefixes are sampled WITHOUT replacement, which is what makes
# the "Project <Prefix>" alias and the "<initials>-<n>" code globally unique.
PREFIXES: tuple[str, ...] = (
    "Halcyon", "Verdant", "Cobalt", "Sable", "Lumen", "Orpheus", "Tessera",
    "Quill", "Marrow", "Cinder", "Alder", "Nimbus", "Basalt", "Vellum",
    "Cadence", "Ember", "Fathom", "Girder", "Harbor", "Ingot", "Juniper",
    "Kestrel", "Lodestar", "Mercer", "Nocturne", "Obsidian", "Palisade",
    "Ravel",
)
SUFFIXES: tuple[str, ...] = (
    "Relay", "Ledger", "Gateway", "Indexer", "Broker", "Vault", "Router",
    "Digest", "Warden", "Beacon",
)
_PREFIX_INDEX = {p: i for i, p in enumerate(PREFIXES)}
_SUFFIX_INDEX = {s: i for i, s in enumerate(SUFFIXES)}

# Team names must share no word with PREFIXES or SUFFIXES (tests/test_gen.py):
# an entity called "Kestrel Router" next to a team called "Team Kestrel" would
# put answer tokens INTO a question's text, and token-F1 grading would pay
# partial credit for echoing the question. "Merlin" collides with nothing.
TEAMS: tuple[str, ...] = (
    "Team Merlin", "Team Osprey", "Team Marlin", "Team Ibis", "Team Vireo",
    "Team Auklet", "Team Petrel", "Team Godwit",
)
REGIONS: tuple[str, ...] = (
    "eu-west-2", "us-east-1", "ap-south-1", "sa-east-1", "us-west-2",
    "eu-north-1", "ap-northeast-3",
)
# Lifecycle order matters: a supersession advances along it.
STATUSES: tuple[str, ...] = ("beta", "stable", "frozen", "deprecated")

PREDICATES: dict[str, Predicate] = {
    "version": Predicate("version", "pinned version", "", "version"),
    "owner": Predicate("owner", "owning team", "", "enum", TEAMS),
    "port": Predicate(
        "port", "listening port", "", "int",
        tuple(str(v) for v in range(8000, 9000)),
    ),
    "timeout_ms": Predicate(
        "timeout_ms", "request timeout", "ms", "int",
        tuple(str(v) for v in range(100, 2050, 50)),
    ),
    "max_batch_size": Predicate(
        "max_batch_size", "maximum batch size", "records", "int",
        ("64", "128", "256", "512", "1024", "2048", "4096", "8192"),
    ),
    "retention_days": Predicate(
        "retention_days", "log retention period", "days", "int",
        ("7", "14", "30", "60", "90", "180", "365"),
    ),
    "quota_rps": Predicate(
        "quota_rps", "rate limit", "requests per second", "int",
        tuple(str(v) for v in range(200, 5200, 100)),
    ),
    "ga_date": Predicate("ga_date", "general availability date", "", "date"),
    "region": Predicate("region", "primary region", "", "enum", REGIONS),
    "status": Predicate("status", "lifecycle status", "", "enum", STATUSES),
    "depends_on": Predicate("depends_on", "upstream dependency", "", "entity"),
    "replicas": Predicate(
        "replicas", "replica count", "", "int",
        tuple(str(v) for v in range(2, 13)),
    ),
}
PREDICATE_ORDER: tuple[str, ...] = tuple(PREDICATES)

# The corpus is dated but the generator must never read a clock: a wall-clock
# read is the classic way a "deterministic" corpus stops regenerating
# byte-identically. Dates are drawn from the seeded RNG inside a fixed window,
# and day <= 28 so we never need calendar arithmetic (and never need datetime).
CORPUS_YEAR = 2028
REVISION_YEAR = 2029


def doc_date(rng: Random, year: int) -> str:
    return f"{year:04d}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"


def later_date(rng: Random, current: str, year: int = REVISION_YEAR) -> str:
    """A date strictly after `current`, without importing datetime."""
    y, m, _d = (int(p) for p in current.split("-"))
    months = y * 12 + (m - 1) + rng.randrange(1, 10)
    y2 = max(year, months // 12)
    m2 = months % 12 + 1
    return f"{y2:04d}-{m2:02d}-{rng.randrange(1, 29):02d}"


def _version(rng: Random) -> str:
    return f"{rng.randrange(1, 7)}.{rng.randrange(0, 10)}.{rng.randrange(0, 10)}"


def build_entities(
    rng: Random, n: int, exclude_prefixes: tuple[str, ...] = ()
) -> list[Entity]:
    """Distinct entities with distinct aliases.

    Aliases are the raw material of the aliasing fault class: one thing, two or
    three names. The numeric code is derived from the prefix/suffix INDEX, not
    from the RNG, so two independent calls to this function (real entities and
    distractor entities) can never mint the same code.
    """
    blocked = set(exclude_prefixes)
    allowed = [p for p in PREFIXES if p not in blocked]
    if n > len(allowed):
        raise ValueError(f"need {n} distinct prefixes, only {len(allowed)} left")

    entities: list[Entity] = []
    for i, prefix in enumerate(rng.sample(allowed, n)):
        suffix = rng.choice(SUFFIXES)
        name = f"{prefix} {suffix}"
        slug = f"{prefix.lower()}-{suffix.lower()}"
        code = f"{prefix[0]}{suffix[0]}-{100 + _PREFIX_INDEX[prefix] * 10 + _SUFFIX_INDEX[suffix]}"
        project = f"Project {prefix}"
        entities.append(Entity(index=i, name=name, aliases=(slug, code, project)))
    return entities


def sample_value(
    rng: Random, predicate: str, subject: str = "", entity_names: tuple[str, ...] = ()
) -> str:
    p = PREDICATES[predicate]
    if p.kind == "version":
        return _version(rng)
    if p.kind == "date":
        return doc_date(rng, CORPUS_YEAR)
    if p.kind == "entity":
        others = [n for n in entity_names if n != subject]
        if not others:
            raise ValueError("depends_on needs at least two entities")
        return rng.choice(others)
    return rng.choice(p.pool)


def conflicting_value(
    rng: Random,
    predicate: str,
    current: str,
    subject: str = "",
    entity_names: tuple[str, ...] = (),
) -> str:
    """A different, equally plausible value. Doc A says X, doc B says this."""
    for _ in range(64):
        v = sample_value(rng, predicate, subject, entity_names)
        if v != current:
            return v
    raise ValueError(f"no conflicting value available for {predicate}={current}")


def superseding_value(
    rng: Random,
    predicate: str,
    current: str,
    subject: str = "",
    entity_names: tuple[str, ...] = (),
) -> str:
    """A value that plausibly REPLACES `current` later in time: a version bump,
    a later date, the next lifecycle stage. For everything else, any different
    value -- the changelog prose is what carries the "replaces" semantics."""
    p = PREDICATES[predicate]
    if p.kind == "version":
        major, minor, patch = (int(x) for x in current.split("."))
        bump = rng.randrange(3)
        if bump == 0:
            return f"{major + 1}.0.0"
        if bump == 1:
            return f"{major}.{minor + 1}.0"
        return f"{major}.{minor}.{patch + 1}"
    if p.kind == "date":
        return later_date(rng, current)
    if predicate == "status":
        i = STATUSES.index(current)
        j = min(i + 1 + rng.randrange(2), len(STATUSES) - 1)
        if j == i:
            j = (i + 1) % len(STATUSES)
        return STATUSES[j]
    return conflicting_value(rng, predicate, current, subject, entity_names)


def build_fact_graph(rng: Random, n_entities: int, n_facts: int) -> list[Fact]:
    """The graph. Entities x predicates, round-robin so facts spread evenly.

    (subject, predicate) is UNIQUE by construction. That is load-bearing: if the
    graph could emit two values for the same slot, the corpus would contain an
    accidental contradiction the answer key does not know about, and every fault
    measurement downstream would be noise.
    """
    if n_entities < 2:
        raise ValueError("need at least two entities (depends_on relates two)")
    entities = build_entities(rng, n_entities)
    names = tuple(e.name for e in entities)

    # Round-robin (predicate slot, entity) so no entity is starved, and cap at
    # what the predicate table can actually express.
    order: list[tuple[Entity, str]] = []
    shuffled: list[list[str]] = []
    for _e in entities:
        preds = list(PREDICATE_ORDER)
        rng.shuffle(preds)
        shuffled.append(preds)
    for slot in range(len(PREDICATE_ORDER)):
        for e in entities:
            order.append((e, shuffled[e.index][slot]))
    if n_facts > len(order):
        raise ValueError(
            f"{n_facts} facts requested but only {len(order)} "
            f"(entity, predicate) slots exist"
        )

    facts: list[Fact] = []
    for i, (entity, predicate) in enumerate(order[:n_facts]):
        facts.append(
            Fact(
                fact_id=f"f{i:04d}",
                subject=entity.name,
                subject_aliases=entity.aliases,
                predicate=predicate,
                obj=sample_value(rng, predicate, entity.name, names),
            )
        )
    return facts


def entity_names(facts: list[Fact]) -> tuple[str, ...]:
    return tuple(sorted({f.subject for f in facts}))
