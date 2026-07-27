"""The three fault classes (docs/DESIGN.md). Each is a scoring axis.

| fault         | what it tests                                    |
|---------------|--------------------------------------------------|
| contradiction | doc A says X, doc B says not-X -- did the bundle  |
|               | surface the conflict, or silently pick one?      |
| supersession  | doc B, later, replaces doc A's fact -- did the    |
|               | bundle retire the stale value, or keep both?     |
| aliasing      | one entity, two or three names -- did the bundle  |
|               | merge them, or fragment?                         |

This module only PLANS the faults. render.py is what writes them into bytes and
records where. Every planted fault ends up in the answer key, so it is
scoreable: the contradiction/supersession counterpart is planted as its own
PlantedFact under `<fact_id>~contra` / `<fact_id>~super` (see facts.py), and an
aliasing fault marks its base fact `fault="aliasing"`.

No LLM, no clock, no unseeded randomness: the RNG is passed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from gen.facts import (
    ALT_CONTRA,
    ALT_SUPER,
    Fact,
    conflicting_value,
    entity_names,
    superseding_value,
)

CONTRADICTION = "contradiction"
SUPERSESSION = "supersession"
ALIASING = "aliasing"
FAULT_KINDS: tuple[str, ...] = (CONTRADICTION, SUPERSESSION, ALIASING)


@dataclass(frozen=True, slots=True)
class Fault:
    fault_id: str
    kind: str
    fact_id: str  # the base fact this fault attaches to
    alt_obj: str | None = None  # the conflicting / superseding value
    alias: str | None = None  # the surface form the subject is written under

    @property
    def alt_fact_id(self) -> str | None:
        """The id the counterpart is planted under, or None for aliasing (which
        adds no second fact -- it renames the subject of the one it has)."""
        if self.kind == CONTRADICTION:
            return self.fact_id + ALT_CONTRA
        if self.kind == SUPERSESSION:
            return self.fact_id + ALT_SUPER
        return None


def plan_faults(
    rng: Random,
    facts: list[Fact],
    n_contradictions: int,
    n_supersessions: int,
    n_aliases: int,
) -> list[Fault]:
    """Attach faults to distinct facts, sampled without replacement.

    Distinctness matters: a fact carrying two faults would make its question
    ambiguous, and an ambiguous question measures the generator, not the
    compiler (WEEK-1.md, "drop unanswerable questions").
    """
    total = n_contradictions + n_supersessions + n_aliases
    if total > len(facts):
        raise ValueError(f"{total} faults requested but only {len(facts)} facts exist")

    names = entity_names(facts)
    picked = [facts[i] for i in rng.sample(range(len(facts)), total)]
    a = n_contradictions
    b = a + n_supersessions
    faults: list[Fault] = []

    for f in picked[:a]:
        faults.append(
            Fault(
                fault_id=f"fault-{len(faults):03d}",
                kind=CONTRADICTION,
                fact_id=f.fact_id,
                alt_obj=conflicting_value(rng, f.predicate, f.obj, f.subject, names),
            )
        )
    for f in picked[a:b]:
        faults.append(
            Fault(
                fault_id=f"fault-{len(faults):03d}",
                kind=SUPERSESSION,
                fact_id=f.fact_id,
                alt_obj=superseding_value(rng, f.predicate, f.obj, f.subject, names),
            )
        )
    for f in picked[b:]:
        faults.append(
            Fault(
                fault_id=f"fault-{len(faults):03d}",
                kind=ALIASING,
                fact_id=f.fact_id,
                alias=rng.choice(f.subject_aliases),
            )
        )
    return faults


def faults_by_fact(faults: list[Fault]) -> dict[str, Fault]:
    return {f.fact_id: f for f in faults}
