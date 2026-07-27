"""The question-mix floor (docs/METRIC-DESIGN.md).

The question set is the metric's conscience: accuracy-per-token rewards a
flashcard deck only if the questions are flashcard-easy. A corpus whose
questions are all single-fact lookups silently mis-ranks compilers, and nobody
can see it from the leaderboard -- so the mix is a GATE, not an accident. A
corpus that fails this check is rejected at the `corpus:` merge gate the same
way a non-reproducible one is.

SCOPE: this gate judges CURATED corpus submissions (a `corpus:` PR choosing a
seed/difficulty/docs configuration for the board). It is never applied to a
live-drawn scoring seed — scoring seeds come from commit–reveal (SPEC.md §4)
and are used as drawn, because a gate that could reject a drawn seed would be
a re-roll channel: whoever controls the retry controls the distribution.
Multihop presence in particular is seed-dependent, and that is acceptable for
corpus selection and unacceptable as a reason to re-draw.

Deterministic and judge-free like everything in the scoring path: counting
strings, comparing fractions.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from gen.faults import ALIASING, CONTRADICTION, SUPERSESSION
from gen.questions import MULTIHOP
from spec.types import Question

LOOKUP = "lookup"

# Every kind that probes something a flashcard deck cannot answer by keeping
# one atom: conflicts to resolve, stale values to retire, names to merge,
# joins to pre-connect.
REQUIRED_KINDS: tuple[str, ...] = (CONTRADICTION, SUPERSESSION, ALIASING, MULTIHOP)

# Floor on the non-lookup fraction. Calibration note: `default` and `hard`
# generated corpora clear this with room; `easy` (a dev knob, 3 faults total)
# is allowed to fail. Tightening the floor is a corpus-gate decision and takes
# a BENCH_VERSION bump, because it changes which corpora are admissible.
MIN_NONLOOKUP_FRACTION = 0.2


def question_mix(questions: Iterable[Question]) -> dict[str, int]:
    """{kind: count}, keys sorted, so the output is canonical-json stable."""
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.kind] = counts.get(q.kind, 0) + 1
    return dict(sorted(counts.items()))


def check_question_mix(
    questions: Sequence[Question],
    *,
    min_nonlookup: float = MIN_NONLOOKUP_FRACTION,
    required: Sequence[str] = REQUIRED_KINDS,
) -> list[str]:
    """Violations, or an empty list if the mix clears the gate.

    Every violation is a sentence a contributor can act on. Returning strings
    rather than raising keeps the caller in charge of severity: `fidelis gen`
    prints them as warnings, the corpus merge gate fails on them.
    """
    qs = list(questions)
    if not qs:
        return ["the corpus has no questions at all; nothing can be measured"]

    mix = question_mix(qs)
    violations: list[str] = []

    for kind in required:
        if not mix.get(kind):
            violations.append(
                f"no {kind} question: the corpus never probes what that kind "
                "measures, so a compiler that fails at it scores the same as one "
                "that does not"
            )

    nonlookup = sum(n for kind, n in mix.items() if kind != LOOKUP)
    fraction = nonlookup / len(qs)
    if fraction < min_nonlookup:
        violations.append(
            f"non-lookup fraction {fraction:.2f} is below the floor "
            f"{min_nonlookup:.2f} ({nonlookup} of {len(qs)} questions); a "
            "lookup-heavy set rewards flashcard decks over knowledge bases"
        )
    return violations
