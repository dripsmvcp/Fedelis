"""Cluster located claims into OKF pages.

Same clustering discipline as the baseline -- bucket by the title the model
gave each chunk, cap the page count, merge overflow into one page rather than
dropping it (dropping would delete knowledge for a bookkeeping reason) -- with
one difference that is the whole point: every claim arriving here carries the
receipts locate pinned for it, and they travel into the page frontmatter.

Deduplication is by claim TEXT, keeping the first occurrence's receipts. Two
chunks often yield the same sentence; showing it to the reader twice costs
tokens (fidelity's denominator) and buys nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from spec.okf import Page
from spec.types import Claim, Receipt


@dataclass(frozen=True, slots=True)
class CitedClaim:
    """A claim that survived locate: text plus at least one receipt that
    verifies by construction. The only kind of claim this compiler emits."""

    text: str
    receipts: tuple[Receipt, ...]


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "page"


def cluster_pages(
    extractions: Sequence[tuple[str, Sequence[CitedClaim]]],
    target_pages: int,
) -> tuple[Page, ...]:
    """(title, claims) per chunk -> capped, deduplicated OKF pages."""
    buckets: dict[str, list[CitedClaim]] = {}
    titles: dict[str, str] = {}
    for title, claims in extractions:
        slug = _slug(title)
        titles.setdefault(slug, title)
        buckets.setdefault(slug, []).extend(claims)

    if not buckets:
        return ()

    order = sorted(buckets, key=lambda s: (-len(buckets[s]), s))
    cap = max(1, target_pages)
    if len(order) > cap:
        kept = order[: max(1, cap - 1)]
        overflow = order[max(1, cap - 1) :]
        spill_slug = "other" if "other" not in kept else "other-topics"
        titles.setdefault(spill_slug, "Other")
        spill: list[CitedClaim] = []
        for slug in overflow:
            spill.extend(buckets[slug])
        buckets = {s: buckets[s] for s in kept}
        buckets[spill_slug] = buckets.get(spill_slug, []) + spill
        order = kept + [spill_slug]

    pages: list[Page] = []
    for slug in order:
        seen: set[str] = set()
        claims: list[Claim] = []
        for cited in buckets[slug]:
            if cited.text in seen:
                continue
            seen.add(cited.text)
            claims.append(
                Claim(
                    id=f"{slug}-{len(claims):04d}",
                    text=cited.text,
                    receipts=cited.receipts,
                )
            )
        if claims:
            # body="" as in the baseline: render_pages already shows claim text
            # to the reader; prose repeating it would bill the same knowledge
            # twice against the token budget.
            pages.append(
                Page(
                    path=f"concepts/{slug}.md",
                    title=titles.get(slug, slug),
                    body="",
                    claims=tuple(claims),
                )
            )

    return tuple(pages)
