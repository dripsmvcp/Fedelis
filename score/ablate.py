"""The structure-ablation transform (docs/METRIC-DESIGN.md).

The guard it powers: take a structured bundle that scores well, mechanically
strip it to atoms, and re-score. If the stripped twin scores AS WELL OR
BETTER, the question set does not reward structure -- it cannot distinguish a
compiler from a shredder. That is a benchmark bug, not a compiler result, and
it blocks the board going live.

The twin is "what your receipts alone prove, in an order you did not choose":

    * page prose (`body`) is dropped -- narrative, cross-links, resolution
      notes, everything a compiler wrote BETWEEN the claims;
    * claim TEXT is rebuilt from the claim's receipt quotes. Miner-authored
      claim prose can smuggle the joins and resolutions INTO the atoms ("B,
      which A depends on, times out at 900 ms"), and a shred that preserves it
      compares a bundle to itself. Only corpus-grounded spans survive;
    * page grouping and ordering are dropped -- every claim lands on one flat
      page, shuffled by an RNG seeded from (seed, digest-of-the-atoms). A
      canonical SORT would not do: claim ids are miner-controlled, so ids
      assigned in reading order would carry the curated order straight through
      the shred. The bundle is hash-committed before the seed is drawn
      (SPEC.md §4), so the order is not choosable by either side;
    * a claim with no receipts ablates to NOTHING, consistent with the
      contract that a claim with zero verifying receipts does not exist
      (spec/types.py).

Deterministic: same (pages, seed) -> byte-identical twin. No model anywhere.
The comparison run lives behind `fidelis ablationguard`, because it needs the
frozen reader.
"""

from __future__ import annotations

import hashlib
from random import Random
from typing import Iterable

from spec.okf import Page
from spec.types import Claim, canonical_json

# Not in okf.RESERVED_PAGES, so write_bundle accepts it.
ABLATED_PAGE_PATH = "claims.md"
ABLATED_PAGE_TITLE = "claims"


def _claim_key(c: Claim) -> tuple:
    """A total, content-derived order used as the PRE-shuffle canonical base,
    so the digest -- and therefore the shuffle -- is independent of the page
    layout the claims arrived in."""
    return (
        c.id,
        c.text,
        tuple((r.source, r.start, r.end, r.quote) for r in c.receipts),
    )


def ablate_pages(pages: Iterable[Page], *, seed: str) -> list[Page]:
    """Every receipted claim from every page, atomised onto one prose-free page.

    Returns [] for a bundle with no receipted claims: there is nothing the
    receipts prove, so there is nothing to compare, and an empty list makes
    that unmissable at the call site instead of producing a twin that pretends
    to be comparable.
    """
    atoms: list[Claim] = []
    for c in sorted((c for p in pages for c in p.claims), key=_claim_key):
        if not c.receipts:
            continue
        text = " ".join(r.quote for r in c.receipts).strip()
        if not text:
            continue
        atoms.append(Claim(id=c.id, text=text, receipts=c.receipts))
    if not atoms:
        return []

    digest = hashlib.sha256(
        canonical_json([c.to_json() for c in atoms]).encode("utf-8")
    ).digest()
    rng = Random(int.from_bytes(hashlib.sha256(f"{seed}|ablate|".encode("utf-8") + digest).digest(), "big"))
    rng.shuffle(atoms)

    return [
        Page(
            path=ABLATED_PAGE_PATH,
            title=ABLATED_PAGE_TITLE,
            body="",
            claims=tuple(atoms),
        )
    ]
