"""Tests for the structure-ablation transform (docs/METRIC-DESIGN.md).

The guard: take a structured bundle, mechanically strip it to atoms, and
re-score. If the stripped twin scores as well or better, the question set is
too easy to reward structure, and that is a benchmark bug that blocks the
board.

The twin is "what your receipts alone prove, in an order you did not choose".
Two properties are load-bearing and adversarial, not cosmetic:

  * claim TEXT does not survive -- it is rebuilt from receipt quotes, because
    miner prose can smuggle joins and resolutions into the atoms;
  * claim ORDER does not survive -- a canonical sort would let ids assigned in
    reading order carry the curated order through the shred, so the twin is
    shuffled by an RNG seeded from (seed, digest-of-the-atoms).

These tests cover the TRANSFORM, which must be deterministic and mechanical.
The comparison run needs a reader and lives behind `fidelis ablationguard`.
"""

from __future__ import annotations

from pathlib import Path

from score.ablate import ABLATED_PAGE_PATH, ablate_pages
from spec.okf import Page, read_pages, write_bundle
from spec.types import Claim, Receipt

SEED = "a3f19c0b7e5d4482"


def _claim(cid: str, quote: str, text: str | None = None, start: int = 0) -> Claim:
    return Claim(
        id=cid,
        text=text if text is not None else quote,
        receipts=(Receipt(source="sha256:ab", start=start, end=start + len(quote), quote=quote),),
    )


def _structured() -> list[Page]:
    return [
        Page(path="index.md", title="idx", body="- [a](concepts/a.md)\n"),
        Page(path="log.md", title="log", body="compiled\n"),
        Page(
            path="concepts/a.md",
            title="Service A",
            body="A depends on B. See [B](b.md) for the resolved conflict.",
            claims=(
                _claim("c2", "8443", text="A listens on port 8443", start=10),
                _claim("c1", "Team X", text="A is owned by Team X"),
            ),
        ),
        Page(
            path="concepts/b.md",
            title="Service B",
            body="B supersedes the old timeout; the 450 ms value is retired.",
            claims=(_claim("c3", "900", text="B timeout is 900 ms (which A depends on)", start=99),),
        ),
    ]


def test_ablation_rebuilds_text_from_receipt_quotes() -> None:
    """Miner prose in claim text -- including smuggled joins -- dies with the
    shred. Only the corpus-grounded quote spans survive."""
    (flat,) = ablate_pages(_structured(), seed=SEED)
    assert flat.path == ABLATED_PAGE_PATH
    assert flat.body == ""
    texts = sorted(c.text for c in flat.claims)
    assert texts == ["8443", "900", "Team X"]
    assert not any("depends on" in c.text for c in flat.claims)


def test_ablation_keeps_receipts_and_ids() -> None:
    (flat,) = ablate_pages(_structured(), seed=SEED)
    got = sorted((c.id, c.receipts) for c in flat.claims)
    want = sorted((c.id, c.receipts) for p in _structured() for c in p.claims)
    assert got == want


def test_ablation_is_deterministic_for_the_same_seed() -> None:
    a = ablate_pages(_structured(), seed=SEED)
    b = ablate_pages(_structured(), seed=SEED)
    assert [c.to_json() for c in a[0].claims] == [c.to_json() for c in b[0].claims]


def test_ablation_order_ignores_page_layout() -> None:
    """The shuffle is keyed on (seed, atom digest), not on where claims sat --
    the same claims arriving in different pages/orders produce the SAME twin."""
    a = ablate_pages(_structured(), seed=SEED)
    reordered = [
        Page(path="concepts/z.md", title="z", body="different prose entirely",
             claims=(
                 _claim("c3", "900", text="B timeout is 900 ms (which A depends on)", start=99),
                 _claim("c1", "Team X", text="A is owned by Team X"),
             )),
        Page(path="concepts/y.md", title="y",
             claims=(_claim("c2", "8443", text="A listens on port 8443", start=10),)),
    ]
    b = ablate_pages(reordered, seed=SEED)
    assert [c.to_json() for c in a[0].claims] == [c.to_json() for c in b[0].claims]


def test_ablation_defeats_id_ordering() -> None:
    """A miner who assigns claim ids in reading order must NOT get their curated
    order back from the twin. With enough claims, the seeded shuffle cannot
    coincide with the id order (this is deterministic: same seed, same result)."""
    pages = [
        Page(
            path="concepts/a.md",
            title="a",
            claims=tuple(
                _claim(f"c{i:03d}", f"value-{i:03d}", start=i * 10) for i in range(16)
            ),
        )
    ]
    (flat,) = ablate_pages(pages, seed=SEED)
    ids = [c.id for c in flat.claims]
    assert sorted(ids) == [f"c{i:03d}" for i in range(16)]
    assert ids != sorted(ids), "the twin preserved the curated (id) ordering"


def test_receiptless_claims_ablate_to_nothing() -> None:
    """A claim with zero receipts does not exist (spec/types.py); the twin is
    what the receipts prove, so it contributes nothing."""
    pages = [
        Page(path="concepts/a.md", title="a",
             claims=(Claim(id="c0", text="unreceipted assertion"), _claim("c1", "Team X"))),
    ]
    (flat,) = ablate_pages(pages, seed=SEED)
    assert [c.id for c in flat.claims] == ["c1"]

    only_unreceipted = [
        Page(path="concepts/a.md", title="a", claims=(Claim(id="c0", text="prose"),))
    ]
    assert ablate_pages(only_unreceipted, seed=SEED) == []


def test_ablation_of_empty_bundle_is_empty() -> None:
    assert ablate_pages([Page(path="index.md", title="idx", body="x")], seed=SEED) == []


def test_ablated_bundle_round_trips_through_okf(tmp_path: Path) -> None:
    """The twin must be writable as a real bundle and read back with its claims
    intact -- the guard scores it through the same path as any bundle."""
    out = tmp_path / "ablated"
    write_bundle(out, ablate_pages(_structured(), seed=SEED), title="ablated")
    back = read_pages(out)
    claims = [c for p in back for c in p.claims]
    assert sorted(c.id for c in claims) == ["c1", "c2", "c3"]
