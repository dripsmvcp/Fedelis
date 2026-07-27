"""Commit-reveal seeding, SPEC.md §4. The mechanism is DittoBench's (Bittensor
SN118) -- credit it, do not claim it.

The order of operations is the whole point, so state it once, here:

    1. the miner COMMITS: a hash of the bundle, published before anything else
    2. the BEACON is fixed: an on-chain block hash that did not exist at (1)
    3. the SEED is derived from (commitment, beacon) -- so it was chosen by
       nobody, and could have been chosen by nobody
    4. the miner REVEALS the bundle; it either matches the commitment
       byte-for-byte or it is not the committed bundle

A miner who sees the questions before compiling can hill-climb against them
with unlimited offline compute, and the score means nothing. Binding the seed
to a post-commit beacon closes that: at the only moment the bundle could still
be edited, the seed did not exist anywhere in the universe.

Everything here is stdlib hashing over bytes. No clock, no randomness, no
network: `commitment = f(bundle bytes)`, `seed = f(commitment, beacon)`, both
reproducible by a stranger from the published inputs (SPEC.md §5).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["CommitError", "SEED_LENGTH", "bundle_commitment", "derive_seed"]

# Domain separation: a bundle commitment must never collide with any other
# sha256 this repo (or a chain) produces over the same bytes. Versioned so a
# future encoding change is a NEW domain, not a silent reinterpretation.
_COMMIT_DOMAIN = b"fidelis/bundle-commitment/v1"
_SEED_DOMAIN = b"fidelis/seed/v1"

# 64 hex bits of seed. The seed keys a corpus draw, not a signature: collision
# resistance is irrelevant (nothing wins by finding two beacons with one seed),
# and 16 hex chars is what every seed in this repo already looks like.
SEED_LENGTH = 16


class CommitError(ValueError):
    """The commit or reveal inputs are unusable. Refuse loudly: a mechanism
    whose failure mode is a quietly-wrong seed is worse than no mechanism."""


def bundle_commitment(bundle_path: str | Path) -> str:
    """sha256 hex over every byte of every file in the bundle, in a canonical
    encoding: files sorted by POSIX relative path, each framed as
    `path-length NUL path NUL content-length NUL content`.

    The framing is load-bearing. Naive concatenation would let two different
    bundles share a hash by moving bytes across a file boundary, and unframed
    paths would let a rename masquerade as content. Length prefixes make the
    encoding injective: one byte stream, one bundle.
    """
    root = Path(bundle_path)
    if not root.is_dir():
        raise CommitError(f"bundle {root} is not a directory; nothing to commit to.")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise CommitError(
            f"bundle {root} contains no files. A commitment to nothing binds "
            "nothing -- the reveal could be any bundle at all."
        )
    h = hashlib.sha256(_COMMIT_DOMAIN)
    for p in files:
        rel = p.relative_to(root).as_posix().encode("utf-8")
        data = p.read_bytes()
        h.update(str(len(rel)).encode("ascii") + b"\0" + rel + b"\0")
        h.update(str(len(data)).encode("ascii") + b"\0" + data)
    return h.hexdigest()


def _hex(value: str, what: str) -> str:
    v = str(value).strip().lower().removeprefix("0x")
    if not v:
        raise CommitError(f"{what} is empty; the seed would not be bound to it.")
    try:
        bytes.fromhex(v if len(v) % 2 == 0 else "0" + v)
    except ValueError:
        raise CommitError(
            f"{what} {value!r} is not a hex string. Chain block hashes and "
            "bundle commitments are hex; anything else is probably a paste error, "
            "and a mistyped beacon must fail here, not seed a corpus."
        ) from None
    return v


def derive_seed(commitment: str, beacon: str, length: int = SEED_LENGTH) -> str:
    """seed = sha256(domain | commitment | beacon), first `length` hex chars.

    Inputs are case-normalised (chain explorers print either case) and must be
    hex. The commitment binds the miner; the beacon -- an on-chain block hash
    fixed AFTER the commit -- binds time's arrow.
    """
    c = _hex(commitment, "commitment")
    b = _hex(beacon, "beacon")
    h = hashlib.sha256(_SEED_DOMAIN + b"\0" + c.encode("ascii") + b"\0" + b.encode("ascii"))
    return h.hexdigest()[:length]
