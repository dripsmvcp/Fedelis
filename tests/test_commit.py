"""Commit-reveal seeding, SPEC.md §4 (DittoBench's mechanism -- credited, not
claimed): the miner commits to a bundle hash BEFORE the seed exists, the seed
is derived from (commitment, beacon) where the beacon is an on-chain block
hash fixed AFTER the commit, and the reveal is checked byte-for-byte.

What the tests pin down is the property the whole mechanism exists for: the
seed is a function of a beacon the miner cannot know at commit time, and the
commitment is a function of every byte in the bundle -- so neither side can be
chosen with knowledge of the other.
"""

from __future__ import annotations

import json

import pytest

from spec.commit import CommitError, bundle_commitment, derive_seed


def _bundle(tmp_path, files: dict[str, bytes]):
    root = tmp_path / "bundle"
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


BASE = {"index.md": b"# t\n", "concepts/a.md": b"alpha\n", "concepts/b.md": b"beta\n"}


# --------------------------------------------------------------------------
# the commitment
# --------------------------------------------------------------------------


def test_commitment_is_deterministic_and_order_free(tmp_path):
    a = _bundle(tmp_path / "one", BASE)
    # Same bytes written in a different order -> same commitment. The hash is
    # over content, not over filesystem enumeration order or mtimes.
    b = _bundle(tmp_path / "two", dict(reversed(list(BASE.items()))))
    assert bundle_commitment(a) == bundle_commitment(a)
    assert bundle_commitment(a) == bundle_commitment(b)
    assert len(bundle_commitment(a)) == 64  # sha256 hex


def test_commitment_sees_every_byte(tmp_path):
    a = bundle_commitment(_bundle(tmp_path / "one", BASE))
    changed = dict(BASE, **{"concepts/b.md": b"beta!\n"})
    assert bundle_commitment(_bundle(tmp_path / "two", changed)) != a


def test_commitment_sees_file_names(tmp_path):
    # Same content under a different name is a DIFFERENT bundle: page paths are
    # reader-visible structure, and a rename must not survive the commitment.
    renamed = {"index.md": BASE["index.md"], "concepts/a.md": BASE["concepts/a.md"],
               "concepts/c.md": BASE["concepts/b.md"]}
    assert (bundle_commitment(_bundle(tmp_path / "one", BASE))
            != bundle_commitment(_bundle(tmp_path / "two", renamed)))


def test_commitment_framing_is_unambiguous(tmp_path):
    # Moving bytes across a file boundary keeps the concatenation identical; if
    # the encoding were naive concatenation these would collide.
    a = _bundle(tmp_path / "one", {"a": b"xy", "b": b"z"})
    b = _bundle(tmp_path / "two", {"a": b"x", "b": b"yz"})
    assert bundle_commitment(a) != bundle_commitment(b)


def test_commitment_refuses_an_empty_or_missing_bundle(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CommitError):
        bundle_commitment(empty)  # a commitment to nothing binds nothing
    with pytest.raises(CommitError):
        bundle_commitment(tmp_path / "nope")


# --------------------------------------------------------------------------
# the seed
# --------------------------------------------------------------------------


def test_seed_is_deterministic_and_hex(tmp_path):
    c = bundle_commitment(_bundle(tmp_path, BASE))
    s = derive_seed(c, "ab" * 32)
    assert s == derive_seed(c, "ab" * 32)
    assert len(s) == 16
    int(s, 16)  # must be hex: it is passed to `fidelis gen --seed`


def test_seed_depends_on_the_beacon():
    # THE anti-gaming property. The beacon is fixed after the commit; a seed
    # that ignored it could be precomputed against with unlimited offline
    # compute (SPEC.md §4).
    c = "aa" * 32
    assert derive_seed(c, "bb" * 32) != derive_seed(c, "cc" * 32)


def test_seed_depends_on_the_commitment():
    assert derive_seed("aa" * 32, "bb" * 32) != derive_seed("dd" * 32, "bb" * 32)


def test_seed_normalises_hex_case():
    # Chain explorers print hashes in either case; the seed must not depend on
    # which one the operator pasted.
    assert derive_seed("AB" * 32, "CD" * 32) == derive_seed("ab" * 32, "cd" * 32)


def test_seed_rejects_non_hex_inputs():
    with pytest.raises(CommitError):
        derive_seed("not-hex!", "bb" * 32)
    with pytest.raises(CommitError):
        derive_seed("aa" * 32, "")


# --------------------------------------------------------------------------
# the CLI: commit, then reveal
# --------------------------------------------------------------------------


def test_cli_commit_emits_the_commitment(tmp_path, capsys):
    import cli

    bundle = _bundle(tmp_path, BASE)
    rc = cli.main(["commit", "--bundle", str(bundle)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("COMMIT_JSON ")
    payload = json.loads(out.partition(" ")[2])
    assert payload["commitment"] == bundle_commitment(bundle)


def test_cli_reveal_derives_the_seed_iff_the_bundle_matches(tmp_path, capsys):
    import cli

    bundle = _bundle(tmp_path, BASE)
    c = bundle_commitment(bundle)
    beacon = "ef" * 32
    rc = cli.main(["reveal", "--bundle", str(bundle), "--commitment", c, "--beacon", beacon])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out.partition(" ")[2])
    assert payload["seed"] == derive_seed(c, beacon)


def test_cli_reveal_refuses_a_swapped_bundle(tmp_path, capsys):
    import cli

    committed = _bundle(tmp_path / "committed", BASE)
    swapped = _bundle(tmp_path / "swapped", dict(BASE, **{"concepts/a.md": b"gamma\n"}))
    rc = cli.main([
        "reveal", "--bundle", str(swapped),
        "--commitment", bundle_commitment(committed), "--beacon", "ef" * 32,
    ])
    assert rc == 1
    # No REVEAL_JSON: a failed reveal must not hand tooling a seed to score with.
    assert "REVEAL_JSON" not in capsys.readouterr().out
