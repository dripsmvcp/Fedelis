"""RESULT_JSON -- the scorer's only output surface.

sparkinfer's convention: the scorer prints one machine-readable line to stdout
and CI parses it to label the PR. No human forms an opinion anywhere in the loop,
which is the point -- a merge gate a maintainer can talk themselves out of is not
a gate.

    RESULT_JSON {"accuracy":0.62,"bench_version":"0",...}

One line, canonical JSON (sorted keys, no spaces). Two runs of the same
(bundle, corpus, seed, bench_version) must produce byte-identical bytes here or
the determinism contract (SPEC.md §5) is broken -- so nothing in this file
formats a float, stamps a time, or iterates an unordered container.
"""

from __future__ import annotations

from pathlib import Path

from spec.types import ScoreResult, canonical_json

__all__ = [
    "RESULT_PREFIX",
    "emit_result_json",
    "print_result",
    "result_filename",
    "write_result",
]

# The token CI greps for. Changing it breaks every downstream parser; it is part
# of the contract, not a log format.
RESULT_PREFIX = "RESULT_JSON"


def emit_result_json(result: ScoreResult) -> str:
    """The result as one line of canonical JSON."""
    return canonical_json(result.to_json())


def print_result(result: ScoreResult) -> None:
    """Print `RESULT_JSON <json>` to stdout. This is what CI reads."""
    print(f"{RESULT_PREFIX} {emit_result_json(result)}")


def result_filename(result: ScoreResult, entrant: str) -> str:
    """bench/results/<bench_version>-<seed>-<entrant>.json -- the append-only
    convention the leaderboard is rendered from (bench/leaderboard.md)."""
    return f"{result.bench_version}-{result.seed}-{entrant}.json"


def write_result(result: ScoreResult, results_dir: str | Path, entrant: str) -> Path:
    """Append one scored run to bench/results/.

    Append-only, including the losses: a benchmark you only run when you win is a
    press release. The file is the RESULT_JSON line's payload verbatim, so the
    table and the file can never disagree about what was measured.
    """
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / result_filename(result, entrant)
    dest.write_bytes((emit_result_json(result) + "\n").encode("utf-8"))
    return dest
