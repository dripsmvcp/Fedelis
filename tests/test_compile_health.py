"""The experiment must refuse to turn a compiler/infrastructure failure into a
fake ~100% loss number. These tests pin _check_compile_health, the guard that
distinguishes an ops crash (timeouts) from real blind-compilation fact loss.

Regression for the live failure where every naive-compiler chunk hit
`TimeoutError: timed out`, produced a 0-claim bundle, and would have scored a
fabricated 100% loss that FALSELY CONFIRMS the thesis (WEEK-1.md).
"""
import json

import pytest

import cli


def _write_report(tmp_path, *, chunks, claims, failures):
    (tmp_path / "naive_report.json").write_text(
        json.dumps({"chunks": chunks, "claims": claims, "failures": failures}),
        encoding="utf-8",
    )
    return tmp_path


def test_empty_bundle_from_all_timeouts_aborts(tmp_path):
    _write_report(
        tmp_path,
        chunks=6,
        claims=0,
        failures=[{"reason": "TimeoutError: timed out"} for _ in range(6)],
    )
    with pytest.raises(SystemExit) as ei:
        cli._check_compile_health(tmp_path, "deadbeef")
    msg = str(ei.value)
    assert "EMPTY bundle" in msg
    assert "FALSELY" in msg  # names the exact danger
    assert "transport/timeout" in msg


def test_empty_bundle_from_parse_failures_aborts_with_different_message(tmp_path):
    _write_report(
        tmp_path,
        chunks=4,
        claims=0,
        failures=[{"reason": "no JSON object in response"} for _ in range(4)],
    )
    with pytest.raises(SystemExit) as ei:
        cli._check_compile_health(tmp_path, "s")
    assert "unusable output" in str(ei.value)


def test_transport_dominated_compile_aborts(tmp_path):
    # 3/10 chunks timed out (30% > 20% abort line): measures the box, not the compiler.
    failures = [{"reason": "TimeoutError: timed out"} for _ in range(3)]
    _write_report(tmp_path, chunks=10, claims=14, failures=failures)
    with pytest.raises(SystemExit) as ei:
        cli._check_compile_health(tmp_path, "s")
    assert "measures the environment" in str(ei.value)


def test_healthy_compile_with_a_few_parse_drops_is_fine(tmp_path):
    # The compiler ran, produced claims, and dropped 1 chunk to a parse failure --
    # that is legitimate blind-compiler loss, NOT an abort.
    _write_report(
        tmp_path,
        chunks=8,
        claims=20,
        failures=[{"reason": "no JSON object in response"}],
    )
    health = cli._check_compile_health(tmp_path, "s")
    assert health["claims"] == 20
    assert health["n_infra_failures"] == 0
    assert health["n_parse_failures"] == 1


def test_one_transport_failure_below_line_is_reported_not_aborted(tmp_path):
    # 1/12 timed out (8% < 20%): included, but surfaced as ops bias.
    failures = [{"reason": "URLError: <urlopen error timed out>"}]
    _write_report(tmp_path, chunks=12, claims=30, failures=failures)
    health = cli._check_compile_health(tmp_path, "s")
    assert health["n_infra_failures"] == 1


def test_infra_classifier_splits_transport_from_parse():
    assert cli._is_infra_failure("TimeoutError: timed out")
    assert cli._is_infra_failure("URLError: <urlopen error timed out>")
    assert cli._is_infra_failure("ConnectionResetError: [Errno 104]")
    assert not cli._is_infra_failure("no JSON object in response")
    assert not cli._is_infra_failure("LLMError: unparseable claims list")
