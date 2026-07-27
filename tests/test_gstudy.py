"""gstudy is the check that tells you whether the benchmark is real (DESIGN.md,
Grader hygiene): decompose score variance across systems, seeds and items; if
seed variance swamps system variance the board is noise and cannot discriminate.

The ANOVA here is pinned to numbers computed BY HAND, not to the module's own
output -- a variance decomposition that certifies itself proves nothing. The
worked example (2 systems x 3 seeds):

    A: x=0.60 y=0.64 z=0.62      B: x=0.10 y=0.16 z=0.10

    grand mean 0.37; system means 0.62 / 0.12; seed means 0.35 / 0.40 / 0.36
    MS_system   = 3 * (0.25^2 + 0.25^2) / 1        = 0.375
    MS_seed     = 2 * (0.0004+0.0009+0.0001) / 2   = 0.0014
    MS_residual = 0.0004 / 2                        = 0.0002
    sigma2_residual = 0.0002
    sigma2_system   = (0.375  - 0.0002) / 3 = 0.1249333...
    sigma2_seed     = (0.0014 - 0.0002) / 2 = 0.0006
    Erho2(n=3) = 0.1249333 / (0.1249333 + 0.0002/3)          = 0.9994666...
    Phi(n=3)   = 0.1249333 / (0.1249333 + (0.0006+0.0002)/3) = 0.9978694...
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from score.gstudy import (
    G_THRESHOLD,
    GstudyDesignError,
    g_coefficients,
    gstudy,
    seeds_needed,
    variance_components,
)
from spec.types import canonical_json

ROOT = Path(__file__).resolve().parent.parent

HAND = {
    "A": {"x": 0.60, "y": 0.64, "z": 0.62},
    "B": {"x": 0.10, "y": 0.16, "z": 0.10},
}


# --------------------------------------------------------------------------
# the ANOVA itself
# --------------------------------------------------------------------------


def test_components_match_hand_computed_anova():
    c = variance_components(HAND)
    assert c["residual"] == pytest.approx(0.0002)
    assert c["system"] == pytest.approx(0.3748 / 3)
    assert c["seed"] == pytest.approx(0.0006)


def test_coefficients_match_hand_computed_anova():
    c = variance_components(HAND)
    g = g_coefficients(c, n_seeds=3)
    assert g["e_rho2"] == pytest.approx(0.1249333333 / (0.1249333333 + 0.0002 / 3))
    assert g["phi"] == pytest.approx(0.1249333333 / (0.1249333333 + 0.0008 / 3))


def test_pure_system_signal_is_perfect_discrimination():
    matrix = {"A": {"x": 0.6, "y": 0.6}, "B": {"x": 0.1, "y": 0.1}}
    c = variance_components(matrix)
    assert c["residual"] == pytest.approx(0.0)
    assert c["seed"] == pytest.approx(0.0)
    assert c["system"] > 0.0
    g = g_coefficients(c, n_seeds=2)
    assert g["e_rho2"] == pytest.approx(1.0)
    assert g["phi"] == pytest.approx(1.0)


def test_identical_systems_are_noise():
    # The seeds move the number; the systems do not. A board built on this
    # measurement ranks nothing but the dice.
    matrix = {"A": {"x": 0.2, "y": 0.6}, "B": {"x": 0.2, "y": 0.6}}
    c = variance_components(matrix)
    assert c["system"] == pytest.approx(0.0)
    g = g_coefficients(c, n_seeds=2)
    assert g["e_rho2"] == pytest.approx(0.0)
    assert seeds_needed(c) is None


def test_constant_matrix_yields_zero_discrimination_not_nan():
    # 0/0 must read "cannot demonstrate discrimination", never 1.0 and never NaN.
    matrix = {"A": {"x": 0.5, "y": 0.5}, "B": {"x": 0.5, "y": 0.5}}
    c = variance_components(matrix)
    assert c == {"residual": pytest.approx(0.0), "seed": pytest.approx(0.0),
                 "system": pytest.approx(0.0)}
    g = g_coefficients(c, n_seeds=2)
    assert g["e_rho2"] == 0.0
    assert g["phi"] == 0.0


def test_negative_component_estimates_clip_to_zero():
    # Crossed design where the system means are identical but the cells scream:
    # MS_system = 0 < MS_residual, so the raw estimator goes negative. A negative
    # variance is an estimation artifact and must be reported as 0, not shipped.
    matrix = {"A": {"x": 0.1, "y": 0.5}, "B": {"x": 0.5, "y": 0.1}}
    c = variance_components(matrix)
    assert c["system"] == 0.0
    assert c["seed"] == 0.0
    assert c["residual"] > 0.0


def test_seeds_needed_inverts_the_relative_coefficient():
    c = {"system": 0.001, "seed": 0.0, "residual": 0.01}
    # n' >= (T/(1-T)) * residual/system = 4 * 10 = 40 at the 0.8 threshold.
    assert seeds_needed(c) == 40
    strong = variance_components(HAND)
    assert seeds_needed(strong) == 1


def test_variance_components_rejects_degenerate_designs():
    with pytest.raises(GstudyDesignError):
        variance_components({"A": {"x": 0.1, "y": 0.2}})  # one system
    with pytest.raises(GstudyDesignError):
        variance_components({"A": {"x": 0.1}, "B": {"x": 0.2}})  # one seed
    with pytest.raises(GstudyDesignError):
        variance_components({"A": {"x": 0.1, "y": 0.2}, "B": {"x": 0.1, "z": 0.2}})


# --------------------------------------------------------------------------
# gstudy() over experiment payloads
# --------------------------------------------------------------------------


def _payload(compiler="m1", compress_to=None, losses=None, *, bench_version="1",
             budget=8192, difficulty="easy", docs=6, reader="r1", item_scores=None):
    rows = []
    for seed, loss in losses.items():
        row = {
            "seed": seed,
            "loss": loss,
            "accuracy_raw": 1.0,
            "accuracy_bundle": 1.0 - loss,
            "rejected": None,
        }
        if item_scores is not None:
            row["item_scores"] = item_scores[seed]
        rows.append(row)
    return {
        "bench_version": bench_version,
        "budget": budget,
        "compiler_model": compiler,
        "compress_to": compress_to,
        "difficulty": difficulty,
        "docs": docs,
        "reader_model": reader,
        "seeds": sorted(losses),
        "rows": rows,
    }


STRONG_A = {"x": 0.60, "y": 0.64, "z": 0.62}
STRONG_B = {"x": 0.10, "y": 0.16, "z": 0.10}


def test_gstudy_report_shape_and_verdict():
    report = gstudy([
        _payload("m1", 0.25, STRONG_A),
        _payload("m1", None, STRONG_B),
    ])
    assert report["metric"] == "loss"
    assert report["threshold"] == G_THRESHOLD
    assert report["n_systems"] == 2 and report["n_seeds"] == 3
    assert sorted(report["matrix"]) == sorted(report["systems"])
    assert len(set(report["systems"])) == 2
    assert report["components"]["system"] == pytest.approx(0.3748 / 3)
    assert report["e_rho2"] > G_THRESHOLD
    assert report["verdict"] == "BOARD_DISCRIMINATES"
    assert report["item"] is None  # no per-item scores in these rows
    canonical_json(report)  # the report must serialise canonically, or it cannot be published


def test_gstudy_is_order_independent():
    a = gstudy([_payload("m1", 0.25, STRONG_A), _payload("m1", None, STRONG_B)])
    b = gstudy([_payload("m1", None, STRONG_B), _payload("m1", 0.25, STRONG_A)])
    assert canonical_json(a) == canonical_json(b)


def test_gstudy_verdict_is_noise_when_seeds_swamp_systems():
    report = gstudy([
        _payload("m1", 0.25, {"x": 0.2, "y": 0.6, "z": 0.4}),
        _payload("m1", None, {"x": 0.21, "y": 0.61, "z": 0.38}),
    ])
    assert report["verdict"] == "BOARD_IS_NOISE"
    assert report["e_rho2"] < G_THRESHOLD


def test_gstudy_refuses_invalid_designs():
    with pytest.raises(GstudyDesignError):
        gstudy([_payload("m1", None, STRONG_A)])  # one system is not a comparison
    with pytest.raises(GstudyDesignError):  # seed sets differ: not crossed
        gstudy([_payload("m1", 0.25, STRONG_A),
                _payload("m1", None, {"x": 0.1, "y": 0.2, "w": 0.3})])
    with pytest.raises(GstudyDesignError):  # different corpora entirely
        gstudy([_payload("m1", 0.25, STRONG_A),
                _payload("m1", None, STRONG_B, bench_version="0")])
    with pytest.raises(GstudyDesignError):  # different measurement instrument
        gstudy([_payload("m1", 0.25, STRONG_A),
                _payload("m1", None, STRONG_B, reader="r2")])
    with pytest.raises(GstudyDesignError):  # same system twice
        gstudy([_payload("m1", 0.25, STRONG_A), _payload("m1", 0.25, STRONG_B)])
    rejected = _payload("m1", None, STRONG_B)
    rejected["rows"][0]["rejected"] = "compression_floor"
    with pytest.raises(GstudyDesignError):  # a rejected row has no measured score
        gstudy([_payload("m1", 0.25, STRONG_A), rejected])


def _items(per_seed_losses, k=4, jitter=0.02):
    """Per-item scores whose mean loss equals the row loss, with real spread."""
    out = {}
    for seed, loss in per_seed_losses.items():
        items = {}
        for i in range(k):
            # Symmetric jitter around the row loss keeps the mean exact.
            delta = jitter if i % 2 == 0 else -jitter
            items[f"q{i:04d}"] = {"raw": 1.0, "bundle": 1.0 - (loss + delta)}
        out[seed] = items
    return out


def test_gstudy_item_facet_when_rows_carry_item_scores():
    report = gstudy([
        _payload("m1", 0.25, STRONG_A, item_scores=_items(STRONG_A)),
        _payload("m1", None, STRONG_B, item_scores=_items(STRONG_B)),
    ])
    item = report["item"]
    assert item is not None
    assert item["mean_sampling_variance"] > 0.0
    assert item["share_of_residual"] is None or 0.0 <= item["share_of_residual"] <= 1.0


def test_gstudy_item_facet_absent_unless_every_row_has_items():
    partial = _payload("m1", None, STRONG_B, item_scores=_items(STRONG_B))
    del partial["rows"][0]["item_scores"]
    report = gstudy([_payload("m1", 0.25, STRONG_A, item_scores=_items(STRONG_A)), partial])
    # Half a facet would silently compare cells measured with different error
    # bars; the facet is either estimated everywhere or not reported.
    assert report["item"] is None


# --------------------------------------------------------------------------
# the real, committed results
# --------------------------------------------------------------------------


def test_gstudy_runs_on_the_published_week1_pair():
    files = [
        ROOT / "bench" / "results" / "week1-easy-6docs-4seeds.json",
        ROOT / "bench" / "results" / "week1-compressed-0.25-easy-6docs-4seeds.json",
    ]
    payloads = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    report = gstudy(payloads)
    assert report["n_systems"] == 2 and report["n_seeds"] == 4
    assert 0.0 <= report["e_rho2"] <= 1.0
    # The two conditions sit 0.58 apart with per-condition sigma of 0.02-0.04;
    # if this design reads as noise, the estimator's sign is wrong somewhere.
    assert report["verdict"] == "BOARD_DISCRIMINATES"


# --------------------------------------------------------------------------
# the CLI
# --------------------------------------------------------------------------


def _write(tmp_path, name, payload):
    p = tmp_path / name
    p.write_text(json.dumps(payload), encoding="utf-8")
    return str(p)


def test_cli_gstudy_emits_machine_line_and_exit_zero(tmp_path, capsys):
    import cli

    a = _write(tmp_path, "a.json", _payload("m1", 0.25, STRONG_A))
    b = _write(tmp_path, "b.json", _payload("m1", None, STRONG_B))
    rc = cli.main(["gstudy", a, b])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("GSTUDY_JSON ")
    report = json.loads(out.partition(" ")[2])
    assert report["verdict"] == "BOARD_DISCRIMINATES"


def test_cli_gstudy_exit_one_on_noise(tmp_path, capsys):
    import cli

    a = _write(tmp_path, "a.json", _payload("m1", 0.25, {"x": 0.2, "y": 0.6, "z": 0.4}))
    b = _write(tmp_path, "b.json", _payload("m1", None, {"x": 0.21, "y": 0.61, "z": 0.38}))
    rc = cli.main(["gstudy", a, b])
    assert rc == 1
    assert "BOARD_IS_NOISE" in capsys.readouterr().out


def test_cli_gstudy_exit_two_on_invalid_design(tmp_path, capsys):
    import cli

    a = _write(tmp_path, "a.json", _payload("m1", 0.25, STRONG_A))
    b = _write(tmp_path, "b.json", _payload("m1", None, {"x": 0.1, "q": 0.2, "w": 0.3}))
    rc = cli.main(["gstudy", a, b])
    assert rc == 2
    # Nothing was measured, so no machine line may be emitted for tooling to trust.
    assert "GSTUDY_JSON" not in capsys.readouterr().out


def test_cli_gstudy_writes_out_file(tmp_path, capsys):
    import cli

    a = _write(tmp_path, "a.json", _payload("m1", 0.25, STRONG_A))
    b = _write(tmp_path, "b.json", _payload("m1", None, STRONG_B))
    dest = tmp_path / "res" / "gstudy.json"
    rc = cli.main(["gstudy", a, b, "--out", str(dest)])
    assert rc == 0
    on_disk = dest.read_bytes()
    line = capsys.readouterr().out.partition(" ")[2].strip()
    assert on_disk.decode("utf-8").strip() == line
