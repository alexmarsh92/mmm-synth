"""The default geo panel's truth CAN be recovered, and the answer key says how well.

The oracle (`mmm_synth.oracle`) is least squares handed the true transforms. These tests pin: the
oracle itself (an easy panel is recovered within 2%), the recoverability targets of
`REALISTIC_GEO_SPEC` measured by it, the one planted exception, the grade readings, and that the
old panel is still reachable and unchanged as `STRESS_GEO_SPEC`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mmm_synth
from mmm_synth import (DEFAULT_SEED, MAX_REL_ERROR, MAX_REL_SE, REALISTIC_GEO_SPEC, SEEDS, STRESS_GEO_SPEC,
                       Tolerances, contribution_recovery, generate_geo, grade, oracle_fit, oracle_over_seeds)
from mmm_synth.panel import _jsonable

SPEC = REALISTIC_GEO_SPEC
NAMES = SPEC.channel_names
HARD = [c.name for c in SPEC.channels if c.deliberately_hard]


@pytest.fixture(scope="module")
def default_panel():
    return generate_geo(SPEC, seed=DEFAULT_SEED)


@pytest.fixture(scope="module")
def sweep():
    return oracle_over_seeds(SPEC, SEEDS)


# ---- the oracle ---------------------------------------------------------------------------------


def test_oracle_recovers_a_trivially_easy_panel_within_2_percent():
    """Same design, but almost no noise and none of the things the oracle is not told (geo spread of
    beta, kappa and seasonality, drift, shock, feedback): nothing left to blur it."""
    easy = replace(
        SPEC, noise_cv_floor=0.0005, noise_cv_pop=0.0, beta_geo_sd=0.0, kappa_geo_sd=0.0, drift_sd=0.0, shock_sd=0.0,
        season_geo_sd=0.0, channels=tuple(replace(c, feedback=0.0) for c in SPEC.channels))
    frame, truth = generate_geo(easy, seed=3)
    out = oracle_fit(frame, truth)
    assert (out["oracle_rel_error"].abs() < 0.02).all(), out[["channel", "oracle_rel_error"]]


def test_oracle_is_deterministic_by_seed():
    f1, t1 = generate_geo(SPEC, seed=5)
    f2, t2 = generate_geo(SPEC, seed=5)
    pd.testing.assert_frame_equal(oracle_fit(f1, t1), oracle_fit(f2, t2), check_exact=True)
    assert json.dumps(_jsonable(t1), sort_keys=True) == json.dumps(_jsonable(t2), sort_keys=True)
    _, t3 = generate_geo(SPEC, seed=6)
    assert t1["channel_truth"]["search"]["oracle_rel_error"] != t3["channel_truth"]["search"]["oracle_rel_error"]


def test_oracle_refuses_a_truth_it_cannot_read():
    frame, truth = generate_geo(SPEC, seed=1)
    bad = {k: v for k, v in truth.items() if k != "baseline_family"}
    with pytest.raises(ValueError, match="baseline_family"):
        oracle_fit(frame, bad)


# ---- the targets of the default spec ------------------------------------------------------------


def test_default_seed_has_at_least_five_of_six_channels_recoverable(default_panel):
    _, truth = default_panel
    rec = {n: truth["channel_truth"][n]["recoverable"] for n in NAMES}
    assert sum(rec.values()) >= 5, rec


def test_at_least_four_channels_are_recoverable_on_every_one_of_twelve_seeds(sweep):
    per = sweep[sweep["channel"] != "total"].groupby("channel")["recoverable_this_seed"].apply(
        lambda s: int(s.astype(bool).sum()))
    assert (per == len(SEEDS)).sum() >= 4, per.to_dict()


def test_median_error_rule_holds_for_every_channel_except_the_planted_exception(sweep):
    med = sweep[sweep["channel"] != "total"].groupby("channel")["oracle_rel_error"].apply(lambda s: s.abs().median())
    for n in NAMES:
        if n in HARD:
            assert med[n] > MAX_REL_ERROR, f"{n} is planted as hard but the oracle recovers it: {med[n]:.3f}"
        else:
            assert med[n] <= MAX_REL_ERROR, f"{n}: median |error| {med[n]:.3f}"


def test_total_media_contribution_is_recovered_within_five_percent(default_panel, sweep):
    _, truth = default_panel
    assert abs(truth["summary"]["oracle_total_rel_error"]) <= 0.05
    tot = sweep[sweep["channel"] == "total"]["oracle_rel_error"].abs()
    assert tot.median() <= 0.05 and tot.max() <= 0.06  # the worst of twelve seeds is 5.7%


def test_media_is_a_realistic_share_and_recoverable_channels_clear_the_noise(default_panel):
    _, truth = default_panel
    assert 0.30 <= truth["summary"]["media_share_of_kpi"] <= 0.40
    for n in NAMES:
        k = truth["channel_truth"][n]
        if k["recoverable"]:
            assert k["oracle_se_rel"] <= MAX_REL_SE and abs(k["oracle_rel_error"]) <= MAX_REL_ERROR


def test_exactly_one_planted_exception_flagged_with_its_reason(default_panel):
    _, truth = default_panel
    assert len(HARD) == 1
    k = truth["channel_truth"][HARD[0]]
    assert k["recoverable"] is False and k["recoverable_reason"].startswith("deliberately hard: ")
    assert k["caution_warranted"] and "data_limit" in k["caution_reasons"]
    others = [n for n in NAMES if n not in HARD]
    assert all(truth["channel_truth"][n]["recoverable_reason"].startswith("oracle within") for n in others
               if truth["channel_truth"][n]["recoverable"])


def test_default_spec_keeps_the_realism_that_matters():
    assert (SPEC.geos, SPEC.weeks) == (40, 156)
    assert SPEC.population_spread == 7.0 and SPEC.trend_share > 0 and SPEC.drift_sd > 0
    ch = {c.name: c for c in SPEC.channels}
    assert not ch["tv_linear"].geo_targeted and sum(not c.geo_targeted for c in SPEC.channels) == 1
    assert ch["direct_mail"].form == "weibull_pdf"
    assert all(c.form == "geometric" for n, c in ch.items() if n != "direct_mail")
    assert any(c.step_geo_share > 0 for c in SPEC.channels) and any(c.era_date for c in SPEC.channels)
    assert any(c.feedback > 0 for c in SPEC.channels)
    assert min(c.on_share for c in SPEC.channels) < 0.5 < max(c.on_share for c in SPEC.channels)  # flighted


def test_saturating_and_non_saturating_channels_both_exist(default_panel):
    _, truth = default_panel
    flags = [truth["channel_truth"][n]["saturates_within_observed_range"] for n in NAMES]
    assert any(flags) and not all(flags)


def test_key_states_saturation_basis_and_half_saturation_in_both_units(default_panel):
    _, truth = default_panel
    pop = truth["geo"]["population"]
    for n in NAMES:
        s = truth["channel_truth"][n]["saturation"]
        assert s["basis"] == "per_head" and "per 1000 people" in s["basis_note"].replace("PER 1000 PEOPLE", "per 1000 people")
        assert s["kappa_per_1000_people"] == s["kappa"]
        assert s["kappa_national_weekly_spend"] == pytest.approx(s["kappa"] * pop.sum())
        assert s["kappa_per_geo_week_at_mean_population"] == pytest.approx(s["kappa"] * pop.mean())
    assert "trend" in truth["baseline_family"]["note"] and truth["baseline_family"]["trend"] is True


# ---- the old panel is still reachable, bit for bit ----------------------------------------------

# sha256 over every frame column and the KPI components, taken from v0.2.0's REALISTIC_GEO_SPEC output
V020_DIGEST = {
    1: "cfbf56b0fed43025002820029facf4d7fdbb48fc70f04adc40daa81de6eaca35",
    2: "555270c677446fa52ef0569dd3c6d3e894e830a6058005ddb1fda52c08138b00",
}


def _digest(frame, truth) -> str:
    h = hashlib.sha256()
    for c in frame.columns:
        a = frame[c].to_numpy()
        h.update(c.encode())
        h.update(np.ascontiguousarray(a.astype("U") if a.dtype == object else a).tobytes())
    for k in ("channel", "control", "base", "trend", "drift", "seasonality", "holiday", "shock"):
        h.update(np.ascontiguousarray(truth["components"][k]).tobytes())
    h.update(np.ascontiguousarray(truth["mu"]).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("seed", sorted(V020_DIGEST))
def test_stress_spec_reproduces_the_v020_panel_bit_for_bit(seed):
    frame, truth = generate_geo(STRESS_GEO_SPEC, seed=seed)
    assert _digest(frame, truth) == V020_DIGEST[seed]


def test_the_default_name_now_means_the_recoverable_spec():
    frame, truth = generate_geo(SPEC, seed=1)
    assert _digest(frame, truth) != V020_DIGEST[1]
    assert STRESS_GEO_SPEC is not REALISTIC_GEO_SPEC


def test_the_stress_panel_is_the_hard_one():
    out = oracle_over_seeds(STRESS_GEO_SPEC, (1,))
    rec = out[out["channel"] != "total"]["recoverable_this_seed"].astype(bool)
    assert rec.sum() <= 2  # the oracle cannot recover most of v0.2.0's channels


# ---- grading reports the model beside the oracle ------------------------------------------------

TOL = Tolerances(param_rel_error={}, contribution_rel_error=0.2, share_abs_error=0.05, min_weekly_coverage=None)


def test_grade_reports_model_error_beside_the_oracle_and_names_the_side(default_panel):
    frame, truth = default_panel
    true = truth["components"]["channel"]
    est = true.copy()
    est[:, :, NAMES.index("search")] *= 0.5  # a model fault where the oracle succeeds
    est[:, :, NAMES.index(HARD[0])] *= 3.0  # a miss where nobody can recover
    c = contribution_recovery(frame, truth, est).set_index("channel")
    assert {"oracle_rel_error", "oracle_se_rel", "recoverable", "reading"} <= set(c.columns)
    assert c.loc["search", "total_rel_error"] == pytest.approx(-0.5)
    assert abs(c.loc["search", "oracle_rel_error"]) < 0.15 and c.loc["search", "reading"].startswith("model fault")
    assert c.loc[HARD[0], "reading"].startswith("data limit")
    assert c.loc["tv_linear", "reading"] == "recovered"


def test_a_channel_nobody_can_recover_is_not_graded_on_its_point(default_panel):
    frame, truth = default_panel
    est = truth["components"]["channel"].copy()
    est[:, :, NAMES.index(HARD[0])] *= 3.0
    report = grade(None, contribution_recovery(frame, truth, est), TOL)
    assert report.passed, report.table().query("not passed")
    assert not any(ch == HARD[0] for ch in report.table()["channel"])  # no point check for it
    est2 = truth["components"]["channel"].copy()
    est2[:, :, NAMES.index("search")] *= 0.5
    assert not grade(None, contribution_recovery(frame, truth, est2), TOL).passed


def test_a_non_geo_truth_has_no_oracle_columns():
    from mmm_synth import EXAMPLE_SPEC, generate

    frame, truth = generate(EXAMPLE_SPEC, seed=1)
    c = contribution_recovery(frame, truth, np.asarray(truth["components"]["channel"]))
    assert "oracle_rel_error" not in c.columns


# ---- housekeeping ------------------------------------------------------------------------------


def test_version_is_0_4_0_everywhere():
    root = Path(__file__).resolve().parents[1]
    assert mmm_synth.__version__ == "0.4.0"
    assert 'version = "0.4.0"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "@v0.4.0" in readme and "@v0.1.0" not in readme and "@v0.3.0" not in readme
