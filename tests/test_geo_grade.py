"""Geo grading: a perfect estimate scores perfect, a shuffled one fails, and every new truth field is graded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm_synth import (REALISTIC_GEO_SPEC, Tolerances, contribution_recovery, flag_recovery,
                       generate_geo, geo_contribution_recovery, grade, parameter_recovery)

NAMES = REALISTIC_GEO_SPEC.channel_names
TOL = Tolerances(
    param_rel_error={"adstock_alpha": 0.2, "adstock_lam": 0.2, "adstock_theta": 0.2,
                     "saturation_beta": 0.2, "saturation_slope": 0.2},
    contribution_rel_error=0.2, share_abs_error=0.05, min_weekly_coverage=None, min_geo_total_corr=0.9)


@pytest.fixture(scope="module")
def panel():
    return generate_geo(REALISTIC_GEO_SPEC, seed=4)


def perfect_flags(truth):
    ct = truth["channel_truth"]
    return ({n: ct[n]["saturates_within_observed_range"] for n in NAMES},
            {n: ct[n]["caution_warranted"] for n in NAMES})


def full_report(frame, truth, contribution, params, sat, caution):
    return grade(parameter_recovery(truth, params), contribution_recovery(frame, truth, contribution), TOL,
                 flags=flag_recovery(truth, saturates=sat, caution=caution),
                 geo=geo_contribution_recovery(truth, contribution))


def test_perfect_estimate_scores_perfect_at_geo_and_national_resolution(panel):
    frame, truth = panel
    geo_c = truth["components"]["channel"]
    sat, caution = perfect_flags(truth)
    report = full_report(frame, truth, geo_c, dict(truth["params"]), sat, caution)
    assert report.passed, report.table().query("not passed")
    c = contribution_recovery(frame, truth, geo_c)
    assert np.allclose(c["total_rel_error"], 0.0) and np.allclose(c["share_abs_error"], 0.0)
    assert np.allclose(c["true_roi"], c["est_roi"])
    g = geo_contribution_recovery(truth, geo_c)
    assert np.allclose(g["geo_median_abs_rel_error"], 0.0) and np.allclose(g["geo_total_corr"], 1.0)
    nat = contribution_recovery(frame, truth, geo_c.sum(axis=1))  # a national estimate grades the same
    pd.testing.assert_frame_equal(c, nat)


def test_perfect_draws_at_geo_resolution_pass_and_have_full_coverage(panel):
    frame, truth = panel
    noise = np.random.default_rng(0).normal(size=(60,) + truth["components"]["channel"].shape)
    draws = truth["components"]["channel"] * (1.0 + 0.02 * noise)
    c = contribution_recovery(frame, truth, draws)
    assert (c["weekly_coverage"] > 0.8).all() and c["total_rel_error"].abs().max() < 0.05
    assert geo_contribution_recovery(truth, draws)["geo_total_corr"].min() > 0.99


def test_shuffled_estimates_fail(panel):
    frame, truth = panel
    geo_c = truth["components"]["channel"]
    sat, caution = perfect_flags(truth)
    by_channel = geo_c[:, :, [1, 2, 3, 4, 5, 0]]  # contributions credited to the wrong channels
    assert not full_report(frame, truth, by_channel, dict(truth["params"]), sat, caution).passed
    rng = np.random.default_rng(1)
    by_geo = geo_c[:, rng.permutation(geo_c.shape[1]), :]  # right national total, wrong geos
    r = full_report(frame, truth, by_geo, dict(truth["params"]), sat, caution)
    failed = set(r.table().query("not passed")["name"])
    assert failed == {"geo total corr"}, failed  # the national roll-up is still right
    shuffled_params = {k: np.roll(v, 1) for k, v in truth["params"].items()}
    assert not full_report(frame, truth, geo_c, shuffled_params, sat, caution).passed


def test_flags_are_graded_both_ways(panel):
    frame, truth = panel
    sat, caution = perfect_flags(truth)
    f = flag_recovery(truth, saturates=sat, caution=caution)
    assert f["match"].all() and set(f["flag"]) == {"saturates_within_range", "caution"} and len(f) == 12
    # a model that never sees diminishing returns and never cautions
    none = flag_recovery(truth, saturates={n: False for n in NAMES}, caution={n: False for n in NAMES})
    wrong = none.query("not match")
    assert set(wrong.query("flag == 'saturates_within_range'")["channel"]) == {"direct_mail", "search", "video"}
    assert "tv_linear" in set(wrong.query("flag == 'caution'")["channel"])
    contributions = contribution_recovery(frame, truth, truth["components"]["channel"])
    report = grade(None, contributions, TOL, flags=none)
    assert not report.passed
    assert set(report.table().query("not passed")["name"]) == {
        "saturates_within_range flag matches truth", "caution flag matches truth"}
    # sequences work and are positional
    seq = flag_recovery(truth, saturates=[sat[n] for n in NAMES])
    assert seq["match"].all()


def test_not_applicable_parameters_are_skipped_not_graded(panel):
    _, truth = panel
    p = parameter_recovery(truth, {"adstock_alpha": truth["params"]["adstock_alpha"],
                                   "adstock_theta": truth["params"]["adstock_theta"]})
    assert set(p.loc[p["parameter"] == "adstock_alpha", "channel"]) == {
        "tv_linear", "search", "social", "display", "video"}
    assert list(p.loc[p["parameter"] == "adstock_theta", "channel"]) == ["video"]
    assert np.allclose(p["rel_error"], 0.0)


def test_refusals(panel):
    frame, truth = panel
    T, G, C = truth["components"]["channel"].shape
    with pytest.raises(ValueError, match="must be exactly one of"):
        contribution_recovery(frame, truth, np.ones((T, G + 1, C)))
    with pytest.raises(ValueError, match="geo-resolved"):
        geo_contribution_recovery(truth, np.ones((T, C)))
    with pytest.raises(ValueError, match="give"):
        flag_recovery(truth)
    with pytest.raises(ValueError, match="every channel"):
        flag_recovery(truth, saturates={"tv_linear": True})
    with pytest.raises(ValueError, match="one per channel"):
        flag_recovery(truth, caution=[True, False])
    national_truth = {k: v for k, v in truth.items() if k != "channel_truth"}
    with pytest.raises(ValueError, match="channel_truth"):
        flag_recovery(national_truth, caution=[True] * C)
    with pytest.raises(ValueError, match="min_geo_total_corr"):
        Tolerances({"adstock_alpha": 0.1}, 0.1, 0.1, None, min_geo_total_corr=2.0)
