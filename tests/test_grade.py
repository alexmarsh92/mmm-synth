"""Grading helpers: exact estimates pass, biased ones fail, coverage counts what it says."""

from __future__ import annotations

import numpy as np
import pytest

from mmm_synth import (EXAMPLE_SPEC, Tolerances, contribution_recovery, generate, grade,
                       interval_coverage, parameter_recovery)

# Example bar for these tests only. Choose your own for a real study.
TOL = Tolerances(param_rel_error={"adstock_alpha": 0.2, "saturation_beta": 0.2},
                 contribution_rel_error=0.2, share_abs_error=0.05, min_weekly_coverage=0.8)


@pytest.fixture(scope="module")
def panel():
    return generate(EXAMPLE_SPEC, seed=4, weeks=52)


def draws_around(true, rel_sd, n=400, bias=0.0, seed=0):
    true = np.asarray(true, dtype=float)
    noise = np.random.default_rng(seed).normal(size=(n,) + true.shape)
    return true * (1.0 + bias) + np.abs(true) * rel_sd * noise


def test_exact_point_estimates_have_zero_error(panel):
    frame, truth = panel
    p = parameter_recovery(truth, {k: v for k, v in truth["params"].items()})
    assert np.allclose(p["rel_error"], 0.0)
    c = contribution_recovery(frame, truth, truth["components"]["channel"])
    assert np.allclose(c["total_rel_error"], 0.0) and np.allclose(c["share_abs_error"], 0.0)
    assert np.allclose(c["true_roi"], c["est_roi"])
    assert grade(p, c, Tolerances(TOL.param_rel_error, 0.2, 0.05, None)).passed


def test_unbiased_draws_pass_and_biased_draws_fail(panel):
    frame, truth = panel
    good = {k: draws_around(truth["params"][k], 0.02) for k in ("adstock_alpha", "saturation_beta")}
    contrib = draws_around(truth["components"]["channel"], 0.02)
    report = grade(parameter_recovery(truth, good), contribution_recovery(frame, truth, contrib), TOL)
    assert report.passed, report.table()

    bad = {k: draws_around(truth["params"][k], 0.02, bias=0.5) for k in good}
    bad_c = draws_around(truth["components"]["channel"], 0.02, bias=0.5)
    report = grade(parameter_recovery(truth, bad), contribution_recovery(frame, truth, bad_c), TOL)
    assert not report.passed
    failed = set(report.table().query("not passed")["name"])
    assert {"adstock_alpha rel error", "contribution rel error", "weekly coverage"} <= failed


def test_coverage_counts_hits():
    true = np.zeros(100)
    assert interval_coverage(true, draws_around(np.ones(100), 0.01) - 1.0, 0.9) == 1.0
    assert interval_coverage(true, draws_around(np.ones(100), 0.01) + 5.0, 0.9) == 0.0
    # well-calibrated draws: about 90% of true values land in the 90% interval
    rng = np.random.default_rng(1)
    centres = rng.normal(size=2000)
    draws = centres + rng.normal(size=(1000, 2000))
    assert interval_coverage(np.zeros(2000), draws, 0.9) == pytest.approx(0.9, abs=0.03)


def test_share_of_a_rescaled_model_is_still_right(panel):
    frame, truth = panel
    c = contribution_recovery(frame, truth, 2.0 * truth["components"]["channel"])
    assert np.allclose(c["total_rel_error"], 1.0)
    assert np.allclose(c["share_abs_error"], 0.0)


def test_refusals(panel):
    frame, truth = panel
    with pytest.raises(KeyError):
        parameter_recovery(truth, {"not_a_param": np.ones(3)})
    with pytest.raises(ValueError):
        parameter_recovery(truth, {"adstock_alpha": np.ones(5)})
    with pytest.raises(ValueError):
        contribution_recovery(frame, truth, np.ones((3, 3)))
    with pytest.raises(ValueError):
        Tolerances({"adstock_alpha": 0.0}, 0.1, 0.1, None)
    point = contribution_recovery(frame, truth, truth["components"]["channel"])
    with pytest.raises(ValueError):
        grade(None, point, TOL)
