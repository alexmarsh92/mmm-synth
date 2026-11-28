"""The adapter's unit conversion is right: its parameters, pushed through this package's own
transforms, reproduce the library's own channel contributions draw for draw."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("pymc_marketing")

from mmm_synth import EXAMPLE_SPEC, generate  # noqa: E402
from mmm_synth.adapters import pymc_marketing as pmm  # noqa: E402
from mmm_synth.transforms import geometric_adstock, logistic  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    warnings.filterwarnings("ignore")
    frame, truth = generate(EXAMPLE_SPEC, seed=2, weeks=40, channels=2, controls=1)
    fit = pmm.fit(frame, truth, draws=20, tune=20, chains=1, seed=2)
    return frame, truth, fit


def test_shapes_follow_the_truth(fitted):
    frame, truth, fit = fitted
    D = fit.channel_contribution.shape[0]
    assert fit.channel_contribution.shape == (D, truth["weeks"], len(truth["channels"]))
    for name in ("adstock_alpha", "saturation_lam", "saturation_beta"):
        assert fit.params[name].shape == (D, len(truth["channels"]))


def test_parameters_in_truth_units_reproduce_the_library_contribution(fitted):
    frame, truth, fit = fitted
    spend = frame[list(truth["channels"])].to_numpy(dtype=float)
    p = fit.params
    for d in range(0, fit.channel_contribution.shape[0], 5):
        ad = geometric_adstock(spend, p["adstock_alpha"][d], truth["l_max"])  # zero-padded, like the library
        ours = p["saturation_beta"][d] * logistic(ad, p["saturation_lam"][d])
        np.testing.assert_allclose(ours, fit.channel_contribution[d], rtol=1e-6, atol=1e-6)


def test_refuses_a_hill_panel():
    frame, truth = generate(EXAMPLE_SPEC, seed=2, weeks=20, form="hill")
    with pytest.raises(ValueError):
        pmm.fit(frame, truth, draws=5, tune=5, chains=1, seed=0)
