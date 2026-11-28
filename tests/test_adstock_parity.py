"""`geometric_adstock` agrees with pymc-marketing's own evaluated graph."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mmm_synth.transforms import adstock_weights, geometric_adstock

transformers = pytest.importorskip("pymc_marketing.mmm.transformers")
xtensor = pytest.importorskip("pytensor.xtensor")

TOL = 1e-11
rng = np.random.default_rng(5)


def upstream(x, alpha, l_max, normalize):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xt = xtensor.as_xtensor(np.asarray(x, dtype=float), dims=("date",))
        return np.asarray(transformers.geometric_adstock(
            xt, alpha=alpha, l_max=l_max, dim="date", normalize=normalize).eval())


def close(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) / max(1.0, np.max(np.abs(want))) <= TOL


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.45, 0.8, 0.99])
@pytest.mark.parametrize("normalize", [True, False])
def test_impulse_response(alpha, normalize):
    imp = np.zeros(20)
    imp[0] = 1.0
    close(geometric_adstock(imp, alpha, 6, normalize=normalize), upstream(imp, alpha, 6, normalize))


@pytest.mark.parametrize("l_max", [1, 2, 4, 6, 12])
@pytest.mark.parametrize("alpha", [0.03, 0.6, 0.93])
def test_random_series_with_dark_weeks(l_max, alpha):
    x = rng.lognormal(5.0, 1.0, size=120)
    x[rng.random(120) < 0.1] = 0.0
    close(geometric_adstock(x, alpha, l_max), upstream(x, alpha, l_max, True))


def test_vectorised_over_draws_and_channels():
    T, C, N = 40, 3, 6
    x = rng.lognormal(5.0, 1.0, size=(T, C))
    a = rng.beta(1.0, 3.0, size=(N, C))
    want = np.zeros((T, N, C))
    for n in range(N):
        for c in range(C):
            want[:, n, c] = upstream(x[:, c], float(a[n, c]), 6, True)
    close(geometric_adstock(x, a, 6), want)


def test_normalized_kernel_sums_to_one():
    for a in (0.2, 0.6, 0.97):
        assert adstock_weights(a, 6).sum() == pytest.approx(1.0, abs=TOL)
