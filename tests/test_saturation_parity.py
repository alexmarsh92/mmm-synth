"""`hill` and `logistic` agree with pymc-marketing's own evaluated graph."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mmm_synth.transforms import hill, logistic

transformers = pytest.importorskip("pymc_marketing.mmm.transformers")
xtensor = pytest.importorskip("pytensor.xtensor")

TOL = 1e-11
rng = np.random.default_rng(9)
X_POS = np.concatenate([np.geomspace(1e-3, 50.0, 80), rng.lognormal(0.0, 1.2, size=50)])


def ev(fn, x, **params):
    # Upstream downcasts python-float parameters to float32; float64 numpy scalars keep precision.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xt = xtensor.as_xtensor(np.asarray(x, dtype=float), dims=("x",))
        return np.asarray(fn(xt, **{k: np.float64(v) for k, v in params.items()}).eval())


def close(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) / max(1.0, np.max(np.abs(want))) <= TOL


@pytest.mark.parametrize("slope", [0.5, 1.0, 1.2, 3.0])
@pytest.mark.parametrize("kappa", [0.1, 0.8, 2.0, 10.0])
def test_hill_positive_inputs(slope, kappa):
    close(hill(X_POS, kappa, slope), ev(transformers.hill_function, X_POS, slope=slope, kappa=kappa))


@pytest.mark.parametrize("slope", [0.5, 1.2, 3.0])
def test_hill_is_zero_at_zero(slope):
    zeros = np.zeros(5)
    close(hill(zeros, 1.0, slope), ev(transformers.hill_function, zeros, slope=slope, kappa=1.0))
    assert np.all(hill(zeros, 1.0, slope) == 0.0)


def test_hill_half_saturation_at_kappa():
    assert hill(np.array([2.5]), 2.5, 1.7)[0] == pytest.approx(0.5, abs=1e-15)


@pytest.mark.parametrize("lam", [0.02, 0.3, 1.5, 8.0])
def test_logistic_including_zeros(lam):
    x = np.concatenate([X_POS, np.zeros(8)])
    close(logistic(x, lam), ev(transformers.logistic_saturation, x, lam=lam))
