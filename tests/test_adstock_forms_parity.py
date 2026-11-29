"""Delayed and Weibull adstock agree with pymc-marketing's own evaluated graph (graphs only, no sampling).

Pinned to pymc-marketing 1.3.0. The module skips, with the reason below, when it is absent.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mmm_synth.transforms import (ADSTOCK_FORMS, adstock_kernel, delayed_adstock, delayed_weights,
                                  kernel_adstock, weibull_adstock, weibull_weights)

transformers = pytest.importorskip(
    "pymc_marketing.mmm.transformers",
    reason="pymc-marketing (the `pymc` extra) is needed to evaluate upstream's graph")
xtensor = pytest.importorskip("pytensor.xtensor", reason="pytensor.xtensor ships with pymc-marketing 1.3")

TOL = 1e-11
rng = np.random.default_rng(17)


def _xt(x):
    return xtensor.as_xtensor(np.asarray(x, dtype=float), dims=("date",))


def up_delayed(x, alpha, theta, l_max, normalize):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(transformers.delayed_adstock(
            _xt(x), alpha=np.float64(alpha), theta=np.float64(theta), l_max=l_max, dim="date",
            normalize=normalize).eval())


def up_weibull(x, lam, k, l_max, kind, normalize):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(transformers.weibull_adstock(
            _xt(x), lam=np.float64(lam), k=np.float64(k), l_max=l_max, dim="date",
            type=kind.upper(), normalize=normalize).eval())


def close(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) / max(1.0, np.max(np.abs(want))) <= TOL


def impulse(n=24):
    x = np.zeros(n)
    x[0] = 1.0
    return x


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("alpha,theta,l_max", [(0.25, 0, 6), (0.6, 2, 8), (0.75, 5, 12), (0.1, 3, 6),
                                               (0.9, 1.5, 10)])
def test_delayed_impulse_response(alpha, theta, l_max, normalize):
    close(delayed_adstock(impulse(), alpha, theta, l_max, normalize=normalize),
          up_delayed(impulse(), alpha, theta, l_max, normalize))


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("lam,k,l_max", [(4.0, 2.5, 10), (10.0, 1.0, 12), (3.0, 0.8, 8), (20.0, 5.0, 16),
                                         (1.5, 1.5, 6)])
def test_weibull_impulse_response(lam, k, l_max, kind, normalize):
    close(weibull_adstock(impulse(), lam, k, l_max, kind=kind, normalize=normalize),
          up_weibull(impulse(), lam, k, l_max, kind, normalize))


@pytest.mark.parametrize("kind", ["pdf", "cdf"])
def test_weibull_random_series_with_dark_weeks(kind):
    x = rng.lognormal(5.0, 1.0, size=140)
    x[rng.random(140) < 0.25] = 0.0
    close(weibull_adstock(x, 5.0, 2.2, 12, kind=kind), up_weibull(x, 5.0, 2.2, 12, kind, True))


def test_delayed_random_series_with_dark_weeks():
    x = rng.lognormal(5.0, 1.0, size=140)
    x[rng.random(140) < 0.25] = 0.0
    close(delayed_adstock(x, 0.55, 2, 8), up_delayed(x, 0.55, 2, 8, True))


def test_kernel_dispatch_matches_direct_calls_and_refuses_unknown():
    assert set(ADSTOCK_FORMS) == {"geometric", "delayed", "weibull_pdf", "weibull_cdf"}
    np.testing.assert_array_equal(adstock_kernel("delayed", 8, alpha=0.5, theta=2),
                                  delayed_weights(0.5, 2, 8))
    np.testing.assert_array_equal(adstock_kernel("weibull_cdf", 8, lam=3.0, k=1.5),
                                  weibull_weights(3.0, 1.5, 8, kind="cdf"))
    with pytest.raises(ValueError):
        adstock_kernel("exponential", 8, alpha=0.5)
    with pytest.raises(ValueError):
        weibull_weights(3.0, 1.5, 8, kind="sf")


def test_kernel_adstock_vectorises_over_a_channel_axis():
    x = rng.lognormal(3.0, 1.0, size=(30, 4))
    lam = np.array([3.0, 4.0, 5.0, 6.0])
    got = kernel_adstock(x, weibull_weights(lam, 2.0, 9))
    for c in range(4):
        close(got[:, c], weibull_adstock(x[:, c], lam[c], 2.0, 9))
