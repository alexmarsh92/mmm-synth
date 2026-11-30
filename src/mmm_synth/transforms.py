"""NumPy reference implementations of the media transforms the generator uses.

They are written from the closed-form definitions rather than imported from any modeling
library, so a panel built with them can grade that library instead of agreeing with it by
construction. `tests/test_adstock_parity.py` and `tests/test_saturation_parity.py` pin each
one to pymc-marketing's own evaluated graph.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "SATURATION_FORMS",
    "FOURIER_PERIOD",
    "ADSTOCK_FORMS",
    "adstock_weights",
    "delayed_weights",
    "weibull_weights",
    "adstock_kernel",
    "kernel_adstock",
    "delayed_adstock",
    "weibull_adstock",
    "geometric_adstock",
    "hill",
    "logistic",
    "logistic_deriv",
    "logistic_lam_from_half_point",
    "LOGISTIC_HALF_RESPONSE",
    "saturate",
    "fourier_features",
]

SATURATION_FORMS: tuple[str, ...] = ("hill", "logistic")
"""The closed set of saturation forms the generator can produce truth for."""

FOURIER_PERIOD = 365.25
"""Days per year used by the yearly Fourier basis."""


def adstock_weights(alpha, l_max: int, *, normalize: bool = True) -> np.ndarray:
    """Geometric kernel `alpha ** lag` for lags 0..l_max-1, broadcast over `alpha`'s shape.

    With `normalize=True` the taps sum to 1, so adstock redistributes spend over time without
    changing its total.
    """
    if int(l_max) < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max!r}")
    a = np.asarray(alpha, dtype=float)
    w = a[..., None] ** np.arange(int(l_max), dtype=float)
    if normalize:
        w = w / w.sum(axis=-1, keepdims=True)
    return w


def geometric_adstock(x, alpha, l_max: int, *, normalize: bool = True) -> np.ndarray:
    """Convolve `x` along axis 0 (time) with the geometric kernel.

    `x` is (T,) or (T, C); `alpha` is a scalar, (C,), or any shape that broadcasts against
    `x`'s trailing axes, so a vector of posterior draws works too. The first `l_max - 1` rows
    see a truncated history; pass real preceding spend (the truth's `carry`) to avoid that.
    """
    xa = np.asarray(x, dtype=float)
    if xa.ndim == 0:
        raise ValueError("x must have a time axis")
    T, B = xa.shape[0], xa.shape[1:]
    w = adstock_weights(alpha, l_max, normalize=normalize)
    tail = np.broadcast_shapes(w.shape[:-1], B)
    xb = np.broadcast_to(xa.reshape((T,) + (1,) * (len(tail) - len(B)) + B), (T,) + tail)
    out = np.zeros((T,) + tail, dtype=float)
    for k in range(int(l_max)):
        out[k:] += xb[: T - k] * w[..., k]
    return out


ADSTOCK_FORMS: tuple[str, ...] = ("geometric", "delayed", "weibull_pdf", "weibull_cdf")
"""The closed set of carryover forms `adstock_kernel` can build."""


def delayed_weights(alpha, theta, l_max: int, *, normalize: bool = True) -> np.ndarray:
    """Delayed kernel `alpha ** ((lag - theta) ** 2)` for lags 0..l_max-1.

    The peak sits at `theta`; `alpha` in [0, 1) sets how fast the weight falls away on either
    side. Broadcasts over the shared shape of `alpha` and `theta`.
    """
    if int(l_max) < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max!r}")
    a, th = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(theta, dtype=float))
    w = a[..., None] ** ((np.arange(int(l_max), dtype=float) - th[..., None]) ** 2)
    if normalize:
        w = w / w.sum(axis=-1, keepdims=True)
    return w


def weibull_weights(lam, k, l_max: int, *, kind: str = "pdf", normalize: bool = True) -> np.ndarray:
    """Weibull kernel for lags 0..l_max-1, `lam` the scale and `k` the shape.

    `kind="pdf"`: the Weibull density at t = 1..l_max, rescaled to run from 0 to 1 (min-max),
    which gives a rise-then-fade for `k > 1`.
    `kind="cdf"`: the running product of the survival function `exp(-(t/lam)**k)` at
    t = 1..l_max-1, started at 1. This is the upstream definition, a cumulative product of
    survival values, not the survival function itself.
    """
    if int(l_max) < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max!r}")
    lam_a, k_a = np.broadcast_arrays(np.asarray(lam, dtype=float), np.asarray(k, dtype=float))
    lam_a, k_a = lam_a[..., None], k_a[..., None]
    if kind == "pdf":
        t = np.arange(int(l_max), dtype=float) + 1.0
        w = (k_a / lam_a) * (t / lam_a) ** (k_a - 1.0) * np.exp(-((t / lam_a) ** k_a))
        lo, hi = w.min(axis=-1, keepdims=True), w.max(axis=-1, keepdims=True)
        w = (w - lo) / (hi - lo)
    elif kind == "cdf":
        t = np.arange(int(l_max) - 1, dtype=float) + 1.0
        surv = np.exp(-((t / lam_a) ** k_a))
        w = np.cumprod(np.concatenate([np.ones(surv.shape[:-1] + (1,)), surv], axis=-1), axis=-1)
    else:
        raise ValueError(f"unknown Weibull kind {kind!r}; the set is ['pdf', 'cdf']")
    if normalize:
        w = w / w.sum(axis=-1, keepdims=True)
    return w


def adstock_kernel(form: str, l_max: int, *, normalize: bool = True, **params) -> np.ndarray:
    """Kernel for one of `ADSTOCK_FORMS`. `geometric` takes `alpha`; `delayed` takes `alpha` and
    `theta`; `weibull_pdf` and `weibull_cdf` take `lam` and `k`. Unknown forms raise."""
    if form == "geometric":
        return adstock_weights(params["alpha"], l_max, normalize=normalize)
    if form == "delayed":
        return delayed_weights(params["alpha"], params["theta"], l_max, normalize=normalize)
    if form in ("weibull_pdf", "weibull_cdf"):
        return weibull_weights(params["lam"], params["k"], l_max, kind=form.split("_")[1],
                               normalize=normalize)
    raise ValueError(f"unknown adstock form {form!r}; the set is {list(ADSTOCK_FORMS)}")


def kernel_adstock(x, w) -> np.ndarray:
    """Convolve `x` along axis 0 (time) with kernel taps `w` (last axis = lag), trailing-only.

    `x` is (T, ...) and `w` is (L,) or any shape whose leading axes broadcast against `x`'s
    trailing axes. The first `L - 1` rows see a truncated history.
    """
    xa = np.asarray(x, dtype=float)
    wa = np.asarray(w, dtype=float)
    if xa.ndim == 0:
        raise ValueError("x must have a time axis")
    T, B = xa.shape[0], xa.shape[1:]
    L = wa.shape[-1]
    tail = np.broadcast_shapes(wa.shape[:-1], B)
    xb = np.broadcast_to(xa.reshape((T,) + (1,) * (len(tail) - len(B)) + B), (T,) + tail)
    out = np.zeros((T,) + tail, dtype=float)
    for k in range(L):
        out[k:] += xb[: T - k] * wa[..., k]
    return out


def delayed_adstock(x, alpha, theta, l_max: int, *, normalize: bool = True) -> np.ndarray:
    """Convolve `x` along time with the delayed kernel (see `delayed_weights`)."""
    return kernel_adstock(x, delayed_weights(alpha, theta, l_max, normalize=normalize))


def weibull_adstock(x, lam, k, l_max: int, *, kind: str = "pdf", normalize: bool = True) -> np.ndarray:
    """Convolve `x` along time with the Weibull kernel (see `weibull_weights`)."""
    return kernel_adstock(x, weibull_weights(lam, k, l_max, kind=kind, normalize=normalize))


def hill(x, kappa, slope) -> np.ndarray:
    """Hill curve `x**s / (kappa**s + x**s)`, 0 at x <= 0 and 0.5 at x == kappa."""
    xa = np.asarray(x, dtype=float)
    k = np.asarray(kappa, dtype=float)
    s = np.asarray(slope, dtype=float)
    num = np.where(xa > 0, xa, 0.0) ** s
    return num / (k**s + num)


def logistic(x, lam) -> np.ndarray:
    """Logistic saturation `(1 - exp(-lam x)) / (1 + exp(-lam x))`, 0 at 0, -> 1 as x grows."""
    xa = np.asarray(x, dtype=float)
    e = np.exp(-np.asarray(lam, dtype=float) * xa)
    return (1.0 - e) / (1.0 + e)


LOGISTIC_HALF_RESPONSE = float(np.log(3.0))
"""`lam * half_point` for the logistic curve: `logistic(x, lam) == 0.5` exactly at `x = ln(3) / lam`."""


def logistic_lam_from_half_point(half_point) -> np.ndarray:
    """The logistic rate whose curve reaches half its ceiling at `half_point`: `ln(3) / half_point`.

    This is the one place the geo generator's mapping between Hill and logistic lives. A Hill channel
    is placed by its half-saturation point `kappa`; a logistic channel is placed by the SAME number
    read as its half-response point, so a market whose half point is 10% above the national one has
    a logistic rate 10% below the national one, exactly as its Hill `kappa` is 10% above.
    """
    return LOGISTIC_HALF_RESPONSE / np.asarray(half_point, dtype=float)


def logistic_deriv(x, lam) -> np.ndarray:
    """d/dx of `logistic(x, lam)`: `2 lam e / (1 + e)**2` with `e = exp(-lam x)`; `lam / 2` at 0."""
    xa = np.asarray(x, dtype=float)
    lamf = np.asarray(lam, dtype=float)
    e = np.exp(-lamf * np.where(xa > 0, xa, 0.0))
    return 2.0 * lamf * e / (1.0 + e) ** 2


def saturate(x, form: str, **params) -> np.ndarray:
    """Dispatch on `form`: `hill` takes `kappa` and `slope`, `logistic` takes `lam`.

    An unknown form raises ValueError rather than falling back to a default curve.
    """
    if form == "hill":
        return hill(x, params["kappa"], params["slope"])
    if form == "logistic":
        return logistic(x, params["lam"])
    raise ValueError(f"unknown saturation form {form!r}; the set is {list(SATURATION_FORMS)}")


def fourier_features(dayofyear, order: int) -> np.ndarray:
    """Yearly Fourier basis, columns `sin(k)` for k=1..order, then `cos(k)` for k=1..order.

    Column order is part of the contract: the truth's `gamma_fourier` is positional against it.
    """
    doy = np.asarray(dayofyear, dtype=float)
    if order <= 0:
        return np.zeros((len(doy), 0))
    sin = [np.sin(2 * np.pi * k * doy / FOURIER_PERIOD) for k in range(1, order + 1)]
    cos = [np.cos(2 * np.pi * k * doy / FOURIER_PERIOD) for k in range(1, order + 1)]
    return np.column_stack(sin + cos)
