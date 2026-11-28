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
    "adstock_weights",
    "geometric_adstock",
    "hill",
    "logistic",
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
