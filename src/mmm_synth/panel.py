"""Seeded synthetic MMM panels with known ground truth.

`generate(spec, seed=...)` returns a weekly frame and a `truth` dict holding every parameter
and component the frame was built from, so a model's estimates can be graded against the
values that actually produced the data. On a real panel nobody knows the true coefficients,
so a fit can only be compared with another fit. Here it can be compared with the answer.

The data-generating process, per channel c and week t:

    spend[t, c]     = level[c] * LogNormal(0, spend_dispersion), with an exact count of
                      zero-spend ("dark") weeks per channel
    adstocked[t, c] = geometric_adstock(spend, alpha[c], l_max, normalize=True), computed over
                      `l_max` weeks of real preceding spend (`truth["carry"]`)
    unit[t, c]      = saturate(adstocked, form, ...), in (0, 1)
    channel[t, c]   = beta[c] * unit[t, c]
    mu[t]           = intercept + sum_c channel[t, c] + controls[t] @ gamma_control
                      + fourier(dayofyear[t]) @ gamma_fourier
    y[t]            = mu[t] + Normal(0, sigma),  sigma = noise_ratio * sd(mu)

Every number the process draws from lives in a `PanelSpec`, which the caller passes in.
`EXAMPLE_SPEC` is a neutral illustration, not a calibrated default: spend is in arbitrary
units and the ranges were chosen only so that every channel sits on the curved part of its
response.

The generator needs only numpy and pandas. It never imports a modeling library, so it can
be used to grade one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .transforms import FOURIER_PERIOD, SATURATION_FORMS, fourier_features, geometric_adstock, saturate

__all__ = [
    "Spread",
    "PanelSpec",
    "EXAMPLE_SPEC",
    "DEFAULT_CHANNELS",
    "DATE_COLUMN",
    "INDEX_COLUMN",
    "TARGET_COLUMN",
    "FRAME_SUFFIX",
    "TRUTH_SUFFIX",
    "generate",
    "write",
    "read_truth",
    "read_frame",
]

DATE_COLUMN = "week"
INDEX_COLUMN = "t"
TARGET_COLUMN = "y"
FRAME_SUFFIX = ".panel.csv"
TRUTH_SUFFIX = ".panel.truth.json"
"""Fixed suffixes, so one pair of `.gitignore` globs catches every file `write()` produces."""

DEFAULT_CHANNELS: tuple[str, ...] = ("tv", "search", "social", "display", "video", "audio",
                                     "print", "ooh")
"""Names used when `channels` is given as a count. Pass a sequence of names for anything else."""


@dataclass(frozen=True)
class Spread:
    """Per-channel values spread evenly from `first` to `last`, then jittered.

    For n channels the base is `linspace(first, last, n)` (the midpoint when n == 1), plus
    `(last - first) * jitter * Uniform(-1, 1)` per channel. Spreading rather than sampling
    i.i.d. keeps channels distinguishable; `first > last` is allowed and gives a descending
    spread. A different seed moves every drawn value, not only the noise.
    """

    first: float
    last: float
    jitter: float = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.first) and np.isfinite(self.last)):
            raise ValueError(f"Spread bounds must be finite, got {self}")
        if not 0.0 <= self.jitter < 0.5:
            raise ValueError(f"Spread.jitter must be in [0, 0.5), got {self.jitter!r}")

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        lo, hi = float(self.first), float(self.last)
        base = np.full(n, (lo + hi) / 2.0) if n == 1 else np.linspace(lo, hi, n)
        return base + (hi - lo) * float(self.jitter) * rng.uniform(-1.0, 1.0, n)

    def bounds(self) -> tuple[float, float]:
        """The interval every drawn value is guaranteed to land in."""
        lo, hi = sorted((float(self.first), float(self.last)))
        pad = (hi - lo) * float(self.jitter)
        return lo - pad, hi + pad


@dataclass(frozen=True)
class PanelSpec:
    """Every number the data-generating process draws from. Nothing here has a hidden default.

    Shares (`beta_share`, `gamma_control_share`, `seasonality_share`, `intercept_share`) are
    fractions of `target_level`. `hill_kappa` is a multiple, and `logistic_lam` a divisor, of
    each channel's mean adstocked spend, so the response curvature does not depend on the
    spend units.
    """

    spend_level: Spread
    spend_dispersion: float
    adstock_alpha: Spread
    beta_share: Spread
    hill_slope: Spread
    hill_kappa: Spread
    logistic_lam: Spread
    gamma_control_share: Spread
    seasonality_share: float
    intercept_share: float
    target_level: float
    noise_ratio: float
    dark_fraction: float
    l_max: int
    yearly: int
    start: str = field(default="2023-01-02")

    def __post_init__(self) -> None:
        lo, hi = self.adstock_alpha.bounds()
        if not (0.0 <= lo and hi < 1.0):
            raise ValueError(f"adstock_alpha must stay inside [0, 1), its bounds are {(lo, hi)}")
        for name in ("spend_level", "hill_slope", "hill_kappa", "logistic_lam"):
            if getattr(self, name).bounds()[0] <= 0.0:
                raise ValueError(f"{name} must stay strictly positive, got {getattr(self, name)}")
        if int(self.l_max) < 1:
            raise ValueError(f"l_max must be >= 1, got {self.l_max!r}")
        if int(self.yearly) < 0:
            raise ValueError(f"yearly must be >= 0, got {self.yearly!r}")
        if not 0.0 <= float(self.dark_fraction) < 1.0:
            raise ValueError(f"dark_fraction must be in [0, 1), got {self.dark_fraction!r}")
        if float(self.noise_ratio) < 0.0 or float(self.spend_dispersion) < 0.0:
            raise ValueError("noise_ratio and spend_dispersion must be >= 0")
        if float(self.target_level) <= 0.0:
            raise ValueError(f"target_level must be > 0, got {self.target_level!r}")
        if pd.Timestamp(self.start) is pd.NaT:
            raise ValueError(f"start must be a date, got {self.start!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXAMPLE_SPEC = PanelSpec(
    spend_level=Spread(100.0, 500.0, 0.1),
    spend_dispersion=0.4,
    adstock_alpha=Spread(0.2, 0.7, 0.05),
    beta_share=Spread(0.25, 0.10, 0.1),
    hill_slope=Spread(0.8, 2.0, 0.05),
    hill_kappa=Spread(0.5, 1.5, 0.05),
    logistic_lam=Spread(0.8, 2.0, 0.05),
    gamma_control_share=Spread(0.05, 0.02, 0.1),
    seasonality_share=0.1,
    intercept_share=0.5,
    target_level=1000.0,
    noise_ratio=0.08,
    dark_fraction=0.1,
    l_max=6,
    yearly=2,
)
"""A neutral illustration. Spend is in arbitrary units. Build your own `PanelSpec` for a study."""


def _names(arg: "int | Sequence[str]", *, kind: str, pool: Sequence[str], minimum: int) -> tuple[str, ...]:
    if isinstance(arg, (int, np.integer)):
        n = int(arg)
        if n < minimum:
            raise ValueError(f"{kind} must be >= {minimum}, got {n}")
        return tuple(pool[i] if i < len(pool) else f"{kind[:-1]}_{i + 1}" for i in range(n))
    names = tuple(str(a) for a in arg)
    if len(names) < minimum:
        raise ValueError(f"{kind} must name at least {minimum}, got {names}")
    if len(set(names)) != len(names):
        raise ValueError(f"{kind} names must be unique, got {names}")
    reserved = {DATE_COLUMN, INDEX_COLUMN, TARGET_COLUMN}
    if reserved & set(names):
        raise ValueError(f"{kind} may not use the reserved column names {sorted(reserved)}")
    return names


def generate(
    spec: PanelSpec,
    *,
    seed: int,
    weeks: int = 104,
    channels: "int | Sequence[str]" = 3,
    controls: "int | Sequence[str]" = 1,
    form: str = "logistic",
) -> "tuple[pd.DataFrame, dict[str, Any]]":
    """Return `(frame, truth)` for one seeded draw of `spec`.

    `frame` has columns `week`, `t`, one per channel (spend), one per control (standardised),
    and `y`. `truth` holds the drawn parameters under `params`, the per-week components that
    sum to `mu`, the noise, and the `l_max` weeks of spend that precede the panel (`carry`).
    Same spec and seed give an identical frame and truth.
    """
    if form not in SATURATION_FORMS:
        raise ValueError(f"unknown saturation form {form!r}; the set is {list(SATURATION_FORMS)}")
    T = int(weeks)
    if T < 1:
        raise ValueError(f"weeks must be >= 1, got {weeks!r}")
    ch = _names(channels, kind="channels", pool=DEFAULT_CHANNELS, minimum=1)
    ct = _names(controls, kind="controls", pool=(), minimum=0)
    if set(ch) & set(ct):
        raise ValueError(f"a name is both a channel and a control: {sorted(set(ch) & set(ct))}")
    C, K, L = len(ch), len(ct), int(spec.l_max)
    level_y = float(spec.target_level)

    rng = np.random.default_rng(int(seed))
    full = T + L
    dates = pd.date_range(start=spec.start, periods=full, freq="7D")

    level = spec.spend_level.draw(C, rng)
    spend = rng.lognormal(mean=0.0, sigma=float(spec.spend_dispersion), size=(full, C)) * level
    dark_per_channel = int(round(float(spec.dark_fraction) * T))
    dark_in_carry = int(round(float(spec.dark_fraction) * L))
    for c in range(C):
        spend[L + rng.choice(T, size=dark_per_channel, replace=False), c] = 0.0
        if dark_in_carry:
            spend[rng.choice(L, size=dark_in_carry, replace=False), c] = 0.0

    alpha = spec.adstock_alpha.draw(C, rng)
    ad = geometric_adstock(spend, alpha, L, normalize=True)
    ad_mean = np.where(ad.mean(axis=0) > 0, ad.mean(axis=0), 1.0)
    beta = spec.beta_share.draw(C, rng) * level_y
    if form == "hill":
        slope = spec.hill_slope.draw(C, rng)
        kappa = spec.hill_kappa.draw(C, rng) * ad_mean
        unit = saturate(ad, "hill", kappa=kappa, slope=slope)
        sat_params: dict[str, Any] = {"saturation_kappa": kappa, "saturation_slope": slope}
    else:
        lam = spec.logistic_lam.draw(C, rng) / ad_mean
        unit = saturate(ad, "logistic", lam=lam)
        sat_params = {"saturation_lam": lam}
    channel_contrib = beta * unit

    if K:
        raw = rng.normal(size=(full, K))
        control = (raw - raw.mean(axis=0)) / raw.std(axis=0)
        gamma_control = spec.gamma_control_share.draw(K, rng) * level_y
        control_contrib = control * gamma_control
    else:
        control = np.zeros((full, 0))
        gamma_control = np.zeros(0)
        control_contrib = np.zeros((full, 0))

    doy = np.asarray(dates.day_of_year, dtype=float)
    ff = fourier_features(doy, int(spec.yearly))
    if ff.shape[1]:
        gamma_fourier = (rng.normal(size=ff.shape[1]) * (float(spec.seasonality_share) * level_y)
                         / np.sqrt(ff.shape[1]))
        seasonality = ff @ gamma_fourier
    else:
        gamma_fourier = np.zeros(0)
        seasonality = np.zeros(full)

    intercept = float(spec.intercept_share) * level_y
    mu = intercept + channel_contrib.sum(axis=1) + control_contrib.sum(axis=1) + seasonality
    sigma = float(spec.noise_ratio) * float(np.std(mu[L:]))
    noise = rng.normal(scale=sigma, size=full) if sigma > 0 else np.zeros(full)
    y = mu + noise

    panel = slice(L, full)
    frame = pd.DataFrame({DATE_COLUMN: dates[panel], INDEX_COLUMN: np.arange(T)})
    for i, name in enumerate(ch):
        frame[name] = spend[panel, i]
    for i, name in enumerate(ct):
        frame[name] = control[panel, i]
    frame[TARGET_COLUMN] = y[panel]

    truth: dict[str, Any] = {
        "form": form,
        "seed": int(seed),
        "weeks": T,
        "channels": ch,
        "controls": ct,
        "date_column": DATE_COLUMN,
        "index_column": INDEX_COLUMN,
        "target_column": TARGET_COLUMN,
        "l_max": L,
        "adstock_normalize": True,
        "yearly": int(spec.yearly),
        "fourier_period": FOURIER_PERIOD,
        "target_level": level_y,
        "intercept": intercept,
        "params": {"adstock_alpha": alpha, "saturation_beta": beta, **sat_params},
        "gamma_control": gamma_control,
        "gamma_fourier": gamma_fourier,
        "sigma": sigma,
        "noise_ratio": float(spec.noise_ratio),
        "dark_cells_per_channel": dark_per_channel,
        "dark_cells_in_carry": dark_in_carry,
        "carry": spend[:L, :],
        "carry_weeks": L,
        "components": {
            "base": np.full(T, intercept),
            "channel": channel_contrib[panel, :],
            "control": control_contrib[panel, :],
            "seasonality": np.asarray(seasonality)[panel],
            "unit_response": unit[panel, :],
        },
        "mu": mu[panel],
        "noise": noise[panel],
    }
    return frame, truth


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"truth holds a {type(value).__name__}, which has no faithful JSON form")


def write(stem, *, frame: pd.DataFrame, truth: dict[str, Any]) -> "tuple[Path, Path]":
    """Write `<stem>.panel.csv` and `<stem>.panel.truth.json`, both or neither.

    The truth is serialised before anything touches disk, and a failure on either file removes
    both, so a frame never lands without the truth that explains it.
    """
    stem = Path(stem)
    if stem.name == "":
        raise ValueError(f"{stem!s} names a directory, not a file stem")
    payload = json.dumps(_jsonable(truth), indent=2)
    frame_path = stem.with_name(stem.name + FRAME_SUFFIX)
    truth_path = stem.with_name(stem.name + TRUTH_SUFFIX)
    if stem.parent != Path(""):
        stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        truth_path.write_text(payload, encoding="utf-8")
        frame.to_csv(frame_path, index=False, date_format="%Y-%m-%d")
    except BaseException:
        for path in (frame_path, truth_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return frame_path, truth_path


_ARRAY_KEYS = ("gamma_control", "gamma_fourier", "carry", "mu", "noise")


def read_truth(path) -> dict[str, Any]:
    """Load a truth JSON written by `write()`, turning its numeric lists back into arrays."""
    truth = json.loads(Path(path).read_text(encoding="utf-8"))
    if truth.get("kind") == "geo":
        from .geo import restore_geo_truth

        return restore_geo_truth(truth)
    truth["channels"] = tuple(truth["channels"])
    truth["controls"] = tuple(truth["controls"])
    truth["params"] = {k: np.asarray(v, dtype=float) for k, v in truth["params"].items()}
    for key in _ARRAY_KEYS:
        truth[key] = np.asarray(truth[key], dtype=float)
    truth["components"] = {k: np.asarray(v, dtype=float) for k, v in truth["components"].items()}
    return truth


def read_frame(path, truth: dict[str, Any]) -> pd.DataFrame:
    """Load a frame written by `write()`, parsing its date column."""
    return pd.read_csv(path, parse_dates=[truth["date_column"]])
