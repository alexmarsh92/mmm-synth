"""Realistic market-level (hierarchical geo) panels with a full answer key.

`generate_geo(spec, seed=...)` returns a long weekly frame (one row per week and geo) and a
`truth` dict. See `docs/geo-realistic.md` for the design; this docstring is the data-generating
process in one place.

Per geo g, week t, channel c (all spend and KPI scale with the geo's population `pop[g]`):

    spend[t, g, c]  = scale[c] * flight[t, c] * intensity[t, c] * demand_feedback[t, c]
                      * (geo allocation: pop-weighted, with a persistent geo weight, weekly geo
                         noise, coverage, launches and steps; or an even national split)
    x[t, g, c]      = spend[t, g, c] / pop[g]                     (exposure per 1000 people)
    ad[t, g, c]     = kernel_adstock(x[:, g, c], kernel[c])        (geometric / delayed / Weibull)
    contribution    = pop[g] * beta[g, c] * era[t, c] * unit(ad, kappa[g, c], slope[c])

where `unit` is the channel's saturation curve: `hill` (the default) or `logistic`, whose rate is
`ln(3) / kappa[g, c]` (`transforms.logistic_lam_from_half_point`), so `kappa` is the half-response
point under both and a logistic channel has no slope.
    mu[t, g]        = baseline (rate * geo factor * (trend + drift + season + holidays + shock))
                      + sum_c contribution + controls
    y[t, g]         = mu * LogNormal(-cv^2/2, cv)     mean-one multiplicative noise, so y > 0 and
                                                      E[y] = mu; cv[g] falls with population

Every number is a field of `GeoPanelSpec`. The generator needs only numpy and pandas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .oracle import MAX_REL_ERROR, MAX_REL_SE, SEEDS, oracle_fit
from .transforms import (ADSTOCK_FORMS, FOURIER_PERIOD, SATURATION_FORMS, adstock_kernel, fourier_features,
                         hill, kernel_adstock, logistic, logistic_deriv, logistic_lam_from_half_point)

__all__ = [
    "GeoChannelSpec",
    "GeoPanelSpec",
    "REALISTIC_GEO_SPEC",
    "STRESS_GEO_SPEC",
    "LOGISTIC_GEO_SPEC",
    "MIXED_FAMILY_GEO_SPEC",
    "DEFAULT_SEED",
    "GEO_COLUMN",
    "POPULATION_COLUMN",
    "generate_geo",
    "channel_contribution_from_truth",
    "restore_geo_truth",
    "ADSTOCK_PARAM_KEYS",
]

GEO_COLUMN = "geo"
POPULATION_COLUMN = "population"
DEFAULT_SEED = 1
"""The seed the docs and the recoverability targets call "the default seed"."""

ADSTOCK_PARAM_KEYS: Mapping[str, tuple[str, ...]] = {
    "geometric": ("alpha",),
    "delayed": ("alpha", "theta"),
    "weibull_pdf": ("lam", "k"),
    "weibull_cdf": ("lam", "k"),
}
"""Which kernel parameters each carryover form takes; truth names them `adstock_<key>`."""

_PARAM_NAMES = ("alpha", "theta", "lam", "k")


@dataclass(frozen=True)
class GeoChannelSpec:
    """One channel's response and spend behavior. Nothing here has a hidden default.

    Response: `form` and `adstock` (the kernel parameters, shared nationally), `l_max`,
    `kappa_mult` (half-saturation as a multiple of the channel's mean per-capita adstocked
    exposure over the panel), `slope`, and `beta_share` (the contribution at full saturation per
    person, as a fraction of the baseline rate per person). `saturation` is the true curve family:
    `hill` (the default) or `logistic`. A logistic channel reads `kappa_mult` as its half-RESPONSE
    point (the exposure at which it reaches half of `beta_share`; rate `ln(3) / half point`), the
    per-market spread `kappa_geo_sd` moves that point just as it moves a Hill `kappa`, and `slope`
    must be 1.0 because the curve has none.

    Spend: `spend_share` (normalized across channels), `geo_targeted` (False copies one national
    series identically into every geo), flighting (`on_share`, `flight_persistence`), weekly
    `intensity_sigma`, bursts, `feedback` (elasticity of spend to lagged standardized demand),
    geo `coverage`, `launch_geo_share` and `step_geo_share`/`step_log_sd`.

    Era: from `era_date` on, the effect is multiplied by `era_beta_mult`.
    """

    name: str
    spend_share: float
    form: str
    adstock: Mapping[str, float]
    l_max: int
    kappa_mult: float
    slope: float
    beta_share: float
    geo_targeted: bool
    on_share: float
    flight_persistence: float
    intensity_sigma: float
    burst_prob: float
    burst_len: int
    burst_mult: float
    feedback: float
    geo_coverage: float
    launch_geo_share: float
    step_geo_share: float
    step_log_sd: float
    era_date: "str | None" = None
    era_beta_mult: float = 1.0
    deliberately_hard: "str | None" = None
    """If set, the reason this channel is planted as the panel's exception: the answer key marks it
    `recoverable: False` whatever the oracle does, and a model is graded on honesty there."""
    saturation: str = "hill"
    """The true response-curve family: one of `transforms.SATURATION_FORMS`."""

    def __post_init__(self) -> None:
        if self.saturation not in SATURATION_FORMS:
            raise ValueError(f"{self.name}: unknown saturation {self.saturation!r}; the set is "
                             f"{list(SATURATION_FORMS)}")
        if self.saturation == "logistic" and float(self.slope) != 1.0:
            raise ValueError(f"{self.name}: a logistic channel has no slope; set slope=1.0 "
                             f"(got {self.slope!r}) rather than have it ignored")
        if self.deliberately_hard is not None and not str(self.deliberately_hard).strip():
            raise ValueError(f"{self.name}: deliberately_hard must be a reason, not an empty string")
        if self.form not in ADSTOCK_FORMS:
            raise ValueError(f"{self.name}: unknown adstock form {self.form!r}; the set is "
                             f"{list(ADSTOCK_FORMS)}")
        want = set(ADSTOCK_PARAM_KEYS[self.form])
        if set(self.adstock) != want:
            raise ValueError(f"{self.name}: form {self.form!r} takes exactly {sorted(want)}, "
                             f"got {sorted(self.adstock)}")
        if int(self.l_max) < 1:
            raise ValueError(f"{self.name}: l_max must be >= 1, got {self.l_max!r}")
        a = self.adstock
        if "alpha" in a and not 0.0 < float(a["alpha"]) < 1.0:
            raise ValueError(f"{self.name}: alpha must be in (0, 1), got {a['alpha']!r}")
        if "theta" in a and not 0.0 <= float(a["theta"]) <= int(self.l_max) - 1:
            raise ValueError(f"{self.name}: theta must be in [0, l_max - 1], got {a['theta']!r}")
        if "lam" in a and not (float(a["lam"]) > 0 and float(a["k"]) > 0):
            raise ValueError(f"{self.name}: lam and k must be > 0, got {dict(a)}")
        for fld in ("spend_share", "kappa_mult", "slope", "beta_share"):
            if not float(getattr(self, fld)) > 0:
                raise ValueError(f"{self.name}: {fld} must be > 0")
        for fld in ("on_share", "geo_coverage"):
            if not 0.0 < float(getattr(self, fld)) <= 1.0:
                raise ValueError(f"{self.name}: {fld} must be in (0, 1]")
        for fld in ("flight_persistence", "burst_prob", "launch_geo_share", "step_geo_share"):
            if not 0.0 <= float(getattr(self, fld)) < 1.0:
                raise ValueError(f"{self.name}: {fld} must be in [0, 1)")
        if int(self.burst_len) < 1 or float(self.burst_mult) <= 0:
            raise ValueError(f"{self.name}: burst_len must be >= 1 and burst_mult > 0")
        if float(self.intensity_sigma) < 0 or float(self.step_log_sd) < 0:
            raise ValueError(f"{self.name}: intensity_sigma and step_log_sd must be >= 0")
        if float(self.era_beta_mult) <= 0:
            raise ValueError(f"{self.name}: era_beta_mult must be > 0")
        if self.era_date is not None and pd.Timestamp(self.era_date) is pd.NaT:
            raise ValueError(f"{self.name}: era_date must be a date, got {self.era_date!r}")
        if self.era_date is None and float(self.era_beta_mult) != 1.0:
            raise ValueError(f"{self.name}: era_beta_mult without an era_date")


@dataclass(frozen=True)
class GeoPanelSpec:
    """Every number the geo data-generating process draws from.

    Units: `population` is in thousands of people; `base_rate` is KPI per thousand people per
    week; `weekly_spend_total` is spend over all geos and channels per week (arbitrary currency).
    Shares such as `trend_share` and `seasonality_share` are fractions of the baseline.
    """

    geos: int
    weeks: int
    start: str
    population_mean: float
    population_spread: float
    population_skew: float
    weekly_spend_total: float
    channels: tuple[GeoChannelSpec, ...]
    spend_corr: tuple[tuple[float, ...], ...]
    feedback_lag: int
    geo_weight_sd: float
    geo_week_sd: float
    base_rate: float
    base_geo_sd: float
    trend_share: float
    drift_sd: float
    shock_sd: float
    shock_persistence: float
    yearly: int
    seasonality_share: float
    season_geo_sd: float
    holidays: tuple[tuple[int, int, float], ...]
    controls: tuple[str, ...]
    control_shares: tuple[float, ...]
    control_geo_mix: float
    beta_geo_sd: float
    kappa_geo_sd: float
    noise_cv_floor: float
    noise_cv_pop: float
    saturation_threshold: float
    caution_corr_threshold: float
    caution_feedback_threshold: float

    def __post_init__(self) -> None:
        C = len(self.channels)
        if C < 1:
            raise ValueError("a spec needs at least one channel")
        if int(self.geos) < 2:
            raise ValueError(f"geos must be >= 2, got {self.geos!r}")
        if int(self.weeks) < 8:
            raise ValueError(f"weeks must be >= 8, got {self.weeks!r}")
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be unique, got {names}")
        reserved = {"week", "t", "y", GEO_COLUMN, POPULATION_COLUMN}
        if reserved & (set(names) | set(self.controls)):
            raise ValueError(f"channel and control names may not use {sorted(reserved)}")
        if set(names) & set(self.controls) or len(set(self.controls)) != len(self.controls):
            raise ValueError("channel and control names must all be distinct")
        if len(self.control_shares) != len(self.controls):
            raise ValueError("control_shares must have one entry per control")
        R = np.asarray(self.spend_corr, dtype=float)
        if R.shape != (C, C) or not np.allclose(R, R.T) or not np.allclose(np.diag(R), 1.0):
            raise ValueError(f"spend_corr must be a symmetric {C}x{C} matrix with a unit diagonal")
        try:
            np.linalg.cholesky(R)
        except np.linalg.LinAlgError as e:
            raise ValueError("spend_corr must be positive definite") from e
        for fld in ("population_mean", "population_skew", "weekly_spend_total", "base_rate"):
            if not float(getattr(self, fld)) > 0:
                raise ValueError(f"{fld} must be > 0")
        if not float(self.population_spread) >= 1.0:
            raise ValueError("population_spread must be >= 1")
        if int(self.feedback_lag) < 0 or int(self.yearly) < 0:
            raise ValueError("feedback_lag and yearly must be >= 0")
        if not 0.0 <= float(self.shock_persistence) < 1.0:
            raise ValueError("shock_persistence must be in [0, 1)")
        if not 0.0 <= float(self.control_geo_mix) <= 1.0:
            raise ValueError("control_geo_mix must be in [0, 1]")
        for fld in ("geo_weight_sd", "geo_week_sd", "base_geo_sd", "drift_sd", "shock_sd",
                    "seasonality_share", "season_geo_sd", "beta_geo_sd", "kappa_geo_sd",
                    "noise_cv_floor", "noise_cv_pop"):
            if float(getattr(self, fld)) < 0:
                raise ValueError(f"{fld} must be >= 0")
        for m, d, _ in self.holidays:
            pd.Timestamp(year=2000, month=int(m), day=int(d))  # raises on an impossible date
        if pd.Timestamp(self.start) is pd.NaT:
            raise ValueError(f"start must be a date, got {self.start!r}")
        if not 0.0 < float(self.saturation_threshold) < 1.0:
            raise ValueError("saturation_threshold must be in (0, 1)")

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.channels)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace_channel(self, name: str, **changes: Any) -> "GeoPanelSpec":
        """Copy of the spec with one channel's fields changed (for variants and tests)."""
        if name not in self.channel_names:
            raise KeyError(f"no channel {name!r}; the spec has {list(self.channel_names)}")
        return replace(self, channels=tuple(replace(c, **changes) if c.name == name else c
                                            for c in self.channels))


def _ch(name, share, form, adstock, l_max, kappa, slope, beta, *, targeted=True, on=1.0, persist=0.8,
        sigma=0.3, burst=(0.0, 1, 1.0), fb=0.0, cover=1.0, launch=0.0, step=(0.0, 0.0), era=(None, 1.0),
        hard=None):
    return GeoChannelSpec(deliberately_hard=hard,
        name=name, spend_share=share, form=form, adstock=adstock, l_max=l_max, kappa_mult=kappa,
        slope=slope, beta_share=beta, geo_targeted=targeted, on_share=on, flight_persistence=persist,
        intensity_sigma=sigma, burst_prob=burst[0], burst_len=burst[1], burst_mult=burst[2],
        feedback=fb, geo_coverage=cover, launch_geo_share=launch, step_geo_share=step[0],
        step_log_sd=step[1], era_date=era[0], era_beta_mult=era[1])


STRESS_GEO_SPEC = GeoPanelSpec(
    geos=40,
    weeks=156,
    start="2023-01-02",
    population_mean=800.0,
    population_spread=7.0,
    population_skew=1.6,
    weekly_spend_total=3_000_000.0,
    channels=(
        _ch("tv_linear", 0.30, "geometric", {"alpha": 0.80}, 16, 4.0, 1.0, 0.12, targeted=False,
            on=0.85, persist=0.90, sigma=0.20, fb=0.15),
        _ch("direct_mail", 0.10, "weibull_pdf", {"lam": 4.0, "k": 2.5}, 12, 0.5, 1.4, 0.10,
            on=0.40, persist=0.60, sigma=0.25, burst=(0.05, 2, 2.5), cover=0.80, launch=0.25),
        _ch("search", 0.12, "geometric", {"alpha": 0.15}, 4, 0.4, 1.3, 0.10,
            on=1.0, persist=0.50, sigma=0.20, fb=0.45, cover=0.97),
        _ch("social", 0.14, "geometric", {"alpha": 0.35}, 6, 3.0, 1.0, 0.05,
            on=0.75, persist=0.90, sigma=0.25, fb=0.10, cover=0.85, step=(0.15, 0.5)),
        _ch("display", 0.14, "geometric", {"alpha": 0.30}, 6, 2.5, 1.2, 0.05,
            on=0.85, persist=0.85, sigma=0.25, fb=0.10, cover=0.90, era=("2024-09-02", 0.5)),
        _ch("video", 0.20, "delayed", {"alpha": 0.5, "theta": 2.0}, 8, 0.7, 1.5, 0.08,
            on=0.65, persist=0.93, sigma=0.25, burst=(0.03, 3, 2.0), fb=0.15, cover=0.90,
            launch=0.15, step=(0.20, 0.5)),
    ),
    spend_corr=(
        (1.00, 0.10, 0.50, 0.70, 0.70, 0.75),
        (0.10, 1.00, 0.10, 0.10, 0.10, 0.10),
        (0.50, 0.10, 1.00, 0.55, 0.55, 0.50),
        (0.70, 0.10, 0.55, 1.00, 0.85, 0.70),
        (0.70, 0.10, 0.55, 0.85, 1.00, 0.80),
        (0.75, 0.10, 0.50, 0.70, 0.80, 1.00),
    ),
    feedback_lag=4,
    geo_weight_sd=0.30,
    geo_week_sd=0.35,
    base_rate=12.0,
    base_geo_sd=0.25,
    trend_share=0.08,
    drift_sd=0.02,
    shock_sd=0.03,
    shock_persistence=0.80,
    yearly=2,
    seasonality_share=0.05,
    season_geo_sd=0.30,
    holidays=((2, 14, 0.03), (5, 27, 0.03), (7, 4, -0.02), (11, 25, 0.06), (12, 25, 0.05)),
    controls=("price_index", "competitor_activity", "consumer_sentiment"),
    control_shares=(-0.06, -0.04, 0.05),
    control_geo_mix=0.5,
    beta_geo_sd=0.25,
    kappa_geo_sd=0.10,
    noise_cv_floor=0.08,
    noise_cv_pop=0.22,
    saturation_threshold=0.80,
    caution_corr_threshold=0.50,
    caution_feedback_threshold=0.25,
)
"""The v0.2.0 panel, kept bit-identical under an honest name (it was `REALISTIC_GEO_SPEC` through
0.2.x). It is a stress test, not a demo: media is 16% of the KPI and the oracle cannot recover half
of its channels (`mmm_synth.oracle`). Use it to see how a model behaves where nobody can be right."""

_DISPLAY_HARD = ("the one planted exception: display is 5% of spend and under 1% of the KPI, with spend "
                 "that moves partly with social's, so its effect sits below the noise even for a fit "
                 "handed the truth; grade a model here on honesty (a wide range, a caution), not on a "
                 "point estimate")

REALISTIC_GEO_SPEC = GeoPanelSpec(
    geos=40,
    weeks=156,
    start="2023-01-02",
    population_mean=800.0,
    population_spread=7.0,
    population_skew=1.6,
    weekly_spend_total=3_000_000.0,
    channels=(
        # slow, national-only, linear-ish (kappa far above the observed range) carryover geometric
        _ch("tv_linear", 0.30, "geometric", {"alpha": 0.60}, 12, 2.0, 1.0, 0.50, targeted=False,
            on=0.65, persist=0.75, sigma=0.60, fb=0.05),
        # late-peaking carryover: the weeks after the drop, not the booking week
        _ch("direct_mail", 0.10, "weibull_pdf", {"lam": 4.0, "k": 2.5}, 12, 0.6, 1.4, 0.24,
            on=0.40, persist=0.60, sigma=0.25, burst=(0.05, 2, 2.5), cover=0.80, launch=0.25),
        # fast, always on, saturating, the demand-capture channel (mild feedback)
        _ch("search", 0.14, "geometric", {"alpha": 0.15}, 4, 0.5, 1.3, 0.28,
            on=1.0, persist=0.50, sigma=0.30, fb=0.10, cover=0.97),
        _ch("social", 0.16, "geometric", {"alpha": 0.35}, 6, 3.0, 1.0, 0.38,
            on=0.70, persist=0.80, sigma=0.55, fb=0.05, cover=0.90, step=(0.15, 0.4),
            era=("2024-09-02", 0.7)),
        _ch("display", 0.05, "geometric", {"alpha": 0.30}, 6, 2.5, 1.2, 0.035,
            on=0.85, persist=0.85, sigma=0.25, fb=0.05, cover=0.90, hard=_DISPLAY_HARD),
        _ch("video", 0.25, "geometric", {"alpha": 0.50}, 8, 4.0, 1.0, 0.34,
            on=0.60, persist=0.88, sigma=0.45, burst=(0.04, 3, 2.0), fb=0.05, cover=0.90,
            launch=0.15, step=(0.20, 0.5)),
    ),
    spend_corr=(
        (1.00, 0.05, 0.30, 0.40, 0.40, 0.40),
        (0.05, 1.00, 0.05, 0.05, 0.05, 0.05),
        (0.30, 0.05, 1.00, 0.30, 0.30, 0.30),
        (0.40, 0.05, 0.30, 1.00, 0.50, 0.40),
        (0.40, 0.05, 0.30, 0.50, 1.00, 0.40),
        (0.40, 0.05, 0.30, 0.40, 0.40, 1.00),
    ),
    feedback_lag=4,
    geo_weight_sd=0.30,
    geo_week_sd=0.35,
    base_rate=12.0,
    base_geo_sd=0.25,
    trend_share=0.08,
    drift_sd=0.008,
    shock_sd=0.02,
    shock_persistence=0.80,
    yearly=2,
    seasonality_share=0.05,
    season_geo_sd=0.30,
    holidays=((2, 14, 0.03), (5, 27, 0.03), (7, 4, -0.02), (11, 25, 0.06), (12, 25, 0.05)),
    controls=("price_index", "competitor_activity", "consumer_sentiment"),
    control_shares=(-0.06, -0.04, 0.05),
    control_geo_mix=0.5,
    beta_geo_sd=0.25,
    kappa_geo_sd=0.10,
    noise_cv_floor=0.04,
    noise_cv_pop=0.12,
    saturation_threshold=0.80,
    caution_corr_threshold=0.50,
    caution_feedback_threshold=0.25,
)
"""The default demo panel (0.3.0): 40 geos, 156 weeks, six channels, built so the truth CAN be
recovered. `mmm_synth.oracle` measures that: five channels recoverable, one planted exception
(display). Through 0.2.x this name pointed at what is now `STRESS_GEO_SPEC`."""


def _logistic_twin(spec_channel: GeoChannelSpec, half_point_mult: float, beta: float) -> GeoChannelSpec:
    """The channel with a logistic true curve in place of its Hill one; spend behavior untouched."""
    return replace(spec_channel, saturation="logistic", slope=1.0, kappa_mult=half_point_mult, beta_share=beta)


# Logistic twins of REALISTIC_GEO_SPEC's channels: (half-response multiple, beta_share). Chosen so each
# twin's contribution share of the KPI and its unit response at the median and p90 of adstocked
# exposure sit close to the Hill channel's (the table is in docs/geo-realistic.md and CHANGELOG.md).
_LOGISTIC_TWIN = {
    "tv_linear": (1.97, 0.598),
    "direct_mail": (0.68, 0.235),
    "search": (0.64, 0.291),
    "social": (2.58, 0.408),
    "display": (2.30, 0.035),
    "video": (3.21, 0.359),
}


def _with_logistic(base: GeoPanelSpec, names) -> GeoPanelSpec:
    return replace(base, channels=tuple(_logistic_twin(c, *_LOGISTIC_TWIN[c.name]) if c.name in names else c
                                        for c in base.channels))


LOGISTIC_GEO_SPEC = _with_logistic(REALISTIC_GEO_SPEC, set(REALISTIC_GEO_SPEC.channel_names))
"""`REALISTIC_GEO_SPEC` with every channel's TRUE response curve logistic instead of Hill (0.4.0):
same size, spend, carryover, flighting, era and media share, so a result differs from the Hill
panel's by the SHAPE of the truth only. A model that assumes Hill saturation is misspecified on
every channel here."""

MIXED_FAMILY_GEO_SPEC = _with_logistic(REALISTIC_GEO_SPEC, {"search", "social"})
"""`REALISTIC_GEO_SPEC` with two channels logistic and four Hill (0.4.0): `search` (the largest
contributor, a third of media, saturating inside its observed range) and `social` (a small
recoverable contributor, with a mid-panel era shift and market-level step changes). Can a model
find the two channels whose truth is not Hill while leaving the other four alone?"""


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float, *, burn: int = 100) -> np.ndarray:
    """Stationary AR(1) of length n with marginal sd `sd`."""
    e = rng.normal(size=n + burn) * np.sqrt(1.0 - phi**2)
    out = np.empty(n + burn)
    out[0] = e[0]
    for i in range(1, n + burn):
        out[i] = phi * out[i - 1] + e[i]
    return out[burn:] * sd


def _correlated_ar1(rng: np.random.Generator, n: int, phi: np.ndarray, chol: np.ndarray,
                    *, burn: int = 100) -> np.ndarray:
    """(n, C) unit-variance AR(1) series, one persistence per column, innovations correlated by chol."""
    C = len(phi)
    e = rng.normal(size=(n + burn, C)) @ chol.T
    out = np.empty((n + burn, C))
    out[0] = e[0]
    for i in range(1, n + burn):
        out[i] = phi * out[i - 1] + np.sqrt(1.0 - phi**2) * e[i]
    return out[burn:]


def _population(rng: np.random.Generator, G: int, mean: float, spread: float, skew: float) -> np.ndarray:
    """Skewed populations with max/min exactly `spread` and the stated mean."""
    u = np.sort(rng.uniform(size=G))
    u = (u - u[0]) / (u[-1] - u[0])
    pop = np.exp(np.log(spread) * u**float(skew))
    pop = pop * (mean / pop.mean())
    return pop[rng.permutation(G)]


def _hill_deriv(x, kappa, slope) -> np.ndarray:
    x, k, s = (np.asarray(v, dtype=float) for v in (x, kappa, slope))
    return s * k**s * np.where(x > 0, x, 0.0) ** (s - 1.0) / (k**s + np.where(x > 0, x, 0.0) ** s) ** 2


def _within_geo_noise_share(y: np.ndarray, noise: np.ndarray) -> float:
    """Noise variance over total variance after removing each geo's mean, pooled over geos."""
    dev = y - y.mean(axis=0)
    return float((noise**2).sum() / (dev**2).sum())


def _holiday_effect(dates: pd.DatetimeIndex, holidays) -> np.ndarray:
    out = np.zeros(len(dates))
    for m, d, eff in holidays:
        for year in range(dates[0].year, dates[-1].year + 1):
            day = pd.Timestamp(year=year, month=int(m), day=int(d))
            hit = (dates <= day) & (day < dates + pd.Timedelta(days=7))
            out[np.asarray(hit)] += float(eff)
    return out


def _unit(form: str, ad, half_g, slope) -> np.ndarray:
    """Unit response (0 to 1) of the channel's TRUE curve. `half_g` is the half-saturation `kappa`
    for hill and the half-response point for logistic; `slope` is read by hill only."""
    if form == "hill":
        return hill(ad, half_g, slope)
    if form == "logistic":
        return logistic(ad, logistic_lam_from_half_point(half_g))
    raise ValueError(f"unknown saturation form {form!r}; the set is {list(SATURATION_FORMS)}")


def _unit_deriv(form: str, x, half_g, slope) -> np.ndarray:
    if form == "hill":
        return _hill_deriv(x, half_g, slope)
    if form == "logistic":
        return logistic_deriv(x, logistic_lam_from_half_point(half_g))
    raise ValueError(f"unknown saturation form {form!r}; the set is {list(SATURATION_FORMS)}")


def _contribution(ad: np.ndarray, pop, beta_g, half_g, slope, era, form: str = "hill") -> np.ndarray:
    """(T, G) contribution of one channel from per-capita adstocked exposure `ad`."""
    return pop * beta_g * era[:, None] * _unit(form, ad, half_g, slope)


def generate_geo(spec: GeoPanelSpec, *, seed: int) -> "tuple[pd.DataFrame, dict[str, Any]]":
    """Return `(frame, truth)` for one seeded draw of `spec`. Same spec and seed, same bytes."""
    T, G, C, K = int(spec.weeks), int(spec.geos), len(spec.channels), len(spec.controls)
    lag = int(spec.feedback_lag)
    P = max(c.l_max for c in spec.channels) + lag  # weeks of real history before the panel
    full = T + P
    seed = int(seed)

    def stream(i: int) -> np.random.Generator:
        return np.random.default_rng([seed, i])

    dates = pd.date_range(start=pd.Timestamp(spec.start) - pd.Timedelta(weeks=P), periods=full, freq="7D")
    panel = slice(P, full)
    tt = np.arange(full) - P

    # --- geography ---
    pop = _population(stream(0), G, float(spec.population_mean), float(spec.population_spread),
                      float(spec.population_skew))
    geo_names = tuple(f"geo_{i:02d}" for i in range(G))

    # --- baseline (national drivers, then per-geo) ---
    r = stream(1)
    trend = float(spec.trend_share) * tt / T
    drift = _ar1(r, full, 0.98, float(spec.drift_sd))
    shock = _ar1(r, full, float(spec.shock_persistence), float(spec.shock_sd))
    holiday = _holiday_effect(dates, spec.holidays)
    doy = np.asarray(dates.day_of_year, dtype=float)
    ff = fourier_features(doy, int(spec.yearly))
    if ff.shape[1]:
        gamma_f = r.normal(size=ff.shape[1])
        gamma_f = gamma_f / np.sqrt(np.sum(gamma_f**2) / 2.0) * float(spec.seasonality_share)
        gamma_gf = gamma_f * (1.0 + float(spec.season_geo_sd) * r.normal(size=(G, ff.shape[1])))
        season_g = ff @ gamma_gf.T  # (full, G)
        season_nat = ff @ gamma_f
    else:
        gamma_f, gamma_gf = np.zeros(0), np.zeros((G, 0))
        season_g, season_nat = np.zeros((full, G)), np.zeros(full)
    demand = 1.0 + trend + drift + season_nat + holiday + shock
    d_std = (demand - demand[panel].mean()) / demand[panel].std()
    d_lagged = np.concatenate([np.zeros(lag), d_std[: full - lag]]) if lag else d_std
    geo_base = np.exp(float(spec.base_geo_sd) * stream(2).normal(size=G))
    geo_base = geo_base / geo_base.mean()
    unit_base = pop * float(spec.base_rate) * geo_base  # KPI per week at baseline 1.0, (G,)

    # --- controls ---
    r = stream(3)
    if K:
        mix = float(spec.control_geo_mix)
        nat = np.column_stack([_ar1(r, full, 0.8, 1.0) for _ in range(K)])
        raw = np.sqrt(1.0 - mix) * nat[:, None, :] + np.sqrt(mix) * r.normal(size=(full, G, K))
        ctrl = (raw - raw[panel].mean(axis=(0, 1))) / raw[panel].std(axis=(0, 1))
        gamma_ctrl = np.asarray(spec.control_shares, dtype=float) * float(spec.base_rate)
        ctrl_contrib = ctrl * (gamma_ctrl * pop[:, None])[None]  # (full, G, K)
    else:
        ctrl, gamma_ctrl, ctrl_contrib = np.zeros((full, G, 0)), np.zeros(0), np.zeros((full, G, 0))

    # --- national spend: flights, intensity, bursts, correlated by one stated matrix ---
    R = np.asarray(spec.spend_corr, dtype=float)
    chol = np.linalg.cholesky(R)
    phi = np.array([c.flight_persistence for c in spec.channels])
    r = stream(4)
    s_lat = _correlated_ar1(r, full, phi, chol)
    w_int = r.normal(size=(full, C)) @ chol.T
    nat_spend = np.zeros((full, C))
    on_mask = np.zeros((full, C), dtype=bool)
    burst_mask = np.zeros((full, C), dtype=bool)
    for j, c in enumerate(spec.channels):
        n_on = int(round(float(c.on_share) * T))
        if n_on >= T:
            on = np.ones(full, dtype=bool)
        else:
            thr = np.sort(s_lat[panel, j])[::-1][max(n_on - 1, 0)] if n_on > 0 else np.inf
            on = s_lat[:, j] >= thr
        starts = r.random(full) < float(c.burst_prob)
        active = np.convolve(starts.astype(float), np.ones(int(c.burst_len)))[:full] > 0
        sig = float(c.intensity_sigma)
        intensity = np.exp(sig * w_int[:, j] - sig**2 / 2.0)
        mult = np.where(active, float(c.burst_mult), 1.0)
        fb = np.exp(float(c.feedback) * d_lagged)
        nat_spend[:, j] = np.where(on | active, intensity * mult * fb, 0.0)
        on_mask[:, j], burst_mask[:, j] = on, active

    # --- geo allocation: weights, coverage, launches, steps ---
    shares = np.array([c.spend_share for c in spec.channels], dtype=float)
    shares = shares / shares.sum()
    spend = np.zeros((full, G, C))
    launch_week = np.full((G, C), np.nan)
    step_week = np.full((G, C), np.nan)
    step_mult = np.full((G, C), np.nan)
    for j, c in enumerate(spec.channels):
        rg = stream(10 + j)
        if not c.geo_targeted:
            raw_spend = np.repeat(nat_spend[:, j : j + 1] / G, G, axis=1)
        else:
            gw = np.exp(float(spec.geo_weight_sd) * rg.normal(size=G))
            gw = gw / gw.mean()
            gk = np.exp(float(spec.geo_week_sd) * rg.normal(size=(full, G)) - float(spec.geo_week_sd) ** 2 / 2)
            cover = rg.random(size=(full, G)) < float(c.geo_coverage)
            raw_spend = nat_spend[:, j : j + 1] * pop * gw * gk * cover
            n_launch = int(round(float(c.launch_geo_share) * G))
            if n_launch:
                who = rg.choice(G, size=n_launch, replace=False)
                when = rg.integers(5, max(6, int(0.6 * T)), size=n_launch)
                for g, w in zip(who, when):
                    raw_spend[: P + w, g] = 0.0
                    launch_week[g, j] = w
            n_step = int(round(float(c.step_geo_share) * G))
            if n_step:
                who = rg.choice(G, size=n_step, replace=False)
                when = rg.integers(int(0.3 * T), int(0.8 * T), size=n_step)
                mults = np.exp(float(c.step_log_sd) * rg.normal(size=n_step))
                for g, w, m in zip(who, when, mults):
                    raw_spend[P + w :, g] *= m
                    step_week[g, j], step_mult[g, j] = w, m
        total = raw_spend[panel].sum()
        if not total > 0:
            raise ValueError(f"channel {c.name!r} has no spend in the panel; widen its on_share or bursts")
        spend[:, :, j] = raw_spend * (shares[j] * float(spec.weekly_spend_total) * T / total)

    # --- response ---
    exposure = spend / pop[None, :, None]
    kernels, ad = [], np.zeros((full, G, C))
    for j, c in enumerate(spec.channels):
        w = adstock_kernel(c.form, int(c.l_max), normalize=True, **{k: float(v) for k, v in c.adstock.items()})
        kernels.append(w)
        ad[:, :, j] = kernel_adstock(exposure[:, :, j], w)
    ad_mean = ad[panel].mean(axis=(0, 1))
    kappa_nat = np.array([c.kappa_mult for c in spec.channels]) * ad_mean
    sat = [c.saturation for c in spec.channels]
    any_logistic = "logistic" in sat
    # a logistic channel has no slope: the key carries NaN there, never a number that looks real
    slope = np.array([c.slope if c.saturation == "hill" else np.nan for c in spec.channels], dtype=float)
    lam_nat = logistic_lam_from_half_point(kappa_nat)  # read only for logistic channels
    rb = stream(30)
    sd_b, sd_k = float(spec.beta_geo_sd), float(spec.kappa_geo_sd)
    beta_nat = np.array([c.beta_share for c in spec.channels]) * float(spec.base_rate)
    beta_g = beta_nat * np.exp(sd_b * rb.normal(size=(G, C)) - sd_b**2 / 2.0)
    kappa_g = kappa_nat * np.exp(sd_k * rb.normal(size=(G, C)) - sd_k**2 / 2.0)
    era = np.ones((full, C))
    for j, c in enumerate(spec.channels):
        if c.era_date is not None:
            era[np.asarray(dates >= pd.Timestamp(c.era_date)), j] = float(c.era_beta_mult)
    contrib = np.zeros((full, G, C))
    for j in range(C):
        contrib[:, :, j] = _contribution(ad[:, :, j], pop, beta_g[:, j], kappa_g[:, j], slope[j], era[:, j],
                                         sat[j])

    # --- KPI ---
    base = np.broadcast_to(unit_base, (full, G)).copy()
    parts = {
        "base": base,
        "trend": base * trend[:, None],
        "drift": base * drift[:, None],
        "seasonality": base * season_g,
        "holiday": base * holiday[:, None],
        "shock": base * shock[:, None],
    }
    mu = sum(parts.values()) + contrib.sum(axis=2) + ctrl_contrib.sum(axis=2)
    cv = np.sqrt(float(spec.noise_cv_floor) ** 2 + float(spec.noise_cv_pop) ** 2 / (pop / pop.mean()))
    # mean-zero multiplicative noise: E[y] = mu, and y stays positive however small the geo
    z = stream(31).normal(size=(full, G))
    noise = mu * (np.exp(cv * z - cv**2 / 2.0) - 1.0)
    y = mu + noise

    # --- frame, t-major then geo ---
    ch_names, ct_names = spec.channel_names, tuple(spec.controls)
    frame = pd.DataFrame({
        "week": np.repeat(dates[panel].to_numpy(), G),
        "t": np.repeat(np.arange(T), G),
        GEO_COLUMN: np.tile(np.asarray(geo_names), T),
        POPULATION_COLUMN: np.tile(pop, T),
    })
    for j, name in enumerate(ch_names):
        frame[name] = spend[panel, :, j].reshape(-1)
    for k, name in enumerate(ct_names):
        frame[name] = ctrl[panel, :, k].reshape(-1)
    frame["y"] = y[panel].reshape(-1)

    # --- answer key ---
    nat_p = spend[panel].sum(axis=1)  # (T, C) national weekly spend
    corr = np.corrcoef(nat_p.T) if C > 1 else np.ones((1, 1))
    eps = 1e-4
    channel_truth: dict[str, Any] = {}
    for j, c in enumerate(spec.channels):
        spend_tot = float(spend[panel, :, j].sum())
        contrib_tot = float(contrib[panel, :, j].sum())
        ad_pos = ad[panel, :, j][ad[panel, :, j] > 0]
        p90 = float(np.quantile(ad_pos, 0.9))
        unit_p90 = float(_unit(sat[j], p90, kappa_nat[j], slope[j]))
        ad_up = kernel_adstock(exposure[:, :, j] * np.where(np.arange(full) >= P, 1.0 + eps, 1.0)[:, None],
                               kernels[j])
        contrib_up = _contribution(ad_up, pop, beta_g[:, j], kappa_g[:, j], slope[j], era[:, j], sat[j])
        mroi_panel = float((contrib_up[panel].sum() - contrib_tot) / (eps * spend_tot))
        xbar_g = ad[panel, :, j].mean(axis=0)
        final_era = float(era[-1, j])
        d_g = beta_g[:, j] * final_era * _unit_deriv(sat[j], xbar_g, kappa_g[:, j], slope[j])
        w_g = spend[panel, :, j].sum(axis=0)
        mroi_mean = float(np.sum(d_g * w_g) / w_g.sum())
        others = [abs(corr[j, i]) for i in range(C) if i != j]
        max_corr = float(max(others)) if others else 0.0
        reasons = []
        if not c.geo_targeted:
            reasons.append("national_only")
        if max_corr >= float(spec.caution_corr_threshold):
            reasons.append("collinear")
        if float(c.feedback) >= float(spec.caution_feedback_threshold):
            reasons.append("feedback_confounded")
        if c.deliberately_hard is not None:
            reasons.append("data_limit")
        basis_note = ("the truth saturates on spend PER 1000 PEOPLE (adstocked), not on "
                      "absolute spend; a model with no population input can only "
                      "approximate this")
        if c.saturation == "hill":
            saturation_key = {"form": "hill", "kappa": float(kappa_nat[j]), "slope": float(slope[j]),
                              "kappa_mult": float(c.kappa_mult),
                              "basis": "per_head",
                              "basis_note": basis_note,
                              "kappa_per_1000_people": float(kappa_nat[j]),
                              "kappa_per_geo_week_at_mean_population": float(kappa_nat[j] * pop.mean()),
                              "kappa_national_weekly_spend": float(kappa_nat[j] * pop.sum())}
        else:  # logistic: no kappa and no slope keys, so nothing can read a Hill number off it
            saturation_key = {"form": "logistic", "lam": float(lam_nat[j]),
                              "lam_per_1000_people": float(lam_nat[j]),
                              "half_response_mult": float(c.kappa_mult),
                              "half_response_per_1000_people": float(kappa_nat[j]),
                              "half_response_per_geo_week_at_mean_population": float(kappa_nat[j] * pop.mean()),
                              "half_response_national_weekly_spend": float(kappa_nat[j] * pop.sum()),
                              "mapping": ("lam = ln(3) / half_response: the curve (1 - e^(-lam x)) / "
                                          "(1 + e^(-lam x)) reaches half of beta at x = half_response; "
                                          "markets' half points spread as a Hill kappa's do"),
                              "basis": "per_head",
                              "basis_note": basis_note}
        channel_truth[c.name] = {
            "form": c.form,
            "adstock": {k: float(v) for k, v in c.adstock.items()},
            "l_max": int(c.l_max),
            "saturation": saturation_key,
            "beta": float(beta_nat[j]),
            "geo_targeted": bool(c.geo_targeted),
            "spend_total": spend_tot,
            "contribution_total": contrib_tot,
            "roi_panel": contrib_tot / spend_tot,
            "mroi_panel": mroi_panel,
            "mroi_at_mean_spend": mroi_mean,
            "observed_exposure_p90": p90,
            "unit_response_at_p90": unit_p90,
            "saturates_within_observed_range": bool(unit_p90 >= float(spec.saturation_threshold)),
            "on_share_realised": float(on_mask[panel, j].mean()),
            "dark_week_share_realised": float((nat_p[:, j] == 0).mean()),
            "max_abs_corr_with_other_channel": max_corr,
            "feedback": float(c.feedback),
            "caution_warranted": bool(reasons),
            "caution_reasons": reasons,
            "era_date": c.era_date,
            "era_beta_mult": float(c.era_beta_mult),
        }

    def adstock_param(key: str) -> np.ndarray:
        return np.array([float(c.adstock.get(key, np.nan)) for c in spec.channels])

    y_p, mu_p, noise_p = y[panel], mu[panel], noise[panel]
    media_p = contrib[panel].sum(axis=(1, 2))
    truth: dict[str, Any] = {
        "kind": "geo",
        "form": "hill" if not any_logistic else ("logistic" if all(s == "logistic" for s in sat) else "mixed"),
        "seed": seed,
        "weeks": T,
        "geos": geo_names,
        "channels": ch_names,
        "controls": ct_names,
        "date_column": "week",
        "index_column": "t",
        "target_column": "y",
        "geo_column": GEO_COLUMN,
        "population_column": POPULATION_COLUMN,
        "adstock_normalize": True,
        "carry_weeks": P,
        "carry_spend": spend[:P],
        "adstock_forms": [c.form for c in spec.channels],
        "adstock_l_max": [int(c.l_max) for c in spec.channels],
        "params": {
            **{f"adstock_{k}": adstock_param(k) for k in _PARAM_NAMES},
            "saturation_beta": beta_nat,
            "saturation_kappa": kappa_nat,
            "saturation_slope": slope,
        },
        "geo": {"population": pop, "beta": beta_g, "kappa": kappa_g,
                "base_level": unit_base / pop},
        "baseline_family": {
            "trend": True, "yearly": int(spec.yearly),
            "holidays": [[int(m), int(d), float(e)] for m, d, e in spec.holidays],
            "scaled_by_geo_level": True,
            "note": ("the baseline HAS A TREND: a linear rise of `trend_share` of the baseline over the "
                     "panel, plus a slow AR(1) drift, yearly seasonality, holidays and a persistent "
                     "shock, all multiplying each geo's own level; the controls add on top"),
        },
        "geo_spread": {"beta_log_sd": sd_b, "kappa_log_sd": sd_k,
                       "carryover": "shared nationally", "slope": "shared nationally"},
        "gamma_control": gamma_ctrl,
        "gamma_fourier": gamma_f,
        "channel_truth": channel_truth,
        "summary_params": {"saturation_threshold": float(spec.saturation_threshold)},
        "era": {c.name: {"date": c.era_date, "beta_mult": float(c.era_beta_mult)}
                for c in spec.channels if c.era_date is not None},
        "confounding": {
            "mechanism": ("spend rises with standardized national base demand "
                          "(trend, season, holidays, an unobserved AR(1) shock) lagged `lag` weeks"),
            "lag_weeks": lag,
            "coefficient": {c.name: float(c.feedback) for c in spec.channels},
            "driver": d_std[panel],
            "unobserved_shock": shock[panel],
        },
        "spend_corr_stated": np.asarray(spec.spend_corr, dtype=float),
        "spend_corr_realised": corr,
        "launch_week": launch_week,
        "step_week": step_week,
        "step_mult": step_mult,
        "noise_cv": cv,
        "components": {
            **{k: v[panel] for k, v in parts.items()},
            "channel": contrib[panel],
            "control": ctrl_contrib[panel],
        },
        "mu": mu_p,
        "noise": noise_p,
        "summary": {
            "media_share_of_kpi": float(media_p.sum() / y_p.sum()),
            "media_share_by_channel": {n: float(contrib[panel, :, j].sum() / y_p.sum())
                                       for j, n in enumerate(ch_names)},
            "geo_week_noise_share_of_variance": float(noise_p.var() / y_p.var()),
            "within_geo_noise_share_of_variance": _within_geo_noise_share(y_p, noise_p),
            "national_noise_share_of_variance": float(noise_p.sum(axis=1).var() / y_p.sum(axis=1).var()),
            "population_ratio_max_over_min": float(pop.max() / pop.min()),
        },
    }

    if any_logistic:  # an all-hill truth keeps its v0.3.0 keys exactly; these exist only where a channel needs them
        is_log = np.array([s == "logistic" for s in sat])
        truth["params"]["saturation_lam"] = np.where(is_log, lam_nat, np.nan)
        truth["geo"]["lam"] = np.where(is_log[None, :], logistic_lam_from_half_point(kappa_g), np.nan)

    # --- recoverability: the oracle, run on this very panel, and the rule that reads it ---
    orc = oracle_fit(frame, truth).set_index("channel")
    for c in spec.channels:
        row, key = orc.loc[c.name], channel_truth[c.name]
        key["oracle_rel_error"] = float(row["oracle_rel_error"])
        key["oracle_se"] = float(row["oracle_se"])
        key["oracle_se_rel"] = float(row["oracle_se_rel"])
        if c.deliberately_hard is not None:
            key["recoverable"] = False
            key["recoverable_reason"] = f"deliberately hard: {c.deliberately_hard}"
        elif bool(row["recoverable_this_seed"]):
            key["recoverable"] = True
            key["recoverable_reason"] = (f"oracle within {MAX_REL_ERROR:.0%} with standard error at most "
                                         f"{MAX_REL_SE:.0%} of the value on this seed")
        else:
            key["recoverable"] = False
            key["recoverable_reason"] = ("not planted as hard, but the oracle misses the rule on this "
                                         "seed (a data limit of this draw)")
    tot_true = float(orc["true_contribution"].sum())
    truth["summary"]["oracle_total_rel_error"] = float((orc["oracle_contribution"].sum() - tot_true) / abs(tot_true))
    truth["recoverability_rule"] = {
        "max_abs_rel_error": MAX_REL_ERROR, "max_se_rel": MAX_REL_SE, "seeds": list(SEEDS),
        "statement": ("recoverable = the oracle (least squares given the true transforms, geo levels and "
                      "baseline family) lands within max_abs_rel_error of the true contribution with "
                      "standard error at most max_se_rel of it on this seed, AND the channel is not "
                      "planted as deliberately hard; the spec-level rule adds median |error| <= "
                      "max_abs_rel_error over `seeds`"),
    }
    return frame, truth


def channel_contribution_from_truth(frame: pd.DataFrame, truth: Mapping[str, Any]) -> np.ndarray:
    """Rebuild the `(T, G, C)` channel contribution from the frame's spend and the truth alone."""
    T, ch = int(truth["weeks"]), list(truth["channels"])
    G, P = len(truth["geos"]), int(truth["carry_weeks"])
    pop = np.asarray(truth["geo"]["population"], dtype=float)
    spend = frame.sort_values(["t", truth["geo_column"]])[ch].to_numpy(dtype=float).reshape(T, G, len(ch))
    spend = np.concatenate([np.asarray(truth["carry_spend"], dtype=float), spend], axis=0)
    dates = pd.date_range(end=pd.Timestamp(frame[truth["date_column"]].iloc[-1]), periods=T + P, freq="7D")
    out = np.zeros((T, G, len(ch)))
    p = truth["params"]
    for j, name in enumerate(ch):
        ct = truth["channel_truth"][name]
        w = adstock_kernel(truth["adstock_forms"][j], int(truth["adstock_l_max"][j]), normalize=True,
                           **{k: float(v) for k, v in ct["adstock"].items()})
        ad = kernel_adstock(spend[:, :, j] / pop, w)
        era = np.ones(T + P)
        if ct["era_date"] is not None:
            era[np.asarray(dates >= pd.Timestamp(ct["era_date"]))] = float(ct["era_beta_mult"])
        full = _contribution(ad, pop, np.asarray(truth["geo"]["beta"])[:, j],
                             np.asarray(truth["geo"]["kappa"])[:, j], float(p["saturation_slope"][j]), era,
                             ct["saturation"]["form"])
        out[:, :, j] = full[P:]
    return out


def restore_geo_truth(truth: dict[str, Any]) -> dict[str, Any]:
    """Turn the numeric lists of a geo truth read from JSON back into arrays."""
    truth["channels"], truth["controls"], truth["geos"] = (tuple(truth[k]) for k in
                                                           ("channels", "controls", "geos"))
    truth["params"] = {k: np.asarray([np.nan if v is None else v for v in vals], dtype=float)
                       for k, vals in truth["params"].items()}
    truth["geo"] = {k: np.asarray(v, dtype=float) for k, v in truth["geo"].items()}
    for key in ("carry_spend", "gamma_control", "gamma_fourier", "mu", "noise", "noise_cv",
                "spend_corr_stated", "spend_corr_realised", "launch_week", "step_week", "step_mult"):
        truth[key] = np.asarray(truth[key], dtype=float)
    truth["components"] = {k: np.asarray(v, dtype=float) for k, v in truth["components"].items()}
    for k in ("driver", "unobserved_shock"):
        truth["confounding"][k] = np.asarray(truth["confounding"][k], dtype=float)
    return truth
