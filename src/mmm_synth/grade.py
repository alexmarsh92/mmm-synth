"""Grade a fitted model against a panel's known truth.

Three questions, each answered as a tidy table with one row per channel (and parameter):

- `parameter_recovery`: how far is each estimated parameter from the value that generated
  the data, and does the model's credible interval contain it?
- `contribution_recovery`: does the model attribute the right total, share and ROI to each
  channel, and how often does its weekly interval contain the true contribution?
- `grade`: turn both tables into pass/fail checks against tolerances YOU choose. There are
  no built-in thresholds; what counts as "recovered" depends on panel length, noise and the
  question being asked.

Estimates may be point values, shape (C,) or (T, C), or posterior draws with a leading draw
axis, shape (D, C) or (D, T, C). Intervals and coverage need draws.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "Tolerances",
    "Check",
    "GradeReport",
    "interval",
    "interval_coverage",
    "parameter_recovery",
    "contribution_recovery",
    "grade",
]


def interval(draws, prob: float) -> tuple[np.ndarray, np.ndarray]:
    """Equal-tailed `prob` interval over axis 0 of `draws`."""
    if not 0.0 < prob < 1.0:
        raise ValueError(f"prob must be in (0, 1), got {prob!r}")
    d = np.asarray(draws, dtype=float)
    tail = (1.0 - prob) / 2.0
    return np.quantile(d, tail, axis=0), np.quantile(d, 1.0 - tail, axis=0)


def interval_coverage(true, draws, prob: float) -> float:
    """Fraction of true values that fall inside the equal-tailed `prob` interval of `draws`."""
    lo, hi = interval(draws, prob)
    t = np.broadcast_to(np.asarray(true, dtype=float), lo.shape)
    return float(np.mean((t >= lo) & (t <= hi)))


def _rel(est, true) -> np.ndarray:
    est, true = np.asarray(est, dtype=float), np.asarray(true, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(true != 0, (est - true) / np.abs(true), np.nan)


def _split(values, point_ndim: int) -> "tuple[np.ndarray, np.ndarray | None]":
    """Return (point estimate, draws or None) for an estimate of the given point rank."""
    a = np.asarray(values, dtype=float)
    if a.ndim == point_ndim:
        return a, None
    if a.ndim == point_ndim + 1:
        return a.mean(axis=0), a
    raise ValueError(f"expected an array of rank {point_ndim} (point) or {point_ndim + 1} "
                     f"(draws first), got shape {a.shape}")


def parameter_recovery(truth: Mapping[str, Any], estimates: Mapping[str, Any], *,
                       prob: float = 0.9) -> pd.DataFrame:
    """One row per (parameter, channel) for every parameter named in `estimates`.

    `estimates` maps a key of `truth["params"]` (e.g. `adstock_alpha`, `saturation_lam`,
    `saturation_beta`) to an estimate in the SAME UNITS as the truth. Adapters for specific
    libraries do that conversion; see `mmm_synth.adapters`.
    """
    channels = list(truth["channels"])
    rows = []
    for name, values in estimates.items():
        if name not in truth["params"]:
            raise KeyError(f"{name!r} is not a truth parameter; the panel has "
                           f"{sorted(truth['params'])}")
        true = np.asarray(truth["params"][name], dtype=float)
        point, draws = _split(values, 1)
        if point.shape != true.shape:
            raise ValueError(f"{name}: estimate shape {point.shape} != truth shape {true.shape}")
        lo, hi = interval(draws, prob) if draws is not None else (np.full_like(true, np.nan),) * 2
        for i, ch in enumerate(channels):
            rows.append({
                "parameter": name,
                "channel": ch,
                "true": true[i],
                "estimate": point[i],
                "lower": lo[i],
                "upper": hi[i],
                "rel_error": float(_rel(point[i], true[i])),
                "covered": bool(lo[i] <= true[i] <= hi[i]) if draws is not None else None,
            })
    return pd.DataFrame(rows)


def contribution_recovery(frame: pd.DataFrame, truth: Mapping[str, Any], contribution, *,
                          prob: float = 0.9) -> pd.DataFrame:
    """One row per channel: total, share, and ROI recovery, plus weekly interval coverage.

    `contribution` is the model's channel contribution on the ORIGINAL target scale, shape
    (T, C) or (D, T, C), aligned with the frame's rows and `truth["channels"]`. ROI is total
    contribution over the panel divided by total spend over the panel, for truth and estimate
    alike. Spend is observed, so the ROI's relative error equals `total_rel_error`.
    """
    channels = list(truth["channels"])
    true = np.asarray(truth["components"]["channel"], dtype=float)
    point, draws = _split(contribution, 2)
    if point.shape != true.shape:
        raise ValueError(f"contribution shape {point.shape} != truth shape {true.shape} (T, C)")
    spend = frame[channels].to_numpy(dtype=float).sum(axis=0)
    true_tot, est_tot = true.sum(axis=0), point.sum(axis=0)
    true_share, est_share = true_tot / true_tot.sum(), est_tot / est_tot.sum()
    if draws is not None:
        tot_lo, tot_hi = interval(draws.sum(axis=1), prob)
        weekly = [interval_coverage(true[:, i], draws[:, :, i], prob) for i in range(len(channels))]
    else:
        tot_lo = tot_hi = np.full(len(channels), np.nan)
        weekly = [None] * len(channels)
    rows = []
    for i, ch in enumerate(channels):
        rows.append({
            "channel": ch,
            "true_total": true_tot[i],
            "est_total": est_tot[i],
            "total_rel_error": float(_rel(est_tot[i], true_tot[i])),
            "total_covered": bool(tot_lo[i] <= true_tot[i] <= tot_hi[i]) if draws is not None else None,
            "true_share": true_share[i],
            "est_share": est_share[i],
            "share_abs_error": float(est_share[i] - true_share[i]),
            "true_roi": true_tot[i] / spend[i],
            "est_roi": est_tot[i] / spend[i],
            "weekly_coverage": weekly[i],
        })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Tolerances:
    """Your pass/fail bar. Every field is required; there is no default bar.

    - `param_rel_error`: max |relative error| per parameter, keyed by parameter name. A
      parameter not named here is reported but not graded.
    - `contribution_rel_error`: max |relative error| of each channel's total contribution.
    - `share_abs_error`: max |error| of each channel's contribution share, in share points.
    - `min_weekly_coverage`: lowest acceptable fraction of weeks whose true contribution falls
      in the model's interval. Use None to skip (e.g. for point estimates).
    """

    param_rel_error: Mapping[str, float]
    contribution_rel_error: float
    share_abs_error: float
    min_weekly_coverage: "float | None"

    def __post_init__(self) -> None:
        for k, v in dict(self.param_rel_error).items():
            if not v > 0:
                raise ValueError(f"param_rel_error[{k!r}] must be > 0, got {v!r}")
        if not self.contribution_rel_error > 0 or not self.share_abs_error > 0:
            raise ValueError("contribution_rel_error and share_abs_error must be > 0")
        if self.min_weekly_coverage is not None and not 0 < self.min_weekly_coverage <= 1:
            raise ValueError("min_weekly_coverage must be in (0, 1] or None")


@dataclass(frozen=True)
class Check:
    name: str
    channel: str
    value: float
    limit: float
    passed: bool


@dataclass(frozen=True)
class GradeReport:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ for c in self.checks])


def grade(params: "pd.DataFrame | None", contributions: "pd.DataFrame | None",
          tol: Tolerances) -> GradeReport:
    """Apply `tol` to the tables from `parameter_recovery` and `contribution_recovery`."""
    checks: list[Check] = []
    if params is not None:
        for row in params.itertuples(index=False):
            limit = dict(tol.param_rel_error).get(row.parameter)
            if limit is None:
                continue
            v = abs(row.rel_error)
            checks.append(Check(f"{row.parameter} rel error", row.channel, v, limit,
                                bool(v <= limit)))
    if contributions is not None:
        for row in contributions.itertuples(index=False):
            v = abs(row.total_rel_error)
            checks.append(Check("contribution rel error", row.channel, v,
                                tol.contribution_rel_error, bool(v <= tol.contribution_rel_error)))
            v = abs(row.share_abs_error)
            checks.append(Check("share abs error", row.channel, v, tol.share_abs_error,
                                bool(v <= tol.share_abs_error)))
            if tol.min_weekly_coverage is not None:
                if row.weekly_coverage is None:
                    raise ValueError("min_weekly_coverage needs posterior draws, got point estimates")
                checks.append(Check("weekly coverage", row.channel, row.weekly_coverage,
                                    tol.min_weekly_coverage,
                                    bool(row.weekly_coverage >= tol.min_weekly_coverage)))
    if not checks:
        raise ValueError("nothing to grade: no tables given, or no tolerance names a parameter")
    return GradeReport(tuple(checks))
