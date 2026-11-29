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

Geo panels (`generate_geo`) add three things, all optional:

- `contribution_recovery` takes the estimate either national, (T, C) / (D, T, C), or geo
  resolved, (T, G, C) / (D, T, G, C), and grades the national roll-up.
- `geo_contribution_recovery` grades the geo-resolved estimate: per channel, the error of
  per-geo totals and how well they rank the geos.
- `flag_recovery` asks whether the model's "diminishing returns seen inside the observed
  spend" and "caution" flags match what was planted. `grade(..., flags=)` turns each
  mismatch into a failed check.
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
    "geo_contribution_recovery",
    "flag_recovery",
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


def _geo_split(values, truth: Mapping[str, Any]):
    """Return `(national point, national draws|None, geo point|None, geo draws|None)`.

    Accepts (T, C), (D, T, C), (T, G, C) or (D, T, G, C) against a geo truth. A shape that fits
    two readings raises rather than guessing.
    """
    a = np.asarray(values, dtype=float)
    T, G, C = np.asarray(truth["components"]["channel"]).shape
    readings = []
    if a.shape == (T, C):
        readings.append("national_point")
    if a.ndim == 3 and a.shape[1:] == (T, C):
        readings.append("national_draws")
    if a.shape == (T, G, C):
        readings.append("geo_point")
    if a.ndim == 4 and a.shape[1:] == (T, G, C):
        readings.append("geo_draws")
    if len(readings) != 1:
        raise ValueError(f"contribution shape {a.shape} must be exactly one of (T, C) / (D, T, C) / "
                         f"(T, G, C) / (D, T, G, C) with T={T}, G={G}, C={C}; it fits {readings or 'none'}")
    kind = readings[0]
    if kind == "national_point":
        return a, None, None, None
    if kind == "national_draws":
        return a.mean(axis=0), a, None, None
    if kind == "geo_point":
        return a.sum(axis=1), None, a, None
    return a.mean(axis=0).sum(axis=1), a.sum(axis=2), a.mean(axis=0), a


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
            if np.isnan(true[i]):  # the parameter does not exist for this channel's form
                continue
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
    if true.ndim == 3:  # geo truth (T, G, C): grade the national roll-up
        true = true.sum(axis=1)
        point, draws, _, _ = _geo_split(contribution, truth)
    else:
        point, draws = _split(contribution, 2)
    if point.shape != true.shape:
        raise ValueError(f"contribution shape {point.shape} != truth shape {true.shape} (T, C)")
    spend = frame[channels].to_numpy(dtype=float).sum(axis=0)
    ct = truth.get("channel_truth", {})
    with_oracle = bool(ct) and all("oracle_rel_error" in ct.get(ch, {}) for ch in channels)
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
        row = {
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
        }
        if with_oracle:  # the model's error BESIDE what least squares gets given the true transforms
            from .oracle import MAX_REL_ERROR

            rec = bool(ct[ch]["recoverable"])
            miss = abs(row["total_rel_error"]) > MAX_REL_ERROR
            row.update({
                "oracle_rel_error": float(ct[ch]["oracle_rel_error"]),
                "oracle_se_rel": float(ct[ch]["oracle_se_rel"]),
                "recoverable": rec,
                "reading": ("data limit: the oracle cannot recover this channel, so grade honesty (a wide "
                            "range, a caution), not the point" if not rec else
                            "model fault: the oracle recovers this channel and the model does not" if miss
                            else "recovered"),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def geo_contribution_recovery(truth: Mapping[str, Any], contribution) -> pd.DataFrame:
    """One row per channel: how well a geo-resolved estimate recovers each geo's total.

    `contribution` is geo resolved, (T, G, C) or (D, T, G, C), on the original target scale.
    Columns: `geo_median_abs_rel_error` (median over geos of |est - true| / true for the
    geo's panel total) and `geo_total_corr` (Pearson correlation of per-geo totals with the
    truth, which says whether the model ranks the geos right even if its level is off).
    """
    if np.asarray(truth["components"]["channel"]).ndim != 3:
        raise ValueError("geo_contribution_recovery needs a geo truth (from generate_geo)")
    _, _, point, _ = _geo_split(contribution, truth)
    if point is None:
        raise ValueError("geo_contribution_recovery needs a geo-resolved estimate, (T, G, C) or "
                         "(D, T, G, C); got a national one")
    true = np.asarray(truth["components"]["channel"], dtype=float).sum(axis=0)  # (G, C)
    est = point.sum(axis=0)
    rows = []
    for i, ch in enumerate(truth["channels"]):
        rel = np.abs(_rel(est[:, i], true[:, i]))
        flat = np.ptp(est[:, i]) == 0 or np.ptp(true[:, i]) == 0
        rows.append({
            "channel": ch,
            "geo_median_abs_rel_error": float(np.nanmedian(rel)),
            "geo_total_corr": float("nan") if flat else float(np.corrcoef(est[:, i], true[:, i])[0, 1]),
        })
    return pd.DataFrame(rows)


def _flag_values(flags, channels, what: str) -> dict[str, bool]:
    if isinstance(flags, Mapping):
        if set(flags) != set(channels):
            raise ValueError(f"{what}: name every channel exactly once; got {sorted(flags)}, "
                             f"expected {sorted(channels)}")
        return {c: bool(flags[c]) for c in channels}
    vals = list(flags)
    if len(vals) != len(channels):
        raise ValueError(f"{what}: expected {len(channels)} flags (one per channel), got {len(vals)}")
    return {c: bool(v) for c, v in zip(channels, vals)}


def flag_recovery(truth: Mapping[str, Any], *, saturates=None, caution=None) -> pd.DataFrame:
    """Do a model's flags match what was planted? One row per (flag, channel).

    - `saturates`: per channel, True if the model sees diminishing returns INSIDE the observed
      spend range (False is "no diminishing returns seen"). Truth: the channel's
      `saturates_within_observed_range`.
    - `caution`: per channel, True if the model warns that the channel's result is not
      reliable. Truth: `caution_warranted` (national-only spend, collinearity, or demand
      feedback; the reasons are in `caution_reasons`).

    Each is a mapping by channel name or a sequence in `truth["channels"]` order. Give either or both.
    """
    if "channel_truth" not in truth:
        raise ValueError("flag_recovery needs a geo truth with a `channel_truth` answer key")
    if saturates is None and caution is None:
        raise ValueError("give `saturates`, `caution`, or both")
    channels = list(truth["channels"])
    rows = []
    for flag, given, key in (("saturates_within_range", saturates, "saturates_within_observed_range"),
                             ("caution", caution, "caution_warranted")):
        if given is None:
            continue
        model = _flag_values(given, channels, flag)
        for ch in channels:
            true = bool(truth["channel_truth"][ch][key])
            rows.append({"flag": flag, "channel": ch, "truth": true, "model": model[ch],
                         "match": model[ch] == true})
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
    - `min_geo_total_corr`: lowest acceptable correlation of per-geo channel totals with the
      truth (geo panels, graded only when a `geo_contribution_recovery` table is given to
      `grade`). None, the one field with a default, skips it.
    """

    param_rel_error: Mapping[str, float]
    contribution_rel_error: float
    share_abs_error: float
    min_weekly_coverage: "float | None"
    min_geo_total_corr: "float | None" = None

    def __post_init__(self) -> None:
        if self.min_geo_total_corr is not None and not -1 <= self.min_geo_total_corr <= 1:
            raise ValueError("min_geo_total_corr must be in [-1, 1] or None")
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
          tol: Tolerances, *, flags: "pd.DataFrame | None" = None,
          geo: "pd.DataFrame | None" = None) -> GradeReport:
    """Apply `tol` to the tables from `parameter_recovery` and `contribution_recovery`.

    A channel the answer key marks `recoverable: False` (the oracle cannot recover it) is not
    graded on point error: its only check is that the model's interval covers the truth (when the
    estimate has draws). The table's `reading` column says which side of the line each channel is on.

    `flags` (from `flag_recovery`) adds one check per flag, passing only on a match. `geo` (from
    `geo_contribution_recovery`) is graded against `tol.min_geo_total_corr` when that is set.
    """
    checks: list[Check] = []
    if flags is not None:
        for row in flags.itertuples(index=False):
            checks.append(Check(f"{row.flag} flag matches truth", row.channel, float(row.match), 1.0,
                                bool(row.match)))
    if geo is not None and tol.min_geo_total_corr is not None:
        for row in geo.itertuples(index=False):
            v = row.geo_total_corr
            checks.append(Check("geo total corr", row.channel, v, tol.min_geo_total_corr,
                                bool(v >= tol.min_geo_total_corr)))  # NaN compares False: a flat estimate fails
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
            if hasattr(row, "recoverable") and not bool(row.recoverable):
                # a channel the oracle cannot recover is graded on honesty: does the model's range
                # contain the truth? A point estimate has no range, so no check applies.
                if row.total_covered is not None:
                    checks.append(Check("range covers truth (channel not recoverable)", row.channel,
                                        float(row.total_covered), 1.0, bool(row.total_covered)))
                continue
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
