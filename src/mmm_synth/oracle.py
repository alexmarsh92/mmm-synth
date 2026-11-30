"""The oracle: how well CAN a panel's truth be recovered?

Plain weighted least squares, handed everything a model would have to learn except the channel
sizes: the true carryover kernel, the true saturation curve (each channel's own family, hill or
logistic, at its national half point and slope or rate),
the true era factor, the true pre-panel spend, the geo levels, and the true baseline family
(trend, yearly seasonality and holidays, each scaled by the geo's baseline level, plus the
controls). It fits the KPI per head, weighted by the true noise, and returns each channel's
contribution over the panel with a standard error.

If even this fit cannot recover a channel, no model can on this panel: the limit is the data,
not the model. That is the definition of "the data can support the answer" used by the answer
key (`channel_truth[c]["recoverable"]`) and by `grade`, which reports a model's error beside the
oracle's.

What the oracle does NOT know, on purpose: the geo spread of `beta` and `kappa`, the AR(1) drift
and shock in the baseline, and the demand feedback that moves spend. Those are the honest
residual difficulty. numpy and pandas only.

The rule (`recoverable`): on one seed the channel's oracle contribution is within `MAX_REL_ERROR`
of the truth AND its standard error is at most `MAX_REL_SE` of the truth; across `SEEDS` its
median absolute error is at most `MAX_REL_ERROR`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .transforms import FOURIER_PERIOD, adstock_kernel, fourier_features, hill, kernel_adstock, logistic

__all__ = ["MAX_REL_ERROR", "MAX_REL_SE", "SEEDS", "oracle_fit", "oracle_over_seeds",
           "recoverable_on_seed"]

MAX_REL_ERROR = 0.15
"""A channel is recoverable when the oracle lands within this fraction of the true contribution."""
MAX_REL_SE = 0.15
"""... and its standard error is at most this fraction of the true contribution."""
SEEDS = tuple(range(1, 13))
"""The seeds the multi-seed rule is judged on."""


def recoverable_on_seed(rel_error: float, se_rel: float) -> bool:
    return bool(abs(rel_error) <= MAX_REL_ERROR and se_rel <= MAX_REL_SE)


def _holiday_hits(dates: pd.DatetimeIndex, holidays) -> np.ndarray:
    """(T, H): 1 where the week contains the holiday, in every calendar year the panel touches."""
    out = np.zeros((len(dates), len(holidays)))
    for h, (m, d, _eff) in enumerate(holidays):
        for year in range(dates[0].year, dates[-1].year + 1):
            day = pd.Timestamp(year=year, month=int(m), day=int(d))
            out[np.asarray((dates <= day) & (day < dates + pd.Timedelta(days=7))), h] += 1.0
    return out


def _wls(y: np.ndarray, X: np.ndarray, w: np.ndarray, groups: "tuple[np.ndarray, ...]"):
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    inv = np.linalg.pinv(Xw.T @ Xw)
    beta = inv @ (Xw.T @ yw)
    resid = yw - Xw @ beta
    n, k = X.shape
    se = np.zeros(k)
    for g in groups:  # cluster-robust by each grouping; keep the larger (conservative)
        ids = np.unique(g)
        meat = np.zeros((k, k))
        for i in ids:
            s = Xw[g == i].T @ resid[g == i]
            meat += np.outer(s, s)
        G = len(ids)
        meat *= (G / (G - 1)) * ((n - 1) / (n - k))
        se = np.maximum(se, np.sqrt(np.diag(inv @ meat @ inv)))
    return beta, se


def oracle_fit(frame: pd.DataFrame, truth: Mapping[str, Any]) -> pd.DataFrame:
    """One row per channel: the oracle's recovered contribution against the truth.

    Columns: `true_contribution`, `oracle_contribution`, `oracle_rel_error` ((est - true) / |true|),
    `oracle_se` (on the contribution) and `oracle_se_rel` (`oracle_se` / |true|), and
    `recoverable_this_seed` by the module rule. Needs a geo truth from `generate_geo`.
    """
    if truth.get("kind") != "geo" or "baseline_family" not in truth:
        raise ValueError("oracle_fit needs a geo truth from generate_geo (kind 'geo' with a baseline_family)")
    ch, T = list(truth["channels"]), int(truth["weeks"])
    G, P = len(truth["geos"]), int(truth["carry_weeks"])
    fam = truth["baseline_family"]
    gcol, tcol = truth["geo_column"], truth["index_column"]
    f = frame.sort_values([tcol, gcol]).reset_index(drop=True)
    pop = np.asarray(truth["geo"]["population"], dtype=float)
    level = np.asarray(truth["geo"]["base_level"], dtype=float)
    dates = pd.DatetimeIndex(pd.to_datetime(f[truth["date_column"]].to_numpy().reshape(T, G)[:, 0]))
    spend = np.concatenate([np.asarray(truth["carry_spend"], dtype=float),
                            f[ch].to_numpy(dtype=float).reshape(T, G, len(ch))], axis=0)
    p = truth["params"]
    regs = np.zeros((T, G, len(ch)))
    for j, name in enumerate(ch):
        ct = truth["channel_truth"][name]
        w = adstock_kernel(truth["adstock_forms"][j], int(truth["adstock_l_max"][j]), normalize=True,
                           **{k: float(v) for k, v in ct["adstock"].items()})
        ad = kernel_adstock(spend[:, :, j] / pop, w)[P:]
        era = np.ones(T)
        if ct["era_date"] is not None:
            era[np.asarray(dates >= pd.Timestamp(ct["era_date"]))] = float(ct["era_beta_mult"])
        # the channel's TRUE curve family, at its national half point (hill kappa / logistic half response)
        if ct["saturation"]["form"] == "hill":
            unit = hill(ad, float(p["saturation_kappa"][j]), float(p["saturation_slope"][j]))
        elif ct["saturation"]["form"] == "logistic":
            unit = logistic(ad, float(p["saturation_lam"][j]))
        else:
            raise ValueError(f"{name}: unknown saturation form {ct['saturation']['form']!r}")
        regs[:, :, j] = era[:, None] * unit

    # baseline family, per head: level_g x (trend, yearly Fourier, holidays), plus the controls
    nat = [np.arange(T, dtype=float) / T]
    if int(fam["yearly"]):
        nat += list(fourier_features(np.asarray(dates.day_of_year, dtype=float), int(fam["yearly"])).T)
    hol = fam["holidays"]
    if hol:
        hits = _holiday_hits(dates, hol)
        nat += [hits[:, h] for h in range(hits.shape[1]) if hits[:, h].any()]
    cols = [np.outer(c, level) for c in nat]
    ctrl = f[list(truth["controls"])].to_numpy(dtype=float).reshape(T, G, -1)
    cols += [ctrl[:, :, k] for k in range(ctrl.shape[2])]
    fe = np.zeros((T, G, G))
    fe[:, np.arange(G), np.arange(G)] = 1.0
    X = np.concatenate([regs, np.stack(cols, axis=2) if cols else np.zeros((T, G, 0)), fe], axis=2)
    X = X.reshape(T * G, -1)
    y = (f[truth["target_column"]].to_numpy(dtype=float).reshape(T, G) / pop).reshape(-1)
    mu_pc = np.asarray(truth["mu"], dtype=float) / pop
    cv = np.asarray(truth["noise_cv"], dtype=float)
    w = (1.0 / (mu_pc * cv[None, :]) ** 2).reshape(-1)
    gweek = np.repeat(np.arange(T), G)
    ggeo = np.tile(np.arange(G), T)
    beta, se = _wls(y, X, w, (gweek, ggeo))
    mass = (regs * pop[None, :, None]).sum(axis=(0, 1))  # contribution = coefficient x mass
    true = np.asarray(truth["components"]["channel"], dtype=float).sum(axis=(0, 1))
    est = beta[: len(ch)] * mass
    se_c = se[: len(ch)] * mass
    rel = (est - true) / np.abs(true)
    se_rel = se_c / np.abs(true)
    return pd.DataFrame({
        "channel": ch,
        "true_contribution": true,
        "oracle_contribution": est,
        "oracle_rel_error": rel,
        "oracle_se": se_c,
        "oracle_se_rel": se_rel,
        "recoverable_this_seed": [recoverable_on_seed(a, b) for a, b in zip(rel, se_rel)],
    })


def oracle_over_seeds(spec, seeds: Sequence[int] = SEEDS) -> pd.DataFrame:
    """Run the oracle on `spec` for each seed. One row per (seed, channel), plus `total` rows.

    Group by `channel` to read the multi-seed rule: `median(|oracle_rel_error|) <= MAX_REL_ERROR`.
    The `total` row is the all-channel contribution; its SE and `recoverable_this_seed` are not set.
    """
    from .geo import generate_geo

    rows = []
    for s in seeds:
        frame, truth = generate_geo(spec, seed=int(s))
        t = oracle_fit(frame, truth)
        t.insert(0, "seed", int(s))
        rows.append(t)
        tot_true, tot_est = t["true_contribution"].sum(), t["oracle_contribution"].sum()
        rows.append(pd.DataFrame([{
            "seed": int(s), "channel": "total", "true_contribution": tot_true,
            "oracle_contribution": tot_est, "oracle_rel_error": (tot_est - tot_true) / abs(tot_true),
            "oracle_se": np.nan, "oracle_se_rel": np.nan, "recoverable_this_seed": np.nan}]))
    return pd.concat(rows, ignore_index=True)
