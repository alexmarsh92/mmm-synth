"""Summary shape of any long weekly geo panel (one row per week and geo), as JSON.

Used to put a generated panel next to a reference panel (for example Google Meridian's public
simulated sample) on the same measures: spend mix, share of zero spend, how spend moves together,
how spread out the geos are, and how noisy the KPI is. Summary shapes only; it reads no model.

    python examples/panel_summary.py panel.csv --week week --geo geo --kpi y --channels a,b,c
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def summarize(d: pd.DataFrame, *, week: str, geo: str, kpi: str, channels: list[str]) -> dict:
    G, T = d[geo].nunique(), d[week].nunique()
    out: dict = {"geos": G, "weeks": T, "channels": channels}
    tot = d[channels].sum()
    out["spend_mix"] = (tot / tot.sum()).round(3).to_dict()
    out["zero_share_of_geo_weeks"] = (d[channels] == 0).mean().round(3).to_dict()
    nat = d.groupby(week)[channels + [kpi]].sum()
    out["national_weekly_spend_corr"] = pd.DataFrame(np.corrcoef(nat[channels].T), index=channels,
                                                     columns=channels).round(2).to_dict()
    off = ~np.eye(len(channels), dtype=bool)
    out["national_corr_mean_abs_offdiag"] = round(float(np.abs(np.corrcoef(nat[channels].T)[off]).mean()), 3)
    out["national_weekly_spend_cv"] = (nat[channels].std() / nat[channels].mean()).round(2).to_dict()
    out["share_of_live_weeks_with_identical_spend_in_every_geo"] = {
        c: round(float((p.nunique(axis=1)[p.sum(axis=1) > 0] == 1).mean()), 3) if (p.sum(axis=1) > 0).any() else None
        for c in channels for p in [d.pivot(index=week, columns=geo, values=c)]}
    per_geo = d.groupby(geo)[kpi].mean()
    out["kpi_geo_mean_max_over_min"] = round(float(per_geo.max() / per_geo.min()), 2)
    out["kpi_geo_mean_p90_over_p10"] = round(float(per_geo.quantile(0.9) / per_geo.quantile(0.1)), 2)
    k = np.log(nat[kpi])
    out["national_kpi_cv"] = round(float(nat[kpi].std() / nat[kpi].mean()), 4)
    out["national_kpi_log_sd_around_13wk_mean"] = round(float((k - k.rolling(13, center=True).mean()).std()), 4)
    r = []
    for _, g in d.groupby(geo):
        lk = np.log(g.sort_values(week)[kpi].to_numpy())
        r.append(np.nanstd(lk - pd.Series(lk).rolling(13, center=True).mean().to_numpy()))
    out["geo_kpi_log_sd_around_13wk_mean_median"] = round(float(np.median(r)), 4)
    lk = np.log(d[kpi])
    within = lk - lk.groupby(d[geo]).transform("mean")
    resid = within - within.groupby(d[week]).transform("mean")
    out["share_of_within_geo_log_kpi_variance_common_to_all_geos_by_week"] = round(float(1 - resid.var() / within.var()), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--week", required=True)
    ap.add_argument("--geo", required=True)
    ap.add_argument("--kpi", required=True)
    ap.add_argument("--channels", required=True, help="comma-separated spend columns")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    print(json.dumps(summarize(d, week=a.week, geo=a.geo, kpi=a.kpi, channels=a.channels.split(",")), indent=1))


if __name__ == "__main__":
    main()
