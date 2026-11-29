"""Desk check that the STRESS geo panel (the v0.2.0 default) is hard, with no Bayesian fit anywhere.

Prints, for STRESS_GEO_SPEC: the correlations between channels, how much of the KPI media
explains, and how well plain least squares recovers each channel's share of the truth. The
least-squares runs are as generous as least squares can be: they are handed the TRUE carryover
kernel and the TRUE saturation curve, and only the channel scale is estimated.

    python examples/geo_desk_check.py [--seeds 1,2,3,4,5]

Estimators (all on per-person KPI, with geo intercepts, a trend, yearly Fourier terms and the
controls):
  ols_geo      pooled over geos, channel scale free
  ols_geo+shock  the same, plus the unobserved demand shock the planners reacted to (an oracle
               that shows how much of the error is that confounder)
  ols_national the same design summed to one national series
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from mmm_synth import STRESS_GEO_SPEC, generate_geo
from mmm_synth.transforms import adstock_kernel, fourier_features, hill, kernel_adstock

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def true_unit_responses(frame, truth):
    """(T, G, C) hill(adstock(exposure)) with the true kernel and national curve, no beta, no era."""
    T, G, ch = truth["weeks"], len(truth["geos"]), list(truth["channels"])
    pop = np.asarray(truth["geo"]["population"])
    sp = frame.sort_values(["t", "geo"])[ch].to_numpy().reshape(T, G, len(ch))
    sp = np.concatenate([truth["carry_spend"], sp])
    out = np.zeros((T, G, len(ch)))
    for j, n in enumerate(ch):
        ct = truth["channel_truth"][n]
        w = adstock_kernel(truth["adstock_forms"][j], truth["adstock_l_max"][j], normalize=True, **ct["adstock"])
        ad = kernel_adstock(sp[:, :, j] / pop, w)[truth["carry_weeks"]:]
        out[:, :, j] = hill(ad, ct["saturation"]["kappa"], ct["saturation"]["slope"])
    return out


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    cov = np.linalg.pinv(X.T @ X) * (resid @ resid / dof)
    return beta, np.sqrt(np.diag(cov))


def design_common(frame, truth, with_shock):
    T, G = truth["weeks"], len(truth["geos"])
    ct = list(truth["controls"])
    doy = np.asarray(frame.sort_values(["t", "geo"])["week"].dt.day_of_year).reshape(T, G)[:, 0]
    common = np.column_stack([np.arange(T) / T, fourier_features(doy, 2)])
    if with_shock:
        common = np.column_stack([common, truth["confounding"]["unobserved_shock"]])
    ctrl = frame.sort_values(["t", "geo"])[ct].to_numpy().reshape(T, G, len(ct))
    return common, ctrl


def recover(frame, truth, kind):
    T, G, ch = truth["weeks"], len(truth["geos"]), list(truth["channels"])
    C = len(ch)
    pop = np.asarray(truth["geo"]["population"])
    y = frame.sort_values(["t", "geo"])["y"].to_numpy().reshape(T, G)
    unit = true_unit_responses(frame, truth)
    common, ctrl = design_common(frame, truth, with_shock=kind == "ols_geo+shock")
    if kind == "ols_national":
        Y = y.sum(axis=1)
        X = np.column_stack([np.ones(T), common, ctrl.sum(axis=1) if ctrl.shape[2] else np.zeros((T, 0)),
                             (unit * pop[None, :, None]).sum(axis=1)])
    else:
        rate = y / pop
        # geo intercepts by demeaning each geo's series; channel, trend, season, control columns demeaned alike
        cols = [unit[:, :, j] for j in range(C)]
        cols += [np.repeat(common[:, [k]], G, axis=1) for k in range(common.shape[1])]
        cols += [ctrl[:, :, k] for k in range(ctrl.shape[2])]
        X = np.column_stack([(c - c.mean(axis=0)).reshape(-1) for c in cols])
        Y = (rate - rate.mean(axis=0)).reshape(-1)
        X = np.column_stack([X[:, C:], X[:, :C]])  # channel columns last, as in the national design
    beta, se = ols(X, Y)
    b, s = beta[-C:], se[-C:]
    est = b[None, None, :] * unit * pop[None, :, None]
    true = truth["components"]["channel"]
    et, tt = est.sum(axis=(0, 1)), true.sum(axis=(0, 1))
    return pd.DataFrame({
        "channel": ch,
        "true_share": tt / tt.sum(),
        "est_share": et / et.sum(),
        "total_rel_error": et / tt - 1.0,
        "t_stat": b / s,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", default="1,2,3,4,5")
    seeds = [int(s) for s in ap.parse_args().seeds.split(",")]
    spec = STRESS_GEO_SPEC
    frame, truth = generate_geo(spec, seed=seeds[0])
    ch = list(spec.channel_names)
    nat = frame.groupby("t")[ch].sum()
    print(f"== seed {seeds[0]}: {len(truth['geos'])} geos x {truth['weeks']} weeks x {len(ch)} channels")
    print("\nnational weekly spend correlation (realised; stated is the planted latent):")
    print(nat.corr().round(2))
    s = truth["summary"]
    print(f"\nmedia share of KPI: {s['media_share_of_kpi']:.1%}   by channel:",
          {k: f"{v:.1%}" for k, v in s["media_share_by_channel"].items()})
    print(f"noise share of variance: within-geo {s['within_geo_noise_share_of_variance']:.1%}, "
          f"national {s['national_noise_share_of_variance']:.1%}")
    print("\nplanted answer key:")
    key = pd.DataFrame({n: {"roi": c["roi_panel"], "mroi": c["mroi_panel"], "saturates": c["saturates_within_observed_range"],
                            "caution": ",".join(c["caution_reasons"]) or "-"}
                        for n, c in truth["channel_truth"].items()}).T
    print(key)
    for kind in ("ols_geo", "ols_geo+shock", "ols_national"):
        print(f"\n{kind} (seed {seeds[0]}):")
        print(recover(frame, truth, kind).round(3).to_string(index=False))
    print(f"\nacross seeds {seeds}: |share error| in share points, and how often the sign of a channel flips")
    for kind in ("ols_geo", "ols_geo+shock", "ols_national"):
        errs, flips, bad, signed = [], [], [], []
        for sd in seeds:
            f, t = generate_geo(spec, seed=sd)
            r = recover(f, t, kind)
            signed.append(r["total_rel_error"].to_numpy())
            errs.append((r["est_share"] - r["true_share"]).abs().to_numpy() * 100)
            flips.append((r["est_share"] < 0).to_numpy())
            bad.append((r["total_rel_error"].abs() > 0.5).to_numpy())
        e, fl, b = np.array(errs), np.array(flips), np.array(bad)
        print(f"{kind:14s} median |share error| {np.median(e):5.1f} pts; worst {e.max():5.1f}; "
              f"channel-seeds with total off by >50%: {int(b.sum())}/{b.size}; negative effect: {int(fl.sum())}/{fl.size}")
        print("   by channel, median |share error| pts:", {k: float(v) for k, v in zip(ch, np.median(e, axis=0).round(1))})
        sg = np.array(signed)
        print("   by channel, mean signed total error (bias) and its spread across seeds:",
              {k: (round(float(m), 2), round(float(s), 2)) for k, m, s in zip(ch, sg.mean(axis=0), sg.std(axis=0))})


if __name__ == "__main__":
    main()
