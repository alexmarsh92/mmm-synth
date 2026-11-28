"""Repeat the recovery demo over several seeds and summarise the spread.

    python examples/recovery_sweep.py --seeds 1 2 3 4 5

One fit is one draw of the data; a sweep shows whether an error is systematic or noise.
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from mmm_synth import EXAMPLE_SPEC, contribution_recovery, generate, parameter_recovery
from mmm_synth.adapters import pymc_marketing as pmm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--weeks", type=int, default=104)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--sampler", default="numpyro")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 120, "display.precision", 3)

    rows, t0 = [], time.perf_counter()
    for seed in args.seeds:
        frame, truth = generate(EXAMPLE_SPEC, seed=seed, weeks=args.weeks,
                                channels=["tv", "search", "social"], controls=["promo"])
        fit = pmm.fit(frame, truth, draws=args.draws, tune=args.tune, chains=args.chains,
                      seed=seed, nuts_sampler=args.sampler)
        p = parameter_recovery(truth, fit.params).set_index(["parameter", "channel"])
        c = contribution_recovery(frame, truth, fit.channel_contribution).set_index("channel")
        for ch in truth["channels"]:
            rows.append({
                "seed": seed, "channel": ch,
                "alpha_true": p.loc[("adstock_alpha", ch), "true"],
                "alpha_rel_err": p.loc[("adstock_alpha", ch), "rel_error"],
                "beta_rel_err": p.loc[("saturation_beta", ch), "rel_error"],
                "contrib_rel_err": c.loc[ch, "total_rel_error"],
                "share_abs_err": c.loc[ch, "share_abs_error"],
                "weekly_coverage": c.loc[ch, "weekly_coverage"],
                "divergences": fit.divergences,
            })
    df = pd.DataFrame(rows)
    print(f"{len(args.seeds)} seeds x 3 channels, {args.weeks} weeks, {args.chains}x{args.draws} "
          f"draws, {time.perf_counter() - t0:.0f} s wall, {int(df.groupby('seed').divergences.first().sum())} divergences total\n")
    summary = df.groupby("channel", sort=False).agg(
        alpha_true=("alpha_true", "mean"),
        alpha_rel_err_mean=("alpha_rel_err", "mean"), alpha_rel_err_sd=("alpha_rel_err", "std"),
        contrib_rel_err_mean=("contrib_rel_err", "mean"), contrib_rel_err_sd=("contrib_rel_err", "std"),
        share_abs_err_mean=("share_abs_err", "mean"),
        weekly_coverage_mean=("weekly_coverage", "mean"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
