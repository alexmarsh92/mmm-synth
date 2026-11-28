"""Fit pymc-marketing's MMM on a synthetic panel and grade what it recovers.

    pip install "mmm-synth[pymc]" numpyro     # numpyro is optional; it makes CPU sampling fast
    python examples/recover_pymc_marketing.py

The tolerances below are an example bar for this demo, not a recommendation.
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from mmm_synth import (EXAMPLE_SPEC, Tolerances, contribution_recovery, generate, grade,
                       parameter_recovery)
from mmm_synth.adapters import pymc_marketing as pmm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--weeks", type=int, default=104)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--sampler", default="numpyro", help="pymc, numpyro, nutpie or blackjax")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 120, "display.precision", 3)

    frame, truth = generate(EXAMPLE_SPEC, seed=args.seed, weeks=args.weeks,
                            channels=["tv", "search", "social"], controls=["promo"],
                            form="logistic")
    t0 = time.perf_counter()
    fit = pmm.fit(frame, truth, draws=args.draws, tune=args.tune, chains=args.chains,
                  seed=args.seed, nuts_sampler=args.sampler)
    elapsed = time.perf_counter() - t0
    divergences = fit.divergences

    params = parameter_recovery(truth, fit.params, prob=0.9)
    contrib = contribution_recovery(frame, truth, fit.channel_contribution, prob=0.9)
    tol = Tolerances(param_rel_error={"adstock_alpha": 0.3, "saturation_beta": 0.3},
                     contribution_rel_error=0.15, share_abs_error=0.05, min_weekly_coverage=0.8)
    report = grade(params, contrib, tol)

    print(f"panel: {args.weeks} weeks, channels {list(truth['channels'])}, seed {args.seed}, "
          f"form {truth['form']}")
    print(f"fit: {args.chains} chains x {args.draws} draws ({args.tune} tune), sampler "
          f"{args.sampler}, {elapsed:.0f} s wall, {divergences} divergences\n")
    print("parameter recovery (90% interval)")
    print(params.to_string(index=False), "\n")
    print("contribution and ROI recovery (90% interval)")
    print(contrib.to_string(index=False), "\n")
    print(f"grade against the example bar: {'PASS' if report.passed else 'FAIL'}")
    print(report.table().to_string(index=False))


if __name__ == "__main__":
    main()
