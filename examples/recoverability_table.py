"""Print the oracle table for a spec: per channel, the oracle's error and standard error on the default
seed, and over twelve seeds. Run it for the default spec and the stress spec to see the difference.

    python examples/recoverability_table.py            # REALISTIC_GEO_SPEC (recoverable by design)
    python examples/recoverability_table.py stress     # STRESS_GEO_SPEC (the v0.2.0 panel)
    python examples/recoverability_table.py logistic   # LOGISTIC_GEO_SPEC (every true curve logistic)
    python examples/recoverability_table.py mixed      # MIXED_FAMILY_GEO_SPEC (search and social logistic)

numpy and pandas only; takes a few seconds. The oracle is least squares handed the true transforms,
so a channel it cannot recover is one no model can recover on this panel.
"""

from __future__ import annotations

import sys

import numpy as np

from mmm_synth import (DEFAULT_SEED, LOGISTIC_GEO_SPEC, MAX_REL_ERROR, MIXED_FAMILY_GEO_SPEC, REALISTIC_GEO_SPEC,
                       SEEDS, STRESS_GEO_SPEC, generate_geo, oracle_over_seeds)


def main(which: str = "default") -> None:
    specs = {"default": REALISTIC_GEO_SPEC, "stress": STRESS_GEO_SPEC, "logistic": LOGISTIC_GEO_SPEC,
             "mixed": MIXED_FAMILY_GEO_SPEC}
    spec = specs[which]
    out = oracle_over_seeds(spec, SEEDS)
    shares = [generate_geo(spec, seed=s)[1]["summary"]["media_share_of_kpi"] for s in SEEDS]
    print(f"{which} spec, seeds {SEEDS[0]}..{SEEDS[-1]}; "
          f"default seed {DEFAULT_SEED}; rule: |error| <= {MAX_REL_ERROR:.0%} and SE <= {MAX_REL_ERROR:.0%} of value")
    print(f"{'channel':12s} {'err@seed1':>10s} {'SE@seed1':>9s} {'rec@seed1':>9s} {'median|err|':>12s} "
          f"{'worst|err|':>11s} {'recoverable seeds':>18s}")
    for c in list(spec.channel_names) + ["total"]:
        s = out[out["channel"] == c]
        e = s["oracle_rel_error"].to_numpy()
        first = s[s["seed"] == DEFAULT_SEED].iloc[0]
        if c == "total":
            print(f"{c:12s} {first.oracle_rel_error:10.1%} {'':>9s} {'':>9s} {np.median(np.abs(e)):12.1%} "
                  f"{np.abs(e).max():11.1%}")
        else:
            n_ok = int(s["recoverable_this_seed"].astype(bool).sum())
            print(f"{c:12s} {first.oracle_rel_error:10.1%} {first.oracle_se_rel:9.1%} "
                  f"{str(bool(first.recoverable_this_seed)):>9s} {np.median(np.abs(e)):12.1%} "
                  f"{np.abs(e).max():11.1%} {n_ok:>14d}/{len(SEEDS)}")
    print(f"media share of KPI: seed {DEFAULT_SEED} {shares[0]:.1%}; range over seeds "
          f"{min(shares):.1%} to {max(shares):.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "default")
