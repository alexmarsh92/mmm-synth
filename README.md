# mmm-synth

Synthetic marketing-mix-model panels with **known ground truth**, and helpers that grade
whether a model recovers it.

On a real panel nobody knows the true adstock, saturation or contribution of a channel, so a
fitted model can only be compared with another fitted model. `mmm-synth` generates a weekly
panel from parameters you choose, returns those parameters beside the data, and scores a
model's estimates against them: parameter error, contribution and ROI error, and whether the
model's credible intervals actually contain the truth.

- **Seeded generator.** `generate(spec, seed=...)` returns a `pandas` frame and a `truth`
  dict. Same spec and seed, same panel, bit for bit. Every number the process draws from is in
  a `PanelSpec` you pass in. Nothing is hidden in a default.
- **Recovery grading.** `parameter_recovery`, `contribution_recovery` and `grade` turn a
  posterior (or point estimates) into tidy tables and pass/fail checks against tolerances you
  set.
- **Independent transforms.** Adstock and saturation are plain NumPy, written from their
  closed forms. Parity tests pin them to pymc-marketing's own evaluated graph to 1e-11, and the
  generator never imports a modeling library, so it can grade one.
- **pymc-marketing adapter.** Fits `MMM(GeometricAdstock, LogisticSaturation)` on a panel
  and converts the posterior from the library's scaled units into the truth's units.

## Install

```bash
pip install "mmm-synth @ git+https://github.com/alexmarsh92/mmm-synth@v0.4.0"
pip install "mmm-synth[pymc] @ git+https://github.com/alexmarsh92/mmm-synth@v0.4.0"   # + adapter
```

Not on PyPI. Python 3.10+, numpy and pandas only for the core.

## Quick start

```python
from mmm_synth import EXAMPLE_SPEC, generate, write

frame, truth = generate(EXAMPLE_SPEC, seed=7, weeks=104,
                        channels=["tv", "search", "social"], controls=["promo"],
                        form="logistic")
frame.head()                     # week, t, tv, search, social, promo, y
truth["params"]                  # adstock_alpha, saturation_lam, saturation_beta per channel
truth["components"]["channel"]   # true weekly contribution, shape (weeks, channels)
write("out/demo", frame=frame, truth=truth)   # out/demo.panel.csv + out/demo.panel.truth.json
```

From a shell: `python -m mmm_synth --out out/demo --seed 7`.

`EXAMPLE_SPEC` is a neutral illustration with spend in arbitrary units. For a study, build your
own `PanelSpec`; every field is required except the start date.

## The data-generating process

For channel *c* and week *t*:

```text
spend[t, c]   = level[c] * LogNormal(0, spend_dispersion), with an exact number of zero weeks
adstock[t, c] = geometric_adstock(spend, alpha[c], l_max, normalize=True)
unit[t, c]    = hill(adstock; kappa[c], slope[c])   or   logistic(adstock; lam[c])
channel[t, c] = beta[c] * unit[t, c]
mu[t]         = intercept + sum_c channel[t, c] + controls[t] @ gamma_control
                + fourier(day_of_year[t]) @ gamma_fourier
y[t]          = mu[t] + Normal(0, sigma),   sigma = noise_ratio * sd(mu)
```

Per-channel values come from a `Spread(first, last, jitter)`: evenly spaced from `first` to
`last`, then jittered, so channels stay distinguishable and a new seed moves every parameter,
not just the noise. Adstock runs over `l_max` weeks of real spend before the panel starts
(`truth["carry"]`), so week 1 has a genuine history. The `truth` dict also records every
component, the noise draw and sigma, and `tests/test_panel_roundtrip.py` checks that
recomposing `y` from the truth alone reproduces it to 1e-9.

## Grading a model

```python
from mmm_synth import Tolerances, parameter_recovery, contribution_recovery, grade

params  = parameter_recovery(truth, {"adstock_alpha": alpha_draws, "saturation_beta": beta_draws})
contrib = contribution_recovery(frame, truth, contribution_draws)   # (draws, weeks, channels)
report  = grade(params, contrib, Tolerances(
    param_rel_error={"adstock_alpha": 0.3, "saturation_beta": 0.3},
    contribution_rel_error=0.15, share_abs_error=0.05, min_weekly_coverage=0.8))
report.passed, report.table()
```

Estimates must be in the truth's units. There is no built-in bar: what counts as "recovered"
depends on panel length, noise and the decision the model feeds, so `Tolerances` has no
defaults. The values above are an example only.

## Realistic market-level panels (0.2.0, recoverable by default since 0.3.0)

The national generator above is deliberately easy. `generate_geo` makes a panel with the
features of real market-level data: 40 geos of very different size, flighted and correlated
spend, planners who spend more when demand is already high, a national-only channel, slow and
late-peaking carryover, channels that saturate inside their range and channels that do not, an
effect that shifts at a date, and a baseline with a trend. The answer key records all of it.

**The default panel's truth can be recovered, and the key says how well.** `mmm_synth.oracle` is
least squares handed the true transforms; if even it cannot recover a channel, no model can on
that panel. On `REALISTIC_GEO_SPEC` five of six channels are recoverable (oracle within 15%,
standard error within 15% of the value) and one, `display`, is the planted exception, flagged
`recoverable: False` with its reason: grade a model there on honesty (a wide range, a caution),
not on a point. `contribution_recovery` reports a model's error beside the oracle's, so a grader
can say "model fault" or "data limit". **The truth saturates per head (spend per 1000 people), not
on absolute spend**; a model with no population input can only approximate it, and the key states
the half-saturation in per-head, per-geo-week and national units.

**Breaking in 0.3.0:** `REALISTIC_GEO_SPEC` now names the recoverable panel. The 0.2.0 panel, which
the oracle cannot recover on most channels, is `STRESS_GEO_SPEC`, bit-identical to what
`REALISTIC_GEO_SPEC` produced in 0.2.x. See `CHANGELOG.md`.

```python
from mmm_synth import (REALISTIC_GEO_SPEC, generate_geo, flag_recovery, geo_contribution_recovery,
                       oracle_over_seeds)

frame, truth = generate_geo(REALISTIC_GEO_SPEC, seed=1)   # one row per (week, geo)
truth["channel_truth"]["search"]       # roi, saturation basis and units, oracle error, recoverable?
truth["confounding"]                   # the feedback mechanism, its lag, per-channel strength
geo_contribution_recovery(truth, my_geo_contribution)      # (T, G, C) or (D, T, G, C)
flag_recovery(truth, saturates=my_flags, caution=my_cautions)
oracle_over_seeds(REALISTIC_GEO_SPEC)  # the oracle's error and SE per channel over seeds 1 to 12
```

Design, the planted features and the oracle tables are in `docs/geo-realistic.md`;
`python examples/recoverability_table.py [stress]` reprints them. `examples/geo_desk_check.py`
shows, without fitting anything Bayesian, that plain least squares given the true transforms
still misattributes several channels of the stress panel. `examples/panel_summary.py` puts any long panel's summary
shape next to another's. Carryover now also comes as delayed and Weibull (PDF and CDF) kernels,
pinned to pymc-marketing 1.3.0's evaluated graph in `tests/test_adstock_forms_parity.py`.

### Logistic truth (0.4.0)

Every geo channel has a true curve family, `GeoChannelSpec.saturation`: `"hill"` (the default;
an all-Hill spec is byte-identical to 0.3.0, panel and answer key) or `"logistic"`. Two named specs
share `REALISTIC_GEO_SPEC`'s size, spend and media share, so a result differs by the SHAPE of the
truth only: `LOGISTIC_GEO_SPEC` (all six channels logistic) and `MIXED_FAMILY_GEO_SPEC` (`search`,
the largest contributor, and `social`, a small recoverable one, logistic; the other four Hill).
The answer key says which: `channel_truth[c]["saturation"]["form"]` is `"logistic"` with its
rate `lam` and half-response point (no `kappa`, no `slope`), and `truth["form"]` is `"hill"`,
`"logistic"` or `"mixed"`. The oracle is handed each channel's true family.

```python
from mmm_synth import LOGISTIC_GEO_SPEC, MIXED_FAMILY_GEO_SPEC, generate_geo

frame, truth = generate_geo(MIXED_FAMILY_GEO_SPEC, seed=1)
truth["channel_truth"]["search"]["saturation"]   # {"form": "logistic", "lam": ..., "half_response_...": ...}
truth["channel_truth"]["video"]["saturation"]    # {"form": "hill", "kappa": ..., "slope": ...}
```

The mapping is one place, `transforms.logistic_lam_from_half_point`: `lam = ln(3) / half_point`, so
the logistic reaches half of `beta` where a Hill reaches it, and each market's half point is spread
by `kappa_geo_sd` exactly as a Hill `kappa` is. Calibration and oracle tables: `docs/geo-realistic.md`.

## Demo: does pymc-marketing recover the truth?

`examples/recover_pymc_marketing.py` generates a 104-week, three-channel logistic panel, fits
pymc-marketing 1.3.0 with its default priors and the panel's true `l_max` and Fourier order,
and grades the posterior.

**Measured** on one CPU box (x86_64, Python 3.13, numpyro sampler, run under `nice -n 19`),
2 chains x 500 draws after 500 tuning steps, seed 7. Re-running gives identical numbers;
only the wall time varies.

```text
panel: 104 weeks, channels ['tv', 'search', 'social'], seed 7, form logistic
fit: 2 chains x 500 draws (500 tune), sampler numpyro, 11 s wall, 0 divergences
parameter recovery (90% interval)
      parameter channel    true  estimate   lower   upper  rel_error  covered
  adstock_alpha      tv   0.184     0.161   0.125   0.199     -0.124     True
  adstock_alpha  search   0.432     0.360   0.309   0.410     -0.165    False
  adstock_alpha  social   0.681     0.536   0.462   0.608     -0.212    False
 saturation_lam      tv   0.009     0.010   0.008   0.011      0.109     True
 saturation_lam  search   0.005     0.005   0.004   0.005      0.002     True
 saturation_lam  social   0.004     0.003   0.002   0.005     -0.203     True
saturation_beta      tv 235.612   228.969 205.288 259.274     -0.028     True
saturation_beta  search 161.752   146.808 133.128 161.426     -0.092    False
saturation_beta  social 108.080    93.076  73.483 121.023     -0.139     True 
contribution and ROI recovery (90% interval)
channel  true_total  est_total  total_rel_error  total_covered  true_share  est_share  share_abs_error  true_roi  est_roi  weekly_coverage
     tv    9736.862  10203.021            0.048           True       0.349      0.409            0.060     0.954    0.999            0.875
 search    9777.678   8764.354           -0.104           True       0.350      0.351            0.001     0.305    0.273            0.846
 social    8420.185   5992.157           -0.288          False       0.301      0.240           -0.061     0.161    0.115            0.000 
grade against the example bar: FAIL
                     name channel  value  limit  passed
  adstock_alpha rel error      tv  0.124   0.30    True
  adstock_alpha rel error  search  0.165   0.30    True
  adstock_alpha rel error  social  0.212   0.30    True
saturation_beta rel error      tv  0.028   0.30    True
saturation_beta rel error  search  0.092   0.30    True
saturation_beta rel error  social  0.139   0.30    True
   contribution rel error      tv  0.048   0.15    True
          share abs error      tv  0.060   0.05   False
          weekly coverage      tv  0.875   0.80    True
   contribution rel error  search  0.104   0.15    True
          share abs error  search  0.001   0.05    True
          weekly coverage  search  0.846   0.80    True
   contribution rel error  social  0.288   0.15   False
          share abs error  social  0.061   0.05   False
          weekly coverage  social  0.000   0.80   False
```

The example bar fails, and that is the point of the tool: on this panel tv and search are
recovered within about 10% of their true contribution, while social is attributed 29% too
little, and its weekly 90% interval never contains the truth.

**One seed is one draw of the data**, so `examples/recovery_sweep.py` repeats the fit over
five seeds. **Measured**, same settings, seeds 1 to 5 (mean and sd over the five fits):

```text
5 seeds x 3 channels, 104 weeks, 2x500 draws, 45 s wall, 0 divergences total
         alpha_true  alpha_rel_err_mean  alpha_rel_err_sd  contrib_rel_err_mean  contrib_rel_err_sd  share_abs_err_mean  weekly_coverage_mean
channel                                                                                                                                      
tv            0.203              -0.160             0.048                -0.044               0.011               0.077                 0.923
search        0.442              -0.203             0.096                -0.187               0.131               0.011                 0.360
social        0.699              -0.323             0.080                -0.467               0.058              -0.088                 0.000
```

The error is systematic, not noise: adstock decay is underestimated on every channel, and the
longer a channel's carryover, the more contribution goes missing.

**Why (inferred).** The long-carryover channel is also the most saturated one, so its weekly
contribution barely moves (coefficient of variation 0.16 against 0.37 for tv at seed 7) and
the model cannot tell it apart from the intercept. The intercept absorbs it: the posterior
intercept sits about 10% above its true 500 on a seed-3 check. Quadrupling the panel to 416
weeks cut that channel's error from -52% to -29% on that seed, while cutting noise from 8%
to 1% of sd(mu) barely moved it (-48%). That points to identifiability and prior shrinkage
(the default `Beta(1, 3)` prior on alpha) rather than sampling noise.

**Limits.** These are three channels, one spec and five seeds on one library version. The
adapter fits the true model structure, so these numbers say nothing about choosing the
structure. The library zero-pads spend before week 1 while the truth uses real history,
which biases contributions slightly low in the first `l_max - 1` weeks.
`tests/test_adapter_pymc_marketing.py` checks that the adapter's unit conversion
reproduces the library's own contributions draw for draw.

## Tests

```bash
pip install -e ".[pymc,test]"
pytest
```

The parity and adapter tests need pymc-marketing and are skipped without it.

CI config is in `ci/github-ci.yml`. Move it to `.github/workflows/` to enable it.

## License

MIT. See [LICENSE](LICENSE).
