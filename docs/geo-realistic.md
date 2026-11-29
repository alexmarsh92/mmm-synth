# Realistic market-level (hierarchical geo) panels

Design for `mmm_synth.geo` (0.2.0). Written before the code; the code follows it.

## Why

`panel.generate` makes one national series with geometric carryover and iid lognormal spend.
That is too easy to stand in for a real market-level panel, where spend is flighted, channels
move together, planners spend more when demand is already high, markets differ in size, and
carryover is not always geometric. A model graded on the easy panel proves little. This module
generates a panel that is hard in those same ways, and keeps the answer key.

The national generator is unchanged. Geo is a second entry point: `generate_geo(spec, seed=)`.

## Shape of the output

`generate_geo(GeoPanelSpec, seed=) -> (frame, truth)`.

- `frame`: long, one row per (week, geo), sorted by week then geo. Columns `week`, `t`, `geo`,
  `population`, one spend column per channel, one column per control, `y`.
- `truth["components"]["channel"]` has shape `(T, G, C)` (week, geo, channel); the national
  contribution is its sum over the geo axis. Rows of `frame` reshape to `(T, G)`.
- Same spec and seed give an identical frame and truth, bit for bit.

## One named default

`REALISTIC_GEO_SPEC`: 40 geos, 156 weeks, six paid channels, three controls, population spread
exactly 7x (smallest to largest). Every number is a field of the spec. Nothing is a hidden
default. Weeks and geos are spec fields, not arguments.

## Planted features (each recorded in `truth`)

**Hierarchy.**
- Population: log-population is skewed (a few large geos), pinned so max/min is exactly
  `population_spread`.
- Channel effect: geo effect = national `beta` times `lognormal(0, beta_geo_sd)`. This is the
  stated geo spread. Half-saturation `kappa` has its own geo spread (`kappa_geo_sd`).
- Carryover and Hill slope are shared nationally (no geo spread). Stated here so a model that
  lets them vary by geo is not credited for it.
- KPI and spend both scale with population; the response acts on per-capita adstocked spend.
- Baseline rate per person varies by geo (`base_geo_sd`).

**Realistic spend.**
- Flighting: each channel has a slow latent `s` (AR(1), persistence `flight_persistence`).
  The channel is ON when `s` exceeds its empirical quantile, so the on-share is exact
  (`on_share`). OFF weeks are exact zeros (dark weeks). Bursts (`burst_prob`, `burst_len`,
  `burst_mult`) add pulses.
- Co-movement: the innovations of `s` and of the weekly intensity noise share one stated
  correlation matrix (`spend_corr`). Flights and intensity therefore move together.
- National-only channel (`geo_targeted=False`): one national series, split evenly across
  geos, so every geo column holds the identical value (the national total over G).
  Per-capita exposure is then the same everywhere.
- Demand feedback: spend is multiplied by `exp(feedback * d[t - feedback_lag])`, where `d` is
  the standardized national base demand (trend, season, holidays, an unobserved national shock
  AR(1)). This is a known confounder; the shock is not in the frame.
- Geo launches (`launch_geo_share` of geos start the channel late) and geo steps
  (`step_geo_share` of geos change their spend level at a random week by `step_log_sd`).
- Geo-level noise: persistent geo weight, weekly geo multiplier, and `geo_coverage` (share of
  geo-weeks a targeted channel runs at all when nationally on).

**Hard response features (default spec).**

| channel | carryover | saturates inside range | other |
|---|---|---|---|
| `tv_linear` | geometric 0.80, 16-week window | no | national-only |
| `direct_mail` | Weibull PDF, late peak, 12 weeks | yes | pulses, launches |
| `search` | geometric 0.15 | yes | strongest demand feedback |
| `social` | geometric 0.35 | no | correlated with display/video |
| `display` | geometric 0.30 | no | era change: effect shifts at a date |
| `video` | delayed (peak at lag 2) | yes | steps |

Weibull CDF is supported too (and tested), but not used by the default spec.

**Baseline.** Trend, a slow national drift (smoothed random walk), yearly Fourier seasonality,
holidays, three controls, an unobserved national shock, and geo noise whose CV falls with
population (`noise_cv_floor`, `noise_cv_pop`). Media is a minority of the KPI; the realized
share is in `truth["summary"]`.

## Answer key

Per channel (`truth["channel_truth"][name]`): the form and true parameters; national and
per-geo weekly contribution (in `components`); `roi_panel`; `mroi_panel` (extra contribution per
extra dollar for +0.1% on every panel week); `mroi_at_mean_spend` (steady-state derivative at
each geo's mean exposure, spend-weighted); `saturates_within_observed_range` (+ the response
at the 90th percentile of observed exposure and the spec's threshold);
`caution_warranted` with `caution_reasons` (national-only, collinear, feedback-confounded);
era date and multiplier. Top level: `confounding` (mechanism, lag, per-channel coefficient,
driver), `era`, and `summary` (media share of KPI, signal-to-noise).

## Grading

- `contribution_recovery` accepts geo truth; the estimate may be national `(T, C)` or
  geo-resolved `(T, G, C)`, each optionally with a leading draws axis. A geo-resolved estimate
  is rolled up to national.
- `geo_contribution_recovery`: per channel, the median |relative error| of per-geo totals and
  the correlation of per-geo totals with the truth.
- `parameter_recovery` skips parameters that do not apply to a channel's form (true value NaN).
- `flag_recovery`: does the model's "saturates / diminishing returns seen" flag, and its
  "caution" flag, match the truth? `grade(..., flags=)` makes each mismatch a failed check.

## Forms

`transforms.py` gains delayed and Weibull (PDF and CDF) kernels in plain NumPy, pinned to
pymc-marketing 1.3.0's evaluated graph to 1e-11 in `tests/test_adstock_parity.py` (skips with
a stated reason when pymc-marketing is absent). Core stays numpy + pandas only.

## Calibration

To summary shapes only (spend mix, share of dark geo-weeks, population spread, noise level,
channel correlation), compared with Google Meridian's public simulated 40-geo, 156-week,
5-channel sample. `examples/panel_summary.py` computes the same summary for any long panel.
No client data is used or referenced.

## Not too easy (desk check, no Bayesian fit)

`examples/geo_desk_check.py` prints: channel correlations, media share of KPI, and a plain
least-squares share recovery against the truth (given the true transforms, the most generous
OLS can be). Results are in the PR description.
