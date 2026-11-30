# Realistic market-level (hierarchical geo) panels

Design for `mmm_synth.geo` (0.2.0), with the recoverability redesign of 0.3.0 at the end. The 0.2.0 text was written before the code; the code follows it.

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

## Two named specs (0.3.0)

`REALISTIC_GEO_SPEC` (the default, recoverable by design, see the last section) and `STRESS_GEO_SPEC` (the 0.2.0 panel, unchanged): each 40 geos, 156 weeks, six paid channels, three controls, population spread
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

**Hard response features (`STRESS_GEO_SPEC`, the 0.2.0 default; the 0.3.0 default is in the next section).**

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
OLS can be). Measured on `STRESS_GEO_SPEC` (the 0.2.0 panel), seeds 1 to 12:

- Realised national weekly spend correlation (seed 1): 0.5 to 0.7 among tv, social, display,
  0.34 to 0.51 for search and video with the others, about 0 for direct mail (planted
  independent). Mean absolute off-diagonal 0.36 on seed 1, the high end: across seeds 1 to 12
  it runs 0.18 to 0.36, typically about 0.26 (Meridian sample: 0.46). The stated 0.47 is the
  latent correlation; flighting and dark weeks dilute what is realised, and `truth` stores both.
- Media is 15 to 17% of the KPI. Within-geo noise is 75 to 83% of the variance once geo size is
  removed; at national level it is 20%.
- Least squares with the true kernel and curve, geo intercepts, trend, season and controls
  (`ols_geo`): 29 of 72 channel-seeds have the channel's total contribution off by more than
  50%, 7 of 72 get a negative effect, median share error 4.7 points. Summed to one national
  series (`ols_national`): 43 of 72 off by more than 50%, 11 negative, worst share error 45
  points. Handing least squares the unobserved demand shock (`ols_geo+shock`) cuts the
  search over-credit from +15% to +9% on average but leaves 22 of 72 off by more than 50%: in
  this spec most of the damage is collinearity and noise, with the planted confounder a smaller
  part.

## Against the Meridian sample

Same measures (`examples/panel_summary.py`), seed 1 against Google Meridian's public simulated
sample:

| measure | Meridian | stress spec (0.2.0 default) |
|---|---|---|
| geos x weeks x channels | 40 x 156 x 5 | 40 x 156 x 6 |
| KPI geo-mean max / min; p90 / p10 | 9.1; 4.2 | 11.0; 5.8 |
| national KPI CV | 0.069 | 0.082 |
| geo KPI log sd around a 13-week mean (median) | 0.32 | 0.27 |
| share of within-geo log KPI variance common to all geos by week | 0.05 | 0.08 |
| zero-spend share of geo-weeks | 3% to 64% | 3% (search) to 66% (direct mail) |
| mean abs. national spend correlation | 0.46 | 0.36 (seed 1; 0.18 to 0.36 over seeds 1 to 12) |
| spend mix, largest channel | 40% | 30% |

Known gaps: the stress spec is flightier than Meridian on direct mail and video, and a little
less correlated overall because direct mail is planted independent.


## Recoverable by design (0.3.0)

**What went wrong in 0.2.0.** The default panel was built too hard. Media was 16% of the KPI,
national weekly signal-to-noise was 0.11 to 0.61 per channel, and the oracle (below) could not
recover TV, social, display, search or video on the default seed. A model graded there was graded
against a number nobody could reach. Unrecoverable must be the exception in a demo dataset, not the
norm, so 0.3.0 makes `REALISTIC_GEO_SPEC` a panel whose truth the data can support and moves the
old panel to `STRESS_GEO_SPEC` (bit-identical, hash-tested; see the changelog).

**The oracle** (`mmm_synth.oracle`, numpy only). Weighted least squares on per-head KPI, handed the
true carryover kernels, the true saturation curve (national half-saturation and slope), the true
era factor, the true pre-panel spend, the geo levels and the true baseline family (linear trend,
yearly seasonality and holidays, each scaled by the geo's level, plus the controls). It is told
nothing about the geo spread of beta, kappa and seasonality, the AR(1) drift and shock in the
baseline, or the feedback that moves spend. It returns, per channel, the recovered contribution,
relative error and a standard error (cluster-robust by week and by geo, the larger). If the oracle
cannot recover a channel, no model can on this panel: that is what "the data can support the
answer" means here. `oracle_over_seeds(spec)` runs it over twelve seeds;
`examples/recoverability_table.py [stress]` prints the tables below.

**The rule** (`channel_truth[c]["recoverable"]`, stated in `truth["recoverability_rule"]`). On a
seed, the oracle's contribution is within 15% of the truth with a standard error at most 15% of
the truth, and the channel is not planted as deliberately hard. The spec-level rule adds: median
absolute error at most 15% over seeds 1 to 12. The key carries `oracle_rel_error`, `oracle_se`,
`oracle_se_rel`, `recoverable` and `recoverable_reason` per channel.

**Grading beside the oracle.** `contribution_recovery` on a geo truth adds `oracle_rel_error`,
`oracle_se_rel`, `recoverable` and `reading` next to the model's `total_rel_error`: "recovered",
"model fault: the oracle recovers this channel and the model does not", or "data limit: the oracle
cannot recover this channel". `grade` does not hold a model to point error on a `recoverable:
False` channel; its one check there is that the model's interval covers the truth.

**Saturation is per head, loudly.** In both specs the truth saturates on adstocked spend PER 1000
PEOPLE, not on absolute spend. A model with no population input can only approximate this. The key
states it per channel (`saturation.basis`) with the half-saturation in three units:
`kappa_per_1000_people`, `kappa_per_geo_week_at_mean_population` and `kappa_national_weekly_spend`.

**The baseline has a trend.** A linear rise of 8% of the baseline over the panel, plus a slow AR(1)
drift, yearly seasonality, holidays and a persistent shock, all scaled by each geo's level
(`truth["baseline_family"]`). A model with a flat base will credit the trend to media.

### The default spec

| channel | carryover (and why a model could be told it) | saturates inside range | other |
|---|---|---|---|
| `tv_linear` | geometric 0.60, 12 weeks (the slowest geometric channel; what a TV prior says) | no | national-only |
| `direct_mail` | Weibull PDF, late peak, 12 weeks (kept) | yes | pulses, launches |
| `search` | geometric 0.15, 4 weeks (fast, demand capture) | yes | mild feedback |
| `social` | geometric 0.35, 6 weeks | no | era: effect x0.7 from 2024-09-02, geo steps |
| `display` | geometric 0.30, 6 weeks | no | the one planted exception |
| `video` | geometric 0.50, 8 weeks | no | launches, steps, bursts |

Kept at strengths the oracle survives: 40 geos x 156 weeks, population spread 7x, flighting and
dark weeks, correlated spend (milder than 0.2.0: stated 0.05 to 0.50 off the diagonal), a
national-only channel, geo steps and launches, an era, a drifting baseline with a trend, demand
feedback (0.05 to 0.10, mild). Media is 34% to 35% of the KPI. Observation noise is lower than
0.2.0 (`noise_cv_floor` 0.04, `noise_cv_pop` 0.12 against 0.08 and 0.22).

**The exception.** `display` is 5% of spend and under 1% of the KPI, and its spend co-moves with
social's. Its oracle standard error is about 58% of its value, so it is flagged `recoverable:
False` with the reason in the key, and `caution_reasons` includes `data_limit`. A model is graded
there on honesty: a wide range that covers the truth, and a caution.

### Oracle tables (`examples/recoverability_table.py`, rule 15% / 15%, seeds 1 to 12)

Default spec (`REALISTIC_GEO_SPEC`):

| channel | error, seed 1 | SE, seed 1 | recoverable, seed 1 | median abs error | worst abs error | recoverable seeds |
|---|---|---|---|---|---|---|
| tv_linear | -7.8% | 5.7% | yes | 3.4% | 13.7% | 12/12 |
| direct_mail | -3.6% | 6.5% | yes | 5.7% | 12.3% | 12/12 |
| search | +4.3% | 6.6% | yes | 5.0% | 11.7% | 12/12 |
| social | -5.3% | 8.2% | yes | 6.1% | 16.8% | 11/12 |
| display (planted exception) | +94.5% | 58.0% | no | 59.8% | 175.9% | 0/12 |
| video | -0.8% | 5.8% | yes | 6.6% | 13.5% | 12/12 |
| total media | -0.3% | | | 1.1% | 5.7% | |

Media share of the KPI: 34.8% on seed 1, 33.7% to 35.3% over seeds 1 to 12.

Stress spec (`STRESS_GEO_SPEC`, the 0.2.0 panel), same oracle:

| channel | error, seed 1 | SE, seed 1 | recoverable, seed 1 | median abs error | worst abs error | recoverable seeds |
|---|---|---|---|---|---|---|
| tv_linear | -32.3% | 83.1% | no | 86.3% | 427.8% | 0/12 |
| direct_mail | -16.7% | 14.9% | no | 12.7% | 31.7% | 5/12 |
| search | +49.7% | 27.0% | no | 24.6% | 49.7% | 0/12 |
| social | -13.6% | 68.0% | no | 43.0% | 153.7% | 0/12 |
| display | -52.8% | 67.5% | no | 68.8% | 288.3% | 0/12 |
| video | +7.5% | 15.2% | no | 17.2% | 45.4% | 0/12 |
| total media | +8.0% | | | 12.8% | 49.4% | |

Media share of the KPI: 15.7% on seed 1. (These stress numbers use the packaged oracle, which
scales the baseline by geo level and uses the true pre-panel spend; they differ in detail from
the earlier desk check above, which used an additive baseline, and agree on which channels fail.)

Targets and where they hold (asserted in `tests/test_recoverable.py`): at least 5 of 6 channels
recoverable on seed 1 (5 of 6); at least 4 channels recoverable on 12 of 12 seeds (4: tv, mail,
search, video; social is 11 of 12); total media within 5% on seed 1 (0.3%) and in median over 12
seeds (1.1%), but NOT on every seed: the worst of the twelve is 5.7%; media a realistic share of
the KPI (34 to 35%); exactly one planted exception. The same oracle on seeds 13 to 24 (not
asserted): tv, mail, search and social recoverable on 12 of 12, video 11 of 12.

## A true curve that is not Hill (0.4.0)

Through 0.3.0 every geo channel's true response was a Hill curve, so no test existed where the true
family differs from the one a model assumes. `GeoChannelSpec.saturation` (`"hill"` by default, or
`"logistic"`) plants the family per channel. An all-Hill spec is byte-identical to 0.3.0
(`tests/test_logistic_truth.py` pins the frame and the whole answer key by hash).

**The mapping, in one place** (`transforms.logistic_lam_from_half_point`). The logistic is the one
the national generator already uses, `(1 - e^(-lam x)) / (1 + e^(-lam x))`, 0 at 0 and 1 at the
ceiling. It reaches half of its ceiling at `x = ln(3) / lam`. A Hill channel is placed by its
half-saturation point `kappa`; a logistic channel is placed by the same number read as its
half-RESPONSE point, so `lam = ln(3) / kappa`. Markets differ the same way under both: the market
half point is the national one times `exp(kappa_geo_sd z - kappa_geo_sd^2 / 2)`, so a market whose
half point is 10% above the national one has a rate 10% below it, as its Hill `kappa` is 10%
above. A logistic channel has no slope (the spec refuses `slope != 1.0` rather than ignore it).
Derivatives, `unit_response_at_p90`, `mroi_*`, the saturation flag, the oracle and
`channel_contribution_from_truth` all read the channel's own family.

**The key.** A logistic channel's `saturation` is `{"form": "logistic", "lam", "half_response_mult",
"half_response_per_1000_people", ..._per_geo_week_at_mean_population, ..._national_weekly_spend,
"mapping", "basis", "basis_note"}`: no `kappa`, no `slope`, so nothing can read a Hill number off it.
`truth["form"]` is `"hill"`, `"logistic"` or `"mixed"`. Only when a logistic channel exists does the
truth gain `params["saturation_lam"]` and `geo["lam"]` (NaN on Hill channels); `saturation_slope` is
NaN on logistic channels.

**Two named specs**, both `REALISTIC_GEO_SPEC` with different curves (spend, carryover, flighting,
era, geo spread, noise and the spend columns of the frame are unchanged):

- `LOGISTIC_GEO_SPEC`: all six channels logistic.
- `MIXED_FAMILY_GEO_SPEC`: `search` (the largest contributor, 11.5% of the KPI, a third of media,
  saturating inside its range) and `social` (4.4%, among the smaller recoverable contributors, with
  an era shift and market-level steps) logistic; `tv_linear`, `direct_mail`, `display` and `video`
  Hill. `display` stays Hill because it is the planted exception, where a family change could not
  be told from noise.

**Calibration** (mean of seeds 1 to 3). Each logistic channel's half-response multiple is chosen so
its unit response at the median and p90 of adstocked exposure sits close to the Hill channel's (a
logistic cannot match a Hill's S shape at both points, so the fit is least squares over the two),
and its `beta_share` is then scaled so its total contribution equals the Hill channel's:

| channel | share of KPI, Hill / logistic | ceiling reached at median exposure, Hill / logistic | at p90 exposure, Hill / logistic |
|---|---|---|---|
| tv_linear | 7.10% / 7.11% | 27.3% / 20.6% | 53.2% / 56.0% |
| direct_mail | 7.03% / 7.02% | 61.9% / 59.5% | 88.4% / 96.8% |
| search | 11.49% / 11.50% | 67.4% / 63.6% | 83.4% / 90.3% |
| social | 4.43% / 4.44% | 23.3% / 19.1% | 43.0% / 44.8% |
| display | 0.55% / 0.54% | 23.2% / 21.7% | 42.1% / 42.8% |
| video | 3.83% / 3.83% | 19.1% / 16.0% | 37.3% / 38.6% |

Media is 34.8% (Hill), 34.9% (logistic) and 34.9% (mixed) of the KPI on seed 1. The gaps in the
ceiling columns are the shape difference the specs exist to carry: the logistic climbs faster at
low exposure than a Hill with slope above 1, and flattens harder at high exposure.

**Oracle on the logistic specs** (the oracle is handed each channel's true family; seeds 1 to 12):

| channel | median abs error, Hill / logistic / mixed | worst abs error, Hill / logistic / mixed | recoverable seeds, Hill / logistic / mixed |
|---|---|---|---|
| tv_linear | 3.4% / 2.7% / 3.5% | 13.7% / 11.0% / 13.7% | 12 / 12 / 12 |
| direct_mail | 5.7% / 6.0% / 5.7% | 12.3% / 11.3% / 12.1% | 12 / 12 / 12 |
| search | 5.0% / 3.2% / 3.5% | 11.7% / 10.4% / 10.4% | 12 / 12 / 12 |
| social | 6.1% / 5.0% / 5.7% | 16.8% / 14.3% / 14.3% | 11 / 12 / 12 |
| display (planted exception) | 59.8% / 59.9% / 61.3% | 175.9% / 165.0% / 174.6% | 0 / 0 / 0 |
| video | 6.6% / 5.1% / 6.9% | 13.5% / 12.9% / 13.5% | 12 / 12 / 12 |
| total media | 1.1% / 1.1% / 1.3% | 5.7% / 5.0% / 5.2% | |

`python examples/recoverability_table.py [stress|logistic|mixed]` reprints the per-spec tables.
