# Changelog

## 0.4.0

A geo channel's true response curve can be logistic. Nothing changes for existing specs: an
all-Hill spec (`REALISTIC_GEO_SPEC`, `STRESS_GEO_SPEC`, any spec that does not set the new field)
generates a byte-identical panel and answer key to 0.3.0, pinned by hash in
`tests/test_logistic_truth.py`.

Why: every geo panel had a Hill truth, so no test existed where the true curve family differs from
the one a model assumes.

Added
- `GeoChannelSpec.saturation`: `"hill"` (default) or `"logistic"`. A logistic channel reads
  `kappa_mult` as its half-response point, takes its rate from `lam = ln(3) / half point`
  (`transforms.logistic_lam_from_half_point`, `logistic_deriv`), spreads by market with
  `kappa_geo_sd` as a Hill `kappa` does, and must have `slope=1.0`.
- `LOGISTIC_GEO_SPEC` (all channels logistic) and `MIXED_FAMILY_GEO_SPEC` (`search` and `social`
  logistic): `REALISTIC_GEO_SPEC`'s size, spend and media share, calibrated so each channel's
  contribution share and degree of saturation sit close to its Hill counterpart's
  (`docs/geo-realistic.md`).
- Answer key, logistic channels: `saturation` is `{"form": "logistic", "lam", "half_response_*", ...}`
  with no `kappa` or `slope`; `truth["form"]` is `"hill"`, `"logistic"` or `"mixed"`; when a logistic
  channel exists, `params["saturation_lam"]` and `geo["lam"]` (NaN on Hill channels).
  `params["saturation_slope"]` is NaN on a logistic channel.

Changed
- The oracle, `channel_contribution_from_truth`, the p90 reading, `mroi_*` and the saturation flag
  read each channel's own family; no logistic channel is evaluated as a Hill anywhere.
- The README install line says v0.4.0.

## 0.3.0

**Breaking: the meaning of `REALISTIC_GEO_SPEC` changed.** It now names the recoverable panel. The
0.2.0 panel is `STRESS_GEO_SPEC`, bit-identical to what `REALISTIC_GEO_SPEC` produced in 0.1/0.2 (the
frame and every KPI component hash-match, `tests/test_recoverable.py`). Anything that generated
from `REALISTIC_GEO_SPEC` and committed the result must either regenerate it or switch to
`STRESS_GEO_SPEC` to keep the old bytes. Truth gains keys (it never lost any), so a recording taken
from the stress panel differs from a fresh one only in the added answer-key fields.

Why: on the 0.2.0 panel an oracle (least squares handed the true transforms) could not recover
TV, social, display, search or video on the default seed. Media was 16% of the KPI. A demo panel
should be one whose truth the data can support, with unrecoverable channels the exception.

Added
- `mmm_synth.oracle`: `oracle_fit(frame, truth)` and `oracle_over_seeds(spec, seeds)`. numpy only.
- Answer key, per channel: `oracle_rel_error`, `oracle_se`, `oracle_se_rel`, `recoverable`,
  `recoverable_reason`; `truth["recoverability_rule"]`, `truth["baseline_family"]` (the baseline
  has a trend), `truth["geo"]["base_level"]`, `summary["oracle_total_rel_error"]`.
- Answer key, per channel saturation: `basis` (`per_head`), `basis_note`, `kappa_per_1000_people`,
  `kappa_per_geo_week_at_mean_population`, `kappa_national_weekly_spend`.
- `GeoChannelSpec.deliberately_hard`: a reason string marks the channel as the planted exception
  (`recoverable: False`, `data_limit` in `caution_reasons`).
- `contribution_recovery` on a geo truth: columns `oracle_rel_error`, `oracle_se_rel`,
  `recoverable`, `reading`. `grade` grades a `recoverable: False` channel only on interval coverage.
- `STRESS_GEO_SPEC`, `DEFAULT_SEED`, `examples/recoverability_table.py`.

Changed
- `REALISTIC_GEO_SPEC`: media 34 to 35% of the KPI, five of six channels recoverable, `display` the
  planted exception; every channel except `direct_mail` uses geometric carryover; the era moves
  from display to social; milder spend correlation and demand feedback; lower observation noise.
- The README install line pointed at v0.1.0; it now says v0.3.0.

## 0.2.0

Realistic market-level (hierarchical geo) panels: `generate_geo`, `REALISTIC_GEO_SPEC`, delayed and
Weibull carryover, geo grading and flag recovery.

## 0.1.0

National panels, `generate`, and the grading helpers.
