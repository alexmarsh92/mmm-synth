"""The geo generator plants what the design says it plants, and every plant is measurable in the frame."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mmm_synth import (REALISTIC_GEO_SPEC, GeoPanelSpec, channel_contribution_from_truth, generate_geo,
                       read_frame, read_truth, write)
from mmm_synth.panel import _jsonable as _jsonable_for_compare

SPEC = REALISTIC_GEO_SPEC
SEEDS = (1, 2, 3)
NAMES = SPEC.channel_names


@pytest.fixture(scope="module")
def panel():
    return generate_geo(SPEC, seed=7)


def national(frame, name):
    return frame.groupby("t")[name].sum().to_numpy()


# ---- reproducibility ----------------------------------------------------------------------------


def test_same_seed_is_bit_for_bit_identical_and_other_seed_differs(panel):
    f1, t1 = panel
    f2, t2 = generate_geo(SPEC, seed=7)
    pd.testing.assert_frame_equal(f1, f2, check_exact=True)
    assert json.dumps(_jsonable_for_compare(t1), sort_keys=True) == json.dumps(_jsonable_for_compare(t2), sort_keys=True)
    f3, _ = generate_geo(SPEC, seed=8)
    assert not np.array_equal(f1["y"].to_numpy(), f3["y"].to_numpy())


# ---- shape and hierarchy ------------------------------------------------------------------------


def test_shape_and_population_spread_match_the_spec(panel):
    frame, truth = panel
    assert frame["geo"].nunique() == 40 and frame["t"].nunique() == 156 and len(frame) == 40 * 156
    pop = frame.groupby("geo")["population"].first()
    assert pop.max() / pop.min() == pytest.approx(7.0, rel=1e-12)
    assert pop.mean() == pytest.approx(SPEC.population_mean, rel=1e-12)
    assert list(frame.sort_values(["t", "geo"]).index) == list(frame.index)  # t-major, geo-minor
    assert truth["components"]["channel"].shape == (156, 40, len(NAMES))


def test_spend_and_kpi_scale_with_population(panel):
    frame, _ = panel
    per_geo = frame.groupby("geo")[["population", "y", "direct_mail", "search"]].sum()
    for col in ("y", "search"):  # spend carries a persistent geo weight, so it tracks size less tightly
        assert np.corrcoef(np.log(per_geo["population"]), np.log(per_geo[col]))[0, 1] > 0.8


def test_geo_effects_are_related_not_identical(panel):
    _, truth = panel
    beta_nat = truth["params"]["saturation_beta"]
    ratio = np.log(truth["geo"]["beta"] / beta_nat)
    assert ratio.std() == pytest.approx(SPEC.beta_geo_sd, abs=0.06)  # pooled over 40 x 6 draws
    assert (np.abs(ratio).max(axis=0) > 0.1).all()  # every channel varies by geo
    assert np.exp(ratio).mean() == pytest.approx(1.0, abs=0.06)  # the national value is the centre
    assert truth["geo_spread"]["carryover"] == "shared nationally"


# ---- realistic spend ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tv_linear", "search", "social", "display"])
def test_flighting_dark_weeks_are_exact_zeros_at_the_stated_share(panel, name):
    frame, _ = panel
    spec = next(c for c in SPEC.channels if c.name == name)
    dark = (national(frame, name) == 0).mean()
    assert dark == pytest.approx(1.0 - spec.on_share, abs=1.0 / 156)


def test_flights_come_in_spells_not_coin_flips(panel):
    frame, _ = panel
    on = national(frame, "social") > 0
    switches = int((on[1:] != on[:-1]).sum())
    iid_switches = 2 * on.mean() * (1 - on.mean()) * 155
    assert switches < 0.6 * iid_switches


def test_pulsed_channel_has_bursts_far_above_its_typical_spend(panel):
    frame, _ = panel
    s = national(frame, "direct_mail")
    pos = s[s > 0]
    assert (s == 0).mean() > 0.3
    assert pos.max() > 3.0 * np.median(pos)


def test_national_only_channel_is_identical_in_every_geo_and_others_are_not(panel):
    frame, truth = panel
    per_week = frame.groupby("t")["tv_linear"].nunique()
    assert (per_week == 1).all()
    for name in NAMES:
        if name != "tv_linear":
            live = national(frame, name) > 0  # dark weeks are all-zero in every geo by construction
            assert (frame.groupby("t")[name].nunique().to_numpy()[live] > 1).all()
    assert truth["channel_truth"]["tv_linear"]["geo_targeted"] is False


def test_correlation_is_planted_and_close_to_stated(panel):
    frame, truth = panel
    realised = np.corrcoef(np.column_stack([national(frame, n) for n in NAMES]).T)
    np.testing.assert_allclose(realised, truth["spend_corr_realised"], atol=1e-12)
    j = {n: i for i, n in enumerate(NAMES)}
    assert realised[j["social"], j["display"]] > 0.45
    assert realised[j["display"], j["video"]] > 0.35
    iid = replace(SPEC, spend_corr=tuple(tuple(float(i == k) for k in range(len(NAMES)))
                                         for i in range(len(NAMES))))
    f0, _ = generate_geo(iid, seed=7)
    r0 = np.corrcoef(np.column_stack([national(f0, n) for n in NAMES]).T)
    off = ~np.eye(len(NAMES), dtype=bool)
    assert np.abs(realised[off]).mean() > np.abs(r0[off]).mean() + 0.1


def _lag_profile(spec, seed, max_lag=12):
    frame, truth = generate_geo(spec, seed=seed)
    d = truth["confounding"]["driver"]
    x = np.log(national(frame, "search"))
    prof = []
    for k in range(max_lag + 1):
        prof.append(np.corrcoef(x[k:], d[: len(d) - k])[0, 1])
    return np.array(prof)


@pytest.mark.parametrize("lag", [2, 8])
def test_demand_feedback_is_detectable_at_its_stated_lag(lag):
    prof = _lag_profile(replace(SPEC, feedback_lag=lag), seed=3)
    assert abs(int(np.argmax(prof)) - lag) <= 1, prof.round(2)
    assert prof[lag] > 0.3


def test_no_feedback_means_no_lagged_demand_signal():
    spec = SPEC.replace_channel("search", feedback=0.0)
    with_fb = _lag_profile(SPEC, seed=3)[4]
    without = _lag_profile(spec, seed=3)[4]
    assert with_fb > without + 0.2


def test_geo_launches_and_steps_are_in_the_frame(panel):
    frame, truth = panel
    spec_mail = next(c for c in SPEC.channels if c.name == "direct_mail")
    launched = np.flatnonzero(~np.isnan(truth["launch_week"][:, NAMES.index("direct_mail")]))
    assert len(launched) == round(spec_mail.launch_geo_share * 40)
    wide = frame.pivot(index="t", columns="geo", values="direct_mail")
    for g in launched:
        w = int(truth["launch_week"][g, NAMES.index("direct_mail")])
        assert (wide.iloc[:w, g] == 0).all()
    j = NAMES.index("video")
    stepped = np.flatnonzero(~np.isnan(truth["step_week"][:, j]))
    assert len(stepped) == round(next(c for c in SPEC.channels if c.name == "video").step_geo_share * 40)
    assert (truth["step_mult"][stepped, j] != 1.0).all()


# ---- hard response features ---------------------------------------------------------------------


def test_forms_planted_per_channel(panel):
    _, truth = panel
    assert truth["adstock_forms"] == ["geometric", "weibull_pdf", "geometric", "geometric", "geometric", "delayed"]
    p = truth["params"]
    assert p["adstock_alpha"][0] == 0.8 and truth["adstock_l_max"][0] == 16  # slow TV, long window
    assert np.isnan(p["adstock_alpha"][1]) and p["adstock_lam"][1] == 4.0   # direct mail: Weibull
    assert p["adstock_theta"][5] == 2.0 and np.isnan(p["adstock_theta"][0])  # video: delayed


@pytest.mark.parametrize("seed", SEEDS)
def test_some_channels_saturate_inside_their_range_and_some_do_not(seed):
    _, truth = generate_geo(SPEC, seed=seed)
    flags = {n: truth["channel_truth"][n]["saturates_within_observed_range"] for n in NAMES}
    assert flags == {"tv_linear": False, "direct_mail": True, "search": True, "social": False,
                     "display": False, "video": True}


def test_era_change_is_in_the_truth_and_in_the_contribution(panel):
    frame, truth = panel
    assert truth["era"] == {"display": {"date": "2024-09-02", "beta_mult": 0.5}}
    j = NAMES.index("display")
    # same channel, same spend, half the effect after the date: the era-free rebuild is ~2x after it
    no_era = SPEC.replace_channel("display", era_date=None, era_beta_mult=1.0)
    f2, t2 = generate_geo(no_era, seed=7)
    after = (frame["week"].drop_duplicates() >= pd.Timestamp("2024-09-02")).to_numpy()
    assert after.sum() > 40
    ratio = (truth["components"]["channel"][after, :, j].sum() /
             t2["components"]["channel"][after, :, j].sum())
    assert ratio == pytest.approx(0.5, abs=0.02)
    before = ~after
    assert truth["components"]["channel"][before, :, j].sum() == pytest.approx(
        t2["components"]["channel"][before, :, j].sum(), rel=1e-9)


def test_weibull_cdf_and_delayed_forms_run_end_to_end():
    spec = SPEC.replace_channel("search", form="weibull_cdf", adstock={"lam": 6.0, "k": 1.5}, l_max=10)
    frame, truth = generate_geo(spec, seed=5)
    assert truth["adstock_forms"][2] == "weibull_cdf"
    got = channel_contribution_from_truth(frame, truth)
    np.testing.assert_allclose(got, truth["components"]["channel"], rtol=1e-9, atol=1e-9)


# ---- baseline ------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_media_is_a_minority_of_the_kpi_and_noise_is_stated(seed):
    _, truth = generate_geo(SPEC, seed=seed)
    s = truth["summary"]
    assert 0.08 < s["media_share_of_kpi"] < 0.35
    # geo-week data is mostly noise once geo size is removed; the share is stated, not hidden
    assert 0.5 < s["within_geo_noise_share_of_variance"] < 0.9
    assert s["national_noise_share_of_variance"] < 0.3  # aggregating 40 geos averages most of it out
    assert truth["noise_cv"].min() >= SPEC.noise_cv_floor
    np.testing.assert_allclose(truth["noise_cv"], np.sqrt(
        SPEC.noise_cv_floor**2 + SPEC.noise_cv_pop**2 / (truth["geo"]["population"] / truth["geo"]["population"].mean())))


def test_seasonality_holidays_trend_are_in_the_components(panel):
    _, truth = panel
    c = truth["components"]
    assert np.ptp(c["seasonality"].sum(axis=1)) > 0 and np.ptp(c["holiday"].sum(axis=1)) > 0
    assert c["trend"].sum(axis=1)[-1] > c["trend"].sum(axis=1)[0]


# ---- answer key ----------------------------------------------------------------------------------

CHANNEL_KEYS = {"form", "adstock", "l_max", "saturation", "beta", "geo_targeted", "spend_total",
                "contribution_total", "roi_panel", "mroi_panel", "mroi_at_mean_spend",
                "observed_exposure_p90", "unit_response_at_p90", "saturates_within_observed_range",
                "on_share_realised", "dark_week_share_realised", "max_abs_corr_with_other_channel",
                "feedback", "caution_warranted", "caution_reasons", "era_date", "era_beta_mult"}


def test_truth_fields_are_complete(panel):
    frame, truth = panel
    assert {"params", "geo", "confounding", "era", "components", "channel_truth", "summary", "mu",
            "noise", "carry_spend", "spend_corr_stated", "spend_corr_realised"} <= set(truth)
    assert set(truth["channel_truth"]) == set(NAMES)
    for n in NAMES:
        ct = truth["channel_truth"][n]
        assert CHANNEL_KEYS <= set(ct), CHANNEL_KEYS - set(ct)
        assert ct["roi_panel"] > 0 and ct["mroi_panel"] > 0 and ct["mroi_at_mean_spend"] > 0
        assert ct["spend_total"] == pytest.approx(float(frame[n].sum()), rel=1e-12)
    conf = truth["confounding"]
    assert conf["lag_weeks"] == SPEC.feedback_lag and set(conf["coefficient"]) == set(NAMES)
    assert len(conf["driver"]) == 156 and conf["mechanism"]


def test_components_sum_to_mu_and_mu_plus_noise_is_y(panel):
    frame, truth = panel
    c = truth["components"]
    parts = (c["base"] + c["trend"] + c["drift"] + c["seasonality"] + c["holiday"] + c["shock"]
             + c["channel"].sum(axis=2) + c["control"].sum(axis=2))
    np.testing.assert_allclose(parts, truth["mu"], rtol=1e-12)
    np.testing.assert_allclose(frame["y"].to_numpy().reshape(156, 40), truth["mu"] + truth["noise"], rtol=1e-12)
    assert frame["y"].min() > 0


def test_contribution_is_recomposed_from_frame_and_truth_alone(panel):
    frame, truth = panel
    got = channel_contribution_from_truth(frame, truth)
    np.testing.assert_allclose(got, truth["components"]["channel"], rtol=1e-9, atol=1e-9)


def test_mroi_is_a_real_derivative_and_roi_matches_totals(panel):
    _, truth = panel
    for n in NAMES:
        ct = truth["channel_truth"][n]
        assert ct["roi_panel"] == pytest.approx(ct["contribution_total"] / ct["spend_total"], rel=1e-12)
    # a saturating channel earns less on the margin than on average; a barely-saturated one is near equal
    assert truth["channel_truth"]["direct_mail"]["mroi_panel"] < 0.6 * truth["channel_truth"]["direct_mail"]["roi_panel"]
    assert truth["channel_truth"]["tv_linear"]["mroi_panel"] > 0.6 * truth["channel_truth"]["tv_linear"]["roi_panel"]


def test_caution_reasons_follow_the_planted_features(panel):
    _, truth = panel
    ct = truth["channel_truth"]
    assert "national_only" in ct["tv_linear"]["caution_reasons"]
    assert "feedback_confounded" in ct["search"]["caution_reasons"]
    assert "collinear" in ct["social"]["caution_reasons"]
    assert ct["direct_mail"]["caution_warranted"] is False


def test_write_and_read_round_trip(tmp_path, panel):
    frame, truth = panel
    fp, tp = write(tmp_path / "geo", frame=frame, truth=truth)
    back = read_truth(tp)
    assert back["kind"] == "geo" and back["channels"] == tuple(NAMES)
    np.testing.assert_array_equal(back["components"]["channel"], truth["components"]["channel"])
    np.testing.assert_array_equal(back["params"]["adstock_alpha"], truth["params"]["adstock_alpha"])  # NaN kept
    np.testing.assert_array_equal(back["geo"]["beta"], truth["geo"]["beta"])
    f2 = read_frame(fp, back)
    np.testing.assert_allclose(f2["y"], frame["y"], rtol=1e-12)
    np.testing.assert_allclose(channel_contribution_from_truth(f2, back), truth["components"]["channel"],
                               rtol=1e-8, atol=1e-8)


# ---- refusals ------------------------------------------------------------------------------------


def test_spec_refuses_what_would_hide_a_choice():
    with pytest.raises(ValueError, match="positive definite"):
        replace(SPEC, spend_corr=tuple(tuple(1.0 for _ in NAMES) for _ in NAMES))
    with pytest.raises(ValueError, match="symmetric"):
        replace(SPEC, spend_corr=SPEC.spend_corr[:-1])
    with pytest.raises(ValueError, match="unknown adstock form"):
        SPEC.replace_channel("search", form="exponential")
    with pytest.raises(ValueError, match="takes exactly"):
        SPEC.replace_channel("search", form="delayed")  # alpha only, no theta
    with pytest.raises(ValueError, match="unique"):
        replace(SPEC, channels=(SPEC.channels[0], SPEC.channels[0]))
    with pytest.raises(KeyError):
        SPEC.replace_channel("radio", on_share=0.5)
    with pytest.raises(ValueError, match="era_beta_mult without"):
        SPEC.replace_channel("search", era_beta_mult=0.5)
    assert isinstance(SPEC, GeoPanelSpec)
