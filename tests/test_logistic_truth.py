"""A geo channel's TRUE response curve can be logistic, and the key, the derivatives and the oracle say so.

Pinned here: an all-Hill spec is byte-identical to v0.3.0 (frame and whole answer key); a logistic
channel's contribution equals a hand computation; the key's marginal return equals a finite
difference of that curve; no logistic channel carries a Hill number; the oracle is handed each
channel's true family and recovers the logistic panels about as well as the Hill one; and the two
named logistic specs differ from `REALISTIC_GEO_SPEC` in the SHAPE of the truth, not its size.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from mmm_synth import (LOGISTIC_GEO_SPEC, MAX_REL_ERROR, MIXED_FAMILY_GEO_SPEC, REALISTIC_GEO_SPEC, SEEDS,
                       STRESS_GEO_SPEC, generate_geo, oracle_over_seeds)
from mmm_synth.geo import GeoChannelSpec, channel_contribution_from_truth, restore_geo_truth
from mmm_synth.panel import _jsonable
from mmm_synth.transforms import adstock_kernel, kernel_adstock

# sha256 of the frame (CSV) and the whole JSON-ready answer key, measured on v0.3.0 (main at e4956c1)
V030_DIGEST = {
    ("realistic", 1): "c6d43cc624880e7f5372164f33112ac8fc47d31a92a119d4d05e3e2f86523577",
    ("realistic", 2): "08dc0f9d38c63df9d432769ac8d8888042e3c2e87c79c8c6befa342eb61a6044",
    ("stress", 1): "6c9fe0c6a8aa44cad43c54eac8799cf339ba4fb340434786216e846c5d49af52",
    ("stress", 2): "67848e663f20e0bcb77f64885b2453c6f559258512c7be3ed9034af08b5bb6ee",
}
SPECS = {"realistic": REALISTIC_GEO_SPEC, "stress": STRESS_GEO_SPEC}


def _frame_and_key_digest(spec, seed) -> str:
    frame, truth = generate_geo(spec, seed=seed)
    h = hashlib.sha256()
    h.update(frame.to_csv(index=False).encode())
    h.update(json.dumps(_jsonable(truth), sort_keys=True).encode())
    return h.hexdigest()


# ---- the default family changes nothing --------------------------------------------------------


@pytest.mark.parametrize("which,seed", sorted(V030_DIGEST))
def test_an_all_hill_spec_is_byte_identical_to_v030_panel_and_answer_key(which, seed):
    assert _frame_and_key_digest(SPECS[which], seed) == V030_DIGEST[(which, seed)]


def test_hill_is_the_default_family_and_naming_it_changes_nothing():
    assert all(c.saturation == "hill" for c in REALISTIC_GEO_SPEC.channels)
    named = replace(REALISTIC_GEO_SPEC, channels=tuple(replace(c, saturation="hill")
                                                       for c in REALISTIC_GEO_SPEC.channels))
    assert _frame_and_key_digest(named, 1) == V030_DIGEST[("realistic", 1)]


def test_an_all_hill_key_has_no_logistic_keys():
    _, truth = generate_geo(REALISTIC_GEO_SPEC, seed=1)
    assert truth["form"] == "hill" and "saturation_lam" not in truth["params"] and "lam" not in truth["geo"]


# ---- a logistic channel is what it says ---------------------------------------------------------


def _tiny_spec(saturation="logistic"):
    base = REALISTIC_GEO_SPEC
    ch = replace(base.channels[2], name="search", saturation=saturation, slope=1.0 if saturation == "logistic" else 1.3,
                 kappa_mult=1.0, beta_share=0.3, era_date=None, era_beta_mult=1.0, geo_coverage=1.0, launch_geo_share=0.0,
                 step_geo_share=0.0, on_share=1.0, adstock={"alpha": 0.5}, l_max=2, deliberately_hard=None)
    return replace(base, geos=3, weeks=10, channels=(ch,), spend_corr=((1.0,),), yearly=0, holidays=(),
                   controls=("price_index",), control_shares=(-0.06,))


def test_a_logistic_contribution_equals_a_hand_computation_on_a_tiny_panel():
    frame, truth = generate_geo(_tiny_spec(), seed=7)
    T, G, alpha = 10, 3, 0.5
    pop = truth["geo"]["population"]
    spend = np.vstack([truth["carry_spend"][:, :, 0], frame.sort_values(["t", "geo"])["search"].to_numpy().reshape(T, G)])
    P = int(truth["carry_weeks"])
    want = np.zeros((T, G))
    for t in range(T):
        for g in range(G):
            now, before = spend[P + t, g] / pop[g], spend[P + t - 1, g] / pop[g]
            ad = (now + alpha * before) / (1.0 + alpha)  # normalized two-tap geometric kernel
            lam = math.log(3.0) / truth["geo"]["kappa"][g, 0]  # half-response point -> rate
            unit = (1.0 - math.exp(-lam * ad)) / (1.0 + math.exp(-lam * ad))
            want[t, g] = pop[g] * truth["geo"]["beta"][g, 0] * unit
    np.testing.assert_allclose(truth["components"]["channel"][:, :, 0], want, rtol=1e-12)
    np.testing.assert_allclose(channel_contribution_from_truth(frame, truth)[:, :, 0], want, rtol=1e-12)
    # and a Hill channel on the same tiny panel is NOT the same number
    _, hill_truth = generate_geo(_tiny_spec("hill"), seed=7)
    assert not np.allclose(hill_truth["components"]["channel"][:, :, 0], want, rtol=1e-3)


def test_the_logistic_half_response_point_gives_half_the_ceiling():
    _, truth = generate_geo(_tiny_spec(), seed=7)
    s = truth["channel_truth"]["search"]["saturation"]
    assert (1 - math.exp(-s["lam"] * s["half_response_per_1000_people"])) / \
           (1 + math.exp(-s["lam"] * s["half_response_per_1000_people"])) == pytest.approx(0.5, abs=1e-12)


def _mean_adstock_by_geo(frame, truth, j):
    T, G, ch = truth["weeks"], len(truth["geos"]), list(truth["channels"])
    pop = truth["geo"]["population"]
    sp = frame.sort_values(["t", "geo"])[ch].to_numpy().reshape(T, G, len(ch))
    sp = np.concatenate([truth["carry_spend"], sp])
    ct = truth["channel_truth"][ch[j]]
    w = adstock_kernel(truth["adstock_forms"][j], truth["adstock_l_max"][j], normalize=True, **ct["adstock"])
    return kernel_adstock(sp[:, :, j] / pop, w)[truth["carry_weeks"]:].mean(axis=0), sp[truth["carry_weeks"]:, :, j].sum(axis=0)


def _unit(form, x, half_or_kappa, slope):
    if form == "hill":
        return x**slope / (half_or_kappa**slope + x**slope)
    lam = math.log(3.0) / half_or_kappa
    return (1.0 - np.exp(-lam * x)) / (1.0 + np.exp(-lam * x))


@pytest.mark.parametrize("spec", [LOGISTIC_GEO_SPEC, MIXED_FAMILY_GEO_SPEC], ids=["logistic", "mixed"])
def test_the_key_marginal_return_equals_a_finite_difference_of_the_true_curve(spec):
    frame, truth = generate_geo(spec, seed=1)
    for j, c in enumerate(spec.channels):
        key = truth["channel_truth"][c.name]
        form = key["saturation"]["form"]
        assert form == c.saturation
        xbar, w = _mean_adstock_by_geo(frame, truth, j)
        half = truth["geo"]["kappa"][:, j]
        slope = truth["params"]["saturation_slope"][j]
        beta = truth["geo"]["beta"][:, j]
        era = 1.0 if c.era_date is None else c.era_beta_mult
        h = 1e-6 * xbar
        d = beta * era * (_unit(form, xbar + h, half, slope) - _unit(form, xbar - h, half, slope)) / (2 * h)
        assert key["mroi_at_mean_spend"] == pytest.approx(float((d * w).sum() / w.sum()), rel=1e-5), c.name
        p90 = key["observed_exposure_p90"]
        assert key["unit_response_at_p90"] == pytest.approx(
            float(_unit(form, p90, truth["params"]["saturation_kappa"][j], slope)), rel=1e-12), c.name


def test_no_logistic_channel_carries_a_hill_number_and_the_key_names_each_family():
    for spec, want in ((LOGISTIC_GEO_SPEC, "logistic"), (MIXED_FAMILY_GEO_SPEC, "mixed")):
        _, truth = generate_geo(spec, seed=1)
        assert truth["form"] == want
        for j, c in enumerate(spec.channels):
            s = truth["channel_truth"][c.name]["saturation"]
            if c.saturation == "logistic":
                assert s["form"] == "logistic" and s["lam"] > 0
                assert not {"kappa", "slope", "kappa_mult"} & set(s)
                assert math.isnan(truth["params"]["saturation_slope"][j])
                assert truth["params"]["saturation_lam"][j] == pytest.approx(s["lam"])
            else:
                assert s["form"] == "hill" and s["kappa"] > 0 and s["slope"] > 0
                assert math.isnan(truth["params"]["saturation_lam"][j])
    mixed = {c.name: c.saturation for c in MIXED_FAMILY_GEO_SPEC.channels}
    assert sorted(n for n, f in mixed.items() if f == "logistic") == ["search", "social"]


def test_a_logistic_truth_survives_json_and_restore():
    _, truth = generate_geo(MIXED_FAMILY_GEO_SPEC, seed=2)
    back = restore_geo_truth(json.loads(json.dumps(_jsonable(truth))))
    np.testing.assert_array_equal(back["params"]["saturation_lam"], truth["params"]["saturation_lam"])
    np.testing.assert_array_equal(back["geo"]["lam"], truth["geo"]["lam"])


def test_a_spec_that_cannot_say_what_a_logistic_channel_means_is_refused():
    ch = REALISTIC_GEO_SPEC.channels[2]
    with pytest.raises(ValueError, match="no slope"):
        replace(ch, saturation="logistic", slope=1.3)
    with pytest.raises(ValueError, match="unknown saturation"):
        replace(ch, saturation="exponential")
    assert isinstance(replace(ch, saturation="logistic", slope=1.0), GeoChannelSpec)


# ---- the named specs differ in shape, not in size ----------------------------------------------


@pytest.mark.parametrize("spec", [LOGISTIC_GEO_SPEC, MIXED_FAMILY_GEO_SPEC], ids=["logistic", "mixed"])
def test_a_logistic_spec_spends_exactly_as_realistic_does_and_contributes_about_as_much(spec):
    for seed in (1, 2):
        f_h, t_h = generate_geo(REALISTIC_GEO_SPEC, seed=seed)
        f_l, t_l = generate_geo(spec, seed=seed)
        for n in REALISTIC_GEO_SPEC.channel_names:  # spend does not depend on the response curve
            np.testing.assert_array_equal(f_h[n].to_numpy(), f_l[n].to_numpy())
        assert t_l["summary"]["media_share_of_kpi"] == pytest.approx(t_h["summary"]["media_share_of_kpi"], rel=0.03)
        for n in REALISTIC_GEO_SPEC.channel_names:
            assert t_l["channel_truth"][n]["contribution_total"] == pytest.approx(
                t_h["channel_truth"][n]["contribution_total"], rel=0.06), (n, seed)


# ---- the oracle is handed each channel's true family -------------------------------------------


@pytest.fixture(scope="module")
def sweeps():
    return {name: oracle_over_seeds(spec, SEEDS)
            for name, spec in (("realistic", REALISTIC_GEO_SPEC), ("logistic", LOGISTIC_GEO_SPEC),
                               ("mixed", MIXED_FAMILY_GEO_SPEC))}


def test_the_oracle_recovers_logistic_panels_about_as_well_as_the_hill_panel(sweeps):
    real = sweeps["realistic"]
    for name in ("logistic", "mixed"):
        out = sweeps[name]
        med = out.assign(a=out["oracle_rel_error"].abs()).groupby("channel")["a"].median()
        med_h = real.assign(a=real["oracle_rel_error"].abs()).groupby("channel")["a"].median()
        for n in REALISTIC_GEO_SPEC.channel_names:
            if n == "display":  # the planted exception
                continue
            assert med[n] <= MAX_REL_ERROR, (name, n, med[n])
            assert med[n] <= med_h[n] + 0.05, (name, n, med[n], med_h[n])  # not materially worse than Hill
        assert med["total"] <= 0.06, (name, med["total"])


def test_the_oracle_uses_the_true_family_so_the_wrong_one_would_be_worse():
    """Hand the oracle the Hill form for a logistic channel and the fit gets worse: the family it is given matters."""
    from mmm_synth import oracle_fit

    frame, truth = generate_geo(LOGISTIC_GEO_SPEC, seed=1)
    right = oracle_fit(frame, truth).set_index("channel")
    wrong_truth = json.loads(json.dumps(_jsonable(truth)))
    wrong_truth = restore_geo_truth(wrong_truth)
    for j, n in enumerate(wrong_truth["channels"]):
        ct = wrong_truth["channel_truth"][n]
        # re-describe the channel as a Hill with the same half point and slope 1 (the closest Hill)
        wrong_truth["params"]["saturation_kappa"][j] = ct["saturation"]["half_response_per_1000_people"]
        wrong_truth["params"]["saturation_slope"][j] = 1.0
        ct["saturation"] = {"form": "hill"}
    wrong = oracle_fit(frame, wrong_truth).set_index("channel")
    assert wrong["oracle_rel_error"].abs().sum() > right["oracle_rel_error"].abs().sum()
