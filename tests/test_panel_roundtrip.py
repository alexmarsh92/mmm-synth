"""The truth describes the frame: recomposing `y` from the recorded parameters reproduces it."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

import mmm_synth
from mmm_synth import panel
from mmm_synth.panel import EXAMPLE_SPEC, Spread, generate, read_frame, read_truth, write
from mmm_synth.transforms import SATURATION_FORMS, fourier_features, geometric_adstock, saturate

SEED = 11
ATOL = 1e-10 * EXAMPLE_SPEC.target_level  # float round-off only


def recompose(frame, truth) -> np.ndarray:
    """Rebuild mu from the frame and the truth alone, without the generator's intermediates."""
    ch = list(truth["channels"])
    spend = frame[ch].to_numpy(dtype=float)
    xp = np.vstack([np.asarray(truth["carry"], dtype=float), spend])
    ad = geometric_adstock(xp, truth["params"]["adstock_alpha"], truth["l_max"],
                           normalize=truth["adstock_normalize"])[truth["carry_weeks"]:]
    p = truth["params"]
    if truth["form"] == "hill":
        unit = saturate(ad, "hill", kappa=p["saturation_kappa"], slope=p["saturation_slope"])
    else:
        unit = saturate(ad, "logistic", lam=p["saturation_lam"])
    out = truth["intercept"] + (p["saturation_beta"] * unit).sum(axis=1)
    ct = list(truth["controls"])
    if ct:
        out = out + (frame[ct].to_numpy(dtype=float) * truth["gamma_control"]).sum(axis=1)
    doy = np.asarray(frame[truth["date_column"]].dt.day_of_year, dtype=float)
    ff = fourier_features(doy, truth["yearly"])
    if ff.shape[1]:
        out = out + ff @ truth["gamma_fourier"]
    return out


@pytest.mark.parametrize("form", SATURATION_FORMS)
def test_truth_recomposes_the_frame(form):
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED, form=form)
    assert np.max(np.abs(recompose(frame, truth) - truth["mu"])) <= ATOL
    c = truth["components"]
    parts = c["base"] + c["channel"].sum(axis=1) + c["control"].sum(axis=1) + c["seasonality"]
    np.testing.assert_allclose(parts, truth["mu"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(frame["y"], truth["mu"] + truth["noise"], rtol=0, atol=ATOL)


def test_sigma_describes_the_residual():
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED)
    resid = frame["y"].to_numpy() - truth["mu"]
    assert truth["sigma"] > 0
    n = len(resid)
    # 5 standard errors: the sample sd has se ~ sigma / sqrt(2n), the sample mean sigma / sqrt(n)
    assert abs(np.std(resid) / truth["sigma"] - 1.0) < 5.0 / np.sqrt(2 * n)
    assert abs(np.mean(resid)) < 5.0 * truth["sigma"] / np.sqrt(n)
    assert truth["sigma"] == pytest.approx(truth["noise_ratio"] * np.std(truth["mu"]), rel=1e-12)


def test_carry_is_real_history():
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED, form="hill")
    L, ch = truth["carry_weeks"], list(truth["channels"])
    spend = frame[ch].to_numpy(dtype=float)
    assert np.asarray(truth["carry"]).shape == (L, len(ch))
    a = truth["params"]["adstock_alpha"]
    with_carry = geometric_adstock(np.vstack([truth["carry"], spend]), a, L)[L:]
    alone = geometric_adstock(spend, a, L)
    unit = saturate(with_carry, "hill", kappa=truth["params"]["saturation_kappa"],
                    slope=truth["params"]["saturation_slope"])
    np.testing.assert_allclose(truth["params"]["saturation_beta"] * unit,
                               truth["components"]["channel"], rtol=0, atol=ATOL)
    assert np.max(np.abs(with_carry[:L] - alone[:L])) > 0


def test_same_seed_reproduces_and_new_seed_moves_parameters():
    f1, t1 = generate(EXAMPLE_SPEC, seed=SEED)
    f2, _ = generate(EXAMPLE_SPEC, seed=SEED)
    _, t3 = generate(EXAMPLE_SPEC, seed=SEED + 1)
    assert f1.equals(f2)
    for key in ("adstock_alpha", "saturation_beta"):
        assert not np.allclose(t1["params"][key], t3["params"][key])
    assert t3["seed"] == SEED + 1


@pytest.mark.parametrize("form", SATURATION_FORMS)
@pytest.mark.parametrize("channels", [3, 5])
def test_every_channel_sits_on_its_curve(form, channels):
    _, truth = generate(EXAMPLE_SPEC, seed=SEED, form=form, channels=channels)
    means = truth["components"]["unit_response"].mean(axis=0)
    assert np.all((means > 0.1) & (means < 0.9)), dict(zip(truth["channels"], means))
    assert len(set(truth["channels"])) == channels


def test_dark_cells_are_exactly_as_declared():
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED)
    declared = truth["dark_cells_per_channel"]
    counted = (frame[list(truth["channels"])].to_numpy() == 0.0).sum(axis=0)
    assert declared > 0
    assert all(int(n) == declared for n in counted)


@pytest.mark.parametrize("module", [panel, mmm_synth.transforms])
def test_generator_imports_no_modeling_library(module):
    tree = ast.parse(inspect.getsource(module))
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            seen.add((node.module or "").split(".")[0])
    assert not seen & {"pymc_marketing", "pymc", "pytensor"}


def test_unknown_form_refuses():
    with pytest.raises(ValueError):
        saturate(np.ones(3), "weibull", lam=1.0)
    with pytest.raises(ValueError):
        generate(EXAMPLE_SPEC, seed=SEED, form="weibull")
    assert set(SATURATION_FORMS) == {"hill", "logistic"}


def test_names_and_shapes():
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED, channels=["tv", "search"], controls=["promo"])
    assert list(frame.columns) == ["week", "t", "tv", "search", "promo", "y"]
    _, t = generate(EXAMPLE_SPEC, seed=SEED, channels=10, controls=2)
    assert t["channels"][:3] == ("tv", "search", "social") and t["channels"][-1] == "channel_10"
    assert t["controls"] == ("control_1", "control_2")
    for bad in (dict(channels=0), dict(channels=["tv", "tv"]), dict(channels=["y"]),
                dict(channels=["tv"], controls=["tv"]), dict(weeks=0)):
        with pytest.raises(ValueError):
            generate(EXAMPLE_SPEC, seed=SEED, **bad)


def test_spec_refuses_illegal_values():
    with pytest.raises(ValueError):
        replace(EXAMPLE_SPEC, adstock_alpha=Spread(0.5, 1.2))
    with pytest.raises(ValueError):
        replace(EXAMPLE_SPEC, dark_fraction=1.0)
    with pytest.raises(ValueError):
        Spread(1.0, 2.0, jitter=0.6)


def test_write_then_read_round_trips(tmp_path):
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED, weeks=20, channels=2)
    frame_path, truth_path = write(tmp_path / "demo", frame=frame, truth=truth)
    assert frame_path.name == "demo" + panel.FRAME_SUFFIX
    assert truth_path.name == "demo" + panel.TRUTH_SUFFIX
    t2 = read_truth(truth_path)
    f2 = read_frame(frame_path, t2)
    assert np.max(np.abs(recompose(f2, t2) - t2["mu"])) <= ATOL


def test_write_is_both_or_neither(tmp_path):
    frame, truth = generate(EXAMPLE_SPEC, seed=SEED, weeks=12, channels=2)
    with pytest.raises(TypeError):
        write(tmp_path / "x", frame=frame, truth={**truth, "bad": object()})
    assert list(tmp_path.iterdir()) == []

    class Unwritable:
        def to_csv(self, *a, **k):
            raise OSError("disk full")

    with pytest.raises(OSError):
        write(tmp_path / "x", frame=Unwritable(), truth=truth)
    assert list(tmp_path.iterdir()) == []


def test_gitignore_covers_the_suffixes():
    text = (Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    assert f"*{panel.FRAME_SUFFIX}" in text and f"*{panel.TRUTH_SUFFIX}" in text


def test_cli_exit_codes(tmp_path):
    from mmm_synth.__main__ import main
    assert main(["--out", str(tmp_path / "p"), "--seed", "3", "--weeks", "20"]) == 0
    assert json.loads((tmp_path / ("p" + panel.TRUTH_SUFFIX)).read_text())["seed"] == 3
    assert main(["--out", str(tmp_path / "q"), "--seed", "3", "--channels", "0"]) == 1
    assert main(["--seed", "3"]) == 1
    assert main(["--out", "x", "--seed", "3", "--form", "weibull"]) == 1
    assert main(["--help"]) == 0
    assert not (tmp_path / ("q" + panel.FRAME_SUFFIX)).exists()
    done = subprocess.run([sys.executable, "-m", "mmm_synth", "--help"], capture_output=True)
    assert done.returncode == 0
