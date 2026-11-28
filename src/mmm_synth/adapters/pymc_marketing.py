"""Fit pymc-marketing's MMM on a panel and express its posterior in the truth's units.

Needs the `pymc` extra: `pip install "mmm-synth[pymc]"`. Only the logistic form maps one to
one onto pymc-marketing's `LogisticSaturation`, so that is the only form this adapter fits.

Units. pymc-marketing fits on scaled data: each channel divided by `channel_scale[c]` and the
target by `target_scale`. The truth is on the raw scale, so the adapter converts:

    lam_raw  = lam_model / channel_scale[c]
    beta_raw = beta_model * target_scale
    contribution_raw = contribution_model * target_scale

`adstock_alpha` is unit-free. One known mismatch is structural, not a model error: the
library zero-pads spend before the first week, while the truth convolves `l_max` weeks of
real earlier spend (`truth["carry"]`). That biases the library's contributions low in the
first `l_max - 1` weeks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd


def _dataset(group):
    """An xarray Dataset from an InferenceData group or a DataTree node (arviz >= 1.0)."""
    return group.to_dataset() if hasattr(group, "to_dataset") else group


@dataclass(frozen=True)
class Fit:
    """Posterior draws in truth units. Draw axis first; chains are stacked into it."""

    params: dict[str, np.ndarray]
    channel_contribution: np.ndarray
    idata: Any

    @property
    def divergences(self) -> int:
        return int(_dataset(self.idata.sample_stats)["diverging"].sum())


def fit(frame: pd.DataFrame, truth: Mapping[str, Any], *, draws: int, tune: int, chains: int,
        seed: int, nuts_sampler: str = "pymc", **sample_kwargs) -> Fit:
    """Fit `MMM(GeometricAdstock(l_max), LogisticSaturation())` with library-default priors.

    The model gets the panel's true `l_max`, control columns and yearly Fourier order, so the
    test isolates parameter recovery from structure search.
    """
    if truth["form"] != "logistic":
        raise ValueError("this adapter fits LogisticSaturation; generate the panel with form='logistic'")
    from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

    channels, controls = list(truth["channels"]), list(truth["controls"])
    mmm = MMM(
        date_column=truth["date_column"],
        channel_columns=channels,
        control_columns=controls or None,
        target_column=truth["target_column"],
        adstock=GeometricAdstock(l_max=int(truth["l_max"])),
        saturation=LogisticSaturation(),
        yearly_seasonality=int(truth["yearly"]) or None,
    )
    X = frame[[truth["date_column"], *channels, *controls]]
    y = frame[truth["target_column"]]
    idata = mmm.fit(X, y, draws=draws, tune=tune, chains=chains, random_seed=seed,
                    nuts_sampler=nuts_sampler, progressbar=False, **sample_kwargs)

    post = _dataset(idata.posterior).stack(sample=("chain", "draw"))
    const = _dataset(idata.constant_data)
    scale = const["channel_scale"]
    if "channel" in scale.dims:
        scale = scale.sel(channel=channels)
    channel_scale = np.asarray(scale.values, dtype=float)
    target_scale = float(np.asarray(const["target_scale"].values))

    def per_channel(name: str) -> np.ndarray:
        return np.asarray(post[name].transpose("sample", "channel").sel(channel=channels).values,
                          dtype=float)

    params = {
        "adstock_alpha": per_channel("adstock_alpha"),
        "saturation_lam": per_channel("saturation_lam") / channel_scale,
        "saturation_beta": per_channel("saturation_beta") * target_scale,
    }
    contribution = np.asarray(
        post["channel_contribution"].transpose("sample", "date", "channel").sel(channel=channels).values,
        dtype=float,
    ) * target_scale
    return Fit(params=params, channel_contribution=contribution, idata=idata)
