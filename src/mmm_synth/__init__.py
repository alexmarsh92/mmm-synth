"""Synthetic MMM panels with known ground truth, and helpers that grade recovery against it."""

from .geo import (REALISTIC_GEO_SPEC, GeoChannelSpec, GeoPanelSpec, channel_contribution_from_truth,
                  generate_geo)
from .grade import (Check, GradeReport, Tolerances, contribution_recovery, flag_recovery,
                    geo_contribution_recovery, grade, interval, interval_coverage, parameter_recovery)
from .panel import (DEFAULT_CHANNELS, EXAMPLE_SPEC, FRAME_SUFFIX, TRUTH_SUFFIX, PanelSpec, Spread,
                    generate, read_frame, read_truth, write)
from .transforms import (ADSTOCK_FORMS, SATURATION_FORMS, adstock_kernel, delayed_adstock,
                         fourier_features, geometric_adstock, hill, kernel_adstock, logistic, saturate,
                         weibull_adstock)

__version__ = "0.2.0"

__all__ = [
    "Check", "GradeReport", "Tolerances", "contribution_recovery", "flag_recovery",
    "geo_contribution_recovery", "grade", "interval", "interval_coverage", "parameter_recovery",
    "DEFAULT_CHANNELS", "EXAMPLE_SPEC", "FRAME_SUFFIX", "TRUTH_SUFFIX", "PanelSpec", "Spread",
    "generate", "read_frame", "read_truth", "write",
    "REALISTIC_GEO_SPEC", "GeoChannelSpec", "GeoPanelSpec", "channel_contribution_from_truth",
    "generate_geo",
    "ADSTOCK_FORMS", "SATURATION_FORMS", "adstock_kernel", "delayed_adstock", "fourier_features",
    "geometric_adstock", "hill", "kernel_adstock", "logistic", "saturate", "weibull_adstock",
]
