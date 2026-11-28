"""Synthetic MMM panels with known ground truth, and helpers that grade recovery against it."""

from .grade import (Check, GradeReport, Tolerances, contribution_recovery, grade, interval,
                    interval_coverage, parameter_recovery)
from .panel import (DEFAULT_CHANNELS, EXAMPLE_SPEC, FRAME_SUFFIX, TRUTH_SUFFIX, PanelSpec, Spread,
                    generate, read_frame, read_truth, write)
from .transforms import (SATURATION_FORMS, fourier_features, geometric_adstock, hill, logistic,
                         saturate)

__version__ = "0.1.0"

__all__ = [
    "Check", "GradeReport", "Tolerances", "contribution_recovery", "grade", "interval",
    "interval_coverage", "parameter_recovery",
    "DEFAULT_CHANNELS", "EXAMPLE_SPEC", "FRAME_SUFFIX", "TRUTH_SUFFIX", "PanelSpec", "Spread",
    "generate", "read_frame", "read_truth", "write",
    "SATURATION_FORMS", "fourier_features", "geometric_adstock", "hill", "logistic", "saturate",
]
