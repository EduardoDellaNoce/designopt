"""Matplotlib plotting primitives shared across DesignOpt domains.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.plotting.boxes import plot_box, plot_intervals
from designopt.plotting.classifiers import (
    DecisionClassifier,
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
)
from designopt.plotting.colors import SSO_COLORS, sso_color
from designopt.plotting.figures import save_figure, style_axes
from designopt.plotting.surrogates import plot_surrogate_boundary

__all__: list[str] = [
    "SSO_COLORS",
    "DecisionClassifier",
    "plot_box",
    "plot_classifier_decision_boundary_2d",
    "plot_classifier_decision_boundary_3d",
    "plot_intervals",
    "plot_surrogate_boundary",
    "save_figure",
    "sso_color",
    "style_axes",
]
