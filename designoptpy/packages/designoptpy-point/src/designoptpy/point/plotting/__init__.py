# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw optimization results and recorded algorithm steps with Matplotlib.

Import public plot functions and option records from ``designoptpy.point.plotting``.
Each submodule holds one kind of view:

- ``results``: result dashboards, a standalone objective contour, Pareto fronts, and
  scalarized objective views.
- ``progress``: objective and constraint histories beside the recorded design path.
- ``gradient``: gradient norms and vectors, search directions, and line searches.
- ``bayesian``: surrogate predictions, uncertainty, acquisition curves, and run histories.
- ``population``: population movement and, through ``stages``, the decisions of each population
  algorithm.
- ``animation``: frame sliders, image and animation export, and their options.
- ``base``: figure and style options and the drawing steps that several views share.

Plots use recorded results. Some optional backgrounds also evaluate objective or constraint
callbacks.

A surrogate is a model fitted to recorded observations.
Acquisition is the score used to select the next evaluation.
"""

from .animation import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    plot_create_gif_video_slider,
)
from .base import PlotOptions, PlotResult, ProgressStyleOptions, plot_constraint_boundaries_2d
from .bayesian import plot_bayesian, plot_bayesian_history, plot_bayesian_progress_1d
from .gradient import (
    plot_gradients,
    plot_line_search,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
)
from .population import animate_population, plot_population, plot_population_progress
from .progress import plot_constraint_optimization_progress, plot_objective_value_progress_nd
from .results import (
    ReferenceGradientOptions,
    plot_point_design_variable_summaries,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_point_scalarized_objective_results,
    plot_results,
)

__all__ = [
    "AnimationController",
    "AnimationOptions",
    "PlotOptions",
    "PlotResult",
    "ProgressStyleOptions",
    "ReferenceGradientOptions",
    "SliderOptions",
    "animate_population",
    "plot_bayesian",
    "plot_bayesian_history",
    "plot_bayesian_progress_1d",
    "plot_constraint_boundaries_2d",
    "plot_constraint_optimization_progress",
    "plot_create_gif_video_slider",
    "plot_gradients",
    "plot_line_search",
    "plot_objective_value_progress_nd",
    "plot_point_design_variable_summaries",
    "plot_point_gradient_progress",
    "plot_point_line_search_progress",
    "plot_point_multiobjective_optimization_results",
    "plot_point_optimization_contour_2d",
    "plot_point_optimization_results",
    "plot_point_scalarized_objective_results",
    "plot_population",
    "plot_population_progress",
    "plot_results",
]
