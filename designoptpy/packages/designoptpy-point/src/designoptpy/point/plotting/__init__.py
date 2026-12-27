# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw optimization results and recorded algorithm steps with Matplotlib.

Import the public plot functions and option records from ``designoptpy.point.plotting``. Each
submodule holds one kind of view:

- ``results``: result dashboards, a standalone objective contour, Pareto fronts, and
  scalarized objective views.
- ``progress``: objective and constraint histories beside the recorded design path.
- ``gradient``: gradient norms and vectors, search directions, and line searches.
- ``bayesian``: surrogate predictions, uncertainty, acquisition curves, and run histories.
- ``population``: population movement and, through ``stages``, the decisions of each population
  algorithm.
- ``animation``: frame sliders, image and animation export, and their options.
- ``base``: figure and style options, the objective landscape (``LandscapeGrid``,
  ``objective_landscape``) that several views can share, and the drawing steps they share.

The plots use recorded results. Some optional backgrounds also evaluate the objective or
constraint callbacks again (see ``base``).
"""

from .animation import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    plot_create_gif_video_slider,
    plot_session,
)
from .base import (
    LandscapeGrid,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    objective_landscape,
    plot_constraint_boundaries_2d,
)
from .bayesian import plot_bayesian, plot_bayesian_history, plot_bayesian_progress_1d
from .gradient import (
    plot_gradients,
    plot_line_search,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_wolfe_conditions,
)
from .population import animate_population, plot_population, plot_population_progress
from .progress import (
    plot_constraint_optimization_progress,
    plot_design_matrix,
    plot_objective_value_progress_nd,
)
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
    "LandscapeGrid",
    "PlotOptions",
    "PlotResult",
    "ProgressStyleOptions",
    "ReferenceGradientOptions",
    "SliderOptions",
    "animate_population",
    "objective_landscape",
    "plot_bayesian",
    "plot_bayesian_history",
    "plot_bayesian_progress_1d",
    "plot_constraint_boundaries_2d",
    "plot_constraint_optimization_progress",
    "plot_create_gif_video_slider",
    "plot_design_matrix",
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
    "plot_session",
    "plot_wolfe_conditions",
]
