"""Draw optimization results and recorded algorithm steps with Matplotlib.

Import public plot functions and option records from ``designopt.point.plotting``.
The submodules group related plots. ``base`` contains shared options and drawing helpers.
``animation`` handles sliders and animation exports. ``results`` draws final result dashboards.
``progress`` draws objective and constraint histories. ``bayesian`` draws surrogate and acquisition
curves.
``gradient`` draws derivative steps and line searches. ``population`` draws population histories.
``stages`` draws the intermediate decisions of each population algorithm.

Plots use recorded results. Some optional backgrounds also evaluate objective or constraint
callbacks.

A surrogate is a model fitted to recorded observations.
Acquisition is the score used to select the next evaluation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from .animation import plot_create_gif_video_slider
from .base import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    SliderOptions,
)
from .bayesian import (
    plot_bayesian,
    plot_bayesian_progress_1d,
)
from .gradient import (
    plot_point_gradient_progress,
    plot_point_line_search_progress,
)
from .population import (
    animate_population,
    plot_differential_evolution_progress,
    plot_genetic_algorithm_progress,
    plot_particle_swarm_progress,
    plot_population,
    plot_population_progress,
)
from .progress import (
    plot_constraint_optimization_progress,
    plot_objective_value_progress_2d,
    plot_objective_value_progress_nd,
)
from .results import (
    plot_gradients,
    plot_line_search,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_results,
)

__all__ = [
    "AnimationController",
    "AnimationOptions",
    "PlotOptions",
    "PlotResult",
    "ProgressStyleOptions",
    "SliderOptions",
    "animate_population",
    "plot_bayesian",
    "plot_bayesian_progress_1d",
    "plot_constraint_optimization_progress",
    "plot_create_gif_video_slider",
    "plot_differential_evolution_progress",
    "plot_genetic_algorithm_progress",
    "plot_gradients",
    "plot_line_search",
    "plot_objective_value_progress_2d",
    "plot_objective_value_progress_nd",
    "plot_particle_swarm_progress",
    "plot_point_gradient_progress",
    "plot_point_line_search_progress",
    "plot_point_multiobjective_optimization_results",
    "plot_point_optimization_contour_2d",
    "plot_point_optimization_results",
    "plot_population",
    "plot_population_progress",
    "plot_results",
]
