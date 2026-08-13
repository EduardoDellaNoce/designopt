"""Matplotlib primitives for solution-space results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .box import postprocess_box
from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import Box, BoxOptimizationResult, FloatArray, RequirementSpace
from .regions import CandidateRegion


def plot_box(
    axes: Axes,
    box: Box,
    *,
    dimensions: tuple[int, ...] | None = None,
    color: str = "C0",
    alpha: float = 0.2,
    **kwargs: object,
) -> Line2D | Rectangle | object:
    """Plot a one-, two-, or three-dimensional projection of a design box."""

    selected = tuple(range(min(3, box.dimension))) if dimensions is None else dimensions
    style = cast(dict[str, Any], kwargs)
    if len(selected) == 1:
        index = selected[0]
        return axes.plot(
            [box.lower[index], box.upper[index]], [0, 0], color=color, **style
        )[0]
    if len(selected) == 2:
        x, y = selected
        patch = Rectangle(
            (box.lower[x], box.lower[y]),
            box.lengths[x],
            box.lengths[y],
            facecolor=color,
            edgecolor=color,
            alpha=alpha,
            **style,
        )
        axes.add_patch(patch)
        return patch
    if len(selected) == 3:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        x, y, z = selected
        corners = np.asarray(
            [
                [a, b, c]
                for a in (box.lower[x], box.upper[x])
                for b in (box.lower[y], box.upper[y])
                for c in (box.lower[z], box.upper[z])
            ]
        )
        faces = [[corners[index] for index in face] for face in (
            (0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
            (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5),
        )]
        collection: object = Poly3DCollection(
            faces, facecolor=color, edgecolor=color, alpha=alpha, **style
        )
        cast(Any, axes).add_collection3d(collection)
        return collection
    raise ValueError("plot_box supports one to three dimensions")


def plot_intervals(
    axes: Axes,
    box: Box,
    *,
    domain: Box | None = None,
    labels: tuple[str, ...] | None = None,
    normalize: bool = True,
    **kwargs: object,
) -> list[Line2D]:
    """Plot design intervals as a compact parallel-coordinate corridor."""

    reference = box if domain is None else domain
    if reference.dimension != box.dimension:
        raise ValueError("box and domain dimensions differ")
    lower, upper = box.lower.copy(), box.upper.copy()
    if normalize:
        width = reference.lengths
        lower = np.divide(
            lower - reference.lower, width, out=np.zeros_like(lower), where=width != 0
        )
        upper = np.divide(
            upper - reference.lower, width, out=np.zeros_like(upper), where=width != 0
        )
    x = np.arange(box.dimension)
    style = cast(dict[str, Any], kwargs)
    lines = [
        axes.plot(x, lower, marker="o", **style)[0],
        axes.plot(x, upper, marker="o", **style)[0],
    ]
    axes.fill_between(x, lower, upper, alpha=0.15)
    axes.set_xticks(x, labels if labels is not None else [str(i) for i in x])
    return lines


def plot_region(
    axes: Axes,
    region: CandidateRegion,
    *,
    dimensions: tuple[int, int] = (0, 1),
    number_points: int = 20_000,
    rng: np.random.Generator | None = None,
    **kwargs: object,
) -> PathCollection:
    """Plot a two-dimensional candidate-region slice by classified samples."""

    if len(dimensions) != 2:
        raise ValueError("plot_region currently expects two dimensions")
    generator = np.random.default_rng(0) if rng is None else rng
    box = region.sampling_box
    points = np.tile((box.lower + box.upper) / 2, (number_points, 1))
    for dimension in dimensions:
        points[:, dimension] = generator.uniform(
            box.lower[dimension], box.upper[dimension], number_points
        )
    inside = region.classify(points).is_inside
    style = cast(dict[str, Any], kwargs)
    return axes.scatter(
        points[inside, dimensions[0]], points[inside, dimensions[1]], **style
    )


@dataclass(frozen=True, slots=True)
class ProjectionEvaluation:
    dimensions: tuple[int, int]
    samples: FloatArray
    score: FloatArray
    is_good: np.ndarray
    is_feasible: np.ndarray


def evaluate_selective_projection(
    evaluator: DesignEvaluator,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
) -> tuple[ProjectionEvaluation, ...]:
    """Evaluate selected two-variable projections around a solution box."""

    generator = np.random.default_rng() if rng is None else rng
    pairs = (
        tuple(combinations(range(design_space.dimension), 2))
        if desired_pairs is None
        else desired_pairs
    )
    output: list[ProjectionEvaluation] = []
    for pair in pairs:
        samples = generator.uniform(
            solution_box.lower,
            solution_box.upper,
            (number_samples, design_space.dimension),
        )
        samples[:, pair[0]] = generator.uniform(
            design_space.lower[pair[0]], design_space.upper[pair[0]], number_samples
        )
        samples[:, pair[1]] = generator.uniform(
            design_space.lower[pair[1]], design_space.upper[pair[1]], number_samples
        )
        labels = label_evaluation(evaluate(evaluator, samples), requirement_space)
        output.append(
            ProjectionEvaluation(
                pair,
                samples,
                labels.score,
                labels.is_good_performance,
                labels.is_physically_feasible,
            )
        )
    return tuple(output)


def plot_projection(axes: Axes, projection: ProjectionEvaluation) -> tuple[PathCollection, ...]:
    x, y = projection.dimensions
    bad = ~projection.is_good
    infeasible = ~projection.is_feasible
    good = projection.is_good & projection.is_feasible
    return (
        axes.scatter(
            projection.samples[bad, x],
            projection.samples[bad, y],
            c="C3",
            s=8,
            label="bad",
        ),
        axes.scatter(
            projection.samples[infeasible, x],
            projection.samples[infeasible, y],
            c="0.6",
            s=8,
            label="infeasible",
        ),
        axes.scatter(
            projection.samples[good, x],
            projection.samples[good, y],
            c="C2",
            s=8,
            label="good",
        ),
    )


def plot_box_metrics(result: BoxOptimizationResult) -> tuple[Figure, np.ndarray]:
    """Create a compact, reusable box-optimization metrics dashboard."""

    metrics = postprocess_box(result)
    figure, axes = plt.subplots(2, 2, squeeze=False)
    x = metrics.cumulative_evaluations
    axes[0, 0].plot(x, metrics.normalized_measure)
    axes[0, 0].set_ylabel("normalized measure")
    axes[0, 1].plot(x, metrics.purity)
    axes[0, 1].set_ylabel("purity")
    axes[1, 0].plot(x, metrics.growth_rate)
    axes[1, 0].set_ylabel("growth rate")
    axes[1, 1].plot(x, metrics.cumulative_time)
    axes[1, 1].set_ylabel("elapsed time")
    for axis in axes.flat:
        axis.set_xlabel("evaluations")
    return figure, axes
