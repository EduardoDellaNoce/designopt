"""Classifier decision-boundary visualizations without a training dependency.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, cast

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import NDArray

from designopt.core._arrays import FloatArray, as_samples


class DecisionClassifier(Protocol):
    """Minimal protocol implemented by classifiers with signed scores."""

    def decision_function(self, design_samples: FloatArray) -> object:
        """Return one signed score, or a score matrix, per design sample."""


def plot_classifier_decision_boundary_2d(
    axes: Axes,
    classifier: DecisionClassifier,
    training_samples: object,
    *,
    resolution: int = 201,
    level: float = 0.0,
    score_index: int = 0,
    **artist_options: object,
) -> tuple[Artist, ...]:
    """Plot a classifier's zero-score contours over its 2-D training domain."""

    samples, intervals = _grid_intervals(training_samples, 2, resolution)
    first, second = np.meshgrid(intervals[0], intervals[1], indexing="xy")
    query = np.column_stack((first.ravel(), second.ravel()))
    scores = _signed_score(classifier, query, score_index).reshape(first.shape)
    if not _crosses_level(scores, level):
        return ()
    contour_options = cast(dict[str, Any], artist_options)
    contour = axes.contour(first, second, scores, levels=[level], **contour_options)
    axes.set_xlim(float(np.min(samples[:, 0])), float(np.max(samples[:, 0])))
    axes.set_ylim(float(np.min(samples[:, 1])), float(np.max(samples[:, 1])))
    return (contour,)


def plot_classifier_decision_boundary_3d(
    axes: Axes3D,
    classifier: DecisionClassifier,
    training_samples: object,
    *,
    resolution: int = 25,
    level: float = 0.0,
    score_index: int = 0,
    **artist_options: object,
) -> Poly3DCollection:
    """Plot a classifier's implicit decision surface over a 3-D domain.

    A compact marching-tetrahedra implementation keeps this visualization
    within NumPy and Matplotlib; scikit-image is not required.
    """

    samples, intervals = _grid_intervals(training_samples, 3, resolution)
    first, second, third = np.meshgrid(*intervals, indexing="ij")
    query = np.column_stack((first.ravel(), second.ravel(), third.ravel()))
    scores = _signed_score(classifier, query, score_index).reshape(first.shape)
    triangles = _marching_tetrahedra(first, second, third, scores, level)
    collection = Poly3DCollection(triangles, **artist_options)
    axes.add_collection3d(collection)
    axes.set_xlim(float(np.min(samples[:, 0])), float(np.max(samples[:, 0])))
    axes.set_ylim(float(np.min(samples[:, 1])), float(np.max(samples[:, 1])))
    axes.set_zlim(float(np.min(samples[:, 2])), float(np.max(samples[:, 2])))
    axes.view_init(elev=30.0, azim=-37.5)
    return collection


def _training_data(
    training_samples: object,
    labels: object,
    dimension: int,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    samples = as_samples(training_samples, name="training_samples")
    if samples.shape[1] != dimension:
        raise ValueError(f"training_samples must have {dimension} columns")
    binary = np.asarray(labels, dtype=bool).reshape(-1)
    if binary.shape[0] != samples.shape[0]:
        raise ValueError("labels must contain one entry per training sample")
    return samples, binary


def _support_vectors(
    classifier: object,
    support_vectors: object | None,
    dimension: int,
) -> FloatArray:
    raw = (
        support_vectors
        if support_vectors is not None
        else getattr(classifier, "support_vectors_", np.empty((0, dimension)))
    )
    vectors = np.asarray(raw, dtype=float)
    if vectors.size == 0:
        return np.empty((0, dimension), dtype=float)
    vectors = vectors.reshape(-1, dimension)
    if np.any(~np.isfinite(vectors)):
        raise ValueError("support vectors must be finite")
    return vectors


def plot_classifier_training_data_2d(
    axes: Axes,
    classifier: object,
    training_samples: object,
    labels: object,
    *,
    support_vectors: object | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot binary training labels and highlighted support vectors in 2-D."""

    samples, binary = _training_data(training_samples, labels, 2)
    support = _support_vectors(classifier, support_vectors, 2)
    overall = {
        "marker": ".",
        "linestyle": "none",
        **({} if overall_options is None else overall_options),
    }
    true_style = {**overall, "color": "green", **({} if true_options is None else true_options)}
    false_style = {**overall, "color": "red", **({} if false_options is None else false_options)}
    support_style = {
        **overall,
        "marker": "o",
        "color": "blue",
        "markerfacecolor": "none",
        **({} if support_options is None else support_options),
    }
    return (
        axes.plot(*samples[binary].T, **true_style)[0],
        axes.plot(*samples[~binary].T, **false_style)[0],
        axes.plot(*support.T, **support_style)[0],
    )


def plot_classifier_training_data_3d(
    axes: Axes3D,
    classifier: object,
    training_samples: object,
    labels: object,
    *,
    support_vectors: object | None = None,
    overall_options: Mapping[str, Any] | None = None,
    true_options: Mapping[str, Any] | None = None,
    false_options: Mapping[str, Any] | None = None,
    support_options: Mapping[str, Any] | None = None,
) -> tuple[Artist, Artist, Artist]:
    """Plot binary training labels and highlighted support vectors in 3-D."""

    samples, binary = _training_data(training_samples, labels, 3)
    support = _support_vectors(classifier, support_vectors, 3)
    overall = {
        "marker": ".",
        "linestyle": "none",
        **({} if overall_options is None else overall_options),
    }
    true_style = {**overall, "color": "green", **({} if true_options is None else true_options)}
    false_style = {**overall, "color": "red", **({} if false_options is None else false_options)}
    support_style = {
        **overall,
        "marker": "o",
        "color": "blue",
        "markerfacecolor": "none",
        **({} if support_options is None else support_options),
    }
    return (
        axes.plot(*samples[binary].T, **true_style)[0],
        axes.plot(*samples[~binary].T, **false_style)[0],
        axes.plot(*support.T, **support_style)[0],
    )


def _grid_intervals(
    training_samples: object,
    dimension: int,
    resolution: int,
) -> tuple[FloatArray, tuple[FloatArray, ...]]:
    samples = as_samples(training_samples, name="training_samples")
    if samples.shape[0] == 0 or samples.shape[1] != dimension:
        raise ValueError(f"training_samples must be a nonempty matrix with {dimension} columns")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 2:
        raise ValueError("resolution must be an integer of at least two")
    lower = np.min(samples, axis=0)
    upper = np.max(samples, axis=0)
    if np.any(lower == upper):
        raise ValueError("each plotted training dimension must have a nonzero range")
    intervals = tuple(
        np.linspace(lower[index], upper[index], resolution) for index in range(dimension)
    )
    return samples, intervals


def _signed_score(
    classifier: DecisionClassifier,
    samples: FloatArray,
    score_index: int,
) -> FloatArray:
    if not isinstance(score_index, int) or isinstance(score_index, bool) or score_index < 0:
        raise ValueError("score_index must be a nonnegative integer")
    value = np.asarray(classifier.decision_function(samples), dtype=np.float64)
    if value.ndim == 1:
        if score_index != 0:
            raise ValueError("score_index must be zero for one-dimensional classifier scores")
        score = value
    elif value.ndim == 2 and value.shape[0] == samples.shape[0]:
        if score_index >= value.shape[1]:
            raise ValueError("score_index is outside the classifier score columns")
        score = value[:, score_index]
    else:
        raise ValueError("decision_function must return one row per design sample")
    if score.shape[0] != samples.shape[0] or not np.all(np.isfinite(score)):
        raise ValueError("classifier scores must contain one finite value per sample")
    return np.asarray(score, dtype=np.float64)


def _crosses_level(scores: FloatArray, level: float) -> bool:
    if not np.isfinite(level):
        raise ValueError("level must be finite")
    return bool(np.min(scores) <= level <= np.max(scores))


_CUBE_VERTICES: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
_CUBE_TETRAHEDRA: tuple[tuple[int, int, int, int], ...] = (
    (0, 5, 1, 6),
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
)
_TETRAHEDRON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _marching_tetrahedra(
    first: FloatArray,
    second: FloatArray,
    third: FloatArray,
    scores: FloatArray,
    level: float,
) -> list[NDArray[np.float64]]:
    if not _crosses_level(scores, level):
        return []
    triangles: list[NDArray[np.float64]] = []
    for first_index in range(scores.shape[0] - 1):
        for second_index in range(scores.shape[1] - 1):
            for third_index in range(scores.shape[2] - 1):
                cube_points = np.asarray(
                    [
                        [
                            first[first_index + dx, second_index + dy, third_index + dz],
                            second[first_index + dx, second_index + dy, third_index + dz],
                            third[first_index + dx, second_index + dy, third_index + dz],
                        ]
                        for dx, dy, dz in _CUBE_VERTICES
                    ],
                    dtype=np.float64,
                )
                cube_scores = np.asarray(
                    [
                        scores[first_index + dx, second_index + dy, third_index + dz]
                        for dx, dy, dz in _CUBE_VERTICES
                    ],
                    dtype=np.float64,
                )
                for tetrahedron in _CUBE_TETRAHEDRA:
                    tetrahedron_indices = np.asarray(tetrahedron, dtype=np.int64)
                    intersections = _tetrahedron_intersections(
                        cube_points[tetrahedron_indices],
                        cube_scores[tetrahedron_indices],
                        level,
                    )
                    if len(intersections) >= 3:
                        intersections = _order_coplanar_polygon(intersections)
                        for index in range(1, len(intersections) - 1):
                            triangles.append(
                                np.vstack(
                                    (
                                        intersections[0],
                                        intersections[index],
                                        intersections[index + 1],
                                    )
                                )
                            )
    return triangles


def _tetrahedron_intersections(
    points: FloatArray,
    scores: FloatArray,
    level: float,
) -> list[FloatArray]:
    intersections: list[FloatArray] = []
    relative_scores = scores - level
    for first_index, second_index in _TETRAHEDRON_EDGES:
        first_score = relative_scores[first_index]
        second_score = relative_scores[second_index]
        if first_score == 0.0 and second_score == 0.0:
            continue
        if first_score * second_score > 0.0:
            continue
        denominator = first_score - second_score
        fraction = 0.0 if denominator == 0.0 else first_score / denominator
        intersection = points[first_index] + fraction * (
            points[second_index] - points[first_index]
        )
        if not any(np.allclose(intersection, existing) for existing in intersections):
            intersections.append(np.asarray(intersection, dtype=np.float64))
    return intersections


def _order_coplanar_polygon(points: list[FloatArray]) -> list[FloatArray]:
    if len(points) <= 3:
        return points
    coordinates = np.asarray(points, dtype=np.float64)
    centroid = np.asarray(np.mean(coordinates, axis=0), dtype=np.float64)
    centered = coordinates - centroid
    first_axis = centered[int(np.argmax(np.linalg.norm(centered, axis=1)))]
    first_axis = first_axis / np.linalg.norm(first_axis)
    normal = np.cross(centered[0], centered[1])
    if np.linalg.norm(normal) == 0.0:
        normal = np.cross(centered[0], centered[2])
    normal = normal / np.linalg.norm(normal)
    second_axis = np.cross(normal, first_axis)
    angles = np.arctan2(centered @ second_axis, centered @ first_axis)
    order = np.argsort(angles)
    return [np.asarray(coordinates[index], dtype=np.float64) for index in order]
