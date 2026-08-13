"""Design-space sampling algorithms with explicit random generators.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from designopt.core._arrays import BoolArray, FloatArray, as_vector
from designopt.geometry import Box, region_limit_line_search, select_max_distance

RegionCriterion = Callable[[FloatArray], object]


def random_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator,
    region_criterion: RegionCriterion | None = None,
    max_iterations: int = 1000,
) -> FloatArray:
    """Uniformly sample a box, optionally with batched rejection."""

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    _validate_iterations(max_iterations)
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    generated = 0
    for _ in range(max_iterations):
        if generated == n_sample:
            return result
        normalized = rng.random((n_sample, design_box.dimension))
        candidates = design_box.lower + design_box.lengths * normalized
        accepted = candidates[_is_feasible(candidates, design_box, region_criterion)]
        use = min(accepted.shape[0], n_sample - generated)
        result[generated : generated + use] = accepted[:use]
        generated += use
    if generated == n_sample:
        return result
    raise RuntimeError(f"maximum iterations reached; generated {generated} of {n_sample} samples")


def latin_hypercube_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator,
    region_criterion: RegionCriterion | None = None,
    max_iterations: int = 1000,
    scramble: bool = True,
    strength: int = 1,
    optimization: str | None = None,
) -> FloatArray:
    """Generate Latin-hypercube batches and retain feasible rows.

    SciPy's scrambling, orthogonal-array strength, and post-optimization
    settings are exposed directly as keyword options.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    _validate_iterations(max_iterations)
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    if n_sample == 0:
        return result
    generated = 0
    # SciPy accepts an explicit Generator and advances it without global state.
    if not isinstance(scramble, bool):
        raise ValueError("scramble must be boolean")
    if strength not in {1, 2}:
        raise ValueError("strength must be 1 or 2")
    if optimization not in {None, "random-cd", "lloyd"}:
        raise ValueError("optimization must be None, 'random-cd', or 'lloyd'")
    sampler = qmc.LatinHypercube(
        d=design_box.dimension,
        scramble=scramble,
        strength=strength,
        optimization=optimization,
        seed=rng,
    )
    for _ in range(max_iterations):
        normalized = sampler.random(n=n_sample)
        candidates = qmc.scale(normalized, design_box.lower, design_box.upper)
        accepted = candidates[_is_feasible(candidates, design_box, region_criterion)]
        use = min(accepted.shape[0], n_sample - generated)
        result[generated : generated + use] = accepted[:use]
        generated += use
        if generated == n_sample:
            return result
    raise RuntimeError(f"maximum iterations reached; generated {generated} of {n_sample} samples")


def full_factorial_sample(design_box: Box, n_sample: int, *, condensed: bool = False) -> FloatArray:
    """Generate an equally leveled full-factorial design.

    The first design variable changes fastest, as in an ``ij``-indexed grid
    followed by column-major flattening.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=False)
    if not isinstance(condensed, bool):
        raise ValueError("condensed must be boolean")
    level = round(n_sample ** (1.0 / design_box.dimension))
    if level**design_box.dimension != n_sample:
        raise ValueError("n_sample must be an exact integer power of the dimension")
    if condensed:
        normalized_level = np.arange(1, level + 1, dtype=np.float64) / (level + 1)
    elif level == 1:
        normalized_level = np.asarray([0.5])
    else:
        normalized_level = np.linspace(0.0, 1.0, level)
    grids = np.meshgrid(*([normalized_level] * design_box.dimension), indexing="ij")
    normalized = np.column_stack([grid.reshape(-1, order="F") for grid in grids])
    return np.asarray(design_box.lower + design_box.lengths * normalized, dtype=np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class HitAndRunOptions:
    """Configuration for hybrid point hit-and-run sampling."""

    initial_point: FloatArray | None = None
    initial_random_draws: int = 100
    initial_line_scans: int = 100
    initial_line_scan_grid_points: int = 100
    burn_in_steps: int = 100
    thinning_steps: int = 10
    thinning_criterion: str = "max-distance"
    ball_walk_probability: float = 0.2
    ball_walk_initial_radius_factor: float = 0.1
    ball_walk_minimum_radius_factor: float = 1e-6
    ball_walk_maximum_radius_factor: float = 0.5
    ball_walk_update_frequency: int = 10
    ball_walk_minimum_acceptance_ratio: float = 0.3
    ball_walk_maximum_acceptance_ratio: float = 0.7
    ball_walk_target_acceptance_ratio: float = 0.5
    ball_walk_radius_update_factor: float = 1.5
    ball_walk_ensure_in_box: bool = False
    line_search_iterations: int = 20
    line_search_first_search: str = "bracketing"
    line_search_tolerance: float | None = None
    thinning_normalize_dimensions: bool = True
    thinning_distance_metric: str = "euclidean"
    thinning_distance_options: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.initial_point is not None:
            object.__setattr__(
                self, "initial_point", as_vector(self.initial_point, name="initial_point")
            )
        for value, name, allow_zero in (
            (self.initial_random_draws, "initial_random_draws", False),
            (self.initial_line_scans, "initial_line_scans", False),
            (
                self.initial_line_scan_grid_points,
                "initial_line_scan_grid_points",
                False,
            ),
            (self.burn_in_steps, "burn_in_steps", True),
            (self.thinning_steps, "thinning_steps", False),
            (self.ball_walk_update_frequency, "ball_walk_update_frequency", False),
            (self.line_search_iterations, "line_search_iterations", False),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < (0 if allow_zero else 1)
            ):
                raise ValueError(f"{name} has an invalid value")
        if self.thinning_criterion.casefold() not in {"last", "max-distance"}:
            raise ValueError("thinning_criterion must be 'last' or 'max-distance'")
        if self.line_search_first_search.casefold() not in {"bracketing", "linear", "none"}:
            raise ValueError("line_search_first_search must be bracketing, linear, or none")
        if self.line_search_tolerance is not None and (
            not np.isfinite(self.line_search_tolerance) or self.line_search_tolerance <= 0.0
        ):
            raise ValueError("line_search_tolerance must be positive and finite")
        if not isinstance(self.thinning_normalize_dimensions, bool):
            raise ValueError("thinning_normalize_dimensions must be boolean")
        if not self.thinning_distance_metric:
            raise ValueError("thinning_distance_metric must be nonempty")
        if self.thinning_distance_options is not None and not isinstance(
            self.thinning_distance_options, Mapping
        ):
            raise ValueError("thinning_distance_options must be a mapping")
        if (
            not np.isfinite(self.ball_walk_probability)
            or self.ball_walk_probability < 0.0
            or self.ball_walk_probability > 1.0
        ):
            raise ValueError("ball_walk_probability must lie in [0, 1]")
        acceptance_ratios = (
            self.ball_walk_minimum_acceptance_ratio,
            self.ball_walk_maximum_acceptance_ratio,
            self.ball_walk_target_acceptance_ratio,
        )
        if any(
            not np.isfinite(value) or value <= 0.0 or value > 1.0 for value in acceptance_ratios
        ):
            raise ValueError("ball-walk acceptance ratios must lie in (0, 1]")
        if self.ball_walk_minimum_acceptance_ratio > self.ball_walk_maximum_acceptance_ratio:
            raise ValueError("minimum acceptance ratio must not exceed maximum acceptance ratio")
        radii = (
            self.ball_walk_minimum_radius_factor,
            self.ball_walk_initial_radius_factor,
            self.ball_walk_maximum_radius_factor,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in radii) or not (
            radii[0] <= radii[1] <= radii[2]
        ):
            raise ValueError("radius factors must be positive and minimum <= initial <= maximum")
        if self.ball_walk_radius_update_factor <= 1.0:
            raise ValueError("ball_walk_radius_update_factor must exceed one")
        if not isinstance(self.ball_walk_ensure_in_box, bool):
            raise ValueError("ball_walk_ensure_in_box must be boolean")


def point_hit_and_run_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator,
    region_criterion: RegionCriterion | None = None,
    options: HitAndRunOptions | None = None,
) -> FloatArray:
    """Sample a feasible region with hybrid hit-and-run and adaptive ball walk."""

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    if n_sample == 0:
        return np.empty((0, design_box.dimension), dtype=np.float64)
    config = options or HitAndRunOptions()
    current = _initial_point(design_box, region_criterion, rng, config)
    radius = config.ball_walk_initial_radius_factor * design_box.lengths
    minimum_radius = config.ball_walk_minimum_radius_factor * design_box.lengths
    maximum_radius = config.ball_walk_maximum_radius_factor * design_box.lengths
    proposal_count = 0
    accepted_count = 0
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)

    for sample_index in range(n_sample + 1):
        burn_in = sample_index == 0
        step_count = config.burn_in_steps if burn_in else config.thinning_steps
        thinning = np.empty((step_count, design_box.dimension), dtype=np.float64)
        for step_index in range(step_count):
            if rng.random() < config.ball_walk_probability:
                proposal_count += 1
                direction = _unit_directions(rng, 1, design_box.dimension)[0]
                displacement = radius * direction
                proposal = current + displacement
                if config.ball_walk_ensure_in_box:
                    limit, _ = region_limit_line_search(
                        None,
                        current[None, :],
                        displacement[None, :],
                        design_box,
                        max_iterations=config.line_search_iterations,
                        first_search=config.line_search_first_search,
                        tolerance=config.line_search_tolerance,
                    )
                    proposal = current + min(1.0, float(limit[0])) * displacement
                    proposal = np.clip(proposal, design_box.lower, design_box.upper)
                if _is_feasible(proposal[None, :], design_box, region_criterion)[0]:
                    current = proposal
                    accepted_count += 1
                if proposal_count % config.ball_walk_update_frequency == 0:
                    ratio = accepted_count / proposal_count
                    if ratio < config.ball_walk_minimum_acceptance_ratio:
                        radius /= config.ball_walk_radius_update_factor
                    elif ratio > config.ball_walk_maximum_acceptance_ratio:
                        radius *= config.ball_walk_radius_update_factor
                    else:
                        radius *= ratio / config.ball_walk_target_acceptance_ratio
                    radius = np.minimum(np.maximum(radius, minimum_radius), maximum_radius)
                    proposal_count = accepted_count = 0
            else:
                direction = _unit_directions(rng, 1, design_box.dimension)[0]
                limits, _ = region_limit_line_search(
                    region_criterion,
                    np.vstack((current, current)),
                    np.vstack((-direction, direction)),
                    design_box,
                    max_iterations=config.line_search_iterations,
                    first_search=config.line_search_first_search,
                    tolerance=config.line_search_tolerance,
                )
                lower = np.clip(current - limits[0] * direction, design_box.lower, design_box.upper)
                upper = np.clip(current + limits[1] * direction, design_box.lower, design_box.upper)
                proposal = lower + rng.random() * (upper - lower)
                if _is_feasible(proposal[None, :], design_box, region_criterion)[0]:
                    current = proposal
            if not burn_in:
                thinning[step_index] = current
        if not burn_in:
            if config.thinning_criterion.casefold() == "max-distance" and sample_index > 1:
                selected = select_max_distance(
                    result[: sample_index - 1],
                    thinning,
                    1,
                    normalize_dimensions=config.thinning_normalize_dimensions,
                    metric=config.thinning_distance_metric,
                    distance_options=config.thinning_distance_options,
                )
                result[sample_index - 1] = thinning[selected[0]]
            else:
                result[sample_index - 1] = current
    return result


def _initial_point(
    box: Box,
    criterion: RegionCriterion | None,
    rng: np.random.Generator,
    options: HitAndRunOptions,
) -> FloatArray:
    initial = (
        (box.lower + box.upper) / 2.0 if options.initial_point is None else options.initial_point
    )
    if initial.size != box.dimension:
        raise ValueError("initial_point width must match the design box")
    if _is_feasible(initial[None, :], box, criterion)[0]:
        return initial.copy()
    candidates = box.lower + box.lengths * rng.random((options.initial_random_draws, box.dimension))
    feasible = _is_feasible(candidates, box, criterion)
    if np.any(feasible):
        return np.asarray(candidates[int(np.flatnonzero(feasible)[0])], dtype=np.float64)
    start_indices = rng.integers(0, candidates.shape[0], size=options.initial_line_scans)
    starts = candidates[start_indices]
    directions = _unit_directions(rng, options.initial_line_scans, box.dimension)
    limits, _ = region_limit_line_search(
        None,
        starts,
        directions,
        box,
        max_iterations=options.line_search_iterations,
        first_search=options.line_search_first_search,
        tolerance=options.line_search_tolerance,
    )
    fractions = np.linspace(0.0, 1.0, options.initial_line_scan_grid_points)
    for start, direction, limit in zip(starts, directions, limits, strict=True):
        scan = start + fractions[:, None] * limit * direction
        feasible = _is_feasible(scan, box, criterion)
        if np.any(feasible):
            return np.asarray(scan[int(np.flatnonzero(feasible)[0])], dtype=np.float64)
    raise RuntimeError("no feasible initial point could be found")


def _unit_directions(rng: np.random.Generator, count: int, dimension: int) -> FloatArray:
    direction = rng.normal(size=(count, dimension))
    norm = np.linalg.norm(direction, axis=1)
    while np.any(norm == 0.0):
        direction[norm == 0.0] = rng.normal(size=(int(np.sum(norm == 0.0)), dimension))
        norm = np.linalg.norm(direction, axis=1)
    return np.asarray(direction / norm[:, None], dtype=np.float64)


def _is_feasible(
    candidates: FloatArray,
    box: Box,
    criterion: RegionCriterion | None,
) -> BoolArray:
    inside = box.classify(candidates)[0]
    if criterion is None:
        return inside
    value = criterion(candidates)
    if isinstance(value, tuple):
        value = value[0]
    region = np.asarray(value)
    if region.dtype != np.bool_ or region.size != candidates.shape[0]:
        raise ValueError("region_criterion must return one boolean per sample")
    return np.asarray(inside & region.reshape(-1), dtype=np.bool_)


def _validate_count(value: int, *, allow_zero: bool) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < (0 if allow_zero else 1):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"n_sample must be a {qualifier} integer")


def _validate_iterations(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("max_iterations must be a positive integer")


def _validate_box_dimension(design_box: Box) -> None:
    """Reject the dimensionless box accepted by the generic geometry type."""

    if not isinstance(design_box, Box):
        raise TypeError("design_box must be a Box")
    if design_box.dimension == 0:
        raise ValueError("design_box must contain at least one design variable")


__all__: list[str] = [
    "HitAndRunOptions",
    "full_factorial_sample",
    "latin_hypercube_sample",
    "point_hit_and_run_sample",
    "random_sample",
]
