"""Generate design samples within a box using an explicit random generator.

Methods include uniform, Latin-hypercube, full-factorial, and hybrid hit-and-run sampling. A
region predicate can restrict feasible samples. Resource limits bound known allocations and
candidate work. Each sampling method uses its own geometric construction or random rule for
moving from the current point to the next point.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
from numpy.typing import DTypeLike
from scipy.spatial.distance import pdist
from scipy.stats import qmc

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_vector
from designopt.core.geometry import Box, region_limit_line_search, select_max_distance
from designopt.core.resources import ResourceBudgetPolicy

RegionCriterion = Callable[[FloatArray], object]


@dataclass(frozen=True, slots=True, kw_only=True)
class RandomBackendOptions:
    """Store the floating-point data type for NumPy uniform random draws.

    The selected type controls rounding precision and how many random values the generator
    consumes. A generator stores state that determines later draws; this state advances when
    drawing values.

    Parameters
    ----------
    dtype : numpy.dtype, default=numpy.float64
        Draw precision; only ``float32`` and ``float64`` are supported.

    Notes
    -----
    NumPy supports single- and double-precision draws. Selecting single precision changes both
    the generated values and generator advancement before box scaling.
    behavior before box scaling.
    """

    dtype: DTypeLike = np.float64

    def __post_init__(self) -> None:
        """Validate and normalize the floating-point data type used for random draws."""
        dtype = np.dtype(self.dtype)
        if dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
            raise ValueError("random backend dtype must be float32 or float64")
        object.__setattr__(self, "dtype", dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatinHypercubeBackendOptions:
    """Store validated SciPy and quality-criterion controls for Latin-hypercube generation.

    A Latin hypercube places one sample in each marginal stratum before optional optimization or
    rejection. Each marginal stratum is one equal interval along an individual coordinate.

    Parameters
    ----------
    scramble : bool, default=True
        Whether SciPy randomizes each position within its assigned coordinate interval,
        called a stratum.
    strength : {1, 2}, default=1
        Latin-hypercube strength. Strength two requests an orthogonal-array design, which
        balances combinations of coordinate intervals in every pair of dimensions, and
        imposes SciPy's restrictions on sample count.
    optimization : {"random-cd", "lloyd"}, optional
        SciPy optimization method applied after the initial Latin design.
    criterion : {"none", "maximin", "correlation"}, optional
        Quality criterion. Maximin maximizes the smallest pairwise
        distance. Correlation minimizes the largest absolute correlation between coordinate
        columns.
    iterations : int, default=1
        Number of independently randomized Latin designs considered per batch.

    Notes
    -----
    ``maximin`` and ``correlation`` select SciPy's
    ``random-cd`` optimization, which reduces uneven coverage through randomized coordinate
    descent; candidates are then ranked by the requested quality. ``none`` disables
    post-optimization. Random-CD preserves one point per stratum in each coordinate. Lloyd
    improves spacing but can lose the Latin stratum property; rejection also removes that
    guarantee. Defaults use one scrambled design without optimization.
    """

    scramble: bool = True
    strength: Literal[1, 2] = 1
    optimization: Literal["random-cd", "lloyd"] | None = None
    criterion: Literal["none", "maximin", "correlation"] | None = None
    iterations: int = 1

    def __post_init__(self) -> None:
        """Validate SciPy and quality-criterion Latin-hypercube controls."""
        if not isinstance(self.scramble, bool):
            raise TypeError("scramble must be bool")
        if self.strength not in {1, 2} or isinstance(self.strength, bool):
            raise ValueError("strength must be 1 or 2")
        if self.optimization not in {None, "random-cd", "lloyd"}:
            raise ValueError("optimization must be None, 'random-cd', or 'lloyd'")
        if self.criterion not in {None, "none", "maximin", "correlation"}:
            raise ValueError("criterion must be None, 'none', 'maximin', or 'correlation'")
        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, int)
            or self.iterations < 1
        ):
            raise ValueError("iterations must be a positive integer")

    @property
    def resolved_optimization(self) -> Literal["random-cd", "lloyd"] | None:
        """Return the SciPy optimization selected through either supported option form.

        Returns
        -------
        {"random-cd", "lloyd"} or None
            Explicit SciPy optimization when supplied; otherwise ``"random-cd"`` for the
            compatibility criteria ``"maximin"`` and ``"correlation"``, or ``None``.

        Explicit ``optimization`` takes precedence. Otherwise ``maximin`` and ``correlation``
        map to ``"random-cd"`` and ``none`` maps to ``None``.
        """

        if self.optimization is not None:
            return self.optimization
        return "random-cd" if self.criterion in {"maximin", "correlation"} else None


def random_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator,
    region_criterion: RegionCriterion | None = None,
    max_iterations: int = 1000,
    backend_options: RandomBackendOptions | Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> FloatArray:
    """Draw uniform samples from a box and optionally reject samples outside the requested region.

    Each candidate uses independent unit coordinates mapped into the box. Reject rows where the
    supplied region function returns false. Drawing candidates and retaining accepted rows is
    rejection sampling. Iteration and resource limits bound the candidate rows considered.

    Parameters
    ----------
    design_box : Box
        Nonempty finite bounds to sample.
    n_sample : int
        Nonnegative number of accepted rows to return.
    rng : numpy.random.Generator
        Caller-supplied random number generator (RNG) used for every draw. Its stored state
        advances as draws occur; a repeated initial state reproduces the same draws.
    region_criterion : callable, optional
        Function called once for all candidate rows, returning one Boolean per candidate,
        optionally as the first element of a tuple.
    max_iterations : int, default=1000
        Maximum number of full ``n_sample`` candidate batches.
    backend_options : RandomBackendOptions or mapping, optional
        Draw precision. Dictionary-like mappings accept NumPy data type ``dtype`` and
        ``Like``, which takes the data type of its value.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample arrays and total generated candidate rows. Rejection batches stop
        before exceeding the work cap.

    Returns
    -------
    numpy.ndarray
        Accepted points with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    RuntimeError
        If rejection sampling cannot collect the requested count within the maximum number
        of candidate batches.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    _validate_iterations(max_iterations)
    backend = _random_backend_options(backend_options)
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(n_sample, "maximum_samples", "random sampling")
    policy.estimate_allocation(
        n_sample, design_box.dimension, copies=4, operation="random sampling"
    )
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    generated = 0
    for batch_index in range(max_iterations):
        if generated == n_sample:
            return result
        policy.require_at_most(
            (batch_index + 1) * n_sample, "maximum_evaluations", "random candidate rows"
        )
        normalized = rng.random(
            (n_sample, design_box.dimension),
            dtype=backend.dtype,  # type: ignore[arg-type]
        )
        candidates = design_box.interpolate(normalized)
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
    scramble: bool | None = None,
    strength: int | None = None,
    optimization: str | None = None,
    criterion: str | None = None,
    iterations: int | None = None,
    backend_options: LatinHypercubeBackendOptions | Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> FloatArray:
    """Generate Latin-hypercube batches and retain samples accepted by the region predicate.

    The initial design places one point in each equal interval along every coordinate. These
    intervals are called strata. Placing samples across those intervals is stratification.
    Optimization and rejection can change the final stratification as documented below.

    Parameters
    ----------
    design_box : Box
        Nonempty finite bounds to sample.
    n_sample : int
        Nonnegative number of accepted rows to return.
    rng : numpy.random.Generator
        Caller-supplied random number generator (RNG) providing initial random states for
        SciPy batches. Consuming those states advances this generator too.
    region_criterion : callable, optional
        Function called once for all candidate rows, returning one Boolean per candidate,
        optionally as the first element of a tuple.
    max_iterations : int, default=1000
        Maximum number of complete Latin-hypercube batches.
    scramble : bool, optional
        Override implementation scrambling.
    strength : {1, 2}, optional
        Override implementation design strength.
    optimization : {"random-cd", "lloyd"}, optional
        Override SciPy optimization applied after the initial design.
    criterion : {"none", "maximin", "correlation"}, optional
        Override the quality criterion.
    iterations : int, optional
        Override the number of independent Latin designs ranked per batch.
    backend_options : LatinHypercubeBackendOptions or mapping, optional
        Option object or dictionary supplying defaults for SciPy and quality-criterion
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known arrays and total candidate rows across rejection and ranking
        iterations. The estimates exclude hidden SciPy optimization workspace.

    Returns
    -------
    numpy.ndarray
        Accepted points with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    RuntimeError
        If the requested feasible count is not reached within ``max_iterations`` batches.

    Notes
    -----
    SciPy's scrambling, orthogonal-array strength, and post-optimization settings are exposed
    directly as keyword options.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    _validate_iterations(max_iterations)
    backend = _latin_hypercube_backend_options(backend_options)
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(n_sample, "maximum_samples", "Latin-hypercube sampling")
    policy.estimate_allocation(
        n_sample, design_box.dimension, copies=5, operation="Latin-hypercube sampling"
    )
    scramble_value = backend.scramble if scramble is None else scramble
    strength_value = backend.strength if strength is None else strength
    criterion_value = backend.criterion if criterion is None else criterion
    optimization_value = backend.optimization if optimization is None else optimization
    iterations_value = backend.iterations if iterations is None else iterations
    resolved = LatinHypercubeBackendOptions(
        scramble=scramble_value,
        strength=strength_value,  # type: ignore[arg-type]
        optimization=optimization_value,  # type: ignore[arg-type]
        criterion=criterion_value,  # type: ignore[arg-type]
        iterations=iterations_value,
    )
    if resolved.criterion == "maximin":
        policy.estimate_allocation(
            n_sample * (n_sample - 1) // 2, operation="Latin maximin pairwise distances"
        )
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    if n_sample == 0:
        return result
    generated = 0
    free = design_box.upper > design_box.lower
    for batch_index in range(max_iterations):
        policy.require_at_most(
            (batch_index + 1) * n_sample * resolved.iterations,
            "maximum_evaluations",
            "Latin candidate rows",
        )
        candidates = np.tile(design_box.lower, (n_sample, 1))
        if np.any(free):
            normalized = _best_latin_hypercube(int(np.count_nonzero(free)), n_sample, rng, resolved)
            unit = np.zeros((n_sample, design_box.dimension))
            unit[:, free] = normalized
            candidates = design_box.interpolate(unit)
        accepted = candidates[_is_feasible(candidates, design_box, region_criterion)]
        use = min(accepted.shape[0], n_sample - generated)
        result[generated : generated + use] = accepted[:use]
        generated += use
        if generated == n_sample:
            return result
    raise RuntimeError(f"maximum iterations reached; generated {generated} of {n_sample} samples")


def _best_latin_hypercube(
    dimension: int,
    number_samples: int,
    rng: np.random.Generator,
    options: LatinHypercubeBackendOptions,
) -> FloatArray:
    """Generate independent Latin designs and select the best according to the configured
    criterion.

    Parameters
    ----------
    dimension : int
        Number of free coordinate columns.
    number_samples : int
        Candidate rows in each design.
    rng : numpy.random.Generator
        Explicit generator supplying random states to the SciPy samplers.
    options : LatinHypercubeBackendOptions
        Validated generation controls, ranking criterion, and candidate count.

    Returns
    -------
    numpy.ndarray
        Unit-coordinate design with shape ``(number_samples, dimension)``. Keep the first
        design when qualities tie or no ranking criterion is active.

    Notes
    -----
    Candidate ranking maximizes the selected quality measure. More candidates can improve
    that measure at the cost of more generation work; they do not guarantee a global optimum.
    """

    best: FloatArray | None = None
    best_quality = -np.inf
    for _ in range(options.iterations):
        sampler = qmc.LatinHypercube(
            d=dimension,
            scramble=options.scramble,
            strength=options.strength,
            optimization=options.resolved_optimization,
            seed=rng,
        )
        candidate = np.asarray(sampler.random(n=number_samples), dtype=np.float64)
        quality = _latin_hypercube_quality(candidate, options.criterion)
        if best is None or quality > best_quality:
            best = candidate
            best_quality = quality
    if best is None:  # pragma: no cover - validated options make this unreachable
        raise RuntimeError("Latin-hypercube iteration budget produced no design")
    return best


def _latin_hypercube_quality(
    samples: FloatArray,
    criterion: Literal["none", "maximin", "correlation"] | None,
) -> float:
    """Calculate a Latin-design quality score for which larger values are better.

    Parameters
    ----------
    samples : numpy.ndarray
        Unit-coordinate design with one candidate point per row.
    criterion : {"none", "maximin", "correlation"} or None
        Validated design-ranking rule.

    Returns
    -------
    float
        Minimum pairwise Euclidean distance for maximin, or negative maximum absolute
        column correlation. Return zero when no meaningful comparison is available.

    Notes
    -----
    Maximin uses the smallest pairwise distance, favoring separated samples. Correlation negates
    the largest absolute coordinate-column correlation, favoring weaker correlation. If the
    criterion has no meaningful comparison, return zero.
    """

    if criterion == "maximin" and samples.shape[0] > 1:
        return float(np.min(pdist(samples)))
    if criterion == "correlation" and samples.shape[0] > 1 and samples.shape[1] > 1:
        correlation = np.atleast_2d(
            np.asarray(np.corrcoef(samples, rowvar=False), dtype=np.float64)
        )
        off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]
        return -float(np.max(np.abs(off_diagonal)))
    return 0.0


def full_factorial_sample(
    design_box: Box,
    n_sample: int,
    *,
    condensed: bool = False,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> FloatArray:
    """Generate every combination of equally spaced coordinate levels in a box.

    The requested count must be a perfect power of the box dimension. The first coordinate
    varies fastest.

    Parameters
    ----------
    design_box : Box
        Nonempty finite lower and upper bounds.
    n_sample : int
        Positive total sample count. It must be an exact ``dimension``-th power.
    condensed : bool, default=False
        If true, place levels strictly inside the bounds at ``i/(n_levels+1)``; otherwise
        include both bounds when more than one level exists.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds total rows and known grid/output allocations before generation.

    Returns
    -------
    numpy.ndarray
        Full-factorial design with ``n_sample`` rows.

    Notes
    -----
    The first design variable changes fastest, as in an ``ij``-indexed grid followed by
    column-major flattening: finish each column before starting the next column.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=False)
    if not isinstance(condensed, bool):
        raise ValueError("condensed must be boolean")
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(n_sample, "maximum_samples", "factorial sampling")
    policy.require_at_most(n_sample, "maximum_evaluations", "factorial rows")
    policy.estimate_allocation(
        n_sample, design_box.dimension, copies=4, operation="factorial grids"
    )
    lower, upper = 1, n_sample
    while lower < upper:
        middle = (lower + upper) // 2
        if middle**design_box.dimension < n_sample:
            lower = middle + 1
        else:
            upper = middle
    level = lower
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
    return design_box.interpolate(normalized)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HitAndRunOptions(ImmutableArrayRecord):
    """Store controls for hybrid hit-and-run and adaptive ball-walk sampling.

    A chain updates the current point to form each next candidate. Burn-in discards initial
    updates. Thinning keeps selected updates and discards intervening ones.

    Parameters
    ----------
    initial_point : array_like, optional
        Preferred feasible start; the box center is tried when omitted.
    initial_random_draws : int, default=100
        Uniform candidates tried when the preferred point is infeasible.
    initial_line_scans, initial_line_scan_grid_points : int, default=100
        Number of random rays and points per ray used as a final start search.
    burn_in_steps : int, default=100
        Initial updates discarded before collecting samples. Each Markov-chain update
        depends on the current point.
    thinning_steps : int, default=10
        Transitions generated between returned samples.
    thinning_criterion : {"last", "max-distance"}, default="max-distance"
        Retain the final transition or the thinning candidate farthest from already returned
        samples.
    ball_walk_probability : float, default=0.2
        Probability of choosing an adaptive ball-walk proposal instead of a hit-and-run line
        proposal.
    ball_walk_initial_radius_factor, ball_walk_minimum_radius_factor,
    ball_walk_maximum_radius_factor : float
        Per-dimension radii expressed as fractions of box side lengths.
    ball_walk_update_frequency : int, default=10
        Proposal count between radius adaptations.
    ball_walk_minimum_acceptance_ratio, ball_walk_maximum_acceptance_ratio,
    ball_walk_target_acceptance_ratio : float
        Acceptance thresholds and target in ``(0, 1]``.
    ball_walk_radius_update_factor : float, default=1.5
        Multiplicative radius adjustment, strictly greater than one.
    ball_walk_ensure_in_box : bool, default=False
        Clip each ball proposal to the box boundary along its displacement.
    line_search_iterations, line_search_first_search, line_search_tolerance
        Controls forwarded to :func:`region_limit_line_search`.
    thinning_normalize_dimensions, thinning_distance_metric, thinning_distance_options
        Controls forwarded to :func:`select_max_distance`.
    """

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
        """Validate sampling counts, probabilities, radius bounds, and search controls."""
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
        if not isinstance(self.thinning_criterion, str) or (
            self.thinning_criterion.casefold() not in {"last", "max-distance"}
        ):
            raise ValueError("thinning_criterion must be 'last' or 'max-distance'")
        if not isinstance(self.line_search_first_search, str) or (
            self.line_search_first_search.casefold() not in {"bracketing", "linear", "none"}
        ):
            raise ValueError("line_search_first_search must be bracketing, linear, or none")
        if self.line_search_tolerance is not None and (
            not np.isfinite(self.line_search_tolerance) or self.line_search_tolerance <= 0.0
        ):
            raise ValueError("line_search_tolerance must be positive and finite")
        if not isinstance(self.thinning_normalize_dimensions, bool):
            raise ValueError("thinning_normalize_dimensions must be boolean")
        if not isinstance(self.thinning_distance_metric, str) or not self.thinning_distance_metric:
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
        if (
            not np.isfinite(self.ball_walk_radius_update_factor)
            or self.ball_walk_radius_update_factor <= 1.0
        ):
            raise ValueError("ball_walk_radius_update_factor must exceed one")
        if not isinstance(self.ball_walk_ensure_in_box, bool):
            raise ValueError("ball_walk_ensure_in_box must be boolean")
        ImmutableArrayRecord.__post_init__(self)


def point_hit_and_run_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator,
    region_criterion: RegionCriterion | None = None,
    options: HitAndRunOptions | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> FloatArray:
    """Sample a feasible box region with a hybrid hit-and-run and adaptive ball-walk chain.

    Alternate bounded directional moves with local shell proposals. Acceptance-rate feedback
    adjusts the ball radius within the configured bounds.

    Each transition proposes a candidate from the current point. Under a fixed proposal rule,
    this state-to-state construction is a Markov chain. Here adaptation and distance-based
    thinning modify its sampling rule; returned rows are not guaranteed to be independent
    uniform draws.

    Parameters
    ----------
    design_box : Box
        Nonempty axis-aligned containing box.
    n_sample : int
        Nonnegative number of samples to return.
    rng : numpy.random.Generator
        Caller-supplied random number generator (RNG). Drawing random candidates advances
        its stored state without using NumPy's global generator.
    region_criterion : callable, optional
        Additional function returning one Boolean feasibility result per row inside the box.
    options : HitAndRunOptions, optional
        Initialization, transition, adaptation, and thinning controls.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds known output/initialization/transition arrays and a conservative
        candidate-check work estimate before drawing or invoking predicates.

    Returns
    -------
    numpy.ndarray
        Feasible samples with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    RuntimeError
        If no feasible initial point can be found.

    Notes
    -----
    Hit-and-run chooses a random line through the current point and moves within its feasible
    interval. The chain maps free coordinates to the interval [0, 1] before proposing moves.
    Free coordinates have nonzero box width; fixed coordinates remain unchanged. For a local
    ball-walk move, it draws a uniform unit direction ``u`` over the free coordinates, then
    proposes ``current + radius * u`` with elementwise multiplication.
    The radius vector scales each coordinate direction. In physical coordinates, box lengths
    also scale the move. Proposals lie on this scaled sphere's surface, called a shell;
    the method does not draw a random interior radius. Normalizing independent Gaussian
    coordinates gives uniform directions because their joint distribution is rotation-invariant.
    With ``ball_walk_ensure_in_box=True``, ray truncation shortens moves that cross the box
    boundary.
    The region criterion can still reject the shortened proposal.

    The chain mixes these moves and adapts the ball radius to observed acceptance. Burn-in means
    discarded initial moves. Under ``"max-distance"`` thinning, one intermediate state is
    selected to improve separation from previously returned rows.
    """

    _validate_box_dimension(design_box)
    _validate_count(n_sample, allow_zero=True)
    if options is not None and not isinstance(options, HitAndRunOptions):
        raise TypeError("options must be HitAndRunOptions or None")
    config = options if options is not None else HitAndRunOptions()
    if config.initial_point is not None and config.initial_point.size != design_box.dimension:
        raise ValueError("initial_point width must match the design box")
    if resource_policy is not None and not isinstance(resource_policy, ResourceBudgetPolicy):
        raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
    if n_sample == 0:
        return np.empty((0, design_box.dimension), dtype=np.float64)
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(n_sample, "maximum_samples", "hit-and-run samples")
    transitions = int(config.burn_in_steps) + n_sample * int(config.thinning_steps)
    initialization_work = (
        1
        + int(config.initial_random_draws)
        + int(config.initial_line_scans) * int(config.initial_line_scan_grid_points)
    )
    policy.require_at_most(
        initialization_work + transitions * (4 * int(config.line_search_iterations) + 5),
        "maximum_evaluations",
        "hit-and-run candidate checks",
    )
    retained_rows = (
        n_sample
        + max(int(config.burn_in_steps), int(config.thinning_steps))
        + int(config.initial_random_draws)
        + int(config.initial_line_scans)
        + int(config.initial_line_scan_grid_points)
    )
    policy.estimate_allocation(
        retained_rows, design_box.dimension, copies=4, operation="hit-and-run arrays"
    )
    original_box = design_box
    original_criterion = region_criterion
    free = design_box.upper > design_box.lower
    design_box = Box(np.zeros(design_box.dimension), free.astype(np.float64))
    if config.initial_point is not None:
        unit_initial = original_box.unit_coordinates(config.initial_point[None, :])[0]
        config = replace(config, initial_point=unit_initial)
    if original_criterion is not None:

        def unit_criterion(points: FloatArray) -> object:
            """Convert unit coordinates to physical box coordinates, then evaluate the region
            predicate.

            Parameters
            ----------
            points : numpy.ndarray
                In-box unit-coordinate sample rows.

            Returns
            -------
            object
                Original predicate output for the physical-coordinate rows.
            """
            return original_criterion(original_box.interpolate(points))

        region_criterion = unit_criterion
    current = _initial_point(design_box, region_criterion, rng, config)
    free = design_box.lengths > 0.0
    if not np.any(free):
        return original_box.interpolate(np.tile(current, (n_sample, 1)))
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
                direction = np.zeros(design_box.dimension)
                direction[free] = _unit_directions(rng, 1, int(np.count_nonzero(free)))[0]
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
                direction = np.zeros(design_box.dimension)
                direction[free] = _unit_directions(rng, 1, int(np.count_nonzero(free)))[0]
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
                fraction = rng.random()
                proposal = (1.0 - fraction) * lower + fraction * upper
                if _is_feasible(proposal[None, :], design_box, region_criterion)[0]:
                    current = proposal
            if not burn_in:
                thinning[step_index] = current
        if not burn_in:
            if config.thinning_criterion.casefold() == "max-distance" and sample_index > 1:
                selected = select_max_distance(
                    original_box.interpolate(result[: sample_index - 1]),
                    original_box.interpolate(thinning),
                    1,
                    normalize_dimensions=config.thinning_normalize_dimensions,
                    metric=config.thinning_distance_metric,
                    distance_options=config.thinning_distance_options,
                    resource_policy=policy,
                )
                result[sample_index - 1] = thinning[selected[0]]
            else:
                result[sample_index - 1] = current
    return original_box.interpolate(result)


def _initial_point(
    box: Box,
    criterion: RegionCriterion | None,
    rng: np.random.Generator,
    options: HitAndRunOptions,
) -> FloatArray:
    """Find a feasible initial point using the supplied preference, random candidates, then line
    scans.

    Parameters
    ----------
    box : Box
        Validated containing box.
    criterion : callable or None
        Additional Boolean acceptance predicate for rows inside the box.
    rng : numpy.random.Generator
        Explicit generator for fallback candidates, starts, and ray directions.
    options : HitAndRunOptions
        Preferred start and finite budgets for random candidates and line scans.

    Returns
    -------
    numpy.ndarray
        Feasible coordinate vector with ``box.dimension`` entries.

    Raises
    ------
    ValueError
        If the preferred point width or predicate result is invalid.
    RuntimeError
        If every bounded initialization attempt fails.

    Notes
    -----
    A chain requires an accepted state before proposing transitions. Random candidates and
    bounded rays broaden the start search, but failure does not prove that the region is empty.
    """
    initial = (
        box.lower / 2.0 + box.upper / 2.0
        if options.initial_point is None
        else options.initial_point
    )
    if initial.size != box.dimension:
        raise ValueError("initial_point width must match the design box")
    if _is_feasible(initial[None, :], box, criterion)[0]:
        return initial.copy()
    candidates = box.interpolate(rng.random((options.initial_random_draws, box.dimension)))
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
    fractions = (
        np.asarray([0.5])
        if options.initial_line_scan_grid_points == 1
        else np.linspace(0.0, 1.0, options.initial_line_scan_grid_points)
    )
    for start, direction, limit in zip(starts, directions, limits, strict=True):
        scan = start + fractions[:, None] * limit * direction
        feasible = _is_feasible(scan, box, criterion)
        if np.any(feasible):
            return np.asarray(scan[int(np.flatnonzero(feasible)[0])], dtype=np.float64)
    raise RuntimeError("no feasible initial point could be found")


def _unit_directions(rng: np.random.Generator, count: int, dimension: int) -> FloatArray:
    """Draw unit directions by normalizing nonzero Gaussian vectors.

    Parameters
    ----------
    rng : numpy.random.Generator
        Explicit generator for standard-normal draws.
    count : int
        Nonnegative number of direction rows.
    dimension : int
        Positive coordinate count per direction.

    Returns
    -------
    numpy.ndarray
        Unit vectors with shape ``(count, dimension)``.

    Notes
    -----
    Independent standard-normal coordinates have a rotation-invariant joint distribution.
    Removing their lengths therefore gives uniform directions on the unit hypersphere.
    Redraw zero-length rows because they have no direction.
    """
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
    """Return inclusive box membership combined with the optional region predicate.

    Parameters
    ----------
    candidates : numpy.ndarray
        Finite coordinate rows with ``box.dimension`` columns.
    box : Box
        Inclusive containing bounds.
    criterion : callable or None
        Predicate receiving only in-box rows. A tuple stores its Boolean mask first.

    Returns
    -------
    numpy.ndarray
        One Boolean per original candidate row. Out-of-box rows remain False.

    Raises
    ------
    ValueError
        If the predicate does not return one Boolean per in-box row.

    Notes
    -----
    Checking box bounds first avoids calling a region model outside its declared domain.
    The retained row positions pair predicate results with the original candidates.
    """
    inside = box.classify(candidates)[0]
    if criterion is None:
        return inside
    if not np.any(inside):
        return inside
    value = criterion(candidates[inside])
    if isinstance(value, tuple):
        value = value[0]
    region = np.asarray(value)
    if region.dtype != np.bool_ or region.size != np.count_nonzero(inside):
        raise ValueError("region_criterion must return one boolean per sample")
    inside[inside] = region.reshape(-1)
    return inside


def _validate_count(value: int, *, allow_zero: bool) -> None:
    """Require a nonnegative integer sample count."""
    if not isinstance(value, int) or isinstance(value, bool) or value < (0 if allow_zero else 1):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"n_sample must be a {qualifier} integer")


def _validate_iterations(value: int) -> None:
    """Require a positive integer rejection-sampling iteration limit."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("max_iterations must be a positive integer")


def _validate_box_dimension(design_box: Box) -> None:
    """Require a :class:`Box` with at least one design dimension."""

    if not isinstance(design_box, Box):
        raise TypeError("design_box must be a Box")
    if design_box.dimension == 0:
        raise ValueError("design_box must contain at least one design variable")


def _random_backend_options(
    value: RandomBackendOptions | Mapping[str, object] | None,
) -> RandomBackendOptions:
    """Validate typed or mapping options for uniform random draws.

    Dictionary-like option keys ignore letter case, underscores, and hyphens. ``Like`` uses the
    NumPy element data type (dtype) of its value and is mutually exclusive with ``dtype``.
    """

    if value is None:
        return RandomBackendOptions()
    if isinstance(value, RandomBackendOptions):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("backend_options must be RandomBackendOptions, a mapping, or None")
    normalized = {
        str(name).casefold().replace("_", "").replace("-", ""): item for name, item in value.items()
    }
    unknown = sorted(set(normalized) - {"dtype", "like"})
    if unknown:
        raise ValueError(f"unsupported random backend options: {unknown}")
    if "dtype" in normalized and "like" in normalized:
        raise ValueError("provide dtype or Like, not both")
    dtype = (
        np.asarray(normalized["like"]).dtype
        if "like" in normalized
        else normalized.get("dtype", np.float64)
    )
    return RandomBackendOptions(dtype=cast(DTypeLike, dtype))


def _latin_hypercube_backend_options(
    value: LatinHypercubeBackendOptions | Mapping[str, object] | None,
) -> LatinHypercubeBackendOptions:
    """Validate typed or mapping Latin-hypercube controls.

    Dictionary-like option keys ignore letter case, underscores, and hyphens. ``Smooth`` accepts
    Boolean values or ``"on"``/``"off"`` and aliases ``scramble``.
    """

    if value is None:
        return LatinHypercubeBackendOptions()
    if isinstance(value, LatinHypercubeBackendOptions):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("backend_options must be LatinHypercubeBackendOptions, a mapping, or None")
    normalized = {
        str(name).casefold().replace("_", "").replace("-", ""): item for name, item in value.items()
    }
    aliases = {
        "scramble": "scramble",
        "strength": "strength",
        "optimization": "optimization",
        "criterion": "criterion",
        "iterations": "iterations",
    }
    unknown = sorted(set(normalized) - set(aliases) - {"smooth"})
    if unknown:
        raise ValueError(f"unsupported Latin-hypercube backend options: {unknown}")
    values = {aliases[name]: item for name, item in normalized.items() if name in aliases}
    if "smooth" in normalized:
        if "scramble" in values:
            raise ValueError("provide Scramble or Smooth, not both")
        smooth = normalized["smooth"]
        if isinstance(smooth, str) and smooth.casefold() in {"on", "off"}:
            values["scramble"] = smooth.casefold() == "on"
        elif isinstance(smooth, (bool, np.bool_)):
            values["scramble"] = bool(smooth)
        else:
            raise ValueError("Smooth must be 'on', 'off', or bool")
    if "criterion" in values and isinstance(values["criterion"], str):
        values["criterion"] = values["criterion"].casefold()
    return LatinHypercubeBackendOptions(**values)  # type: ignore[arg-type]


__all__: list[str] = [
    "HitAndRunOptions",
    "LatinHypercubeBackendOptions",
    "RandomBackendOptions",
    "full_factorial_sample",
    "latin_hypercube_sample",
    "point_hit_and_run_sample",
    "random_sample",
]
