# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Design samples in a box, with an explicit generator for random draws.

The samplers place points in a box. A region criterion can restrict them further: a function
that receives the in-box candidate rows in one call and returns one Boolean per row, optionally
as the first element of a tuple. A candidate is accepted if it lies in the box, bounds included,
and the region criterion returns True for it. The criterion sees only in-box rows, so a region
model is never called outside its domain. Sampling evaluates no performance or physical
feasibility requirement; a caller that needs them puts them into the region criterion.

The methods:

- Uniform rejection sampling (:func:`random_sample`) draws independent uniform candidates and
  keeps the accepted ones in draw order. If the region covers a fraction ``p`` of the box, a
  batch of ``m`` candidates gives about ``p * m`` accepted rows.
- Latin-hypercube sampling (:func:`latin_hypercube_sample`) divides the range of each
  coordinate into ``m`` equal intervals, the strata, and places one of its ``m`` points in each
  stratum of every coordinate. This stratification covers each coordinate evenly. Strength two
  (an orthogonal array) also balances every pair of coordinates. SciPy can then optimize the
  design: random coordinate descent (``"random-cd"``) reduces the uneven coverage
  (discrepancy) and keeps one point per stratum. Lloyd iteration (``"lloyd"``) improves the
  spacing but can lose that property. Rejection by the region criterion also loses it.
- Halton and Sobol sequences have low discrepancy. The fraction of points in a sub-box
  approximates its fraction of the volume. The rows are dependent, even after scrambling.
  Filtering a sequence can destroy its balance, so these samplers return consecutive rows.

  - :func:`halton_sample` reverses the digits of the row index across the radix point
    (the radical inverse). Each free coordinate uses a different prime base. Large bases
    can produce stripes in short samples. To break these patterns, digit scrambling
    permutes the digits independently for each base and position (Owen, 2017, *A randomized
    Halton algorithm in R*). All rows share each permutation.
  - :func:`sobol_sample` combines binary fractions called direction numbers by bitwise
    exclusive OR. Each set bit in the Gray code of the row index selects a direction.
    Consecutive codes differ by one bit, so a single direction updates the point. The
    Joe-Kuo direction numbers favor the earlier coordinates. Linear matrix scrambling
    mixes each fractional bit with random earlier bits and then adds a random digital
    shift by exclusive OR. This preserves the balance of aligned blocks.

- Full-factorial sampling (:func:`full_factorial_sample`) takes every combination of equally
  spaced levels of the coordinates. It uses no random numbers.
- Hit-and-run sampling (:func:`point_hit_and_run_sample`) runs a Markov chain: each step
  proposes a new point from the current point only, and moves there if the proposal is
  accepted. A hit-and-run step draws a uniform random direction, finds the accepted interval
  of the line through the current point with
  :func:`~designoptpy.core.regions.region_limit_line_search`, and proposes a uniform point on
  it. A ball-walk step proposes ``current + radius * u`` for a uniform unit direction ``u``:
  a point on the surface (shell) of a scaled sphere, not inside it. The ball-walk radius adapts
  to the fraction of accepted ball-walk proposals. Burn-in discards the first steps, so that
  the start point has less influence. Thinning returns one state per group of steps, which
  reduces the correlation between returned rows. The chain works in unit coordinates, so radii
  are fractions of the box side lengths, and fixed coordinates (zero width) do not move.
  Adaptation and distance-based thinning change the chain rule, so the returned rows are
  neither independent nor guaranteed uniform draws from the region.

Random draws use the keyword ``rng``: a NumPy ``Generator``, a nonnegative integer seed, or
None. ``numpy.random.default_rng`` converts it. A Generator is used directly, and its state
advances with each draw. An integer seed creates a new generator, so equal seeds give equal
samples. None draws fresh operating-system entropy. No sampler uses NumPy's global generator.

A NumPy generator has two parts of state. The bit state (``generator.bit_generator.state``)
determines each direct draw. The seed sequence derives independent child streams from one
seed: spawning a child increments its spawn count and leaves the bit state unchanged. SciPy's
Latin-hypercube sampler spawns a child of ``rng`` and draws from the child. Restoring the bit
state alone therefore does not replay a Latin-hypercube design. :func:`copy_generator` copies
both parts.
"""

from __future__ import annotations

import copy
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.random.bit_generator import ISeedSequence
from numpy.typing import DTypeLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.regions import region_limit_line_search, select_max_distance
from designoptpy.core.validation import validate_integer

RegionCriterion = Callable[[FloatArray], object]


@dataclass(frozen=True, slots=True, kw_only=True)
class RandomBackendOptions:
    """Draw precision of :func:`random_sample`.

    Parameters
    ----------
    dtype : numpy.dtype, default=numpy.float64
        ``float32`` or ``float64``. The precision changes the drawn values and how far each draw
        advances the generator.

    Raises
    ------
    TypeError
        If NumPy does not understand ``dtype`` as a data type.
    ValueError
        If ``dtype`` is another data type.
    """

    dtype: DTypeLike = np.float64

    def __post_init__(self) -> None:
        """Store ``dtype`` as a validated NumPy data type."""
        dtype = np.dtype(self.dtype)
        if dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
            raise ValueError("random backend dtype must be float32 or float64")
        object.__setattr__(self, "dtype", dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatinHypercubeBackendOptions:
    """SciPy and design-ranking options of :func:`latin_hypercube_sample`.

    The module docstring explains strata, strength, and the optimization methods. The defaults give
    one scrambled design without optimization.

    Parameters
    ----------
    scramble : bool, default=True
        True places each point at a random position in its stratum. False places it at the
        center of the stratum.
    strength : {1, 2}, default=1
        Latin-hypercube strength. Strength two restricts the number of rows of a batch, as SciPy
        requires.
    optimization : {"random-cd", "lloyd"} or None, default=None
        SciPy optimization after the initial design. None uses the optimization that
        ``criterion`` selects (see :attr:`resolved_optimization`).
    criterion : {"none", "maximin", "correlation"} or None, default=None
        Ranking criterion of the candidate designs. ``"maximin"`` prefers the largest smallest
        pairwise distance. ``"correlation"`` prefers the smallest largest absolute correlation
        between coordinates. None and ``"none"`` rank nothing.
    iterations : int, default=1
        Number of candidate designs per batch, at least 1. The best design under ``criterion`` is
        kept; ties and no criterion keep the first. Tradeoff: more candidates can improve the
        criterion but cost more generation work, and they do not guarantee the best design.

    Raises
    ------
    TypeError
        If ``scramble`` is not Boolean, ``strength`` or ``iterations`` is not an integer, or
        ``optimization`` or ``criterion`` is not a string.
    ValueError
        If ``strength``, ``optimization``, or ``criterion`` is not an accepted value, or
        ``iterations`` is below one.
    """

    scramble: bool = True
    strength: Literal[1, 2] = 1
    optimization: Literal["random-cd", "lloyd"] | None = None
    criterion: Literal["none", "maximin", "correlation"] | None = None
    iterations: int = 1

    def __post_init__(self) -> None:
        """Validate the options and store the canonical name of each choice."""
        if not isinstance(self.scramble, bool):
            raise TypeError("scramble must be bool")
        strength = validate_integer(self.strength, "strength")
        if strength not in {1, 2}:
            raise ValueError("strength must be 1 or 2")
        object.__setattr__(self, "strength", strength)
        if self.optimization is not None:
            object.__setattr__(
                self,
                "optimization",
                parse_choice(self.optimization, ("random-cd", "lloyd"), name="optimization"),
            )
        if self.criterion is not None:
            object.__setattr__(
                self,
                "criterion",
                parse_choice(self.criterion, ("none", "maximin", "correlation"), name="criterion"),
            )
        object.__setattr__(
            self, "iterations", validate_integer(self.iterations, "iterations", minimum=1)
        )

    @property
    def resolved_optimization(self) -> Literal["random-cd", "lloyd"] | None:
        """SciPy optimization of the design: ``"random-cd"``, ``"lloyd"``, or None.

        An explicit ``optimization`` takes precedence. Otherwise, ``"maximin"`` and
        ``"correlation"`` select ``"random-cd"``, and ``"none"`` or no criterion select None.
        """

        if self.optimization is not None:
            return self.optimization
        return "random-cd" if self.criterion in {"maximin", "correlation"} else None


def copy_generator(generator: np.random.Generator) -> np.random.Generator:
    """Return an independent full copy of a NumPy random generator.

    The copy draws the same numbers as ``generator`` from its current state, also in samplers that
    spawn child generators, such as :func:`latin_hypercube_sample`. The two generators do not
    advance each other.

    Parameters
    ----------
    generator : numpy.random.Generator
        Generator to copy. It is not changed.

    Returns
    -------
    numpy.random.Generator
        New generator of the same bit-generator type with an equal bit state. Its seed sequence
        is an equal, separate ``SeedSequence``, or None when ``generator`` has none.

    Raises
    ------
    TypeError
        If ``generator`` is not a ``numpy.random.Generator``, or its seed source is not one of
        the three forms in the Notes.

    Notes
    -----
    The module docstring explains the bit state and the seed sequence. The function accepts the
    three seed sources that NumPy creates:

    - A ``SeedSequence``, as from ``default_rng`` or a bit-generator constructor with a seed. The
      copy gets a new ``SeedSequence`` with a copy of its entropy, spawn key, pool size, and spawn
      count. The entropy is copied too, because a list or array entropy is mutable.
    - No seed sequence, for a Philox generator built with an explicit key, such as
      ``Generator(Philox(key=42))``.
    - No seed sequence, for an MT19937 generator from legacy seeding, such as the bit generator of
      ``RandomState(7)``.

    A generator without a seed sequence cannot spawn children, so a spawning sampler fails for it
    and for its copy. A new seed sequence from fresh entropy would instead give the copy unrelated
    child streams. A user-defined ``ISeedSequence`` cannot be copied in full, so it raises.

    ``copy.deepcopy(generator)`` keeps the seed sequence only with NumPy 2.0 and later; NumPy 1.26
    gives the copy a new seed sequence from fresh entropy. This function gives the same full copy
    with both versions.
    """

    if not isinstance(generator, np.random.Generator):
        raise TypeError("generator must be a numpy.random.Generator.")
    source = generator.bit_generator
    # NumPy's type stubs omit None, but a key-seeded Philox or legacy MT19937 returns None.
    sequence: ISeedSequence | None = source.seed_seq
    bit_generator: np.random.BitGenerator
    if isinstance(sequence, np.random.SeedSequence):
        sequence_copy = np.random.SeedSequence(
            entropy=copy.deepcopy(sequence.entropy),
            spawn_key=sequence.spawn_key,
            pool_size=sequence.pool_size,
            n_children_spawned=sequence.n_children_spawned,
        )
        bit_generator = type(source)(sequence_copy)
    elif sequence is None and isinstance(source, np.random.Philox):
        # An explicit key is the public way to build a Philox without a seed sequence.
        bit_generator = type(source)(key=0)
    elif sequence is None and isinstance(source, np.random.MT19937):
        # Legacy seeding is the one way to build an MT19937 without a seed sequence.
        legacy = type(source)()
        legacy._legacy_seeding(0)
        bit_generator = legacy
    else:
        raise TypeError(
            "copy_generator copies a generator with a numpy.random.SeedSequence, a key-seeded "
            "Philox, or a legacy-seeded MT19937; got a "
            f"{type(source).__name__} with seed source {type(sequence).__name__}."
        )
    bit_generator.state = source.state
    return np.random.Generator(bit_generator)


def random_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator | int | None,
    region_criterion: RegionCriterion | None = None,
    max_iterations: int = 1000,
    max_proposals: int | None = None,
    backend_options: RandomBackendOptions | Mapping[str, object] | None = None,
    adaptive_batch_size: bool = False,
) -> FloatArray:
    """Draw uniform samples in a box and keep those that the region criterion accepts.

    Each batch draws at most ``min(n_sample, max_proposals - proposed)`` candidates, where
    ``proposed`` counts the candidates of the earlier batches; without ``adaptive_batch_size`` it
    draws exactly that many. The work is therefore at most
    ``min(max_iterations * n_sample, max_proposals)`` candidates, and as many region-criterion
    rows.

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension.
    n_sample : int
        Number of accepted rows to return, at least 0.
    rng : numpy.random.Generator or int or None
        Source of the random numbers (see the module docstring).
    region_criterion : callable or None, default=None
        Region criterion (see the module docstring). None accepts every in-box candidate.
    max_iterations : int, default=1000
        Largest number of candidate batches, at least 1.
    max_proposals : int or None, default=None
        Largest total number of candidates, rejected ones included, at least 0. It bounds the
        region-criterion work exactly, while ``max_iterations`` bounds it only in multiples of
        ``n_sample``. None sets no limit.
    backend_options : RandomBackendOptions or mapping or None, default=None
        Draw precision. A mapping accepts the key ``dtype``, with letter case, ``_``, and ``-``
        ignored. None uses ``RandomBackendOptions()``.
    adaptive_batch_size : bool, default=False
        False draws ``n_sample`` candidates per batch, within ``max_proposals``. True keeps that
        size for the first batch and sizes a later batch to fill the remaining need at the
        acceptance fraction observed so far, at most ``n_sample`` (see
        :func:`_adaptive_batch_rows`). At high acceptance, fewer unused candidates reach an
        expensive ``region_criterion``. For a criterion that labels each row on its own, the
        returned rows are the same as with False: both take the first ``n_sample`` accepted rows
        of one draw sequence. Tradeoff: a passed Generator ends in another state, more batches can
        be needed, so ``max_iterations`` can stop a request that False fills, and a criterion
        whose labels depend on the other rows of its call can accept other rows.

    Returns
    -------
    numpy.ndarray
        Accepted points of shape ``(n_sample, design_box.dimension)``, in draw order.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, ``n_sample``, ``max_iterations``, or
        ``max_proposals`` is not an integer, ``backend_options`` has an unsupported type, or
        ``adaptive_batch_size`` is not Boolean.
    ValueError
        If the box has no dimension, ``n_sample`` or ``max_proposals`` is negative,
        ``max_iterations`` is below one, or a backend option is unknown or invalid. Also if the
        criterion does not return one Boolean per in-box candidate.
    RuntimeError
        If the batches end before ``n_sample`` rows are accepted (message ``maximum iterations
        reached``), or the proposal limit does (message ``proposal limit reached``).
    """

    _validate_box_dimension(design_box)
    n_sample = validate_integer(n_sample, "n_sample", minimum=0)
    max_iterations = validate_integer(max_iterations, "max_iterations", minimum=1)
    proposal_limit = (
        None
        if max_proposals is None
        else validate_integer(max_proposals, "max_proposals", minimum=0)
    )
    backend = _random_backend_options(backend_options)
    if not isinstance(adaptive_batch_size, (bool, np.bool_)):
        raise TypeError("adaptive_batch_size must be bool")
    generator = np.random.default_rng(rng)
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    generated = 0
    proposed = 0
    for iteration in range(max_iterations):
        if generated == n_sample:
            return result
        batch_size = _proposal_batch_size(n_sample, proposal_limit, proposed, generated)
        if adaptive_batch_size and iteration:
            batch_size = min(
                batch_size,
                _adaptive_batch_rows(n_sample - generated, n_sample, proposed, generated),
            )
        proposed += batch_size
        normalized = generator.random(
            (batch_size, design_box.dimension),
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
    rng: np.random.Generator | int | None,
    region_criterion: RegionCriterion | None = None,
    max_iterations: int = 1000,
    max_proposals: int | None = None,
    scramble: bool | None = None,
    strength: int | None = None,
    optimization: str | None = None,
    criterion: str | None = None,
    iterations: int | None = None,
    backend_options: LatinHypercubeBackendOptions | Mapping[str, object] | None = None,
) -> FloatArray:
    """Draw Latin-hypercube batches in a box and keep the rows that the region criterion accepts.

    Each batch is its own Latin hypercube of ``min(n_sample, max_proposals - proposed)`` rows,
    where ``proposed`` counts the rows of the earlier batches. A smaller last batch therefore has
    wider strata. Fixed coordinates (equal bounds) stay at their bound; only the free coordinates
    get strata.

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension.
    n_sample : int
        Number of accepted rows to return, at least 0.
    rng : numpy.random.Generator or int or None
        Source of the random numbers (see the module docstring). Each SciPy sampler spawns a
        child generator from it, so two calls with one Generator give different designs.
        Restoring only ``rng.bit_generator.state`` does not replay a design. To replay one, pass
        the same integer seed or a :func:`copy_generator` copy made before the call.
    region_criterion : callable or None, default=None
        Region criterion (see the module docstring). None accepts every in-box row.
    max_iterations : int, default=1000
        Largest number of Latin-hypercube batches, at least 1.
    max_proposals : int or None, default=None
        Largest total number of rows, rejected ones included, at least 0. It bounds the
        region-criterion work exactly. None sets no limit.
    scramble, strength, optimization, criterion, iterations : optional, default=None
        Options of :class:`LatinHypercubeBackendOptions`. None keeps the value of
        ``backend_options``.
    backend_options : LatinHypercubeBackendOptions or mapping or None, default=None
        Base options. A mapping uses the field names, with letter case, ``_``, and ``-``
        ignored. None uses ``LatinHypercubeBackendOptions()``.

    Returns
    -------
    numpy.ndarray
        Accepted points of shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, ``n_sample``, ``max_iterations``, or
        ``max_proposals`` is not an integer, or a Latin-hypercube option has an unsupported type.
    ValueError
        If the box has no dimension, ``n_sample`` or ``max_proposals`` is negative,
        ``max_iterations`` is below one, or a Latin-hypercube option is unknown or invalid. Also
        if the criterion does not return one Boolean per in-box row, or SciPy rejects the row
        count of a strength-two batch.
    RuntimeError
        If the batches end before ``n_sample`` rows are accepted (message ``maximum iterations
        reached``), or the proposal limit does (message ``proposal limit reached``).
    """

    _validate_box_dimension(design_box)
    n_sample = validate_integer(n_sample, "n_sample", minimum=0)
    max_iterations = validate_integer(max_iterations, "max_iterations", minimum=1)
    proposal_limit = (
        None
        if max_proposals is None
        else validate_integer(max_proposals, "max_proposals", minimum=0)
    )
    backend = _latin_hypercube_backend_options(backend_options)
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
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    if n_sample == 0:
        return result
    generator = np.random.default_rng(rng)
    generated = 0
    proposed = 0
    free = design_box.upper > design_box.lower
    for _ in range(max_iterations):
        batch_size = _proposal_batch_size(n_sample, proposal_limit, proposed, generated)
        proposed += batch_size
        candidates = np.tile(design_box.lower, (batch_size, 1))
        if np.any(free):
            normalized = _best_latin_hypercube(
                int(np.count_nonzero(free)), batch_size, generator, resolved
            )
            unit = np.zeros((batch_size, design_box.dimension))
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
    """Draw ``options.iterations`` Latin designs and return the best under ``options.criterion``.

    Parameters
    ----------
    dimension : int
        Number of free coordinates.
    number_samples : int
        Rows of each design.
    rng : numpy.random.Generator
        Parent generator. Each SciPy sampler spawns its own child generator from it.
    options : LatinHypercubeBackendOptions
        Validated options.

    Returns
    -------
    numpy.ndarray
        Unit-coordinate design of shape ``(number_samples, dimension)``. Ties keep the first
        design.
    """
    # Import SciPy's quasi-Monte Carlo (QMC) module here, at first use, not at module level.
    # Importing it loads all of scipy.stats, which costs much more than this module itself.
    # Only this sampler needs it, and every import of designoptpy.sso reaches this module
    # through copy_generator.
    from scipy.stats import qmc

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
        if options.iterations == 1:
            # A ranking needs two candidates; the only candidate is kept without a score.
            return candidate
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
    """Return the quality of a unit-coordinate design; larger is better.

    Parameters
    ----------
    samples : numpy.ndarray
        Unit-coordinate design, one point per row.
    criterion : {"none", "maximin", "correlation"} or None
        Validated ranking criterion.

    Returns
    -------
    float
        The smallest pairwise Euclidean distance for ``"maximin"``, or the negative largest
        absolute correlation between columns for ``"correlation"``. Zero without a criterion, or
        when the design has too few rows or columns for the criterion.
    """

    if criterion == "maximin" and samples.shape[0] > 1:
        # SciPy loads at the first maximin score, so importing this module stays light:
        # every import of designoptpy.sso reaches it.
        from scipy.spatial.distance import pdist

        return float(np.min(pdist(samples)))
    if criterion == "correlation" and samples.shape[0] > 1 and samples.shape[1] > 1:
        correlation = np.atleast_2d(
            np.asarray(np.corrcoef(samples, rowvar=False), dtype=np.float64)
        )
        off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]
        return -float(np.max(np.abs(off_diagonal)))
    return 0.0


# Every binary fraction with at most 53 bits is exactly representable in float64.
_SEQUENCE_BITS = 53
_SEQUENCE_SIZE = 1 << _SEQUENCE_BITS


def _sequence_inputs(
    design_box: Box,
    n_sample: int,
    start_index: int,
    scramble: bool,
    rng: np.random.Generator | int | None,
) -> tuple[int, int, np.random.Generator | None]:
    """Validate the index range and return the row count, start and optional scrambler."""
    _validate_box_dimension(design_box)
    count = validate_integer(n_sample, "n_sample", minimum=0)
    start = validate_integer(start_index, "start_index", minimum=0)
    if start + count > _SEQUENCE_SIZE:
        raise ValueError("start_index + n_sample must be at most 2**53")
    if not isinstance(scramble, (bool, np.bool_)):
        raise TypeError("scramble must be bool")
    if rng is not None and not isinstance(rng, np.random.Generator):
        rng = validate_integer(rng, "rng", minimum=0)
    return count, start, np.random.default_rng(rng) if scramble else None


def halton_sample(
    design_box: Box,
    n_sample: int,
    *,
    start_index: int = 0,
    scramble: bool = False,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Map consecutive Halton points into a box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    In a coordinate with prime base ``b``, each block of ``b**k`` consecutive rows
    visits every interval of width ``b**(-k)`` once in exact unit coordinates.
    Rounding can move a point onto an interval boundary.

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension. Only free coordinates receive bases.
    n_sample : int
        Number of rows, at least zero. ``start_index + n_sample`` must not exceed ``2**53``.
    start_index : int, default=0
        First row index, at least zero. Row zero is the lower bound before scrambling.
    scramble : bool, default=False
        Apply random digit permutations as described in the module docstring.
    rng : numpy.random.Generator or int or None, default=None
        Generator, nonnegative seed, or None for fresh entropy. Only scrambling draws
        numbers. To extend a scrambled sequence, repeat the seed and advance ``start_index``.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_sample, design_box.dimension)`` in sequence order.

    Raises
    ------
    TypeError
        An input has the wrong type.
    ValueError
        The box has no dimension, the index range is invalid, or the seed is negative.
    """
    count, start, generator = _sequence_inputs(design_box, n_sample, start_index, scramble, rng)
    unit = np.zeros((count, design_box.dimension))
    if count == 0:
        return unit
    indices = np.arange(start, start + count, dtype=np.int64)
    primes: list[int] = []
    base = 2
    for coordinate in np.flatnonzero(design_box.upper > design_box.lower):
        # A composite number has a prime divisor no larger than its square root.
        while True:
            possible_divisors = bisect_right(primes, math.isqrt(base))
            if all(base % prime for prime in primes[:possible_divisors]):
                break
            base += 1
        primes.append(base)

        remaining = indices
        denominator = 1
        # A permutation can map zero to a nonzero digit. Include the trailing zeros
        # down to float64 precision, independent of the requested block.
        resolution = _SEQUENCE_SIZE if generator is not None else start + count
        while denominator < resolution:
            remaining, digit = np.divmod(remaining, base)
            if generator is not None:
                digit = generator.permutation(base)[digit]
            denominator *= base
            unit[:, coordinate] += digit / float(denominator)
        base += 1
    # In nonbinary bases a rounded sum can reach one.
    np.minimum(unit, np.nextafter(1.0, 0.0), out=unit)
    return design_box.interpolate(unit)


def _sobol_directions(dimension: int, bits: int) -> IntArray:
    """Build the binary directions as integers scaled by 2**53, one column per coordinate."""
    directions = np.empty((bits, dimension), dtype=np.int64)
    directions[:, 0] = [1 << (_SEQUENCE_BITS - k) for k in range(1, bits + 1)]
    table = Path(__file__).with_name("_sobol") / "new-joe-kuo-6.21201"
    with table.open(encoding="ascii") as rows:
        next(rows)  # d, s, a, m_i
        for column in range(1, dimension):
            _, degree, coefficients, *initial = map(int, next(rows).split())
            # The table supplies the first numerators. The primitive polynomial
            # selects which earlier directions enter each subsequent exclusive OR.
            values = [m << (_SEQUENCE_BITS - k) for k, m in enumerate(initial, start=1)]
            for k in range(degree, bits):
                oldest = values[k - degree]
                value = oldest ^ (oldest >> degree)
                for lag in range(1, degree):
                    if coefficients & (1 << (degree - lag - 1)):
                        value ^= values[k - lag]
                values.append(value)
            directions[:, column] = values[:bits]
    return directions


def sobol_sample(
    design_box: Box,
    n_sample: int,
    *,
    start_index: int = 0,
    scramble: bool = False,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Map consecutive Sobol points in Gray code order into a box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    For balanced coverage, take ``2**k`` rows starting at a multiple of ``2**k``.
    Each free coordinate then visits every unit interval of width ``2**(-k)`` once.
    The bundled Joe-Kuo table uses the D(6) criterion (Joe and Kuo, 2008).

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension and at most 21201 free coordinates.
    n_sample : int
        Number of rows, at least zero. ``start_index + n_sample`` must not exceed ``2**53``.
    start_index : int, default=0
        First row index, at least zero. Row zero is the lower bound before scrambling.
    scramble : bool, default=False
        Apply linear matrix scrambling and a digital shift as described in the module docstring.
    rng : numpy.random.Generator or int or None, default=None
        Generator, nonnegative seed, or None for fresh entropy. Only scrambling draws
        numbers. To extend a scrambled sequence, repeat the seed and advance ``start_index``.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_sample, design_box.dimension)`` in sequence order.

    Raises
    ------
    TypeError
        An input has the wrong type.
    ValueError
        The box has no dimension or too many free coordinates, the index range is invalid,
        or the seed is negative.
    """
    count, start, generator = _sequence_inputs(design_box, n_sample, start_index, scramble, rng)
    free = design_box.upper > design_box.lower
    dimension = int(np.count_nonzero(free))
    if dimension > 21201:
        raise ValueError("Sobol sampling supports at most 21201 free coordinates")
    if count == 0 or dimension == 0:
        return np.tile(design_box.lower, (count, 1))

    bits = (start + count - 1).bit_length()
    directions = _sobol_directions(dimension, bits)
    first = np.zeros(dimension, dtype=np.int64)
    if generator is not None:
        first = generator.integers(_SEQUENCE_SIZE, size=dimension, dtype=np.int64)
        # Each column of a random unit lower triangular matrix keeps its own bit
        # and affects only less significant bits. Apply it to all directions at once.
        scrambled = np.zeros_like(directions)
        for k in range(bits):
            bit = 1 << (_SEQUENCE_BITS - 1 - k)
            column = bit | generator.integers(bit, size=dimension, dtype=np.int64)
            scrambled ^= np.where(directions & bit, column, 0)
        directions = scrambled

    gray = start ^ (start >> 1)
    for k in range(gray.bit_length()):
        if gray & (1 << k):
            first ^= directions[k]
    # The least significant set bit of i changes when advancing from i-1 to i.
    indices = np.arange(start + 1, start + count, dtype=np.int64)
    changed = np.frexp(indices & -indices)[1] - 1
    points = np.empty((count, dimension), dtype=np.int64)
    points[0] = first
    points[1:] = directions[changed]
    np.bitwise_xor.accumulate(points, axis=0, out=points)
    unit = np.zeros((count, design_box.dimension))
    unit[:, free] = points / _SEQUENCE_SIZE
    return design_box.interpolate(unit)


def full_factorial_sample(
    design_box: Box,
    n_sample: int,
    *,
    condensed: bool = False,
) -> FloatArray:
    """Return every combination of equally spaced coordinate levels in a box.

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension.
    n_sample : int
        Total number of rows, at least 1. It must equal ``n_levels ** dimension`` for an integer
        number of levels per coordinate.
    condensed : bool, default=False
        False includes both bounds when there is more than one level. True places the levels
        inside the bounds, at the fractions ``i / (n_levels + 1)`` for ``i = 1, ..., n_levels``.
        A single level lies at the box center in both cases.

    Returns
    -------
    numpy.ndarray
        Design of shape ``(n_sample, dimension)``. The first coordinate varies fastest: it goes
        through all its levels before the second coordinate advances by one level.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, ``n_sample`` is not an integer, or
        ``condensed`` is not Boolean.
    ValueError
        If the box has no dimension, or ``n_sample`` is below one or is not an exact
        ``dimension``-th power.

    Notes
    -----
    An integer binary search finds ``n_levels``, so a floating-point root cannot round to a wrong
    level count.
    """

    _validate_box_dimension(design_box)
    n_sample = validate_integer(n_sample, "n_sample", minimum=1)
    if not isinstance(condensed, bool):
        raise TypeError("condensed must be bool")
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
    """Options of :func:`point_hit_and_run_sample`.

    The module docstring explains the chain, its steps, burn-in, and thinning.

    Parameters
    ----------
    initial_point : array_like or None, default=None
        Preferred start, a finite vector of box width. None tries the box center. If the start
        is not accepted, the search goes on with random draws and line scans.
    initial_random_draws : int, default=100
        Uniform candidates tried as a start, at least 1.
    initial_line_scans : int, default=100
        Rays from random candidates, scanned for a start after the draws fail, at least 1.
    initial_line_scan_grid_points : int, default=100
        Equally spaced points per ray, from its start to the box face, at least 1. One point
        takes the middle of the ray.
    burn_in_steps : int, default=100
        Steps discarded before the first returned row, at least 0.
    thinning_steps : int, default=10
        Steps per returned row, at least 1.
    max_steps : int or None, default=None
        Largest number of chain steps, at least 0. A call with ``n_sample > 0`` raises
        ``ValueError`` before the chain starts if ``burn_in_steps + n_sample * thinning_steps``
        exceeds it. None sets no limit. The start search has its own limits above.
    thinning_criterion : {"last", "max-distance"}, default="max-distance"
        State returned from each group of steps. ``"last"`` returns the last state.
        ``"max-distance"`` returns the state farthest from the rows returned so far (see
        :func:`~designoptpy.core.regions.select_max_distance`); the first row is the last state.
    ball_walk_probability : float, default=0.2
        Probability of a ball-walk step instead of a hit-and-run step, in [0, 1].
    ball_walk_initial_radius_factor : float, default=0.1
        Initial ball-walk radius, as a fraction of each box side length.
    ball_walk_minimum_radius_factor : float, default=1e-6
        Smallest radius fraction. The radius factors must be positive, with
        ``minimum <= initial <= maximum``.
    ball_walk_maximum_radius_factor : float, default=0.5
        Largest radius fraction.
    ball_walk_update_frequency : int, default=10
        Ball-walk proposals between radius updates, at least 1. Each update uses the acceptance
        fraction ``r`` of the ball-walk proposals since the last update.
    ball_walk_minimum_acceptance_ratio : float, default=0.3
        If ``r`` is below this value, the radius is divided by the update factor.
    ball_walk_maximum_acceptance_ratio : float, default=0.7
        If ``r`` is above this value, the radius is multiplied by the update factor. Otherwise,
        the radius is multiplied by ``r / ball_walk_target_acceptance_ratio``. The radius is then
        clipped to the radius limits. Acceptance ratios lie in (0, 1], with minimum at most
        maximum.
    ball_walk_target_acceptance_ratio : float, default=0.5
        Target acceptance fraction, in (0, 1].
    ball_walk_radius_update_factor : float, default=1.5
        Radius update factor, finite and above one.
    ball_walk_ensure_in_box : bool, default=False
        True shortens a ball-walk proposal that crosses the box boundary to end on the boundary.
        The region criterion can still reject the shortened proposal. False rejects such a
        proposal.
    line_search_iterations : int, default=20
        ``max_iterations`` of :func:`~designoptpy.core.regions.region_limit_line_search`, at
        least 1.
    line_search_first_search : {"bracketing", "linear", "none"}, default="bracketing"
        ``first_search`` of the line search.
    line_search_tolerance : float or None, default=None
        ``tolerance`` of the line search, positive and finite. None sets no tolerance.
    thinning_normalize_dimensions : bool, default=True
        ``normalize_dimensions`` of the ``"max-distance"`` thinning.
    thinning_distance_metric : str, default="euclidean"
        ``metric`` of the ``"max-distance"`` thinning, a nonempty SciPy distance name.
    thinning_distance_options : mapping or None, default=None
        ``distance_options`` of the ``"max-distance"`` thinning.

    Raises
    ------
    TypeError
        If a count or ``max_steps`` is not an integer, a real option is Boolean, a switch is
        not Boolean, ``thinning_criterion``, ``line_search_first_search``, or
        ``thinning_distance_metric`` is not a string, or ``thinning_distance_options`` is
        neither None nor a mapping.
    ValueError
        If a count is below 1 (``burn_in_steps``: below 0), ``max_steps`` is below 0, a
        probability, ratio, or radius factor is outside its domain, or a line-search or
        thinning option is not an accepted value.
    """

    initial_point: FloatArray | None = None
    initial_random_draws: int = 100
    initial_line_scans: int = 100
    initial_line_scan_grid_points: int = 100
    burn_in_steps: int = 100
    thinning_steps: int = 10
    max_steps: int | None = None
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
        """Validate the options and store them as snapshots.

        The checks that need the call, the width of ``initial_point`` and the step count against
        ``max_steps``, run in :func:`point_hit_and_run_sample`.
        """
        if self.initial_point is not None:
            object.__setattr__(
                self, "initial_point", as_vector(self.initial_point, name="initial_point")
            )
        for name, minimum in (
            ("initial_random_draws", 1),
            ("initial_line_scans", 1),
            ("initial_line_scan_grid_points", 1),
            ("burn_in_steps", 0),
            ("thinning_steps", 1),
            ("ball_walk_update_frequency", 1),
            ("line_search_iterations", 1),
        ):
            object.__setattr__(
                self, name, validate_integer(getattr(self, name), name, minimum=minimum)
            )
        if self.max_steps is not None:
            object.__setattr__(
                self, "max_steps", validate_integer(self.max_steps, "max_steps", minimum=0)
            )
        for name in (
            "ball_walk_probability",
            "ball_walk_initial_radius_factor",
            "ball_walk_minimum_radius_factor",
            "ball_walk_maximum_radius_factor",
            "ball_walk_minimum_acceptance_ratio",
            "ball_walk_maximum_acceptance_ratio",
            "ball_walk_target_acceptance_ratio",
            "ball_walk_radius_update_factor",
            "line_search_tolerance",
        ):
            if isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be a real number, not bool")
        object.__setattr__(
            self,
            "thinning_criterion",
            parse_choice(
                self.thinning_criterion, ("last", "max-distance"), name="thinning_criterion"
            ),
        )
        object.__setattr__(
            self,
            "line_search_first_search",
            parse_choice(
                self.line_search_first_search,
                ("bracketing", "linear", "none"),
                name="line_search_first_search",
            ),
        )
        if self.line_search_tolerance is not None and (
            not np.isfinite(self.line_search_tolerance) or self.line_search_tolerance <= 0.0
        ):
            raise ValueError("line_search_tolerance must be positive and finite")
        if not isinstance(self.thinning_normalize_dimensions, bool):
            raise TypeError("thinning_normalize_dimensions must be bool")
        if not isinstance(self.thinning_distance_metric, str):
            raise TypeError("thinning_distance_metric must be a string")
        if not self.thinning_distance_metric:
            raise ValueError("thinning_distance_metric must be nonempty")
        if self.thinning_distance_options is not None and not isinstance(
            self.thinning_distance_options, Mapping
        ):
            raise TypeError("thinning_distance_options must be a mapping or None")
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
            raise TypeError("ball_walk_ensure_in_box must be bool")
        ImmutableArrayRecord.__post_init__(self)


def point_hit_and_run_sample(
    design_box: Box,
    n_sample: int,
    *,
    rng: np.random.Generator | int | None,
    region_criterion: RegionCriterion | None = None,
    options: HitAndRunOptions | None = None,
) -> FloatArray:
    """Sample a region in a box with a hybrid hit-and-run and adaptive ball-walk chain.

    The module docstring explains the chain. The returned rows are not independent and not
    guaranteed uniform draws from the region.

    Parameters
    ----------
    design_box : Box
        Finite bounds with at least one dimension.
    n_sample : int
        Number of rows to return, at least 0.
    rng : numpy.random.Generator or int or None
        Source of the random numbers (see the module docstring).
    region_criterion : callable or None, default=None
        Region criterion (see the module docstring). None accepts every in-box point.
    options : HitAndRunOptions or None, default=None
        Chain options. None uses ``HitAndRunOptions()``.

    Returns
    -------
    numpy.ndarray
        Accepted points of shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, ``n_sample`` is not an integer, or ``options``
        is not a :class:`HitAndRunOptions`.
    ValueError
        If the box has no dimension, ``n_sample`` is negative, or ``initial_point`` has another
        width. Also if the criterion does not return one Boolean per in-box row. Also if
        ``burn_in_steps + n_sample * thinning_steps`` exceeds ``options.max_steps``; this check
        runs before any criterion call.
    RuntimeError
        If the start search finds no accepted point. This does not prove that the region is
        empty.
    """

    _validate_box_dimension(design_box)
    n_sample = validate_integer(n_sample, "n_sample", minimum=0)
    if options is not None and not isinstance(options, HitAndRunOptions):
        raise TypeError("options must be HitAndRunOptions or None")
    config = options if options is not None else HitAndRunOptions()
    if config.initial_point is not None and config.initial_point.size != design_box.dimension:
        raise ValueError("initial_point width must match the design box")
    chain_steps = config.burn_in_steps + n_sample * config.thinning_steps
    if n_sample > 0 and config.max_steps is not None and chain_steps > config.max_steps:
        raise ValueError(
            f"step limit exceeded: burn-in and thinning need {chain_steps} chain steps, "
            f"more than max_steps={config.max_steps}"
        )
    if n_sample == 0:
        return np.empty((0, design_box.dimension), dtype=np.float64)
    generator = np.random.default_rng(rng)
    original_box = design_box
    original_criterion = region_criterion
    free = design_box.upper > design_box.lower
    design_box = Box(np.zeros(design_box.dimension), free.astype(np.float64))
    if config.initial_point is not None:
        unit_initial = original_box.unit_coordinates(config.initial_point[None, :])[0]
        config = replace(config, initial_point=unit_initial)
    if original_criterion is not None:

        def unit_criterion(points: FloatArray) -> object:
            """Map unit-coordinate rows to the box, then apply the original region criterion."""
            return original_criterion(original_box.interpolate(points))

        region_criterion = unit_criterion
    current = _initial_point(design_box, region_criterion, generator, config)
    free = design_box.lengths > 0.0
    if not np.any(free):
        return original_box.interpolate(np.tile(current, (n_sample, 1)))
    radius = config.ball_walk_initial_radius_factor * design_box.lengths
    minimum_radius = config.ball_walk_minimum_radius_factor * design_box.lengths
    maximum_radius = config.ball_walk_maximum_radius_factor * design_box.lengths
    proposal_count = 0
    accepted_count = 0
    result = np.empty((n_sample, design_box.dimension), dtype=np.float64)
    # The returned rows in physical coordinates. Each row is mapped once, when it is accepted,
    # so the thinning reference does not map all earlier rows again for every new sample.
    physical_result = np.empty_like(result)

    for sample_index in range(n_sample + 1):
        burn_in = sample_index == 0
        step_count = config.burn_in_steps if burn_in else config.thinning_steps
        thinning = np.empty((step_count, design_box.dimension), dtype=np.float64)
        for step_index in range(step_count):
            if generator.random() < config.ball_walk_probability:
                proposal_count += 1
                direction = np.zeros(design_box.dimension)
                direction[free] = _unit_directions(generator, 1, int(np.count_nonzero(free)))[0]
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
                direction[free] = _unit_directions(generator, 1, int(np.count_nonzero(free)))[0]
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
                fraction = generator.random()
                proposal = (1.0 - fraction) * lower + fraction * upper
                if _is_feasible(proposal[None, :], design_box, region_criterion)[0]:
                    current = proposal
            if not burn_in:
                thinning[step_index] = current
        if not burn_in:
            if config.thinning_criterion == "max-distance" and sample_index > 1:
                selected = select_max_distance(
                    physical_result[: sample_index - 1],
                    original_box.interpolate(thinning),
                    1,
                    normalize_dimensions=config.thinning_normalize_dimensions,
                    metric=config.thinning_distance_metric,
                    distance_options=config.thinning_distance_options,
                )
                result[sample_index - 1] = thinning[selected[0]]
            else:
                result[sample_index - 1] = current
            # Box.interpolate maps each row on its own, so this row equals the row of a later
            # mapping of the whole result.
            physical_result[sample_index - 1] = original_box.interpolate(
                result[sample_index - 1 : sample_index]
            )[0]
    return physical_result


def _initial_point(
    box: Box,
    criterion: RegionCriterion | None,
    rng: np.random.Generator,
    options: HitAndRunOptions,
) -> FloatArray:
    """Find an accepted start: the preferred point, then random draws, then line scans.

    Parameters
    ----------
    box : Box
        Validated box.
    criterion : callable or None
        Region criterion.
    rng : numpy.random.Generator
        Generator of the random draws, scan starts, and scan directions.
    options : HitAndRunOptions
        Preferred start and limits of the search.

    Returns
    -------
    numpy.ndarray
        Accepted point with ``box.dimension`` entries.

    Raises
    ------
    ValueError
        If the preferred point has another width or the criterion result is invalid.
    RuntimeError
        If every attempt fails.

    Notes
    -----
    Scan rays move only the free coordinates, as the chain does. A ray component along a fixed
    coordinate would leave the box at once and give a zero ray length. A box without free
    coordinates holds one point, which the random draws have already tested.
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
    free = box.upper > box.lower
    if not np.any(free):
        raise RuntimeError("no feasible initial point could be found")
    start_indices = rng.integers(0, candidates.shape[0], size=options.initial_line_scans)
    starts = candidates[start_indices]
    directions = np.zeros((options.initial_line_scans, box.dimension), dtype=np.float64)
    directions[:, free] = _unit_directions(
        rng, options.initial_line_scans, int(np.count_nonzero(free))
    )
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
    """Draw ``count`` uniform unit directions of ``dimension`` coordinates.

    Parameters
    ----------
    rng : numpy.random.Generator
        Generator of the standard-normal draws.
    count : int
        Number of directions, at least 0.
    dimension : int
        Number of coordinates, at least 1.

    Returns
    -------
    numpy.ndarray
        Unit vectors of shape ``(count, dimension)``.

    Notes
    -----
    Independent standard-normal coordinates have a rotation-invariant joint distribution, so
    their normalized vectors are uniform on the unit sphere. A zero vector has no direction and is
    drawn again.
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
    """Return True for each candidate that lies in the box and that the criterion accepts.

    Parameters
    ----------
    candidates : numpy.ndarray
        Finite rows with ``box.dimension`` columns.
    box : Box
        Bounds, included in the box.
    criterion : callable or None
        Region criterion. It receives only the in-box rows; it is not called if there are none.

    Returns
    -------
    numpy.ndarray
        One Boolean per candidate. Out-of-box rows are False.

    Raises
    ------
    ValueError
        If the criterion does not return one Boolean per in-box row.
    """
    inside = box.contains(candidates)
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


def _adaptive_batch_rows(need: int, full: int, tested: int, accepted: int) -> int:
    """Return the size of a later rejection batch for ``adaptive_batch_size``.

    Parameters
    ----------
    need : int
        Accepted rows still missing, at least 1.
    full : int
        Size of the first batch, at least 1. No batch is larger.
    tested : int
        Candidates tested so far for the same request.
    accepted : int
        Candidates among ``tested`` that were accepted and used.

    Returns
    -------
    int
        ``ceil(need * tested / accepted)``, the candidates that fill the need at the observed
        acceptance fraction, clipped to ``[1, full]``. ``full`` if no candidate was accepted yet.

    Notes
    -----
    The expected number of accepted rows of such a batch equals the need. The batch therefore
    fills the need in about half of the cases, and few rows after the last needed row are tested.
    Integer arithmetic avoids rounding of the fraction.
    """
    if accepted == 0:
        return full
    return max(1, min(full, -(-need * tested // accepted)))


def _proposal_batch_size(
    n_sample: int,
    proposal_limit: int | None,
    proposed: int,
    generated: int,
) -> int:
    """Return the size of the next rejection batch within the proposal limit.

    Parameters
    ----------
    n_sample : int
        Requested number of accepted rows.
    proposal_limit : int or None
        Largest total of proposed rows, or None for no limit.
    proposed : int
        Rows proposed by the earlier batches.
    generated : int
        Rows accepted so far, for the error message.

    Returns
    -------
    int
        ``min(n_sample, proposal_limit - proposed)``, or ``n_sample`` without a limit.

    Raises
    ------
    RuntimeError
        If the proposal limit is spent before the sample is complete.
    """
    if proposal_limit is None:
        return n_sample
    batch_size = min(n_sample, proposal_limit - proposed)
    if batch_size <= 0:
        raise RuntimeError(
            f"proposal limit reached; generated {generated} of {n_sample} samples after "
            f"{proposed} proposals"
        )
    return batch_size


def _validate_box_dimension(design_box: Box) -> None:
    """Require a :class:`Box` with at least one dimension (``TypeError``, ``ValueError``)."""

    if not isinstance(design_box, Box):
        raise TypeError("design_box must be a Box")
    if design_box.dimension == 0:
        raise ValueError("design_box must contain at least one design variable")


def _random_backend_options(
    value: RandomBackendOptions | Mapping[str, object] | None,
) -> RandomBackendOptions:
    """Return validated :class:`RandomBackendOptions` from a record, a mapping, or None.

    Parameters
    ----------
    value : RandomBackendOptions or mapping or None
        Options. A mapping accepts only the key ``dtype``, with letter case, ``_``, and ``-``
        ignored. None gives the defaults.

    Returns
    -------
    RandomBackendOptions
        The supplied record, or a new validated record.

    Raises
    ------
    TypeError
        If ``value`` has another type, or NumPy does not understand the ``dtype`` value.
    ValueError
        If a mapping has an unknown key, or ``dtype`` is not ``float32`` or ``float64``.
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
    unknown = sorted(set(normalized) - {"dtype"})
    if unknown:
        raise ValueError(f"unsupported random backend options: {unknown}")
    return RandomBackendOptions(dtype=cast(DTypeLike, normalized.get("dtype", np.float64)))


def _latin_hypercube_backend_options(
    value: LatinHypercubeBackendOptions | Mapping[str, object] | None,
) -> LatinHypercubeBackendOptions:
    """Return validated :class:`LatinHypercubeBackendOptions` from a record, a mapping, or None.

    Parameters
    ----------
    value : LatinHypercubeBackendOptions or mapping or None
        Options. A mapping uses the field names of :class:`LatinHypercubeBackendOptions`, with
        letter case, ``_``, and ``-`` ignored. None gives the defaults.

    Returns
    -------
    LatinHypercubeBackendOptions
        The supplied record, or a new validated record.

    Raises
    ------
    TypeError
        If ``value`` has another type, or a field has an unsupported type.
    ValueError
        If a mapping has an unknown key or a field value is invalid.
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
    names = {"scramble", "strength", "optimization", "criterion", "iterations"}
    unknown = sorted(set(normalized) - names)
    if unknown:
        raise ValueError(f"unsupported Latin-hypercube backend options: {unknown}")
    return LatinHypercubeBackendOptions(**normalized)  # type: ignore[arg-type]


__all__: list[str] = [
    "HitAndRunOptions",
    "LatinHypercubeBackendOptions",
    "RandomBackendOptions",
    "copy_generator",
    "full_factorial_sample",
    "halton_sample",
    "latin_hypercube_sample",
    "point_hit_and_run_sample",
    "random_sample",
    "sobol_sample",
]
