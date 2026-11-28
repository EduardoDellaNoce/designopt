# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Generate design samples within a box using an explicit random generator.

Methods include uniform, Latin-hypercube, full-factorial, and hybrid hit-and-run sampling. A
region predicate can restrict samples. Here, feasible means inside the box and accepted by
the region predicate. Sampling evaluates no performance or physical feasibility requirements.
Iteration budgets bound candidate work; the
optional proposal limit and chain-step budget state hard work limits. Each
sampling method uses its own geometric construction or random rule for moving from the current
point to the next point.

Each random sampler requires the keyword ``rng``: a NumPy ``Generator``, an integer seed, or
None. ``numpy.random.default_rng`` converts the value into the generator of the call. A
Generator is used directly, an integer seed creates a new seeded generator, and None draws fresh
operating-system entropy. No sampler uses NumPy's global generator.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
from numpy.random.bit_generator import ISeedSequence
from numpy.typing import DTypeLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.regions import region_limit_line_search, select_max_distance
from designoptpy.core.validation import validate_integer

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

    Raises
    ------
    TypeError
        If NumPy does not understand ``dtype`` as a data type.
    ValueError
        If ``dtype`` is a data type other than ``float32`` or ``float64``.

    Notes
    -----
    NumPy supports single- and double-precision draws. Selecting single precision changes both
    the generated values and generator advancement before box scaling.
    """

    dtype: DTypeLike = np.float64

    def __post_init__(self) -> None:
        """Normalize the floating-point data type used for random draws.

        No input arguments. The method reads ``dtype`` supplied to this option record.

        Returns
        -------
        None
            The method stores a NumPy dtype for ``float32`` or ``float64``. Unknown dtype
            specifications raise ``TypeError``. Other recognized dtypes raise ``ValueError``.

        Notes
        -----
        Draw precision affects rounding and the number of random-generator values consumed.
        This method validates the choice without drawing values or advancing a generator.
        """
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
        Quality criterion. Maximin maximizes the smallest pairwise distance. Correlation
        minimizes the largest absolute correlation between coordinate columns.
    iterations : int, default=1
        Number of independently randomized Latin designs considered per batch.

    Raises
    ------
    TypeError
        If ``scramble`` is not Boolean or ``iterations`` is not an integer.
    ValueError
        If ``strength``, ``optimization``, or ``criterion`` is not an accepted value, or
        ``iterations`` is below one.

    Notes
    -----
    ``maximin`` and ``correlation`` select SciPy's ``random-cd`` optimization. This
    optimization reduces uneven coverage through randomized coordinate descent, and candidates
    are then ranked by the requested quality. ``none`` disables post-optimization. Random-CD
    preserves one point per stratum in each coordinate. Lloyd improves spacing but can lose
    the Latin stratum property; rejection also removes that guarantee. Defaults use one
    scrambled design without optimization.
    """

    scramble: bool = True
    strength: Literal[1, 2] = 1
    optimization: Literal["random-cd", "lloyd"] | None = None
    criterion: Literal["none", "maximin", "correlation"] | None = None
    iterations: int = 1

    def __post_init__(self) -> None:
        """Validate SciPy and quality-criterion Latin-hypercube controls.

        No input arguments. The method reads ``scramble``, ``strength``, ``optimization``,
        ``criterion``, and ``iterations`` from this option record.

        Returns
        -------
        None
            The method keeps accepted controls and stores ``iterations`` as a positive built-in
            integer. Invalid types or values raise the errors in
            :class:`LatinHypercubeBackendOptions`.

        Notes
        -----
        Strength is one or two. Optimization is absent, ``random-cd``, or ``lloyd``.
        Criterion is absent, ``none``, ``maximin``, or ``correlation``. The method stores the
        canonical name of each choice (choice-name rule, :mod:`designoptpy.core.choices`).
        Sample-count restrictions and the quality tradeoffs apply when sampling, not during
        this validation.
        """
        if not isinstance(self.scramble, bool):
            raise TypeError("scramble must be bool")
        if self.strength not in {1, 2} or isinstance(self.strength, bool):
            raise ValueError("strength must be 1 or 2")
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
        """Return the SciPy optimization selected through either supported option form.

        No input arguments.

        Returns
        -------
        {"random-cd", "lloyd"} or None
            Explicit ``optimization`` when supplied, because it takes precedence. Otherwise
            ``"random-cd"`` for the criteria ``"maximin"`` and ``"correlation"``, and ``None``
            for ``"none"`` or an absent criterion.
        """

        if self.optimization is not None:
            return self.optimization
        return "random-cd" if self.criterion in {"maximin", "correlation"} else None


def copy_generator(generator: np.random.Generator) -> np.random.Generator:
    """Return an independent full copy of a NumPy random generator.

    The copy draws the same numbers as ``generator`` would draw from its current state, also
    in samplers that spawn child generators. Draws from the copy do not advance
    ``generator``, and draws from ``generator`` do not advance the copy. A generator without
    a seed sequence gives a copy without a seed sequence, so a spawning sampler fails for the
    copy as it fails for ``generator``.

    Parameters
    ----------
    generator : numpy.random.Generator
        Generator to copy. It is not changed.

    Returns
    -------
    numpy.random.Generator
        New generator of the same bit-generator type with an equal bit state. Its seed
        sequence is an equal, separate ``SeedSequence``, or None when ``generator`` has none.

    Raises
    ------
    TypeError
        ``generator`` is not a ``numpy.random.Generator``, or its seed source is not one of
        the three forms listed in the Notes.

    Notes
    -----
    A generator has two parts of state. The bit state, ``generator.bit_generator.state``,
    determines every direct draw. The seed sequence is the NumPy object that derives
    independent child streams from one seed. Spawning a child increments its spawn count and
    does not change the bit state. SciPy quasi-Monte Carlo (QMC) samplers, such as the
    Latin-hypercube sampler, spawn a child and draw from it. A full replay therefore needs
    both parts. The function builds a new bit generator with an equal seed source and then
    sets the copied bit state. It accepts the three seed sources that NumPy creates:

    - A ``SeedSequence``. ``default_rng`` and every bit-generator constructor that takes a
      seed create one. The function copies its entropy, spawn key, pool size, and spawn
      count into a new ``SeedSequence``. It also copies the entropy object itself, because a
      list or array entropy is mutable. A shared entropy would let a change to the copy alter
      the child streams of ``generator``.
    - No seed sequence, for a Philox generator built with an explicit key, such as
      ``Generator(Philox(key=42))``. The new Philox gets a placeholder key, which the copied
      bit state replaces.
    - No seed sequence, for an MT19937 generator from legacy seeding, such as the bit
      generator of ``RandomState(7)``. The new MT19937 gets NumPy's legacy seeding with a
      placeholder seed, which the copied bit state replaces.

    A generator without a seed sequence cannot spawn children, so SciPy QMC samplers fail
    for it. Its copy keeps that limit. A copy with a new seed sequence from fresh entropy
    would spawn unrelated child streams, so two copies of one generator would give different
    Latin-hypercube designs. Another seed source, such as a user-defined ``ISeedSequence``,
    raises ``TypeError``, because the function cannot copy it in full.

    ``copy.deepcopy(generator)`` keeps the seed sequence, or its absence, only with NumPy 2.0
    and later. NumPy 1.26 gives the copy a new seed sequence from fresh entropy, so a spawning
    sampler then draws different values. This function gives the same full copy with both
    versions.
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
    """Draw uniform samples from a box and optionally reject samples outside the requested region.

    Each candidate uses independent unit coordinates mapped into the box. The function rejects
    rows where the supplied region function returns false. Drawing candidates and retaining
    accepted rows is rejection sampling. The iteration limit bounds the candidate batches, and
    the optional proposal limit bounds the candidate rows exactly.

    Parameters
    ----------
    design_box : Box
        Nonempty finite bounds to sample.
    n_sample : int
        Nonnegative number of accepted rows to return.
    rng : numpy.random.Generator, int, or None
        Random number generator (RNG) source for every draw, converted by
        ``numpy.random.default_rng``. A Generator is used directly, and its stored state
        advances as draws occur; a repeated initial state reproduces the same draws. An
        integer seed creates a new generator, so equal seeds give equal samples. None creates
        a generator from fresh operating-system entropy.
    region_criterion : callable, optional
        Function called once for all candidate rows, returning one Boolean per candidate,
        optionally as the first element of a tuple.
    max_iterations : int, default=1000
        Maximum number of candidate batches.
    max_proposals : int or None, default=None
        Nonnegative hard total of proposed candidate rows, including rejected rows of every
        batch. ``None`` sets no proposal limit.
    backend_options : RandomBackendOptions or mapping, optional
        Draw precision. A mapping accepts the NumPy data type key ``dtype``.
    adaptive_batch_size : bool, default=False
        If false, every batch holds ``n_sample`` candidates, within ``max_proposals``. If
        true, the first batch keeps that size, and a later batch holds the candidates expected
        to fill the remaining need at the acceptance fraction observed so far, at most
        ``n_sample`` (see :func:`_adaptive_batch_rows`). At high acceptance this evaluates
        fewer candidates that are not used, which matters for an expensive
        ``region_criterion``. The returned rows equal those of the default for a criterion
        that labels each row on its own: the draws form one sequence in both cases, and both
        return its first ``n_sample`` accepted rows. Tradeoff: fewer candidates are drawn, so
        a passed Generator ends in another state and its later draws change. More batches can
        be needed, so ``max_iterations`` can stop a request that the default fills. A
        criterion whose labels depend on the other rows of its call can accept other rows.
        ``sample_individual_feasible`` and ``sample_all_feasible`` of ``designoptpy.sso`` use
        the same option name and rule.

    Returns
    -------
    numpy.ndarray
        Accepted points with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, or ``n_sample``, ``max_iterations``, or
        ``max_proposals`` is not an integer. Also if ``backend_options`` has an unsupported
        type, or ``adaptive_batch_size`` is not a Boolean.
    ValueError
        If the box has no dimension, or ``n_sample`` or ``max_proposals`` is negative. Also if
        ``max_iterations`` is below one or a backend option is unknown or invalid. Also if the
        criterion does not return one Boolean per in-box candidate.
    RuntimeError
        If rejection sampling cannot collect the requested count within the maximum number
        of candidate batches (message ``maximum iterations reached``). Also if it cannot do so
        within the proposal limit (message ``proposal limit reached``).

    Notes
    -----
    Accepted rows keep their draw order. Each batch draws ``min(n_sample, max_proposals -
    proposed)`` candidates, where ``proposed`` counts the rows of the earlier batches. The
    work bound is therefore ``min(max_iterations * n_sample, max_proposals)`` candidate rows,
    and so also region-criterion evaluations. ``max_proposals`` states this bound exactly,
    which matters for an expensive criterion; ``max_iterations`` bounds it only in multiples
    of ``n_sample``. When the region covers a fraction ``p`` of the box, one batch accepts
    about ``p`` times its row count on average. ``adaptive_batch_size`` can only make a later
    batch smaller, so the same work bound holds.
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
    rng : numpy.random.Generator, int, or None
        Random number generator (RNG) source, converted by ``numpy.random.default_rng``. Each
        SciPy Latin-hypercube sampler spawns an independent child generator from it; see the
        Notes for replay. An integer seed creates a new generator, so equal seeds give equal
        designs. None creates a generator from fresh operating-system entropy.
    region_criterion : callable, optional
        Function called once for all candidate rows, returning one Boolean per candidate,
        optionally as the first element of a tuple.
    max_iterations : int, default=1000
        Maximum number of Latin-hypercube batches.
    max_proposals : int or None, default=None
        Nonnegative hard total of proposed candidate rows, including rejected rows of every
        batch. ``None`` sets no proposal limit. When the remaining budget is smaller than
        ``n_sample``, the last batch is a smaller Latin hypercube with one row per remaining
        proposal.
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
        controls.

    Returns
    -------
    numpy.ndarray
        Accepted points with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, or ``n_sample``, ``max_iterations``, or
        ``max_proposals`` is not an integer. Also if a Latin-hypercube option has an
        unsupported type.
    ValueError
        If the box has no dimension, or ``n_sample`` or ``max_proposals`` is negative. Also if
        ``max_iterations`` is below one or a Latin-hypercube option is unknown or invalid.
        Also if the criterion does not return one Boolean per in-box candidate. SciPy also
        raises it when a strength-two design does not accept the row count of a batch.
    RuntimeError
        If the requested feasible count is not reached within ``max_iterations`` batches
        (message ``maximum iterations reached``), or within the proposal limit (message
        ``proposal limit reached``).

    Notes
    -----
    Fixed dimensions, with equal bounds, stay at their bound. Only free dimensions receive
    Latin strata.

    Each batch draws ``min(n_sample, max_proposals - proposed)`` rows, where ``proposed``
    counts the rows of the earlier batches. ``max_proposals`` therefore bounds the
    region-criterion evaluations exactly. Each batch is its own Latin hypercube, so the strata
    of a smaller last batch are wider than those of a full batch.

    SciPy does not draw Latin-hypercube values from ``rng`` itself. Each sampler spawns a
    child generator from the seed sequence of ``rng`` and draws from that child. A seed
    sequence is the NumPy object that derives independent streams from one seed; spawning
    increments its count of derived streams. The spawn therefore changes the generator's seed
    sequence but not ``rng.bit_generator.state``. Two consecutive calls give different
    designs, because each spawn derives a new stream. Restoring only
    ``rng.bit_generator.state`` does not replay a design: the spawn count stays advanced. To
    replay a design, pass a full copy of the generator made before the call with
    :func:`copy_generator`, or pass the same integer seed again.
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
    """Generate independent Latin designs and keep the best under the configured criterion.

    Parameters
    ----------
    dimension : int
        Number of free coordinate columns.
    number_samples : int
        Candidate rows in each design.
    rng : numpy.random.Generator
        Parent generator. Each SciPy sampler spawns its own child generator from it, as
        described in :func:`latin_hypercube_sample`.
    options : LatinHypercubeBackendOptions
        Validated generation controls, ranking criterion, and candidate count.

    Returns
    -------
    numpy.ndarray
        Unit-coordinate design with shape ``(number_samples, dimension)``. The function keeps
        the first design when qualities tie or no ranking criterion is active.

    Notes
    -----
    Candidate ranking maximizes the selected quality measure. More candidates can improve
    that measure at the cost of more generation work; they do not guarantee a global optimum.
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
        column correlation. The score is zero when no meaningful comparison is available.

    Notes
    -----
    Maximin uses the smallest pairwise distance, favoring separated samples. Correlation negates
    the largest absolute coordinate-column correlation, favoring weaker correlation. If the
    criterion has no meaningful comparison, the score is zero.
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


def full_factorial_sample(
    design_box: Box,
    n_sample: int,
    *,
    condensed: bool = False,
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

    Returns
    -------
    numpy.ndarray
        Full-factorial design with ``n_sample`` rows.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box` or ``n_sample`` is not an integer.
    ValueError
        If the box has no dimension, ``condensed`` is not Boolean, or ``n_sample`` is below
        one or is not an exact ``dimension``-th power.

    Notes
    -----
    The first design variable changes fastest. It cycles through all its levels before the
    second design variable advances by one level. An integer binary search finds the level
    count ``n_levels`` with ``n_levels**dimension == n_sample``, so no floating-point root can
    round to a wrong level count. A single level lies at the box center.
    """

    _validate_box_dimension(design_box)
    n_sample = validate_integer(n_sample, "n_sample", minimum=1)
    if not isinstance(condensed, bool):
        raise ValueError("condensed must be boolean")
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
    max_steps : int or None, default=None
        Nonnegative hard budget of chain transitions. A call with ``n_sample > 0`` raises
        ``ValueError`` before the chain starts when
        ``burn_in_steps + n_sample * thinning_steps`` exceeds it. ``None`` sets no budget.
        Initialization has its own finite attempt controls above.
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

    Raises
    ------
    ValueError
        If a count is not a positive integer (``burn_in_steps`` may be zero). Also if
        ``max_steps`` is neither a nonnegative integer nor None. Also if a probability or
        acceptance ratio lies outside its interval. Also if the radius factors are not
        positive with ``minimum <= initial <= maximum``, or the radius update factor does not
        exceed one. Also if a switch is not Boolean, or a search or thinning control is
        invalid.
    TypeError
        If ``thinning_criterion`` or ``line_search_first_search`` is not a string.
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
        """Validate hybrid-chain initialization, transition, and search controls.

        No input arguments. The method reads the fields documented by
        :class:`HitAndRunOptions`.

        Returns
        -------
        None
            The method stores a finite initial-point vector when supplied and snapshots
            supported settings. Invalid counts, intervals, modes, switches, or option mappings
            raise ``ValueError``. Box-dependent width and transition-budget checks occur when
            sampling.

        Notes
        -----
        Counts are positive integers except nonnegative ``burn_in_steps`` and optional
        ``max_steps``. The ball-walk probability lies in ``[0, 1]``. Acceptance ratios lie in
        ``(0, 1]``, with minimum no greater than maximum. Positive radius factors satisfy
        ``minimum <= initial <= maximum``. The radius update factor exceeds one. These
        controls bound or adapt work without guaranteeing independent or uniform samples.
        """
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
        if self.max_steps is not None and (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, (int, np.integer))
            or self.max_steps < 0
        ):
            raise ValueError("max_steps must be a nonnegative integer or None")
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
    rng: np.random.Generator | int | None,
    region_criterion: RegionCriterion | None = None,
    options: HitAndRunOptions | None = None,
) -> FloatArray:
    """Sample a box region with a hybrid hit-and-run and adaptive ball-walk chain.

    Here, feasible means inside the box and accepted by the region criterion. This sampler
    evaluates no performance or physical feasibility requirements.

    The sampler alternates bounded directional moves with local shell proposals.
    Acceptance-rate feedback adjusts the ball radius within the configured bounds.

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
    rng : numpy.random.Generator, int, or None
        Random number generator (RNG) source, converted by ``numpy.random.default_rng``. A
        Generator is used directly, and its stored state advances with each draw. An integer
        seed creates a new generator, so equal seeds give equal chains. None creates a
        generator from fresh operating-system entropy. NumPy's global generator is never used.
    region_criterion : callable, optional
        Additional function returning one Boolean feasibility result per row inside the box.
    options : HitAndRunOptions, optional
        Initialization, transition, adaptation, and thinning controls.

    Returns
    -------
    numpy.ndarray
        Feasible samples with shape ``(n_sample, design_box.dimension)``.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`, ``n_sample`` is not an integer, or
        ``options`` is not a :class:`HitAndRunOptions`.
    ValueError
        If the box has no dimension, ``n_sample`` is negative, or ``initial_point`` has another
        width. Also if the criterion does not return one Boolean per in-box row. Also if
        ``burn_in_steps + n_sample * thinning_steps`` exceeds ``options.max_steps``. The
        budget check runs before the chain starts, so no criterion call is spent.
    RuntimeError
        If no feasible initial point can be found.

    Notes
    -----
    Hit-and-run chooses a random line through the current point and moves within its feasible
    interval. The chain maps free coordinates to the interval [0, 1] before proposing moves.
    Free coordinates have nonzero box width; fixed coordinates remain unchanged. For a local
    ball-walk move, it draws a uniform unit direction ``u`` over the free coordinates, then
    proposes ``current + radius * u`` with elementwise multiplication. The radius vector scales
    each coordinate direction. In physical coordinates, box lengths also scale the move.
    Proposals lie on this scaled sphere's surface, called a shell; the method does not draw a
    random interior radius. Normalizing independent Gaussian coordinates gives uniform
    directions because their joint distribution is rotation-invariant. With
    ``ball_walk_ensure_in_box=True``, ray truncation shortens moves that cross the box
    boundary. The region criterion can still reject the shortened proposal.

    The chain mixes these moves and adapts the ball radius to observed acceptance. Burn-in means
    discarded initial moves. Under ``"max-distance"`` thinning, one intermediate state is
    selected to improve separation from previously returned rows.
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
            """Map unit coordinates to physical coordinates, then evaluate the region predicate.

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
    """Find a feasible initial point from the preferred point, random draws, then line scans.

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
    Scan rays move only free coordinates, which have nonzero box width, as chain transitions
    do. A ray component along a fixed coordinate would leave the box at once and give a zero
    ray length. A box without free coordinates holds one point, which the random candidates
    have already tested.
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
    :meth:`Box.contains` gives the inclusive membership without the violation scores of
    :meth:`Box.classify`, which this test does not use.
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
    """Return the need-sized rows of a later rejection batch for ``adaptive_batch_size``.

    Parameters
    ----------
    need : int
        Positive number of accepted rows still missing.
    full : int
        Positive size of the first batch, the largest batch of the rule.
    tested : int
        Candidates that this sampler tested so far for the same request.
    accepted : int
        Candidates among ``tested`` that were accepted and used.

    Returns
    -------
    int
        ``ceil(need * tested / accepted)``, the candidates that fill the need at the observed
        acceptance fraction, clipped to ``[1, full]``. ``full`` when no candidate was accepted
        yet, so a sampler without acceptance evidence keeps its first batch size.

    Notes
    -----
    The expected acceptance of a batch of this size equals the need. A batch therefore fills
    the need in about half of the cases, and the rows after the last needed accepted row stay
    few. A low acceptance fraction gives the full batch, so the rule never makes a batch larger
    than the first one. The integer form avoids rounding of the fraction. The rejection
    samplers of ``designoptpy.sso.regions`` apply the same rule.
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
    """Return the row count of the next rejection batch within the proposal limit.

    Parameters
    ----------
    n_sample : int
        Requested number of accepted rows.
    proposal_limit : int or None
        Hard total of proposed rows, or None for no limit.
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
        If the proposal limit is spent before the sample is full.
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
    """Require a :class:`Box` with at least one design dimension.

    Parameters
    ----------
    design_box : Box
        Candidate sampling box.

    Returns
    -------
    None
        Return when the box has at least one coordinate. No box value is changed.

    Raises
    ------
    TypeError
        If ``design_box`` is not a :class:`Box`.
    ValueError
        If the box has no dimension, so a sample would have no coordinates.
    """

    if not isinstance(design_box, Box):
        raise TypeError("design_box must be a Box")
    if design_box.dimension == 0:
        raise ValueError("design_box must contain at least one design variable")


def _random_backend_options(
    value: RandomBackendOptions | Mapping[str, object] | None,
) -> RandomBackendOptions:
    """Validate typed or mapping options for uniform random draws.

    Parameters
    ----------
    value : RandomBackendOptions, mapping, or None
        Option record, mapping, or None for the defaults. Mapping keys ignore letter case,
        underscores, and hyphens. The only key is ``dtype``, the NumPy element data type of
        the draws.

    Returns
    -------
    RandomBackendOptions
        The supplied record, or a new validated record.

    Raises
    ------
    TypeError
        If ``value`` has another type, or NumPy does not understand the ``dtype`` value.
    ValueError
        If a mapping has an unknown key or a ``dtype`` other than ``float32`` or ``float64``.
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
    """Validate typed or mapping Latin-hypercube controls.

    Parameters
    ----------
    value : LatinHypercubeBackendOptions, mapping, or None
        Option record, mapping, or None for the defaults. Mapping keys ignore letter case,
        underscores, and hyphens. The keys are the field names of
        :class:`LatinHypercubeBackendOptions`. The record matches a text ``criterion`` under
        the choice-name rule of :mod:`designoptpy.core.choices`.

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
    "latin_hypercube_sample",
    "point_hit_and_run_sample",
    "random_sample",
]
