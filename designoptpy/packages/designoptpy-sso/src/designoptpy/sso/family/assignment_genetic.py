# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search bounded integer product-family assignments with a genetic algorithm (GA).

A GA keeps a population of candidate solutions and improves it over generations. Here each
candidate is a chromosome: one integer assignment vector, with one gene (entry) per assignment
variable and an inclusive integer interval per gene. The objective gives each chromosome a
scalar cost; lower is better. Each generation applies four operators:

- Elitism copies the lowest-cost chromosomes unchanged into the next generation.
- Tournament selection draws a few chromosomes at random, with replacement, and returns the
  lowest-cost one as a parent. It favors low cost without a full ranking of the population.
- Uniform crossover takes each gene of a child from one of two parents with equal probability.
  The second child takes the other parent's gene.
- Mutation replaces a gene by a uniform random integer from its interval.

The first population is uniform at random, except that its first two chromosomes are the lower
and the upper bounds. The search stops after a fixed number of generations, or earlier when the
best cost stalls.

The GA uses only cost comparisons, so it accepts any objective, including one that solves a
continuous subproblem for each assignment. Many label vectors describe the same grouping. The
objective of the family workflow relabels each vector canonically and caches its subproblem, so
equivalent chromosomes cost one subproblem. The GA is a stochastic heuristic: it does not prove
a global optimum.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_integer_array


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentMetaheuristicResult(ImmutableArrayRecord):
    """Integer assignment values selected by an :class:`AssignmentMetaheuristic`.

    The record checks only the integer form. The caller owns the label bounds, the decoding of
    the labels, and the feasibility of the assignment.

    Attributes
    ----------
    assignment_values : IntArray
        Selected integer values, one per assignment variable. The record stores a read-only
        int64 copy.
    output : object | None, default=None
        Raw output of the search, for example an :class:`AssignmentGeneticOutput`. The record
        keeps this object without a copy.

    Raises
    ------
    ValueError
        The values are not a one-dimensional vector of finite, real, non-Boolean exact integers
        in the int64 range.
    """

    assignment_values: IntArray
    output: object | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Validate the values and store a read-only int64 copy."""
        raw = np.asarray(self.assignment_values)
        if raw.ndim != 1:
            raise ValueError("assignment_values must be one-dimensional")
        if raw.dtype.kind not in "iuf" or raw.dtype.kind == "b":
            raise ValueError("assignment_values must contain real non-Boolean integers")
        if (
            not np.all(np.isfinite(raw))
            or np.any(raw != np.floor(raw))
            or np.any(raw < -(2**63))
            or np.any(raw >= 2**63)
        ):
            raise ValueError("assignment_values must contain finite int64 integers")
        values = np.array(raw, dtype=np.int64, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "assignment_values", values)
        ImmutableArrayRecord.__post_init__(self)


class AssignmentMetaheuristic(Protocol):
    """Interface of an integer search over assignments, such as a genetic algorithm.

    Implement it with a function or a callable object to replace
    :func:`genetic_assignment_metaheuristic` in the family workflow.
    """

    def __call__(
        self,
        objective: Callable[[IntArray], float],
        lower_bounds: IntArray,
        upper_bounds: IntArray,
    ) -> AssignmentMetaheuristicResult:
        """Minimize ``objective`` over integer vectors inside the bounds.

        Parameters
        ----------
        objective : Callable[[IntArray], float]
            Scalar cost of one integer assignment vector; lower is better.
        lower_bounds, upper_bounds : IntArray
            Ordered integer vectors with one inclusive interval per assignment variable.

        Returns
        -------
        AssignmentMetaheuristicResult
            Proposed integer values and optional raw output. The values need not be canonical
            labels: the family workflow relabels them and verifies the continuous design.
        """


@dataclass(frozen=True, slots=True)
class AssignmentGeneticOptions:
    """Options of :func:`genetic_assignment_metaheuristic`.

    The module docstring defines the genetic operators that these options control.

    Attributes
    ----------
    population_size : int, default=10
        Number of chromosomes in each generation, at least 2.
    generations : int, default=100
        Largest number of generations, at least 1.
    crossover_fraction : float, default=0.8
        Probability, in [0, 1], that a pair of selected parents is recombined by uniform
        crossover. Otherwise the two children are copies of the parents. Mutation applies to
        the children in both cases.
    mutation_probability : float | None, default=None
        Probability, in [0, 1], that mutation replaces each gene of a child. The new value can
        equal the old one. ``None`` selects ``1 / number_of_genes``.
    elite_count : int, default=1
        Number of lowest-cost chromosomes copied unchanged to the next generation, at least 0
        and below ``population_size``.
    tournament_size : int, default=2
        Number of chromosomes drawn for each selection tournament, at least 2 and at most
        ``population_size``. A larger tournament gives stronger selection and less diversity.
    stall_generations : int | None, default=None
        Number of consecutive generations, at least 1, whose best cost improves the best cost
        so far by at most ``function_tolerance``. The search then stops with
        ``"stall-generations"``. ``None`` disables this rule.
    function_tolerance : float, default=0.0
        Finite, nonnegative improvement threshold of the stall rule.
    reuse_elite_costs : bool, default=True
        Whether an elite keeps its cost in the next generation instead of a new objective call.
        An elite is an unchanged copy, so a deterministic objective returns the same cost:
        costs, history, selection, and the random stream stay the same, and ``evaluations``
        falls by ``elite_count`` per generation. Set False for an objective that can change
        between calls.

    Raises
    ------
    TypeError
        ``reuse_elite_costs`` is not a Boolean.
    ValueError
        Another field is outside its domain, or an integer field is not an integer.
    """

    population_size: int = 10
    generations: int = 100
    crossover_fraction: float = 0.8
    mutation_probability: float | None = None
    elite_count: int = 1
    tournament_size: int = 2
    stall_generations: int | None = None
    function_tolerance: float = 0.0
    reuse_elite_costs: bool = True

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        for name, value, minimum in (
            ("population_size", self.population_size, 2),
            ("generations", self.generations, 1),
            ("tournament_size", self.tournament_size, 2),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
        if not 0.0 <= self.crossover_fraction <= 1.0:
            raise ValueError("crossover_fraction must lie in [0, 1]")
        if self.mutation_probability is not None and not (0.0 <= self.mutation_probability <= 1.0):
            raise ValueError("mutation_probability must lie in [0, 1] or be None")
        if (
            isinstance(self.elite_count, bool)
            or not isinstance(self.elite_count, int)
            or self.elite_count < 0
            or self.elite_count >= self.population_size
        ):
            raise ValueError("elite_count must be a nonnegative integer below population_size")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must not exceed population_size")
        if self.stall_generations is not None and (
            isinstance(self.stall_generations, bool)
            or not isinstance(self.stall_generations, int)
            or self.stall_generations <= 0
        ):
            raise ValueError("stall_generations must be a positive integer or None")
        if not isinstance(self.reuse_elite_costs, bool):
            raise TypeError("reuse_elite_costs must be a boolean")
        if not np.isfinite(self.function_tolerance) or self.function_tolerance < 0.0:
            raise ValueError("function_tolerance must be finite and nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentGeneticOutput(ImmutableArrayRecord):
    """Trace and stop reason of :func:`genetic_assignment_metaheuristic`.

    Attributes
    ----------
    generations : int
        Number of completed generations.
    evaluations : int
        Number of objective calls. An elite whose cost is reused (``reuse_elite_costs``) costs
        no call.
    best_cost : float
        Lowest cost of all evaluated chromosomes.
    best_cost_history : FloatArray, shape (generations + 1,)
        Lowest cost found so far. Entry 0 covers the first population; entry ``g`` covers it
        and the completed generations through ``g``. With ``elite_count=0``, a later population
        can lose its best chromosome while this history keeps its cost.
    final_population : IntArray, shape (n_chromosomes, number_of_genes)
        Last population, one chromosome per row: ``population_size`` rows, or one row for
        ``"fixed-assignment"``.
    final_costs : FloatArray, shape (n_chromosomes,)
        Cost of each chromosome in ``final_population``.
    termination_reason : str
        Why the search stopped:

        - ``"maximum-generations"``: it completed ``AssignmentGeneticOptions.generations``.
        - ``"stall-generations"``: the stall rule of ``stall_generations`` stopped it.
        - ``"fixed-assignment"``: the bounds have no gene, so the only chromosome is the empty
          vector. It is evaluated once, ``generations`` is 0, and the population has one row.
    """

    generations: int
    evaluations: int
    best_cost: float
    best_cost_history: FloatArray
    final_population: IntArray
    final_costs: FloatArray
    termination_reason: str


def genetic_assignment_metaheuristic(
    objective: Callable[[IntArray], float],
    lower_bounds: IntArray,
    upper_bounds: IntArray,
    *,
    options: AssignmentGeneticOptions | None = None,
    rng: np.random.Generator | int | None = None,
) -> AssignmentMetaheuristicResult:
    """Minimize a bounded integer assignment objective with an elitist genetic algorithm (GA).

    The module docstring describes the algorithm. This function is the default
    :class:`AssignmentMetaheuristic` of
    :func:`~designoptpy.sso.family.optimize_component_product_family_metaheuristic`.

    Parameters
    ----------
    objective : Callable[[IntArray], float]
        Cost of one chromosome; lower is better. It receives a copy of the chromosome. Any
        float except NaN is accepted.
    lower_bounds, upper_bounds : IntArray
        One-dimensional integer vectors of equal length with ``lower_bounds <= upper_bounds``:
        the inclusive interval of each gene. Zero length gives the ``"fixed-assignment"`` case.
    options : AssignmentGeneticOptions | None, default=None
        GA options; ``None`` selects the defaults of :class:`AssignmentGeneticOptions`.
    rng : numpy.random.Generator | int | None, default=None
        Random source. A generator is used and advanced. An integer seeds a new generator
        through ``numpy.random.default_rng``. ``None`` creates an unseeded generator.

    Returns
    -------
    AssignmentMetaheuristicResult
        The lowest-cost chromosome of all evaluated ones (the first one found on a tie), with an
        :class:`AssignmentGeneticOutput` in ``output``.

    Raises
    ------
    ValueError
        The bounds are not integer vectors of equal length in order, or the objective returns
        NaN.
    """

    settings = options or AssignmentGeneticOptions()
    lower = as_integer_array(lower_bounds, name="lower_bounds", ndim=1)
    upper = as_integer_array(upper_bounds, name="upper_bounds", ndim=1)
    if lower.ndim != 1 or upper.shape != lower.shape or np.any(lower > upper):
        raise ValueError("assignment bounds must be equally sized ordered vectors")
    generator = np.random.default_rng(rng)
    evaluations = 0

    def evaluate(population: IntArray) -> FloatArray:
        """Return one cost per row and count the calls; reject NaN, which breaks tournaments."""
        nonlocal evaluations
        costs = np.empty(population.shape[0], dtype=np.float64)
        for row, candidate in enumerate(population):
            value = float(objective(candidate.copy()))
            if np.isnan(value):
                raise ValueError("assignment objective must not return NaN")
            costs[row] = value
        evaluations += population.shape[0]
        return costs

    if lower.size == 0:
        population = np.empty((1, 0), dtype=np.int64)
        costs = evaluate(population)
        output = AssignmentGeneticOutput(
            generations=0,
            evaluations=evaluations,
            best_cost=float(costs[0]),
            best_cost_history=costs.copy(),
            final_population=population.copy(),
            final_costs=costs.copy(),
            termination_reason="fixed-assignment",
        )
        return AssignmentMetaheuristicResult(population[0], output)

    population = generator.integers(
        lower,
        upper,
        size=(settings.population_size, lower.size),
        dtype=np.int64,
        endpoint=True,
    )
    population[0] = lower
    if settings.population_size > 1:
        population[1] = upper
    costs = evaluate(population)
    best_index = int(np.argmin(costs))
    best_values = population[best_index].copy()
    best_cost = float(costs[best_index])
    history = [best_cost]
    stall_count = 0
    completed_generations = 0
    termination_reason = "maximum-generations"
    mutation_probability = (
        1.0 / lower.size if settings.mutation_probability is None else settings.mutation_probability
    )

    def tournament() -> IntArray:
        """Return the lowest-cost chromosome of a draw with replacement from the population."""
        competitors = generator.integers(
            0,
            settings.population_size,
            size=settings.tournament_size,
        )
        winner = int(competitors[int(np.argmin(costs[competitors]))])
        return np.asarray(population[winner], dtype=np.int64)

    for generation in range(1, settings.generations + 1):
        order = np.argsort(costs, kind="stable")
        next_population = np.empty_like(population)
        # Elitism: the best chromosomes move on unchanged, and with reuse their costs too.
        elite_costs = costs[order[: settings.elite_count]]
        if settings.elite_count:
            next_population[: settings.elite_count] = population[order[: settings.elite_count]]
        row = settings.elite_count
        while row < settings.population_size:
            first = tournament()
            second = tournament()
            if generator.random() < settings.crossover_fraction:
                mask = generator.random(lower.size) < 0.5
                children = (np.where(mask, first, second), np.where(mask, second, first))
            else:
                children = (first.copy(), second.copy())
            for child in children:
                if row >= settings.population_size:
                    break
                candidate = np.asarray(child, dtype=np.int64).copy()
                mutation_mask = generator.random(lower.size) < mutation_probability
                if np.any(mutation_mask):
                    candidate[mutation_mask] = generator.integers(
                        lower[mutation_mask],
                        upper[mutation_mask],
                        dtype=np.int64,
                        endpoint=True,
                    )
                next_population[row] = candidate
                row += 1
        population = next_population
        if settings.reuse_elite_costs:
            costs = np.concatenate((elite_costs, evaluate(population[settings.elite_count :])))
        else:
            costs = evaluate(population)
        generation_best_index = int(np.argmin(costs))
        generation_best_cost = float(costs[generation_best_index])
        improvement = best_cost - generation_best_cost
        if generation_best_cost < best_cost:
            best_cost = generation_best_cost
            best_values = population[generation_best_index].copy()
        if improvement > settings.function_tolerance:
            stall_count = 0
        else:
            stall_count += 1
        history.append(best_cost)
        completed_generations = generation
        if settings.stall_generations is not None and stall_count >= settings.stall_generations:
            termination_reason = "stall-generations"
            break

    output = AssignmentGeneticOutput(
        generations=completed_generations,
        evaluations=evaluations,
        best_cost=best_cost,
        best_cost_history=np.asarray(history, dtype=np.float64),
        final_population=population.copy(),
        final_costs=costs.copy(),
        termination_reason=termination_reason,
    )
    return AssignmentMetaheuristicResult(best_values, output)
