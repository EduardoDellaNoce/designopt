# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Propose new designs with the two line-search samplers, alone and inside top-down learning.

Problem. The response ``y = x_1^2 + x_2`` is defined on the design space ``[-1, 1]^2``. The
requirement is ``0.2 <= y <= 0.8`` (lower limit 0.2, upper limit 0.8). The lesson draws 12
training designs uniformly in the design space and fits a full quadratic polynomial surrogate
(degree 2 in two variables: the terms ``1, x_1, x_2, x_1^2, x_1 x_2, x_2^2``).

Analytic reference. The quadratic basis contains ``x_1^2`` and ``x_2``, and the training data
are exact, so the fitted surrogate reproduces ``y`` to rounding error. The predicted boundary
therefore equals the true boundary: the two curves ``x_2 = 0.2 - x_1^2`` and
``x_2 = 0.8 - x_1^2`` inside the box. In general a surrogate boundary differs from the true
boundary, and the samplers follow the surrogate.

The lesson makes three calls:

1. :func:`designoptpy.surrogate.sample_limit_line_search` proposes one design on the predicted
   boundary, where the predicted response reaches 0.2 or 0.8.
2. :func:`designoptpy.surrogate.sample_exploration_line_search` proposes one design inside the
   predicted region ``[0.2, 0.8]``, far from the training designs. Its record states whether the
   design is in the requested region and whether the sampler used a fallback.
3. :func:`designoptpy.surrogate.train_top_down_mapping` runs top-down active learning on the
   same response with the limit line-search sampler in place of the default limit sampler:
   12 initial evaluations and 3 rounds. Top-down active learning fits a surrogate, proposes new
   designs near the requirement limits, evaluates them, and refits.

Theory. A line search moves along one direction from a start design and brackets the point
where the predicted response crosses a limit. Each pair of a start and a direction is a ray.

- The limit sampler starts at training designs that meet the requirement (at all training
  designs when none does), searches random directions in both senses, and keeps the endpoints.
  A normalized-margin cutoff keeps the endpoints near a limit. The maximin rule, the largest
  distance to the nearest training design, then picks one. Its proposals lie on the predicted
  boundary, where a new evaluation best tests the classification of the surrogate.
- The exploration sampler places its proposal at a random point of the chord between the two
  crossings of a ray, so the proposal lies inside the predicted region. If no chord point is in
  the region, it returns the point closest to the region and reports a fallback.
- Both samplers use only the surrogate. Their proposals are as accurate as the current fit.
  Each ray costs one bracketed line search, so the work grows with the ray count.

Standalone calls and trainer calls differ in one rule. The two direct calls keep the standalone
default: repeated designs are allowed, and the samplers receive no evaluation ledger (the list of
known designs). Inside the trainer each sampler call receives the evaluation ledger with repeated
evaluations disallowed, so it excludes the known designs.

Evaluation count. With the default cadence, the rounds 1 and 2 are combined-limit rounds: one
proposal for the whole interval. Round 3 is an individual-limit round: one proposal for the
upper limit, then one for the lower limit. With novel proposals the run evaluates
``12 + 1 + 1 + 2 = 16`` designs. A round whose proposals are all known evaluates fewer.

A call of :func:`run`, and also direct execution, prints the problem, the two direct proposals
with their predicted and true responses, the selected designs of each top-down round, and the
evaluation count. It records this console output in a new
``RESULTS/surrogate_line_search_samplers/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The lesson draws no
figure. A learner can draw the progress of the returned training record with
:func:`designoptpy.surrogate.plotting.plot_top_down_iteration_progress`.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import (
    CandidateSelection,
    PolynomialSurrogate,
    TopDownActiveLearningResult,
    sample_exploration_line_search,
    sample_limit_line_search,
    train_top_down_mapping,
)

LOWER_LIMIT: Final = 0.2
"""Lower limit of the requirement ``0.2 <= y <= 0.8``."""

UPPER_LIMIT: Final = 0.8
"""Upper limit of the requirement ``0.2 <= y <= 0.8``."""

_NUMBER_TRAINING_DESIGNS: Final = 12
_ITERATIONS: Final = 3


def response(designs: FloatArray) -> FloatArray:
    """Return the response ``y = x_1^2 + x_2`` of each design.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 2)
        Designs, one per row, normally in ``[-1, 1]^2``.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        One response per design, as a column.
    """
    return (designs[:, 0] ** 2 + designs[:, 1])[:, None]


def _design_text(design: FloatArray) -> str:
    """Return one design as ``[x1, x2]`` with three decimals.

    Parameters
    ----------
    design : ndarray of shape (2,)
        One design.

    Returns
    -------
    str
        For example ``"[-0.123, 0.785]"``.
    """
    return "[" + ", ".join(f"{value:.3f}" for value in design) + "]"


@dataclass(frozen=True, slots=True, eq=False)
class LineSearchSamplersResult(ImmutableArrayRecord):
    """Store the surrogate, the two direct proposals, and the top-down training run.

    Attributes
    ----------
    model : PolynomialSurrogate
        The quadratic surrogate fitted to the 12 initial training designs. Kept as the fitted
        object, not copied.
    limit_proposal : CandidateSelection
        Result of the direct limit line-search call. ``designs`` has shape ``(0, 2)`` or
        ``(1, 2)``.
    exploration_proposal : CandidateSelection
        Result of the direct exploration line-search call. ``designs`` has shape ``(0, 2)`` or
        ``(1, 2)``; ``is_in_requested_region`` labels the proposal, and
        ``used_region_fallback`` is True when no chord point lay in the predicted region.
    training : TopDownActiveLearningResult
        The top-down run with the limit line-search sampler. ``iterations`` holds one record
        per round, ``evaluated_rows`` counts the evaluated designs (initial designs included),
        and ``completed_rounds`` counts the rounds that evaluated a design.
    """

    model: PolynomialSurrogate = field(metadata={"immutable": "opaque"})
    limit_proposal: CandidateSelection
    exploration_proposal: CandidateSelection
    training: TopDownActiveLearningResult


def run(
    *,
    ray_count: int = 200,
    rng: np.random.Generator | int | None = 6,
    results_folder: str | Path | None = "RESULTS",
) -> LineSearchSamplersResult:
    """Fit the quadratic surrogate, call both line-search samplers, and train top-down with one.

    The function draws 12 training designs with ``generator.uniform(-1, 1, size=(12, 2))`` and
    fits :class:`designoptpy.surrogate.PolynomialSurrogate` of degree 2. It calls
    :func:`designoptpy.surrogate.sample_limit_line_search` and
    :func:`designoptpy.surrogate.sample_exploration_line_search` on measure 0 with the limits 0.2
    and 0.8. Then it runs :func:`designoptpy.surrogate.train_top_down_mapping` with the model
    type ``"point-prediction"``, a degree-2 polynomial model factory, 12 initial evaluations,
    3 rounds, and the limit line-search sampler. Every sampler call, also inside the trainer,
    uses ``ray_count`` rays. The trainer continues the random stream of the direct calls.

    Parameters
    ----------
    ray_count : int, default=200
        Number of rays (start and direction pairs) of each sampler call, an integer of at
        least 1. More rays give more candidate points for the maximin choice; the work grows
        in proportion.
    rng : numpy.random.Generator, int, or None, default=6
        Source of the random generator of the training designs, the samplers, and the
        trainer, converted once by ``numpy.random.default_rng``. An integer seed gives a
        reproducible run, a Generator is used directly and advances, and None draws fresh
        operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_line_search_samplers/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    LineSearchSamplersResult
        The fitted surrogate, the two direct proposals, and the top-down training record.

    Raises
    ------
    TypeError
        If ``ray_count`` is not an integer, or if ``rng`` is not a Generator, an integer seed,
        or None. A Boolean is not an integer.
    ValueError
        If ``ray_count`` is less than 1, or if ``rng`` is a negative integer seed. The checks
        run before the run folder is created, so an invalid input writes no file.

    Notes
    -----
    The surrogate is exact for this response, so the predicted response of each proposal
    equals its true response to rounding error. A limit proposal lies within the normalized
    cutoff of a limit: at most ``0.1 * (0.8 - 0.2) = 0.06`` from 0.2 or 0.8 in response
    units. A direct call that finds no candidate returns an empty proposal, and the lesson
    prints ``no novel design``; with repeated designs allowed this does not occur.
    """
    ray_count = validate_integer(ray_count, "ray_count", minimum=1)
    generator = np.random.default_rng(rng)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_line_search_samplers", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        design_space = Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        training = generator.uniform(-1.0, 1.0, size=(_NUMBER_TRAINING_DESIGNS, 2))
        model = PolynomialSurrogate(degree=2).fit(training, response(training))
        print(
            f"Response y = x1^2 + x2 on [-1, 1]^2 with the requirement {LOWER_LIMIT} <= y <= "
            f"{UPPER_LIMIT}; a degree-2 polynomial surrogate fitted to "
            f"{_NUMBER_TRAINING_DESIGNS} uniform training designs; {ray_count} rays per "
            "sampler call.",
            flush=True,
        )

        # Direct calls on measure 0. They keep the standalone default: repeats allowed, no
        # evaluation ledger.
        limit = sample_limit_line_search(
            model, design_space, 0, LOWER_LIMIT, UPPER_LIMIT, ray_count, rng=generator
        )
        if limit.designs.shape[0] == 0:
            print("Limit line search proposes no novel design", flush=True)
        else:
            predicted = float(model.predict(limit.designs).mean[0, 0])
            true = float(response(limit.designs)[0, 0])
            print(
                f"Limit line search proposes {_design_text(limit.designs[0])}: "
                f"predicted y = {predicted:.4f}, true y = {true:.4f}",
                flush=True,
            )
        exploration = sample_exploration_line_search(
            model, design_space, 0, LOWER_LIMIT, UPPER_LIMIT, ray_count, rng=generator
        )
        if exploration.designs.shape[0] == 0 or exploration.is_in_requested_region is None:
            print("Exploration line search proposes no novel design", flush=True)
        else:
            predicted = float(model.predict(exploration.designs).mean[0, 0])
            true = float(response(exploration.designs)[0, 0])
            print(
                f"Exploration line search proposes {_design_text(exploration.designs[0])}: "
                f"predicted y = {predicted:.4f}, true y = {true:.4f}, in requested region: "
                f"{bool(exploration.is_in_requested_region[0])}, "
                f"fallback used: {exploration.used_region_fallback}",
                flush=True,
            )

        # Top-down learning with the limit line-search sampler in place of the default limit
        # sampler. Inside the trainer each sampler call receives the evaluation ledger and
        # excludes the known designs.
        training_run = train_top_down_mapping(
            response,
            design_space.lower,
            design_space.upper,
            LOWER_LIMIT,
            UPPER_LIMIT,
            model_type="point-prediction",
            model_factory=PolynomialSurrogate,
            model_options={"degree": 2},
            number_initial_evaluations=_NUMBER_TRAINING_DESIGNS,
            iterations=_ITERATIONS,
            sampling_limits_function=sample_limit_line_search,
            sampling_limits_options={"acquisition_parameters": ray_count},
            rng=generator,
        )
        for iteration in training_run.iterations:
            designs = iteration.selected_designs
            selected = (
                ", ".join(_design_text(design) for design in designs)
                if designs.shape[0]
                else "no novel design"
            )
            print(
                f"Top-down round {iteration.iteration} ({iteration.mode.value}): {selected}",
                flush=True,
            )
        proposals = training_run.evaluated_rows - _NUMBER_TRAINING_DESIGNS
        print(
            f"Top-down training with the limit line search evaluated "
            f"{training_run.evaluated_rows} designs: {_NUMBER_TRAINING_DESIGNS} initial designs "
            f"and {proposals} proposals in {training_run.completed_rounds} completed rounds.",
            flush=True,
        )
    return LineSearchSamplersResult(model, limit, exploration, training_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Propose designs with the limit and exploration line-search samplers, train "
            "top-down with the limit sampler, and record the run below RESULTS in the current "
            "folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
