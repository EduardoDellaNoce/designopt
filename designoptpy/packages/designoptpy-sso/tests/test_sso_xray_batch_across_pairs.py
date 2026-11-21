# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the optional X-Ray session evaluation in batches that span projection pairs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core import DesignEvaluation
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayProjectionResult,
    XRaySession,
)


def test_batches_across_pairs_cut_evaluator_calls_and_keep_the_worst_criterion_result() -> None:
    """Evaluate three pairs in one call and give the samples and labels of the per-pair loop.

    Returns
    -------
    None
        Assertions protect the call counts, the equal samples, deficits, and labels, including
        those of the transposed pair, and the evaluator row count.

    Regression: a batched mode that changes the samples or labels of a row-independent model
    with the worst criterion, evaluates a transposed pair, or keeps one call per pair.

    Notes
    -----
    Three pairs need new samples and ``(1, 0)`` takes the samples of ``(0, 1)``. With four
    samples per pair and a batch size of 12, the per-pair loop makes three calls and the
    batched mode one call. The samples are drawn in pair order in both modes.
    """
    results = {}
    calls = {}
    for batch in (False, True):
        count = [0]

        def model(samples: np.ndarray, count: list[int] = count) -> np.ndarray:
            """Return the first coordinate of each row and count the calls."""
            count[0] += 1
            return samples[:, :1]

        domain = XRayDomain(
            model,
            tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
            (QuantityOfInterest("q", upper=0.5),),
            desired_pairs=((0, 1), (0, 2), (1, 2), (1, 0)),
            number_samples_per_plot=4,
            batch_across_pairs=batch,
        )
        results[batch] = XRaySession(domain).compute_projections(
            rng=7, maximum_evaluation_batch_size=12
        )
        calls[batch] = count[0]
    assert calls == {False: 3, True: 1}
    for old, new in zip(results[False].projections, results[True].projections, strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.performance_deficit, old.performance_deficit)
        assert_array_equal(new.is_good, old.is_good)
        assert_array_equal(new.requirement_violated, old.requirement_violated)
    assert results[True].work_plan.evaluation_count == 12


def test_batches_across_pairs_keep_the_rows_of_a_sampler_that_reuses_its_buffer() -> None:
    """Keep the rows of each pair when a custom sampler fills one output buffer again.

    Returns
    -------
    None
        Assertions protect the retained rows and the labels of each pair.

    Regression: cross-pair batching that keeps the sampler buffer until the last sampler
    call, so that every pair holds and labels the rows of the last pair.

    Notes
    -----
    The sampler fills the same ``(4, 3)`` buffer with 0.3, 0.4, and then 0.5. The model
    returns the first coordinate, and the upper limit 0.45 accepts 0.3 and 0.4 only.
    """
    buffer = np.empty((4, 3))
    values = iter((0.3, 0.4, 0.5))

    def sampler(bounds: object, number: int, rng: np.random.Generator) -> np.ndarray:
        """Fill the one buffer with the next value and return it."""
        buffer[:] = next(values)
        return buffer

    domain = XRayDomain(
        lambda samples: samples[:, :1],
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        (QuantityOfInterest("q", upper=0.45),),
        number_samples_per_plot=4,
        sampling_method=sampler,
        batch_across_pairs=True,
    )
    result = XRaySession(domain).compute_projections(rng=1)
    for projection, value in zip(result.projections, (0.3, 0.4, 0.5), strict=True):
        assert_array_equal(projection.samples, np.full((4, 3), value))
        assert_array_equal(projection.is_good, np.full(4, value < 0.45))


@pytest.mark.parametrize("batch", [False, True])
def test_batch_across_pairs_is_recorded_in_the_projection_provenance(batch: bool) -> None:
    """Record the option with the result, keep it after a relabel, and repeat the draws.

    Parameters
    ----------
    batch : bool
        Value of the domain option ``batch_across_pairs``.

    Returns
    -------
    None
        Assertions protect the recorded option of the result, of its relabel, and of the
        session record, and the samples of a repeat from the recorded options.

    Regression: provenance without ``batch_across_pairs``, or a recorded initial generator
    state that does not repeat the samples and the random markers of the result.

    Notes
    -----
    Both quantities are always violated, so every row draws one random marker from the
    marker stream, which derives from the recorded state. The repeat builds a domain from the
    recorded option and restores the recorded generator state.
    """

    def domain_with(option: object) -> XRayDomain:
        """Return the three-variable domain with the given ``batch_across_pairs``."""
        return XRayDomain(
            lambda samples: samples[:, :2] + 1.0,
            tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
            (QuantityOfInterest("a", upper=0.5), QuantityOfInterest("b", upper=0.5)),
            number_samples_per_plot=4,
            marker_colors_criterion="random",
            batch_across_pairs=option,
        )

    session = XRaySession(domain_with(batch))
    first = session.compute_projections(rng=3)
    session.commit_result(first)
    assert first.evaluation_options["batch_across_pairs"] is batch
    assert session.session_record()["projection_effective_options"]["batch_across_pairs"] is batch
    quantity = session.domain.quantities_of_interest[0]
    session.domain.set_quantities_of_interest(
        [replace(quantity, active=False), session.domain.quantities_of_interest[1]]
    )
    relabeled = session.compute_relabeled_projections(rng=4)
    assert relabeled.evaluation_options["batch_across_pairs"] is batch
    generator = np.random.default_rng()
    generator.bit_generator.state = {
        key: dict(value) if isinstance(value, Mapping) else value
        for key, value in first.initial_rng_state.items()
    }
    repeat = XRaySession(
        domain_with(first.evaluation_options["batch_across_pairs"])
    ).compute_projections(rng=generator)
    for old, new in zip(first.projections, repeat.projections, strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.requirement_violated, old.requirement_violated)


def test_random_markers_do_not_depend_on_batch_across_pairs() -> None:
    """Give the same samples and random markers with and without shared batches.

    Returns
    -------
    None
        Assertions protect the equal samples and markers of both evaluation orders and the
        equal samples of the worst criterion.

    Regression: an evaluation-order option that changes the random markers, or random markers
    that change the samples of later pairs.

    Notes
    -----
    The three-variable domain of the provenance test returns ``x + 1`` and ``y + 1`` for
    two quantities with the upper limit 0.5, so both quantities are always violated and every
    row draws one random marker. The markers come from a stream that derives from the seed 3
    without advancing the sampling generator, and the stream visits the pairs in pair order
    in both modes.
    """

    def projections(criterion: Literal["worst", "random"], batch: bool) -> XRayProjectionResult:
        """Compute the projections of the domain with one criterion and one batching mode."""
        domain = XRayDomain(
            lambda samples: samples[:, :2] + 1.0,
            tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
            (QuantityOfInterest("a", upper=0.5), QuantityOfInterest("b", upper=0.5)),
            number_samples_per_plot=4,
            marker_colors_criterion=criterion,
            batch_across_pairs=batch,
        )
        return XRaySession(domain).compute_projections(rng=3)

    per_pair = projections("random", False)
    batched = projections("random", True)
    worst = projections("worst", False)
    for one, shared, reference in zip(
        per_pair.projections, batched.projections, worst.projections, strict=True
    ):
        assert_array_equal(shared.samples, one.samples)
        assert_array_equal(shared.requirement_violated, one.requirement_violated)
        assert_array_equal(one.samples, reference.samples)


def test_batches_across_pairs_keep_one_snapshot_of_the_evaluator_metadata() -> None:
    """Retain one read-only snapshot of the combined metadata, apart from the evaluator buffer.

    Returns
    -------
    None
        Assertions protect the one shared record of all pairs and the retained and exported
        metadata values after the evaluator writes to its buffer.

    Regression: cross-pair results that keep the metadata buffer of the evaluator by
    reference, so that the retained evidence and the exported auxiliary output change when
    the evaluator writes to that buffer later.

    Notes
    -----
    The evaluator returns the same ``[[7.0]]`` array as ``response_metadata`` at every call.
    Three pairs of four rows give one evaluator batch. After the computation, the buffer
    becomes ``[[99.0]]``.
    """
    buffer = np.array([[7.0]])

    class BufferMetadata:
        """Return the deficit ``x - 0.5`` and one shared metadata buffer."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one performance column, no physical column, and the buffer."""
            return DesignEvaluation(
                samples[:, :1] - 0.5,
                np.empty((len(samples), 0)),
                {"response_metadata": buffer},
            )

    domain = XRayDomain(
        BufferMetadata(),
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=4,
        batch_across_pairs=True,
    )
    session = XRaySession(domain)
    session.evaluate_projections(rng=1)
    buffer[:] = 99.0
    (shared,) = {
        id(item.evaluation_metadata["source_evaluation_metadata"]): item.evaluation_metadata[
            "source_evaluation_metadata"
        ]
        for item in session.projections
    }.values()
    assert_array_equal(shared.metadata["response_metadata"], [[7.0]])
    assert session.session_record()["mapping_auxiliary_output"] == [[[7.0]]] * 3


def test_batches_across_pairs_keep_the_metadata_of_each_batch_of_one_reused_buffer() -> None:
    """Keep the metadata of every evaluator batch when the evaluator reuses one buffer.

    Returns
    -------
    None
        Assertions protect the exported auxiliary output of each of the three batches.

    Regression: cross-pair results whose earlier batch metadata still refers to the evaluator
    buffer, so that the next batch overwrites it and every batch exports the last values.

    Notes
    -----
    Three pairs of four rows with ``maximum_evaluation_batch_size=4`` give three evaluator
    batches, one per pair. The evaluator writes the first sample column of each batch into
    the same ``(4, 1)`` buffer and returns it as ``response_metadata``. The exported output
    must therefore hold three different columns, each equal to the first column of the
    samples of its pair.
    """
    buffer = np.empty((4, 1))

    class ReusedBuffer:
        """Return the deficit ``x - 0.45`` and the first sample column in one buffer."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Write the first sample column into the buffer and return it as metadata."""
            buffer[:] = samples[:, :1]
            return DesignEvaluation(
                samples[:, :1] - 0.45,
                np.empty((len(samples), 0)),
                {"response_metadata": buffer},
            )

    domain = XRayDomain(
        ReusedBuffer(),
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=4,
        batch_across_pairs=True,
    )
    session = XRaySession(domain)
    session.evaluate_projections(rng=1, maximum_evaluation_batch_size=4)
    exported = np.asarray(session.session_record()["mapping_auxiliary_output"][0])
    for batch, projection in enumerate(session.projections):
        assert_array_equal(exported[batch], np.asarray(projection.samples)[:, :1])


def test_batches_across_pairs_accept_a_scalar_normalization_factor_in_attribute_metadata() -> None:
    """Accept one scalar performance normalization factor held as a metadata attribute.

    Returns
    -------
    None
        Assertions protect the three panels and the factor of one column per row.

    Regression: cross-pair batching that reads a column axis of a scalar normalization
    factor and raises ``IndexError``, although the per-pair loop accepts the factor.
    """

    class ScalarFactor:
        """Return the deficit ``x - 0.5`` with a scalar factor in attribute metadata."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one performance column, no physical column, and the factor 1.0."""
            return DesignEvaluation(
                samples[:, :1] - 0.5,
                np.empty((len(samples), 0)),
                SimpleNamespace(performance_normalization_factor=1.0),
            )

    domain = XRayDomain(
        ScalarFactor(),
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=4,
        batch_across_pairs=True,
    )
    result = XRaySession(domain).compute_projections(rng=1)
    assert len(result.projections) == 3
    for projection in result.projections:
        factor = projection.evaluation_metadata["performance_normalization_factor"]
        assert_array_equal(factor, np.ones((4, 1)))
