# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the optional X-Ray session evaluation in batches that span projection pairs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core import DesignEvaluation
from designoptpy.core.geometry import Box
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayProjectionResult,
    XRaySession,
)


def test_batches_across_pairs_cut_evaluator_calls_and_keep_the_worst_criterion_result() -> None:
    """One batched call gives the samples and worst-criterion labels of the per-pair loop."""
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
            # Three pairs need new samples; ``(1, 0)`` takes the samples of ``(0, 1)``.
            desired_pairs=((0, 1), (0, 2), (1, 2), (1, 0)),
            number_samples_per_plot=4,
            batch_across_pairs=batch,
        )
        results[batch] = XRaySession(domain).compute_projections(
            rng=7, maximum_evaluation_batch_size=12
        )
        calls[batch] = count[0]
    # Four samples for each of three pairs fit one batch of 12; the per-pair loop calls 3 times.
    assert calls == {False: 3, True: 1}
    for old, new in zip(results[False].projections, results[True].projections, strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.performance_deficit, old.performance_deficit)
        assert_array_equal(new.is_good, old.is_good)
        assert_array_equal(new.requirement_violated, old.requirement_violated)
    assert results[True].work_plan.evaluation_count == 12


def test_batches_across_pairs_keep_the_rows_of_a_sampler_that_reuses_its_buffer() -> None:
    """Each pair keeps and labels its own rows when the sampler refills one output buffer."""
    buffer = np.empty((4, 3))
    values = iter((0.3, 0.4, 0.5))

    def sampler(bounds: Box, number: int, rng: np.random.Generator) -> np.ndarray:
        """Fill the one buffer with the next value and return it."""
        buffer[:] = next(values)
        return buffer

    domain = XRayDomain(
        lambda samples: samples[:, :1],
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        # The model returns the first coordinate, so 0.45 accepts the fills 0.3 and 0.4 only.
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
    """Provenance records ``batch_across_pairs`` through a relabel and repeats the draws."""

    def domain_with(option: bool) -> XRayDomain:
        """Return the three-variable domain with the given ``batch_across_pairs``."""
        return XRayDomain(
            lambda samples: samples[:, :2] + 1.0,
            tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
            # Both quantities are always violated, so every row draws one random marker.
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
    # The marker stream derives from the recorded state, so the repeat also repeats the markers.
    generator = np.random.default_rng()
    generator.bit_generator.state = {
        key: dict(value) if isinstance(value, Mapping) else value
        for key, value in first.initial_rng_state.items()
    }
    recorded = first.evaluation_options["batch_across_pairs"]
    assert isinstance(recorded, bool)
    repeat = XRaySession(domain_with(recorded)).compute_projections(rng=generator)
    for old, new in zip(first.projections, repeat.projections, strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.requirement_violated, old.requirement_violated)


def test_random_markers_do_not_depend_on_batch_across_pairs() -> None:
    """Random markers do not depend on the batching mode and do not change the samples."""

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

    # Both quantities are always violated, so every row draws one random marker. The marker
    # stream derives from the seed without advancing the sampling generator.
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
    """Cross-pair batches keep one snapshot of the evaluator metadata, not its live buffer."""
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
    # Three pairs of four rows fit one evaluator batch, so all pairs share one metadata record.
    (shared,) = {
        id(item.evaluation_metadata["source_evaluation_metadata"]): item.evaluation_metadata[
            "source_evaluation_metadata"
        ]
        for item in session.projections
    }.values()
    assert_array_equal(shared.metadata["response_metadata"], [[7.0]])
    assert session.session_record()["mapping_auxiliary_output"] == [[[7.0]]] * 3


def test_batches_across_pairs_keep_the_metadata_of_each_batch_of_one_reused_buffer() -> None:
    """Each evaluator batch keeps its own metadata when the evaluator reuses one buffer."""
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
    # A batch size of four gives three evaluator batches, one for each pair.
    session.evaluate_projections(rng=1, maximum_evaluation_batch_size=4)
    exported = np.asarray(session.session_record()["mapping_auxiliary_output"][0])
    for batch, projection in enumerate(session.projections):
        assert_array_equal(exported[batch], np.asarray(projection.samples)[:, :1])


def test_batches_across_pairs_accept_a_scalar_normalization_factor_in_attribute_metadata() -> None:
    """Cross-pair batching accepts a scalar normalization factor in attribute metadata."""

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
