# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that callback results keep one row per design and that degenerate dimensions stay valid."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.functions import evaluate_samples
from designoptpy.core.geometry import Box
from designoptpy.core.mapping import ContinuousVariableMapping, MappingResult, SurrogateMapping
from designoptpy.core.sampling import (
    HitAndRunOptions,
    latin_hypercube_sample,
    point_hit_and_run_sample,
)


@pytest.mark.parametrize("prediction", [42, [42], [[42]]])
@pytest.mark.parametrize("output", ["performance_model", "feasibility_model"])
def test_surrogate_mapping_rejects_missing_result_rows(
    prediction: int | list[int] | list[list[int]], output: str
) -> None:
    """A surrogate output does not broadcast one prediction across two requested designs."""
    # A scalar, a length-one vector, or a one-row matrix cannot supply two prediction rows.
    mapping = SurrogateMapping(**{output: lambda _: prediction})
    with pytest.raises(ValueError, match="sample"):
        mapping.response(np.array([[0.0], [1.0]]))


def test_continuous_mapping_checks_structured_collaborator_rows() -> None:
    """A structured mapping collaborator cannot bypass the one-row-per-design check."""

    class InvalidMapping:
        """Mapping that returns one response row for any request."""

        def response(self, samples: np.ndarray) -> MappingResult:
            """Return one performance row, 42, regardless of the request size."""
            return MappingResult(np.array([[42.0]]))

    mapping = ContinuousVariableMapping(InvalidMapping(), (np.array([0.0, 1.0]),))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.array([[0.0, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("vectorized", [True, False])
def test_single_sample_adapter_accepts_vector_outputs(vectorized: bool) -> None:
    """A single design vector is one sample with several outputs, not several scalar designs."""
    assert_allclose(
        evaluate_samples(lambda x: np.asarray(x) * 2, [1, 2], vectorized=vectorized), [[2, 4]]
    )


@pytest.mark.parametrize("sampler", [latin_hypercube_sample, point_hit_and_run_sample])
@pytest.mark.parametrize("fixed", [False, True])
def test_samplers_support_fixed_coordinate_subspaces(
    sampler: Callable[..., np.ndarray], fixed: bool
) -> None:
    """Samplers keep fixed coordinates without freezing the free coordinates."""
    # Equal bounds fix the second coordinate at 2; with fixed=True, the first is fixed at 0.
    box = Box([0.0, 2.0], [0.0 if fixed else 1.0, 2.0])
    options = (
        {"options": HitAndRunOptions(ball_walk_probability=0)}
        if sampler is point_hit_and_run_sample
        else {}
    )
    samples = sampler(box, 8, rng=np.random.default_rng(12), **options)
    assert box.classify(samples)[0].all()
    assert_allclose(samples[:, 1], 2)
    if fixed:
        assert_allclose(samples[:, 0], 0)
    else:
        assert np.ptp(samples[:, 0]) > 0.01


def test_dimensionless_box_contains_its_unique_empty_design() -> None:
    """A zero-dimensional box accepts its unique empty design with the score -inf."""
    # The empty Cartesian product has no bound to violate.
    labels, scores = Box([], []).classify(np.empty((2, 0)))
    assert labels.all()
    assert np.isneginf(scores).all()
