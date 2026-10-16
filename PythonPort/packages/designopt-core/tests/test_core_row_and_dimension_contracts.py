"""Check that callback results keep one row per design and that degenerate dimensions stay valid.

A mapping returns one response row for each requested design, so designs and responses stay
paired. A fixed coordinate has equal lower and upper bounds. A zero-dimensional box has one
unique empty design.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.functions import evaluate_samples
from designopt.core.geometry import Box
from designopt.core.mapping import ContinuousVariableMapping, MappingResult, SurrogateMapping
from designopt.core.sampling import (
    HitAndRunOptions,
    latin_hypercube_sample,
    point_hit_and_run_sample,
)


@pytest.mark.parametrize("prediction", [42, [42], [[42]]])
@pytest.mark.parametrize("channel", ["performance_model", "feasibility_model"])
def test_surrogate_mapping_rejects_missing_result_rows(prediction: object, channel: str) -> None:
    """Verify that each predictive channel must return one row per requested design."""
    mapping = SurrogateMapping(**{channel: lambda _: prediction})
    with pytest.raises(ValueError, match="sample"):
        mapping.response(np.array([[0.0], [1.0]]))


def test_continuous_mapping_checks_structured_collaborator_rows() -> None:
    """Verify that functional mapping objects enforce the same row-count requirement."""

    class InvalidMapping:
        """Return one response row even when the request contains two designs."""

        def response(self, samples: np.ndarray) -> object:
            return MappingResult(np.array([[42.0]]))

    mapping = ContinuousVariableMapping(InvalidMapping(), (np.array([0.0, 1.0]),))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.array([[0.0, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("vectorized", [True, False])
def test_single_sample_adapter_accepts_vector_outputs(vectorized: bool) -> None:
    """Verify that a vector input is one multidimensional sample with multiple output channels."""
    assert_allclose(
        evaluate_samples(lambda x: np.asarray(x) * 2, [1, 2], vectorized=vectorized), [[2, 4]]
    )


@pytest.mark.parametrize("sampler", [latin_hypercube_sample, point_hit_and_run_sample])
@pytest.mark.parametrize("fixed", [False, True])
def test_samplers_support_fixed_coordinate_subspaces(
    sampler: Callable[..., np.ndarray], fixed: bool
) -> None:
    """Verify that mixed boxes vary freely and all-fixed boxes return the unique feasible design."""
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
    """Verify that the unconstrained zero-dimensional product has no violating bound."""
    labels, scores = Box([], []).classify(np.empty((2, 0)))
    assert labels.all()
    assert np.isneginf(scores).all()
