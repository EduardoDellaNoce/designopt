# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that callback results keep one row per design and that degenerate dimensions stay valid.

A mapping returns one response row for each requested design, so designs and responses stay
paired. A fixed coordinate has equal lower and upper bounds. A zero-dimensional box has one
unique empty design.
"""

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
    """Check surrogate mapping rejects missing result rows.

    Parameters
    ----------
    prediction : int | list[int] | list[list[int]]
        Scalar or one-row prediction, deliberately too short for two requested designs.
    output : str
        Surrogate prediction output to which the undersized model is attached.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that each predictive output must return one row per requested design.

    A scalar, vector of length one, or one-row matrix cannot supply two prediction rows.

    Regression: Surrogate outputs must not broadcast a single prediction across two design rows.
    """
    mapping = SurrogateMapping(**{output: lambda _: prediction})
    with pytest.raises(ValueError, match="sample"):
        mapping.response(np.array([[0.0], [1.0]]))


def test_continuous_mapping_checks_structured_collaborator_rows() -> None:
    """Check continuous mapping checks structured collaborator rows.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that functional mapping objects enforce the same row-count requirement.

    A response object deliberately returns one row for two requested designs.

    Regression: Structured collaborators must not bypass response-row validation.
    """

    class InvalidMapping:
        """Return one response row even when the request contains two designs."""

        def response(self, samples: np.ndarray) -> MappingResult:
            """Return a deliberately undersized structured mapping response.

            Parameters
            ----------
            samples : numpy.ndarray
                Requested finite design rows; deliberately ignored.

            Returns
            -------
            MappingResult
                MappingResult containing one performance value, 42, regardless of the request size.

            Notes
            -----
            The controlled mismatch checks the wrapper's row-count contract.
            """
            return MappingResult(np.array([[42.0]]))

    mapping = ContinuousVariableMapping(InvalidMapping(), (np.array([0.0, 1.0]),))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.array([[0.0, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("vectorized", [True, False])
def test_single_sample_adapter_accepts_vector_outputs(vectorized: bool) -> None:
    """Check single sample adapter accepts vector outputs.

    Parameters
    ----------
    vectorized : bool
        Whether the callback processes the full sample matrix or one design at a time.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that a vector input is one multidimensional sample with multiple function outputs.

    Doubling the design [1, 2] gives one response row [2, 4] in either evaluation mode.

    Regression: A single design vector must not be mistaken for multiple scalar designs.
    """
    assert_allclose(
        evaluate_samples(lambda x: np.asarray(x) * 2, [1, 2], vectorized=vectorized), [[2, 4]]
    )


@pytest.mark.parametrize("sampler", [latin_hypercube_sample, point_hit_and_run_sample])
@pytest.mark.parametrize("fixed", [False, True])
def test_samplers_support_fixed_coordinate_subspaces(
    sampler: Callable[..., np.ndarray], fixed: bool
) -> None:
    """Check samplers support fixed coordinate subspaces.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.
    fixed : bool
        Whether the first coordinate is also fixed, leaving no free coordinate.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that mixed boxes vary freely and all-fixed boxes return the unique feasible design.

    Equal bounds fix coordinate two at 2. Mixed boxes retain variation in coordinate one; all-fixed
    boxes have one unique design.

    Regression: Sampling must keep fixed coordinates without freezing free coordinates.
    """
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
    """Check dimensionless box contains its unique empty design.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that the unconstrained zero-dimensional product has no violating bound.

    The empty Cartesian product has no violated bound. Its classification score is negative
    infinity.

    Regression: Zero-dimensional membership must not reject the unique empty design.
    """
    labels, scores = Box([], []).classify(np.empty((2, 0)))
    assert labels.all()
    assert np.isneginf(scores).all()
