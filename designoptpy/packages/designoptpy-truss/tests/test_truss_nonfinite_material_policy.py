# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the nonfinite material policy of the tube evaluators.

The default "raise" keeps the input error; "reject" stores NaN and +inf scores as +inf.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.core.mapping import MappingResult
from designoptpy.truss import (
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    two_bar_definition,
)

# Two tubes per row: radius, thickness, modulus, density, yield strength. Row 1 has a lower
# first modulus; row 2 has a second wall thicker than its radius.
_DESIGNS = np.array(
    [
        [0.03, 0.003, 210e9, 7850.0, 250e6, 0.03, 0.003, 210e9, 7850.0, 250e6],
        [0.03, 0.003, 200e9, 7850.0, 250e6, 0.03, 0.003, 210e9, 7850.0, 250e6],
        [0.03, 0.003, 210e9, 7850.0, 250e6, 0.03, 0.04, 210e9, 7850.0, 250e6],
    ]
)
_PERFORMANCE = np.array(
    [
        [
            0.0014865550196682903,
            9.429760054212517,
            0.4994824866085455,
            0.4994824866085455,
            0.18492266929680776,
            0.0,
        ],
        [
            0.0015237188951599972,
            9.429760054212517,
            0.49948248660854544,
            0.49948248660854533,
            0.1941688027616481,
            0.0,
        ],
        [np.inf] * 6,
    ]
)
_FEASIBILITY = np.array(
    [
        [-0.027, -0.027, np.inf, -np.inf, -np.inf],
        [-0.027, -0.027, np.inf, -0.5, -np.inf],
        [-0.027, 0.010000000000000002, np.inf, -np.inf, np.inf],
    ]
)


def _row_scores(modulus: FloatArray, density: FloatArray) -> FloatArray:
    """Return ``[nan, -inf]`` when the first modulus is 210e9, else ``[inf, -0.5]``."""
    del density
    return np.array([np.nan, -np.inf]) if modulus[0] == 210e9 else np.array([np.inf, -0.5])


def _batch_scores(modulus: FloatArray, density: FloatArray) -> FloatArray:
    """Return the scores of :func:`_row_scores` for every design in one call."""
    return np.array(
        [_row_scores(row, values) for row, values in zip(modulus, density, strict=True)]
    )


def _evaluate(
    evaluator: str, estimator_form: str, estimator: Callable[[FloatArray, FloatArray], FloatArray]
) -> MappingResult:
    """Evaluate the three test designs with the reject policy.

    Parameters
    ----------
    evaluator : {"five-property", "fixed-material"}
        Evaluator under test; the fixed-material form uses density 7850 and yield 250e6.
    estimator_form : {"per-design", "batch"}
        Keyword that receives ``estimator``.
    """
    per_design = estimator if estimator_form == "per-design" else None
    batch = estimator if estimator_form == "batch" else None
    if evaluator == "five-property":
        return evaluate_truss_bar_properties(
            _DESIGNS,
            two_bar_definition(),
            material_feasibility_estimator=per_design,
            material_feasibility_estimator_batch=batch,
            nonfinite_material_policy="reject",
        )
    triplets = _DESIGNS.reshape(3, 2, 5)[:, :, :3].reshape(3, 6)
    return evaluate_truss_bar_properties_fixed_material(
        triplets,
        two_bar_definition(),
        density=7850.0,
        yield_strength=250e6,
        material_feasibility_estimator=per_design,
        material_feasibility_estimator_batch=batch,
        nonfinite_material_policy="reject",
    )


@pytest.mark.parametrize("evaluator", ["five-property", "fixed-material"])
@pytest.mark.parametrize(
    ("estimator_form", "estimator"),
    [("per-design", _row_scores), ("batch", _batch_scores)],
    ids=["per-design", "batch"],
)
def test_reject_policy_marks_nonfinite_scores_infeasible_and_keeps_responses(
    evaluator: str,
    estimator_form: str,
    estimator: Callable[[FloatArray, FloatArray], FloatArray],
) -> None:
    """The reject policy stores +inf for NaN and +inf scores and keeps the structural solve."""
    # The score never gates the solve, so rows 0 and 1 keep their two-bar responses.
    # The wall alone rejects row 2, so its structural column is +inf.
    result = _evaluate(evaluator, estimator_form, estimator)
    assert_array_equal(result.physical_feasibility, _FEASIBILITY)
    assert_allclose(result.performance, _PERFORMANCE, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("estimator_form", "estimator", "message"),
    [
        (
            "per-design",
            _row_scores,
            "material_feasibility_estimator must return one finite score per element",
        ),
        (
            "batch",
            _batch_scores,
            "material_feasibility_estimator_batch must return one finite score per sample and "
            "element",
        ),
    ],
    ids=["per-design", "batch"],
)
def test_raise_policy_keeps_the_nonfinite_score_error(
    estimator_form: str, estimator: Callable[[FloatArray, FloatArray], FloatArray], message: str
) -> None:
    """The default raise policy keeps the nonfinite-score error and checks the policy first."""
    per_design = estimator_form == "per-design"
    with pytest.raises(ValueError, match=message):
        evaluate_truss_bar_properties(
            _DESIGNS,
            two_bar_definition(),
            material_feasibility_estimator=estimator if per_design else None,
            material_feasibility_estimator_batch=None if per_design else estimator,
        )
    calls: list[int] = []

    def counting_estimator(modulus: FloatArray, density: FloatArray) -> FloatArray:
        """Count the call, then return the scores of the tested estimator."""
        calls.append(1)
        return estimator(modulus, density)

    # An unknown policy is a caller error found before model work: no estimator call.
    with pytest.raises(ValueError, match="nonfinite_material_policy"):
        evaluate_truss_bar_properties(
            _DESIGNS,
            two_bar_definition(),
            material_feasibility_estimator=counting_estimator if per_design else None,
            material_feasibility_estimator_batch=None if per_design else counting_estimator,
            nonfinite_material_policy="ignore",  # type: ignore[arg-type]
        )
    assert not calls
