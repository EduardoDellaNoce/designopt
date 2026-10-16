"""Check the conversion of evaluator and mapping results to row-aligned records.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import (
    DesignEvaluation,
    DesignEvaluator,
    MappingResult,
    coerce_evaluation,
    coerce_mapping_result,
)
from designopt.core.arrays import FloatArray


@pytest.mark.parametrize(
    "value",
    [
        ([[-1.0], [2.0]], [[3.0], [-4.0]], None),
        SimpleNamespace(
            performance_deficit=[[-1.0], [2.0]],
            physical_feasibility_deficit=[[3.0], [-4.0]],
            metadata=None,
        ),
    ],
)
def test_evaluation_tuple_and_object_forms_keep_both_deficit_groups(value: object) -> None:
    evaluation = coerce_evaluation(value, 2)
    assert_allclose(evaluation.performance_deficit, [[-1.0], [2.0]], atol=1e-12)
    assert_allclose(evaluation.physical_feasibility_deficit, [[3.0], [-4.0]], atol=1e-12)


def test_scalar_and_shaped_empty_evaluator_channels_remain_aligned() -> None:
    single = coerce_evaluation((np.float64(-2.0), None), 1)
    assert_allclose(single.performance_deficit, [[-2.0]], atol=1e-12)
    assert single.physical_feasibility_deficit.shape == (1, 0)
    empty = coerce_evaluation((np.empty((0, 2)), None), 0)
    assert empty.performance_deficit.shape == (0, 2)
    assert empty.physical_feasibility_deficit.shape == (0, 0)


@pytest.mark.parametrize(
    "value",
    [np.zeros((2, 1)), [[0.0], [0.0]], MappingResult(np.zeros((2, 1)))],
    ids=["array", "list", "measures"],
)
def test_evaluation_rejects_values_that_do_not_name_deficit_groups(value: object) -> None:
    with pytest.raises(TypeError, match="performance_deficit"):
        coerce_evaluation(value, 2)


@pytest.mark.parametrize(
    "fields",
    [
        {"performance_deficits": [[0.0]], "physical_feasibility_deficit": [[0.0]]},
        {"performance_deficit": [[0.0]], "physical_feasibility_deficits": [[0.0]]},
        {"performance_deficit": [[0.0]], "feasibility_deficit": [[0.0]]},
        {"performance_deficit": [[0.0]], "physical_feasibility_deficit": [[0.0]], "output": 1},
        {
            "performance_deficit": [[0.0]],
            "physical_feasibility_deficit": [[0.0]],
            "evaluation_output": 1,
        },
    ],
    ids=[
        "performance_deficits",
        "physical_feasibility_deficits",
        "feasibility_deficit",
        "output",
        "evaluation_output",
    ],
)
def test_evaluation_rejects_alias_attribute_names(fields: dict[str, object]) -> None:
    with pytest.raises(TypeError, match="metadata"):
        coerce_evaluation(SimpleNamespace(**fields), 1)


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_evaluation_group_has_no_requirements(n_sample: int) -> None:
    evaluation = coerce_evaluation(([], np.ones((n_sample, 1))), n_sample)
    assert evaluation.performance_deficit.shape == (n_sample, 0)
    assert evaluation.physical_feasibility_deficit.shape == (n_sample, 1)


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_mapping_group_has_no_columns(n_sample: int) -> None:
    result = coerce_mapping_result((np.ones((n_sample, 1)), []), n_sample)
    assert result.performance is not None and result.performance.shape == (n_sample, 1)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == (n_sample, 0)


@pytest.mark.parametrize(
    ("value", "n_sample", "expected"),
    [
        ([1.0, 2.0, 3.0], 3, [[1.0], [2.0], [3.0]]),
        ([1.0, 2.0, 3.0], 1, [[1.0, 2.0, 3.0]]),
        (4.0, 1, [[4.0]]),
    ],
    ids=["column-per-design", "row-for-one-design", "scalar-for-one-design"],
)
def test_vector_orientation_follows_the_request_size(
    value: object, n_sample: int, expected: list[list[float]]
) -> None:
    result = coerce_mapping_result(value, n_sample)
    assert result.performance is not None
    assert_allclose(result.performance, expected, atol=1e-12)


@pytest.mark.parametrize("value", [[1.0, 2.0, 3.0], 4.0], ids=["vector", "scalar"])
def test_group_without_one_row_per_design_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2)


def test_one_entry_mapping_tuple_is_the_performance_group() -> None:
    result = coerce_mapping_result(([[1.0], [2.0]],), 2)
    assert result.performance is not None
    assert_allclose(result.performance, [[1.0], [2.0]], atol=1e-12)
    assert result.physical_feasibility is None


def test_mapping_result_rejects_a_deficit_record() -> None:
    deficits = DesignEvaluation(np.zeros((1, 1)), np.zeros((1, 0)))
    with pytest.raises(TypeError, match="MappingResult"):
        coerce_mapping_result(deficits, 1)


@pytest.mark.parametrize(
    "value",
    [MappingResult([[1.0], [np.inf]]), ([[1.0], [np.inf]], None)],
    ids=["record", "tuple"],
)
def test_finite_mapping_result_rejects_infinity(value: object) -> None:
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2, finite=True)


def test_default_mapping_result_keeps_signed_infinity() -> None:
    result = coerce_mapping_result(([[-np.inf], [np.inf]], None), 2)
    assert result.performance is not None
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])


def test_design_evaluator_protocol_is_checked_at_run_time() -> None:
    class Evaluator:
        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    assert isinstance(Evaluator(), DesignEvaluator)
    assert not isinstance(object(), DesignEvaluator)
