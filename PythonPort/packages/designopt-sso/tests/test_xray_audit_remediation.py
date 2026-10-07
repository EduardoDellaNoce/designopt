"""Check real samples, exact output types, pair uniqueness, and X-Ray evidence freshness.

Use controlled sample rows and independent literal responses. Keep numerical work limits explicit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from designopt.sso.models import Box, BoxSsoOptions, DesignEvaluation
from designopt.sso.plotting import evaluate_selective_projection
from designopt.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
    parse_xray_workbook,
)


def _samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal unit-box rows so the first coordinate controls each response type."""
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def _domain(evaluator: object, **options: object) -> XRayDomain:
    """Build a two-row, two-variable model with one declared quantity."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


@pytest.mark.parametrize("imaginary", [0, 10])
@pytest.mark.parametrize("object_array", [False, True])
def test_complex_sampler_is_rejected_before_real_conversion(
    imaginary: int, object_array: bool
) -> None:
    """Complex samples cannot become accepted real designs, including zero imaginary parts."""

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Return a controlled complex numeric or object array within the apparent real bounds."""
        return np.full(
            (count, box.dimension), 0.5 + imaginary * 1j, dtype=object if object_array else complex
        )

    session = XRaySession(_domain(lambda samples: samples[:, :1], sampling_method=sampler))
    with pytest.raises(ValueError, match="sampling_method"):
        session.evaluate_projections()
    assert not session.projections
    assert not session.evaluation_data


class _ChangingRawType:
    """Return raw integer data below x=0.5 and a different element type above that boundary."""

    def __init__(self, later_dtype: str) -> None:
        """Store the element type for the second controlled sample row."""
        self.later_dtype = later_dtype

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Preserve one raw channel while changing its type between one-row batches."""
        dtype = "int64" if samples[0, 0] < 0.5 else self.later_dtype
        return DesignEvaluation(
            np.full((len(samples), 1), -1.0),
            np.empty((len(samples), 0)),
            {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=dtype)},
        )


@pytest.mark.parametrize("later_dtype", ["float64", "uint64"])
def test_session_rejects_same_byte_width_but_different_raw_types(later_dtype: str) -> None:
    """Equal byte sizes do not make signed integers, unsigned integers, and floats compatible."""
    session = XRaySession(
        _domain(
            _ChangingRawType(later_dtype),
            sampling_method=_samples,
        )
    )
    with pytest.raises(ValueError, match="schema"):
        session.evaluate_projections(maximum_evaluation_batch_size=1)
    assert not session.projections


def test_general_projection_uses_the_same_exact_raw_type_contract() -> None:
    """General projections reject type changes before concatenation can lose integer precision."""
    with pytest.raises(ValueError, match="schema"):
        evaluate_selective_projection(
            _ChangingRawType("float64"),
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=2,
            maximum_evaluation_batch_size=1,
            sampling_method=_samples,
        )


def test_session_rejects_raw_type_changes_between_projection_pairs() -> None:
    """Single-batch pairs must share the exact type schema as well as each pair's own batches."""

    def quarter_point(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Choose a quarter-point inside each requested box with no random draws."""
        return np.tile(box.lower + 0.25 * box.lengths, (count, 1))

    domain = XRayDomain(
        _ChangingRawType("float64"),
        (
            DesignVariable("x", 0, 1, 0.6, 0.8),
            DesignVariable("y", 0, 1, 0, 1),
            DesignVariable("z", 0, 1, 0, 1),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        desired_pairs=((0, 1), (1, 2)),
        number_samples_per_plot=2,
        sampling_method=quarter_point,
    )
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="schema"):
        session.evaluate_projections(maximum_evaluation_batch_size=2)
    assert not session.projections
    assert not session.evaluation_data


def test_consistent_large_integer_raw_values_survive_batching_and_export(tmp_path: Path) -> None:
    """Homogeneous int64 evidence retains a value that float64 cannot represent exactly."""

    class IntegerRaw:
        """Provide normalized deficits with an independently typed raw metadata channel."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a chosen integer and a literal acceptable normalized deficit."""
            return DesignEvaluation(
                np.full((len(samples), 1), -1.0),
                np.empty((len(samples), 0)),
                {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=np.int64)},
            )

    session = XRaySession(_domain(IntegerRaw()))
    session.evaluate_projections(rng=np.random.default_rng(2), maximum_evaluation_batch_size=1)
    np.testing.assert_array_equal(
        session.evaluation_data[0].metadata["performance_measure"], [[2**53 + 1], [2**53 + 1]]
    )
    with np.load(session.export_npz(tmp_path / "integer.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(
            archive["projection_0_performance_measure"], [[2**53 + 1], [2**53 + 1]]
        )


@pytest.mark.parametrize("automatic", [None, ""])
def test_automatic_sample_update_checks_proposed_work_and_retains_previous_count(
    automatic: object,
) -> None:
    """A small old count cannot admit an automatic count above the explicit sample limit."""
    domain = _domain(
        lambda samples: samples[:, :1],
        resource_limits=XRayResourceLimits(maximum_samples_per_plot=10),
    )
    with pytest.raises(ValueError, match="samples"):
        domain.update_points_per_figure(automatic)
    assert domain.number_samples_per_plot == 2
    assert domain.plan_workload().samples_per_pair == 2
    with pytest.raises(ValueError, match="samples"):
        domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot == 2


def test_accepted_automatic_sample_update_plans_the_documented_default() -> None:
    """An admitted automatic setting plans 3000 rows per pair without changing the default."""
    domain = _domain(lambda samples: samples[:, :1])
    domain.update_points_per_figure(None)
    assert domain.number_samples_per_plot is None
    assert domain.plan_workload().samples_per_pair == 3000


@pytest.mark.parametrize("duplicate", [((0, 1), (0, 1)), (("x", "y"), (0, 1))])
def test_pair_update_rejects_duplicate_resolved_pairs_atomically(duplicate: object) -> None:
    """Named and indexed copies of one pair cannot duplicate work or overwrite axes."""
    domain = _domain(lambda samples: samples[:, :1])
    with pytest.raises(ValueError, match="duplicate"):
        domain.set_plot_desired_pairs(duplicate)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.plan_workload().sample_count == 2
    domain.set_plot_desired_pairs(((0, 1), (1, 0)))
    assert domain.desired_pairs == ((0, 1), (1, 0))


def test_workbook_rejects_duplicate_desired_plot_rows(tmp_path: Path) -> None:
    """Workbook pairs follow the same uniqueness contract before a controller renders them."""
    tables = {
        "Design Variables": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Design Space Lower Bound",
                "Design Space Upper Bound",
                "Solution Box Lower Bound",
                "Solution Box Upper Bound",
            ],
            ["x", "", "", "", 0, 1, 0, 1],
            ["y", "", "", "", 0, 1, 0, 1],
        ],
        "Constant Parameters": [["Variable Name", "Display Name", "Description", "Unit", "Value"]],
        "Quantities of Interest": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Critical Lower Value",
                "Critical Upper Value",
                "Text when violated",
                "Color of points where violated",
            ],
            ["q", "", "", "", None, 0.5, "", "red"],
        ],
        "Desired Plots": [
            ["Design Variable x-axis", "Design Variable y-axis"],
            ["x", "y"],
            ["x", "y"],
        ],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 2]],
    }
    path = tmp_path / "duplicate.xlsx"
    workbook = Workbook()
    try:
        workbook.remove(workbook.active)
        for title, rows in tables.items():
            worksheet = workbook.create_sheet(title)
            for row in rows:
                worksheet.append(row)
        workbook.save(path)
    finally:
        workbook.close()
    with pytest.raises(ValueError, match="duplicate"):
        parse_xray_workbook(path, evaluator=lambda samples: samples[:, :1])


class _TypeDependentModel:
    """Declare a numeric input whose concrete type changes the scientific response."""

    def __init__(self) -> None:
        """Start with a Boolean mode that emits deficit -1."""
        self.mode: bool | int = True

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the mode value and type as complete model inputs."""
        return {"mode": self.mode}, True

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Emit deficit -1 for a Boolean mode and +1 for an integer mode."""
        value = -1.0 if type(self.mode) is bool else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))


@pytest.mark.parametrize("kind", ["projection", "optimization"])
def test_type_changed_model_inputs_reject_uncommitted_results(kind: str) -> None:
    """Equal Python scalar values with different scientific meaning cannot commit old results."""
    model = _TypeDependentModel()
    session = XRaySession(_domain(model))
    if kind == "projection":
        result = session.compute_projections(rng=np.random.default_rng(3))
    else:
        result = session.compute_optimization(
            options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
            rng=np.random.default_rng(3),
        )
    model.mode = 1
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections
    assert session.optimization is None


def test_type_changed_model_inputs_invalidate_projection_and_optimization_exports(
    tmp_path: Path,
) -> None:
    """Type-aware input descriptions survive result snapshots and protect both export groups."""
    model = _TypeDependentModel()
    session = XRaySession(_domain(model))
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
        rng=np.random.default_rng(4),
    )
    session.evaluate_projections(rng=np.random.default_rng(5))
    session.export_npz(tmp_path / "current.npz")
    model.mode = 1
    assert session.result_configuration_status("projection")["inputs_changed"]
    assert session.result_configuration_status("optimization")["inputs_changed"]
    with pytest.raises(ValueError, match="stale"):
        session.export_npz(tmp_path / "stale.npz")
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")
