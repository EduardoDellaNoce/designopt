"""Test evaluator, configuration, and export behavior from the September audit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from openpyxl import Workbook

from designopt.core.resources import ResourceBudgetPolicy
from designopt.sso import (
    Box,
    BoxSsoOptions,
    CompensationEvaluator,
    CompensationOptimizationStep,
    DesignEvaluation,
    DesignParameter,
    DesignVariable,
    FastForwardEvaluator,
    LeannessPolicy,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
    optimize_box,
    parse_xray_workbook,
    trim_box,
)
from designopt.sso.models import SsoTerminationReason


def test_subclass_defaults_cannot_raise_resource_limits_without_confirmation() -> None:
    """Changing a Python record-field default still requires a trusted output override."""
    base_limit = XRayResourceLimits().maximum_output_rows

    @dataclass(frozen=True)
    class RaisedOutputDefaults(XRayResourceLimits):
        """Represent a caller specializing the default output budget."""

        maximum_output_rows: int = base_limit + 1

    with pytest.raises(ValueError, match="override"):
        RaisedOutputDefaults()

    adapted = RaisedOutputDefaults.from_policy(
        ResourceBudgetPolicy(maximum_output_rows=base_limit + 100)
    )
    assert adapted.maximum_output_rows == base_limit


class _BoundaryPredictor:
    """Predict a requirement boundary inside and outside a unit training range."""

    design_samples = np.array([[0.0], [1.0]])
    measures = np.zeros((2, 1))

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return one zero measure for each design."""
        return np.zeros((len(samples), 1))


def _variables(count: int = 2) -> tuple[DesignVariable, ...]:
    """Construct independent unit-interval variables with a smaller initial box."""
    return tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(count))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


@pytest.mark.parametrize("physical", [False, True])
def test_outside_boundary_predictions_have_strict_positive_deficits(physical: bool) -> None:
    """A separate validity requirement rejects an outside boundary prediction."""
    evaluator = FastForwardEvaluator(
        physical_model=_BoundaryPredictor() if physical else None,
        performance_model=None if physical else _BoundaryPredictor(),
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = evaluator.evaluate(np.array([[2.0]]))
    deficit = result.physical_feasibility_deficit if physical else result.performance_deficit
    np.testing.assert_allclose(deficit, [[0.0, 1.0]], atol=1e-12)
    validity = (
        result.metadata.physical_prediction_range_valid
        if physical
        else result.metadata.performance_prediction_range_valid
    )
    np.testing.assert_array_equal(validity, [False])


def test_outside_policy_preserves_disabled_requirements() -> None:
    """Raw unbounded requirements remain neutral while model validity rejects."""
    evaluator = FastForwardEvaluator(
        performance_model=_BoundaryPredictor(),
        performance_lower=-np.inf,
        performance_upper=np.inf,
        treat_designs_outside_prediction_range_as_bad=True,
    )
    result = evaluator.evaluate(np.array([[2.0]]))
    assert np.isneginf(result.metadata.raw_performance_deficit[0, 0])
    assert np.isneginf(result.performance_deficit[0, 0])
    assert result.performance_deficit[0, 1] > 0
    assert not np.any(np.isposinf(result.performance_deficit))


def test_compensation_preserves_better_initial_design_after_failed_solver() -> None:
    """A worse unsuccessful solver proposal cannot replace a feasible best result so far."""

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Make zero B feasible and unit B violating."""
        return DesignEvaluation(samples[:, 1:2] - 0.5, np.empty((len(samples), 0)))

    def worse(
        evaluate_b: Callable[[np.ndarray], DesignEvaluation],
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        **options: object,
    ) -> CompensationOptimizationStep:
        """Return a bounded but inferior candidate with failure diagnostics."""
        candidate = np.array([1.0])
        return CompensationOptimizationStep(
            candidate, evaluate_b(candidate), 0.5, {"success": False}
        )

    evaluator = CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=np.array([0.0]),
        use_b_space_center=False,
        skip_optimization_if_feasible=False,
        optimizer=worse,
        save_b_space_optimal=True,
    )
    result = evaluator.evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(result.performance_deficit, [[-0.5]], atol=1e-12)
    np.testing.assert_allclose(result.metadata.b_space_optimal, [[0.0]], atol=1e-12)


def test_box_rejects_outside_samples_before_evaluator() -> None:
    """A caller-supplied sampler cannot send out-of-domain rows to an evaluator."""

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Fail if a rejected proposal reaches expensive evaluation."""
        raise AssertionError("outside samples reached evaluator")

    with pytest.raises(ValueError, match="sampler"):
        optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                maximum_iterations=1,
                number_samples=2,
                sampler=lambda box, n, rng: np.full((n, box.dimension), 2.0),
            ),
        )


def test_box_rejects_expanding_trim_result() -> None:
    """A custom trimming strategy must restrict its input candidate."""

    def trimmer(*args: object, **kwargs: object) -> tuple[Box, float]:
        """Return an invalid expanded candidate."""
        return Box([-5], [5]), 10.0

    with pytest.raises(ValueError, match="trimmer"):
        optimize_box(
            lambda x: DesignEvaluation(-np.ones((len(x), 1)), np.empty((len(x), 0))),
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=2,
                trimmer=trimmer,
                apply_leanness=LeannessPolicy.NEVER,
            ),
        )


def test_box_reports_evaluation_budget_termination() -> None:
    """Stopping before a requested batch exposes the exhausted budget."""

    def forbidden(samples: np.ndarray) -> DesignEvaluation:
        """Fail if the unfunded batch reaches the evaluator."""
        raise AssertionError("unfunded evaluation")

    result = optimize_box(
        forbidden,
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(
            number_samples=2, maximum_function_evaluations=1, maximum_iterations=1
        ),
    )
    assert result.termination_reason is SsoTerminationReason.EVALUATION_LIMIT
    assert result.final_measure == pytest.approx(1.0)
    assert not result.iterations


def test_mutable_sample_schedule_is_snapshotted() -> None:
    """Changing a caller-owned schedule cannot alter validated run options."""
    schedule = [2]
    options = BoxSsoOptions(number_samples=schedule)
    schedule[0] = 0
    from designopt.sso.models import OptimizationPhase

    assert options.sample_count(OptimizationPhase.EXPLORATION, 0) == 2


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_parameter_records_require_finite_values(value: float) -> None:
    """Direct parameter records obey the same finite input and result rules as updates."""
    with pytest.raises(ValueError, match="design-parameter"):
        DesignParameter("p", value)


def test_options_reject_unsupported_none_and_zero_adaptive_target() -> None:
    """Invalid scalar options fail before an optimizer starts."""
    with pytest.raises(ValueError, match="maximum_iterations"):
        BoxSsoOptions(maximum_iterations=None)
    with pytest.raises(ValueError, match="target_accepted_fraction"):
        BoxSsoOptions(target_accepted_fraction=0)


def test_unnamed_deficit_csv_has_aligned_explicit_classifications(tmp_path: Path) -> None:
    """An unnamed evaluator exports full-width rows and physical feasibility."""
    session = XRaySession(XRayDomain(_Deficits(), _variables(), number_samples_per_plot=2))
    session.evaluate_projections(rng=np.random.default_rng(1))
    output = session.export_results_table(tmp_path / "results.csv")
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        assert None not in row
        assert row["is_good_performance"] == "True"
        assert row["is_physically_feasible"] == "False"
        assert row["is_good_and_feasible"] == "False"
        assert float(row["deficit_performance_0"]) == pytest.approx(-1)


def test_domain_edits_require_refresh_before_export(tmp_path: Path) -> None:
    """Retained samples cannot be exported under different bounds."""
    domain = XRayDomain(_Deficits(), _variables(), number_samples_per_plot=2)
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    domain.set_solution_box(Box([0.3, 0.3], [0.7, 0.7]))
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")
    session.evaluate_projections(rng=np.random.default_rng(2))
    assert session.export_results_table(tmp_path / "fresh.csv").stat().st_size > 0


def test_qoi_activation_masks_normalized_object_evaluators() -> None:
    """Disabling a declared deficit quantity of interest (QOI) changes actual performance labels."""

    class Violating:
        """Supply already normalized positive performance deficits."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one violated performance column."""
            return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        Violating(), _variables(), (QuantityOfInterest("q"),), number_samples_per_plot=2
    )
    session = XRaySession(domain)
    assert not np.any(session.evaluate_projections()[0].is_good)
    domain.update_quantities_of_interest_active_status(False, 0)
    assert np.all(session.evaluate_projections()[0].is_good)


def test_workbook_validates_the_final_small_workload_once(tmp_path: Path) -> None:
    """Explicit pairs and sample count override expensive intermediate defaults."""
    workbook = Workbook()
    workbook.remove(workbook.active)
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
            *[[f"x{i}", "", "", "", 0, 1, 0.25, 0.75] for i in range(16)],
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
            ]
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x0", "x1"]],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 1]],
    }
    for title, rows in tables.items():
        sheet = workbook.create_sheet(title)
        for row in rows:
            sheet.append(row)
    filename = tmp_path / "domain.xlsx"
    try:
        workbook.save(filename)
    finally:
        workbook.close()
    domain, session = parse_xray_workbook(filename, evaluator=_Deficits())
    result = session.evaluate_projections()
    assert result[0].samples.shape == (1, 16)
    assert np.all(result[0].samples >= domain.design_space.lower)
    assert np.all(result[0].samples <= domain.design_space.upper)


@pytest.mark.parametrize(
    "option,value",
    [
        ("b_space_initial_design", [np.nan]),
        ("additional_initial_designs", [[np.inf]]),
        ("precomputed_optimal_sample", [[0.0, np.nan]]),
        ("component_index", [[0.5]]),
    ],
)
def test_compensation_rejects_invalid_initial_data(option: str, value: object) -> None:
    """Invalid initial numerical state fails before any model computation."""
    options: dict[str, Any] = {option: value}
    with pytest.raises(ValueError, match=option):
        CompensationEvaluator(_Deficits(), [True, False], [0, 0], [1, 1], **options)


def test_normalized_evaluator_numeric_limit_edits_fail_without_mutation() -> None:
    """Already-normalized deficits cannot infer new measure thresholds."""
    domain = XRayDomain(_Deficits(), _variables(), (QuantityOfInterest("q", upper=1),))
    with pytest.raises(ValueError, match="normalized-deficit"):
        domain.update_quantities_of_interest_upper_limits(0.5)
    assert domain.quantities_of_interest[0].upper == pytest.approx(1)


def test_unnamed_deficit_width_is_checked_before_retaining_projections() -> None:
    """An undeclared wide evaluator cannot bypass the owned-memory budget."""

    class WideEvaluator:
        """Return a modest test matrix wider than the initially declared column count."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Supply 1000 named-by-position deficit columns."""
            return DesignEvaluation(-np.ones((len(samples), 1000)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        WideEvaluator(),
        _variables(),
        (),
        number_samples_per_plot=2,
        resource_limits=XRayResourceLimits(maximum_memory_estimate_bytes=1024),
    )
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="allocation"):
        session.evaluate_projections()
    assert not session.projections


@pytest.mark.parametrize("order", [[0.5], [True]])
def test_trimming_rejects_noninteger_removal_indices(order: list[object]) -> None:
    """Fractional and Boolean selectors cannot silently select another row."""
    with pytest.raises(ValueError, match="order"):
        trim_box([[0.0], [1.0]], [True, False], order, Box([0], [1]))
