"""Test batch case tables, batch execution, and the SSO batch option facade.

A batch runs one case per table row. A reference case identifies the comparison baseline for each
case. The option facade translates CamelCase option names into SSO options before any model work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import numpy as np
import openpyxl
import pytest

from designopt.core import DesignEvaluation, InputLimits
from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.sso import (
    BatchCase,
    BatchCaseLimits,
    BatchSsoResult,
    BoxSsoOptions,
    CaseLimitsWarning,
    ComponentLayout,
    ComponentSsoOptions,
    CutDiagnostics,
    GeometryWorkPolicy,
    LeannessPolicy,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    TrimmingOrderMode,
    optimize_box,
    optimize_components,
    read_batch_cases,
    run_batch,
    sample_set_hit_and_run,
)
from designopt.sso.batch import (
    BatchResult,
    BatchRun,
    batch_sso_stochastic_analysis,
    iter_batch,
    iter_batch_sso_stochastic_analysis,
    sso_stochastic_options,
)


class BatchEvaluator:
    """Evaluate a unit-circle performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance deficits and no physical requirements."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


class MinimalEvaluator:
    """Small valid evaluator used to verify batch-factory input and result rules."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return one always-satisfied performance requirement."""

        return DesignEvaluation(
            -np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
            self.marker,
        )


def _runner(*, evaluator: MinimalEvaluator, rng: np.random.Generator) -> str:
    """Return factory identity. Accept the generic batch random number generator (RNG)."""

    del rng
    return evaluator.marker


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Accept every design through a satisfied performance requirement."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class AcceptedEvaluator:
    """Supply the public evaluator protocol for batch fixtures."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied performance requirement for every input row."""
        return accepted(samples)


def test_batch_preflight_rejects_missing_references() -> None:
    """Broken comparison metadata is rejected before any case runs."""

    def runner(**kwargs: object) -> object:
        """Fail if invalid case metadata reaches execution."""
        raise AssertionError("runner should not run")

    with pytest.raises(ValueError, match="reference_id"):
        run_batch((BatchCase("case", "missing", {}),), runner)


def test_invalid_case_sequence_is_rejected_before_runner() -> None:
    """An invalid later case prevents any partial batch."""

    def forbidden_runner(**kwargs: object) -> None:
        """Fail if initial validation permits a partial run."""
        raise AssertionError("runner was called for an invalid case sequence")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match=r"cases\[1\]"):
        run_batch([cases[0], object()], forbidden_runner)  # type: ignore[list-item]


def test_batch_option_names_must_be_strings() -> None:
    """Non-string option names are rejected before case construction."""

    with pytest.raises(TypeError, match="strings"):
        BatchCase("bad", "", {1: True})  # type: ignore[dict-item]


def test_empty_batch_runs_return_empty_results_without_work() -> None:
    """A known empty case sequence requires no runner or evaluator factory work."""

    def runner(**kwargs: object) -> object:
        """Reject unexpected work for the empty batch."""
        raise AssertionError("unexpected runner")

    assert run_batch((), runner).runs == ()


def test_blank_case_option_inherits_fixed_runner_policy() -> None:
    """A blank cell inherits the fixed cap and a nonblank override changes it."""

    def runner(
        *, evaluator: object, rng: np.random.Generator, maximum_function_evaluations: int
    ) -> int:
        """Return the effective cap as observable configured runner behavior."""
        return maximum_function_evaluations

    result = run_batch(
        (
            BatchCase("blank", "", {"maximum_function_evaluations": None}),
            BatchCase("override", "", {"maximum_function_evaluations": 3}),
        ),
        runner,
        fixed_options={"maximum_function_evaluations": 7},
    )
    assert tuple(run.result for run in result.runs) == (7, 3)


def test_batch_value_records_compare_nested_array_results_by_value() -> None:
    """Generic batch results own and compare array values without ambiguous truth values."""
    left = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    right = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    assert left == right
    assert not left.runs[0].result.flags.writeable


def test_batch_entropy_seed_is_paired_across_cases() -> None:
    """An unseeded batch still uses one shared starting generator state."""

    def runner(*, evaluator: object, rng: np.random.Generator) -> np.ndarray:
        """Expose the stochastic design sample drawn by each case."""
        return rng.uniform(size=4)

    result = run_batch((BatchCase("base", "", {}), BatchCase("other", "base", {})), runner)
    np.testing.assert_allclose(result.runs[0].result, result.runs[1].result, atol=1e-12)


def test_generic_stream_delivers_completed_cases_with_matched_random_starts() -> None:
    """Advancement executes one case with matched random number generator (RNG) starts.

    Equivalent controlled cases receive identical initial generator states.
    """
    executed = []

    def runner(*, evaluator: object, rng: np.random.Generator, scale: float) -> FloatArray:
        """Record execution and expose controlled random outputs for comparison."""
        del evaluator
        executed.append(scale)
        return scale * rng.uniform(size=3)

    cases = (BatchCase("first", "", {}), BatchCase("second", "first", {}))
    stream = iter_batch(cases, runner, fixed_options={"scale": 2.0}, rng=6)
    assert not executed
    first = next(stream)
    assert len(executed) == 1
    second = next(stream)
    np.testing.assert_allclose(first.result, second.result, atol=1e-12)
    stream.close()
    aggregate = run_batch(cases, runner, fixed_options={"scale": 2.0}, rng=6)
    np.testing.assert_allclose(aggregate.runs[0].result, first.result, atol=1e-12)


def test_generic_stream_retains_completed_output_before_later_failure() -> None:
    """The first result remains available when the second runner fails."""
    error = RuntimeError("controlled runner failure")

    def runner(*, evaluator: object, rng: np.random.Generator, fail: bool) -> int:
        """Produce an analytic result or fail under case options."""
        del evaluator, rng
        if fail:
            raise error
        return 4

    stream = iter_batch(
        (BatchCase("first", "", {"fail": False}), BatchCase("variant", "first", {"fail": True})),
        runner,
        rng=6,
    )
    first = next(stream)
    assert first.result == 4
    with pytest.raises(RuntimeError) as caught:
        next(stream)
    assert caught.value is error
    assert any("variant" in note for note in error.__notes__)


def test_factory_that_ignores_the_case_creates_one_evaluator_per_case() -> None:
    """A factory that does not use case data still creates an isolated evaluator per case."""

    calls = 0

    def factory(_case: BatchCase) -> MinimalEvaluator:
        nonlocal calls
        calls += 1
        return MinimalEvaluator(f"factory-{calls}")

    cases = (BatchCase("one", "", {}), BatchCase("two", "", {}))
    result = run_batch(cases, _runner, evaluator_factory=factory)
    assert [run.result for run in result.runs] == ["factory-1", "factory-2"]


def test_case_aware_factory_creates_independent_evaluator_configuration() -> None:
    """Case context is available without shared changeable factory indexing."""
    cases = (BatchCase("low", "", {"value": -2.0}), BatchCase("high", "", {"value": -4.0}))

    class ConstantEvaluator:
        """Return the response configured independently by the factory."""

        def __init__(self, value: float) -> None:
            self.value = value

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the configured requirement value in sample order."""
            return DesignEvaluation(
                np.full((len(samples), 1), self.value), np.empty((len(samples), 0))
            )

    def factory(case: BatchCase) -> ConstantEvaluator:
        """Configure the model from the supplied case."""
        return ConstantEvaluator(case.options["value"])

    def runner(*, evaluator: ConstantEvaluator, rng: np.random.Generator, value: float) -> float:
        """Consume the factory model using a single controlled design."""
        del rng, value
        return float(evaluator.evaluate(np.array([[0.5]])).performance_deficit[0, 0])

    result = run_batch(cases, runner, evaluator_factory=factory, rng=3)
    np.testing.assert_allclose([run.result for run in result.runs], [-2.0, -4.0], atol=1e-12)


def test_factory_output_and_case_sequences_are_validated_before_running() -> None:
    """Malformed inputs fail before a partial batch can be produced."""

    def forbidden_runner(**kwargs: object) -> None:
        """Reject execution before invalid factory output is validated."""
        raise AssertionError("runner received an invalid evaluator")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match="DesignEvaluator"):
        run_batch(cases, forbidden_runner, evaluator_factory=lambda _case: object())


def test_factory_internal_failure_propagates_unchanged() -> None:
    """An error raised inside the factory body propagates unchanged."""

    class FactoryFailureError(RuntimeError):
        """Owned controlled test example diagnostic for a factory body failure."""

    def failed_factory(case: BatchCase) -> object:
        """Raise a controlled body error."""
        del case
        raise FactoryFailureError("controlled factory body")

    with pytest.raises(FactoryFailureError):
        run_batch(
            [BatchCase("case", "", {})], lambda **kwargs: None, evaluator_factory=failed_factory
        )


def _table(tmp_path: Path, suffix: str, rows: list[list[object]]) -> Path:
    """Write the same controlled header-inclusive table in either format."""
    path = tmp_path / ("cases" + suffix)
    if suffix == ".csv":
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
    else:
        workbook = openpyxl.Workbook()
        for row in rows:
            workbook.active.append(row)
        workbook.save(path)
        workbook.close()
    return path


def test_csv_parser_uses_safe_spreadsheet_literals(tmp_path: Path) -> None:
    """Arrays, cells, booleans, and text are parsed without evaluation."""
    path = tmp_path / "batch.csv"
    marker = tmp_path / "executed.txt"
    expression = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "ReferenceID", "Vector", "Choice", "Enabled", "Expression"])
        writer.writerow(["case", "base", "[1 2;3 4]", "alpha", "true", expression])
    (case,) = read_batch_cases(path)
    assert not marker.exists()
    assert case.options["Expression"] == expression
    assert case.id == "case"
    assert case.reference_id == "base"
    np.testing.assert_array_equal(case.options["Vector"], [[1, 2], [3, 4]])
    assert case.options["Choice"] == "alpha"
    assert case.options["Enabled"] is True


def test_batch_csv_exact_id_columns(tmp_path: Path) -> None:
    path = tmp_path / "batch.csv"
    path.write_text("ID,ReferenceID,seed,grid\na,r,3,true\n", encoding="utf-8")
    cases = read_batch_cases(path)
    assert cases == (BatchCase("a", "r", {"seed": 3, "grid": True}),)


def test_batch_csv_resource_limits(tmp_path: Path) -> None:
    """Batch tables reject row and cell-text overflow before case parsing."""
    path = tmp_path / "batch.csv"
    path.write_text("ID,ReferenceID\na,r\nb,r\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1-row limit"):
        read_batch_cases(path, limits=InputLimits(maximum_rows=1))
    with pytest.raises(ValueError, match="character"):
        read_batch_cases(path, limits=InputLimits(maximum_string_length=1))


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize(
    "limits,literal,token",
    [
        (InputLimits(maximum_literal_elements=1), "[1 2]", "elements"),
        (InputLimits(maximum_literal_depth=1), "{{1}}", "depth"),
    ],
)
def test_batch_forwards_literal_limits(
    tmp_path: Path, suffix: str, limits: InputLimits, literal: str, token: str
) -> None:
    """Comma-separated values (CSV) and Excel workbook (XLSX) tables enforce the same literal
    element and depth limits.
    """
    path = _table(tmp_path, suffix, [["ID", "ReferenceID", "Vector"], ["case", "", literal]])
    with pytest.raises(ValueError, match=token):
        read_batch_cases(path, limits=limits)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("identifier", [None, "   "])
def test_blank_case_ids_reject_with_source_row(
    tmp_path: Path, suffix: str, identifier: object
) -> None:
    """Required IDs cannot become the text None or whitespace-only identifiers."""
    path = _table(tmp_path, suffix, [["ID", "ReferenceID"], [identifier, ""]])
    with pytest.raises(ValueError, match=r"row 2.*ID"):
        read_batch_cases(path)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_numeric_ids_and_text_ids_normalize_predictably(tmp_path: Path, suffix: str) -> None:
    """Numeric identifiers use decimal text and surrounding whitespace is stripped."""
    path = _table(tmp_path, suffix, [["ID", "ReferenceID"], [12, ""], [" case ", " 12 "]])
    cases = read_batch_cases(path)
    assert cases[0].id == "12" and cases[1].id == "case" and cases[1].reference_id == "12"


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize(
    "rows,maximum_rows,maximum_cells,allowed",
    [
        (0, 1, 2, True),
        (1, 1, 4, False),
        (1, 2, 4, True),
        (1, 2, 3, False),
        (2, 2, 6, False),
        (2, 3, 6, True),
    ],
)
def test_csv_and_workbook_share_header_inclusive_caps(
    tmp_path: Path, suffix: str, rows: int, maximum_rows: int, maximum_cells: int, allowed: bool
) -> None:
    """Equivalent format requests accept and reject identical row/cell boundaries."""
    path = _table(
        tmp_path, suffix, [["ID", "ReferenceID"]] + [[str(index), ""] for index in range(rows)]
    )
    limits = InputLimits(maximum_rows=maximum_rows, maximum_cells=maximum_cells)
    if allowed:
        cases = read_batch_cases(path, limits=limits)
        assert tuple(case.id for case in cases) == tuple(str(index) for index in range(rows))
    else:
        token = "row" if rows + 1 > maximum_rows else "maximum_cells"
        with pytest.raises(ValueError, match=token):
            read_batch_cases(path, limits=limits)


def test_batch_sso_returns_best_design_and_run_results() -> None:
    """One call retains solution spaces, metrics, traces, and processed cases."""

    cases = (
        BatchCase(
            "small",
            "",
            {
                "NumberSamplesPerIteration": 10,
                "MaxIterExploration": 1,
                "MaxIterConsolidation": 1,
            },
        ),
    )
    result = batch_sso_stochastic_analysis(
        cases,
        BatchEvaluator(),
        np.array([0.0, 0.0]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        rng=7,
    )
    assert isinstance(result, BatchSsoResult)
    assert result.cases == cases
    assert len(result.solution_spaces) == 1
    assert len(result.metrics) == 1
    assert len(result.optimization_results) == 1
    optimized = result.optimization_results[0]
    np.testing.assert_allclose(
        result.solution_spaces[0].as_array(), optimized.candidate_box.as_array(), atol=1e-12
    )
    np.testing.assert_array_equal(result.metrics[0].cumulative_evaluations, [10, 20])
    assert tuple(record.phase for record in optimized.iterations) == (
        OptimizationPhase.EXPLORATION,
        OptimizationPhase.CONSOLIDATION,
    )
    assert np.all(result.solution_spaces[0].lower >= -1)
    assert np.all(result.solution_spaces[0].upper <= 1)
    assert result.metrics[0].measure_after_trim[-1] == pytest.approx(
        optimized.final_measure, abs=1e-7
    )


def test_unknown_sso_options_fail_instead_of_becoming_noops() -> None:
    """A misspelled or unsupported option raises a focused error."""

    cases = (BatchCase("bad", "", {"NonexistentOption": 4}),)
    with pytest.raises(ValueError, match="unsupported batch SSO options"):
        batch_sso_stochastic_analysis(
            cases,
            BatchEvaluator(),
            np.array([0.0]),
            np.array([-1.0]),
            np.array([1.0]),
            rng=1,
        )


def test_blank_unknown_case_option_still_rejects_before_factory() -> None:
    """Blank inheritance does not suppress validation of unknown option names."""

    class Evaluator:
        """Provide a valid model interface with no allowed work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject unexpected model work for invalid options."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Evaluator:
        """Reject any evaluator construction before complete option validation."""
        raise AssertionError("unexpected factory")

    with pytest.raises(ValueError, match="unsupported batch SSO options"):
        batch_sso_stochastic_analysis(
            (BatchCase("invalid", "", {"unknown_policy": None}),),
            Evaluator(),
            [0.5],
            [0],
            [1],
            evaluator_factory=factory,
        )


def test_invalid_later_case_options_fail_before_factory_with_case_identity() -> None:
    """Validate all options and identify the invalid case before model evaluation."""

    class ControlledEvaluator:
        """Provide the required model interface without allowing expensive execution."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Fail if invalid options reach model work."""
            raise AssertionError(f"unexpected model rows {len(samples)}")

    def unexpected_factory(case: BatchCase) -> ControlledEvaluator:
        """Fail if later invalid options allow any case construction."""
        raise AssertionError(f"unexpected factory for {case.id}")

    cases = (
        BatchCase("case-good", "", {"maximum_iterations": 0}),
        BatchCase("case-bad", "", {"number_samples": 0}),
    )
    with pytest.raises(ValueError, match=r"(?s)number_samples.*case-bad"):
        batch_sso_stochastic_analysis(
            cases,
            ControlledEvaluator(),
            [0.5],
            [0],
            [1],
            evaluator_factory=unexpected_factory,
        )


def test_typed_stream_preflights_all_options_before_first_factory() -> None:
    """An invalid later case prevents all model and factory work."""
    created = []

    def factory(case: BatchCase) -> AcceptedEvaluator:
        """Record factory execution if preflight incorrectly permits it."""
        created.append(case.id)
        return AcceptedEvaluator()

    stream = iter_batch_sso_stochastic_analysis(
        (BatchCase("first", "", {}), BatchCase("invalid", "first", {"unknown_option": 1})),
        AcceptedEvaluator(),
        Box([0], [1]),
        [0],
        [1],
        evaluator_factory=factory,
        rng=6,
    )
    with pytest.raises(ValueError, match="unknown_option") as caught:
        next(stream)
    assert not created
    assert any("invalid" in note for note in caught.value.__notes__)


def test_typed_blank_and_explicit_infinite_caps_preserve_intent() -> None:
    """Typed batch workflows inherit blanks and use explicit infinity for unlimited caps."""

    class Evaluator:
        """Provide the model interface without performing model work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject unexpected model evaluations in this test of configuration only."""
            raise AssertionError("unexpected model evaluation")

    def optimizer(
        evaluator: object,
        initial: object,
        bounds: Box,
        *,
        options: object,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Expose the effective cap through a tiny result accepted by the interface."""

        return SimpleNamespace(candidate_box=bounds, cap=options.maximum_function_evaluations)

    result = batch_sso_stochastic_analysis(
        (
            BatchCase("blank", "", {"maximum_function_evaluations": None}),
            BatchCase("unlimited", "", {"maximum_function_evaluations": np.inf}),
        ),
        Evaluator(),
        [0.5],
        [0],
        [1],
        fixed_options={"maximum_function_evaluations": 7},
        box_optimizer=optimizer,
        box_postprocessor=lambda result: result.cap,
    )
    assert result.metrics == (7, None)


def _recording_box_optimizer(seen: list[object]) -> object:
    """Return a box optimizer stand-in that records its options and performs no model work."""

    def optimizer(
        evaluator: object,
        initial: object,
        bounds: Box,
        *,
        options: object,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Record the executed options and return the bounds as the solution box."""
        del evaluator, initial, rng
        seen.append(options)
        return SimpleNamespace(candidate_box=bounds)

    return optimizer


def test_case_limits_scale_schedules_cap_limits_and_record_executed_options() -> None:
    """One common factor scales every phase sample count; caps bound iterations and rows.

    The largest declared count is 400, so the sample limit 100 gives the factor 0.25 for every
    case: 400 becomes 100, 200 becomes 50, 10 becomes 2, and 40 becomes 10. The iteration cap
    3 limits each resolved phase limit of 20. The evaluation cap 500 limits the declared 1000
    and the unlimited case. Both cases change, so one warning names them. Metrics-only
    streaming still records the executed options.
    """
    seen: list[object] = []
    cases = (
        BatchCase("large", "", {"exploration_samples": 400, "consolidation_samples": (200, 10)}),
        BatchCase("small", "", {"number_samples": 40, "maximum_function_evaluations": 1000}),
    )
    with pytest.warns(CaseLimitsWarning, match="executed settings of cases large, small"):
        runs = tuple(
            iter_batch_sso_stochastic_analysis(
                cases,
                AcceptedEvaluator(),
                [0.5],
                [0],
                [1],
                box_optimizer=_recording_box_optimizer(seen),  # type: ignore[arg-type]
                box_postprocessor=lambda result: None,  # type: ignore[arg-type,return-value]
                retain_optimization_results=False,
                case_limits=BatchCaseLimits(
                    sample_count=100, maximum_iterations=3, maximum_function_evaluations=500
                ),
            )
        )
    large, small = (run.executed_options for run in runs)
    assert large.exploration_samples == 100
    assert large.consolidation_samples == (50, 2)
    assert small.exploration_samples == small.consolidation_samples == 10
    assert [options.phase_iterations() for options in (large, small)] == [(3, 3), (3, 3)]
    assert (large.maximum_function_evaluations, small.maximum_function_evaluations) == (500, 500)
    assert seen == [large, small]


def test_case_limits_warn_when_different_cases_execute_equal_settings() -> None:
    """A sample limit of one makes the 2-row and 4-row cases execute one row per batch."""
    cases = (
        BatchCase("two", "", {"number_samples": 2}),
        BatchCase("four", "", {"number_samples": 4}),
    )
    with pytest.warns(CaseLimitsWarning) as caught:
        runs = tuple(
            iter_batch_sso_stochastic_analysis(
                cases,
                AcceptedEvaluator(),
                [0.5],
                [0],
                [1],
                box_optimizer=_recording_box_optimizer([]),  # type: ignore[arg-type]
                box_postprocessor=lambda result: None,  # type: ignore[arg-type,return-value]
                case_limits=BatchCaseLimits(sample_count=1),
            )
        )
    messages = [str(item.message) for item in caught]
    assert any("execute equal settings: two and four" in message for message in messages)
    assert runs[0].executed_options == runs[1].executed_options


def test_case_limits_reject_invalid_limits() -> None:
    """Limits are typed records with a positive sample count and nonnegative caps."""
    with pytest.raises(ValueError, match="sample_count"):
        BatchCaseLimits(sample_count=0)
    with pytest.raises(ValueError, match="maximum_iterations"):
        BatchCaseLimits(maximum_iterations=-1)
    with pytest.raises(TypeError, match="case_limits"):
        next(
            iter_batch_sso_stochastic_analysis(
                (BatchCase("only", "", {}),),
                AcceptedEvaluator(),
                [0.5],
                [0],
                [1],
                case_limits={"sample_count": 1},  # type: ignore[arg-type]
            )
        )


def test_empty_typed_batch_preserves_empty_result_channels_without_work() -> None:
    """An empty solution space optimization (SSO) batch returns aligned empty output arrays without
    model
    or factory work.
    """

    class Evaluator:
        """Expose the required model interface while rejecting unexpected work."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject any model call from an empty case sequence."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Evaluator:
        """Reject any factory call from an empty case sequence."""
        raise AssertionError("unexpected factory")

    result = batch_sso_stochastic_analysis(
        (), Evaluator(), [0.5], [0], [1], evaluator_factory=factory
    )
    assert result.cases == () and result.solution_spaces == ()
    assert result.metrics == () and result.optimization_results == ()


@pytest.mark.parametrize("component", [False, True])
def test_typed_stream_preserves_aggregate_results_and_explicit_trace_retention(
    component: bool,
) -> None:
    """Discarding traces preserves metrics and final geometry under matched RNG starts."""
    cases = (BatchCase("first", "", {}), BatchCase("second", "first", {}))
    domain = Box([0], [1])
    layout = ComponentLayout(([0],), 1) if component else None
    options = {
        "maximum_exploration_iterations": 1,
        "maximum_consolidation_iterations": 0,
        "number_samples": 2,
        "apply_leanness": LeannessPolicy.NEVER,
        "save_evaluated_samples": True,
    }
    if component:
        options.update(use_padding=False, use_shape_samples_exploration=False)
    kwargs = dict(component_layout=layout, fixed_options=options, rng=6)
    aggregate = batch_sso_stochastic_analysis(
        cases, AcceptedEvaluator(), domain, [0], [1], **kwargs
    )
    complete = tuple(
        iter_batch_sso_stochastic_analysis(
            cases,
            AcceptedEvaluator(),
            domain,
            [0],
            [1],
            **kwargs,
        )
    )
    summaries = tuple(
        iter_batch_sso_stochastic_analysis(
            cases,
            AcceptedEvaluator(),
            domain,
            [0],
            [1],
            retain_optimization_results=False,
            **kwargs,
        )
    )
    for index, (full, summary) in enumerate(zip(complete, summaries, strict=True)):
        assert full.optimization_result is not None
        assert summary.optimization_result is None
        assert aggregate.optimization_results[index].iterations
        np.testing.assert_allclose(full.metrics.purity, summary.metrics.purity, atol=1e-12)
        np.testing.assert_allclose(full.metrics.purity, aggregate.metrics[index].purity, atol=1e-12)
        full_box = full.solution_space[0].bounds if component else full.solution_space
        summary_box = summary.solution_space[0].bounds if component else summary.solution_space
        aggregate_box = (
            aggregate.solution_spaces[index][0].bounds
            if component
            else aggregate.solution_spaces[index]
        )
        np.testing.assert_allclose(full_box.lower, summary_box.lower, atol=1e-12)
        np.testing.assert_allclose(full_box.upper, summary_box.upper, atol=1e-12)
        np.testing.assert_allclose(full_box.upper, aggregate_box.upper, atol=1e-12)
    first_samples = complete[0].optimization_result.iterations[0].evaluated_samples
    second_samples = complete[1].optimization_result.iterations[0].evaluated_samples
    np.testing.assert_allclose(first_samples, second_samples, atol=1e-12)


@pytest.mark.parametrize("stage", ["factory", "optimizer", "postprocessor"])
@pytest.mark.parametrize("component", [False, True])
def test_typed_batch_execution_errors_keep_original_exception_and_case_context(
    stage: str,
    component: bool,
) -> None:
    """Identify the failing case at every typed execution boundary without replacing its error."""
    error = RuntimeError("controlled collaborator failure")

    def fail(*args: object, **kwargs: object) -> Never:
        """Raise the owned sentinel error from a selected injected collaborator."""
        del args, kwargs
        raise error

    kwargs = {
        "fixed_options": {
            "maximum_exploration_iterations": 0,
            "maximum_consolidation_iterations": 0,
        },
        "component_layout": ComponentLayout(([0],), 1) if component else None,
    }
    if stage == "factory":
        kwargs["evaluator_factory"] = fail
    else:
        kwargs[f"{'component' if component else 'box'}_{stage}"] = fail
    with pytest.raises(RuntimeError) as caught:
        batch_sso_stochastic_analysis(
            (BatchCase("variant", "", {}),),
            AcceptedEvaluator(),
            Box([0], [1]),
            [0],
            [1],
            **kwargs,
        )
    assert caught.value is error
    assert any("variant" in note for note in error.__notes__)


def test_option_facade_binds_callback_payloads_and_independent_save_flags() -> None:
    """Named option values control each independent trace-retention flag."""

    def measure(box: Box, fraction: float, *, scale: float) -> float:
        return float(scale * fraction * np.prod(box.lengths))

    options = sso_stochastic_options(
        "box",
        {
            "MeasureFunction": measure,
            "MeasureOptions": {"scale": 3.0},
            "SaveIterationDesignScoreData": True,
            "SaveIterationIsUsefulData": False,
            "SaveIterationCandidateBoxBeforeTrimData": True,
            "LoggingLevel": "debug",
        },
    )
    assert isinstance(options, BoxSsoOptions)
    assert isinstance(options, BoxSsoOptions)
    assert options.measure is not None
    assert options.measure(Box(np.zeros(2), np.ones(2)), 0.5) == pytest.approx(1.5, abs=1e-12)
    assert options.save_design_score
    assert not options.save_is_useful
    assert options.save_candidate_box_before_trim
    assert not options.save_candidate_box_after_trim
    assert options.logging_level == "debug"


def test_option_facade_applies_payloads_to_default_callbacks() -> None:
    """Options without an explicit function configure the built-in configured function."""

    box_options = sso_stochastic_options(
        "box",
        {
            "MeasureOptions": {"Weight": [2.0, 1.0]},
            "TrimmingOperationOptions": {
                "Slack": 0.0,
                "PassesCriterion": "single",
            },
        },
    )
    assert isinstance(box_options, BoxSsoOptions)
    assert box_options.measure is not None
    assert box_options.measure(Box(np.zeros(2), np.array([2.0, 3.0])), 0.5) == pytest.approx(
        6.0, abs=1e-7
    )
    assert box_options.trimmer is not None
    assert box_options.trimmer is not None
    trimmed, _ = box_options.trimmer(
        np.array([[0.0], [1.0]]),
        np.array([True, False]),
        np.array([1]),
        Box(np.zeros(1), np.ones(1)),
        measure=lambda box, fraction: float(fraction * np.prod(box.lengths)),
        slack=1.0,
        passes=box_options.trimming_passes,
    )
    np.testing.assert_allclose(trimmed.upper, [0.0])

    component_options = sso_stochastic_options(
        "component",
        {
            "TrimmingCostOptions": {"SelectionCriteria": ["NumberExclude", "NumberInsideViable"]},
            "CandidateSpaceFactories": partial(
                PlanarRegion,
                measure_samples=32,
                normalize_growth_direction=False,
            ),
        },
    )
    assert isinstance(component_options, ComponentSsoOptions)
    assert component_options.cut_cost is not None
    ranking = component_options.cut_cost(
        CutDiagnostics(
            0,
            PlanarCut(np.zeros(1), np.ones(1), np.ones(1)),
            viable_inside=2,
            excluded_inside=1,
            excluded_removed=3,
            nonexcluded_inside=2,
            measures=(0.5, 0.5),
            component_excluded_removed=3,
            component_viable_inside=2,
        )
    )
    assert ranking == (3.0, 2.0)
    assert callable(component_options.candidate_factories)
    region = component_options.candidate_factories(
        Box(np.zeros(1), np.ones(1))
    ).initialize_from_box(Box(np.array([0.25]), np.array([0.75])))
    np.testing.assert_array_equal(
        region.classify([[0.1], [0.5], [0.9]]).is_inside, [False, True, False]
    )


@pytest.mark.parametrize(
    ("solution_space_type", "options_name", "options", "key"),
    [
        ("box", "TrimmingOperationOptions", {"MaximumPasses": 3}, "maximum_passes"),
        (
            "component",
            "CandidateSpaceSamplingOptions",
            {"MaxFunctionEvaluations": 5},
            "MaxFunctionEvaluations",
        ),
        (
            "component",
            "CandidateSpaceSamplingOptions",
            {"MaxNumberPaddingSamples": 2},
            "MaxNumberPaddingSamples",
        ),
        (
            "component",
            "TrimmingOperationOptions",
            {"geometry_work": GeometryWorkPolicy(maximum_cells=30)},
            "geometry_work",
        ),
        (
            "component",
            "TrimmingOperationOptions",
            {"retain_diagnostics": True},
            "retain_diagnostics",
        ),
        ("component", "TrimmingOperationOptions", {"controls": None}, "controls"),
        ("box", "SamplingMethodOptions", {"RandomStream": 3}, "RandomStream"),
    ],
)
def test_batch_callback_options_reject_values_that_the_workflow_passes(
    solution_space_type: str, options_name: str, options: dict[str, object], key: str
) -> None:
    """Caps and the random generator reach callbacks only through the workflow."""
    with pytest.raises(ValueError, match=key):
        sso_stochastic_options(solution_space_type, {options_name: options})


def test_trimming_order_options_translate_order_preference_key() -> None:
    """A name/value option list selects the requested trimming-order preference."""

    options = sso_stochastic_options(
        "box",
        {"TrimmingOrderOptions": ("OrderPreference", "score-low-to-high")},
    )
    assert isinstance(options, BoxSsoOptions)
    assert options.trimming_orderer is not None
    order = options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(order, np.array([[0], [1]]))

    both_options = sso_stochastic_options(
        "box",
        {"TrimmingOrderOptions": ("OrderPreference", "score")},
    )
    assert isinstance(both_options, BoxSsoOptions)
    assert both_options.trimming_orderer is not None
    both_order = both_options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(both_order, np.array([[0, 1], [1, 0]]))


@pytest.mark.parametrize("spelling", ["score", "score-both"])
def test_score_spellings_translate_only_in_batch_options(spelling: str) -> None:
    """Batch tables translate "score" and "score-both" to BOTH; typed options reject them."""
    translated = sso_stochastic_options("box", {"TrimmingOrder": spelling})
    assert translated.trimming_order is TrimmingOrderMode.BOTH
    with pytest.raises(TypeError, match="TrimmingOrderMode"):
        BoxSsoOptions(trimming_order=spelling)  # type: ignore[arg-type]


def test_box_iteration_retains_only_requested_trace_fields() -> None:
    """One save flag does not retain neighbouring labels or geometry."""

    class MetadataEvaluator:
        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(
                np.sum(samples**2, axis=1, keepdims=True) - 1.0,
                np.empty((samples.shape[0], 0)),
                {"marker": 7},
            )

    options = sso_stochastic_options(
        "box",
        {
            "NumberSamplesPerIteration": 4,
            "MaxIterExploration": 1,
            "MaxIterConsolidation": 0,
            "UseAdaptiveGrowthRate": False,
            "SaveIterationEvaluationOutputData": True,
            "SaveIterationDesignScoreData": True,
            "SaveIterationIsPhysicallyFeasibleData": True,
            "SaveIterationCandidateBoxBeforeTrimData": True,
        },
    )
    assert isinstance(options, BoxSsoOptions)
    result = optimize_box(
        MetadataEvaluator(),
        Box(np.array([-0.1]), np.array([0.1])),
        Box(np.array([-1.0]), np.array([1.0])),
        options=options,
        rng=np.random.default_rng(2),
    )
    record = result.iterations[0]
    assert record.evaluation_output == {"marker": 7}
    assert record.design_score is not None
    assert record.is_physically_feasible is not None
    assert record.box_before_trim is not None
    assert record.evaluated_samples is None
    assert record.evaluation is None
    assert record.is_good_performance is None
    assert record.is_acceptable is None
    assert record.is_useful is None
    assert record.box_after_trim is None


def test_component_iteration_retains_each_geometry_field_independently() -> None:
    """Component before/after boxes, regions, and padding use separate flags."""

    options = sso_stochastic_options(
        "component",
        {
            "NumberSamplesPerIteration": 8,
            "MaxIterExploration": 1,
            "MaxIterConsolidation": 0,
            "UseAdaptiveGrowthRate": False,
            "UsePaddingSamplesInTrimming": False,
            "SaveIterationPaddingSamplesUsedData": True,
            "SaveIterationSamplingBoxBeforeTrimData": True,
            "SaveIterationCandidateSpacesAfterTrimData": True,
        },
    )
    assert isinstance(options, ComponentSsoOptions)
    result = optimize_components(
        BatchEvaluator(),
        np.zeros(2),
        Box(-np.ones(2), np.ones(2)),
        ComponentLayout((np.array([0]), np.array([1])), 2),
        options=options,
        rng=np.random.default_rng(3),
    )
    record = result.iterations[0]
    assert record.padding_samples is not None
    assert record.padding_samples is not None
    assert record.padding_samples.shape == (0, 2)
    assert record.sampling_box_before_trim is not None
    assert record.sampling_box_after_trim is None
    assert record.candidate_regions_before_trim is None
    assert record.candidate_regions_after_trim is not None


def test_component_factory_sequence_initializes_each_local_region() -> None:
    """Named factories produce independently configured component geometry."""

    class LowerSeedRegion(PlanarRegion):
        """Choose a controlled lower-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the retained domain with the fixed local seed."""

            del initial_box
            return super().initialize_from_box(Box([0.1], [0.3]))

    class UpperSeedRegion(PlanarRegion):
        """Choose a controlled upper-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the retained domain with the fixed local seed."""

            del initial_box
            return super().initialize_from_box(Box([0.7], [0.9]))

    options = sso_stochastic_options(
        "component",
        {
            "CandidateSpaceFactories": (LowerSeedRegion, UpperSeedRegion),
            "MaxIterExploration": 0,
            "MaxIterConsolidation": 0,
        },
    )
    assert isinstance(options, ComponentSsoOptions)
    result = optimize_components(
        lambda samples: DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0))),
        [0.2, 0.8],
        Box([0, 0], [1, 1]),
        ComponentLayout(([0], [1]), 2),
        options=options,
    )
    query = [[0.25], [0.5], [0.75]]
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify(query).is_inside, [True, False, False]
    )
    np.testing.assert_array_equal(
        result.candidate_regions[1].classify(query).is_inside, [False, False, True]
    )


def test_component_save_all_and_common_sampler_are_consumed() -> None:
    """Component interface routes the common sampler through padding and candidates."""

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        offset: float,
    ) -> np.ndarray:
        del rng
        return np.broadcast_to(box.lower + offset * box.lengths, (count, box.dimension))

    options = sso_stochastic_options(
        "component",
        {
            "SamplingMethodFunction": sampler,
            "SamplingMethodOptions": {"offset": 0.25},
            "SaveIterationAllData": True,
            "SaveIterationIsUsefulData": False,
            "SaveIterationCandidateSpacesAfterTrimData": False,
        },
    )
    assert isinstance(options, ComponentSsoOptions)
    assert isinstance(options, ComponentSsoOptions)
    assert options.padding_sampler is not None
    np.testing.assert_allclose(
        options.padding_sampler(
            Box(np.zeros(1), np.ones(1)),
            2,
            np.random.default_rng(1),
        ),
        [[0.25], [0.25]],
    )
    assert options.candidate_sampler is not None
    assert options.save_padding_samples
    assert options.save_evaluated_samples
    assert options.save_evaluation_output
    assert options.save_design_score
    assert options.save_is_good_performance
    assert options.save_is_physically_feasible
    assert options.save_is_acceptable
    assert options.save_is_useful
    assert options.save_sampling_box_before_trim
    assert options.save_sampling_box_after_trim
    assert options.save_candidate_regions_before_trim
    assert options.save_candidate_regions_after_trim

    reversed_options = sso_stochastic_options(
        "component",
        {
            "CandidateSpaceSamplingOptions": {},
            "SamplingMethodOptions": {"offset": 0.4},
            "SamplingMethodFunction": sampler,
        },
    )
    assert isinstance(reversed_options, ComponentSsoOptions)
    assert reversed_options.candidate_sampler is not None
    sampled = reversed_options.candidate_sampler(
        (PlanarRegion(Box(np.zeros(1), np.ones(1))),),
        ComponentLayout((np.array([0]),), 1),
        2,
        np.random.default_rng(2),
    )
    np.testing.assert_allclose(sampled.samples, [[0.4], [0.4]])


def test_hit_and_run_options_reach_the_sampler_parameters() -> None:
    """A one-element RegionLimitLineSearchOptions sequence sets boundary_refinement_steps.

    A zero refinement count is invalid, so the error that names boundary_refinement_steps shows
    that the value arrived.
    """

    regions = (PlanarRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]]),)
    layout = ComponentLayout((np.array([0]),), 1)

    def configured(steps: list[int]) -> ComponentSsoOptions:
        options = sso_stochastic_options(
            "component",
            {
                "CandidateSpaceSamplingFunction": sample_set_hit_and_run,
                "CandidateSpaceSamplingOptions": {
                    "NumberGeneratedCandidateSamples": 4,
                    "LineWalkSteps": 2,
                    "RegionLimitLineSearchOptions": steps,
                },
            },
        )
        assert isinstance(options, ComponentSsoOptions)
        return options

    sampler = configured([4]).candidate_sampler
    assert sampler is not None
    sampled = sampler(regions, layout, 2, np.random.default_rng(5))
    assert regions[0].classify(sampled.samples).is_inside.all()
    invalid = configured([0]).candidate_sampler
    assert invalid is not None
    with pytest.raises(ValueError, match="boundary_refinement_steps"):
        invalid(regions, layout, 2, np.random.default_rng(5))
