# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test batch case tables, batch execution, and the SSO batch option facade.

A batch runs one case per table row. A reference case identifies the comparison baseline for each
case. The option facade checks the option field names and builds SSO options before any model
work.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import numpy as np
import openpyxl
import pytest
from opendocument_fixtures import content_text, write_opendocument

from designoptpy.core import DesignEvaluation, DesignEvaluator, InputLimits
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import parse_spreadsheet_value
from designoptpy.sso import (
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
    MeasureOptions,
    OptimizationPhase,
    PlanarCut,
    PlanarRegion,
    TrimmingOrderMode,
    TrimmingPasses,
    growth_rate_adaptation_volume_conservative,
    optimize_box,
    optimize_components,
    read_batch_cases,
    run_batch,
    sample_set_hit_and_run,
    trimming_order,
)
from designoptpy.sso.batch import (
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
        """Return performance deficits and no physical requirements.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column sum(samples**2, axis=1) - 1 and no physical requirements,
            with one row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


class MinimalEvaluator:
    """Small valid evaluator used to verify batch-factory input and result rules."""

    def __init__(self, marker: str) -> None:
        """Store the factory identity returned by the controlled batch runner.

        Parameters
        ----------
        marker : str
            Factory identity or option marker retained by the controlled collaborator.

        Returns
        -------
        None
            No return value.
        """
        self.marker = marker

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return one always-satisfied performance requirement.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1, no physical requirements, and self.marker as
            evaluator metadata.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """

        return DesignEvaluation(
            -np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
            self.marker,
        )


def _runner(*, evaluator: MinimalEvaluator, rng: np.random.Generator) -> str:
    """Return factory identity. The function accepts the generic batch random number
    generator (RNG).

    Parameters
    ----------
    evaluator : MinimalEvaluator
        Controlled design evaluator supplied by batch execution.
    rng : numpy.random.Generator
        Local NumPy random number generator supplied by the workflow. Unused by this
        callback.

    Returns
    -------
    str
        Factory identity stored by the supplied evaluator.
    """

    del rng
    return evaluator.marker


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Accept every design through a satisfied performance requirement.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite real design matrix with one design per row.

    Returns
    -------
    DesignEvaluation
        One performance column equal to -1 and no physical requirements, with one row per
        design.

    Notes
    -----
    Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
    physical matrix means no physical requirements. Positive infinity marks model rejection.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class AcceptedEvaluator:
    """Supply the public evaluator protocol for batch fixtures."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied performance requirement for every input row.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and no physical requirements, with one row per
            design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return accepted(samples)


def test_batch_preflight_rejects_missing_references() -> None:
    """Broken comparison metadata is rejected before any case runs.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents missing comparison references from permitting partial batch execution.
    """

    def runner(**kwargs: object) -> Never:
        """Fail if invalid case metadata reaches execution.

        Parameters
        ----------
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("runner should not run")

    with pytest.raises(ValueError, match="reference_id"):
        run_batch((BatchCase("case", "missing", {}),), runner)


def test_invalid_case_sequence_is_rejected_before_runner() -> None:
    """An invalid later case prevents any partial batch.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid later case records from allowing earlier runner work.
    """

    def forbidden_runner(**kwargs: object) -> Never:
        """Fail if initial validation permits a partial run.

        Parameters
        ----------
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("runner was called for an invalid case sequence")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match=r"cases\[1\]"):
        run_batch([cases[0], object()], forbidden_runner)  # type: ignore[list-item]


def test_batch_option_names_must_be_strings() -> None:
    """Non-string option names are rejected before case construction.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nonstring option names from entering batch case records.
    """

    with pytest.raises(TypeError, match="strings"):
        BatchCase("bad", "", {1: True})  # type: ignore[dict-item]


def test_empty_batch_runs_return_empty_results_without_work() -> None:
    """A known empty case sequence requires no runner or evaluator factory work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty batches from performing runner work.
    """

    def runner(**kwargs: object) -> Never:
        """Reject unexpected work for the empty batch.

        Parameters
        ----------
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("unexpected runner")

    assert run_batch((), runner).runs == ()


def test_blank_case_option_inherits_fixed_runner_policy() -> None:
    """A blank cell inherits the fixed cap and a nonblank override changes it.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents blank case overrides from erasing a fixed runner policy.
    """

    def runner(
        *,
        evaluator: DesignEvaluator | None,
        rng: np.random.Generator,
        maximum_function_evaluations: int,
    ) -> int:
        """Return the effective cap as observable configured runner behavior.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        maximum_function_evaluations : int
            Effective nonnegative evaluation cap after fixed and per-case options merge.

        Returns
        -------
        int
            Effective evaluation cap supplied to the controlled runner, or its fixed successful
            result four.
        """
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
    """Generic batch results own and compare array values without ambiguous truth values.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nested array results from breaking value equality or exposing mutable data.
    """
    left = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    right = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    assert left == right
    assert not left.runs[0].result.flags.writeable


def test_batch_entropy_seed_is_paired_across_cases() -> None:
    """An unseeded batch still uses one shared starting generator state.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents entropy-seeded cases from starting with different random generator states.
    """

    def runner(*, evaluator: DesignEvaluator | None, rng: np.random.Generator) -> np.ndarray:
        """Expose the stochastic design sample drawn by each case.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow.

        Returns
        -------
        numpy.ndarray
            Local-generator uniform vector, with the stated case scale applied when configured.
        """
        return rng.uniform(size=4)

    result = run_batch((BatchCase("base", "", {}), BatchCase("other", "base", {})), runner)
    np.testing.assert_allclose(result.runs[0].result, result.runs[1].result, atol=1e-12)


def test_generic_stream_delivers_completed_cases_with_matched_random_starts() -> None:
    """Advancement executes one case with matched random number generator (RNG) starts.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents streaming from eagerly running cases or losing matched random starts.

    Equivalent controlled cases receive identical initial generator states.
    """
    executed = []

    def runner(
        *, evaluator: DesignEvaluator | None, rng: np.random.Generator, scale: float
    ) -> FloatArray:
        """Record execution and expose controlled random outputs for comparison.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow.
        scale : float
            Finite coordinate or objective scale used by the controlled numerical fixture.

        Returns
        -------
        numpy.ndarray
            Local-generator uniform vector, with the stated case scale applied when configured.
        """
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
    """The first result remains available when the second runner fails.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents later runner failure from discarding an already delivered result.
    """
    error = RuntimeError("controlled runner failure")

    def runner(*, evaluator: DesignEvaluator | None, rng: np.random.Generator, fail: bool) -> int:
        """Produce an analytic result or fail under case options.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        fail : bool
            Whether the case runner raises the captured sentinel exception.

        Returns
        -------
        int
            Effective evaluation cap supplied to the controlled runner, or its fixed successful
            result four.
        """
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


def test_generic_stream_with_workers_keeps_order_results_and_earliest_failure() -> None:
    """Worker threads give the serial records in input order and raise the earliest failure.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Each case draws one value from its own copy of the common generator, so every case returns
    the same value in both modes. The first case sleeps, so a later case finishes first; the
    records must still arrive in input order. Two cases fail; the earlier one in input order
    must raise, with its case note.

    Regression: Concurrent cases arrive in completion order or raise a later failure first.
    """
    import time

    def runner(
        *, evaluator: DesignEvaluator | None, rng: np.random.Generator, delay: float, fail: bool
    ) -> float:
        """Wait, then draw one value or fail.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        rng : numpy.random.Generator
            Copy of the common starting generator of this case.
        delay : float
            Nonnegative wait in seconds before the draw.
        fail : bool
            Whether the case raises a ``RuntimeError`` that names its delay.

        Returns
        -------
        float
            One uniform draw from ``rng``.
        """
        del evaluator
        time.sleep(delay)
        if fail:
            raise RuntimeError(f"failure after {delay}")
        return float(rng.random())

    cases = tuple(
        BatchCase(f"case{index}", "", {"delay": 0.05 if index == 0 else 0.0, "fail": False})
        for index in range(4)
    )
    serial = [run.result for run in iter_batch(cases, runner, rng=3)]
    threaded = list(iter_batch(cases, runner, rng=3, workers=3))
    assert [run.case for run in threaded] == list(cases)
    assert [run.result for run in threaded] == serial
    failing = (
        BatchCase("ok", "", {"delay": 0.0, "fail": False}),
        BatchCase("slow-failure", "", {"delay": 0.05, "fail": True}),
        BatchCase("fast-failure", "", {"delay": 0.0, "fail": True}),
    )
    stream = iter_batch(failing, runner, rng=3, workers=3)
    assert next(stream).case.id == "ok"
    with pytest.raises(RuntimeError, match=r"failure after 0\.05") as caught:
        next(stream)
    assert any("slow-failure" in note for note in caught.value.__notes__)


def test_typed_stream_with_workers_requires_a_factory_and_matches_serial_runs() -> None:
    """Parallel SSO cases need their own evaluators and then give the serial results.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A shared evaluator can keep state, so ``workers=2`` without a factory raises before any
    model work. With a factory, each case has its own evaluator and generator copy, so the
    final boxes equal the boxes of the serial run.

    Regression: Parallel SSO cases share one stateful evaluator or change seeded results.
    """
    cases = tuple(
        BatchCase(
            name,
            "",
            {
                "number_samples": samples,
                "maximum_exploration_iterations": 2,
                "maximum_consolidation_iterations": 1,
            },
        )
        for name, samples in (("small", 10), ("large", 20), ("medium", 15))
    )
    arguments = (BatchEvaluator(), np.zeros(2), -np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="evaluator_factory"):
        next(iter_batch_sso_stochastic_analysis(cases, *arguments, rng=4, workers=2))
    serial = batch_sso_stochastic_analysis(cases, *arguments, rng=4)
    threaded = batch_sso_stochastic_analysis(
        cases, *arguments, rng=4, workers=2, evaluator_factory=lambda case: BatchEvaluator()
    )
    assert threaded.cases == serial.cases
    for expected, observed in zip(serial.solution_spaces, threaded.solution_spaces, strict=True):
        np.testing.assert_array_equal(observed.as_array(), expected.as_array())


def test_factory_that_ignores_the_case_creates_one_evaluator_per_case() -> None:
    """A factory that does not use case data still creates an isolated evaluator per case.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents factories that ignore case data from sharing one evaluator across cases.
    """

    calls = 0

    def factory(_case: BatchCase) -> MinimalEvaluator:
        """Create an evaluator with a fresh sequential identity for every factory call.

        Parameters
        ----------
        _case : BatchCase
            Batch case supplied to a factory that deliberately ignores case data. Unused by this
            callback.

        Returns
        -------
        MinimalEvaluator
            Fresh controlled evaluator configured from the stated factory identity or case
            options.
        """
        nonlocal calls
        calls += 1
        return MinimalEvaluator(f"factory-{calls}")

    cases = (BatchCase("one", "", {}), BatchCase("two", "", {}))
    result = run_batch(cases, _runner, evaluator_factory=factory)
    assert [run.result for run in result.runs] == ["factory-1", "factory-2"]


def test_case_aware_factory_creates_independent_evaluator_configuration() -> None:
    """Case context is available without shared changeable factory indexing.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents case-aware factories from mixing independent model configuration.
    """
    cases = (BatchCase("low", "", {"value": -2.0}), BatchCase("high", "", {"value": -4.0}))

    class ConstantEvaluator:
        """Return the response configured independently by the factory."""

        def __init__(self, value: float) -> None:
            """Store the finite constant performance deficit for this evaluator instance.

            Parameters
            ----------
            value : float
                Controlled numeric value or deliberately malformed input supplied by pytest.

            Returns
            -------
            None
                No return value.
            """
            self.value = value

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the configured requirement value in sample order.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column equal to self.value and no physical requirements, with one
                row per design.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.full((len(samples), 1), self.value), np.empty((len(samples), 0))
            )

    def factory(case: BatchCase) -> ConstantEvaluator:
        """Configure the model from the supplied case.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options.

        Returns
        -------
        ConstantEvaluator
            Fresh controlled evaluator configured from the stated factory identity or case
            options.
        """
        return ConstantEvaluator(case.options["value"])

    def runner(*, evaluator: ConstantEvaluator, rng: np.random.Generator, value: float) -> float:
        """Consume the factory model using a single controlled design.

        Parameters
        ----------
        evaluator : ConstantEvaluator
            Controlled design evaluator supplied by batch execution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        value : float
            Controlled numeric value or deliberately malformed input supplied by pytest. Unused
            by this callback.

        Returns
        -------
        float
            Configured performance deficit of the supplied evaluator, observed at the single
            design [[0.5]].
        """
        del rng, value
        return float(evaluator.evaluate(np.array([[0.5]])).performance_deficit[0, 0])

    result = run_batch(cases, runner, evaluator_factory=factory, rng=3)
    np.testing.assert_allclose([run.result for run in result.runs], [-2.0, -4.0], atol=1e-12)


def test_factory_output_and_case_sequences_are_validated_before_running() -> None:
    """Malformed inputs fail before a partial batch can be produced.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed factory output from reaching the case runner.
    """

    def forbidden_runner(**kwargs: object) -> Never:
        """Reject execution before invalid factory output is validated.

        Parameters
        ----------
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("runner received an invalid evaluator")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match="DesignEvaluator"):
        run_batch(cases, forbidden_runner, evaluator_factory=lambda _case: object())


def test_factory_internal_failure_propagates_unchanged() -> None:
    """An error raised inside the factory body propagates unchanged.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents internal factory errors from being misreported as signature failures.
    """

    class FactoryFailureError(RuntimeError):
        """Owned controlled test example diagnostic for a factory body failure."""

    def failed_factory(case: BatchCase) -> Never:
        """Raise a controlled body error.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options. Unused
            by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        del case
        raise FactoryFailureError("controlled factory body")

    with pytest.raises(FactoryFailureError):
        run_batch(
            [BatchCase("case", "", {})], lambda **kwargs: None, evaluator_factory=failed_factory
        )


def _table(tmp_path: Path, suffix: str, rows: list[list[str | float | int | bool | None]]) -> Path:
    """Write the same controlled header-inclusive table in either format.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    suffix : str
        Table format suffix: .csv or .xlsx.
    rows : list
        Header-inclusive table rows containing text, finite scalar values, booleans, or
        blank None cells.

    Returns
    -------
    Path
        Path of the created table inside the supplied temporary directory.
    """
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
    """Arrays, cells, booleans, and text are parsed without evaluation.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents spreadsheet text parsing from executing expressions.
    """
    path = tmp_path / "batch.csv"
    marker = tmp_path / "executed.txt"
    expression = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "reference_id", "Vector", "Choice", "Enabled", "Expression"])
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
    """Read exact id and reference_id headers while retaining only real runner options.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents exact id and reference_id columns from leaking into runner options.

    The identifier columns describe comparison relationships. They are not runner keyword
    arguments.
    """
    path = tmp_path / "batch.csv"
    path.write_text("id,reference_id,seed,grid\na,r,3,true\n", encoding="utf-8")
    cases = read_batch_cases(path)
    assert cases == (BatchCase("a", "r", {"seed": 3, "grid": True}, from_table=True),)


def test_batch_csv_resource_limits(tmp_path: Path) -> None:
    """Batch tables reject row and cell-text overflow before case parsing.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents row or cell-text limits from being ignored during batch parsing.
    """
    path = tmp_path / "batch.csv"
    path.write_text("id,reference_id\na,r\nb,r\n", encoding="utf-8")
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    suffix : str
        Table format suffix: .csv or .xlsx.
    limits : InputLimits
        Explicit table or spreadsheet-literal admission limits.
    literal : str
        Spreadsheet literal chosen to exceed the configured element or nesting limit.
    token : str
        Integer option marker forwarded to the controlled solver.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents CSV and workbook parsing from bypassing literal depth or size limits.
    """
    path = _table(tmp_path, suffix, [["id", "reference_id", "Vector"], ["case", "", literal]])
    with pytest.raises(ValueError, match=token):
        read_batch_cases(path, limits=limits)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("identifier", [None, "   "])
def test_blank_case_ids_reject_with_source_row(
    tmp_path: Path, suffix: str, identifier: str | None
) -> None:
    """Required IDs cannot become the text None or whitespace-only identifiers.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    suffix : str
        Table format suffix: .csv or .xlsx.
    identifier : str | None
        Missing or blank table ID that must fail validation.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents blank IDs from becoming valid string identifiers without row diagnostics.
    """
    path = _table(tmp_path, suffix, [["id", "reference_id"], [identifier, ""]])
    with pytest.raises(ValueError, match=r"row 2.*id"):
        read_batch_cases(path)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_numeric_ids_and_text_ids_normalize_predictably(tmp_path: Path, suffix: str) -> None:
    """Numeric identifiers use decimal text and surrounding whitespace is stripped.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    suffix : str
        Table format suffix: .csv or .xlsx.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents numeric and padded text IDs from normalizing inconsistently.
    """
    path = _table(tmp_path, suffix, [["id", "reference_id"], [12, ""], [" case ", " 12 "]])
    cases = read_batch_cases(path)
    assert cases[0].id == "12" and cases[1].id == "case" and cases[1].reference_id == "12"


def test_identifier_and_header_cells_follow_the_shared_text_rule(tmp_path: Path) -> None:
    """Workbook identifiers use the shortest decimal text, and other cell types fail.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The rule is the cell-text rule of DesignOptRs: a number gives its shortest decimal text
    without an exponent, a Boolean identifier fails, and a batch header must be text.

    Regression: The same workbook cell gave the identifier ``"1e-07"`` in DesignOptPy and
    ``"0.0000001"`` in DesignOptRs, and a Boolean or numeric cell that DesignOptRs rejects
    became the text ``"True"`` or a column name.
    """
    (case,) = read_batch_cases(_table(tmp_path, ".xlsx", [["id", "reference_id"], [1e-7, None]]))
    assert case.id == "0.0000001"
    boolean = tmp_path / "boolean"
    boolean.mkdir()
    with pytest.raises(ValueError, match="invalid id"):
        read_batch_cases(_table(boolean, ".xlsx", [["id", "reference_id"], [True, None]]))
    numeric_header = tmp_path / "header"
    numeric_header.mkdir()
    with pytest.raises(ValueError, match="headers must be text"):
        read_batch_cases(
            _table(numeric_header, ".xlsx", [["id", "reference_id", 5], ["a", None, 1]])
        )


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
    """Equivalent format requests accept and reject identical row/cell boundaries.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    suffix : str
        Table format suffix: .csv or .xlsx.
    rows : int
        Number of expected evaluated designs or body rows in the controlled table.
    maximum_rows : int
        Nonnegative admitted row count, including the table header.
    maximum_cells : int
        Nonnegative admitted table cell count, including header cells.
    allowed : bool
        Whether the header-inclusive table fits both configured caps.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents CSV and workbook formats from counting table caps differently.
    """
    path = _table(
        tmp_path, suffix, [["id", "reference_id"]] + [[str(index), ""] for index in range(rows)]
    )
    limits = InputLimits(maximum_rows=maximum_rows, maximum_cells=maximum_cells)
    if allowed:
        cases = read_batch_cases(path, limits=limits)
        assert tuple(case.id for case in cases) == tuple(str(index) for index in range(rows))
    else:
        token = "row" if rows + 1 > maximum_rows else "maximum_cells"
        with pytest.raises(ValueError, match=token):
            read_batch_cases(path, limits=limits)


@dataclass(frozen=True)
class _DelimitedCase:
    """One delimited-text batch table and its expected cases.

    Attributes
    ----------
    name : str
        Case name of the reference vector.
    suffix : str
        File suffix.
    delimiter : str | None
        Explicit delimiter, or ``None`` for the suffix rule.
    text : str
        Exact file text, written as UTF-8 without newline translation.
    expected : tuple[tuple[str, str, dict[str, object]], ...] | None
        Id, reference id, and options of each case, or ``None`` when the read raises
        ``ValueError``.
    """

    name: str
    suffix: str
    delimiter: str | None
    text: str
    expected: tuple[tuple[str, str, dict[str, object]], ...] | None


# The cases of G044-delimited-batch-tables.json; the reference vector is written from them.
_DELIMITED_CASES = (
    _DelimitedCase(
        "csv-comma",
        ".csv",
        None,
        "id,reference_id,number_samples\nA,,100\nB,A,200\n",
        (("A", "", {"number_samples": 100.0}), ("B", "A", {"number_samples": 200.0})),
    ),
    _DelimitedCase(
        "tsv-tab",
        ".tsv",
        None,
        "id\treference_id\tnumber_samples\nA\t\t100\nB\tA\t200\n",
        (("A", "", {"number_samples": 100.0}), ("B", "A", {"number_samples": 200.0})),
    ),
    _DelimitedCase(
        "txt-semicolon",
        ".txt",
        None,
        "id;reference_id;trimming_slack\nA;;0.25\n",
        (("A", "", {"trimming_slack": 0.25}),),
    ),
    _DelimitedCase(
        "dat-tab",
        ".dat",
        None,
        "id\treference_id\tgrowth_rate\r\nA\t\t0.1\r\n",
        (("A", "", {"growth_rate": 0.1}),),
    ),
    _DelimitedCase(
        "txt-bar",
        ".txt",
        None,
        "id|reference_id|mode\nA||alpha\nB|A|true\n",
        (("A", "", {"mode": "alpha"}), ("B", "A", {"mode": True})),
    ),
    _DelimitedCase("txt-tie-tab-before-comma", ".txt", None, "id\treference_id,x\nA\tB,1\n", None),
    _DelimitedCase(
        "txt-quoted-comma",
        ".txt",
        None,
        '"a,b";id;reference_id\n1;A;\n',
        (("A", "", {"a,b": 1.0}),),
    ),
    _DelimitedCase(
        "txt-blank-option",
        ".txt",
        None,
        "id;reference_id;number_samples;trimming_slack\nA;;;0.5\n",
        (("A", "", {"number_samples": None, "trimming_slack": 0.5}),),
    ),
    _DelimitedCase("txt-no-delimiter", ".txt", None, "id reference_id\nA \n", None),
    _DelimitedCase(
        "csv-explicit-semicolon",
        ".csv",
        ";",
        "id;reference_id;number_samples\nA;;100\n",
        (("A", "", {"number_samples": 100.0}),),
    ),
    _DelimitedCase(
        "dat-bom",
        ".dat",
        None,
        "﻿id;reference_id;number_samples\nA;;7\n",
        (("A", "", {"number_samples": 7.0}),),
    ),
)


@pytest.mark.parametrize("case", _DELIMITED_CASES, ids=lambda case: case.name)
def test_text_batch_tables_select_their_delimiter_by_suffix_and_header(
    tmp_path: Path, case: _DelimitedCase
) -> None:
    """A delimited table reads with the delimiter of its suffix, its header, or the keyword.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the table.
    case : _DelimitedCase
        One case of ``G044-delimited-batch-tables.json``.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    ``.csv`` uses a comma and ``.tsv`` a tab. ``.txt`` and ``.dat`` count tab, semicolon,
    comma, and vertical bar in the header outside double quotes: the semicolon wins over the
    quoted comma of ``"a,b"``, and the tie of one tab and one comma selects the tab, which
    leaves the header ``reference_id,x`` and so fails the exact-header check. A header with
    only spaces has no delimiter. A byte order mark and Windows line ends are removed. A blank
    cell gives ``None``, and numbers read as floats.

    Regression: a ``.tsv``, ``.txt``, or ``.dat`` batch table is rejected, or a semicolon
    table is split at commas.
    """
    path = tmp_path / ("table" + case.suffix)
    path.write_text(case.text, encoding="utf-8", newline="")
    if case.expected is None:
        with pytest.raises(ValueError):
            read_batch_cases(path, delimiter=case.delimiter)
        return
    cases = read_batch_cases(path, delimiter=case.delimiter)
    assert cases == tuple(
        BatchCase(identifier, reference, options, from_table=True)
        for identifier, reference, options in case.expected
    )


def test_explicit_delimiter_reads_a_semicolon_csv_and_is_rejected_for_workbooks(
    tmp_path: Path,
) -> None:
    """An explicit delimiter replaces the comma of ``.csv`` and fails for a workbook.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the tables.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Without the keyword, the semicolon table is one column per row, so the exact ``id`` and
    ``reference_id`` headers are missing. A workbook has no delimiter, so the keyword fails
    there. The delimiter is one character, and a number is not a delimiter.

    Regression: an explicit delimiter is ignored, or applied to a workbook.
    """
    path = tmp_path / "cases.csv"
    path.write_text("id;reference_id;seed\nA;;3\n", encoding="utf-8")
    assert read_batch_cases(path, delimiter=";") == (
        BatchCase("A", "", {"seed": 3.0}, from_table=True),
    )
    with pytest.raises(ValueError, match="exact id and reference_id"):
        read_batch_cases(path)
    workbook = _table(tmp_path, ".xlsx", [["id", "reference_id"], ["A", None]])
    with pytest.raises(
        ValueError,
        match=r"^delimiter applies only to delimited text tables \(\.csv, \.tsv, \.txt, \.dat\)$",
    ):
        read_batch_cases(workbook, delimiter=";")
    with pytest.raises(ValueError, match="one ASCII character"):
        read_batch_cases(path, delimiter="ab")
    with pytest.raises(TypeError, match="one-character string or None"):
        read_batch_cases(path, delimiter=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("suffix", [".xls", ".xlsb"])
def test_unsupported_batch_formats_name_the_conversion(tmp_path: Path, suffix: str) -> None:
    """A legacy or binary Excel workbook fails with the message that names the conversion.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    suffix : str
        Legacy ``.xls`` or binary ``.xlsb`` suffix.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The suffix decides before any file access, so the file does not need to exist.

    Regression: a legacy workbook fails with an unclear message.
    """
    with pytest.raises(ValueError) as raised:
        read_batch_cases(tmp_path / ("cases" + suffix))
    assert str(raised.value) == (
        "batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks "
        "(.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx"
    )


def test_excel_template_suffixes_read_as_workbooks(tmp_path: Path) -> None:
    """An Excel template (``.xltx``) batch table reads as a workbook.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the template.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A template uses the archive format of ``.xlsx``; OpenPyXL saves it with ``template=True``.

    Regression: a template workbook is rejected.
    """
    path = tmp_path / "cases.xltx"
    workbook = openpyxl.Workbook()
    try:
        workbook.active.append(["id", "reference_id", "seed"])
        workbook.active.append(["A", None, 3])
        workbook.template = True
        workbook.save(path)
    finally:
        workbook.close()
    assert read_batch_cases(path) == (BatchCase("A", "", {"seed": 3.0}, from_table=True),)


def _ods_text(text: str) -> str:
    """Return an OpenDocument text cell with one paragraph.

    Parameters
    ----------
    text : str
        Paragraph text.

    Returns
    -------
    str
        ``table:table-cell`` element text.
    """
    return (
        f'<table:table-cell office:value-type="string"><text:p>{text}</text:p></table:table-cell>'
    )


def _ods_number(value: str) -> str:
    """Return an OpenDocument float cell.

    Parameters
    ----------
    value : str
        Decimal text of ``office:value``.

    Returns
    -------
    str
        ``table:table-cell`` element text.
    """
    return f'<table:table-cell office:value-type="float" office:value="{value}"/>'


def _ods_batch_content(slack_b: str) -> str:
    """Return the ``content.xml`` of the OpenDocument batch table of the reference vector.

    Parameters
    ----------
    slack_b : str
        Cell element of ``trimming_slack`` in the row of case ``B``.

    Returns
    -------
    str
        Document text with the sheet ``Cases`` and a second sheet ``Notes``.
    """
    rows = (
        (
            _ods_text("id"),
            _ods_text("reference_id"),
            _ods_text("number_samples"),
            _ods_text("trimming_slack"),
        ),
        (_ods_text("A"), "<table:table-cell/>", _ods_number("100"), _ods_number("0.25")),
        (_ods_text("B"), _ods_text("A"), "<table:table-cell/>", slack_b),
    )
    cases = "".join(f"<table:table-row>{''.join(row)}</table:table-row>" for row in rows)
    return content_text(
        f'<table:table table:name="Cases">{cases}</table:table>'
        '<table:table table:name="Notes"><table:table-row>'
        f"{_ods_text('not read')}</table:table-row></table:table>"
    )


# The batch-table and batch-error-cell cases of G332-opendocument-readers.json.
_ODS_BATCH_CONTENT = _ods_batch_content(_ods_number("0.5"))
_ODS_BATCH_ERROR_CONTENT = _ods_batch_content(
    '<table:table-cell office:value-type="string" office:string-value="#DIV/0!" '
    'calcext:value-type="error"><text:p>#DIV/0!</text:p></table:table-cell>'
)


def test_opendocument_batch_tables_read_like_workbooks(tmp_path: Path) -> None:
    """An ``.ods`` batch table gives the cases of its first sheet; an error cell fails.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the archives.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The ``batch-table`` and ``batch-error-cell`` cases of ``G332-opendocument-readers.json``.
    The first sheet ``Cases`` holds the table; the second sheet ``Notes`` is not read. The
    parser gives every number as a float, so ``100`` is the option value ``100.0``, which the
    batch runner turns into the integer 100. A blank cell is no option value and a blank
    ``reference_id`` is no reference. An error result reads as an error cell, which fails with
    its coordinate, as in an ``.xlsx`` table.

    Regression: an ``.ods`` batch table is rejected, or an error result reads as text.
    """
    cases = read_batch_cases(write_opendocument(tmp_path / "cases.ods", _ODS_BATCH_CONTENT))
    assert cases == (
        BatchCase("A", "", {"number_samples": 100.0, "trimming_slack": 0.25}, from_table=True),
        BatchCase("B", "A", {"number_samples": None, "trimming_slack": 0.5}, from_table=True),
    )
    error = write_opendocument(tmp_path / "error.ods", _ODS_BATCH_ERROR_CONTENT)
    with pytest.raises(ValueError, match=r"batch worksheet cell D3 holds an error or date value"):
        read_batch_cases(error)


def test_batch_sso_returns_best_design_and_run_results() -> None:
    """One call retains solution spaces, metrics, traces, and processed cases.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents typed batches from losing aligned geometry, metrics, traces, or cases.
    """

    cases = (
        BatchCase(
            "small",
            "",
            {
                "number_samples": 10,
                "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 1,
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
    """A misspelled or unsupported option raises a focused error.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unsupported batch optimization options from silently becoming no-ops.
    """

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
    """Blank inheritance does not suppress validation of unknown option names.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents blank unknown options from bypassing validation before factory work.
    """

    class Evaluator:
        """Provide a valid model interface with no allowed work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject unexpected model work for invalid options.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Never:
        """Reject any evaluator construction before complete option validation.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options. Unused
            by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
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
    """Validate all options and identify the invalid case before model evaluation.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid later options from starting work or losing the case identity.
    """

    class ControlledEvaluator:
        """Provide the required model interface without allowing expensive execution."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if invalid options reach model work.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError(f"unexpected model rows {len(samples)}")

    def unexpected_factory(case: BatchCase) -> Never:
        """Fail if later invalid options allow any case construction.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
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
    """An invalid later case prevents all model and factory work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents typed streaming from creating evaluators before validating all options.
    """
    created = []

    def factory(case: BatchCase) -> AcceptedEvaluator:
        """Record factory execution if preflight incorrectly permits it.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options.

        Returns
        -------
        AcceptedEvaluator
            Fresh controlled evaluator configured from the stated factory identity or case
            options.
        """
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
    """Typed batch workflows inherit blanks and use explicit infinity for unlimited caps.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents blanks from erasing caps or explicit infinity from staying bounded.
    """

    class Evaluator:
        """Provide the model interface without performing model work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject unexpected model evaluations in this test of configuration only.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError("unexpected model evaluation")

    def optimizer(
        evaluator: DesignEvaluator | None,
        initial: Box | FloatArray,
        bounds: Box,
        *,
        options: BoxSsoOptions,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Expose the effective cap through a tiny result accepted by the interface.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        initial : Box | FloatArray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        bounds : Box
            Finite box defining the controlled design domain.
        options : BoxSsoOptions
            Resolved typed box options whose effective caps or execution settings are observed.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.

        Returns
        -------
        SimpleNamespace
            Minimal result containing the supplied candidate bounds and, when requested, its
            effective evaluation cap.
        """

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


def _recording_box_optimizer(
    seen: list[BoxSsoOptions],
) -> Callable[..., SimpleNamespace]:
    """Return a box optimizer stand-in that records its options and performs no model work.

    Parameters
    ----------
    seen : list
        Mutable collection receiving the options actually passed to each optimizer call.

    Returns
    -------
    callable
        Optimizer callback that appends its resolved BoxSsoOptions to seen, returns the
        supplied bounds as candidate_box, and performs no model work.
    """

    def optimizer(
        evaluator: DesignEvaluator | None,
        initial: Box | FloatArray,
        bounds: Box,
        *,
        options: BoxSsoOptions,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Record the executed options and return the bounds as the solution box.

        Parameters
        ----------
        evaluator : DesignEvaluator | None
            Controlled design evaluator supplied by batch execution. Unused by this callback.
        initial : Box | FloatArray
            Finite initial design vector supplied by the selected workflow. Unused by this
            callback.
        bounds : Box
            Finite box defining the controlled design domain.
        options : BoxSsoOptions
            Resolved typed box options whose effective caps or execution settings are observed.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.

        Returns
        -------
        SimpleNamespace
            Minimal result containing the supplied candidate bounds and, when requested, its
            effective evaluation cap.
        """
        del evaluator, initial, rng
        seen.append(options)
        return SimpleNamespace(candidate_box=bounds)

    return optimizer


def test_case_limits_scale_schedules_cap_limits_and_record_executed_options() -> None:
    """One common factor scales every phase sample count; caps bound iterations and rows.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents case limits from distorting relative schedules or hiding executed options.

    The largest declared count is 400. The sample limit 100 therefore gives the factor 0.25
    for every case: 400 becomes 100, 200 becomes 50, 10 becomes 2, and 40 becomes 10. The
    iteration cap 3 limits each resolved phase limit of 20. The evaluation cap 500 limits
    the declared 1000 and the unlimited case. Both cases change, so one warning names them.
    Metrics-only streaming still records the executed options.
    """
    seen: list[BoxSsoOptions] = []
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
    """A sample limit of one makes the 2-row and 4-row cases execute one row per batch.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents equal settings after case limiting from being reported as distinct work.
    """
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
    """Limits are typed records with a positive sample count and nonnegative caps.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed case-limit records from reaching typed batch execution.
    """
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
    """An empty solution space optimization (SSO) batch returns aligned empty output arrays
    without model or factory work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents empty typed batches from doing model work or losing output channels.
    """

    class Evaluator:
        """Expose the required model interface while rejecting unexpected work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject any model call from an empty case sequence.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Never:
        """Reject any factory call from an empty case sequence.

        Parameters
        ----------
        case : BatchCase
            Batch case containing its identity, reference identity, and runner options. Unused
            by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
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
    """Discarding traces preserves metrics and final geometry under matched RNG starts.

    Parameters
    ----------
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents discarded traces from changing metrics, geometry, or random starts.
    """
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
    """Identify the failing case at every typed execution boundary without replacing its error.

    Parameters
    ----------
    stage : str
        Injected failure stage selected by pytest.
    component : bool
        Whether to exercise the component workflow instead of the box workflow.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents wrappers from replacing the original error or losing case context.
    """
    error = RuntimeError("controlled collaborator failure")

    def fail(*args: object, **kwargs: object) -> Never:
        """Raise the owned sentinel error from a selected injected collaborator.

        Parameters
        ----------
        *args : object
            Positional arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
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
    """Named option values control each independent trace-retention flag.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents callback payload binding from coupling independent trace-retention flags.
    """

    def measure(box: Box, fraction: float, *, scale: float) -> float:
        """Multiply geometric box volume by the accepted fraction and configured scale.

        Parameters
        ----------
        box : Box
            Finite box defining the coordinate bounds of the controlled geometry.
        fraction : float
            Accepted sample fraction in [0, 1] used to weight the box measure.
        scale : float
            Finite coordinate or objective scale used by the controlled numerical fixture.

        Returns
        -------
        float
            Nonnegative scalar scale * fraction * product(box.lengths). The fixture uses
            positive scale and fraction in [0, 1].
        """
        return float(scale * fraction * np.prod(box.lengths))

    options = sso_stochastic_options(
        "box",
        {
            "measure": measure,
            "measure_options": {"scale": 3.0},
            "save_design_score": True,
            "save_candidate_box_before_trim": True,
            "logging_level": "debug",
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
    """Options without an explicit function configure the built-in configured function.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents callback options from being ignored when built-in functions are selected.
    """

    box_options = sso_stochastic_options(
        "box",
        {
            "measure_options": {"weight": [2.0, 1.0]},
            "trimmer_options": {
                "slack": 0.0,
                "passes": "single",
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
            "cut_cost_options": {"selection_criteria": ["NumberExclude", "NumberInsideViable"]},
            "candidate_factories": partial(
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
        ("box", "trimmer_options", {"maximum_passes": 3}, "maximum_trimming_passes"),
        (
            "component",
            "candidate_sampler_options",
            {"maximum_evaluations": 5},
            "maximum_sampler_evaluations",
        ),
        (
            "component",
            "candidate_sampler_options",
            {"maximum_padding": 2},
            "maximum_padding",
        ),
        (
            "component",
            "trimmer_options",
            {"geometry_work": GeometryWorkPolicy(maximum_cells=30)},
            "geometry_work",
        ),
        (
            "component",
            "trimmer_options",
            {"retain_diagnostics": True},
            "save_trimming_diagnostics",
        ),
        ("component", "trimmer_options", {"controls": None}, "controls"),
        ("box", "sampler_options", {"rng": 3}, "rng"),
    ],
)
def test_batch_callback_options_reject_values_that_the_workflow_passes(
    solution_space_type: str, options_name: str, options: dict[str, object], key: str
) -> None:
    """Caps and the random generator reach callbacks only through the workflow.

    Parameters
    ----------
    solution_space_type : str
        Box or component option-facade selector.
    options_name : str
        Callback-options field containing a forbidden workflow-owned keyword.
    options : dict
        Keyword options forwarded to the selected controlled collaborator.
    key : str
        Name that the configuration error must identify: the keyword or the SSO option to set.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents callback payloads from overriding workflow-owned work controls.
    """
    with pytest.raises(ValueError, match=key):
        sso_stochastic_options(solution_space_type, {options_name: options})


def test_trimming_orderer_options_select_the_order_mode() -> None:
    """A name/value option list selects the requested trimming-order mode.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a bound order mode from choosing the wrong trimming direction.
    """

    options = sso_stochastic_options(
        "box",
        {"trimming_orderer_options": ("mode", "score-ascending")},
    )
    assert isinstance(options, BoxSsoOptions)
    assert options.trimming_orderer is not None
    order = options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(order, np.array([[0], [1]]))

    both_options = sso_stochastic_options(
        "box",
        {"trimming_orderer_options": ("mode", "score-ascending-then-descending")},
    )
    assert isinstance(both_options, BoxSsoOptions)
    assert both_options.trimming_orderer is not None
    both_order = both_options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(both_order, np.array([[0, 1], [1, 0]]))


@pytest.mark.parametrize(
    ("spelling", "expected"),
    [
        ("score-ascending", TrimmingOrderMode.SCORE_ASCENDING),
        ("score-descending", TrimmingOrderMode.SCORE_DESCENDING),
        ("score-ascending-then-descending", TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING),
    ],
)
def test_batch_options_read_the_score_order_names(
    spelling: str, expected: TrimmingOrderMode
) -> None:
    """Batch settings select a score order by its one name.

    Parameters
    ----------
    spelling : str
        Score-order name read from a batch option.
    expected : TrimmingOrderMode
        Trimming-order member with that value.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a batch setting from losing its order, or from accepting a removed name.
    """
    translated = sso_stochastic_options("box", {"trimming_orderer_options": {"mode": spelling}})
    assert translated.trimming_orderer is not None
    order = translated.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(
        order, trimming_order(np.array([True, True]), np.array([1.0, 2.0]), mode=expected)
    )
    with pytest.raises(ValueError, match="both"):
        sso_stochastic_options("box", {"trimming_orderer_options": {"mode": "both"}})


def test_box_iteration_retains_only_requested_trace_fields() -> None:
    """One save flag does not retain neighbouring labels or geometry.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents one box trace flag from retaining unrelated labels or geometry.
    """

    class MetadataEvaluator:
        """Return unit-circle deficits and marker metadata to check retained batch evaluations."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return squared-radius deficits and the constant metadata marker seven.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                One performance column sum(samples**2, axis=1) - 1, no physical requirements, and
                metadata {'marker': 7}.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.sum(samples**2, axis=1, keepdims=True) - 1.0,
                np.empty((samples.shape[0], 0)),
                {"marker": 7},
            )

    options = sso_stochastic_options(
        "box",
        {
            "number_samples": 4,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "adaptive_growth": False,
            "save_evaluation_metadata": True,
            "save_design_score": True,
            "save_is_physically_feasible": True,
            "save_candidate_box_before_trim": True,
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
    assert record.evaluation_metadata == {"marker": 7}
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
    """Component before/after boxes, regions, and padding use separate flags.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents component trace flags from coupling independent geometry fields.
    """

    options = sso_stochastic_options(
        "component",
        {
            "number_samples": 8,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "adaptive_growth": False,
            "use_padding": False,
            "save_padding_samples": True,
            "save_sampling_box_before_trim": True,
            "save_candidate_regions_after_trim": True,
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
    """Named factories produce independently configured component geometry.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents per-component factories from sharing or ignoring local seed configuration.
    """

    class LowerSeedRegion(PlanarRegion):
        """Choose a controlled lower-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the retained domain with the fixed local seed.

            Parameters
            ----------
            initial_box : Box
                Finite initial component box supplied by the workflow. Unused by this callback.

            Returns
            -------
            PlanarRegion
                Planar region with the stated box, cuts, and definition evidence.
            """

            del initial_box
            return super().initialize_from_box(Box([0.1], [0.3]))

    class UpperSeedRegion(PlanarRegion):
        """Choose a controlled upper-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the retained domain with the fixed local seed.

            Parameters
            ----------
            initial_box : Box
                Finite initial component box supplied by the workflow. Unused by this callback.

            Returns
            -------
            PlanarRegion
                Planar region with the stated box, cuts, and definition evidence.
            """

            del initial_box
            return super().initialize_from_box(Box([0.7], [0.9]))

    options = sso_stochastic_options(
        "component",
        {
            "candidate_factories": (LowerSeedRegion, UpperSeedRegion),
            "maximum_exploration_iterations": 0,
            "maximum_consolidation_iterations": 0,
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


def test_component_padding_sampler_also_drives_the_candidate_sampler() -> None:
    """Component interface routes the padding sampler through padding and candidates.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents padding sampler options from being dropped by either sampler.
    """

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        offset: float,
    ) -> np.ndarray:
        """Repeat the point at the configured fractional offset within each box coordinate.

        Parameters
        ----------
        box : Box
            Finite box defining the coordinate bounds of the controlled geometry.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        offset : float
            Finite fractional offset within each coordinate interval; controlled cases use 0.25
            or 0.4.

        Returns
        -------
        numpy.ndarray
            Design matrix whose rows and coordinate values follow the controlled sampling rule
            stated above.
        """
        del rng
        return np.broadcast_to(box.lower + offset * box.lengths, (count, box.dimension))

    options = sso_stochastic_options(
        "component",
        {
            "padding_sampler": sampler,
            "padding_sampler_options": {"offset": 0.25},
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

    reversed_options = sso_stochastic_options(
        "component",
        {
            "candidate_sampler_options": {},
            "padding_sampler_options": {"offset": 0.4},
            "padding_sampler": sampler,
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
    """Candidate sampler options set the keywords of the hit-and-run sampler.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents bound line-search settings from missing hit-and-run parameters.

    A zero refinement count is invalid, so the error that names boundary_refinement_steps
    shows that the value arrived.
    """

    regions = (PlanarRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]]),)
    layout = ComponentLayout((np.array([0]),), 1)

    def configured(steps: int) -> ComponentSsoOptions:
        """Bind hit-and-run options with the supplied line-search refinement steps.

        Parameters
        ----------
        steps : int
            Hit-and-run boundary-refinement count.

        Returns
        -------
        ComponentSsoOptions
            Typed component options containing the bound hit-and-run controls.
        """
        options = sso_stochastic_options(
            "component",
            {
                "candidate_sampler": sample_set_hit_and_run,
                "candidate_sampler_options": {
                    "number_candidate_samples": 4,
                    "steps_per_sample": 2,
                    "boundary_refinement_steps": steps,
                },
            },
        )
        assert isinstance(options, ComponentSsoOptions)
        return options

    sampler = configured(4).candidate_sampler
    assert sampler is not None
    sampled = sampler(regions, layout, 2, np.random.default_rng(5))
    assert regions[0].classify(sampled.samples).is_inside.all()
    invalid = configured(0).candidate_sampler
    assert invalid is not None
    with pytest.raises(ValueError, match="boundary_refinement_steps"):
        invalid(regions, layout, 2, np.random.default_rng(5))


@pytest.mark.parametrize(
    "column", ["NumberSamplesPerIteration", "MaxEvaluations", "Number_Samples", "use_padding"]
)
@pytest.mark.parametrize("cell", ["3", ""])
def test_batch_table_rejects_a_column_that_names_no_option(
    tmp_path: Path, column: str, cell: str
) -> None:
    """A column that is not an exact option field name raises an error, blank cell or not.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the table.
    column : str
        Column name that the box option record does not define: a CamelCase name, a name in
        another letter case, or a field of the component record.
    cell : str
        Cell text of the case; the empty text is a blank cell.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a misspelled or foreign column from being ignored instead of failing,
    for example because its cell is blank.
    """
    path = tmp_path / "batch.csv"
    path.write_text(f"id,reference_id,{column}\ncase,,{cell}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=column):
        batch_sso_stochastic_analysis(
            path, BatchEvaluator(), np.zeros(2), -np.ones(2), np.ones(2), rng=1
        )


def test_batch_table_cells_reach_the_option_fields_of_the_executed_run(tmp_path: Path) -> None:
    """Field-name columns and the table cell rules set the options that a case executes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the table.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a table cell from losing its meaning between the file and the run.

    The cells cover each cell rule. ``4`` is a whole number, so it becomes the integer count.
    ``[4 6]`` is a one-row matrix, so it becomes the schedule ``(4, 6)``. The one-row cell ``{3,5}``
    is a vector too, also after the case stores it as a read-only tuple. ``[]`` replaces the
    fixed evaluation cap 7 with ``None`` ("no limit"), unlike a blank cell, which inherits 7.
    ``true`` sets one save flag. ``{'mode','score-ascending'}`` is a one-row name-value cell
    that binds the keyword ``mode`` of the trimming orderer. With scores 1 and 2, the ascending
    order visits row 0 first.
    """
    path = tmp_path / "batch.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "reference_id",
                "number_samples",
                "exploration_samples",
                "consolidation_samples",
                "maximum_exploration_iterations",
                "maximum_consolidation_iterations",
                "maximum_function_evaluations",
                "apply_leanness",
                "trimming_passes",
                "save_design_score",
                "trimming_orderer_options",
            ]
        )
        writer.writerow(
            [
                "case",
                "",
                "4",
                "[4 6]",
                "{3,5}",
                "1",
                "0",
                "[]",
                "end-only",
                "single",
                "true",
                "{'mode','score-ascending'}",
            ]
        )
        writer.writerow(["inherits", "case", "4", "", "", "1", "0", "", "", "", "", ""])
    runs = list(
        iter_batch_sso_stochastic_analysis(
            path,
            BatchEvaluator(),
            np.zeros(2),
            -np.ones(2),
            np.ones(2),
            fixed_options={"maximum_function_evaluations": 7},
            rng=1,
        )
    )
    options = runs[0].executed_options
    assert isinstance(options, BoxSsoOptions)
    assert options.number_samples == 4
    assert options.exploration_samples == (4, 6)
    assert options.consolidation_samples == (3, 5)
    assert options.maximum_function_evaluations is None
    assert runs[1].executed_options.maximum_function_evaluations == 7
    assert options.apply_leanness is LeannessPolicy.END_ONLY
    assert options.trimming_passes is TrimmingPasses.SINGLE
    assert options.save_design_score
    assert not options.save_is_useful
    assert options.trimming_orderer is not None
    order = options.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(order, np.array([[0], [1]]))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("requirement_space", "omega 2"),
        ("apply_leanness", "endonly"),
        ("growth_rate", np.empty((0, 0))),
    ],
)
def test_batch_option_values_must_name_a_setting(name: str, value: object) -> None:
    """An enumerated text that names no setting, or ``[]`` for a required value, fails.

    Parameters
    ----------
    name : str
        Option field name.
    value : object
        Parsed cell value: enumeration text with a space or without its hyphen, or the empty
        matrix ``[]`` for a field that has no ``None`` setting.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The choice-name rule folds ASCII letter case and reads ``_`` as ``-`` only, so a space or
    a missing hyphen still names no setting.

    Regression: Prevents a near-miss or empty cell from selecting a setting that the table
    does not state, and an error that does not name the option.
    """
    with pytest.raises(ValueError, match=name):
        sso_stochastic_options("box", {name: value})


def test_growth_adaptation_text_selects_the_built_in_policy() -> None:
    """The text of a growth policy selects the built-in function; other values fail.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The texts ``linear``, ``volume``, and ``volume-conservative`` are the DesignOptRs names of
    the three policies. ``[]`` selects the default volume policy, which is ``None``. The names
    follow the choice-name rule, so ``Volume_Conservative`` names a policy and
    ``volume conservative`` names none.

    Regression: A text policy name passed validation and failed only at the first growth
    update, so the same table cell selected a policy in DesignOptRs and failed mid-run in
    DesignOptPy.
    """
    options = sso_stochastic_options("box", growth_adaptation="volume-conservative")
    assert options.growth_adaptation is growth_rate_adaptation_volume_conservative
    assert (
        sso_stochastic_options("box", growth_adaptation="Volume_Conservative").growth_adaptation
        is growth_rate_adaptation_volume_conservative
    )
    with pytest.raises(ValueError, match="volume-conservative"):
        sso_stochastic_options("box", growth_adaptation="volume conservative")
    assert (
        sso_stochastic_options("box", growth_adaptation=np.empty((0, 0))).growth_adaptation is None
    )
    with pytest.raises(TypeError, match="growth_adaptation must be callable or None"):
        BoxSsoOptions(growth_adaptation=5)  # type: ignore[arg-type]


def test_candidate_sampler_caps_follow_the_shared_rules() -> None:
    """``Inf`` for the refill size means no cap, and ``Inf`` for the batch count fails early.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The table cells pass through the spreadsheet literal grammar, as in a batch table. A
    one-iteration component run then uses the configured candidate sampler.

    Regression: ``Inf`` for ``maximum_refill_batch_size`` failed at the first sampler call,
    although DesignOptRs reads it as no cap; and ``Inf`` for ``maximum_batches`` failed only at
    run time instead of when the options were built; and a repeated name was checked before
    the later value replaced it, so ``{'maximum_batches',Inf,'maximum_batches',5}`` failed.
    """
    options = sso_stochastic_options(
        "component",
        {
            "number_samples": 8,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "adaptive_growth": False,
            "candidate_sampler_options": parse_spreadsheet_value(
                "{'maximum_batches',5,'maximum_refill_batch_size',Inf}"
            ),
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
    assert len(result.iterations) == 1
    with pytest.raises(ValueError, match="maximum_batches"):
        sso_stochastic_options(
            "component",
            candidate_sampler_options=parse_spreadsheet_value("{'maximum_batches',Inf}"),
        )
    sso_stochastic_options(
        "component",
        candidate_sampler_options=parse_spreadsheet_value(
            "{'maximum_batches',Inf,'maximum_batches',5}"
        ),
    )
    with pytest.raises(ValueError, match="maximum_batches"):
        sso_stochastic_options(
            "component",
            candidate_sampler_options=parse_spreadsheet_value(
                "{'maximum_batches',5,'maximum_batches',Inf}"
            ),
        )


def test_workbook_table_reads_its_first_sheet_not_the_saved_active_sheet(tmp_path: Path) -> None:
    """A workbook saved with another active sheet still gives the cases of its first sheet.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a saved window state from choosing the study cases.
    """
    workbook = openpyxl.Workbook()
    workbook.active.append(["id", "reference_id"])
    workbook.active.append(["first", ""])
    other = workbook.create_sheet("Other")
    other.append(["id", "reference_id"])
    other.append(["second", ""])
    workbook.active = 1
    path = tmp_path / "batch.xlsx"
    workbook.save(path)
    assert [case.id for case in read_batch_cases(path)] == ["first"]


def test_workbook_table_applies_the_sheet_limits_to_its_first_sheet_only(tmp_path: Path) -> None:
    """A large unread sheet does not block the table; the read sheet keeps its limits.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The first sheet holds 2 rows and the unread second sheet 20 rows. A limit of 5 rows
    accepts the first sheet, so the table reads. A limit of 1 row rejects the first sheet.

    Regression: Prevents a sheet that the batch reader never reads from rejecting the table,
    and the first sheet from losing its limits.
    """
    workbook = openpyxl.Workbook()
    workbook.active.append(["id", "reference_id"])
    workbook.active.append(["first", ""])
    notes = workbook.create_sheet("Notes")
    for row in range(20):
        notes.append([row])
    path = tmp_path / "batch.xlsx"
    workbook.save(path)
    assert [case.id for case in read_batch_cases(path, limits=InputLimits(maximum_rows=5))] == [
        "first"
    ]
    with pytest.raises(ValueError, match="maximum_rows"):
        read_batch_cases(path, limits=InputLimits(maximum_rows=1))


def test_parsed_table_cases_run_like_a_table_path(tmp_path: Path) -> None:
    """Cases from ``read_batch_cases`` run with the table cell rules, as a table path does.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that holds the table.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents parsed cases from losing the cell rules of a table path.
    """
    path = _table(
        tmp_path,
        ".csv",
        [
            ["id", "reference_id", "number_samples", "maximum_exploration_iterations"],
            ["only", "", 4, 1],
        ],
    )
    result = batch_sso_stochastic_analysis(
        read_batch_cases(path),
        BatchEvaluator(),
        np.array([0.0, 0.0]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        rng=7,
    )
    assert len(result.metrics) == 1


def test_component_measure_options_are_a_field_not_callback_keywords() -> None:
    """A component ``measure_options`` entry sets the measure policy field.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    ``measure`` names a configured box function, so a name ``<field>_options`` usually binds
    keywords to that function. ``measure_options`` is also a field of the component options
    record, and a field takes precedence over the keyword rule. A box record has no such
    field, so there the name keeps binding keywords to the box ``measure`` function.

    Regression: the batch reader rejects the component measure policy.
    """
    options = sso_stochastic_options("component", measure_options=MeasureOptions(seed=3))
    assert isinstance(options, ComponentSsoOptions)
    assert options.measure_options.seed == 3
