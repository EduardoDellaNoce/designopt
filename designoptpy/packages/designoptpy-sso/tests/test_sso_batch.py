# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test batch case tables, batch execution, and the SSO batch option facade."""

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
        """Return the unit-circle deficit ``sum(samples**2) - 1`` and no physical requirements."""

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


class MinimalEvaluator:
    """Small valid evaluator used to verify batch-factory input and result rules."""

    def __init__(self, marker: str) -> None:
        """Store the marker that the evaluator returns as metadata."""
        self.marker = marker

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied performance requirement and ``self.marker`` as metadata."""

        return DesignEvaluation(
            -np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
            self.marker,
        )


def _runner(*, evaluator: MinimalEvaluator, rng: np.random.Generator) -> str:
    """Return the evaluator marker, which shows the evaluator that the run used."""

    del rng
    return evaluator.marker


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Return a satisfied performance requirement for every design."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class AcceptedEvaluator:
    """Supply the public evaluator protocol for batch fixtures."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied performance requirement for every design."""
        return accepted(samples)


def test_batch_preflight_rejects_missing_references() -> None:
    """A missing reference ID fails before any case runs."""

    def runner(**kwargs: object) -> Never:
        """Fail if invalid case metadata reaches execution."""
        raise AssertionError("runner should not run")

    with pytest.raises(ValueError, match="reference_id"):
        run_batch((BatchCase("case", "missing", {}),), runner)


def test_invalid_case_sequence_is_rejected_before_runner() -> None:
    """An invalid later case record fails before the runner does any work."""

    def forbidden_runner(**kwargs: object) -> Never:
        """Fail if initial validation permits a partial run."""
        raise AssertionError("runner was called for an invalid case sequence")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match=r"cases\[1\]"):
        run_batch([cases[0], object()], forbidden_runner)  # type: ignore[list-item]


def test_batch_option_names_must_be_strings() -> None:
    """A non-string option name fails when the batch case is constructed."""

    with pytest.raises(TypeError, match="strings"):
        BatchCase("bad", "", {1: True})  # type: ignore[dict-item]


def test_empty_batch_runs_return_empty_results_without_work() -> None:
    """An empty case sequence returns empty results without runner work."""

    def runner(**kwargs: object) -> Never:
        """Reject unexpected work for the empty batch."""
        raise AssertionError("unexpected runner")

    assert run_batch((), runner).runs == ()


def test_blank_case_option_inherits_fixed_runner_policy() -> None:
    """A blank cell inherits the fixed runner cap, and a nonblank cell overrides it."""

    def runner(
        *,
        evaluator: DesignEvaluator | None,
        rng: np.random.Generator,
        maximum_function_evaluations: int,
    ) -> int:
        """Return the effective evaluation cap after fixed and case options merge."""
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
    """Batch results with nested arrays compare by value and hold read-only arrays."""
    left = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    right = BatchResult(
        (BatchRun(BatchCase("case", "", {"weights": np.array([1, 2])}), np.array([3, 4])),)
    )
    assert left == right
    assert not left.runs[0].result.flags.writeable


def test_batch_entropy_seed_is_paired_across_cases() -> None:
    """Unseeded batch cases start from one shared random generator state."""

    def runner(*, evaluator: DesignEvaluator | None, rng: np.random.Generator) -> np.ndarray:
        """Return a uniform draw of the case generator."""
        return rng.uniform(size=4)

    result = run_batch((BatchCase("base", "", {}), BatchCase("other", "base", {})), runner)
    np.testing.assert_allclose(result.runs[0].result, result.runs[1].result, atol=1e-12)


def test_generic_stream_delivers_completed_cases_with_matched_random_starts() -> None:
    """A batch stream runs one case per step, with matched random generator starts."""
    executed = []

    def runner(
        *, evaluator: DesignEvaluator | None, rng: np.random.Generator, scale: float
    ) -> FloatArray:
        """Record the case scale and return a scaled uniform draw."""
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
    """A stream keeps a delivered result when a later runner fails, and notes the failing case."""
    error = RuntimeError("controlled runner failure")

    def runner(*, evaluator: DesignEvaluator | None, rng: np.random.Generator, fail: bool) -> int:
        """Return four, or raise the captured error when ``fail`` is true."""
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
    """Worker threads give the serial records in input order and raise the earliest failure."""
    import time

    def runner(
        *, evaluator: DesignEvaluator | None, rng: np.random.Generator, delay: float, fail: bool
    ) -> float:
        """Wait ``delay`` seconds, then draw one value or fail."""
        del evaluator
        time.sleep(delay)
        if fail:
            raise RuntimeError(f"failure after {delay}")
        return float(rng.random())

    # Case 0 sleeps, so a later case finishes first; records must still arrive in order.
    cases = tuple(
        BatchCase(f"case{index}", "", {"delay": 0.05 if index == 0 else 0.0, "fail": False})
        for index in range(4)
    )
    serial = [run.result for run in iter_batch(cases, runner, rng=3)]
    threaded = list(iter_batch(cases, runner, rng=3, workers=3))
    assert [run.case for run in threaded] == list(cases)
    assert [run.result for run in threaded] == serial
    # Two cases fail; the earlier one in input order must raise, although it ends later.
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
    """Parallel SSO cases require an evaluator factory and then give the serial results."""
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
    # A shared evaluator can keep state, so workers without a factory fail before work.
    with pytest.raises(ValueError, match="evaluator_factory"):
        next(iter_batch_sso_stochastic_analysis(cases, *arguments, rng=4, workers=2))
    # With a factory, each case has its own evaluator and generator copy, as in serial.
    serial = batch_sso_stochastic_analysis(cases, *arguments, rng=4)
    threaded = batch_sso_stochastic_analysis(
        cases, *arguments, rng=4, workers=2, evaluator_factory=lambda case: BatchEvaluator()
    )
    assert threaded.cases == serial.cases
    for expected, observed in zip(serial.solution_spaces, threaded.solution_spaces, strict=True):
        np.testing.assert_array_equal(observed.as_array(), expected.as_array())


def test_factory_that_ignores_the_case_creates_one_evaluator_per_case() -> None:
    """A factory that ignores case data still creates one evaluator per case."""

    calls = 0

    def factory(_case: BatchCase) -> MinimalEvaluator:
        """Create an evaluator with a new sequential marker for each call."""
        nonlocal calls
        calls += 1
        return MinimalEvaluator(f"factory-{calls}")

    cases = (BatchCase("one", "", {}), BatchCase("two", "", {}))
    result = run_batch(cases, _runner, evaluator_factory=factory)
    assert [run.result for run in result.runs] == ["factory-1", "factory-2"]


def test_case_aware_factory_creates_independent_evaluator_configuration() -> None:
    """A case-aware factory configures each case evaluator independently."""
    cases = (BatchCase("low", "", {"value": -2.0}), BatchCase("high", "", {"value": -4.0}))

    class ConstantEvaluator:
        """Return the response configured independently by the factory."""

        def __init__(self, value: float) -> None:
            """Store the constant performance deficit."""
            self.value = value

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the configured deficit for every design."""
            return DesignEvaluation(
                np.full((len(samples), 1), self.value), np.empty((len(samples), 0))
            )

    def factory(case: BatchCase) -> ConstantEvaluator:
        """Create an evaluator from the ``value`` option of the case."""
        return ConstantEvaluator(case.options["value"])

    def runner(*, evaluator: ConstantEvaluator, rng: np.random.Generator, value: float) -> float:
        """Return the evaluator deficit at the design ``[[0.5]]``."""
        del rng, value
        return float(evaluator.evaluate(np.array([[0.5]])).performance_deficit[0, 0])

    result = run_batch(cases, runner, evaluator_factory=factory, rng=3)
    np.testing.assert_allclose([run.result for run in result.runs], [-2.0, -4.0], atol=1e-12)


def test_factory_output_and_case_sequences_are_validated_before_running() -> None:
    """Factory output that is not a design evaluator fails before the runner starts."""

    def forbidden_runner(**kwargs: object) -> Never:
        """Fail if invalid factory output reaches the runner."""
        raise AssertionError("runner received an invalid evaluator")

    cases = (BatchCase("one", "", {}),)
    with pytest.raises(TypeError, match="DesignEvaluator"):
        run_batch(cases, forbidden_runner, evaluator_factory=lambda _case: object())


def test_factory_internal_failure_propagates_unchanged() -> None:
    """An error raised inside the factory body propagates unchanged."""

    class FactoryFailureError(RuntimeError):
        """Owned controlled test example diagnostic for a factory body failure."""

    def failed_factory(case: BatchCase) -> Never:
        """Raise a controlled error from the factory body."""
        del case
        raise FactoryFailureError("controlled factory body")

    with pytest.raises(FactoryFailureError):
        run_batch(
            [BatchCase("case", "", {})], lambda **kwargs: None, evaluator_factory=failed_factory
        )


def _table(tmp_path: Path, suffix: str, rows: list[list[str | float | int | bool | None]]) -> Path:
    """Write header-inclusive rows as a ``.csv`` table or an ``.xlsx`` workbook."""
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
    """Table cells parse as literals; an expression cell stays text and never runs."""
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
    """The exact ``id`` and ``reference_id`` columns set case identity, not runner options."""
    path = tmp_path / "batch.csv"
    path.write_text("id,reference_id,seed,grid\na,r,3,true\n", encoding="utf-8")
    cases = read_batch_cases(path)
    assert cases == (BatchCase("a", "r", {"seed": 3, "grid": True}, from_table=True),)


def test_batch_csv_resource_limits(tmp_path: Path) -> None:
    """Batch tables reject row and cell-text overflow before case parsing."""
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
    """CSV and workbook tables enforce the same literal element and depth limits."""
    path = _table(tmp_path, suffix, [["id", "reference_id", "Vector"], ["case", "", literal]])
    with pytest.raises(ValueError, match=token):
        read_batch_cases(path, limits=limits)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("identifier", [None, "   "])
def test_blank_case_ids_reject_with_source_row(
    tmp_path: Path, suffix: str, identifier: str | None
) -> None:
    """A blank or missing case ID fails with its source row."""
    path = _table(tmp_path, suffix, [["id", "reference_id"], [identifier, ""]])
    with pytest.raises(ValueError, match=r"row 2.*id"):
        read_batch_cases(path)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_numeric_ids_and_text_ids_normalize_predictably(tmp_path: Path, suffix: str) -> None:
    """Numeric IDs become decimal text, and text IDs lose surrounding whitespace."""
    path = _table(tmp_path, suffix, [["id", "reference_id"], [12, ""], [" case ", " 12 "]])
    cases = read_batch_cases(path)
    assert cases[0].id == "12" and cases[1].id == "case" and cases[1].reference_id == "12"


def test_identifier_and_header_cells_follow_the_shared_text_rule(tmp_path: Path) -> None:
    """Workbook IDs use the shortest decimal text; Boolean IDs and non-text headers fail."""
    (case,) = read_batch_cases(_table(tmp_path, ".xlsx", [["id", "reference_id"], [1e-7, None]]))
    # The shortest decimal text without an exponent, as in DesignOptRs; not "1e-07".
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
    """CSV and workbook tables apply the same header-inclusive row and cell caps."""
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
    """One delimited-text batch table; ``expected`` is ``None`` when the read must fail."""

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
    # Windows line ends are removed.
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
    # A tab-comma tie selects the tab, so the header "reference_id,x" fails.
    _DelimitedCase("txt-tie-tab-before-comma", ".txt", None, "id\treference_id,x\nA\tB,1\n", None),
    # The semicolon wins over the quoted comma of "a,b".
    _DelimitedCase(
        "txt-quoted-comma",
        ".txt",
        None,
        '"a,b";id;reference_id\n1;A;\n',
        (("A", "", {"a,b": 1.0}),),
    ),
    # A blank cell gives None, and numbers read as floats.
    _DelimitedCase(
        "txt-blank-option",
        ".txt",
        None,
        "id;reference_id;number_samples;trimming_slack\nA;;;0.5\n",
        (("A", "", {"number_samples": None, "trimming_slack": 0.5}),),
    ),
    # A header with only spaces has no delimiter.
    _DelimitedCase("txt-no-delimiter", ".txt", None, "id reference_id\nA \n", None),
    _DelimitedCase(
        "csv-explicit-semicolon",
        ".csv",
        ";",
        "id;reference_id;number_samples\nA;;100\n",
        (("A", "", {"number_samples": 100.0}),),
    ),
    # The byte order mark is removed.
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
    """A delimited table reads with the delimiter of its suffix, its header, or the keyword."""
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
    """An explicit delimiter replaces the comma of ``.csv`` and fails for a workbook."""
    path = tmp_path / "cases.csv"
    path.write_text("id;reference_id;seed\nA;;3\n", encoding="utf-8")
    assert read_batch_cases(path, delimiter=";") == (
        BatchCase("A", "", {"seed": 3.0}, from_table=True),
    )
    # Without the keyword, the comma rule reads one column, so the exact headers are missing.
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
    """A legacy or binary Excel workbook fails with a message that names the conversion."""
    # The suffix decides before any file access, so the file does not need to exist.
    with pytest.raises(ValueError) as raised:
        read_batch_cases(tmp_path / ("cases" + suffix))
    assert str(raised.value) == (
        "batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks "
        "(.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx"
    )


def test_excel_template_suffixes_read_as_workbooks(tmp_path: Path) -> None:
    """An Excel template (``.xltx``) batch table reads as a workbook."""
    path = tmp_path / "cases.xltx"
    workbook = openpyxl.Workbook()
    try:
        workbook.active.append(["id", "reference_id", "seed"])
        workbook.active.append(["A", None, 3])
        # A template uses the archive format of .xlsx.
        workbook.template = True
        workbook.save(path)
    finally:
        workbook.close()
    assert read_batch_cases(path) == (BatchCase("A", "", {"seed": 3.0}, from_table=True),)


def _ods_text(text: str) -> str:
    """Return an OpenDocument text cell with one paragraph."""
    return (
        f'<table:table-cell office:value-type="string"><text:p>{text}</text:p></table:table-cell>'
    )


def _ods_number(value: str) -> str:
    """Return an OpenDocument float cell with the decimal text ``value``."""
    return f'<table:table-cell office:value-type="float" office:value="{value}"/>'


def _ods_batch_content(slack_b: str) -> str:
    """Return the ``content.xml`` of a batch table with the sheets ``Cases`` and ``Notes``.

    Parameters
    ----------
    slack_b : str
        Cell element of ``trimming_slack`` in the row of case ``B``.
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
    """An ``.ods`` batch table gives the cases of its first sheet, and an error cell fails."""
    # The second sheet is not read, numbers read as floats, and blank cells give None.
    cases = read_batch_cases(write_opendocument(tmp_path / "cases.ods", _ODS_BATCH_CONTENT))
    assert cases == (
        BatchCase("A", "", {"number_samples": 100.0, "trimming_slack": 0.25}, from_table=True),
        BatchCase("B", "A", {"number_samples": None, "trimming_slack": 0.5}, from_table=True),
    )
    # An error result reads as an error cell, which fails with its coordinate.
    error = write_opendocument(tmp_path / "error.ods", _ODS_BATCH_ERROR_CONTENT)
    with pytest.raises(ValueError, match=r"batch worksheet cell D3 holds an error or date value"):
        read_batch_cases(error)


def test_batch_sso_returns_best_design_and_run_results() -> None:
    """A typed batch returns aligned solution spaces, metrics, traces, and cases."""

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
    """An unknown SSO option name fails instead of becoming a no-op."""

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
    """A blank cell does not suppress the check of an unknown option name."""

    class Evaluator:
        """Provide a valid model interface with no allowed work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject unexpected model work."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Never:
        """Reject evaluator construction before option validation completes."""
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
    """An invalid later case fails before any factory call, with its case ID in the error."""

    class ControlledEvaluator:
        """Provide the required model interface without allowing expensive execution."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if invalid options reach model work."""
            raise AssertionError(f"unexpected model rows {len(samples)}")

    def unexpected_factory(case: BatchCase) -> Never:
        """Fail if a factory call happens before all options are valid."""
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
    """A typed stream checks all case options before its first factory call."""
    created = []

    def factory(case: BatchCase) -> AcceptedEvaluator:
        """Record each factory call."""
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
    """Typed batches inherit blank caps and read an explicit infinity as no cap."""

    class Evaluator:
        """Provide the model interface without performing model work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject model evaluation; this test checks configuration only."""
            raise AssertionError("unexpected model evaluation")

    def optimizer(
        evaluator: DesignEvaluator | None,
        initial: Box | FloatArray,
        bounds: Box,
        *,
        options: BoxSsoOptions,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Return the bounds and the effective evaluation cap without model work."""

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
    """Return a box optimizer stand-in that appends its options to ``seen``."""

    def optimizer(
        evaluator: DesignEvaluator | None,
        initial: Box | FloatArray,
        bounds: Box,
        *,
        options: BoxSsoOptions,
        rng: np.random.Generator,
    ) -> SimpleNamespace:
        """Record the executed options and return the bounds as the solution box."""
        del evaluator, initial, rng
        seen.append(options)
        return SimpleNamespace(candidate_box=bounds)

    return optimizer


def test_case_limits_scale_schedules_cap_limits_and_record_executed_options() -> None:
    """Case limits scale sample counts by one factor, cap limits, and record executed options."""
    seen: list[BoxSsoOptions] = []
    # The largest declared count is 400, so the sample limit 100 gives the factor 0.25 for
    # every case: 400 -> 100, 200 -> 50, 10 -> 2, and 40 -> 10. The iteration cap 3 limits
    # each phase limit of 20. The evaluation cap 500 limits 1000 and the unlimited case.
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
    """A warning names different cases that execute equal settings after case limits."""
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
    """Case limits need a typed record with a positive sample count and nonnegative caps."""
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
    """An empty typed batch returns empty result channels without model or factory work."""

    class Evaluator:
        """Expose the required model interface while rejecting unexpected work."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Reject any model call."""
            raise AssertionError("unexpected model evaluation")

    def factory(case: BatchCase) -> Never:
        """Reject any factory call."""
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
    """Discarding traces keeps the metrics, final geometry, and matched random starts."""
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
    """A typed batch error keeps its original exception and gains a note with the case ID."""
    error = RuntimeError("controlled collaborator failure")

    def fail(*args: object, **kwargs: object) -> Never:
        """Raise the shared error from the selected collaborator."""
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
    """The option facade binds callback keywords and sets each save flag independently."""

    def measure(box: Box, fraction: float, *, scale: float) -> float:
        """Return ``scale * fraction * volume(box)``."""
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
    """Callback keyword options configure the default callbacks when no function is given."""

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
    """Callback options cannot set the caps or the random generator that the workflow passes."""
    with pytest.raises(ValueError, match=key):
        sso_stochastic_options(solution_space_type, {options_name: options})


def test_trimming_orderer_options_select_the_order_mode() -> None:
    """A name-value option list selects the trimming-order mode."""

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
    """Batch settings select a score order by its name and reject the removed name ``both``."""
    translated = sso_stochastic_options("box", {"trimming_orderer_options": {"mode": spelling}})
    assert translated.trimming_orderer is not None
    order = translated.trimming_orderer(np.array([True, True]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(
        order, trimming_order(np.array([True, True]), np.array([1.0, 2.0]), mode=expected)
    )
    with pytest.raises(ValueError, match="both"):
        sso_stochastic_options("box", {"trimming_orderer_options": {"mode": "both"}})


def test_box_iteration_retains_only_requested_trace_fields() -> None:
    """Each box trace flag retains only its own field."""

    class MetadataEvaluator:
        """Return unit-circle deficits and marker metadata to check retained batch evaluations."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return unit-circle deficits and the metadata ``{'marker': 7}``."""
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
    """Each component geometry trace flag retains only its own field."""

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
    """A sequence of candidate factories initializes each component region independently."""

    class LowerSeedRegion(PlanarRegion):
        """Choose a controlled lower-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the region from a fixed seed box."""

            del initial_box
            return super().initialize_from_box(Box([0.1], [0.3]))

    class UpperSeedRegion(PlanarRegion):
        """Choose a controlled upper-half seed during object initialization."""

        def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
            """Initialize the region from a fixed seed box."""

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
    """The component padding sampler and its options also drive the candidate sampler."""

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        offset: float,
    ) -> np.ndarray:
        """Return ``count`` copies of the point at fraction ``offset`` of each box coordinate."""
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
    """Candidate sampler options set the keywords of the hit-and-run sampler."""

    regions = (PlanarRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]]),)
    layout = ComponentLayout((np.array([0]),), 1)

    def configured(steps: int) -> ComponentSsoOptions:
        """Return component options with hit-and-run sampling and ``steps`` refinement steps."""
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
    # Zero refinement steps is invalid, so an error that names the keyword shows it arrived.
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
    """A column that is not an exact option field name fails, also with a blank cell."""
    path = tmp_path / "batch.csv"
    path.write_text(f"id,reference_id,{column}\ncase,,{cell}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=column):
        batch_sso_stochastic_analysis(
            path, BatchEvaluator(), np.zeros(2), -np.ones(2), np.ones(2), rng=1
        )


def test_batch_table_cells_reach_the_option_fields_of_the_executed_run(tmp_path: Path) -> None:
    """Table cells reach the option fields that a case executes, by the table cell rules."""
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
        # "4" is a whole number, so it becomes an integer count. "[4 6]" and "{3,5}" are
        # one-row vectors, so they become schedules. "[]" replaces the fixed cap 7 with None
        # (no limit); a blank cell inherits 7. "{'mode','score-ascending'}" binds ``mode``.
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
    # With scores 1 and 2, the ascending order visits row 0 first.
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
    """An enumerated text that names no setting, or ``[]`` for a required value, fails."""
    # The choice-name rule folds ASCII case and reads "_" as "-" only; a space still fails.
    with pytest.raises(ValueError, match=name):
        sso_stochastic_options("box", {name: value})


def test_growth_adaptation_text_selects_the_built_in_policy() -> None:
    """A growth policy text selects the built-in function when options build; others fail."""
    options = sso_stochastic_options("box", growth_adaptation="volume-conservative")
    assert options.growth_adaptation is growth_rate_adaptation_volume_conservative
    # The choice-name rule folds case and reads "_" as "-", but a space names no policy.
    assert (
        sso_stochastic_options("box", growth_adaptation="Volume_Conservative").growth_adaptation
        is growth_rate_adaptation_volume_conservative
    )
    with pytest.raises(ValueError, match="volume-conservative"):
        sso_stochastic_options("box", growth_adaptation="volume conservative")
    # "[]" selects the default volume policy, which is None.
    assert (
        sso_stochastic_options("box", growth_adaptation=np.empty((0, 0))).growth_adaptation is None
    )
    with pytest.raises(TypeError, match="growth_adaptation must be callable or None"):
        BoxSsoOptions(growth_adaptation=5)  # type: ignore[arg-type]


def test_candidate_sampler_caps_follow_the_shared_rules() -> None:
    """``Inf`` means no refill cap, and ``Inf`` for the batch count fails at option build."""
    options = sso_stochastic_options(
        "component",
        {
            "number_samples": 8,
            "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
            "adaptive_growth": False,
            # Inf for the refill size means no cap.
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
    # A repeated name is checked after the later value replaces the earlier one.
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
    """A workbook saved with another active sheet still gives the cases of its first sheet."""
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
    """Row limits apply to the first workbook sheet only, not to unread sheets."""
    workbook = openpyxl.Workbook()
    workbook.active.append(["id", "reference_id"])
    workbook.active.append(["first", ""])
    notes = workbook.create_sheet("Notes")
    for row in range(20):
        notes.append([row])
    path = tmp_path / "batch.xlsx"
    workbook.save(path)
    # The first sheet holds 2 rows and the unread sheet 20: a 5-row limit accepts, 1 rejects.
    assert [case.id for case in read_batch_cases(path, limits=InputLimits(maximum_rows=5))] == [
        "first"
    ]
    with pytest.raises(ValueError, match="maximum_rows"):
        read_batch_cases(path, limits=InputLimits(maximum_rows=1))


def test_parsed_table_cases_run_like_a_table_path(tmp_path: Path) -> None:
    """Cases from ``read_batch_cases`` run with the table cell rules, as a table path does."""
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
    """A component ``measure_options`` entry sets the measure policy field."""
    # A record field takes precedence over the "<field>_options" keyword rule of measure.
    options = sso_stochastic_options("component", measure_options=MeasureOptions(seed=3))
    assert isinstance(options, ComponentSsoOptions)
    assert options.measure_options.seed == 3
