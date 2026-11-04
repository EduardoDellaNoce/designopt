# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run reproducible batches of solution space studies.

Batch tables use exact ``ID`` and ``ReferenceID`` columns to identify cases. Every remaining cell is
an option.
An SSO batch table has one schema: the public CamelCase option names, compared exactly. One
translation maps these columns to the fields of the typed solution space optimization (SSO)
options, and an unknown column raises an error. Cases
and fixed options that Python code constructs use the Python field names.
Every case receives a separate full copy of one starting random generator, built from the batch
``rng``. Giving compared cases the same random stream is called common random numbers; matched
starts therefore support controlled comparisons. Matching initial states does not ensure
identical later draws when cases consume randomness differently. The SSO options hold no random
state, so a case cannot set its own generator.
CamelCase names join words with capital letters.
A typed options object stores validated named fields instead of unrestricted option keys.
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import wraps
from numbers import Real
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluator, RequirementSpace
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import (
    iter_bounded_worksheet_rows,
    parse_spreadsheet_value,
    preflight_workbook_worksheets,
)
from designoptpy.core.sampling import copy_generator

from ._component_orchestration import optimize_components, postprocess_components
from ._component_trimming import (
    balanced_component_choice,
    choose_component_trim_result,
    preserve_viable_cut_cost,
    trim_components,
)
from .box import (
    box_measure_volume,
    growth_rate_adaptation_volume,
    optimize_box,
    postprocess_box,
    sample_box,
    trim_box,
    trimming_order,
)
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    LeannessPolicy,
    OptimizationPhase,
    Schedule,
    TrimmingOrderMode,
    TrimmingPasses,
)
from .regions import ComponentLayout, sample_individual_feasible


@dataclass(frozen=True, slots=True, eq=False)
class BatchCase(ImmutableArrayRecord):
    """One named batch-analysis row and its case-specific options.

    ``reference_id`` links a test case to a reference for comparison plots; an
    empty string means no reference.  Option values have already been parsed
    from spreadsheet text but are not validated until options are built.

    Attributes
    ----------
    id : str
        Stable case identifier.
    reference_id : str
        Identifier of the comparison reference case; empty means none.
    options : Mapping[str, object]
        Case option names and parsed values, not yet validated. A ``None`` value is a blank
        cell and inherits the fixed option.
    from_table : bool
        True when :func:`read_batch_cases` parsed this case. Its option names are then table
        columns, and the batch runner translates them. False means Python option fields.
    """

    id: str
    reference_id: str
    options: Mapping[str, object]
    from_table: bool = False

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``id``, ``reference_id``, and ``options`` from this case.
        The case identifier is nonempty text. The reference identifier is text and may be
        empty. Options form a mapping with string keys. Independent read-only copies keep
        caller changes from changing the recorded case.

        Returns
        -------
        None
            No return value.
        """
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("batch case ID must not be empty")
        if not isinstance(self.reference_id, str):
            raise TypeError("batch case reference_id must be a string")
        if not isinstance(self.options, Mapping):
            raise TypeError("batch case options must be a mapping")
        if any(not isinstance(name, str) for name in self.options):
            raise TypeError("batch case option names must be strings")
        ImmutableArrayRecord.__post_init__(self)


class CaseEvaluatorFactory(Protocol):
    """Factory creating a fresh evaluator for one batch case.

    The batch runner always calls the factory with the case. A factory that does not need
    case data ignores its argument, for example ``lambda _case: MyEvaluator()``.
    """

    def __call__(self, case: BatchCase) -> DesignEvaluator:
        """Return a fresh design evaluator configured for ``case``.

        Parameters
        ----------
        case : BatchCase
            Batch case that the evaluator serves.

        Returns
        -------
        DesignEvaluator
            New evaluator that this case alone uses. The batch runner raises ``TypeError``
            for a result that does not implement ``DesignEvaluator``.
        """


@dataclass(frozen=True, slots=True, eq=False)
class BatchRun(ImmutableArrayRecord):
    """A generic runner result paired with its source case.

    Attributes
    ----------
    case : BatchCase
        Input case that produced this run.
    result : object
        Result returned by the batch runner for ``case``.
    """

    case: BatchCase
    result: object


@dataclass(frozen=True, slots=True, eq=False)
class BatchResult(ImmutableArrayRecord):
    """Results returned by :func:`run_batch`.

    Attributes
    ----------
    runs : tuple[BatchRun, ...]
        Ordered runs retained for downstream processing.
    """

    runs: tuple[BatchRun, ...]


SsoResult = BoxOptimizationResult | ComponentOptimizationResult
SsoMetrics = BoxRunMetrics | ComponentRunMetrics


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoResult(ImmutableArrayRecord):
    """Full batch output: cases, solution spaces, metrics, and optimization results.

    All tuple fields are aligned by case order.  ``solution_spaces`` contains
    boxes for box solution space optimization (SSO) and region tuples for component SSO.

    Attributes
    ----------
    cases : tuple[BatchCase, ...]
        Ordered cases retained for downstream processing.
    solution_spaces : tuple[object, ...]
        One box per box SSO case, or one region tuple per component SSO case,
        aligned with case order.
    metrics : tuple[SsoMetrics, ...]
        Processed metrics aligned with the batch cases.
    optimization_results : tuple[SsoResult, ...]
        Ordered optimization results retained for downstream processing.
    """

    cases: tuple[BatchCase, ...]
    solution_spaces: tuple[object, ...]
    metrics: tuple[SsoMetrics, ...]
    optimization_results: tuple[SsoResult, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoRun(ImmutableArrayRecord):
    """One completed solution space optimization (SSO) case delivered by an iterator.

    Attributes
    ----------
    case : BatchCase
        Case that produced the result.
    solution_space : object
        Final box or tuple of component regions.
    metrics : BoxRunMetrics or ComponentRunMetrics
        Scientific summaries calculated from the complete optimization result.
    optimization_result : BoxOptimizationResult or ComponentOptimizationResult or None
        Complete trace by default. Explicit metrics-only streaming returns ``None``.
    executed_options : BoxSsoOptions or ComponentSsoOptions
        Options that the case ran with: the fixed and case options, after
        :class:`BatchCaseLimits` when the batch received limits. The record keeps them also
        with metrics-only streaming, so a comparison can always state what ran.

    Notes
    -----
    The iterator retains no collection of completed traces. Store this record when
    later random access is needed. Discarding the trace preserves its final space
    and summaries, but removes later sample-level analysis for that case.
    """

    case: BatchCase
    solution_space: object
    metrics: SsoMetrics
    optimization_result: SsoResult | None
    executed_options: BoxSsoOptions | ComponentSsoOptions


class CaseLimitsWarning(UserWarning):
    """Warn that batch case limits changed what a case executes.

    Batch SSO issues this warning in two situations. In the first, :class:`BatchCaseLimits`
    changes the executed options of at least one case. In the second, the limits make two
    cases with different declared options execute equal options. Equal executed options
    cannot show the effect of the declared difference, so a comparison of those cases needs
    care.
    """


@dataclass(frozen=True, slots=True)
class BatchCaseLimits:
    """Common limits on the executed options of every batch case.

    The limits reduce the work of a whole batch study, for example a quick tutorial run.
    They keep the declared ratios between the sample counts of the cases. They take
    precedence over the fixed and the case options. ``None`` sets no limit.

    Attributes
    ----------
    sample_count : int or None, default=None
        Positive integer. The limit multiplies every phase sample count of every case by one
        common factor. A phase sample count is each entry of the exploration and
        consolidation schedules. The factor is ``min(1, sample_count / largest)``. The
        product is rounded down and kept at least one. ``largest`` is the largest phase
        sample count over all cases and phases.
    maximum_iterations : int or None, default=None
        Nonnegative integer cap on each resolved phase iteration limit.
    maximum_function_evaluations : int or None, default=None
        Nonnegative integer cap on the total evaluation cap of each case.

    Raises
    ------
    ValueError
        If ``sample_count`` is not a positive integer or ``None``, or another limit is not a
        nonnegative integer or ``None``.

    Notes
    -----
    One common factor keeps the ratios between the declared sample counts before rounding,
    so a reduced study still compares the cases at their declared relative sizes. Rounding
    down and the minimum of one row can still change a ratio.
    """

    sample_count: int | None = None
    maximum_iterations: int | None = None
    maximum_function_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Require integer limits in their documented ranges.

        No call-time inputs.

        The method reads ``sample_count``, ``maximum_iterations``, and
        ``maximum_function_evaluations``.
        Each limit may be None. Otherwise sample count is a positive non-Boolean integer;
        iteration and function-evaluation caps are nonnegative non-Boolean integers.
        None leaves the corresponding case-table limit unspecified.

        Returns
        -------
        None
            No return value.
        """
        for name, minimum in (
            ("sample_count", 1),
            ("maximum_iterations", 0),
            ("maximum_function_evaluations", 0),
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < minimum
            ):
                qualifier = "a positive" if minimum == 1 else "a nonnegative"
                raise ValueError(f"{name} must be {qualifier} integer or None")


def _parse_value(value: object, *, limits: InputLimits) -> object:
    """Parse one spreadsheet value, mapping blank cells/strings to ``None``.

    A blank cell means "not given" for this case, so the case inherits the fixed option.

    Parameters
    ----------
    value : object
        Raw cell value from the comma-separated values (CSV) reader or the workbook reader.
    limits : InputLimits
        Text-length, literal-depth, and literal-element limits for the parsed value.

    Returns
    -------
    object
        ``None`` for an empty or whitespace-only cell. Otherwise the value converted by
        :func:`designoptpy.core.io.parse_spreadsheet_value`.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return parse_spreadsheet_value(value, limits=limits)


def _csv_rows(
    path: Path,
    limits: InputLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read a comma-separated values (CSV) batch table into headers and row mappings.

    The file is decoded as UTF-8. A leading byte order mark (BOM), which some spreadsheet
    programs write, is removed.

    Parameters
    ----------
    path : Path
        Existing CSV file.
    limits : InputLimits
        Column, row, cell, and text-length limits. The row and cell counts include the header.

    Returns
    -------
    tuple[list[str], list[dict[str, object]]]
        Header names in file order and one ``{header: cell text}`` mapping per data row.

    Raises
    ------
    ValueError
        If a limit is exceeded or a row width differs from the header width.
    """
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = list(reader.fieldnames or [])
        if len(headers) > limits.maximum_columns:
            raise ValueError(
                f"batch CSV contains {len(headers):,} columns; the configured limit is "
                f"{limits.maximum_columns:,}"
            )
        if any(len(header) > limits.maximum_string_length for header in headers):
            raise ValueError(
                "batch CSV header exceeds the configured "
                f"{limits.maximum_string_length:,}-character cell limit"
            )
        if len(headers) > limits.maximum_cells:
            raise ValueError("batch CSV header exceeds maximum_cells")
        rows: list[dict[str, object]] = []
        for index, row in enumerate(reader, start=2):
            if index > limits.maximum_rows:
                raise ValueError(
                    f"batch CSV exceeds the configured {limits.maximum_rows:,}-row limit"
                )
            if index * len(headers) > limits.maximum_cells:
                raise ValueError("batch CSV exceeds maximum_cells")
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"batch CSV row {index} has a different width from its headers")
            values = cast(dict[str, object], row)
            for value in values.values():
                if isinstance(value, str) and len(value) > limits.maximum_string_length:
                    raise ValueError(
                        f"batch CSV cell contains {len(value):,} characters; the configured "
                        f"limit is {limits.maximum_string_length:,}"
                    )
            rows.append(values)
        return headers, rows


def _workbook_rows(
    path: Path,
    limits: InputLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read the active Excel sheet in value-only mode and close the workbook.

    Value-only mode returns the cached result of each formula and never evaluates a formula.

    Parameters
    ----------
    path : Path
        Existing ``.xlsx`` or ``.xlsm`` file.
    limits : InputLimits
        Worksheet, column, row, cell, and text-length limits.

    Returns
    -------
    tuple[list[str], list[dict[str, object]]]
        Header names from the first row and one ``{header: cell value}`` mapping per later
        row. An empty sheet gives two empty lists.

    Raises
    ------
    ImportError
        If the optional ``openpyxl`` dependency is absent.
    ValueError
        If a limit is exceeded or a row width differs from the header width.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Excel batch input requires the optional dependency: pip install 'designoptpy-core[io]'"
        ) from error
    worksheet_info = preflight_workbook_worksheets(path, limits)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        # A saved window state must not choose the study cases, so the first sheet is read.
        worksheet = workbook.worksheets[0]
        info = next((item for item in worksheet_info if item.title == worksheet.title), None)
        values = iter(iter_bounded_worksheet_rows(worksheet, limits=limits, info=info))
        try:
            first = next(values)
        except StopIteration:
            return [], []
        headers = ["" if value is None else str(value) for value in first]
        if len(headers) > limits.maximum_columns:
            raise ValueError(
                f"batch worksheet contains {len(headers):,} columns; the configured limit is "
                f"{limits.maximum_columns:,}"
            )
        if any(len(header) > limits.maximum_string_length for header in headers):
            raise ValueError(
                "batch worksheet header exceeds the configured "
                f"{limits.maximum_string_length:,}-character cell limit"
            )
        rows: list[dict[str, object]] = []
        for row in values:
            if len(row) != len(headers):
                raise ValueError("batch worksheet rows must match the header column count")
            for value in row:
                if isinstance(value, str) and len(value) > limits.maximum_string_length:
                    raise ValueError(
                        f"batch worksheet cell contains {len(value):,} characters; the "
                        f"configured limit is {limits.maximum_string_length:,}"
                    )
            rows.append(dict(zip(headers, row, strict=True)))
        return headers, rows
    finally:
        workbook.close()


def read_batch_cases(
    filename: str | Path,
    *,
    limits: InputLimits | None = None,
) -> tuple[BatchCase, ...]:
    """Read cases from a comma-separated values (CSV) or Excel batch table.

    Parameters
    ----------
    filename : str or pathlib.Path
        ``.csv``, ``.xlsx``, or ``.xlsm`` file.  Excel support requires the
        package's optional ``io`` dependency.
    limits : InputLimits or None, optional
        Limits for CSV or workbook bytes, rows, columns, cells, text, and option literals.
        ``None`` selects ``InputLimits()``.

    Returns
    -------
    tuple of BatchCase
        Cases in source-row order. Empty option cells become ``None`` and inherit
        fixed run policies. IDs are stripped of surrounding whitespace; blank IDs reject.
        Row/cell limits include the header in both CSV and Excel. The literal depth and
        element limits bound each parsed option value.

    Raises
    ------
    ValueError
        If the suffix is unsupported or exact ``ID``/``ReferenceID`` headers
        are absent.
    ImportError
        If Excel input is requested without ``openpyxl``.
    """

    path = Path(filename)
    resource_limits = InputLimits() if limits is None else limits
    if not isinstance(resource_limits, InputLimits):
        raise TypeError("limits must be InputLimits or None")
    if path.is_file() and path.stat().st_size > resource_limits.maximum_file_bytes:
        raise ValueError(
            f"batch input is {path.stat().st_size:,} bytes; the configured limit is "
            f"{resource_limits.maximum_file_bytes:,} bytes"
        )
    if path.suffix.casefold() == ".csv":
        headers, rows = _csv_rows(path, resource_limits)
    elif path.suffix.casefold() in {".xlsx", ".xlsm"}:
        headers, rows = _workbook_rows(path, resource_limits)
    else:
        raise ValueError("batch tables must be CSV, XLSX, or XLSM files")
    if len(set(headers)) != len(headers):
        raise ValueError("batch table headers must be unique")
    required = {"ID", "ReferenceID"}
    if not required.issubset(headers):
        raise ValueError("batch table must contain exact ID and ReferenceID columns")
    option_names = [name for name in headers if name not in required]
    cases: list[BatchCase] = []
    for row_number, row in enumerate(rows, start=2):
        raw_id = row["ID"]
        if raw_id is None or not str(raw_id).strip():
            raise ValueError(f"batch table row {row_number} has an empty ID")
        cases.append(
            BatchCase(
                str(raw_id).strip(),
                "" if row["ReferenceID"] is None else str(row["ReferenceID"]).strip(),
                {
                    name: _parse_value(row.get(name), limits=resource_limits)
                    for name in option_names
                },
                from_table=True,
            )
        )
    return tuple(cases)


def _validate_batch_cases(cases: object) -> tuple[BatchCase, ...]:
    """Construct and validate a batch-case sequence before any run starts.

    Parameters
    ----------
    cases : object
        Candidate sequence of ``BatchCase`` records. A string is rejected.

    Returns
    -------
    tuple[BatchCase, ...]
        The cases in input order.

    Raises
    ------
    TypeError
        If ``cases`` is not a sequence or an item is not a ``BatchCase``.
    ValueError
        If case IDs repeat or a nonempty ``reference_id`` names no case.
    """

    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
        raise TypeError("cases must be a sequence of BatchCase instances")
    processed = tuple(cases)
    for index, case in enumerate(processed):
        if not isinstance(case, BatchCase):
            raise TypeError(f"cases[{index}] must be a BatchCase instance")
    identifiers = [case.id for case in processed]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("cases must have unique IDs")
    if any(case.reference_id and case.reference_id not in identifiers for case in processed):
        raise ValueError("case reference_id must identify an existing case")
    return processed


def _create_evaluator(
    factory: CaseEvaluatorFactory,
    case: BatchCase,
) -> DesignEvaluator:
    """Call the factory with the case and require a design evaluator result.

    Factory failures propagate unchanged.

    Parameters
    ----------
    factory : CaseEvaluatorFactory
        Function that receives one case and returns its isolated evaluator.
    case : BatchCase
        Case passed to ``factory``.

    Returns
    -------
    DesignEvaluator
        Evaluator returned by ``factory``.

    Raises
    ------
    TypeError
        If the factory result does not implement ``DesignEvaluator``.
    """

    evaluator = factory(case)
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator_factory must return a DesignEvaluator")
    return evaluator


def iter_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    rng: np.random.Generator | int | None = None,
) -> Iterator[BatchRun]:
    """Yield generic cases with isolated evaluators and identical random-generator starts.

    ``case.options`` overrides ``fixed_options``.  ``runner`` is called with
    keyword arguments ``evaluator`` and ``rng`` plus the merged options.  Each case receives
    a full copy of one starting random number generator (RNG) built from ``rng``.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    runner : Callable[..., object]
        Function called once per case with ``evaluator``, ``rng``, and the merged option keywords.
    fixed_options : Mapping[str, object] | None
        Options applied to every batch case before case-specific overrides.
    evaluator_factory : CaseEvaluatorFactory | None
        Optional factory that creates an evaluator per case. It receives the current case.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.

    Yields
    ------
    BatchRun
        One complete runner output paired with its case, in input order.

    Raises
    ------
    TypeError
        If cases or evaluator factories violate their input or result contracts.
    ValueError
        If case identifiers are empty or duplicated.

    Notes
    -----
    Creating the iterator performs no work. First advancement validates all case
    identifiers. Each later advancement executes one case. Store yielded records
    for random access, or process and release them to bound retained results.
    Runner progress occurs during execution. A failure preserves its exception
    type and receives a note identifying its case.
    """

    processed = _validate_batch_cases(cases)
    fixed = {} if fixed_options is None else dict(fixed_options)
    baseline = np.random.default_rng(rng)
    for case in processed:
        options = {
            **fixed,
            **{name: value for name, value in case.options.items() if value is not None},
        }
        try:
            evaluator = (
                None if evaluator_factory is None else _create_evaluator(evaluator_factory, case)
            )
            result = runner(evaluator=evaluator, rng=copy_generator(baseline), **options)
            completed = BatchRun(case, result)
        except Exception as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        yield completed
        del completed, result


def batch_sso_stochastic_analysis(
    cases: Sequence[BatchCase] | str | Path,
    evaluator: DesignEvaluator,
    initial_design: object,
    design_space_lower: ArrayLike,
    design_space_upper: ArrayLike,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: InputLimits | None = None,
    rng: np.random.Generator | int | None = None,
    case_limits: BatchCaseLimits | None = None,
) -> BatchSsoResult:
    """Run reproducible box or component solution space optimization (SSO) batches.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`. A table uses
        the public CamelCase column names, and an unknown column raises ``ValueError``. Constructed
        cases and ``fixed_options`` use the Python option field names.
    evaluator : DesignEvaluator
        Shared evaluator; ``evaluator_factory`` can create isolated instances.
    initial_design : object
        Initial design forwarded to the selected optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Full design-domain bounds.
    component_layout : ComponentLayout or None
        A layout selects component SSO; otherwise the function runs box SSO.
    fixed_options : mapping or None
        Options applied before each case's nonblank overrides.
    evaluator_factory : callable or None
        Factory that receives each case and creates its isolated evaluator.
    box_optimizer, component_optimizer : callable
        Optimizers for the selected box or component workflow.
    box_postprocessor, component_postprocessor : callable
        Functions that convert full optimization results into scientific metric summaries.
    input_limits : InputLimits or None
        Limits for input comma-separated values (CSV) or workbook tables.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case; see
        :func:`iter_batch_sso_stochastic_analysis`. Each optimization result keeps the
        executed options in its ``options`` field. ``None`` applies no limit.

    Returns
    -------
    BatchSsoResult
        Aligned cases, final spaces, metrics, and all full optimization traces.

    Raises
    ------
    TypeError
        If the evaluator or an injected factory violates the evaluator protocol, or
        ``case_limits`` is not ``BatchCaseLimits`` or ``None``.
    ValueError
        If cases, bounds, or options are invalid. All options are checked before execution.

    Warns
    -----
    CaseLimitsWarning
        When ``case_limits`` changes the executed settings of a case, and when it makes two
        cases with different options execute equal options.

    Notes
    -----
    Every case option is validated before model work. Every case starts from a separate
    full copy of one random number generator (RNG) built from ``rng``. A full copy
    (``designoptpy.core.sampling.copy_generator``) keeps the seed sequence as well as the bit
    state. Samplers such as Latin-hypercube sampling spawn child generators from the seed
    sequence, so those draws match too. Matched starts control initial sampling variation,
    not later random-draw sequences. Pass an integer ``rng`` to reproduce the starts across
    batch invocations.
    Optimizer progress remains live.
    This aggregate retains all completed traces for later scientific analysis.
    Use :func:`iter_batch_sso_stochastic_analysis` to process cases immediately or
    explicitly retain only metrics. That choice changes retained evidence, not
    search thoroughness. Failures keep their original type and gain a case note.
    """
    processed: list[BatchCase] = []
    solutions: list[object] = []
    metrics: list[SsoMetrics] = []
    optimization_results: list[SsoResult] = []
    for completed in iter_batch_sso_stochastic_analysis(
        cases,
        evaluator,
        initial_design,
        design_space_lower,
        design_space_upper,
        component_layout=component_layout,
        fixed_options=fixed_options,
        evaluator_factory=evaluator_factory,
        box_optimizer=box_optimizer,
        box_postprocessor=box_postprocessor,
        component_optimizer=component_optimizer,
        component_postprocessor=component_postprocessor,
        input_limits=input_limits,
        rng=rng,
        case_limits=case_limits,
    ):
        processed.append(completed.case)
        solutions.append(completed.solution_space)
        metrics.append(completed.metrics)
        optimization_results.append(cast(SsoResult, completed.optimization_result))
    return BatchSsoResult(
        tuple(processed), tuple(solutions), tuple(metrics), tuple(optimization_results)
    )


def run_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    rng: np.random.Generator | int | None = None,
) -> BatchResult:
    """Run generic batch cases and retain every complete result.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Ordered cases. Nonblank case options override fixed options.
    runner : callable
        Receives ``evaluator``, ``rng``, and merged option keywords for each case.
    fixed_options : mapping or None
        Options supplied to every case before its own overrides.
    evaluator_factory : callable or None
        Factory that receives each case and produces its evaluator.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.

    Returns
    -------
    BatchResult
        Complete results paired with their cases in input order.

    Raises
    ------
    TypeError
        If cases or evaluator factories violate their input or result contracts.
    ValueError
        If case identifiers are empty or duplicated.

    Notes
    -----
    This aggregate keeps all traces until return. Use :func:`iter_batch` to
    process completed cases immediately. Both paths preserve live runner progress
    and attach case identifiers to failures without changing exception types.
    """
    return BatchResult(
        tuple(
            iter_batch(
                cases,
                runner,
                fixed_options=fixed_options,
                evaluator_factory=evaluator_factory,
                rng=rng,
            )
        )
    )


# One translation from the public batch-table columns to the Python option names. The column
# names are the public CamelCase option names. A name that ends
# with "_options" holds keywords that bind to the configured function of that field.
_TABLE_COLUMNS: Mapping[str, str] = {
    "RequirementSpacesType": "requirement_space",
    "ApplyLeanness": "apply_leanness",
    "NumberSamplesPerIteration": "number_samples",
    "NumberSamplesPerIterationExploration": "exploration_samples",
    "NumberSamplesPerIterationConsolidation": "consolidation_samples",
    "GrowthRate": "growth_rate",
    "UseAdaptiveGrowthRate": "adaptive_growth",
    "DoNotAdaptGrowthRateOnFullPurity": "do_not_adapt_on_full_purity",
    "MinimumGrowthRate": "minimum_growth_rate",
    "MaximumGrowthRate": "maximum_growth_rate",
    "MinimumGrowthPurity": "minimum_purity_for_adaptation",
    "MaximumGrowthPurity": "maximum_purity_for_adaptation",
    "MinimumGrowthAdaptationFactor": "minimum_growth_factor",
    "MaximumGrowthAdaptationFactor": "maximum_growth_factor",
    "TargetAcceptedRatioExploration": "target_accepted_fraction",
    "MinimumPurityReset": "minimum_purity_reset",
    "ToleranceGeometryChangeExploration": "exploration_geometry_tolerance",
    "TolerancePurityExploration": "exploration_purity",
    "TolerancePurityConsolidation": "consolidation_purity",
    "MaxIter": "maximum_iterations",
    "MaxIterExploration": "maximum_exploration_iterations",
    "MaxIterConsolidation": "maximum_consolidation_iterations",
    "MaxEvaluations": "maximum_function_evaluations",
    "MaxEvaluationsExploration": "maximum_exploration_evaluations",
    "MaxEvaluationsConsolidation": "maximum_consolidation_evaluations",
    "FixIterNumberExploration": "fixed_exploration_iterations",
    "FixIterNumberConsolidation": "fixed_consolidation_iterations",
    "LoggingLevel": "logging_level",
    "MinimumNumberPaddingSamples": "minimum_padding",
    "MaximumNumberPaddingSamples": "maximum_padding",
    "UsePaddingSamplesInTrimming": "use_padding",
    "UseShapeSamplesExploration": "use_shape_samples_exploration",
    "UseShapeSamplesConsolidation": "use_shape_samples_consolidation",
    "ShapeSamplesUsefulExploration": "shape_samples_useful_exploration",
    "ShapeSamplesUsefulConsolidation": "shape_samples_useful_consolidation",
    "UsePreviousEvaluatedSamplesConsolidation": "reuse_previous_samples",
    "ShapeType": "shape_type",
    "ShapeTypeExploration": "shape_type_exploration",
    "ShapeTypeConsolidation": "shape_type_consolidation",
    "SamplingMethodFunction": "sampler",
    "SamplingMethodOptions": "sampler_options",
    "GrowthAdaptationFactorFunction": "growth_adaptation",
    "GrowthAdaptationFactorOptions": "growth_adaptation_options",
    "GeometryChangeFunction": "geometry_change",
    "GeometryChangeOptions": "geometry_change_options",
    "TrimmingOrderFunction": "trimming_orderer",
    "TrimmingOrderOptions": "trimming_orderer_options",
    "LeannessOrderFunction": "leanness_orderer",
    "LeannessOrderOptions": "leanness_orderer_options",
    "TrimmingOperationFunction": "trimmer",
    "TrimmingOperationOptions": "trimmer_options",
    "MeasureFunction": "measure",
    "MeasureOptions": "measure_options",
    "CandidateSpaceSamplingFunction": "candidate_sampler",
    "CandidateSpaceSamplingOptions": "candidate_sampler_options",
    "TrimmingCostFunction": "cut_cost",
    "TrimmingCostOptions": "cut_cost_options",
    "TrimmingComponentChoiceFunction": "component_choice",
    "TrimmingComponentChoiceOptions": "component_choice_options",
    "TrimmingOptimalChoiceFunction": "optimal_choice",
    "TrimmingOptimalChoiceOptions": "optimal_choice_options",
    "CandidateSpaceFactories": "candidate_factories",
}

# Names of the SaveIterationData column, in lower case because the column ignores letter case.
_SAVED_ITERATION_DATA: Mapping[str, tuple[str, ...]] = {
    "evaluateddesignsamples": ("save_evaluated_samples",),
    "evaluationmetadata": ("save_evaluation_metadata",),
    "performancedeficit": ("save_evaluation",),
    "physicalfeasibilitydeficit": ("save_evaluation",),
    "designscore": ("save_design_score",),
    "isgoodperformance": ("save_is_good_performance",),
    "isphysicallyfeasible": ("save_is_physically_feasible",),
    "isacceptable": ("save_is_acceptable",),
    "isuseful": ("save_is_useful",),
    "geometrychange": ("save_geometry_change",),
    "candidateboxbeforetrim": ("save_candidate_box_before_trim",),
    "candidateboxaftertrim": ("save_candidate_box_after_trim",),
    "paddingsamplesused": ("save_padding_samples",),
    "samplingboxbeforetrim": ("save_sampling_box_before_trim",),
    "samplingboxaftertrim": ("save_sampling_box_after_trim",),
    "candidatespacesbeforetrim": ("save_candidate_regions_before_trim",),
    "candidatespacesaftertrim": ("save_candidate_regions_after_trim",),
}

# Configured-function fields that accept bound keywords through "<field>_options".
_CONFIGURED_FUNCTIONS = frozenset(
    {
        "sampler",
        "padding_sampler",
        "growth_adaptation",
        "geometry_change",
        "trimming_orderer",
        "leanness_orderer",
        "trimmer",
        "measure",
        "candidate_sampler",
        "cut_cost",
        "component_choice",
        "optimal_choice",
    }
)


_DEFAULT_BOX_CALLBACKS: Mapping[str, object] = {
    "sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
    "leanness_orderer": trimming_order,
    "trimmer": trim_box,
    "measure": box_measure_volume,
}

_DEFAULT_COMPONENT_CALLBACKS: Mapping[str, object] = {
    "padding_sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
    "leanness_orderer": trimming_order,
    "trimmer": trim_components,
    "candidate_sampler": sample_individual_feasible,
    "cut_cost": preserve_viable_cut_cost,
    "component_choice": balanced_component_choice,
    "optimal_choice": choose_component_trim_result,
}

_NESTED_CALLBACK_DEFAULTS: Mapping[str, object] = {
    "sampler": sample_box,
    "measure": box_measure_volume,
    "cut_cost": preserve_viable_cut_cost,
    "component_choice": balanced_component_choice,
    "optimal_choice": choose_component_trim_result,
    "candidate_sampler": sample_individual_feasible,
}

_NESTED_CALLBACK_OPTIONS = {
    "sampling_method_options": "sampler",
    "measure_options": "measure",
    "trimming_cost_options": "cut_cost",
    "trimming_component_choice_options": "component_choice",
    "trimming_optimal_choice_options": "optimal_choice",
    "candidate_space_sampling_options": "candidate_sampler",
}

# The workflow passes these values to callbacks. Batch callback options cannot set them,
# so one source owns each work cap and the random generator. Each value names the SSO option
# or call argument that sets the corresponding value.
_WORKFLOW_CALLBACK_VALUES: Mapping[str, str] = {
    "controls": "the SSO cap options",
    "maximum_passes": "maximum_trimming_passes",
    "maximum_evaluations": "maximum_sampler_evaluations",
    "maximum_padding": "maximum_padding",
    "geometry_work": "geometry_work",
    "retain_diagnostics": "save_trimming_diagnostics",
    "rng": "the rng argument of the optimizer or batch call",
}

_CALLBACK_OPTION_ALIASES = {
    "trimming_passes": "passes",
    "passes_criterion": "passes",
    "sampling_method_function": "sampler",
    "measure_function": "measure",
    "candidate_space_sampling_function": "candidate_sampler",
    "trimming_cost_function": "cut_cost",
    "trimming_component_choice_function": "component_choice",
    "trimming_optimal_choice_function": "optimal_choice",
    "random_stream": "rng",
    "use3_d_operations": "use_3d_operations",
    "max_number_padding_samples": "maximum_padding",
    "use_design_space_for_sampling": "sample_design_space",
    "max_iterations": "maximum_batches",
    "max_function_evaluations": "maximum_evaluations",
    "maximum_function_evaluations": "maximum_evaluations",
    "number_generated_candidate_samples": "number_candidate_samples",
    "region_limit_line_search_options": "boundary_refinement_steps",
    "line_walk_steps": "steps_per_sample",
    "selection_criterion": "selection",
    "order_preference": "mode",
}


def _callback_keyword_name(name: str) -> str:
    """Return the Python keyword of one option inside a configured-function options value.

    Such a value is an option list of one table cell. Its names follow the configured function:
    the CamelCase option name or the Python keyword.

    Parameters
    ----------
    name : str
        Option name, such as ``"PassesCriterion"`` or ``"passes"``.

    Returns
    -------
    str
        Lower-case snake-case keyword, replaced by its Python keyword when the name differs.
    """
    normalized = re.sub(r"(?<!^)(?=[A-Z])", "_", name).casefold()
    return _CALLBACK_OPTION_ALIASES.get(normalized, normalized)


def _options_from_table[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    columns: Mapping[str, object],
    option_type: type[OptionsT],
    *,
    accept_python_names: bool = False,
) -> dict[str, object]:
    """Translate batch-table columns to Python option names.

    A batch table has one schema: the CamelCase option names, compared exactly.
    ``SaveIterationData`` holds ``"all"`` or a list of array names
    and becomes the retention flags of the option record. ``"all"`` selects every array of the
    selected workflow except ``GeometryChange``, which requests extra comparison work.

    Parameters
    ----------
    columns : mapping
        Column names and cell values. A ``None`` value is a blank cell.
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record that the values configure.
    accept_python_names : bool, default=False
        Also pass Python field names through. An X-Ray domain option mapping can be written in
        either form. A batch table cannot.

    Returns
    -------
    dict[str, object]
        Python option names and values for :func:`_build_options`.

    Raises
    ------
    ValueError
        If a column is unknown, or ``SaveIterationData`` holds an unknown name.
    TypeError
        If ``SaveIterationData`` is neither text nor a sequence of text.
    """
    accepted = {field.name for field in fields(option_type) if field.init}
    translated: dict[str, object] = {}
    unknown: list[str] = []
    for column, value in columns.items():
        if column == "SaveIterationData":
            if value is not None:
                translated.update(dict.fromkeys(_saved_data_fields(value, accepted), True))
        elif column in _TABLE_COLUMNS:
            name = _TABLE_COLUMNS[column]
            translated[name] = value if name.endswith("_options") else _table_number(value)
        elif accept_python_names:
            translated[column] = value
        else:
            unknown.append(column)
    if unknown:
        raise ValueError(f"unknown batch table columns: {sorted(unknown)}")
    return translated


def _table_number(value: object) -> object:
    """Return integer-valued numbers of one table cell as integers.

    The spreadsheet parser reads every number as a float. An iteration limit or a sample count
    needs an integer, and an integer is also valid for a real-valued option.

    Parameters
    ----------
    value : object
        Parsed cell value.

    Returns
    -------
    object
        An ``int`` for a finite integer-valued float, a tuple of ``int`` for an array or a
        sequence of such floats, and ``value`` unchanged otherwise.
    """
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, (list, tuple, np.ndarray)):
        entries = np.asarray(value)
        if (
            entries.ndim == 1
            and entries.dtype.kind == "f"
            and np.all(np.isfinite(entries))
            and np.all(entries == np.floor(entries))
        ):
            return tuple(int(entry) for entry in entries)
    return value


def _saved_data_fields(value: object, accepted: set[str]) -> tuple[str, ...]:
    """Return the retention flags that one ``SaveIterationData`` value selects.

    Parameters
    ----------
    value : object
        ``"all"``, one array name, or a sequence of array names, in any letter case.
    accepted : set of str
        Field names of the selected option record.

    Returns
    -------
    tuple of str
        Retention flags of the record. A flag of the other workflow selects nothing.

    Raises
    ------
    ValueError
        If a name is unknown.
    TypeError
        If the value is neither text nor a sequence of text.
    """
    names = (value,) if isinstance(value, str) else value
    if not isinstance(names, Sequence) or not all(isinstance(name, str) for name in names):
        raise TypeError("SaveIterationData must be 'all' or a sequence of array names")
    selected: list[str] = []
    for name in cast(Sequence[str], names):
        key = name.casefold()
        if key == "all":
            selected.extend(
                flag
                for array_name, flags in _SAVED_ITERATION_DATA.items()
                if array_name != "geometrychange"
                for flag in flags
            )
        elif key in _SAVED_ITERATION_DATA:
            selected.extend(_SAVED_ITERATION_DATA[key])
        else:
            raise ValueError(f"unknown SaveIterationData name: {name!r}")
    return tuple(flag for flag in selected if flag in accepted)


def _enum_value(name: str, value: object) -> object:
    """Coerce spreadsheet-style option values to the typed values of the option records.

    An infinite evaluation or pass limit becomes ``None``, which means "no limit" in the
    option records. Known text values become their enumeration members, in any letter case.

    Parameters
    ----------
    name : str
        Python option name.
    value : object
        Raw option value.

    Returns
    -------
    object
        The converted value, or ``value`` unchanged when no rule applies.

    Raises
    ------
    ValueError
        If a text value names no member of its enumeration.
    """
    if (
        name
        in {
            "maximum_function_evaluations",
            "maximum_exploration_evaluations",
            "maximum_consolidation_evaluations",
            "maximum_trimming_passes",
            "maximum_sampler_evaluations",
        }
        and isinstance(value, Real)
        and value == np.inf
    ):
        return None
    if name == "requirement_space" and isinstance(value, str):
        return RequirementSpace.parse(value)
    if name == "apply_leanness" and isinstance(value, str):
        return LeannessPolicy(value.casefold())
    if name == "trimming_passes" and isinstance(value, str):
        return TrimmingPasses(value.casefold())
    if name == "trimming_order" and isinstance(value, str):
        return TrimmingOrderMode(value.casefold())
    return value


def _build_options[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    option_type: type[OptionsT],
    fixed: Mapping[str, object],
    specific: Mapping[str, object],
) -> OptionsT:
    """Merge, normalize, bind configured functions, and validate one typed option object.

    The names are the Python option names, plus ``<field>_options`` for keywords of a configured
    function. :func:`_options_from_table` translates table columns to them. A case value
    replaces the fixed value of the same name. A blank (``None``) case
    value keeps the fixed value, or the option default when no fixed value exists. A
    ``<field>_options`` entry binds its
    keywords to the configured function (sampler, trimmer, or factory) with
    :func:`_configure_callback`; a component padding sampler is also bound into the default
    candidate sampler. On a component record, ``sampler`` names ``padding_sampler``.

    Parameters
    ----------
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record to construct.
    fixed : Mapping[str, object]
        Options applied to every case.
    specific : Mapping[str, object]
        Case options that override ``fixed``.

    Returns
    -------
    BoxSsoOptions | ComponentSsoOptions
        Validated option record of ``option_type``.

    Raises
    ------
    ValueError
        If an option name is unknown, configured function options set a value that the
        workflow passes, or an option validator rejects a value.
    TypeError
        If options are given for a value that cannot be called, or an option validator
        rejects a value. An invalid option value raises ``ValueError`` or ``TypeError``,
        depending on the option and the value.
    """
    accepted = {field.name for field in fields(option_type) if field.init}
    combined = {
        **fixed,
        **{
            name: value
            for name, value in specific.items()
            if value is not None or name not in fixed
        },
    }
    values: dict[str, object] = {}
    unknown: list[str] = []
    callback_options: dict[str, object] = {}
    candidate_inherits_padding = False
    for original, value in combined.items():
        name = original
        if name.endswith("_options") and name.removesuffix("_options") in _CONFIGURED_FUNCTIONS:
            callback_name = name.removesuffix("_options")
            if option_type is ComponentSsoOptions and callback_name == "sampler":
                callback_name = "padding_sampler"
            callback_options[callback_name] = value
            continue
        if option_type is ComponentSsoOptions and name == "sampler":
            name = "padding_sampler"
        if name not in accepted:
            unknown.append(original)
        elif value is not None:
            converted = _enum_value(name, value)
            values[name] = converted
    defaults = (
        _DEFAULT_COMPONENT_CALLBACKS
        if option_type is ComponentSsoOptions
        else _DEFAULT_BOX_CALLBACKS
    )
    for callback_name in callback_options:
        if callback_name in accepted and callback_name in defaults:
            values.setdefault(callback_name, defaults[callback_name])
    if option_type is ComponentSsoOptions and "candidate_sampler" in callback_options:
        values.setdefault("candidate_sampler", sample_individual_feasible)
    if option_type is ComponentSsoOptions and "padding_sampler" in values:
        candidate_options = callback_options.get("candidate_sampler")
        candidate_keywords = _callback_keywords(
            candidate_options, callback_name="candidate_sampler"
        )
        if candidate_keywords is not None and "sampler" not in candidate_keywords:
            candidate_keywords["sampler"] = values["padding_sampler"]
            callback_options["candidate_sampler"] = candidate_keywords
            values.setdefault("candidate_sampler", sample_individual_feasible)
            candidate_inherits_padding = True
        elif candidate_options is None:
            callback_options["candidate_sampler"] = {"sampler": values["padding_sampler"]}
            values.setdefault("candidate_sampler", sample_individual_feasible)
            candidate_inherits_padding = True
    callback_order = sorted(
        callback_options,
        key=lambda name: {
            "padding_sampler": 0,
            "sampler": 0,
            "candidate_sampler": 1,
            "trimmer": 2,
        }.get(name, 1),
    )
    for callback_name in callback_order:
        raw_options = callback_options[callback_name]
        if callback_name not in accepted:
            unknown.append(f"{callback_name}_options")
            continue
        callback = values.get(callback_name)
        if callback is None:
            if raw_options:
                raise ValueError(
                    f"{callback_name}_options needs its configured function: Python has no "
                    "built-in function that takes these options"
                )
            continue
        if (
            callback_name == "candidate_sampler"
            and candidate_inherits_padding
            and isinstance(raw_options, Mapping)
        ):
            raw_options = {**raw_options, "sampler": values["padding_sampler"]}
        values[callback_name] = _configure_callback(
            callback,
            raw_options,
            callback_name=callback_name,
        )
    if unknown:
        raise ValueError(f"unsupported batch SSO options: {sorted(unknown)}")
    return option_type(**cast(dict[str, Any], values))


def sso_stochastic_options(
    solution_space_type: str,
    options: Mapping[str, object] | None = None,
    **keywords: object,
) -> BoxSsoOptions | ComponentSsoOptions:
    """Build validated solution space optimization (SSO) options from batch-table names.

    The names are the columns of a batch table: the CamelCase option names, compared exactly.
    An unknown name raises an error. Python code can construct :class:`BoxSsoOptions` or
    :class:`ComponentSsoOptions` directly, with their field names.
    Configured function ``...Options`` values are saved in closures, keeping the
    algorithm interface consistent with Python calling conventions and avoiding ignored option
    cells.
    ``CandidateSpaceFactories`` accepts a domain-to-region factory or a tuple
    of component factories. Bind geometric configuration on those factories;
    each returned candidate owns its initialization and trimming methods.
    A closure is a nested function that retains configuration from its enclosing function.
    It applies saved options each time the algorithm calls the configured function.

    Parameters
    ----------
    solution_space_type : {"box", "component"}
        Option subclass to construct, case insensitive.
    options : mapping, optional
        Base option names and values. A ``None`` value is blank and keeps the option
        default, as an empty batch cell does. Use ``"off"``, not ``None``, to disable
        ``LoggingLevel`` records.
    **keywords : object
        Values overriding duplicate keys in ``options``, with the same blank ``None`` rule.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Fully validated option object with configured function options captured in
        closures.

    Raises
    ------
    ValueError
        If ``solution_space_type`` is not ``"box"`` or ``"component"``. If an option name is
        unknown. If configured function options set a value that the workflow passes. If an
        option validator rejects a value.
    TypeError
        If options are given for a value that cannot be called, or an option validator
        rejects a value. An invalid option value raises ``ValueError`` or ``TypeError``,
        depending on the option and the value.
    """

    supplied = {**dict(options or {}), **keywords}
    mode = solution_space_type.casefold()
    if mode == "box":
        return _build_options(BoxSsoOptions, {}, _options_from_table(supplied, BoxSsoOptions))
    if mode == "component":
        return _build_options(
            ComponentSsoOptions, {}, _options_from_table(supplied, ComponentSsoOptions)
        )
    raise ValueError("solution_space_type must be 'box' or 'component'")


def _callback_keywords(
    raw_options: object,
    *,
    callback_name: str = "callback",
) -> dict[str, object] | None:
    """Normalize a mapping or a flat name/value sequence of options for a configured function.

    Parameters
    ----------
    raw_options : object
        Mapping of option names to values, or a flat sequence of name/value pairs such as
        ``("Passes", "full", "Slack", 0.1)``.
    callback_name : str, default="callback"
        Configured function name used for aliases and error messages.

    Returns
    -------
    dict[str, object] | None
        Normalized snake-case keywords, or ``None`` when ``raw_options`` is neither a mapping
        nor a name/value sequence.

    Raises
    ------
    ValueError
        If an option sets a value that the workflow passes to callbacks, such as a work cap
        or the random generator. The message names the option and the SSO option to use.
    """

    def item(name: object, value: object) -> tuple[str, object]:
        """Normalize one configured function option name/value pair.

        Parameters
        ----------
        name : object
            Stable programmatic name used for lookup and saved records.
        value : object
            Option value paired with ``name``. Supported enum spellings are converted for the
            configured function's Python interface.

        Returns
        -------
        tuple[str, object]
            Normalized snake-case option name and its converted configured function value.

        Raises
        ------
        ValueError
            If the normalized name is a value that the workflow passes.
        """
        normalized = _callback_keyword_name(str(name))
        if callback_name == "trimmer" and normalized == "trimming_slack":
            normalized = "slack"
        if normalized in _WORKFLOW_CALLBACK_VALUES:
            raise ValueError(
                f"{callback_name} options cannot set {name!r}: the workflow passes "
                f"{normalized!r} to the callback; set {_WORKFLOW_CALLBACK_VALUES[normalized]} "
                "instead"
            )
        if normalized == "passes" and isinstance(value, str):
            value = TrimmingPasses(value.casefold().replace("-", "_"))
        elif normalized == "mode" and isinstance(value, str):
            value = _enum_value("trimming_order", value)
        elif normalized == "selection" and isinstance(value, str):
            value = value.casefold().replace("-", "_")
        elif (
            normalized == "boundary_refinement_steps"
            and isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) == 1
        ):
            # A table cell can give this iteration limit as a one-element list, such as [8].
            value = value[0]
        return normalized, value

    if isinstance(raw_options, Mapping):
        return dict(item(name, value) for name, value in raw_options.items())
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        options = tuple(raw_options)
        if len(options) % 2 == 0 and all(isinstance(name, str) for name in options[::2]):
            return dict(
                item(name, value) for name, value in zip(options[::2], options[1::2], strict=True)
            )
    return None


def _configure_callback(
    callback: object,
    raw_options: object,
    *,
    callback_name: str = "callback",
) -> object:
    """Create a nested function that retains option values for later calls.

    The workflow calls the supplied function during execution; this makes it a callback. The
    enclosing wrapper retains options for later calls, a closure.

    A mapping or name/value sequence binds keyword options. A bound option replaces a workflow
    keyword of the same name, such as ``passes`` or ``slack``. Options cannot set a value
    that the workflow passes, such as ``controls``, a work cap, or ``rng``. A sequence that is
    not name/value pairs is appended to the positional arguments.

    Parameters
    ----------
    callback : object
        Configured function to wrap.
    raw_options : object
        ``None`` or an empty sequence (no binding), a mapping, a name/value sequence, or a
        positional sequence.
    callback_name : str, default="callback"
        Configured function name used for aliases and error messages.

    Returns
    -------
    object
        ``callback`` unchanged when there are no options; otherwise a wrapper with the same
        name and documentation that applies the bound options on every call.

    Raises
    ------
    TypeError
        If options are given for a value that cannot be called, or ``raw_options`` is neither
        a mapping nor a sequence.
    ValueError
        If an option sets a value that the workflow passes.
    """

    if raw_options is None or (
        isinstance(raw_options, Sequence)
        and not isinstance(raw_options, (str, bytes))
        and len(raw_options) == 0
    ):
        return callback
    if not callable(callback):
        raise TypeError("callback options require a callable callback")
    configured_callback = cast(Callable[..., object], callback)

    def bind_nested(mapping: dict[str, object]) -> dict[str, object]:
        """Recursively bind option values for configured functions owned by configured functions.

        Parameters
        ----------
        mapping : dict[str, object]
            Option mapping in which a nested configured function and its keyword options are bound.

        Returns
        -------
        dict[str, object]
            ``mapping``, changed in place: each nested ``...Options`` entry is removed, and its
            target configured function is replaced by a wrapper that binds those options.
        """
        for options_name, target_name in _NESTED_CALLBACK_OPTIONS.items():
            if options_name not in mapping:
                continue
            nested_options = mapping.pop(options_name)
            nested_callback = mapping.get(
                target_name,
                _NESTED_CALLBACK_DEFAULTS[target_name],
            )
            mapping[target_name] = _configure_callback(
                nested_callback,
                nested_options,
                callback_name=target_name,
            )
        return mapping

    keywords = _callback_keywords(raw_options, callback_name=callback_name)
    if keywords is not None:
        keywords = bind_nested(keywords)

        @wraps(configured_callback)
        def configured_keywords(*args: object, **kwargs: object) -> object:
            """Invoke the configured function; bound options replace equal workflow keywords.

            Parameters
            ----------
            *args : object
                Positional arguments supplied by the workflow at call time.
            **kwargs : object
                Workflow keywords; a bound option of the same name replaces one.

            Returns
            -------
            object
                Value returned by the configured function.
            """
            return configured_callback(*args, **{**kwargs, **keywords})

        return configured_keywords
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        options = tuple(raw_options)

        @wraps(configured_callback)
        def configured_positional(*args: object, **kwargs: object) -> object:
            """Append an explicitly positional configured function option sequence.

            Parameters
            ----------
            *args : object
                Positional arguments supplied by the batch algorithm at call time.
            **kwargs : object
                Keywords forwarded unchanged to the configured function.

            Returns
            -------
            object
                Value returned by the configured function after appending ``options``.
            """
            return configured_callback(*args, *options, **kwargs)

        return configured_positional
    raise TypeError("callback options must be a mapping or a sequence")


def _scaled_schedule(schedule: Schedule, scale: float) -> Schedule:
    """Return a sample schedule with each entry scaled, rounded down, and at least one.

    Parameters
    ----------
    schedule : int or tuple of int
        Positive sample counts of one phase.
    scale : float
        Common factor in ``(0, 1]``.

    Returns
    -------
    int or tuple of int
        ``max(1, floor(entry * scale))`` for each entry, in the input form.
    """
    if isinstance(schedule, int):
        return max(1, math.floor(schedule * scale))
    return tuple(max(1, math.floor(entry * scale)) for entry in schedule)


def _resolved_case_options(
    options: BoxSsoOptions | ComponentSsoOptions,
) -> BoxSsoOptions | ComponentSsoOptions:
    """Return equivalent options with explicit phase schedules and phase iteration limits.

    The resolved form states what each phase executes, so case limits can cap it and two
    cases can be compared by their executed settings.

    Parameters
    ----------
    options : BoxSsoOptions or ComponentSsoOptions
        Validated case options.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Options of the same type with ``exploration_samples``, ``consolidation_samples``,
        and both phase iteration limits explicit, and ``maximum_iterations=None``. The run
        behavior does not change.
    """
    exploration, consolidation = options.phase_iterations()
    return replace(
        options,
        exploration_samples=options._phase_schedule(OptimizationPhase.EXPLORATION),
        consolidation_samples=options._phase_schedule(OptimizationPhase.CONSOLIDATION),
        maximum_iterations=None,
        maximum_exploration_iterations=exploration,
        maximum_consolidation_iterations=consolidation,
    )


def _apply_case_limits(
    options: Sequence[BoxSsoOptions | ComponentSsoOptions],
    limits: BatchCaseLimits,
    case_ids: Sequence[str],
) -> list[BoxSsoOptions | ComponentSsoOptions]:
    """Apply common batch case limits and warn when they change or equalize cases.

    The function resolves every case first (:func:`_resolved_case_options`). It then applies
    the limits of :class:`BatchCaseLimits`. The sample limit is one factor,
    ``min(1, sample_count / largest)``, applied to every phase schedule entry of every case,
    rounded down and at least one. The iteration limit caps each phase iteration limit. The
    evaluation limit caps the total evaluation cap. Options are validated again when they
    are rebuilt.

    Parameters
    ----------
    options : sequence of BoxSsoOptions or ComponentSsoOptions
        Validated options of every case, in case order.
    limits : BatchCaseLimits
        Common limits.
    case_ids : sequence of str
        Case identifiers, in case order, for the warning messages.

    Returns
    -------
    list of BoxSsoOptions or ComponentSsoOptions
        Executed options of every case, in case order.

    Warns
    -----
    CaseLimitsWarning
        When the limits change the executed settings of a case, and when they make two cases
        with different resolved options execute equal options.

    Notes
    -----
    One factor for the whole batch keeps the ratios between the declared sample counts
    before rounding. A factor per case would make every case equal in size. The number of
    samples ``number_samples`` scales with the same factor, so the executed options state
    the limited values everywhere. Evaluation caps never change the iteration limits, so the
    iteration cap and the evaluation cap act independently.
    """
    effective = [_resolved_case_options(item) for item in options]
    scale = 1.0
    if limits.sample_count is not None:
        largest = 1
        for item in effective:
            for phase in (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION):
                schedule = item._phase_schedule(phase)
                largest = max(largest, schedule if isinstance(schedule, int) else max(schedule))
        scale = min(1.0, limits.sample_count / largest)
    executed: list[BoxSsoOptions | ComponentSsoOptions] = []
    for item in effective:
        # Start from the resolved values. Each active limit replaces only its own settings.
        number_samples = item.number_samples
        exploration_samples = item.exploration_samples
        consolidation_samples = item.consolidation_samples
        maximum_exploration_iterations = item.maximum_exploration_iterations
        maximum_consolidation_iterations = item.maximum_consolidation_iterations
        maximum_function_evaluations = item.maximum_function_evaluations
        if limits.sample_count is not None:
            number_samples = _scaled_schedule(item.number_samples, scale)
            exploration_samples = _scaled_schedule(
                item._phase_schedule(OptimizationPhase.EXPLORATION), scale
            )
            consolidation_samples = _scaled_schedule(
                item._phase_schedule(OptimizationPhase.CONSOLIDATION), scale
            )
        if limits.maximum_iterations is not None:
            exploration, consolidation = item.phase_iterations()
            maximum_exploration_iterations = min(exploration, limits.maximum_iterations)
            maximum_consolidation_iterations = min(consolidation, limits.maximum_iterations)
        if limits.maximum_function_evaluations is not None:
            current = item.maximum_function_evaluations
            maximum_function_evaluations = (
                limits.maximum_function_evaluations
                if current is None
                else min(current, limits.maximum_function_evaluations)
            )
        executed.append(
            replace(
                item,
                number_samples=number_samples,
                exploration_samples=exploration_samples,
                consolidation_samples=consolidation_samples,
                maximum_exploration_iterations=maximum_exploration_iterations,
                maximum_consolidation_iterations=maximum_consolidation_iterations,
                maximum_function_evaluations=maximum_function_evaluations,
            )
        )
    changed = [
        case_id
        for case_id, before, after in zip(case_ids, effective, executed, strict=True)
        if before != after
    ]
    if changed:
        warnings.warn(
            f"case_limits changed the executed settings of cases {', '.join(changed)}. "
            "BatchSsoRun.executed_options records the settings that ran.",
            CaseLimitsWarning,
            stacklevel=3,
        )
    equal_pairs = [
        f"{case_ids[first]} and {case_ids[second]}"
        for first in range(len(effective))
        for second in range(first + 1, len(effective))
        if effective[first] != effective[second] and executed[first] == executed[second]
    ]
    if equal_pairs:
        warnings.warn(
            f"case_limits made these cases execute equal settings: {'; '.join(equal_pairs)}. "
            "Their comparison cannot show the effect of their declared differences.",
            CaseLimitsWarning,
            stacklevel=3,
        )
    return executed


def iter_batch_sso_stochastic_analysis(
    cases: Sequence[BatchCase] | str | Path,
    evaluator: DesignEvaluator,
    initial_design: object,
    design_space_lower: ArrayLike,
    design_space_upper: ArrayLike,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: InputLimits | None = None,
    rng: np.random.Generator | int | None = None,
    retain_optimization_results: bool = True,
    case_limits: BatchCaseLimits | None = None,
) -> Iterator[BatchSsoRun]:
    """Yield reproducible box or component solution space optimization (SSO) analyses.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`. A table uses
        the public CamelCase column names, and an unknown column raises ``ValueError``. Constructed
        cases and ``fixed_options`` use the Python option field names.
    evaluator : DesignEvaluator
        Shared evaluator; ``evaluator_factory`` can create isolated instances.
    initial_design : object
        Initial design forwarded to the selected optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Full design-domain bounds.
    component_layout : ComponentLayout, optional
        Supplying a layout selects component SSO; omission selects box SSO.
    fixed_options : mapping, optional
        Options applied to every case before case-specific overrides.
    evaluator_factory : callable, optional
        Factory that receives each case and creates its isolated evaluator.
        When omitted, the shared ``evaluator`` instance is reused.
    box_optimizer : callable
        Box-SSO optimizer used when ``component_layout`` is omitted.
    box_postprocessor : callable
        Converts each box optimization result to its batch metrics.
    component_optimizer : callable
        Component-SSO optimizer used when ``component_layout`` is supplied.
    component_postprocessor : callable
        Converts each component optimization result to its batch metrics.
    input_limits : InputLimits or None, optional
        Limits used only when ``cases`` is a comma-separated values (CSV) or workbook path.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    retain_optimization_results : bool, default=True
        If true, each record includes the full optimization trace. Explicit ``False``
        retains final spaces and metrics while yielding ``None`` for the trace. Optimization
        and postprocessing still use complete evidence and unchanged options.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case. They are one ratio-preserving
        sample factor, a cap on each phase iteration limit, and a cap on the total
        evaluation cap. The limits take precedence over the fixed and case options. ``None``
        applies no limit.

    Yields
    -------
    BatchSsoRun
        One completed case, final space, metrics, executed options, and optionally its full
        trace.

    Raises
    ------
    TypeError
        If the retention flag is not Boolean, ``case_limits`` is not ``BatchCaseLimits`` or
        ``None``, or an evaluator violates its protocol.
    ValueError
        If cases, bounds, or options are invalid. Options are checked on first advancement.

    Warns
    -----
    CaseLimitsWarning
        On first advancement, when ``case_limits`` changes the executed settings of a case,
        and when it makes two cases with different options execute equal options.

    Notes
    -----
    First advancement validates every case's options before any model work. With
    ``case_limits``, it then resolves every case, applies the limits to all cases together,
    and validates the executed options, also before any model work. A reduced batch that
    keeps the declared sample ratios suits tutorials and quick checks. Fixed options cannot
    do this, because case options override them. The reduction is cheaper and can give
    lower-quality regions than the declared settings.
    Subsequent advancement runs one case. Completed traces are not accumulated.
    Every case receives a full copy (``designoptpy.core.sampling.copy_generator``) of one
    starting random number generator (RNG) built from ``rng``, so all cases start from the
    same state. Giving compared cases the same random stream is called common random
    numbers. Matched starts do not guarantee identical later draws when cases consume
    randomness differently. Pass an integer ``rng`` to reproduce the starts across batch
    invocations.
    Retain yielded records for later sample-level analysis, or retain only metrics
    for comparison plots. Metrics-only retention removes later trace analysis;
    it does not reduce search thoroughness or change the optimized result.
    Optimizer progress remains live. Failures receive case notes and stop the iterator.
    """

    if not isinstance(retain_optimization_results, bool):
        raise TypeError("retain_optimization_results must be Boolean")
    if case_limits is not None and not isinstance(case_limits, BatchCaseLimits):
        raise TypeError("case_limits must be BatchCaseLimits or None")

    processed = _validate_batch_cases(
        read_batch_cases(cases, limits=input_limits) if isinstance(cases, (str, Path)) else cases
    )
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator must implement the DesignEvaluator protocol")
    fixed = dict(fixed_options or {})
    design_space = Box(
        np.asarray(design_space_lower, dtype=float),
        np.asarray(design_space_upper, dtype=float),
    )
    prepared_options: list[BoxSsoOptions | ComponentSsoOptions] = []
    for case in processed:
        try:
            # A table has the public column names. Constructed cases keep Python names.
            prepared: BoxSsoOptions | ComponentSsoOptions
            if component_layout is None:
                prepared = _build_options(
                    BoxSsoOptions,
                    fixed,
                    _options_from_table(case.options, BoxSsoOptions)
                    if case.from_table
                    else case.options,
                )
            else:
                prepared = _build_options(
                    ComponentSsoOptions,
                    fixed,
                    _options_from_table(case.options, ComponentSsoOptions)
                    if case.from_table
                    else case.options,
                )
        except (TypeError, ValueError) as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        prepared_options.append(prepared)
    # The limits act on all cases together, after every case option is valid.
    if case_limits is not None:
        prepared_options = _apply_case_limits(
            prepared_options, case_limits, [case.id for case in processed]
        )
    baseline = np.random.default_rng(rng)
    for case, prepared in zip(processed, prepared_options, strict=True):
        try:
            current_evaluator = (
                evaluator
                if evaluator_factory is None
                else _create_evaluator(evaluator_factory, case)
            )
            if component_layout is None:
                box_result = box_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    options=cast(BoxSsoOptions, prepared),
                    rng=copy_generator(baseline),
                )
                completed = BatchSsoRun(
                    case,
                    box_result.candidate_box,
                    box_postprocessor(box_result),
                    box_result if retain_optimization_results else None,
                    prepared,
                )
                del box_result
            else:
                component_result = component_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    component_layout,
                    options=cast(ComponentSsoOptions, prepared),
                    rng=copy_generator(baseline),
                )
                completed = BatchSsoRun(
                    case,
                    component_result.candidate_regions,
                    component_postprocessor(component_result),
                    component_result if retain_optimization_results else None,
                    prepared,
                )
                del component_result
        except Exception as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        yield completed
        del completed
