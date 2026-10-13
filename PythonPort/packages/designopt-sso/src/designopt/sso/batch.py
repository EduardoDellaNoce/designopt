"""Run reproducible batches of solution space studies.

Batch tables use exact ``ID`` and ``ReferenceID`` columns to identify cases. Every remaining cell is
an option.
Python snake-case names and public CamelCase names map to typed solution space optimization
(SSO) options.
By default, cases receive separate copies of one baseline random-generator state.
An explicit SSO batch seed overrides each case's random_state. Without that seed, explicit case
states control their starts and can differ. Matched starts support controlled comparisons.
Matching initial states does not ensure identical later draws when cases consume randomness
differently.
Snake-case names join lowercase words with underscores. CamelCase names join words with capital
letters.
A typed options object stores validated named fields instead of unrestricted option keys.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import csv
import inspect
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import partial, wraps
from numbers import Real
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.io import (
    WorkbookReadLimits,
    iter_bounded_worksheet_rows,
    parse_spreadsheet_value,
    preflight_workbook_worksheets,
)
from designopt.core.resources import ResourceBudgetPolicy

from ._geometry_policy import GeometryWorkPolicy
from ._work import SsoResourcePolicy
from .box import (
    box_measure_volume,
    growth_rate_adaptation_volume,
    optimize_box,
    postprocess_box,
    sample_box,
    trim_box,
    trimming_order,
)
from .component import (
    balanced_component_choice,
    choose_component_trim_result,
    optimize_components,
    postprocess_components,
    preserve_viable_cut_cost,
    trim_components,
)
from .evaluation import DesignEvaluator
from .models import (
    Box,
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    LeannessPolicy,
    RequirementSpace,
    TrimmingOrderMode,
    TrimmingPasses,
)
from .regions import ComponentLayout, sample_individual_feasible
from .regions.sampling import _validate_sampling_limits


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
        Validated or pending scoped workflow options.
    """

    id: str
    reference_id: str
    options: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("batch case ID must not be empty")
        if not isinstance(self.reference_id, str):
            raise TypeError("batch case reference_id must be a string")
        if not isinstance(self.options, Mapping):
            raise TypeError("batch case options must be a mapping")
        if any(not isinstance(name, str) for name in self.options):
            raise TypeError("batch case option names must be strings")
        ImmutableArrayRecord.__post_init__(self)


class ZeroArgumentEvaluatorFactory(Protocol):
    """Factory creating a fresh evaluator without case context."""

    def __call__(self) -> DesignEvaluator:
        """Return a fresh design evaluator."""


class CaseEvaluatorFactory(Protocol):
    """Factory creating a fresh evaluator for one batch case."""

    def __call__(self, case: BatchCase) -> DesignEvaluator:
        """Return a fresh design evaluator configured for ``case``."""


type BatchEvaluatorFactory = ZeroArgumentEvaluatorFactory | CaseEvaluatorFactory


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


def _parse_value(value: object, *, resource_policy: ResourceBudgetPolicy | None) -> object:
    """Parse one spreadsheet value, mapping blank cells/strings to ``None``."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return parse_spreadsheet_value(value, resource_policy=resource_policy)


def _csv_rows(
    path: Path,
    limits: WorkbookReadLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read a UTF-8-with-byte order mark (BOM)-compatible comma-separated values (CSV) into headers
    and row mappings.
    """
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = list(reader.fieldnames or [])
        if len(headers) > limits.maximum_columns:
            raise ValueError(
                f"batch CSV contains {len(headers):,} columns; the configured limit is "
                f"{limits.maximum_columns:,}"
            )
        if any(len(header) > limits.maximum_cell_text_length for header in headers):
            raise ValueError(
                "batch CSV header exceeds the configured "
                f"{limits.maximum_cell_text_length:,}-character cell limit"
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
                if isinstance(value, str) and len(value) > limits.maximum_cell_text_length:
                    raise ValueError(
                        f"batch CSV cell contains {len(value):,} characters; the configured "
                        f"limit is {limits.maximum_cell_text_length:,}"
                    )
            rows.append(values)
        return headers, rows


def _workbook_rows(
    path: Path,
    limits: WorkbookReadLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read the active Excel sheet in value-only mode and close the workbook."""
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Excel batch input requires the optional dependency: pip install 'designopt-core[io]'"
        ) from error
    worksheet_info = preflight_workbook_worksheets(path, limits)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook.active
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
        if any(len(header) > limits.maximum_cell_text_length for header in headers):
            raise ValueError(
                "batch worksheet header exceeds the configured "
                f"{limits.maximum_cell_text_length:,}-character cell limit"
            )
        rows: list[dict[str, object]] = []
        for row in values:
            if len(row) != len(headers):
                raise ValueError("batch worksheet rows must match the header column count")
            for value in row:
                if isinstance(value, str) and len(value) > limits.maximum_cell_text_length:
                    raise ValueError(
                        f"batch worksheet cell contains {len(value):,} characters; the "
                        f"configured limit is {limits.maximum_cell_text_length:,}"
                    )
            rows.append(dict(zip(headers, row, strict=True)))
        return headers, rows
    finally:
        workbook.close()


def read_batch_cases(
    filename: str | Path,
    *,
    limits: WorkbookReadLimits | ResourceBudgetPolicy | None = None,
) -> tuple[BatchCase, ...]:
    """Read cases from a comma-separated values (CSV) or Excel batch table.

    Parameters
    ----------
    filename : str or pathlib.Path
        ``.csv``, ``.xlsx``, or ``.xlsm`` file.  Excel support requires the
        package's optional ``io`` dependency.
    limits : WorkbookReadLimits or ResourceBudgetPolicy or None, optional
        Resource policy for CSV or workbook bytes, rows, columns, cells, and text.

    Returns
    -------
    tuple of BatchCase
        Cases in source-row order. Empty option cells become ``None`` and inherit
        fixed run policies. IDs are stripped of surrounding whitespace; blank IDs reject.
        Row/cell limits include the header in both CSV and Excel. Shared resource
        policies also bound parsed literal depth and produced elements.

    Raises
    ------
    ValueError
        If the suffix is unsupported or exact ``ID``/``ReferenceID`` headers
        are absent.
    ImportError
        If Excel input is requested without ``openpyxl``.
    """

    path = Path(filename)
    resource_limits = (
        WorkbookReadLimits.from_policy(limits)
        if isinstance(limits, ResourceBudgetPolicy)
        else WorkbookReadLimits()
        if limits is None
        else limits
    )
    if not isinstance(resource_limits, WorkbookReadLimits):
        raise TypeError("limits must be WorkbookReadLimits, ResourceBudgetPolicy, or None")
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
    literal_policy = limits if isinstance(limits, ResourceBudgetPolicy) else None
    for row_number, row in enumerate(rows, start=2):
        raw_id = row["ID"]
        if raw_id is None or not str(raw_id).strip():
            raise ValueError(f"batch table row {row_number} has an empty ID")
        cases.append(
            BatchCase(
                str(raw_id).strip(),
                "" if row["ReferenceID"] is None else str(row["ReferenceID"]).strip(),
                {
                    name: _parse_value(row.get(name), resource_policy=literal_policy)
                    for name in option_names
                },
            )
        )
    return tuple(cases)


def _validate_batch_cases(cases: object) -> tuple[BatchCase, ...]:
    """Construct and validate a batch-case sequence before any run starts."""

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
    factory: BatchEvaluatorFactory,
    case: BatchCase,
) -> DesignEvaluator:
    """Invoke a zero-argument or case-aware factory without masking failures."""

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError) as error:
        raise TypeError("evaluator_factory must expose an inspectable call signature") from error
    try:
        signature.bind(case)
    except TypeError:
        try:
            signature.bind()
        except TypeError as error:
            raise TypeError(
                "evaluator_factory must accept either zero arguments or one BatchCase"
            ) from error
        evaluator = cast(ZeroArgumentEvaluatorFactory, factory)()
    else:
        evaluator = cast(CaseEvaluatorFactory, factory)(case)
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator_factory must return a DesignEvaluator")
    return evaluator


def iter_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: BatchEvaluatorFactory | None = None,
    seed: int | None = None,
) -> Iterator[BatchRun]:
    """Yield generic cases with isolated evaluators and identical random number generator (RNG)
    starts.

    ``case.options`` overrides ``fixed_options``.  ``runner`` is called with
    keyword arguments ``evaluator`` and ``rng`` plus the merged options.  A new
    generator seeded with ``seed`` is created per case.

    Yields
    -------
    BatchRun
        One complete runner output paired with its case, in input order.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    runner : Callable[..., object]
        Function called once per case with ``evaluator``, ``rng``, and the merged option keywords.
    fixed_options : Mapping[str, object] | None
        Options applied to every batch case before case-specific overrides.
    evaluator_factory : BatchEvaluatorFactory | None
        Optional factory that creates an evaluator per case. It can accept no arguments or the
        current case.
    seed : int | None
        Random-state input used to make operations that draw random samples reproducible.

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
    baseline = np.random.default_rng(seed)
    for case in processed:
        options = {
            **fixed,
            **{name: value for name, value in case.options.items() if value is not None},
        }
        try:
            evaluator = (
                None if evaluator_factory is None else _create_evaluator(evaluator_factory, case)
            )
            result = runner(evaluator=evaluator, rng=_batch_generator(None, baseline), **options)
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
    design_space_lower: object,
    design_space_upper: object,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: BatchEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: WorkbookReadLimits | ResourceBudgetPolicy | None = None,
    seed: int | None = None,
) -> BatchSsoResult:
    """Run reproducible box or component solution space optimization (SSO) batches.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`.
    evaluator : DesignEvaluator
        Shared evaluator; ``evaluator_factory`` can create isolated instances.
    initial_design : object
        Initial design forwarded to the selected optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Full design-domain bounds.
    component_layout : ComponentLayout or None
        Select component SSO with a layout; otherwise select box SSO.
    fixed_options : mapping or None
        Options applied before each case's nonblank overrides.
    evaluator_factory : callable or None
        Zero-argument or case-aware factory creating isolated evaluators.
    box_optimizer, component_optimizer : callable
        Optimizers for the selected box or component workflow.
    box_postprocessor, component_postprocessor : callable
        Convert full optimization results into scientific metric summaries.
    input_limits : WorkbookReadLimits or ResourceBudgetPolicy or None
        Resource limits for input comma-separated values (CSV) or workbook tables.
    seed : int or None
        A non-None seed initializes every case independently and overrides its
        prepared ``random_state``. ``None`` uses each explicit case state, or a
        copy of the common baseline state when that case state is also None.

    Returns
    -------
    BatchSsoResult
        Aligned cases, final spaces, metrics, and all full optimization traces.

    Raises
    ------
    TypeError
        If the evaluator or an injected factory violates the evaluator protocol.
    ValueError
        If cases, bounds, or options are invalid. All options are checked before execution.

    Notes
    -----
    Every case option is validated before model work. By default, cases start from
    separate copies of one baseline random number generator (RNG) state. An explicit
    batch seed takes precedence over every prepared case ``random_state``.
    Without a batch seed, each explicit case state controls that case; supplied generators
    are copied. Different case states can intentionally remove matching.
    Matched starts control initial sampling variation, not later random-draw sequences.
    Use an explicit seed or case state to reproduce starts across batch invocations.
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
        seed=seed,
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
    evaluator_factory: BatchEvaluatorFactory | None = None,
    seed: int | None = None,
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
        Zero-argument or case-aware factory producing each case evaluator.
    seed : int or None
        Identical independent random number generator starts for each case.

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
                seed=seed,
            )
        )
    )


_OPTION_NAME_ALIASES = {
    "requirement_spaces_type": "requirement_space",
    "number_samples_per_iteration": "number_samples",
    "number_samples_per_iteration_exploration": "exploration_samples",
    "number_samples_per_iteration_consolidation": "consolidation_samples",
    "use_adaptive_growth_rate": "adaptive_growth",
    "do_not_adapt_growth_rate_on_full_purity": "do_not_adapt_on_full_purity",
    "minimum_growth_purity": "minimum_purity_for_adaptation",
    "maximum_growth_purity": "maximum_purity_for_adaptation",
    "minimum_growth_adaptation_factor": "minimum_growth_factor",
    "maximum_growth_adaptation_factor": "maximum_growth_factor",
    "target_accepted_ratio_exploration": "target_accepted_fraction",
    "tolerance_geometry_change_exploration": "exploration_geometry_tolerance",
    "tolerance_purity_exploration": "exploration_purity",
    "max_function_evaluations_exploration": "maximum_exploration_evaluations",
    "max_function_evaluations_consolidation": "maximum_consolidation_evaluations",
    "maximum_trimming_passes": "maximum_trimming_passes",
    "maximum_shape_samples": "maximum_shape_samples",
    "tolerance_purity_consolidation": "consolidation_purity",
    "max_iter": "maximum_iterations",
    "max_function_evaluations": "maximum_function_evaluations",
    "max_iter_exploration": "maximum_exploration_iterations",
    "max_iter_consolidation": "maximum_consolidation_iterations",
    "fix_iter_number_exploration": "fixed_exploration_iterations",
    "fix_iter_number_consolidation": "fixed_consolidation_iterations",
    "passes_criterion": "trimming_passes",
    "minimum_number_padding_samples": "minimum_padding",
    "maximum_number_padding_samples": "maximum_padding",
    "use_padding_samples_in_trimming": "use_padding",
    "use_previous_evaluated_samples_consolidation": "reuse_previous_samples",
    "save_iteration_evaluated_design_samples_data": "save_evaluated_samples",
    "save_iteration_evaluation_output_data": "save_evaluation_output",
    "save_iteration_design_score_data": "save_design_score",
    "save_iteration_is_good_performance_data": "save_is_good_performance",
    "save_iteration_is_physically_feasible_data": "save_is_physically_feasible",
    "save_iteration_is_acceptable_data": "save_is_acceptable",
    "save_iteration_is_useful_data": "save_is_useful",
    "save_iteration_candidate_box_before_trim_data": "save_candidate_box_before_trim",
    "save_iteration_candidate_box_after_trim_data": "save_candidate_box_after_trim",
    "save_iteration_padding_samples_used_data": "save_padding_samples",
    "save_iteration_sampling_box_before_trim_data": "save_sampling_box_before_trim",
    "save_iteration_sampling_box_after_trim_data": "save_sampling_box_after_trim",
    "save_iteration_candidate_spaces_before_trim_data": "save_candidate_regions_before_trim",
    "save_iteration_candidate_spaces_after_trim_data": "save_candidate_regions_after_trim",
    "save_iteration_all_data": "save_all",
    "random_stream": "random_state",
    "sampling_method_function": "sampler",
    "growth_adaptation_factor_function": "growth_adaptation",
    "trimming_order_function": "trimming_orderer",
    "trimming_operation_function": "trimmer",
    "measure_function": "measure",
    "candidate_space_sampling_function": "candidate_sampler",
    "trimming_cost_function": "cut_cost",
    "trimming_component_choice_function": "component_choice",
    "trimming_optimal_choice_function": "optimal_choice",
    "candidate_space_factories": "candidate_factories",
    "shape_type": "shape_type",
    "shape_type_exploration": "shape_type_exploration",
    "shape_type_consolidation": "shape_type_consolidation",
}

_CONFIGURED_FUNCTION_OPTIONS = {
    "sampling_method_options": "sampler",
    "growth_adaptation_factor_options": "growth_adaptation",
    "trimming_order_options": "trimming_orderer",
    "trimming_operation_options": "trimmer",
    "measure_options": "measure",
    "candidate_space_sampling_options": "candidate_sampler",
    "trimming_cost_options": "cut_cost",
    "trimming_component_choice_options": "component_choice",
    "trimming_optimal_choice_options": "optimal_choice",
}


_DEFAULT_BOX_CALLBACKS: Mapping[str, object] = {
    "sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
    "trimmer": trim_box,
    "measure": box_measure_volume,
}

_DEFAULT_COMPONENT_CALLBACKS: Mapping[str, object] = {
    "padding_sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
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

_CALLBACK_OPTION_ALIASES = {
    "trimming_passes": "passes",
    "random_stream": "rng",
    "random_state": "rng",
    "use3_d_operations": "use_3d_operations",
    "max_number_padding_samples": "maximum_padding",
    "use_design_space_for_sampling": "sample_design_space",
    "max_iterations": "maximum_batches",
    "max_function_evaluations": "maximum_evaluations",
    "maximum_function_evaluations": "maximum_evaluations",
    "number_generated_candidate_samples": "number_candidate_samples",
    "line_walk_steps": "steps_per_sample",
    "selection_criterion": "selection",
    "order_preference": "mode",
}


def _snake_case(name: str) -> str:
    """Normalize snake_case or CamelCase option spelling and apply public aliases."""
    normalized = re.sub(r"(?<!^)(?=[A-Z])", "_", name).casefold()
    return _OPTION_NAME_ALIASES.get(normalized, normalized)


def _enum_value(name: str, value: object) -> object:
    """Coerce known string-valued public options to their enum input and result rules."""
    if (
        name
        in {
            "maximum_function_evaluations",
            "maximum_exploration_evaluations",
            "maximum_consolidation_evaluations",
            "maximum_trimming_passes",
        }
        and isinstance(value, Real)
        and value == np.inf
    ):
        return None
    if name == "requirement_space" and isinstance(value, str):
        return RequirementSpace.parse(value)
    if name == "apply_leanness" and isinstance(value, str):
        return LeannessPolicy(value.casefold().replace("-", "_"))
    if name == "trimming_passes" and isinstance(value, str):
        return TrimmingPasses(value.casefold().replace("-", "_"))
    if name == "trimming_order" and isinstance(value, str):
        aliases = {
            "score-low-to-high": TrimmingOrderMode.LOW_TO_HIGH,
            "score-high-to-low": TrimmingOrderMode.HIGH_TO_LOW,
            "score": TrimmingOrderMode.BOTH,
        }
        normalized = value.casefold()
        if normalized in aliases:
            return aliases[normalized]
        return TrimmingOrderMode(normalized.replace("-", "_"))
    return value


def _build_options[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    option_type: type[OptionsT],
    fixed: Mapping[str, object],
    specific: Mapping[str, object],
) -> OptionsT:
    """Merge, normalize, bind configured functions, and validate one typed option object."""
    accepted = {field.name for field in fields(option_type) if field.init}
    inherited_names = {_snake_case(name) for name in fixed}
    combined = {
        **fixed,
        **{
            name: value
            for name, value in specific.items()
            if value is not None or _snake_case(name) not in inherited_names
        },
    }
    values: dict[str, object] = {}
    unknown: list[str] = []
    callback_options: dict[str, object] = {}
    candidate_inherits_padding = False
    save_all = False
    save_padding = False
    for original, value in combined.items():
        name = _snake_case(original)
        if name in _CONFIGURED_FUNCTION_OPTIONS:
            callback_name = _CONFIGURED_FUNCTION_OPTIONS[name]
            if option_type is ComponentSsoOptions and callback_name == "sampler":
                callback_name = "padding_sampler"
            callback_options[callback_name] = value
            continue
        if name == "save_all":
            save_all = bool(value)
            continue
        if name == "save_padding_samples":
            save_padding = bool(value)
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
        if callback_name in accepted:
            values.setdefault(callback_name, defaults[callback_name])
    if option_type is ComponentSsoOptions and "candidate_sampler" in callback_options:
        values.setdefault("candidate_sampler", sample_individual_feasible)
    if option_type is ComponentSsoOptions and "padding_sampler" in values:
        candidate_options = callback_options.get("candidate_sampler")
        candidate_keywords = _callback_keywords(candidate_options)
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
    if save_all:
        values.update(
            save_evaluated_samples=True,
            save_evaluation_output=True,
            save_design_score=True,
            save_is_good_performance=True,
            save_is_physically_feasible=True,
            save_is_acceptable=True,
            save_is_useful=True,
            # Preserve the earlier interface's grouped inspection values.
            save_samples=True,
            save_evaluation=True,
            save_labels=True,
            save_spaces=True,
        )
        if option_type is BoxSsoOptions:
            values.update(
                save_candidate_box_before_trim=True,
                save_candidate_box_after_trim=True,
            )
        else:
            values.update(
                save_sampling_box_before_trim=True,
                save_sampling_box_after_trim=True,
                save_candidate_regions_before_trim=True,
                save_candidate_regions_after_trim=True,
            )
            save_padding = True
    if save_padding and option_type is ComponentSsoOptions:
        values["save_padding_samples"] = True
    if unknown:
        raise ValueError(f"unsupported batch SSO options: {sorted(unknown)}")
    return option_type(**cast(dict[str, Any], values))


def sso_stochastic_options(
    solution_space_type: str,
    options: Mapping[str, object] | None = None,
    **keywords: object,
) -> BoxSsoOptions | ComponentSsoOptions:
    """Build validated box or component solution space optimization (SSO) options from either naming
    style.

    Python field names and public CamelCase names are both accepted.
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
        Base option names and values.
    **keywords : object
        Values overriding duplicate keys in ``options``.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Fully validated option object with configured function options captured in
        closures.
    """

    supplied = {**dict(options or {}), **keywords}
    mode = solution_space_type.casefold()
    if mode == "box":
        return _build_options(BoxSsoOptions, {}, supplied)
    if mode == "component":
        return _build_options(ComponentSsoOptions, {}, supplied)
    raise ValueError("solution_space_type must be 'box' or 'component'")


def _callback_keywords(
    raw_options: object,
    *,
    callback_name: str = "callback",
) -> dict[str, object] | None:
    """Normalize a mapping or a name/value sequence of options for a configured function."""

    def item(name: object, value: object) -> tuple[str, object]:
        """Normalize one configured function option name/value pair.

        Parameters
        ----------
        name : object
            Stable programmatic name used for lookup and saved records.
        value : object
            Option value paired with ``name``. Supported enum spellings and
            infinity used to mark an unrestricted evaluation limit are converted for the
            configured function's Python interface.

        Returns
        -------
        tuple[str, object]
            Normalized snake-case option name and its converted configured function value.
        """
        normalized = _snake_case(str(name))
        normalized = _CALLBACK_OPTION_ALIASES.get(normalized, normalized)
        if callback_name == "trimmer" and normalized == "trimming_slack":
            normalized = "slack"
        if normalized == "passes" and isinstance(value, str):
            value = TrimmingPasses(value.casefold().replace("-", "_"))
        elif normalized == "mode" and isinstance(value, str):
            value = _enum_value("trimming_order", value)
        elif normalized == "selection" and isinstance(value, str):
            value = value.casefold().replace("-", "_")
        elif normalized == "maximum_evaluations" and value == np.inf:
            value = None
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
    native_callback = inspect.unwrap(configured_callback)
    while isinstance(native_callback, partial):
        native_callback = inspect.unwrap(native_callback.func)

    try:
        parameters = tuple(inspect.signature(configured_callback).parameters.values())
    except (TypeError, ValueError):
        parameters = ()

    def invoke(
        args: tuple[object, ...],
        kwargs: dict[str, object],
        configured: Mapping[str, object],
    ) -> object:
        """Merge configured keywords while respecting supplied positional args.

        Parameters
        ----------
        args : tuple[object, ...]
            Positional arguments forwarded to the configured function.
        kwargs : dict[str, object]
            Call-site keyword arguments. Configured options override duplicate
            ordinary names; hard pass/resource limits use the tighter bound and
            diagnostic retention requires both caller and configured opt-in.
        configured : Mapping[str, object]
            Normalized bound configured function options; entries matching supplied
            positional parameters replace those positional values.

        Returns
        -------
        object
            Value returned by the configured function after merging configured and call-site
            arguments.
        """
        if native_callback is sample_individual_feasible:
            _validate_sampling_limits(
                0,
                cast(int | None, configured.get("maximum_padding")),
                1,
                cast(int | None, configured.get("maximum_evaluations")),
            )
        merged = {**kwargs, **configured}
        caller = dict(kwargs)
        for parameter, argument in zip(parameters, args, strict=False):
            caller[parameter.name] = argument
        for cap_name in (
            "maximum_passes",
            "maximum_evaluations",
            "maximum_padding",
            "maximum_shape_samples",
        ):
            if cap_name not in caller or cap_name not in configured:
                continue
            caller_cap, bound_cap = caller[cap_name], configured[cap_name]
            merged[cap_name] = (
                bound_cap
                if caller_cap is None
                else caller_cap
                if bound_cap is None
                else min(cast(int, caller_cap), cast(int, bound_cap))
            )
        for policy_name, policy_type in (
            ("resources", SsoResourcePolicy),
            ("geometry_work", GeometryWorkPolicy),
        ):
            outer_policy = caller.get(policy_name)
            bound_policy = configured.get(policy_name)
            if isinstance(outer_policy, policy_type) and isinstance(bound_policy, policy_type):
                merged[policy_name] = replace(
                    bound_policy,
                    **{
                        item.name: (
                            getattr(bound_policy, item.name)
                            if getattr(outer_policy, item.name) is None
                            else getattr(outer_policy, item.name)
                            if getattr(bound_policy, item.name) is None
                            else min(
                                getattr(outer_policy, item.name), getattr(bound_policy, item.name)
                            )
                        )
                        for item in fields(bound_policy)
                    },
                )
        if "retain_diagnostics" in caller and "retain_diagnostics" in configured:
            merged["retain_diagnostics"] = bool(caller["retain_diagnostics"]) and bool(
                configured["retain_diagnostics"]
            )
        positional = list(args)
        for index, parameter in enumerate(parameters[: len(positional)]):
            if parameter.name in merged and parameter.kind in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }:
                positional[index] = merged.pop(parameter.name)
        return configured_callback(*positional, **merged)

    def bind_nested(mapping: dict[str, object]) -> dict[str, object]:
        """Recursively bind option values for configured functions owned by configured functions.

        Parameters
        ----------
        mapping : dict[str, object]
            Option mapping in which a nested configured function and its keyword options are bound.

        Returns
        -------
        dict[str, object]
            Configured function wrapper with nested function or object that can be called options
            bound recursively.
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
            """Invoke the configured function with normalized bound keyword options."""
            return invoke(args, kwargs, keywords)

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


def _batch_generator(
    seed: int | None,
    random_state: int | np.random.Generator | None,
) -> np.random.Generator:
    """Construct a case generator from a seed or copied generator state.

    A non-None seed takes precedence. Otherwise, copy a supplied generator or initialize
    from the selected integer state. If both inputs are None, create an unseeded generator.
    Copying prevents case draws from advancing the supplied generator's starting state.
    """

    if seed is not None:
        return np.random.default_rng(seed)
    if isinstance(random_state, np.random.Generator):
        bit_generator_type = type(random_state.bit_generator)
        bit_generator = bit_generator_type()
        bit_generator.state = copy.deepcopy(random_state.bit_generator.state)
        return np.random.Generator(bit_generator)
    return np.random.default_rng(random_state)


def iter_batch_sso_stochastic_analysis(
    cases: Sequence[BatchCase] | str | Path,
    evaluator: DesignEvaluator,
    initial_design: object,
    design_space_lower: object,
    design_space_upper: object,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: BatchEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: WorkbookReadLimits | ResourceBudgetPolicy | None = None,
    seed: int | None = None,
    retain_optimization_results: bool = True,
) -> Iterator[BatchSsoRun]:
    """Yield reproducible box or component solution space optimization (SSO) analyses.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`.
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
        Zero-argument or case-aware factory creating an isolated evaluator.
        When omitted, the shared ``evaluator`` instance is reused.
    box_optimizer : callable
        Box-SSO optimizer used when ``component_layout`` is omitted.
    box_postprocessor : callable
        Converts each box optimization result to its batch metrics.
    component_optimizer : callable
        Component-SSO optimizer used when ``component_layout`` is supplied.
    component_postprocessor : callable
        Converts each component optimization result to its batch metrics.
    input_limits : WorkbookReadLimits or ResourceBudgetPolicy or None, optional
        Resource limits used only when ``cases`` is a comma-separated values (CSV) or workbook path.
    seed : int, optional
        A non-None seed initializes every case independently and overrides its
        prepared ``random_state``. ``None`` uses each explicit case state, or a
        copy of the common baseline state when that case state is also None.
    retain_optimization_results : bool, default=True
        Include each full optimization trace. Explicit ``False`` retains final
        spaces and metrics while yielding ``None`` for the trace. Optimization
        and postprocessing still use complete evidence and unchanged options.

    Yields
    -------
    BatchSsoRun
        One completed case, final space, metrics, and optionally its full trace.

    Raises
    ------
    TypeError
        If the retention flag is not Boolean or an evaluator violates its protocol.
    ValueError
        If cases, bounds, or options are invalid. Options are checked on first advancement.

    Notes
    -----
    First advancement validates every case's options before any model work.
    Subsequent advancement runs one case. Completed traces are not accumulated.
    An explicit batch seed overrides each prepared case ``random_state``.
    Without that seed, an explicit case state controls its start; a case with no state
    receives a copy of the common baseline state. Supplied generators are copied.
    The default therefore matches initial random number generator (RNG) states across cases.
    Different explicit case states can remove matching. Matched starts do not guarantee
    identical later draws when cases consume randomness differently. Use an explicit seed
    or case state to reproduce starts across batch invocations.
    Retain yielded records for later sample-level analysis, or retain only metrics
    for comparison plots. Metrics-only retention removes later trace analysis;
    it does not reduce search thoroughness or change the optimized result.
    Optimizer progress remains live. Failures receive case notes and stop the iterator.
    """

    if not isinstance(retain_optimization_results, bool):
        raise TypeError("retain_optimization_results must be Boolean")

    processed = (
        read_batch_cases(cases, limits=input_limits)
        if isinstance(cases, (str, Path))
        else _validate_batch_cases(cases)
    )
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator must implement the DesignEvaluator protocol")
    fixed = dict(fixed_options or {})
    design_space = Box(
        np.asarray(design_space_lower, dtype=float),
        np.asarray(design_space_upper, dtype=float),
    )
    processed = _validate_batch_cases(processed)
    prepared_options = []
    for case in processed:
        try:
            prepared = (
                _build_options(BoxSsoOptions, fixed, case.options)
                if component_layout is None
                else _build_options(ComponentSsoOptions, fixed, case.options)
            )
        except (TypeError, ValueError) as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        prepared_options.append(prepared)
    baseline = np.random.default_rng(seed)
    for case, prepared in zip(processed, prepared_options, strict=True):
        try:
            current_evaluator = (
                evaluator
                if evaluator_factory is None
                else _create_evaluator(evaluator_factory, case)
            )
            if component_layout is None:
                box_options = cast(BoxSsoOptions, prepared)
                generator = _batch_generator(
                    seed, baseline if box_options.random_state is None else box_options.random_state
                )
                box_result = box_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    options=box_options,
                    rng=generator,
                )
                completed = BatchSsoRun(
                    case,
                    box_result.candidate_box,
                    box_postprocessor(box_result),
                    box_result if retain_optimization_results else None,
                )
                del box_result
            else:
                component_options = cast(ComponentSsoOptions, prepared)
                generator = _batch_generator(
                    seed,
                    baseline
                    if component_options.random_state is None
                    else component_options.random_state,
                )
                component_result = component_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    component_layout,
                    options=component_options,
                    rng=generator,
                )
                completed = BatchSsoRun(
                    case,
                    component_result.candidate_regions,
                    component_postprocessor(component_result),
                    component_result if retain_optimization_results else None,
                )
                del component_result
        except Exception as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        yield completed
        del completed
