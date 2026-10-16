"""Define the read-only Box X-Ray records, work plans, and resource limits.

A design variable, a quantity of interest, and a constant parameter are each one frozen
record. A work plan estimates the rows, memory, and output of one request before any
array is allocated. ``XRayResourceLimits`` bounds that work and the workbook reader.

Notes
-----
Each record validates its own values at construction, so every stored record is valid.
The resource limits have mandatory absolute caps. A caller can raise a default only with
an explicit, confirmed override.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, cast

import numpy as np

from designopt.core import DesignEvaluator

type Evaluator = DesignEvaluator | Callable[..., object]
type PlotOptions = Mapping[str, object]
type Sampler = Callable[..., object]


class XRayEvaluationCancelledError(RuntimeError):
    """Report that projection evaluation observed a cancellation request.

    Projection evaluation raises this error when its ``cancel_requested`` function returns
    True. The checks run between evaluation batches and between projection pairs.

    Notes
    -----
    Cancellation is cooperative: the evaluation stops at its next check. A check cannot
    interrupt evaluator code that is already running.
    """


@dataclass(frozen=True, slots=True)
class XRayWorkPlan:
    """Store the estimated work of one projection request.

    The plan counts the selected pairs, the sample and evaluator rows, the display panels,
    the memory that X-Ray arrays use, and the size of a table and archive export.
    A numeric channel is a named output array, such as raw measures or normalized deficits.

    Attributes
    ----------
    pairs : tuple[tuple[int, int], ...]
        Selected zero-based projection pairs in evaluation order.
    samples_per_pair : int
        Samples requested for each selected projection.
    sample_count : int
        Total sample rows across all selected projections.
    evaluation_count : int
        Total evaluator rows. It equals ``sample_count``, because every sample row is
        evaluated once. The separate field states the evaluator work directly.
    figure_count : int
        Projection panels that a display renders, one per pair.
    memory_estimate_bytes : int
        Conservative estimate of the arrays that X-Ray retains and temporarily allocates.
    export_row_count : int
        Data rows of a projection-table export, excluding its header.
    export_byte_estimate : int
        Conservative combined size of a table and a compressed NumPy archive export.
        Arbitrary evaluator metadata is excluded.
    numeric_channel_layout : tuple[tuple[str, int, int], ...]
        Name, column count, and bytes per element of each numeric channel. The first
        validated evaluator batch supplies this layout. Empty before that batch.
    retained_numeric_bytes, temporary_numeric_bytes : int
        Bytes of the retained numeric channels and of their combination working set.
        Samples and labels belong to the base estimate. Zero before the first batch.

    Notes
    -----
    Every count derives from the pairs and the samples per pair. Construction rejects a
    plan whose counts disagree. ``validate`` compares the plan with the resource limits.
    """

    pairs: tuple[tuple[int, int], ...]
    samples_per_pair: int
    sample_count: int
    evaluation_count: int
    figure_count: int
    memory_estimate_bytes: int
    export_row_count: int
    export_byte_estimate: int
    numeric_channel_layout: tuple[tuple[str, int, int], ...] = ()
    retained_numeric_bytes: int = 0
    temporary_numeric_bytes: int = 0

    def __post_init__(self) -> None:
        """Require nonnegative counts that agree with the pairs and samples per pair.

        Notes
        -----
        Total sample and evaluator rows must equal the pair count times the samples per
        pair. The panel count equals the pair count. The export rows equal the samples.
        """
        normalized_pairs = tuple(tuple(pair) for pair in self.pairs)
        if any(
            len(pair) != 2
            or any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in pair
            )
            for pair in normalized_pairs
        ):
            raise ValueError("pairs must contain nonnegative integer index pairs")
        object.__setattr__(self, "pairs", normalized_pairs)
        for item in fields(self):
            if item.name in {"pairs", "numeric_channel_layout"}:
                continue
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        if self.samples_per_pair <= 0:
            raise ValueError("samples_per_pair must be a positive integer")
        layout = tuple(tuple(channel) for channel in self.numeric_channel_layout)
        for name, width, itemsize in layout:
            if not isinstance(name, str) or not name:
                raise ValueError("numeric channel names must be nonempty text")
            if isinstance(width, bool) or not isinstance(width, int) or width < 0:
                raise ValueError("numeric channel widths must be nonnegative integers")
            if isinstance(itemsize, bool) or not isinstance(itemsize, int) or itemsize < 1:
                raise ValueError("numeric channel item sizes must be positive integers")
        object.__setattr__(self, "numeric_channel_layout", layout)
        expected = len(self.pairs) * self.samples_per_pair
        if self.sample_count != expected or self.evaluation_count != expected:
            raise ValueError("sample and evaluation counts must match pairs x samples_per_pair")
        if self.figure_count != len(self.pairs):
            raise ValueError("figure_count must match the number of selected pairs")
        if self.export_row_count != self.sample_count:
            raise ValueError("export_row_count must match sample_count")

    def validate(self, limits: XRayResourceLimits) -> XRayWorkPlan:
        """Return this plan when every estimate is within the resource limits.

        Parameters
        ----------
        limits : XRayResourceLimits
            Limits that apply before allocation, rendering, or export.

        Returns
        -------
        XRayWorkPlan
            This plan, so that a caller can validate and use it in one expression.

        Raises
        ------
        ValueError
            If any count or estimate is above its limit.
        """
        if not isinstance(limits, XRayResourceLimits):
            raise TypeError("limits must be XRayResourceLimits")
        checks = (
            (len(self.pairs), limits.maximum_pairs, "projection pairs"),
            (self.samples_per_pair, limits.maximum_samples_per_plot, "samples per projection"),
            (
                self.sample_count,
                limits.maximum_total_projection_samples,
                "total projection samples",
            ),
            (self.evaluation_count, limits.maximum_total_evaluations, "total evaluator rows"),
            (self.figure_count, limits.maximum_figures, "projection figures"),
            (
                self.memory_estimate_bytes,
                limits.maximum_memory_estimate_bytes,
                "estimated allocation bytes",
            ),
            (self.export_row_count, limits.maximum_output_rows, "export rows"),
            (self.export_byte_estimate, limits.maximum_output_bytes, "estimated export bytes"),
        )
        for actual, maximum, label in checks:
            if actual > maximum:
                raise ValueError(
                    f"Box X-Ray requests {actual:,} {label}; the configured limit is {maximum:,}"
                )
        return self


@dataclass(frozen=True, slots=True)
class XRayOptimizationWorkPlan:
    """Store the estimated work of one box solution space optimization.

    Attributes
    ----------
    exploration_iterations, consolidation_iterations : int
        Maximum iterations that the options admit in each phase.
    evaluation_count : int
        Maximum evaluator rows across both phases.
    largest_batch_size : int
        Largest sample batch of either phase.
    memory_estimate_bytes : int
        Conservative estimate of the arrays that the optimizer retains and allocates.
    hard_deadline_enforced : bool
        Whether the execution boundary can stop arbitrary evaluator code. The
        in-process application worker reports ``False``: its deadline only stops work at
        cooperative checks.

    Notes
    -----
    ``validate`` checks the evaluator rows and the memory before optimization starts.
    Memory that the evaluator allocates itself is outside the estimate.
    """

    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int
    memory_estimate_bytes: int
    hard_deadline_enforced: bool = False

    def __post_init__(self) -> None:
        """Require nonnegative integer counts, a Boolean flag, and a batch for nonzero work."""
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "hard_deadline_enforced":
                if not isinstance(value, bool):
                    raise TypeError("hard_deadline_enforced must be bool")
            elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        if self.evaluation_count > 0 and self.largest_batch_size <= 0:
            raise ValueError("a nonempty optimization requires a positive batch size")

    @property
    def iterations(self) -> int:
        """Return the maximum total iteration count of both phases."""
        return self.exploration_iterations + self.consolidation_iterations

    def validate(self, limits: XRayResourceLimits) -> XRayOptimizationWorkPlan:
        """Return this plan when its evaluator rows and memory are within the limits.

        Parameters
        ----------
        limits : XRayResourceLimits
            Limits that apply before the optimizer starts.

        Returns
        -------
        XRayOptimizationWorkPlan
            This plan.

        Raises
        ------
        ValueError
            If the evaluator rows or the memory estimate is above its limit.
        """
        if not isinstance(limits, XRayResourceLimits):
            raise TypeError("limits must be XRayResourceLimits")
        if self.evaluation_count > limits.maximum_total_evaluations:
            raise ValueError(
                f"Box X-Ray optimization requests {self.evaluation_count:,} evaluator "
                f"rows; the configured limit is {limits.maximum_total_evaluations:,}"
            )
        if self.memory_estimate_bytes > limits.maximum_memory_estimate_bytes:
            raise ValueError(
                f"Box X-Ray optimization estimates {self.memory_estimate_bytes:,} "
                "allocation bytes; the configured limit is "
                f"{limits.maximum_memory_estimate_bytes:,}"
            )
        return self


def _validated_evaluator(value: object | None) -> Evaluator | None:
    """Return the evaluator when it has an accepted interface.

    Accept None, a callable, or an object with an ``evaluate`` or ``response`` method.
    This structural check does not call the evaluator.
    """
    if value is None:
        return None
    if callable(value) or hasattr(value, "evaluate") or hasattr(value, "response"):
        return cast(Evaluator, value)
    raise TypeError("evaluator must be callable or provide evaluate() or response()")


def _nonempty_name(value: object, kind: str) -> str:
    """Return a name that is text with at least one non-space character.

    The check ignores surrounding spaces; the stored name keeps them.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} name must be nonempty text")
    return value


@dataclass(frozen=True, slots=True)
class DesignVariable:
    """Store one design variable, its design interval, and its solution interval.

    The design space interval ``[lower, upper]`` has positive width. The solution-box
    interval ``[box_lower, box_upper]`` lies inside it.

    Attributes
    ----------
    name : str
        Required name.
    lower, upper : float
        Finite design-space bounds, ``lower < upper``.
    box_lower, box_upper : float
        Finite solution-box bounds, ``lower <= box_lower <= box_upper <= upper``.
    display_name : str | None
        Label for plots and exports. An empty or missing label becomes ``name``.
    description : str
        Description for displays and exported metadata.
    unit : str
        Physical unit label. Empty text means that no unit is specified.
    """

    name: str
    lower: float
    upper: float
    box_lower: float
    box_upper: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        """Store the four bounds as floats and reject unordered or non-finite bounds."""
        _nonempty_name(self.name, "design-variable")
        for name in ("lower", "upper", "box_lower", "box_upper"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 0 or value.dtype.kind not in "iuf":
                raise ValueError("design-variable bounds must be real scalars")
            object.__setattr__(self, name, float(value))
        values = np.asarray([self.lower, self.upper, self.box_lower, self.box_upper])
        if np.any(~np.isfinite(values)):
            raise ValueError("design-variable bounds must be finite")
        if not self.lower < self.upper:
            raise ValueError("design-space lower bound must be below its upper bound")
        if not self.lower <= self.box_lower <= self.box_upper <= self.upper:
            raise ValueError("solution-box bounds must lie inside design-space bounds")
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class QuantityOfInterest:
    """Store one performance quantity, its inclusive limits, and its display metadata.

    An active quantity violates its requirement below ``lower`` or above ``upper``.
    An infinite limit removes that side of the requirement.

    Attributes
    ----------
    name : str
        Required name.
    lower, upper : float
        Inclusive limits, ``lower <= upper``. NaN is rejected; infinity is accepted.
    active : bool
        Whether the quantity takes part in the requirement classification.
    display_name : str | None
        Label for plots and exports. An empty or missing label becomes ``name``.
    description : str
        Description for displays and exported metadata.
    unit : str
        Physical unit label. Empty text means that no unit is specified.
    violation_color : tuple[float, float, float]
        Red-green-blue (RGB) color, each component in [0, 1], of samples that violate
        this quantity.
    violation_text : str
        Legend label of samples that violate this quantity.

    Notes
    -----
    The record order is the evaluator column order.
    """

    name: str
    lower: float = -np.inf
    upper: float = np.inf
    active: bool = True
    display_name: str | None = None
    description: str = ""
    unit: str = ""
    violation_color: tuple[float, float, float] = (1.0, 0.0, 0.0)
    violation_text: str = "violated"

    def __post_init__(self) -> None:
        """Store float limits and a color tuple; reject NaN, reversed limits, and bad colors."""
        _nonempty_name(self.name, "quantity-of-interest")
        for name in ("lower", "upper"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 0 or value.dtype.kind not in "iuf":
                raise ValueError("quantity-of-interest limits must be real scalars")
            object.__setattr__(self, name, float(value))
        if np.isnan(self.lower) or np.isnan(self.upper) or self.lower > self.upper:
            raise ValueError("quantity-of-interest limits must be ordered real values")
        if not isinstance(self.active, bool):
            raise TypeError("quantity-of-interest active status must be bool")
        color = np.asarray(self.violation_color, dtype=float)
        if color.shape != (3,) or np.any(~np.isfinite(color)) or np.any((color < 0) | (color > 1)):
            raise ValueError("violation_color must be a finite RGB triple in [0, 1]")
        object.__setattr__(self, "violation_color", tuple(float(item) for item in color))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class DesignParameter:
    """Store one constant scalar parameter that a function evaluator receives.

    Attributes
    ----------
    name : str
        Required name.
    value : float
        Finite parameter value.
    display_name : str | None
        Label for displays. An empty or missing label becomes ``name``.
    description : str
        Description for displays and exported metadata.
    unit : str
        Physical unit label. Empty text means that no unit is specified.

    Notes
    -----
    The record order is the order of the parameter vector that a function receives.
    """

    name: str
    value: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        """Store the value as a float and reject NaN and infinity."""
        _nonempty_name(self.name, "design-parameter")
        if not np.isfinite(self.value):
            raise ValueError("design-parameter value must be finite")
        object.__setattr__(self, "value", float(self.value))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class XRayResourceLimits:
    """Bound Box X-Ray workbook reading, computation, and export.

    Every limit is a positive finite number at or below a mandatory absolute cap. A value
    below the default is always accepted. A value above the default requires
    ``with_trusted_advanced_override`` and its exact confirmation text.

    Parameters
    ----------
    maximum_variables : int
        Design variables of one domain.
    maximum_quantities : int
        Quantities of interest of one domain.
    maximum_pairs : int
        Two-variable projections of one domain.
    maximum_samples_per_plot : int
        Samples of one projection.
    maximum_total_projection_samples : int
        Samples of all projections of one request.
    maximum_total_evaluations : int
        Evaluator rows of one projection request, or of both optimization phases together.
    maximum_figures : int
        Projection panels of one controller.
    maximum_output_rows : int
        Projection rows of one table export.
    maximum_output_bytes : int
        Conservatively estimated bytes of one export.
    maximum_memory_estimate_bytes : int
        Estimated bytes of the arrays that X-Ray allocates.
    maximum_wall_time_seconds : float
        Deadline of one application background job. The job stops at its next
        cooperative check after the deadline.
    maximum_sheets : int
        Worksheets of one .xlsx workbook.
    maximum_workbook_bytes : int
        Compressed workbook file size.
    maximum_archive_members : int
        Members of the .xlsx ZIP archive.
    maximum_archive_expanded_bytes : int
        Total uncompressed bytes that the archive members declare.
    maximum_archive_compression_ratio : float
        Uncompressed-to-compressed size ratio of one archive member.
    maximum_worksheet_rows : int
        Rows of one required worksheet, including its header.
    maximum_worksheet_columns : int
        Columns of one required worksheet.
    maximum_worksheet_cells : int
        Cells of one required worksheet.
    maximum_theme_bytes : int
        Workbook theme bytes passed to the defensive Extensible Markup Language (XML)
        parser.
    maximum_string_length : int
        Characters of one workbook literal cell.
    maximum_literal_depth : int
        Nesting depth of one workbook literal, such as an option list or a color.
    maximum_literal_elements : int
        Scalar elements of one workbook literal.

    Notes
    -----
    Workbooks and model files are untrusted input, so these limits apply before any
    allocation or output. ``None`` and environment variables cannot disable a limit.
    A raised output limit also binds the policy to an explicit destination directory.
    """

    TRUSTED_ADVANCED_CONFIRMATION: ClassVar[str] = (
        "I understand this X-Ray workload may exhaust local resources"
    )
    _ABSOLUTE_CAPS: ClassVar[Mapping[str, int | float]] = MappingProxyType(
        {
            "maximum_variables": 4_096,
            "maximum_quantities": 4_096,
            "maximum_pairs": 100_000,
            "maximum_samples_per_plot": 10_000_000,
            "maximum_total_projection_samples": 100_000_000,
            "maximum_total_evaluations": 100_000_000,
            "maximum_figures": 10_000,
            "maximum_output_rows": 100_000_000,
            "maximum_output_bytes": 8 * 1024 * 1024 * 1024,
            "maximum_memory_estimate_bytes": 16 * 1024 * 1024 * 1024,
            "maximum_wall_time_seconds": 24 * 60 * 60.0,
            "maximum_sheets": 1_024,
            "maximum_workbook_bytes": 1024 * 1024 * 1024,
            "maximum_archive_members": 100_000,
            "maximum_archive_expanded_bytes": 8 * 1024 * 1024 * 1024,
            "maximum_archive_compression_ratio": 10_000.0,
            "maximum_worksheet_rows": 2_000_000,
            "maximum_worksheet_columns": 16_384,
            "maximum_worksheet_cells": 100_000_000,
            "maximum_theme_bytes": 16 * 1024 * 1024,
            "maximum_string_length": 16_000_000,
            "maximum_literal_depth": 128,
            "maximum_literal_elements": 10_000_000,
        }
    )

    maximum_variables: int = 128
    maximum_quantities: int = 256
    maximum_pairs: int = 512
    maximum_samples_per_plot: int = 250_000
    maximum_total_projection_samples: int = 2_000_000
    maximum_total_evaluations: int = 2_000_000
    maximum_figures: int = 512
    maximum_output_rows: int = 2_000_000
    maximum_output_bytes: int = 200 * 1024 * 1024
    maximum_memory_estimate_bytes: int = 512 * 1024 * 1024
    maximum_wall_time_seconds: float = 3_600.0
    maximum_sheets: int = 16
    maximum_workbook_bytes: int = 50 * 1024 * 1024
    maximum_archive_members: int = 2_048
    maximum_archive_expanded_bytes: int = 200 * 1024 * 1024
    maximum_archive_compression_ratio: float = 200.0
    maximum_worksheet_rows: int = 50_000
    maximum_worksheet_columns: int = 128
    maximum_worksheet_cells: int = 1_000_000
    maximum_theme_bytes: int = 1024 * 1024
    maximum_string_length: int = 1_000_000
    maximum_literal_depth: int = 32
    maximum_literal_elements: int = 100_000
    _trusted_confirmation: str | None = field(default=None, repr=False, compare=False)
    _trusted_destination: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Reject a limit that is not positive, exceeds its cap, or rises without confirmation.

        Notes
        -----
        Wall time and compression ratio are real numbers; the other limits are integers.
        A raised output limit also needs a trusted destination.
        """
        for item in fields(self):
            if item.name.startswith("_trusted_"):
                continue
            value = getattr(self, item.name)
            if item.name in {"maximum_archive_compression_ratio", "maximum_wall_time_seconds"}:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{item.name} must be a positive finite number")
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{item.name} must be a positive finite number")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise TypeError(f"{item.name} must be a positive integer")
                if int(value) <= 0:
                    raise ValueError(f"{item.name} must be a positive integer")
            absolute = self._ABSOLUTE_CAPS[item.name]
            if value > absolute:
                raise ValueError(f"{item.name} exceeds the mandatory absolute cap of {absolute:,}")
        raised = tuple(
            item.name
            for item in fields(XRayResourceLimits)
            if not item.name.startswith("_trusted_") and getattr(self, item.name) > item.default
        )
        if raised and self._trusted_confirmation != self.TRUSTED_ADVANCED_CONFIRMATION:
            raise ValueError(
                "raising default X-Ray limits requires the trusted advanced override "
                "method with_trusted_advanced_override() and its exact confirmation text"
            )
        output_raised = any(
            name in {"maximum_output_rows", "maximum_output_bytes"} for name in raised
        )
        if output_raised and self._trusted_destination is None:
            raise ValueError("raising X-Ray output limits requires an explicit destination")

    def with_trusted_advanced_override(
        self,
        overrides: Mapping[str, int | float],
        *,
        confirmation: str,
        destination: str | Path | None = None,
    ) -> XRayResourceLimits:
        """Return a copy with confirmed replacement limits.

        Parameters
        ----------
        overrides : collections.abc.Mapping
            Named limits to replace.
        confirmation : str
            The exact text :attr:`TRUSTED_ADVANCED_CONFIRMATION`.
        destination : str | pathlib.Path | None
            Output directory that binds a raised output limit. Required for that case.

        Returns
        -------
        XRayResourceLimits
            New limits. The constructor still applies the absolute caps.
        """
        if confirmation != self.TRUSTED_ADVANCED_CONFIRMATION:
            raise ValueError("trusted advanced override confirmation text does not match")
        valid_names = {
            item.name
            for item in fields(XRayResourceLimits)
            if not item.name.startswith("_trusted_")
        }
        unknown = set(overrides) - valid_names
        if unknown:
            raise ValueError(f"unknown X-Ray resource limits: {sorted(unknown)!r}")
        changes: dict[str, object] = dict(overrides)
        changes["_trusted_confirmation"] = confirmation
        changes["_trusted_destination"] = (
            None if destination is None else str(Path(destination).resolve(strict=False))
        )
        replace_limits = cast(Callable[..., XRayResourceLimits], replace)
        return replace_limits(self, **changes)

    def validate_output_destination(self, filename: str | Path) -> Path:
        """Return the export path, or reject it when it leaves the trusted destination.

        Parameters
        ----------
        filename : str | pathlib.Path
            Prospective export path. It need not exist.

        Returns
        -------
        pathlib.Path
            The input path as a :class:`~pathlib.Path`.

        Notes
        -----
        Without a trusted destination every path is accepted. With one, the resolved path
        must be the destination or lie below it.
        """
        path = Path(filename)
        if self._trusted_destination is None:
            return path
        resolved = path.resolve(strict=False)
        destination = Path(self._trusted_destination)
        if resolved != destination and destination not in resolved.parents:
            raise ValueError(
                f"X-Ray export {resolved} is outside trusted destination {destination}"
            )
        return path
