"""Typed records and resource policies for Box X-Ray.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, cast

import numpy as np

from designopt.core.resources import ResourceBudgetPolicy

from .evaluation import DesignEvaluator

type Evaluator = DesignEvaluator | Callable[..., object]
type PlotOptions = Mapping[str, object]
type Sampler = Callable[..., object]

_SPREADSHEET_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


class XRayEvaluationCancelledError(RuntimeError):
    """Raised when a projection evaluation observes a cancellation request."""


@dataclass(frozen=True, slots=True)
class XRayWorkPlan:
    """Immutable pre-allocation estimate for one Box X-Ray workload.

    Attributes
    ----------
    pairs : tuple[tuple[int, int], ...]
        Selected zero-based projection pairs in evaluation order.
    samples_per_pair : int
        Samples requested for each selected projection.
    sample_count : int
        Total sample rows across all selected projections.
    evaluation_count : int
        Total evaluator rows. This currently equals ``sample_count`` but is
        represented separately so callers need not infer evaluator work.
    figure_count : int
        Projection panels that will be rendered.
    memory_estimate_bytes : int
        Conservative estimate for X-Ray-owned retained and temporary arrays.
    export_row_count : int
        Maximum data rows in a projection-table export, excluding its header.
    export_byte_estimate : int
        Conservative combined CSV/NPZ byte estimate for evaluated projection
        data. Evaluator-owned arbitrary metadata is intentionally excluded.
    numeric_channel_layout : tuple[tuple[str, int, int], ...]
        Effective numeric channel names, column widths and dtype bytes per
        element discovered from the first validated evaluator chunk. Empty
        until those response schemas are available.
    retained_numeric_bytes, temporary_numeric_bytes : int
        Effective numeric-channel retention and aggregation working-set bytes,
        excluding samples/labels covered by the base estimate. Zero before
        the evaluator schema becomes available.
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
        """Validate internal consistency without allocating workload arrays."""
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

    @property
    def selected_pair_count(self) -> int:
        """Return the number of selected projections.

        Returns
        -------
        int
            Number of projection pairs in this plan.
        """
        return len(self.pairs)

    @property
    def samples(self) -> int:
        """Return the total projection-sample count.

        Returns
        -------
        int
            Total sample rows across all projection pairs.
        """
        return self.sample_count

    @property
    def evaluations(self) -> int:
        """Return the total evaluator-row count.

        Returns
        -------
        int
            Total evaluator rows requested by this plan.
        """
        return self.evaluation_count

    @property
    def figures(self) -> int:
        """Return the projection-figure count.

        Returns
        -------
        int
            Number of projection panels represented by the plan.
        """
        return self.figure_count

    @property
    def memory_bytes(self) -> int:
        """Return the conservative allocation estimate.

        Returns
        -------
        int
            Estimated X-Ray-owned peak bytes.
        """
        return self.memory_estimate_bytes

    @property
    def export_rows(self) -> int:
        """Return the maximum projection-export row count.

        Returns
        -------
        int
            Maximum data rows written by a projection-table export.
        """
        return self.export_row_count

    @property
    def export_bytes(self) -> int:
        """Return the conservative projection-export byte estimate.

        Returns
        -------
        int
            Estimated combined CSV and NPZ output bytes.
        """
        return self.export_byte_estimate

    def as_mapping(self) -> Mapping[str, object]:
        """Return a read-only representation for previews and audit logs.

        Returns
        -------
        collections.abc.Mapping
            Stable plan field names and immutable scalar/tuple values.
        """
        return MappingProxyType(asdict(self))

    def validate(self, limits: XRayResourceLimits) -> XRayWorkPlan:
        """Validate every estimated work dimension against ``limits``.

        Parameters
        ----------
        limits : XRayResourceLimits
            Mandatory policy applied before allocation, rendering, or export.

        Returns
        -------
        XRayWorkPlan
            This immutable plan, for convenient validated chaining.
        """
        if not isinstance(limits, XRayResourceLimits):
            raise TypeError("limits must be XRayResourceLimits")
        checks = (
            (self.selected_pair_count, limits.maximum_pairs, "projection pairs"),
            (
                self.samples_per_pair,
                limits.maximum_samples_per_plot,
                "samples per projection",
            ),
            (
                self.sample_count,
                limits.maximum_total_projection_samples,
                "total projection samples",
            ),
            (
                self.evaluation_count,
                limits.maximum_total_evaluations,
                "total evaluator rows",
            ),
            (self.figure_count, limits.maximum_figures, "projection figures"),
            (
                self.memory_estimate_bytes,
                limits.maximum_memory_estimate_bytes,
                "estimated allocation bytes",
            ),
            (self.export_row_count, limits.maximum_output_rows, "export rows"),
            (
                self.export_byte_estimate,
                limits.maximum_output_bytes,
                "estimated export bytes",
            ),
        )
        for actual, maximum, label in checks:
            if actual > maximum:
                raise ValueError(
                    f"Box X-Ray requests {actual:,} {label}; the configured limit is {maximum:,}"
                )
        return self


@dataclass(frozen=True, slots=True)
class XRayOptimizationWorkPlan:
    """Immutable preflight estimate for one Box-SSO optimization.

    Parameters
    ----------
    exploration_iterations : int
        Maximum exploration iterations admitted by the options.
    consolidation_iterations : int
        Maximum consolidation iterations admitted by the options.
    evaluation_count : int
        Maximum evaluator rows across both phases.
    largest_batch_size : int
        Largest single sample batch allocated by either phase.
    memory_estimate_bytes : int
        Conservative estimate of optimizer-owned peak and retained arrays.
    hard_deadline_enforced : bool
        Whether the execution boundary can terminate arbitrary evaluator code.
        The in-process application worker reports ``False`` and treats its
        deadline as supervisory; publication policy can therefore fail closed.
    """

    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int
    memory_estimate_bytes: int
    hard_deadline_enforced: bool = False

    def __post_init__(self) -> None:
        """Validate scalar consistency without allocating optimizer arrays."""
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
        """Return the maximum total iteration count.

        Returns
        -------
        int
            Exploration plus consolidation iterations.
        """
        return self.exploration_iterations + self.consolidation_iterations

    @property
    def evaluations(self) -> int:
        """Return the maximum evaluator-row count.

        Returns
        -------
        int
            Evaluator rows admitted by the optimization preflight.
        """
        return self.evaluation_count

    @property
    def memory_bytes(self) -> int:
        """Return the conservative optimizer allocation estimate.

        Returns
        -------
        int
            Estimated optimizer-owned peak and retained bytes.
        """
        return self.memory_estimate_bytes

    def as_mapping(self) -> Mapping[str, object]:
        """Return a read-only representation for evidence records.

        Returns
        -------
        collections.abc.Mapping
            Stable optimization-plan field names and scalar values.
        """
        return MappingProxyType(asdict(self))

    def validate(self, limits: XRayResourceLimits) -> XRayOptimizationWorkPlan:
        """Validate optimization work against the X-Ray policy.

        Parameters
        ----------
        limits : XRayResourceLimits
            Mandatory policy applied before optimizer submission.

        Returns
        -------
        XRayOptimizationWorkPlan
            This immutable validated plan.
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


def _spreadsheet_safe_text(value: str) -> str:
    """Return text that spreadsheet programs will not interpret as a formula."""
    candidate = value.lstrip(" ")
    return f"'{value}" if candidate.startswith(_SPREADSHEET_FORMULA_PREFIXES) else value


def _validated_evaluator(value: object | None) -> Evaluator | None:
    """Validate an optional evaluator and return its callable protocol view."""
    if value is None:
        return None
    if callable(value) or hasattr(value, "evaluate") or hasattr(value, "response"):
        return cast(Evaluator, value)
    raise TypeError("evaluator must be callable or provide evaluate() or response()")


def _nonempty_name(value: object, kind: str) -> str:
    """Coerce a required public name to a nonempty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} name must be nonempty text")
    return value


@dataclass(frozen=True, slots=True)
class DesignVariable:
    """One design variable and its design-space and solution-box bounds.

    Attributes
    ----------
    name : str
        Stable programmatic or human-readable name.
    lower : float
        Design-space lower bound for this variable.
    upper : float
        Design-space upper bound for this variable.
    box_lower : float
        Solution-box lower bound for this variable; must lie within
        ``[lower, upper]`` and at or below ``box_upper``.
    box_upper : float
        Solution-box upper bound for this variable; must lie within
        ``[lower, upper]`` and at or above ``box_lower``.
    display_name : str | None
        Display label shown in plots and exports; defaults to ``name`` when
        left unset.
    description : str
        Human-readable explanation for displays and exported metadata.
    unit : str
        Human-readable physical unit label; empty means unspecified.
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
        """Validate, normalize, and defensively copy constructor fields."""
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
    """One performance quantity, its active limits, and display metadata.

    Attributes
    ----------
    name : str
        Stable programmatic or human-readable name.
    lower : float
        Lower limit below which this quantity is classified as violating,
        when ``active``.
    upper : float
        Upper limit above which this quantity is classified as violating,
        when ``active``.
    active : bool
        Whether this quantity participates in requirement-limit classification.
    display_name : str | None
        Display label shown in plots and exports; defaults to ``name`` when
        left unset.
    description : str
        Human-readable explanation for displays and exported metadata.
    unit : str
        Human-readable physical unit label; empty means unspecified.
    violation_color : tuple[float, float, float]
        RGB triple, each component in [0, 1], used to mark samples that
        violate this quantity's limits.
    violation_text : str
        Label displayed when the quantity violates an active limit.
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
        """Validate, normalize, and defensively copy constructor fields."""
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
    """One constant parameter passed to a function-style system mapping.

    Attributes
    ----------
    name : str
        Stable programmatic or human-readable name.
    value : float
        Current scalar design-parameter value shown by the X-Ray controls.
    display_name : str | None
        Display label shown in plots and exports; defaults to ``name`` when
        left unset.
    description : str
        Human-readable explanation for displays and exported metadata.
    unit : str
        Human-readable physical unit label; empty means unspecified.
    """

    name: str
    value: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        _nonempty_name(self.name, "design-parameter")
        if not np.isfinite(self.value):
            raise ValueError("design-parameter value must be finite")
        object.__setattr__(self, "value", float(self.value))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class XRayResourceLimits:
    """Bound workbook-driven X-Ray input, computation, and output work.

    Parameters
    ----------
    maximum_variables : int
        Maximum number of design variables accepted by one domain.
    maximum_quantities : int
        Maximum number of quantities of interest accepted by one domain.
    maximum_pairs : int
        Maximum number of two-variable projections accepted by one domain.
    maximum_samples_per_plot : int
        Maximum samples evaluated for any one projection.
    maximum_total_projection_samples : int
        Maximum samples across every projection in one evaluation request.
    maximum_total_evaluations : int
        Maximum evaluator rows across every projection in one request.
    maximum_figures : int
        Maximum selected projection panels rendered by one controller.
    maximum_output_rows : int
        Maximum projection data rows written by one table export.
    maximum_output_bytes : int
        Maximum conservatively estimated bytes written by one export.
    maximum_memory_estimate_bytes : int
        Maximum deterministic X-Ray-owned allocation estimate.
    maximum_wall_time_seconds : float
        Supervising wall-time limit used by application background jobs.
    maximum_sheets : int
        Maximum worksheets admitted by one XLSX container.
    maximum_workbook_bytes : int
        Maximum compressed workbook file size.
    maximum_archive_members : int
        Maximum members in the XLSX ZIP container.
    maximum_archive_expanded_bytes : int
        Maximum total uncompressed bytes declared by XLSX members.
    maximum_archive_compression_ratio : float
        Maximum declared uncompressed-to-compressed ratio for one XLSX member.
    maximum_worksheet_rows : int
        Maximum rows read from one required worksheet, including its header.
    maximum_worksheet_columns : int
        Maximum columns read from one required worksheet.
    maximum_worksheet_cells : int
        Maximum row-column cells read from one required worksheet.
    maximum_theme_bytes : int
        Maximum workbook-theme XML bytes passed to the defensive parser.
    maximum_string_length : int
        Maximum characters accepted by one workbook literal cell.
    maximum_literal_depth : int
        Maximum nested literal depth in workbook options and colors.
    maximum_literal_elements : int
        Maximum scalar elements produced by one workbook literal.

    Notes
    -----
    Use :meth:`with_trusted_advanced_override` for a reviewed exceptional
    workload that needs to raise a default. Raising output limits additionally
    binds the policy to an explicit destination. Mandatory absolute caps
    remain enforced and limits cannot be disabled with ``None`` or an
    environment variable.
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
        """Validate that every limit is finite and strictly positive."""
        for item in fields(self):
            if item.name.startswith("_trusted_"):
                continue
            value = getattr(self, item.name)
            if item.name in {
                "maximum_archive_compression_ratio",
                "maximum_wall_time_seconds",
            }:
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

    @classmethod
    def from_policy(cls, policy: ResourceBudgetPolicy) -> XRayResourceLimits:
        """Adapt a shared policy without broadening conservative X-Ray defaults.

        Parameters
        ----------
        policy : ResourceBudgetPolicy
            Shared resource policy whose relevant fields tighten this policy.

        Returns
        -------
        XRayResourceLimits
            X-Ray-specific policy bounded by both sets of defaults.
        """
        if not isinstance(policy, ResourceBudgetPolicy):
            raise TypeError("policy must be ResourceBudgetPolicy")
        values: dict[str, int | float] = {
            "maximum_variables": policy.maximum_variables,
            "maximum_pairs": policy.maximum_pairs,
            "maximum_samples_per_plot": policy.maximum_samples,
            "maximum_total_projection_samples": policy.maximum_samples,
            "maximum_total_evaluations": policy.maximum_evaluations,
            "maximum_figures": policy.maximum_figures,
            "maximum_output_rows": policy.maximum_output_rows,
            "maximum_output_bytes": policy.maximum_output_bytes,
            "maximum_memory_estimate_bytes": policy.maximum_memory_estimate_bytes,
            "maximum_wall_time_seconds": policy.maximum_wall_time_seconds,
            "maximum_sheets": policy.maximum_sheets,
            "maximum_workbook_bytes": policy.maximum_file_bytes,
            "maximum_archive_members": policy.maximum_archive_members,
            "maximum_archive_expanded_bytes": policy.maximum_archive_expanded_bytes,
            "maximum_archive_compression_ratio": policy.maximum_archive_compression_ratio,
            "maximum_worksheet_rows": policy.maximum_rows,
            "maximum_worksheet_columns": policy.maximum_columns,
            "maximum_worksheet_cells": policy.maximum_cells,
            "maximum_string_length": policy.maximum_string_length,
            "maximum_literal_depth": policy.maximum_literal_depth,
            "maximum_literal_elements": policy.maximum_literal_elements,
        }
        defaults = {
            item.name: cast(int | float, item.default) for item in fields(XRayResourceLimits)
        }
        conservative = {name: min(value, defaults[name]) for name, value in values.items()}
        return cls(**conservative)  # type: ignore[arg-type]

    def with_trusted_advanced_override(
        self,
        overrides: Mapping[str, int | float],
        *,
        confirmation: str,
        destination: str | Path | None = None,
    ) -> XRayResourceLimits:
        """Return reviewed higher limits while retaining mandatory hard caps.

        Parameters
        ----------
        overrides : collections.abc.Mapping
            Named X-Ray limits to replace.
        confirmation : str
            Exact :attr:`TRUSTED_ADVANCED_CONFIRMATION` acknowledgement.
        destination : str | pathlib.Path | None
            Required output-directory boundary when an output limit is raised.

        Returns
        -------
        XRayResourceLimits
            New immutable limits carrying the reviewed override evidence.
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
        destination_text: str | None = None
        if destination is not None:
            destination_text = str(Path(destination).resolve(strict=False))
        changes: dict[str, object] = dict(overrides)
        changes["_trusted_confirmation"] = confirmation
        changes["_trusted_destination"] = destination_text
        replace_limits = cast(Callable[..., XRayResourceLimits], replace)
        return replace_limits(self, **changes)

    def validate_output_destination(self, filename: str | Path) -> Path:
        """Validate one export path against the trusted destination.

        Parameters
        ----------
        filename : str | pathlib.Path
            Prospective export path.

        Returns
        -------
        pathlib.Path
            The input path normalized to :class:`~pathlib.Path`.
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
