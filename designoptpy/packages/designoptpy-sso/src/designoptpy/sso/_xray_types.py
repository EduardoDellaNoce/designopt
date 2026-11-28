# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define the read-only Box X-Ray records, work plans, and resource limits.

A design variable, a quantity of interest, and a constant parameter are each one frozen
record. A work plan counts the pairs, sample rows, evaluator rows, and panels of one
request before any array is allocated. The admission rule of model projection work is the
total sample count, pairs times samples per pair, at most 2,000,000. Stored observations
need no sampling or evaluator work and bypass this cap. The projection
request applies it. ``XRayResourceLimits`` bounds the background-job time and the
structure of an untrusted workbook. ``SourceWorkbook`` records the path, size, modification
time, and digest of an imported workbook file.

Notes
-----
Each record validates its own values at construction, so every stored record is valid.
Each resource limit is a positive finite number that the caller sets directly. A work plan
holds exact counts only, not memory or output estimates. A request larger than the
available memory raises ``MemoryError``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from numbers import Real
from typing import Literal, cast

import numpy as np

from designoptpy.core import DesignEvaluator
from designoptpy.core.choices import parse_choice

type Evaluator = DesignEvaluator | Callable[..., object]
type PlotOptions = Mapping[str, object]
type Sampler = Callable[..., object]

# The red of bad designs (``BAD_COLOR``, #EE6677, of designoptpy.core.plotting.style) as
# red, green, and blue channels in [0, 1]: the default color of a violated quantity. It is
# written out here, so this module does not import Matplotlib.
_BAD_RGB: tuple[float, float, float] = (238 / 255, 102 / 255, 119 / 255)

# Default colors of the quantities of ``XRayDomain.from_samples``, cycled: the red of bad
# designs, Tol purple, and darker shades of both. No green, which means good, and no blue,
# which marks the box.
_VIOLATION_RGB: tuple[tuple[float, float, float], ...] = (
    _BAD_RGB,
    (170 / 255, 51 / 255, 119 / 255),
    (0.7 * 238 / 255, 0.7 * 102 / 255, 0.7 * 119 / 255),
    (0.7 * 170 / 255, 0.7 * 51 / 255, 0.7 * 119 / 255),
)

# The fixed cap on the pairs times the samples per pair of one X-Ray projection request.
# It equals the default ``maximum_total_samples`` of
# :func:`designoptpy.sso.plotting.evaluate_selective_projection`.
_MAXIMUM_TOTAL_PROJECTION_SAMPLES = 2_000_000


class XRayEvaluationCancelledError(RuntimeError):
    """Report that projection evaluation or box optimization observed a cancellation request.

    Projection evaluation raises this error when its ``cancel_requested`` function returns
    True. The checks run between evaluation batches and between projection pairs. Box
    optimization checks before each evaluator batch and after the optimizer returns.

    Notes
    -----
    Cancellation is cooperative: the evaluation stops at its next check. A check cannot
    interrupt evaluator code that is already running.
    """


@dataclass(frozen=True, slots=True)
class XRayWorkPlan:
    """Store the counted work of one projection request.

    The plan counts the selected pairs, the sample and evaluator rows, and the display
    panels. After the first evaluator batch, it also records the numeric array layout and
    the bytes of the retained numeric arrays. A numeric array is a named output array,
    such as raw measures or normalized deficits.

    Attributes
    ----------
    pairs : tuple[tuple[int, int], ...]
        Selected zero-based projection pairs in evaluation order.
    samples_per_pair : int
        Samples requested for each model projection. Zero for stored observations.
    sample_count : int
        Total sample rows across all selected projections. A projection-table export has
        one data row per sample row.
    evaluation_count : int
        Total evaluator rows: the samples per pair times the pairs that are evaluated, so
        it is below ``sample_count`` when pairs reuse the samples of their transposes or copy
        an earlier projection. Zero in stored mode. The separate field states the evaluator
        work directly.
    figure_count : int
        Projection panels that a display renders, one per pair.
    numeric_array_layout : tuple[tuple[str, int, int], ...]
        Name, column count, and bytes per element of each numeric array. The first
        validated evaluator batch supplies this layout. Empty before that batch.
    retained_numeric_bytes : int
        Bytes of the retained numeric arrays. Model mode: the bytes per row of the layout
        times ``sample_count``. Stored mode: the layout arrays other than
        ``source_row_indices`` once per stored observation, in the one shared evaluation,
        plus the 8-byte ``source_row_indices`` of each panel row. Zero before the first batch.
    source_mode : {"model", "stored"}
        Whether rows are sampled and evaluated or selected from stored observations.
    per_pair_counts : tuple[int, ...]
        Eligible rows per stored-data panel, including zero. Empty in model mode.
    reused_pair_count : int
        Pairs whose samples are the samples of an earlier transposed pair, with the axes
        swapped. They need no evaluator rows.
        Stored mode uses ``samples_per_pair=0`` and ``evaluation_count=0``.
    copied_pair_count : int
        Pairs copied from the retained projections of an earlier model run, because their
        sampling box did not change (``XRayDomain.reuse_unchanged_projections``). They need
        no sampler call and no evaluator rows. A transposed pair of a copied pair counts in
        ``reused_pair_count``. Zero without that option and in stored mode.

    Notes
    -----
    Every count derives from the pairs, model sample count or stored panel counts, and array layout.
    Construction rejects a plan whose counts disagree. ``validate`` applies the one
    admission rule, the total sample count. The plan holds no memory or export estimates,
    because no limit reads them and a heuristic estimate is not a measured diagnostic.
    """

    pairs: tuple[tuple[int, int], ...]
    samples_per_pair: int
    sample_count: int
    evaluation_count: int
    figure_count: int
    numeric_array_layout: tuple[tuple[str, int, int], ...] = ()
    retained_numeric_bytes: int = 0
    source_mode: Literal["model", "stored"] = "model"
    per_pair_counts: tuple[int, ...] = ()
    reused_pair_count: int = 0
    copied_pair_count: int = 0

    def __post_init__(self) -> None:
        """Require nonnegative counts that agree with the pairs and samples per pair.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Model rows equal the pair count times samples per pair. Evaluator rows equal the
        samples per pair times the pairs that neither reuse a transposed pair nor copy an
        earlier projection. Stored rows equal the sum of panel counts and need no evaluator
        rows. Panel count equals pair count.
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
            if item.name in {"pairs", "numeric_array_layout", "source_mode", "per_pair_counts"}:
                continue
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        object.__setattr__(
            self,
            "source_mode",
            parse_choice(self.source_mode, ("model", "stored"), name="source_mode"),
        )
        counts = tuple(self.per_pair_counts)
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts
        ):
            raise ValueError("per_pair_counts must contain nonnegative integers")
        object.__setattr__(self, "per_pair_counts", counts)
        if self.source_mode == "model" and self.samples_per_pair <= 0:
            raise ValueError("samples_per_pair must be a positive integer")
        layout = tuple(
            tuple(array_specification) for array_specification in self.numeric_array_layout
        )
        for name, width, itemsize in layout:
            if not isinstance(name, str) or not name:
                raise ValueError("numeric array names must be nonempty text")
            if isinstance(width, bool) or not isinstance(width, int) or width < 0:
                raise ValueError("numeric array widths must be nonnegative integers")
            if isinstance(itemsize, bool) or not isinstance(itemsize, int) or itemsize < 1:
                raise ValueError("numeric array item sizes must be positive integers")
        object.__setattr__(self, "numeric_array_layout", layout)
        expected = len(self.pairs) * self.samples_per_pair
        if self.source_mode == "stored":
            if len(counts) != len(self.pairs) or self.samples_per_pair != 0:
                raise ValueError("stored work needs one count per pair and samples_per_pair=0")
            if (
                self.sample_count != sum(counts)
                or self.evaluation_count != 0
                or self.copied_pair_count != 0
            ):
                raise ValueError("stored sample counts must match the panels with no evaluations")
        elif (
            self.sample_count != expected
            or self.reused_pair_count + self.copied_pair_count > len(self.pairs)
            or self.evaluation_count
            != self.samples_per_pair
            * (len(self.pairs) - self.reused_pair_count - self.copied_pair_count)
            or counts
        ):
            raise ValueError(
                "model counts must match pairs x samples_per_pair, and the evaluated pairs"
            )
        if self.figure_count != len(self.pairs):
            raise ValueError("figure_count must match the number of selected pairs")

    def validate(self) -> XRayWorkPlan:
        """Admit stored rows, or model work of at most 2,000,000 sample rows.

        No call-time inputs.

        Returns
        -------
        XRayWorkPlan
            This plan, so that a caller can validate and use it in one expression.

        Raises
        ------
        ValueError
            If model pairs times samples per pair exceed 2,000,000.

        Notes
        -----
        In model mode the sample count bounds evaluator rows and retained arrays directly,
        and the check runs before any sample is drawn. This is the one admission rule of
        projection work, the default ``maximum_total_samples`` of
        :func:`designoptpy.sso.plotting.evaluate_selective_projection`. The rule belongs to the
        projection request, not to the configuration. A domain accepts a larger
        configuration, so that its settings can change in any order. The request then
        rejects it. A request above the limit needs fewer pairs or fewer samples per pair.

        Stored observations require no sampling or model evaluation, so this work cap
        does not apply. Retaining more rows can still raise ``MemoryError``.
        """
        if self.source_mode == "model" and self.sample_count > _MAXIMUM_TOTAL_PROJECTION_SAMPLES:
            raise ValueError(
                f"Box X-Ray requests {len(self.pairs):,} projection pairs with "
                f"{self.samples_per_pair:,} samples each, {self.sample_count:,} total "
                f"projection samples; the limit is {_MAXIMUM_TOTAL_PROJECTION_SAMPLES:,}. "
                "Select fewer pairs or fewer samples per pair."
            )
        return self


@dataclass(frozen=True, slots=True)
class XRayOptimizationWorkPlan:
    """Store the scheduled work of one box solution space optimization.

    Attributes
    ----------
    exploration_iterations, consolidation_iterations : int
        Maximum iterations that the options admit in each phase.
    evaluation_count : int
        Maximum evaluator rows across both phases.
    largest_batch_size : int
        Largest sample batch of either phase.

    Notes
    -----
    The plan is a diagnostic record of the scheduled work; no limit rejects an optimization
    on it. The optimizer's own evaluation caps, such as ``maximum_function_evaluations``,
    stop the work and report the evaluation-limit status. The plan holds no memory
    estimate: no limit reads it, and a request larger than the available memory raises
    ``MemoryError``.
    """

    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int

    def __post_init__(self) -> None:
        """Require nonnegative integer counts and a batch for nonzero work.

        No call-time inputs.

        The method reads the optimization work counts from this record.
        Counts are nonnegative non-Boolean integers.
        Positive ``evaluation_count`` requires positive ``largest_batch_size``. These are planning
        limits, not evidence of completed optimization work.

        Returns
        -------
        None
            No return value.
        """
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        if self.evaluation_count > 0 and self.largest_batch_size <= 0:
            raise ValueError("a nonempty optimization requires a positive batch size")

    @property
    def iterations(self) -> int:
        """Return the maximum total iteration count of both phases.

        No call-time inputs.

        Returns
        -------
        int
            Sum of the nonnegative exploration and consolidation iteration budgets.
            This is a maximum requested count, not the number of completed iterations.
        """
        return self.exploration_iterations + self.consolidation_iterations


def _validated_evaluator(value: object | None) -> Evaluator | None:
    """Return the evaluator when it has an accepted interface.

    The function accepts None, a callable, or an object with an ``evaluate`` or ``response``
    method. This structural check does not call the evaluator.

    Parameters
    ----------
    value : object | None
        Candidate evaluator, mapping, or function.

    Returns
    -------
    Evaluator | None
        ``value`` unchanged.

    Raises
    ------
    TypeError
        If ``value`` is not ``None``, not callable, and has neither method.
    """
    if value is None:
        return None
    if callable(value) or hasattr(value, "evaluate") or hasattr(value, "response"):
        return cast(Evaluator, value)
    raise TypeError("evaluator must be callable or provide evaluate() or response()")


def _nonempty_name(value: object, kind: str) -> str:
    """Return a name that is text with at least one non-space character.

    The check ignores surrounding spaces; the stored name keeps them.

    Parameters
    ----------
    value : object
        Candidate name.
    kind : str
        Record kind used in the error message.

    Returns
    -------
    str
        ``value`` unchanged.

    Raises
    ------
    ValueError
        If ``value`` is not text or holds only spaces.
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
        """Store the four bounds as floats and reject unordered or non-finite bounds.

        No call-time inputs.

        The method reads ``name``, ``lower``, ``upper``, ``box_lower``, ``box_upper``, and
        ``display_name``.
        The name must be nonempty. All four bounds must be finite real scalars. The outer
        interval has positive width and contains the closed solution interval, which may have
        zero width. An empty display name uses the variable name.

        Returns
        -------
        None
            No return value.
        """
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
        this quantity. The default is the red of bad designs (#EE6677).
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
    violation_color: tuple[float, float, float] = _BAD_RGB
    violation_text: str = "violated"

    def __post_init__(self) -> None:
        """Store float limits and a color tuple; reject NaN, reversed limits, and bad colors.

        No call-time inputs.

        The method reads ``name``, ``lower``, ``upper``, ``active``, ``violation_color``, and
        ``display_name``.
        The nonempty name identifies the output. Limits are ordered real scalars; infinities
        allow one-sided requirements, but NaN is invalid. The active flag is Boolean. The
        red, green, and blue color values form a finite length-three vector in [0, 1]. An empty
        display name uses the quantity name.

        Returns
        -------
        None
            No return value.
        """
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
        """Store the value as a float and reject NaN and infinity.

        No call-time inputs.

        The method reads ``name``, ``value``, and ``display_name`` from this record.
        The name must be nonempty and the parameter value must be finite. An empty display
        name uses the parameter name. Converting to float gives the mapping one numeric form.

        Returns
        -------
        None
            No return value.
        """
        _nonempty_name(self.name, "design-parameter")
        if not np.isfinite(self.value):
            raise ValueError("design-parameter value must be finite")
        object.__setattr__(self, "value", float(self.value))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class XRayResourceLimits:
    """Bound the Box X-Ray background-job time and the workbook structure.

    Every limit is a positive finite number. The workbook limits apply before the parser
    reads a worksheet.

    Parameters
    ----------
    maximum_wall_time_seconds : float, default=3600.0
        Deadline of one application background job. The job stops at its next
        cooperative check after the deadline.
    maximum_sheets : int, default=16
        Worksheets of one .xlsx or .ods workbook.
    maximum_theme_bytes : int, default=1_048_576
        Workbook theme bytes passed to the defensive Extensible Markup Language (XML)
        parser (1 MiB).

    Raises
    ------
    TypeError
        If a limit is Boolean, or if it is not an integer (wall time: not a real number).
    ValueError
        If a limit is not positive and finite.

    Notes
    -----
    Workbooks are untrusted input, so the workbook limits bound the structure that the
    parser reads. ``None`` and environment variables cannot disable a limit. The limits do
    not sandbox evaluator code. They are input-security validation of the OpenPyXL and
    ``defusedxml`` parsing, not resource caps on the work.

    Projection work has one admission rule, the fixed total of 2,000,000 samples (see
    :meth:`XRayWorkPlan.validate`). No domain-size, memory, row, or output
    limit rejects work: a request larger than the available memory raises ``MemoryError``.

    The file, archive, worksheet, text, and literal limits of a workbook are not here.
    :func:`~designoptpy.sso.xray.parse_xray_workbook` takes them as a shared
    :class:`designoptpy.core.InputLimits` object, as the other DesignOptPy readers do.
    """

    maximum_wall_time_seconds: float = 3_600.0
    maximum_sheets: int = 16
    maximum_theme_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        """Reject a limit that is Boolean, of the wrong type, not positive, or not finite.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Wall time is a real number; the other limits are integers.
        """
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "maximum_wall_time_seconds":
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{item.name} must be a positive finite number")
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{item.name} must be a positive finite number")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise TypeError(f"{item.name} must be a positive integer")
                if int(value) <= 0:
                    raise ValueError(f"{item.name} must be a positive integer")


# UTC modification time with exact nanoseconds, as ``SourceWorkbook.modified_utc`` writes it.
_MODIFIED_UTC_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{9}Z", re.ASCII)
# A SHA-256 digest as 64 lowercase hexadecimal digits.
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}", re.ASCII)


@dataclass(frozen=True, slots=True)
class SourceWorkbook:
    """Record the identity of the workbook file that a domain was read from.

    The workbook reader creates this record after the file-size check and before it parses
    any sheet. The record names the file, its size, its modification time, and a digest of
    its bytes. The domain keeps it as provenance: the recorded origin of the imported values.

    Attributes
    ----------
    path : str
        Absolute path of the workbook as read, from ``Path.resolve()``. Nonempty text.
    size_bytes : int
        File size in bytes from the file metadata. A nonnegative integer.
    modified_utc : str | None
        Modification time in Coordinated Universal Time (UTC) as
        ``YYYY-MM-DDTHH:MM:SS.fffffffffZ``, with nine fraction digits (exact nanoseconds).
        ``None`` when the time lies before 1970-01-01, after 9999-12-31T23:59:59.999999999Z,
        or is unavailable.
    sha256 : str
        SHA-256 digest of the file bytes as 64 lowercase hexadecimal digits.

    Raises
    ------
    TypeError
        If a field has the wrong kind: ``path`` or ``sha256`` is not text, ``size_bytes`` is
        a Boolean or not an integer, or ``modified_utc`` is neither text nor ``None``.
    ValueError
        If ``path`` is empty, ``size_bytes`` is negative, ``modified_utc`` does not follow
        the time format, or ``sha256`` is not 64 lowercase hexadecimal digits.

    Notes
    -----
    A path, a size, and a time do not identify content: a copy, a rename, or an edit with a
    preserved time changes them independently of the values. The digest identifies the bytes
    that the reader read. The record describes the file when the reader opened it; a file
    that changes during the read is not detected. The time uses the proleptic Gregorian
    calendar without leap seconds. Its upper bound is the last instant that Python
    ``datetime`` can represent, so DesignOptRs gives ``None`` for the same files.

    The record is not a computation input. It never makes a result stale, and a later edit of
    the domain records keeps it, because it describes the import, not the current state.
    """

    path: str
    size_bytes: int
    modified_utc: str | None
    sha256: str

    def __post_init__(self) -> None:
        """Check the kind and the value of every field.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If a field has the wrong kind.
        ValueError
            If a field value lies outside its documented domain.
        """
        if not isinstance(self.path, str):
            raise TypeError("source workbook path must be text")
        if not self.path:
            raise ValueError("source workbook path must not be empty")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("source workbook size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError("source workbook size_bytes must be nonnegative")
        if self.modified_utc is not None:
            if not isinstance(self.modified_utc, str):
                raise TypeError("source workbook modified_utc must be text or None")
            if _MODIFIED_UTC_PATTERN.fullmatch(self.modified_utc) is None:
                raise ValueError(
                    "source workbook modified_utc must have the form YYYY-MM-DDTHH:MM:SS.fffffffffZ"
                )
        if not isinstance(self.sha256, str):
            raise TypeError("source workbook sha256 must be text")
        if _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("source workbook sha256 must be 64 lowercase hexadecimal digits")
