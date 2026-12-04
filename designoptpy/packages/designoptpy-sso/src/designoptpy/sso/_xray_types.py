# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define the read-only Box X-Ray records, work plans, and resource limits.

A design variable, a quantity of interest, and a constant parameter are each one frozen record.
Each record validates its own values at construction, so every stored record is valid.

A work plan counts the pairs, sample rows, evaluator rows, and panels of one request before any
array is allocated. :meth:`XRayWorkPlan.validate` applies the admission rule of projection work
(see :mod:`designoptpy.sso.xray`). A work plan holds exact counts only. It holds no memory or
output estimate, because no limit reads one and a heuristic estimate is not a measured
diagnostic. A request larger than the available memory raises ``MemoryError``.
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

# Default colors of the quantities of ``XRayDomain.from_sample_data``, cycled: the red of bad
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
    """Projection evaluation or box optimization observed a cancellation request.

    Projection evaluation checks its ``cancel_requested`` function between evaluation batches and
    between projection pairs. Box optimization checks before each evaluator batch and after the
    optimizer returns. Cancellation is cooperative: a check cannot interrupt evaluator code that is
    already running.
    """


@dataclass(frozen=True, slots=True)
class XRayWorkPlan:
    """Counted work of one projection request.

    After the first evaluator batch, the plan also records the numeric array layout and the bytes
    of the kept numeric arrays. A numeric array is a named output array, such as raw measures or
    normalized deficits.

    Attributes
    ----------
    pairs : tuple[tuple[int, int], ...]
        Selected zero-based projection pairs in evaluation order.
    samples_per_pair : int
        Samples of each model projection, at least 1. Zero for stored observations.
    sample_count : int
        Total sample rows of all projections: ``len(pairs) * samples_per_pair`` in model mode, the
        sum of ``per_pair_counts`` in stored mode. A projection-table export has one data row per
        sample row.
    evaluation_count : int
        Evaluator rows: ``samples_per_pair`` times the pairs that neither reuse nor copy samples.
        It is below ``sample_count`` when pairs reuse or copy samples. Zero in stored mode.
    figure_count : int
        Display panels, one per pair.
    numeric_array_layout : tuple[tuple[str, int, int], ...], default=()
        Name, column count, and bytes per element of each numeric array, from the first validated
        evaluator batch. Empty before that batch.
    retained_numeric_bytes : int, default=0
        Bytes of the kept numeric arrays. Model mode: the bytes per row of the layout times
        ``sample_count``. Stored mode: the layout arrays other than ``source_row_indices`` once per
        stored observation, in the one shared evaluation, plus the 8-byte ``source_row_indices`` of
        each panel row. Zero before the first batch.
    source_mode : {"model", "stored"}, default="model"
        ``"model"`` samples and evaluates rows; ``"stored"`` selects them from stored observations.
    per_pair_counts : tuple[int, ...], default=()
        Eligible rows of each stored-data panel, including zero. Empty in model mode.
    reused_pair_count : int, default=0
        Pairs that take the samples of an earlier transposed pair, with the axes swapped. They need
        no evaluator rows.
    copied_pair_count : int, default=0
        Pairs copied from the kept projections of an earlier model run, because their sampling box
        did not change (``XRayDomain.reuse_unchanged_projections``). They need no sampler call and
        no evaluator rows. A transposed pair of a copied pair counts in ``reused_pair_count``. Zero
        without that option and in stored mode.

    Raises
    ------
    ValueError
        A count is negative or not an integer, a pair or a layout entry is malformed,
        ``source_mode`` is unknown, or the counts disagree with each other as stated above.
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
        """Validate the counts; the class docstring states how they must agree."""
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

        The check runs before any sample is drawn. In model mode, the sample count bounds the
        evaluator rows and the kept arrays directly. The cap equals the default
        ``maximum_total_samples`` of :func:`designoptpy.sso.plotting.evaluate_selective_projection`.

        Returns
        -------
        XRayWorkPlan
            This plan, so that a caller can validate and use it in one expression.

        Raises
        ------
        ValueError
            In model mode, ``sample_count`` exceeds 2,000,000. Select fewer pairs or fewer samples
            per pair.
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
    """Scheduled work of one box solution space optimization.

    The plan is a diagnostic record: no limit rejects an optimization on it. The evaluation caps of
    the optimizer, such as ``maximum_function_evaluations``, stop the work and report the
    evaluation-limit status.

    Attributes
    ----------
    exploration_iterations, consolidation_iterations : int
        Largest number of iterations that the options admit in each phase, at least 0.
    evaluation_count : int
        Largest number of evaluator rows of both phases, at least 0.
    largest_batch_size : int
        Largest sample batch of either phase, at least 0, and positive when ``evaluation_count``
        is positive.

    Raises
    ------
    ValueError
        A count is negative or not an integer, or ``evaluation_count`` is positive and
        ``largest_batch_size`` is zero.
    """

    exploration_iterations: int
    consolidation_iterations: int
    evaluation_count: int
    largest_batch_size: int

    def __post_init__(self) -> None:
        """Validate the counts; the class docstring states their domains."""
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        if self.evaluation_count > 0 and self.largest_batch_size <= 0:
            raise ValueError("a nonempty optimization requires a positive batch size")

    @property
    def iterations(self) -> int:
        """Largest total number of iterations of both phases, not the completed iterations."""
        return self.exploration_iterations + self.consolidation_iterations


def _validated_evaluator(value: object | None) -> Evaluator | None:
    """Return ``value`` unchanged when it is None, callable, or has ``evaluate`` or ``response``.

    The structural check does not call the evaluator.

    Raises
    ------
    TypeError
        ``value`` has none of these forms.
    """
    if value is None:
        return None
    if callable(value) or hasattr(value, "evaluate") or hasattr(value, "response"):
        return cast(Evaluator, value)
    raise TypeError("evaluator must be callable or provide evaluate() or response()")


def _nonempty_name(value: object, kind: str) -> str:
    """Return ``value`` unchanged when it is text with at least one non-space character.

    The stored name keeps its surrounding spaces.

    Raises
    ------
    ValueError
        ``value`` is not text or holds only spaces; ``kind`` names the record in the message.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} name must be nonempty text")
    return value


@dataclass(frozen=True, slots=True)
class DesignVariable:
    """One design variable, its design-space interval, and its solution-box interval.

    Attributes
    ----------
    name : str
        Required name, with at least one non-space character.
    lower, upper : float
        Finite design-space bounds, ``lower < upper``.
    box_lower, box_upper : float
        Finite solution-box bounds, ``lower <= box_lower <= box_upper <= upper``. The solution-box
        interval can have zero width.
    display_name : str or None, default=None
        Label for plots and exports. None or empty text becomes ``name``.
    description : str, default=""
        Description for displays and exported metadata.
    unit : str, default=""
        Physical unit label. Empty text means that no unit is specified.

    Raises
    ------
    ValueError
        The name is empty, a bound is not a finite real scalar, or the bounds are not ordered as
        stated above.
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
        """Validate the bounds and store them as floats; the class docstring states the domains."""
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
    """One performance quantity, its inclusive limits, and its display metadata.

    An active quantity violates its requirement below ``lower`` or above ``upper``. An infinite
    limit removes that side of the requirement. The record order is the evaluator column order.

    Attributes
    ----------
    name : str
        Required name, with at least one non-space character.
    lower, upper : float, default=-inf, inf
        Inclusive limits, ``lower <= upper``. NaN is rejected; infinity is accepted.
    active : bool, default=True
        Whether the quantity takes part in the requirement classification.
    display_name : str or None, default=None
        Label for plots and exports. None or empty text becomes ``name``.
    description : str, default=""
        Description for displays and exported metadata.
    unit : str, default=""
        Physical unit label. Empty text means that no unit is specified.
    violation_color : tuple[float, float, float], default=(238/255, 102/255, 119/255)
        Red-green-blue (RGB) color of the samples that violate this quantity, each component in
        ``[0, 1]``. The default is the red of bad designs (#EE6677).
    violation_text : str, default="violated"
        Legend label of the samples that violate this quantity.

    Raises
    ------
    ValueError
        The name is empty, a limit is not a real scalar, the limits are NaN or reversed, or the
        color is not a finite RGB triple in ``[0, 1]``.
    TypeError
        ``active`` is not a bool.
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
        """Store float limits and a color tuple; the class docstring states the domains."""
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
    """One constant scalar parameter that a function evaluator receives.

    The record order is the order of the parameter vector that the function receives.

    Attributes
    ----------
    name : str
        Required name, with at least one non-space character.
    value : float
        Finite parameter value, stored as a float.
    display_name : str or None, default=None
        Label for displays. None or empty text becomes ``name``.
    description : str, default=""
        Description for displays and exported metadata.
    unit : str, default=""
        Physical unit label. Empty text means that no unit is specified.

    Raises
    ------
    ValueError
        The name is empty or the value is not finite.
    """

    name: str
    value: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        """Store the value as a float after validation; the class docstring states its domain."""
        _nonempty_name(self.name, "design-parameter")
        if not np.isfinite(self.value):
            raise ValueError("design-parameter value must be finite")
        object.__setattr__(self, "value", float(self.value))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


@dataclass(frozen=True, slots=True)
class XRayResourceLimits:
    """Limits of the Box X-Ray background-job time and of the workbook structure.

    Workbooks are untrusted input, so the workbook limits bound the structure that the OpenPyXL and
    ``defusedxml`` parsers read, before the parser reads a worksheet. They validate input; they do
    not sandbox evaluator code. Neither None nor an environment variable can disable a limit. The
    file, archive, worksheet, text, and literal limits of a workbook are not here:
    :func:`~designoptpy.sso.xray.parse_xray_workbook` takes them as a shared
    :class:`designoptpy.core.InputLimits` object.

    Attributes
    ----------
    maximum_wall_time_seconds : float, default=3600.0
        Deadline of one application background job, finite and positive. The job stops at its next
        cooperative check after the deadline.
    maximum_sheets : int, default=16
        Worksheets of one .xlsx or .ods workbook, at least 1.
    maximum_theme_bytes : int, default=1_048_576
        Workbook theme bytes (1 MiB) passed to the defensive Extensible Markup Language (XML)
        parser, at least 1.

    Raises
    ------
    TypeError
        A limit is a bool, the wall time is not a real number, or another limit is not an integer.
    ValueError
        A limit is not positive and finite.
    """

    maximum_wall_time_seconds: float = 3_600.0
    maximum_sheets: int = 16
    maximum_theme_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        """Validate the limits; the class docstring states their domains."""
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
    """Identity of the workbook file that a domain was read from.

    The workbook reader creates this record after the file-size check and before it parses any
    sheet. The domain keeps it as provenance: the recorded origin of the imported values. The record
    is not a computation input. It never makes a result stale, and a later edit of the domain
    records keeps it, because it describes the import, not the current state.

    Attributes
    ----------
    path : str
        Absolute path of the workbook as read, from ``Path.resolve()``. Nonempty text.
    size_bytes : int
        File size in bytes from the file metadata, at least 0.
    modified_utc : str or None
        Modification time in Coordinated Universal Time (UTC) as
        ``YYYY-MM-DDTHH:MM:SS.fffffffffZ``, with nine fraction digits (exact nanoseconds), in the
        proleptic Gregorian calendar without leap seconds. None when the time is unavailable, before
        1970-01-01, or after 9999-12-31T23:59:59.999999999Z, the last instant that Python
        ``datetime`` can represent.
    sha256 : str
        SHA-256 digest of the file bytes as 64 lowercase hexadecimal digits.

    Raises
    ------
    TypeError
        ``path`` or ``sha256`` is not text, ``size_bytes`` is a bool or not an integer, or
        ``modified_utc`` is neither text nor None.
    ValueError
        ``path`` is empty, ``size_bytes`` is negative, ``modified_utc`` does not follow the time
        format, or ``sha256`` is not 64 lowercase hexadecimal digits.

    Notes
    -----
    A path, a size, and a time do not identify content: a copy, a rename, or an edit with a kept
    time changes them independently of the values. The digest identifies the bytes that the reader
    read. The record describes the file when the reader opened it; a file that changes during the
    read is not detected.
    """

    path: str
    size_bytes: int
    modified_utc: str | None
    sha256: str

    def __post_init__(self) -> None:
        """Validate the kind and value of every field; the class docstring states the domains."""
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
