# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validated Box X-Ray configuration and the planning of its projection work.

:class:`XRayDomain` holds the inputs of a Box X-Ray inspection: design variables, quantities of
interest, constant parameters, projection pairs, and the computation and display options. The
:mod:`designoptpy.sso.xray` module docstring explains the raw measures and deficits, the
activation, the freshness of results, and the admission of projection work.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import combinations
from numbers import Real
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import CallableMapping
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    as_float_array,
    read_only_array,
    snapshot_value,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.configuration import clone_configuration
from designoptpy.core.geometry import Box
from designoptpy.core.validation import validate_integer

from ._xray_data import XRaySampleData
from ._xray_types import (
    _BAD_RGB,
    _VIOLATION_RGB,
    DesignParameter,
    DesignVariable,
    Evaluator,
    PlotOptions,
    QuantityOfInterest,
    Sampler,
    SourceWorkbook,
    XRayResourceLimits,
    XRayWorkPlan,
    _validated_evaluator,
)
from .evaluation import MappingEvaluator, MeasureDeficitOptions
from .models import BoxSsoOptions

# Assignments to these fields change the computation inputs and increment the revision.
_COMPUTATION_FIELDS = frozenset(
    {
        "evaluator",
        "sample_data",
        "variables",
        "quantities_of_interest",
        "parameters",
        "desired_pairs",
        "sampling_method",
        "sampling_options",
        "number_samples_per_plot",
        "optimization_options",
        "performance_deficit_options",
        "physical_deficit_options",
        "physical_lower",
        "physical_upper",
        "reuse_transposed_pair_samples",
    }
)

# Options that ``_validated_option`` checks and normalizes, in validation order. Every
# assignment to one of these names after construction passes through that check. These
# are also the only names that ``configure`` accepts.
_VALIDATED_OPTIONS = (
    "evaluator",
    "sample_data",
    "monitor",
    "optimization_options",
    "maximum_number_of_plots_per_row",
    "sampling_method",
    "sampling_options",
    "number_samples_per_plot",
    "marker_colors_criterion",
    "plot_options_valid",
    "plot_options_bad",
    "plot_options_physically_infeasible",
    "plot_options_intervals",
    "plot_options_box",
    "axis_labels_options",
    "legend_options",
    "draggable_lines_color",
    "draggable_line_options",
    "patch_relative_width",
    "patch_alpha",
    "patch_options",
    "performance_deficit_options",
    "physical_deficit_options",
    "physical_lower",
    "physical_upper",
    "initial_view",
    "reuse_transposed_pair_samples",
    "reuse_unchanged_projections",
    "batch_across_pairs",
    "maximum_evaluation_batch_size",
    "source_workbook",
)
# Views that an application can show first: one projection per selected pair, or the matrix
# of every ordered pair.
_INITIAL_VIEWS = ("normal", "matrix")

# Plotting option groups. Their keys are Matplotlib keyword names, passed unchanged to the
# drawing call: Axes.scatter for the three sample classes, Line2D for the interval, box, and
# draggable lines, Text for the axis labels, Axes.legend for the legends, and Patch for the
# selection patches.
_PLOT_OPTION_NAMES = frozenset(
    {
        "plot_options_valid",
        "plot_options_bad",
        "plot_options_physically_infeasible",
        "plot_options_intervals",
        "plot_options_box",
        "draggable_line_options",
        "axis_labels_options",
        "legend_options",
        "patch_options",
    }
)

# The automatic projection sample count when number_samples_per_plot is None.
_DEFAULT_SAMPLES_PER_PLOT = 3_000


@dataclass(slots=True)
class XRayDomain:
    """Validated Box X-Ray model inputs and display settings.

    Change the records with the ``set_*`` methods and the options with :meth:`configure`. Each
    validates a complete replacement before it stores it, so a rejected edit changes nothing. To
    change one field of one record, build it with ``dataclasses.replace`` and pass the complete
    tuple, for example ``domain.set_quantities_of_interest([replace(q, active=False), ...])``. A
    direct assignment to an option field, such as ``domain.patch_alpha = 0.5``, applies the
    checks of :meth:`configure` against the other current fields. To change both physical limits,
    use :meth:`configure`, which checks the new pair as one edit. Count options accept an integer
    or a whole-number real such as ``2.0``. Mapping options also accept a sequence of name-value
    pairs. Pair indices start at 0.

    Attributes
    ----------
    evaluator : Evaluator | None, default=None
        Model with one design per row. A callable or a ``response`` method returns raw measures; an
        ``evaluate`` method returns deficits. A domain accepts a model or ``sample_data``, not both.
    sample_data : XRaySampleData | None, default=None
        Stored design coordinates and direct measures, used instead of a model. Its column names
        bind to the variable and quantity records, so a reordering of the records keeps their
        numeric meaning.
    variables : tuple[DesignVariable, ...], default=()
        Design variables in model column order.
    quantities_of_interest : tuple[QuantityOfInterest, ...], default=()
        Performance quantities in evaluator output column order.
    parameters : tuple[DesignParameter, ...], default=()
        Constant parameters that a function evaluator receives as a vector.
    desired_pairs : tuple[tuple[int, int], ...], default=()
        Zero-based variable pairs of the projections. The first index is the horizontal axis. An
        empty value selects every pair ``(i, j)`` with ``i < j``.
    monitor : int, default=1
        One-based monitor number of the application window.
    optimization_options : BoxSsoOptions | Mapping[str, object] | None, default=None
        Options of the box optimization. A mapping uses the box batch-table names and cell rules of
        :mod:`designoptpy.sso.batch`. None selects the ``BoxSsoOptions`` defaults for a model. For
        stored data, None and a mapping start from reduced trimming passes with at most 200 passes,
        because each pass evaluates every stored row again.
    maximum_number_of_plots_per_row : int, default=3
        Largest number of projection columns of the application layouts. The matrix view, with one
        row per variable, is the one exception.
    initial_view : {"normal", "matrix"}, default="normal"
        View that the application shows first. ``"normal"`` shows one projection per selected pair.
        ``"matrix"`` shows every ordered pair: row ``i`` holds variable ``i`` on the vertical axis
        against every other variable. None or blank text selects ``"normal"``.
    reuse_transposed_pair_samples : bool, default=True
        True gives a pair ``(b, a)`` after a pair ``(a, b)`` the samples of ``(a, b)`` with the axes
        swapped, so each unordered pair is evaluated once. False evaluates every ordered pair with
        its own samples. Both sample the same distribution; True saves model evaluations.
    reuse_unchanged_projections : bool, default=False
        True lets :meth:`XRaySession.compute_projections` copy a retained model projection whose
        sampling box did not change after a bound edit, instead of drawing and evaluating it again.
        It copies only from a run with the same evaluation options (sample count, batch size,
        requirement space, marker criterion, and ``batch_across_pairs``). True declares that the
        model responses do not depend on the design-space and solution-box bounds; the computation
        cannot check this. Tradeoff: fewer model evaluations, but a seeded result differs from a
        full recomputation, and a stateful custom sampler gets fewer calls.
    batch_across_pairs : bool, default=False
        False samples, evaluates, and labels one model pair at a time, so each evaluated pair needs
        at least one evaluator call. True draws the samples of every evaluated pair first, in pair
        order, evaluates them in batches of ``maximum_evaluation_batch_size`` rows that span pairs,
        and then labels each pair by itself. The evaluator calls drop to
        ``ceil(evaluated pairs * samples per pair / batch size)``, which helps an evaluator with a
        large fixed cost per call. True requires a row-independent evaluator: the deficits of a row
        must not depend on the other rows of its batch. With a sampler that only draws from the
        generator, the samples and the markers do not change. Tradeoff: the samples of all evaluated
        pairs are in memory at once, and progress reports the pairs only after the last batch.
    maximum_evaluation_batch_size : int, default=10000
        Largest number of rows of one evaluator call of a model projection, at least 1. An explicit
        ``maximum_evaluation_batch_size`` of :meth:`XRaySession.compute_projections` replaces it for
        that call. Stored sessions check the value and run no batch. Tradeoff: fewer, larger calls
        need more memory per call.
    source_workbook : SourceWorkbook | None, default=None
        File identity of the workbook that :func:`~designoptpy.sso.xray.parse_xray_workbook` read
        into this domain. None for a domain that no workbook created. A later record edit keeps it;
        reading another workbook replaces it. It is provenance, not a computation input.
    sampling_method : Sampler | None, default=None
        Projection sampler, called as ``sampling_method(box, count, rng, **options)`` as in
        :func:`designoptpy.sso.plotting.evaluate_selective_projection`. None samples uniformly.
    sampling_options : Mapping[str, object], default={}
        Keyword arguments of the sampler, with its exact keyword names. Nonempty options without
        ``sampling_method`` raise ``ValueError`` when samples are drawn, because the uniform draw
        takes no keywords. The domain accepts the two fields in either order.
    number_samples_per_plot : int | None, default=None
        Samples of each model projection, at least 1. None or empty text selects 3,000. Stored
        projections use every eligible observation and ignore this value.
    marker_colors_criterion : {"worst", "random"} | None, default="worst"
        Rule that selects the violated requirement whose color marks a bad sample. ``"worst"``
        selects the largest active deficit. ``"random"`` draws one violated active requirement from
        a marker stream that derives from the sampling generator without advancing it
        (:func:`designoptpy.sso._projection.marker_generator`), so the samples do not depend on the
        criterion. None computes with ``"worst"``, and the application draws every bad sample in one
        common color. A change takes effect at the next evaluation.
    plot_options_valid : PlotOptions, default={}
        Matplotlib ``Axes.scatter`` keywords of the valid samples, such as ``s``, ``facecolors``,
        ``edgecolors``, ``linewidths``, and ``marker``. The keys of every ``PlotOptions`` field
        reach Matplotlib unchanged. ``s`` is the marker area in points squared (one point is 1/72
        inch), so a marker of diameter ``d`` points has ``s = d**2``.
    plot_options_bad, plot_options_physically_infeasible : PlotOptions, default={}
        The same keywords for the bad and the physically infeasible samples. Model-rejected samples
        use ``plot_options_bad``.
    plot_options_intervals, plot_options_box : PlotOptions, default={}
        Matplotlib ``Line2D`` keywords of the solution interval and box lines, such as
        ``linewidth``, ``linestyle``, ``color``, and ``markersize`` (the marker diameter in points).
    axis_labels_options, legend_options : PlotOptions, default={}
        Matplotlib ``Text`` keywords of the axis labels, such as ``fontsize``, and ``Axes.legend``
        keywords of the legends.
    draggable_lines_color : object, default="#4477AA"
        Matplotlib color of the draggable bound lines. The default is the blue of a computed result.
    draggable_line_options : PlotOptions, default={}
        Matplotlib ``Line2D`` keywords of the draggable bound lines. A ``color`` key replaces
        ``draggable_lines_color``.
    patch_relative_width : float, default=0.01
        Half-width of the selection patch around a bound line, as a positive fraction of the axis
        span. It is also the hit tolerance of a bound drag.
    patch_alpha : float, default=0.01
        Opacity of the selection patches, in ``[0, 1]``.
    patch_options : PlotOptions, default={}
        Additional Matplotlib ``Patch`` keywords of the selection patches, such as ``facecolor``,
        ``edgecolor``, and ``linewidth``.
    resource_limits : XRayResourceLimits, default=XRayResourceLimits()
        Background-job deadline and workbook-structure limits. Projection work has a separate fixed
        cap (see :meth:`XRayWorkPlan.validate`).
    performance_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        Conversion of raw performance measures into deficits. An ``evaluate`` method owns its
        conversion and ignores this option.
    physical_deficit_options : MeasureDeficitOptions, default=MeasureDeficitOptions()
        The same conversion for the raw physical measures.
    physical_lower : float or array_like, default=-inf
        Inclusive lower limit of the raw physical measures: a real scalar, or one entry per physical
        measure, without NaN.
    physical_upper : float or array_like, default=0.0
        Inclusive upper limit of the raw physical measures. Set both limits in one :meth:`configure`
        call: it checks that no lower limit exceeds its upper limit before it stores either.

    Raises
    ------
    TypeError
        If a field has an unsupported type, or a count option is a Boolean.
    ValueError
        If a field value lies outside its domain, or both ``evaluator`` and ``sample_data`` are set.
    """

    evaluator: Evaluator | None = None
    variables: tuple[DesignVariable, ...] = ()
    quantities_of_interest: tuple[QuantityOfInterest, ...] = ()
    parameters: tuple[DesignParameter, ...] = ()
    desired_pairs: tuple[tuple[int, int], ...] = ()
    monitor: int = 1
    optimization_options: BoxSsoOptions | Mapping[str, object] | None = None
    maximum_number_of_plots_per_row: int = 3
    sampling_method: Sampler | None = None
    sampling_options: Mapping[str, object] = field(default_factory=dict)
    number_samples_per_plot: int | None = None
    marker_colors_criterion: object | None = "worst"
    plot_options_valid: PlotOptions = field(default_factory=dict)
    plot_options_bad: PlotOptions = field(default_factory=dict)
    plot_options_physically_infeasible: PlotOptions = field(default_factory=dict)
    plot_options_intervals: PlotOptions = field(default_factory=dict)
    plot_options_box: PlotOptions = field(default_factory=dict)
    axis_labels_options: PlotOptions = field(default_factory=dict)
    legend_options: PlotOptions = field(default_factory=dict)
    draggable_lines_color: object = "#4477AA"
    draggable_line_options: PlotOptions = field(default_factory=dict)
    patch_relative_width: float = 0.01
    patch_alpha: float = 0.01
    patch_options: PlotOptions = field(default_factory=dict)
    resource_limits: XRayResourceLimits = field(default_factory=XRayResourceLimits)
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)
    physical_lower: ArrayLike = -np.inf
    physical_upper: ArrayLike = 0.0
    sample_data: XRaySampleData | None = None
    initial_view: str = "normal"
    reuse_transposed_pair_samples: bool = True
    reuse_unchanged_projections: bool = False
    batch_across_pairs: bool = False
    maximum_evaluation_batch_size: int = 10_000
    source_workbook: SourceWorkbook | None = None

    _revision: int = field(default=0, init=False, repr=False)
    _identity: str = field(default_factory=lambda: uuid.uuid4().hex, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and normalize every field of a new domain."""
        if not isinstance(self.resource_limits, XRayResourceLimits):
            raise TypeError("resource_limits must be XRayResourceLimits")
        self.variables = _records(
            self.variables, DesignVariable, _variable_from_mapping, "design-variable"
        )
        self.quantities_of_interest = _records(
            self.quantities_of_interest,
            QuantityOfInterest,
            _quantity_from_mapping,
            "quantity-of-interest",
        )
        self.parameters = _records(
            self.parameters, DesignParameter, _parameter_from_mapping, "design-parameter"
        )
        self.desired_pairs = _normalize_pairs(self.desired_pairs, self.variables)
        if self.evaluator is not None and self.sample_data is not None:
            raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
        for option in _VALIDATED_OPTIONS:
            setattr(self, option, getattr(self, option))
        _validate_physical_limits(self.physical_lower, self.physical_upper)

    def __setattr__(self, name: str, value: object) -> None:
        """Validate an option value, store the field, and count a computation-input revision.

        Raises
        ------
        TypeError, ValueError
            If ``name`` is an option field and the value is invalid, or a physical limit would
            exceed the other current limit. The field keeps its value.

        Notes
        -----
        During the generated ``__init__``, the check waits until every field exists; then
        ``__post_init__`` checks every option. ``_identity`` is the last field that ``__init__``
        assigns, so its presence marks a constructed domain. A quantity replacement that changes
        only display metadata (labels, colors, texts) keeps the revision, because no deficit
        changes.
        """
        if name in _VALIDATED_OPTIONS and hasattr(self, "_identity"):
            value = self._validated_option(name, value)
            if name == "evaluator" and value is not None and self.sample_data is not None:
                raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
            if name == "sample_data" and value is not None and self.evaluator is not None:
                raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
            if name == "physical_lower":
                _validate_physical_limits(value, self.physical_upper)
            if name == "physical_upper":
                _validate_physical_limits(self.physical_lower, value)
        self._store(name, value)

    def _store(self, name: str, value: object) -> None:
        """Store a field without validation, and count a computation-input revision.

        :meth:`configure` validates its whole update first and then stores each value here, so an
        intermediate physical limit pair cannot reject a valid new pair.
        """
        semantic_change = True
        if name == "quantities_of_interest" and hasattr(self, name):
            semantic_change = _requirement_key(self.quantities_of_interest) != _requirement_key(
                cast(tuple[QuantityOfInterest, ...], value)
            )
        object.__setattr__(self, name, value)
        if name in _COMPUTATION_FIELDS and hasattr(self, "_revision") and semantic_change:
            object.__setattr__(self, "_revision", self._revision + 1)

    @classmethod
    def from_sample_data(
        cls,
        data: XRaySampleData,
        *,
        quantity_lower: ArrayLike = -np.inf,
        quantity_upper: ArrayLike = np.inf,
        quantity_colors: Sequence[ArrayLike] | None = None,
        design_space: Box | ArrayLike | None = None,
        solution_box: Box | ArrayLike | None = None,
        desired_pairs: Sequence[tuple[int | str, int | str]] = (),
        **options: object,
    ) -> XRayDomain:
        """Build a stored-data domain from observations and optional requirement limits.

        Missing names become ``x1``, ``x2``, ... and ``q1``, ``q2``, .... The default bounds make
        the observed extremes visible; they do not describe the behavior between observed designs.

        Parameters
        ----------
        data : XRaySampleData
            Stored design coordinates and direct measures.
        quantity_lower : float or array_like, default=-inf
            Lower limit of each quantity: a scalar, or one entry per quantity. The default sets no
            requirement.
        quantity_upper : float or array_like, default=inf
            Upper limit of each quantity, in the same forms.
        quantity_colors : Sequence[array_like] | None, default=None
            One RGB triple per quantity. None cycles through the red of bad designs, purple, and
            darker shades of both.
        design_space : Box | array_like | None, default=None
            Finite ``Box``, or a two-row bound array with the lower bounds first. None extends each
            observed range by 2 percent at each end, and gives a constant column the half-width
            ``max(abs(value), 1) / 2``. These bounds stay finite, also for a range wider than the
            largest float.
        solution_box : Box | array_like | None, default=None
            Solution box in the same forms. None selects the design space.
        desired_pairs : Sequence[tuple[int | str, int | str]], default=()
            Projection pairs by zero-based index or by name. Empty selects every two-variable
            combination.
        **options : object
            Further domain options, as in :meth:`configure`.

        Returns
        -------
        XRayDomain
            Validated domain with no model.

        Raises
        ------
        TypeError
            If ``data`` is not ``XRaySampleData``, or an option has a wrong type.
        ValueError
            If ``options`` names ``evaluator``, ``sample_data``, ``variables``, or
            ``quantities_of_interest``; a bound has another dimension than the variables;
            ``quantity_colors`` has another length than the quantities; or a value is invalid.
        """
        if not isinstance(data, XRaySampleData):
            raise TypeError("data must be XRaySampleData")
        if any(
            name in options
            for name in ("evaluator", "sample_data", "variables", "quantities_of_interest")
        ):
            raise ValueError("from_sample_data defines the source, variables, and quantities")
        variables = data.variable_names or tuple(
            f"x{i + 1}" for i in range(data.design_samples.shape[1])
        )
        quantities = data.quantity_names or tuple(
            f"q{i + 1}" for i in range(data.performance_measures.shape[1])
        )
        if design_space is None:
            lower = np.min(data.design_samples, axis=0)
            upper = np.max(data.design_samples, axis=0)
            margin = np.where(
                upper == lower, np.maximum(np.abs(lower), 1.0) / 2.0, 0.02 * upper - 0.02 * lower
            )
            largest = np.finfo(float).max
            # An end next to the largest float overflows here and is clipped back to it.
            with np.errstate(over="ignore"):
                domain_box = Box(
                    np.maximum(lower - margin, -largest), np.minimum(upper + margin, largest)
                )
        else:
            domain_box = (
                design_space if isinstance(design_space, Box) else _box_from_array(design_space)
            )
        box = (
            domain_box
            if solution_box is None
            else (solution_box if isinstance(solution_box, Box) else _box_from_array(solution_box))
        )
        if domain_box.dimension != len(variables) or box.dimension != len(variables):
            raise ValueError("stored-data bounds must have one coordinate per design variable")
        lower_limits = np.broadcast_to(
            as_float_array(quantity_lower, name="quantity_lower"), (len(quantities),)
        )
        upper_limits = np.broadcast_to(
            as_float_array(quantity_upper, name="quantity_upper"), (len(quantities),)
        )
        colors: tuple[ArrayLike, ...]
        if quantity_colors is None:
            # Violation colors read as bad: shades of red and purple, never green.
            colors = tuple(_VIOLATION_RGB[i % len(_VIOLATION_RGB)] for i in range(len(quantities)))
        else:
            colors = tuple(quantity_colors)
            if len(colors) != len(quantities):
                raise ValueError("quantity_colors must have one RGB triple per quantity")
        domain = cls(
            sample_data=data,
            desired_pairs=cast(tuple[tuple[int, int], ...], desired_pairs),
            variables=tuple(
                DesignVariable(
                    name, domain_box.lower[i], domain_box.upper[i], box.lower[i], box.upper[i]
                )
                for i, name in enumerate(variables)
            ),
            quantities_of_interest=tuple(
                QuantityOfInterest(
                    name,
                    lower_limits[i],
                    upper_limits[i],
                    violation_color=cast(
                        tuple[float, float, float],
                        tuple(float(value) for value in np.asarray(colors[i])),
                    ),
                )
                for i, name in enumerate(quantities)
            ),
        )
        domain.configure(options)
        return domain

    @property
    def identity(self) -> str:
        """Return the identifier of this domain; a snapshot keeps it, a new domain gets its own.

        Returns
        -------
        str
        """
        return self._identity

    @property
    def revision(self) -> int:
        """Return the number of accepted assignments to computation inputs.

        Returns
        -------
        int
            Nonnegative count. The freshness section of :mod:`designoptpy.sso.xray` gives its
            role.
        """
        return self._revision

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the computation inputs for result freshness checks.

        The declaration holds the identity, the record values that change deficits, the
        collaborators, and the computation options. It holds no display setting, no work option, and
        no revision (see :mod:`designoptpy.sso.xray`).
        :func:`designoptpy.core.configuration.capture_configuration` copies it. Nested collaborator
        declarations detect coefficient edits that bypass the domain.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            ``(inputs, complete)``. ``complete`` is True only for this exact class; a subclass must
            declare its added inputs to claim completeness.
        """
        return {
            "identity": self.identity,
            "variables": tuple(
                (item.name, item.lower, item.upper, item.box_lower, item.box_upper)
                for item in self.variables
            ),
            "quantities": _requirement_key(self.quantities_of_interest),
            "parameters": tuple((item.name, item.value) for item in self.parameters),
            "desired_pairs": self.desired_pairs,
            "evaluator": self.evaluator,
            "sample_data": self.sample_data,
            "sampling_method": self.sampling_method,
            "sampling_options": self.sampling_options,
            "number_samples_per_plot": self.number_samples_per_plot,
            "optimization_options": self.optimization_options,
            "performance_deficit_options": self.performance_deficit_options,
            "physical_deficit_options": self.physical_deficit_options,
            "physical_lower": self.physical_lower,
            "physical_upper": self.physical_upper,
            "reuse_transposed_pair_samples": self.reuse_transposed_pair_samples,
        }, type(self) is XRayDomain

    def snapshot(self) -> XRayDomain:
        """Return a copy with the same identity and revision for an isolated computation.

        A projection or an optimization computes on the copy, for example in a worker thread, so
        later edits of this domain do not change a running computation.

        Returns
        -------
        XRayDomain
            Copy with the same ``identity`` and ``revision``. An evaluator or a sampler with
            ``clone_configuration`` is cloned. Other collaborators stay shared, so their hidden
            state is not isolated.
        """
        snapshot = replace(
            self,
            evaluator=clone_configuration(self.evaluator),
            sampling_method=clone_configuration(self.sampling_method),
        )
        object.__setattr__(snapshot, "_identity", self.identity)
        object.__setattr__(snapshot, "_revision", self.revision)
        return snapshot

    @property
    def design_space(self) -> Box:
        """Return the outer design-space box in variable order.

        Returns
        -------
        Box
            Finite bounds, one coordinate per variable.

        Raises
        ------
        RuntimeError
            If the domain has no variables.
        """
        self._require_variables()
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        """Return the current solution box in variable order.

        Returns
        -------
        Box
            Finite bounds inside the design space, one coordinate per variable.

        Raises
        ------
        RuntimeError
            If the domain has no variables.
        """
        self._require_variables()
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    def _active_mask(self) -> np.ndarray:
        """Return the activation of each quantity of interest as a Boolean vector.

        Returns
        -------
        numpy.ndarray of bool, shape (n_quantities,)
            True for an active quantity, in evaluator column order.
        """
        return np.asarray([item.active for item in self.quantities_of_interest], dtype=bool)

    def configure(
        self,
        options: Mapping[str, object] | None = None,
        /,
        **kwargs: object,
    ) -> None:
        """Validate and store options given by their exact field names.

        Every value and the physical interval are validated before the first assignment, so a
        rejected call changes nothing. The records and the pairs are not options; use the ``set_*``
        methods. The total sample count is checked by the projection request, not here (see
        :mod:`designoptpy.sso.xray`).

        Parameters
        ----------
        options : Mapping[str, object] | None, default=None
            Option values keyed by field name, such as ``number_samples_per_plot``. Another
            spelling, such as ``NumberOfSamplesPerPlot``, raises ``ValueError``.
        **kwargs : object
            Further option values. They replace entries of ``options`` with the same name.

        Raises
        ------
        ValueError
            If a name is not a settable option field, a value lies outside its domain, a physical
            lower limit exceeds its upper limit, or both ``evaluator`` and ``sample_data`` would be
            set.
        TypeError
            If a value has the wrong type.
        """
        proposed: dict[str, object] = {}
        for source in (() if options is None else options.items(), kwargs.items()):
            for name, value in source:
                if name not in _VALIDATED_OPTIONS:
                    raise ValueError(f"unknown or non-settable Box X-Ray option {name!r}")
                proposed[name] = self._validated_option(name, value)
        _validate_physical_limits(
            proposed.get("physical_lower", self.physical_lower),
            proposed.get("physical_upper", self.physical_upper),
        )
        if (
            proposed.get("evaluator", self.evaluator) is not None
            and proposed.get("sample_data", self.sample_data) is not None
        ):
            raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
        # Every value and the pair checks hold for the complete update, so store without checks.
        for name, value in proposed.items():
            self._store(name, value)

    def set_design_variables(
        self,
        variables: Sequence[DesignVariable | Mapping[str, object]],
    ) -> None:
        """Replace all design variables and keep the projection pairs valid.

        Pairs follow their variable names through a reordering. If a pair names a removed variable,
        the pairs become every two-variable combination. Stored data follows the new variable order.

        Parameters
        ----------
        variables : Sequence[DesignVariable | Mapping[str, object]]
            Variables in model column order. A mapping accepts field or workbook names.

        Raises
        ------
        ValueError
            If two variables share a name, a mapping is invalid, or the names do not match the
            stored-data columns.
        """
        normalized = _records(variables, DesignVariable, _variable_from_mapping, "design-variable")
        try:
            named_pairs = tuple(
                (self.variables[left].name, self.variables[right].name)
                for left, right in self.desired_pairs
            )
            pairs = _normalize_pairs(named_pairs, normalized)
        except ValueError:
            pairs = _normalize_pairs((), normalized)
        aligned_data = None
        if self.sample_data is not None:
            aligned_data = self.sample_data.aligned(
                tuple(item.name for item in normalized),
                tuple(item.name for item in self.quantities_of_interest),
            )
        self.variables = normalized
        self.desired_pairs = pairs
        if (
            aligned_data is not None
            and self.sample_data is not None
            and aligned_data.variable_names != self.sample_data.variable_names
        ):
            self.sample_data = aligned_data

    def set_quantities_of_interest(
        self,
        quantities: Sequence[QuantityOfInterest | Mapping[str, object]],
    ) -> None:
        """Replace all quantities of interest.

        Parameters
        ----------
        quantities : Sequence[QuantityOfInterest | Mapping[str, object]]
            Quantities in evaluator output column order. A mapping accepts field or workbook names.

        Raises
        ------
        TypeError, ValueError
            If two quantities share a name, a mapping is invalid, or the names do not match the
            stored-data columns.
        """
        normalized = _records(
            quantities, QuantityOfInterest, _quantity_from_mapping, "quantity-of-interest"
        )
        aligned_data = None
        if self.sample_data is not None:
            aligned_data = self.sample_data.aligned(
                tuple(item.name for item in self.variables),
                tuple(item.name for item in normalized),
            )
        self.quantities_of_interest = normalized
        if (
            aligned_data is not None
            and self.sample_data is not None
            and aligned_data.quantity_names != self.sample_data.quantity_names
        ):
            self.sample_data = aligned_data

    def set_system_parameters(
        self,
        parameters: Sequence[DesignParameter | Mapping[str, object]],
    ) -> None:
        """Replace all constant parameters; an empty sequence removes them.

        Parameters
        ----------
        parameters : Sequence[DesignParameter | Mapping[str, object]]
            Parameters in the order of the vector that a function evaluator receives.

        Raises
        ------
        ValueError
            If two parameters share a name or a mapping is invalid.
        """
        self.parameters = _records(
            parameters, DesignParameter, _parameter_from_mapping, "design-parameter"
        )

    def set_plot_desired_pairs(self, pairs: object | None = None) -> None:
        """Replace the projection pairs, given by zero-based indices or by variable names.

        A reversed pair is a different plot, because it swaps the axes.

        Parameters
        ----------
        pairs : object | None, default=None
            Ordered pairs. None or an empty sequence selects every two-variable combination.

        Raises
        ------
        TypeError, ValueError
            If an entry has an unsupported type, a pair does not name two distinct valid variables,
            or an ordered pair repeats.
        """
        self.desired_pairs = _normalize_pairs(pairs, self.variables)

    def set_solution_box(self, box: Box | ArrayLike) -> None:
        """Replace all solution-box bounds with a box inside the design space.

        Parameters
        ----------
        box : Box | array_like
            A ``Box``, or a two-row array with the lower bounds first.

        Raises
        ------
        ValueError
            If the box dimension differs from the domain or a bound lies outside the design space.
        """
        self.variables = self._solution_variables(box)

    def with_solution_box(self, box: Box | ArrayLike) -> XRayDomain:
        """Return a new domain with the requested solution box; this domain is unchanged.

        Parameters
        ----------
        box : Box | array_like
            A ``Box``, or a two-row array with the lower bounds first.

        Returns
        -------
        XRayDomain
            New domain with its own identity.

        Raises
        ------
        ValueError
            If the box dimension differs from the domain or a bound lies outside the design space.
        """
        output = replace(self)
        output.set_solution_box(box)
        return output

    def _solution_variables(self, box: Box | ArrayLike) -> tuple[DesignVariable, ...]:
        """Return the variable records of a proposed solution box, without storing them.

        Parameters
        ----------
        box : Box | array_like
            A ``Box``, or a two-row array with finite ordered bounds, lower bounds first.

        Returns
        -------
        tuple[DesignVariable, ...]
            Variable records in domain order with ``box_lower`` and ``box_upper`` replaced.

        Raises
        ------
        ValueError
            If the box dimension differs from the domain or a bound lies outside the design space.
        """
        candidate = box if isinstance(box, Box) else _box_from_array(box)
        if candidate.dimension != len(self.variables):
            raise ValueError("solution box dimension differs from domain")
        if np.any(candidate.lower < self.design_space.lower) or np.any(
            candidate.upper > self.design_space.upper
        ):
            raise ValueError("solution box must remain inside the design space")
        return tuple(
            replace(
                variable,
                box_lower=float(candidate.lower[i]),
                box_upper=float(candidate.upper[i]),
            )
            for i, variable in enumerate(self.variables)
        )

    def effective_evaluator(self) -> Evaluator:
        """Return the optimizer evaluator: the limit evaluator with inactive quantities disabled.

        Returns
        -------
        Evaluator
            A ``QoiMaskEvaluator``. Its performance deficits are negative infinity in the columns of
            inactive quantities.

        Raises
        ------
        RuntimeError
            If no evaluator is configured.

        Notes
        -----
        Negative infinity is the neutral deficit, so an inactive quantity never rejects a sample.
        Positive infinity stays, so an inactive quantity never hides a model rejection. The physical
        deficits do not change, so it never hides a physical violation.
        """
        from ._projection import QoiMaskEvaluator

        return QoiMaskEvaluator(cast(Any, self.limit_evaluator()), self._active_mask())

    def limit_evaluator(self) -> Evaluator:
        """Return the evaluator that applies the declared limits of every quantity.

        The evaluator ignores the activation, so the deficit of an inactive quantity keeps its
        finite margin (see :mod:`designoptpy.sso.xray`). A function evaluator receives the
        parameter vector as a second argument when parameters exist.

        Returns
        -------
        Evaluator
            The configured evaluator unchanged when it has an ``evaluate`` method. Otherwise a
            ``MappingEvaluator`` that converts the raw measures with the quantity limits, the
            physical limits, and the two deficit options.

        Raises
        ------
        RuntimeError
            If no evaluator is configured.
        """
        if self.evaluator is None:
            raise RuntimeError("Box X-Ray requires a configured system evaluator")
        if hasattr(self.evaluator, "evaluate"):
            return self.evaluator
        quantities = self.quantities_of_interest
        lower: float | FloatArray = (
            -np.inf if not quantities else np.asarray([item.lower for item in quantities])
        )
        upper: float | FloatArray = (
            np.inf if not quantities else np.asarray([item.upper for item in quantities])
        )
        mapping: object
        if hasattr(self.evaluator, "response"):
            mapping = self.evaluator
        else:
            parameters = np.asarray([item.value for item in self.parameters], dtype=float)
            mapping = CallableMapping(
                self.evaluator,
                parameters=parameters,
                parameter_mode="single" if parameters.size else "omit",
            )
        return MappingEvaluator(
            cast(Any, mapping),
            lower,
            upper,
            physical_lower=cast(Any, self.physical_lower),
            physical_upper=cast(Any, self.physical_upper),
            performance_deficit_options=self.performance_deficit_options,
            physical_deficit_options=self.physical_deficit_options,
        )

    def plan_workload(
        self,
        number_samples: int | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> XRayWorkPlan:
        """Count the work of one projection request and check its total sample count.

        A projection request calls this method before it draws the first sample. A caller can also
        call it to check a planned request without evaluating it.

        Parameters
        ----------
        number_samples : int | None, default=None
            Samples per model projection. None uses ``number_samples_per_plot``. Stored-data domains
            require None and select every eligible row.
        pairs : Sequence[tuple[int, int]] | None, default=None
            Ordered pairs of the request, validated as ``desired_pairs`` are. None uses
            ``desired_pairs``. A request can show other pairs, such as every ordered pair of a
            matrix view, without changing the configuration.

        Returns
        -------
        XRayWorkPlan
            Pairs, sample rows, evaluator rows, and panels. With ``reuse_transposed_pair_samples``,
            a pair whose transpose comes earlier adds sample rows but no evaluator rows;
            ``reused_pair_count`` counts these pairs. A stored-data plan counts the rows of each
            panel (see :func:`stored_panel_masks`), which can differ or be zero, and zero evaluator
            rows.

        Raises
        ------
        TypeError
            If ``number_samples`` is neither an integer nor a real scalar.
        ValueError
            If ``number_samples`` is not a positive whole number, is given for stored data, or the
            pairs times the samples per pair exceed the cap of :meth:`XRayWorkPlan.validate`.
        """
        pairs = (
            self.desired_pairs
            if pairs is None
            else _normalize_pairs(tuple(pairs), self.variables)
            if pairs
            else ()
        )
        if self.sample_data is not None:
            if number_samples is not None:
                raise ValueError(
                    "stored-data projections use all eligible rows; number_samples does not apply"
                )
            data = self.sample_data.aligned(
                tuple(item.name for item in self.variables),
                tuple(item.name for item in self.quantities_of_interest),
            )
            masks = stored_panel_masks(
                data.design_samples, self.design_space, self.solution_box, pairs
            )
            counts = tuple(int(np.count_nonzero(mask)) for mask in masks)
            return XRayWorkPlan(
                pairs=pairs,
                samples_per_pair=0,
                sample_count=sum(counts),
                evaluation_count=0,
                figure_count=len(pairs),
                source_mode="stored",
                per_pair_counts=counts,
            ).validate()
        count = self.number_samples_per_plot if number_samples is None else number_samples
        if count is None:
            count = _DEFAULT_SAMPLES_PER_PLOT
        count = _positive_integer(count, "number_samples")
        reused = sum(transposed_earlier(pairs)) if self.reuse_transposed_pair_samples else 0
        return XRayWorkPlan(
            pairs=pairs,
            samples_per_pair=count,
            sample_count=count * len(pairs),
            evaluation_count=count * (len(pairs) - reused),
            figure_count=len(pairs),
            reused_pair_count=reused,
        ).validate()

    def _validated_option(self, name: str, value: object) -> object:
        """Return one option value after its type and range checks.

        The check is idempotent: a value that it returned passes it again unchanged. A constructed
        domain can therefore check every assignment, also the assignments of :meth:`configure` after
        its own check.

        Parameters
        ----------
        name : str
            Option field name.
        value : object
            Proposed option value.

        Returns
        -------
        object
            The normalized value. Mapping options become read-only copies with unchanged keys and
            values. Names without a rule return their value unchanged.

        Raises
        ------
        TypeError, ValueError
            If the value has the wrong type or lies outside its domain.
        """
        if name == "evaluator":
            return _validated_evaluator(value)
        if name == "sample_data":
            if value is None:
                return None
            if not isinstance(value, XRaySampleData):
                raise TypeError("sample_data must be XRaySampleData or None")
            return value.aligned(
                tuple(item.name for item in self.variables),
                tuple(item.name for item in self.quantities_of_interest),
            )
        if name == "source_workbook":
            if value is not None and not isinstance(value, SourceWorkbook):
                raise TypeError("source_workbook must be SourceWorkbook or None")
            return value
        if name in {"performance_deficit_options", "physical_deficit_options"}:
            if not isinstance(value, MeasureDeficitOptions):
                raise TypeError(f"{name} must be MeasureDeficitOptions")
            return value
        if name in {"physical_lower", "physical_upper"}:
            array = as_float_array(value, name=name)
            if array.ndim > 1 or np.any(np.isnan(array)):
                raise ValueError(f"{name} must be a real scalar or vector without NaN")
            return float(array) if array.ndim == 0 else snapshot_value(array)
        if name in {"monitor", "maximum_number_of_plots_per_row", "maximum_evaluation_batch_size"}:
            return _positive_integer(value, name)
        if name == "number_samples_per_plot":
            if value is None or (isinstance(value, str) and not value):
                return None
            return _positive_integer(value, name)
        if name == "sampling_method":
            if value is not None and not callable(value):
                raise TypeError("sampling_method must be callable or None")
            return value
        if name == "marker_colors_criterion":
            if value is None:
                return None
            # A workbook cell can hold surrounding white space. The trimmed
            # name follows the choice-name rule of designoptpy.core.choices.
            return parse_choice(
                value.strip() if isinstance(value, str) else value,
                ("random", "worst"),
                name="marker_colors_criterion",
            )
        if name == "optimization_options":
            if value is None or isinstance(value, BoxSsoOptions):
                return value
            return _name_value_mapping(value, name)
        if name == "sampling_options" or name in _PLOT_OPTION_NAMES:
            return _name_value_mapping(value, name)
        if name == "patch_relative_width":
            number = _finite_float(value, name)
            if number <= 0:
                raise ValueError("patch_relative_width must be positive")
            return number
        if name == "patch_alpha":
            number = _finite_float(value, name)
            if not 0 <= number <= 1:
                raise ValueError("patch_alpha must lie in [0, 1]")
            return number
        if name == "initial_view":
            if value is None or (isinstance(value, str) and not value.strip()):
                return "normal"
            return parse_choice(
                value.strip() if isinstance(value, str) else value,
                _INITIAL_VIEWS,
                name="initial_view",
            )
        if name in (
            "reuse_transposed_pair_samples",
            "reuse_unchanged_projections",
            "batch_across_pairs",
        ):
            return _boolean(value, name)
        return value

    def _require_variables(self) -> None:
        """Raise RuntimeError for a domain without design variables."""
        if not self.variables:
            raise RuntimeError("Box X-Ray domain does not define design variables")

    def _copy_from(self, other: XRayDomain) -> None:
        """Store every constructor field of a validated domain in this domain.

        The fields are stored without a second check, so an intermediate physical limit pair
        cannot reject a valid new pair. The identity stays, and changed inputs count as revisions.

        Parameters
        ----------
        other : XRayDomain
            Validated domain whose constructor fields are copied.
        """
        object.__setattr__(self, "evaluator", None)
        object.__setattr__(self, "sample_data", None)
        for item in fields(self):
            if item.init:
                self._store(item.name, getattr(other, item.name))


def _requirement_key(
    quantities: Sequence[QuantityOfInterest],
) -> tuple[tuple[str, float, float, bool], ...]:
    """Return the quantity values that change deficits: name, limits, and activation.

    Parameters
    ----------
    quantities : Sequence[QuantityOfInterest]
        Quantity records.

    Returns
    -------
    tuple of tuple[str, float, float, bool]
        Name, lower limit, upper limit, and activation of each quantity, in input order.
    """
    return tuple((item.name, item.lower, item.upper, item.active) for item in quantities)


def _validate_physical_limits(lower: object, upper: object) -> None:
    """Require broadcast-compatible physical limits with no lower limit above its upper limit.

    Parameters
    ----------
    lower, upper : object
        Scalar or per-measure physical limits; infinities mean unbounded sides. Equal limits define
        an inclusive interval of zero width.

    Raises
    ------
    ValueError
        If the shapes cannot broadcast or a lower limit exceeds its upper limit.
    """
    try:
        lower_array, upper_array = np.broadcast_arrays(
            np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        )
    except ValueError as error:
        raise ValueError("physical limits must have compatible shapes") from error
    if np.any(lower_array > upper_array):
        raise ValueError("physical_lower must not exceed physical_upper")


def _records[R: (DesignVariable, QuantityOfInterest, DesignParameter)](
    values: Sequence[R | Mapping[str, object]],
    record_type: type[R],
    from_mapping: Callable[[Mapping[str, object]], R],
    kind: str,
) -> tuple[R, ...]:
    """Return records in input order, built from mappings where needed, with unique names.

    Parameters
    ----------
    values : Sequence[R | Mapping[str, object]]
        Records, kept unchanged, or field mappings.
    record_type : type[R]
        Record class.
    from_mapping : Callable[[Mapping[str, object]], R]
        Builder of one record from a mapping.
    kind : str
        Record kind named in the error message.

    Returns
    -------
    tuple[R, ...]
        Records in input order.

    Raises
    ------
    ValueError
        If two records share a name, or a mapping is invalid.
    """
    result = tuple(
        value if isinstance(value, record_type) else from_mapping(cast(Mapping[str, object], value))
        for value in values
    )
    names = [item.name for item in result]
    if len(names) != len(set(names)):
        raise ValueError(f"{kind} names must be unique")
    return result


def _normalize_pairs(
    raw_pairs: object | None,
    variables: tuple[DesignVariable, ...],
) -> tuple[tuple[int, int], ...]:
    """Return validated zero-based projection pairs in their supplied order.

    Parameters
    ----------
    raw_pairs : object | None
        Sequence or array of pairs, or None. A pair holds two indices or two names, or it is a
        mapping with a ``DesignVariableName`` pair. None or an empty input selects every
        two-variable combination.
    variables : tuple[DesignVariable, ...]
        Domain variables that names and indices refer to.

    Returns
    -------
    tuple[tuple[int, int], ...]
        Zero-based index pairs. The default is every pair ``(i, j)`` with ``i < j``, in increasing
        order.

    Raises
    ------
    TypeError
        If the input or an entry has an unsupported type.
    ValueError
        If a pair does not hold exactly two entries, names an unknown variable, uses an out-of-range
        or repeated index, or repeats an ordered pair.
    """
    if raw_pairs is None:
        return tuple(combinations(range(len(variables)), 2))
    if isinstance(raw_pairs, np.ndarray):
        if raw_pairs.size == 0:
            return tuple(combinations(range(len(variables)), 2))
        candidates: object = raw_pairs.tolist()
    else:
        candidates = raw_pairs
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise TypeError("desired pairs must be a sequence, array, or None")
    if len(candidates) == 0:
        return tuple(combinations(range(len(variables)), 2))
    names = {item.name: index for index, item in enumerate(variables)}
    result: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_pair in candidates:
        pair_value: object = raw_pair
        if isinstance(raw_pair, Mapping):
            pair_value = raw_pair.get("DesignVariableName", raw_pair.get("design_variable_name"))
        if not isinstance(pair_value, Sequence) or isinstance(pair_value, (str, bytes)):
            raise TypeError("every desired pair must be a two-element sequence")
        pair_items = tuple(pair_value)
        if len(pair_items) != 2:
            raise ValueError("every desired pair must contain exactly two variables")
        indices: list[int] = []
        for item in pair_items:
            if isinstance(item, str):
                if item not in names:
                    raise ValueError(f"unknown design variable in desired pair: {item!r}")
                indices.append(names[item])
            elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                indices.append(int(item))
            else:
                raise TypeError("desired-pair entries must be names or zero-based integers")
        if indices[0] == indices[1] or any(
            index < 0 or index >= len(variables) for index in indices
        ):
            raise ValueError("desired pairs require two distinct valid variable indices")
        pair = (indices[0], indices[1])
        if pair in seen:
            raise ValueError("desired pairs must not contain duplicate ordered pairs")
        seen.add(pair)
        result.append(pair)
    return tuple(result)


def _mapping_value(mapping: Mapping[str, object], *names: str, default: object = "") -> object:
    """Return the value of the first matching field name, compared without case or punctuation.

    Parameters
    ----------
    mapping : Mapping[str, object]
        Record fields with text keys.
    *names : str
        Candidate names in precedence order. Names match after case folding and removal of every
        character other than lowercase ASCII letters and digits.
    default : object, default=""
        Value returned when no candidate name matches.

    Returns
    -------
    object
        Value of the first matching name, or ``default``. If source keys normalize equally, the last
        source entry wins.
    """
    normalized = {re.sub(r"[^a-z0-9]", "", key.casefold()): value for key, value in mapping.items()}
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.casefold())
        if key in normalized:
            return normalized[key]
    return default


def _variable_from_mapping(value: Mapping[str, object]) -> DesignVariable:
    """Build a design variable from Python or workbook field names; all bounds are required.

    Parameters
    ----------
    value : Mapping[str, object]
        Fields such as ``lower`` or ``DesignSpaceLowerBound``, compared as in
        :func:`_mapping_value`.

    Returns
    -------
    DesignVariable
        Validated variable with finite design-space and solution-box bounds.

    Raises
    ------
    ValueError
        If a bound is missing, not real, or not finite, or the record rejects the bounds.
    """
    return DesignVariable(
        _text(_mapping_value(value, "name", "VariableName")),
        _finite_float(_mapping_value(value, "lower", "DesignSpaceLowerBound"), "lower"),
        _finite_float(_mapping_value(value, "upper", "DesignSpaceUpperBound"), "upper"),
        _finite_float(_mapping_value(value, "box_lower", "BoxLowerBound"), "box_lower"),
        _finite_float(_mapping_value(value, "box_upper", "BoxUpperBound"), "box_upper"),
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
    )


def _quantity_from_mapping(value: Mapping[str, object]) -> QuantityOfInterest:
    """Build a quantity of interest from Python or workbook field names.

    Omitted limits are unbounded, an omitted flag is active, and the omitted color and text take the
    record defaults.

    Parameters
    ----------
    value : Mapping[str, object]
        Fields such as ``lower`` or ``LowerLimit``, compared as in :func:`_mapping_value`.

    Returns
    -------
    QuantityOfInterest
        Validated quantity. A limit can be infinite but not NaN.

    Raises
    ------
    TypeError
        If the active flag is not a Boolean.
    ValueError
        If a limit is NaN or not real, or the record rejects a field.
    """
    color = np.asarray(
        _mapping_value(value, "violation_color", "ColorWhenViolated", default=_BAD_RGB),
        dtype=float,
    ).reshape(-1)
    active = _mapping_value(value, "active", "ActiveStatus", default=True)
    if not isinstance(active, bool):
        raise TypeError("quantity-of-interest active status must be bool")
    return QuantityOfInterest(
        _text(_mapping_value(value, "name", "VariableName")),
        _real_float(_mapping_value(value, "lower", "LowerLimit", default=-np.inf), "lower"),
        _real_float(_mapping_value(value, "upper", "UpperLimit", default=np.inf), "upper"),
        active,
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
        cast(tuple[float, float, float], tuple(float(item) for item in color)),
        _text(_mapping_value(value, "violation_text", "ViolatedText", default="violated")),
    )


def _parameter_from_mapping(value: Mapping[str, object]) -> DesignParameter:
    """Build a constant parameter from Python or workbook field names.

    Parameters
    ----------
    value : Mapping[str, object]
        Fields such as ``value`` and ``VariableName``, compared as in :func:`_mapping_value`.

    Returns
    -------
    DesignParameter
        Parameter with a finite value.

    Raises
    ------
    ValueError
        If the value is missing, not real, or not finite, or the record rejects a field.
    """
    return DesignParameter(
        _text(_mapping_value(value, "name", "VariableName")),
        _finite_float(_mapping_value(value, "value"), "value"),
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
    )


def _box_from_array(value: ArrayLike) -> Box:
    """Build a Box from a 2-by-dimension array with the lower bounds in row 0.

    Raises
    ------
    ValueError
        If the array does not have two rows, or ``Box`` rejects the bounds.
    """
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("box bounds must be a 2-by-dimension array")
    return Box(array[0], array[1])


def stored_panel_masks(
    samples: FloatArray,
    design_space: Box,
    solution_box: Box,
    pairs: Sequence[tuple[int, int]],
) -> tuple[BoolArray, ...]:
    """Mark the stored rows of each projection panel, for every pair from one pass.

    A row belongs to the panel of pair ``(i, j)`` when it lies inside the design space and every
    coordinate other than ``i`` and ``j`` lies inside the solution box. This is the bound rule of a
    sampled projection.

    Parameters
    ----------
    samples : FloatArray, shape (n_rows, n_variables)
        Finite stored design rows in variable order.
    design_space, solution_box : Box
        Outer bounds and solution-box bounds in variable order. The solution box lies inside the
        design space.
    pairs : Sequence[tuple[int, int]]
        Ordered pairs of two distinct zero-based variables.

    Returns
    -------
    tuple[BoolArray, ...]
        One read-only Boolean vector of length ``n_rows`` per pair, in pair order. True marks a row
        of the panel. When every panel has the same rows, all pairs share one vector, so a caller
        can select their evidence once.

    Notes
    -----
    One pass counts, for each row, the coordinates outside the solution box. A row belongs to panel
    ``(i, j)`` exactly when this count equals the number of its outside flags at ``i`` and ``j``.
    The test of one pair is then one comparison per row, instead of a test of every other
    coordinate. Without rows that have one or two outside coordinates, every panel holds exactly the
    rows inside the box.
    """
    inside_space = np.all((samples >= design_space.lower) & (samples <= design_space.upper), axis=1)
    outside = (samples < solution_box.lower) | (samples > solution_box.upper)
    # Counts above three need no distinction, so they fit the 8-bit flags below.
    outside_count = np.minimum(np.count_nonzero(outside, axis=1), 3).astype(np.int8)
    if not np.any(inside_space & (outside_count >= 1) & (outside_count <= 2)):
        shared = read_only_array(inside_space & (outside_count == 0))
        return tuple(shared for _ in pairs)
    # A row outside the design space gets the count -1, which no sum of two flags equals.
    eligible_count = np.where(inside_space, outside_count, np.int8(-1))
    # One contiguous 0/1 vector per coordinate keeps each pair test to whole-vector arithmetic.
    flags = np.ascontiguousarray(outside.T).view(np.int8)
    return tuple(read_only_array(eligible_count == flags[i] + flags[j]) for i, j in pairs)


def transposed_earlier(pairs: Sequence[tuple[int, int]]) -> tuple[bool, ...]:
    """Return, for each ordered pair, whether its transpose comes earlier in the sequence.

    Parameters
    ----------
    pairs : Sequence[tuple[int, int]]
        Ordered zero-based pairs without repeats.

    Returns
    -------
    tuple of bool
        True for a pair ``(b, a)`` after a pair ``(a, b)``. Such a pair can reuse the samples of its
        transpose with the axes swapped.
    """
    seen: set[tuple[int, int]] = set()
    flags: list[bool] = []
    for pair in pairs:
        flags.append((pair[1], pair[0]) in seen)
        seen.add((pair[0], pair[1]))
    return tuple(flags)


def _boolean(value: object, name: str) -> bool:
    """Return a Boolean option from a bool, a 0 or 1 number, or a true/false text.

    Parameters
    ----------
    value : object
        Option value, for example from a workbook cell. Text is ``true`` or ``false`` in any ASCII
        letter case, with optional surrounding white space.
    name : str
        Option name used in the error message.

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        If the value is not a recognized Boolean. Other words, such as ``yes`` or ``on``, and text
        that matches only under Unicode case folding are not Booleans.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Real) and float(value) in (0.0, 1.0):
        return bool(float(value))
    text = _ascii_lower(value)
    if text in {"true", "false"}:
        return text == "true"
    raise ValueError(f"{name} must be true or false")


def _ascii_lower(value: object) -> str | None:
    """Return trimmed ASCII text in lowercase for an exact keyword comparison.

    Parameters
    ----------
    value : object
        Candidate keyword, for example an option value from a workbook cell.

    Returns
    -------
    str or None
        The text without surrounding white space and with ASCII letters lowercased. None when
        ``value`` is not text or the trimmed text holds a non-ASCII character.

    Notes
    -----
    Unicode case folding maps some non-ASCII letters to ASCII letters, for example the long s
    (U+017F) to ``s``. The ASCII test keeps such text from matching a keyword.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text.lower() if text.isascii() else None


def _positive_integer(value: object, name: str) -> int:
    """Return a positive integer from an integer or an integer-valued real scalar.

    The spreadsheet literal parser reads every workbook number as a float, so ``5000.0`` is a valid
    count. A whole-number real becomes the equal ``int``; every other value goes to
    :func:`designoptpy.core.validation.validate_integer` with a minimum of one.

    Parameters
    ----------
    value : object
        Candidate count: a Python or NumPy integer, or a real scalar with a whole-number value.
    name : str
        Option name used in the error messages.

    Returns
    -------
    int
        Count, at least one.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean, or neither an integer nor a real scalar.
    ValueError
        If ``value`` is a fractional or nonfinite real, or a count below one.
    """
    if not isinstance(value, (bool, int, np.integer)) and isinstance(value, Real):
        number = float(value)
        if not number.is_integer():
            raise ValueError(f"{name} must be a positive integer; received {number}")
        value = int(number)
    return validate_integer(value, name, minimum=1)


def _finite_float(value: object, name: str) -> float:
    """Return a finite real scalar as a float; Booleans, NaN, and infinity raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _real_float(value: object, name: str) -> float:
    """Return a real scalar in ``[-inf, inf]`` as a float; Booleans and NaN raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, Real) or np.isnan(float(value)):
        raise ValueError(f"{name} must be a non-NaN real scalar")
    return float(value)


def _text(value: object) -> str:
    """Return ``str(value)``, or empty text for None; the text is not trimmed."""
    return "" if value is None else str(value)


def _optional_text(value: object) -> str | None:
    """Return the untrimmed text, or None for empty text, so that a record applies its default."""
    text = _text(value)
    return text if text else None


def _name_value_mapping(value: object, name: str) -> Mapping[str, object]:
    """Return options as a read-only mapping copy with text keys.

    The function accepts a mapping, a sequence of two-element name-value rows, an alternating
    name-value sequence, or a sequence with one alternating name-value row. A workbook cell
    ``{'color','red';'linewidth',2}`` gives the row form, and ``{'color','red','linewidth',2}``
    gives the one-row form. A later duplicate name replaces an earlier one. Keys and values are not
    changed.

    Parameters
    ----------
    value : object
        Options in one of the accepted forms.
    name : str
        Option name used in the error message.

    Returns
    -------
    Mapping[str, object]
        Read-only snapshot of the options.

    Raises
    ------
    TypeError
        If ``value`` has none of the accepted forms.
    """
    if isinstance(value, Mapping):
        pairs: list[tuple[object, object]] = list(value.items())
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = tuple(value)
        if all(
            isinstance(row, Sequence)
            and not isinstance(row, (str, bytes))
            and len(row) == 2
            and isinstance(row[0], str)
            for row in sequence
        ):
            pairs = [(row[0], row[1]) for row in cast(tuple[Sequence[object], ...], sequence)]
        elif (
            len(sequence) == 1
            and isinstance(sequence[0], Sequence)
            and not isinstance(sequence[0], (str, bytes))
            and len(sequence[0]) % 2 == 0
            and all(isinstance(key, str) for key in sequence[0][::2])
        ):
            row = tuple(sequence[0])
            pairs = list(zip(row[::2], row[1::2], strict=True))
        elif len(sequence) % 2 == 0 and all(isinstance(key, str) for key in sequence[::2]):
            pairs = list(zip(sequence[::2], sequence[1::2], strict=True))
        else:
            raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")
    else:
        raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")
    return cast(Mapping[str, object], snapshot_value({str(key): item for key, item in pairs}))
