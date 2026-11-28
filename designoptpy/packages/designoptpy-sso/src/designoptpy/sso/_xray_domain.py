# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Hold the validated Box X-Ray configuration and plan its projection work.

``XRayDomain`` stores the model inputs as read-only records: design variables, quantities of
interest, constant parameters, and projection pairs. It also stores the computation and
display options. Every edit validates a complete replacement before it stores anything.

Notes
-----
Results stay bound to the inputs that produced them. The domain declares those inputs in
``configuration_snapshot``: its identity, the records, the collaborators, and the computation
options. A session compares two such declarations to decide whether a result is current, so
inputs that return to their earlier values make the result current again. ``plan_workload``
checks the total projection sample count of a model projection request, the admission rule of
model work, before any array is allocated. The configuration itself accepts any size.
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
    """Store the validated Box X-Ray model inputs and display settings.

    Read the records directly: ``variables``, ``quantities_of_interest``, ``parameters``,
    and ``desired_pairs``. Change them with ``configure`` and the ``set_*`` methods. To
    change one field of one record, build the replacement with ``dataclasses.replace`` and
    pass the complete tuple, for example
    ``domain.set_quantities_of_interest([replace(q, active=False), ...])``.
    Zero-based indices start at 0; the workbook monitor number starts at 1.

    Attributes
    ----------
    evaluator : Evaluator | None
        Model with one design per row. A callable or a ``response`` method returns raw
        measures; an ``evaluate`` method returns normalized deficits.
    sample_data : XRaySampleData | None
        Stored design coordinates and direct measures instead of a model. A domain
        accepts one source. Stored column names bind to variable and quantity records,
        so reordering records preserves their numeric meaning.
    variables : tuple[DesignVariable, ...]
        Design variables in model column order.
    quantities_of_interest : tuple[QuantityOfInterest, ...]
        Performance quantities in evaluator output column order.
    parameters : tuple[DesignParameter, ...]
        Constant parameters that a function evaluator receives as a vector.
    desired_pairs : tuple[tuple[int, int], ...]
        Zero-based variable pairs of the projection plots. The first index is the
        horizontal axis.
    monitor : int
        One-based monitor number of the application window.
    optimization_options : BoxSsoOptions | Mapping[str, object] | None
        Box solution space optimization options, or a mapping that converts to them.
    maximum_number_of_plots_per_row : int
        Largest number of projection columns of the application layouts: the automatic
        layouts and the fixed per-row choices. The matrix view, with one row per variable, is
        the one exception.
    initial_view : {"normal", "matrix"}
        View that the application shows first. ``"normal"`` shows one projection per
        selected pair. ``"matrix"`` shows every ordered pair: row ``i`` holds variable ``i``
        on the vertical axis against every other variable. A display setting: it changes
        no computation input.
    reuse_transposed_pair_samples : bool
        True gives a pair ``(b, a)`` the samples of an earlier pair ``(a, b)`` with the
        axes swapped, so each unordered pair is evaluated once. False evaluates every
        ordered pair with its own samples. Both sample the same distribution; True saves
        model evaluations.
    reuse_unchanged_projections : bool
        False, the default, draws and evaluates the samples of every pair at each model
        computation. True lets :meth:`XRaySession.compute_projections` copy a retained model
        projection whose sampling box did not change after a bound edit, instead of drawing
        and evaluating it again. Turning it on declares that the model responses do not
        depend on the design-space and solution-box bounds. The evaluator receives the whole
        configuration, so a model could read them, and the computation cannot check this. A
        copied pair keeps its earlier draws, so a seeded result differs from a full
        recomputation, and a stateful custom sampler gets fewer calls. The result records the
        copied pairs and the runs that drew them. A computation choice, not an input: a
        change of this option leaves every retained result current.
    batch_across_pairs : bool
        False, the default, samples, evaluates, and labels one model pair at a time, so each
        evaluated pair needs at least one evaluator call. True draws the samples of every
        evaluated pair first, in pair order, evaluates them in batches of the domain's
        ``maximum_evaluation_batch_size`` rows that span pairs, splits the rows by pair,
        and then labels each pair by itself. The evaluator calls drop to
        ``ceil(evaluated pairs * samples per pair / batch size)``, which helps an evaluator
        with a notable fixed cost per call. The option requires a row-independent
        evaluator: the deficits of a row must not depend on the other rows of its batch.
        With a sampler that only draws from the generator, the samples and the markers stay
        the same for both marker criteria. Tradeoffs: the samples of all evaluated pairs are
        in memory at once. The pairs complete together after the last batch, so progress
        reports them then. Threads over pairs are not offered: Python
        threads share the interpreter lock, and an evaluator without
        ``clone_configuration`` would be shared between threads. A computation choice, not
        an input: a change of this option leaves every retained result current. A model
        result records the option in ``evaluation_options``, and
        ``reuse_unchanged_projections`` copies only the pairs of a run with the same value.
    maximum_evaluation_batch_size : int, default=10000
        Largest number of rows of one evaluator call of a model projection. A projection
        evaluates its samples in batches of at most this many rows. An explicit
        ``maximum_evaluation_batch_size`` of :meth:`XRaySession.evaluate_projections` or
        :meth:`XRaySession.compute_projections` replaces it for that call. The value is a
        positive integer: a Boolean raises ``TypeError``, a whole-number real such as ``2.0``
        becomes ``2``, and a fractional or nonfinite real or a value below 1 raises
        ``ValueError``. Stored sessions check the value and run no evaluator batch. A work
        setting, not a computation input: the deficits of a row-independent evaluator do not
        depend on the batch size, so a change leaves every retained result current. A model
        result records the effective value in ``evaluation_options``, and
        ``reuse_unchanged_projections`` copies only the pairs of a run with equal evaluation
        options, so after a change the next computation draws every pair again. Tradeoff:
        fewer, larger calls need more memory per call.
    source_workbook : SourceWorkbook | None, default=None
        Path, size, modification time, and SHA-256 digest of the workbook file that
        :func:`~designoptpy.sso.xray.parse_xray_workbook` read into this domain. ``None``
        for a domain that no workbook created. Provenance, not a computation input: it never
        makes a result stale, a later edit of the records keeps it, and reading another
        workbook into the domain replaces it.
    sampling_method : Sampler | None
        Projection sampler, called as ``sampling_method(box, count, rng, **options)`` as
        in :func:`designoptpy.sso.plotting.evaluate_selective_projection`. ``None`` samples
        uniformly.
    sampling_options : Mapping[str, object]
        Keyword arguments of the sampler. The keys are its exact keyword names. Nonempty
        options without ``sampling_method`` raise ``ValueError`` when samples are drawn: the
        uniform default draw takes no keywords. The domain accepts the options before the
        sampler, so a caller can set the two fields in any order; a model projection checks
        them before it draws a sample.
    number_samples_per_plot : int | None
        Samples of each model projection. ``None`` uses 3,000. Stored projections use every
        eligible observation and ignore this configuration value.
    marker_colors_criterion : object | None
        Rule that selects the violated requirement whose color marks a bad projection
        sample. ``"worst"`` selects the largest active deficit. ``"random"`` draws one
        violated active requirement from a marker stream that derives from the sampling
        generator without advancing it, so the samples do not depend on the criterion
        (:func:`designoptpy.sso._projection.marker_generator`). ``None`` computes with
        ``"worst"``, and the application draws every bad sample in one common color.
        The session applies the rule when it evaluates projections, so a later change
        takes effect at the next evaluation.
    plot_options_valid, plot_options_bad, plot_options_physically_infeasible : PlotOptions
        Matplotlib ``Axes.scatter`` keywords of the sample classes, such as ``s``,
        ``facecolors``, ``edgecolors``, ``linewidths``, and ``marker``. ``s`` is the marker
        area in points squared (one point is 1/72 inch), so a marker of diameter ``d`` points
        has ``s = d**2``. Model-rejected samples use ``plot_options_bad``.
    plot_options_intervals, plot_options_box : PlotOptions
        Matplotlib ``Line2D`` keywords of the solution interval and box lines, such as
        ``linewidth``, ``linestyle``, ``color``, and ``markersize``. ``markersize`` is the
        marker diameter in points.
    axis_labels_options, legend_options : PlotOptions
        Matplotlib ``Text`` keywords of the axis labels, such as ``fontsize``, and
        ``Axes.legend`` keywords of the legends.
    draggable_lines_color : object
        Matplotlib color of the draggable bound lines. The default is the blue of a computed
        result (#4477AA).
    draggable_line_options : PlotOptions
        Matplotlib ``Line2D`` keywords of the draggable bound lines. A ``color`` key here
        replaces ``draggable_lines_color``.
    patch_relative_width : float
        Half-width of the selection patch around a bound line, as a fraction of the axis
        span. It is also the hit tolerance of a bound drag.
    patch_alpha : float
        Opacity of the selection patches, in ``[0, 1]``.
    patch_options : PlotOptions
        Additional Matplotlib ``Patch`` keywords of the selection patches, such as
        ``facecolor``, ``edgecolor``, and ``linewidth``.
    resource_limits : XRayResourceLimits
        Background-job deadline and workbook-structure limits. Projection work has one
        fixed admission rule instead: a model projection request admits at most 2,000,000
        total samples. Stored observations bypass that sampling-work cap.
    performance_deficit_options, physical_deficit_options : MeasureDeficitOptions
        Conversion of raw measures into normalized deficits. An ``evaluate`` method owns
        its own conversion and ignores these options.
    physical_lower, physical_upper : scalar or vector
        Inclusive physical measure limits of raw mappings, default ``(-inf, 0]``.
        Configure both together so that both endpoints validate before the interval changes.

    Notes
    -----
    The identity distinguishes separately constructed domains. The revision counts the
    assignments to computation inputs; a background computation records it, so the session
    can discard a result whose domain changed while it ran. ``configuration_snapshot`` holds
    the identity and the input values, which a session compares to decide whether a result is
    current. It holds no revision, because an edit followed by its reverse changes no input.
    A collaborator can declare its own inputs with ``configuration_snapshot``. Undeclared
    state inside a callable stays unverifiable.

    A direct assignment to an option field, such as ``domain.patch_alpha = 0.5``, applies
    the same value checks as ``configure``. A rejected value raises and changes nothing.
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
        """Validate and normalize the initial configuration.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Each assignment below passes through ``__setattr__``, so construction counts as
        revisions of the new domain. Assigning each option its own value runs the option
        check of ``__setattr__``. Construction does not check the total sample count; the
        projection request checks it.
        """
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
        """Validate an option value, store the field, and count computation-input revisions.

        Parameters
        ----------
        name : str
            Field name.
        value : object
            Proposed field value.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            If ``name`` is an option field and ``_validated_option`` rejects ``value``.
            The field then keeps its previous value.

        Notes
        -----
        After construction, every option in ``_VALIDATED_OPTIONS`` passes through
        ``_validated_option``, the check that ``configure`` uses. A direct assignment therefore
        cannot store a value that ``configure`` rejects. During the generated ``__init__``,
        the check waits until every field exists, and ``__post_init__`` then checks every
        option. ``_identity`` is the last field that ``__init__`` assigns, so its presence
        marks a constructed domain.

        A quantity replacement that changes only display metadata (labels, colors, texts)
        keeps the revision, because it does not change any deficit.
        """
        if name in _VALIDATED_OPTIONS and hasattr(self, "_identity"):
            value = self._validated_option(name, value)
            if name == "evaluator" and value is not None and self.sample_data is not None:
                raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
            if name == "sample_data" and value is not None and self.evaluator is not None:
                raise ValueError("Box X-Ray accepts a model or stored sample_data, not both")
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

        ``data`` supplies direct numeric matrices. Missing names become ``x1``, ``x2``,
        and ``q1``, ``q2``. Scalar or per-quantity lower and upper limits default to no
        requirement. ``quantity_colors`` supplies one RGB triple per quantity. Without it,
        the quantities cycle through the red of bad designs, purple, and darker shades of both.
        ``design_space`` and ``solution_box`` accept finite ``Box`` values or two-row
        bound matrices. Further keywords set ordinary domain options.

        The method returns a validated ``XRayDomain`` with no model. The default design space
        extends each observed range by 2 percent at each end. A constant column gets the half-width
        ``max(abs(value), 1) / 2``, because a design space needs a nonzero width. Each end is
        scaled before the subtraction and the bounds stay finite, so a range wider than the
        largest float does not overflow. The default solution box equals that space. These
        bounds make endpoint markers visible; they do not establish behavior between
        observed designs.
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
        """Return the identifier of this domain; a snapshot keeps it, a new domain differs.

        No call-time inputs.

        Returns
        -------
        str
            Domain identifier. A computation snapshot retains this identifier; a newly
            constructed domain receives its own identifier.
        """
        return self._identity

    @property
    def revision(self) -> int:
        """Return the number of accepted assignments to computation inputs.

        No call-time inputs.

        Returns
        -------
        int
            Nonnegative revision count incremented by accepted assignments to computation
            inputs. A background result records it, so a result whose domain changed during
            its computation can be discarded. Result freshness compares input values instead;
            see ``configuration_snapshot``.
        """
        return self._revision

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the computation inputs for result freshness checks.

        No call-time inputs.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            ``(inputs, complete)``. ``inputs`` holds the identity, the record values, the
            collaborators, and the computation options. ``complete`` is True for
            this exact class; a subclass must declare its added inputs to claim completeness.

        Notes
        -----
        :func:`designoptpy.core.configuration.capture_configuration` copies this
        declaration. Display settings are excluded, so a color edit keeps results current.
        Nested collaborator declarations detect coefficient edits that bypass the domain.
        Every assignment that increments the revision also changes a value of this
        declaration, so the revision itself is not part of it: an edit and its reverse leave
        a result current.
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
        """Return a copy with the same identity and revision for isolated computation.

        No call-time inputs.

        A projection or optimization computes on the copy, for example in a GUI worker thread,
        so later edits of this domain do not change a running computation. The shared identity
        and revision let the caller check whether the result still describes the current
        domain (freshness).

        Returns
        -------
        XRayDomain
            Copy of this domain with the same ``identity`` and ``revision``.

        Notes
        -----
        Records and option values are copied through construction. An evaluator or sampler
        with ``clone_configuration`` is cloned; other collaborators stay shared, so their
        hidden state cannot be certified read-only.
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

        No call-time inputs.

        Returns
        -------
        Box
            Outer finite bounds, one coordinate per variable in declaration order.
            The property raises RuntimeError if the domain has no variables.
        """
        self._require_variables()
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        """Return the current solution box in variable order.

        No call-time inputs.

        Returns
        -------
        Box
            Current finite solution bounds in variable order, contained in the design
            space. The property raises RuntimeError if the domain has no variables.
        """
        self._require_variables()
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    def _active_mask(self) -> np.ndarray:
        """Return the activation of each quantity of interest as a Boolean vector.

        No call-time inputs.

        Returns
        -------
        numpy.ndarray of bool, shape (n_quantities,)
            True for a quantity that takes part in the requirement classification, in
            evaluator column order.
        """
        return np.asarray([item.active for item in self.quantities_of_interest], dtype=bool)

    def configure(
        self,
        options: Mapping[str, object] | None = None,
        /,
        **kwargs: object,
    ) -> None:
        """Validate and store options given by their field names.

        Parameters
        ----------
        options : Mapping[str, object] | None
            Option values keyed by option field names, such as ``number_samples_per_plot``.
        **kwargs : object
            Further option values. They replace entries of ``options`` with the same field.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If a name is not a settable option field, or a value is out of its range.
        TypeError
            If a value has the wrong type.

        Notes
        -----
        Every value and the physical interval are validated before the first assignment, so
        a rejected call changes nothing. The total sample count is not checked here: the
        projection request checks it, so that the samples and the pairs can change in any
        order. Names are exact field names; another spelling, such as
        ``NumberOfSamplesPerPlot``, raises ``ValueError``. Plotting option keys are exact
        Matplotlib keyword names and reach Matplotlib unchanged.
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
        # Clear a source before its replacement is assigned. Every value is already valid.
        for name in ("evaluator", "sample_data"):
            if name in proposed and proposed[name] is None:
                setattr(self, name, None)
        for name, value in proposed.items():
            setattr(self, name, value)

    def set_design_variables(
        self,
        variables: Sequence[DesignVariable | Mapping[str, object]],
    ) -> None:
        """Replace all design variables and keep the projection pairs valid.

        Parameters
        ----------
        variables : Sequence[DesignVariable | Mapping[str, object]]
            Variables in model column order. A mapping accepts field or workbook names.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Pairs follow their variable names through reordering. If their variables disappear,
        every two-variable combination is selected. The records and pairs validate before
        storage. The projection request checks the total-sample rule.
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
        """Replace all quantities of interest after validating their records.

        Parameters
        ----------
        quantities : Sequence[QuantityOfInterest | Mapping[str, object]]
            Quantities in evaluator output column order.

        Returns
        -------
        None
            No return value.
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

        Returns
        -------
        None
            No return value.
        """
        self.parameters = _records(
            parameters, DesignParameter, _parameter_from_mapping, "design-parameter"
        )

    def set_plot_desired_pairs(self, pairs: object | None = None) -> None:
        """Replace the projection pairs, given by zero-based indices or variable names.

        Parameters
        ----------
        pairs : object | None
            Ordered pairs. ``None`` or an empty sequence selects every two-variable
            combination.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A pair needs two distinct valid variables. A repeated ordered pair is rejected.
        A reversed pair is a different plot, because it swaps the axes. The projection
        request checks the total-sample rule.
        """
        self.desired_pairs = _normalize_pairs(pairs, self.variables)

    def set_solution_box(self, box: Box | ArrayLike) -> None:
        """Replace all solution-box bounds with a box inside the design space.

        Parameters
        ----------
        box : Box | array_like
            A ``Box`` or a two-row array with the lower bounds first.

        Returns
        -------
        None
            No return value.
        """
        self.variables = self._solution_variables(box)

    def with_solution_box(self, box: Box | ArrayLike) -> XRayDomain:
        """Return a new domain with the requested solution box; this domain is unchanged.

        The new domain has its own identity.

        Parameters
        ----------
        box : Box | array_like
            A ``Box`` or a two-row array with the lower bounds first. Its dimension equals the
            number of variables, and its bounds lie inside the design space.

        Returns
        -------
        XRayDomain
            New domain whose variables carry the requested solution-box bounds.

        Raises
        ------
        ValueError
            If the box dimension differs from the domain or a bound lies outside the design
            space.
        """
        output = replace(self)
        output.set_solution_box(box)
        return output

    def _solution_variables(self, box: Box | ArrayLike) -> tuple[DesignVariable, ...]:
        """Return the variable records of a proposed solution box.

        The method rejects a dimension mismatch or a bound outside the design space. The
        caller stores the complete tuple, so a rejection changes nothing.

        Parameters
        ----------
        box : Box | array_like
            A ``Box`` or a two-row array with finite ordered bounds, lower bounds first.

        Returns
        -------
        tuple[DesignVariable, ...]
            Variable records in domain order with ``box_lower`` and ``box_upper`` replaced.

        Raises
        ------
        ValueError
            If the box dimension differs from the domain or a bound lies outside the design
            space.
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
        """Return the optimizer evaluator: declared limits with inactive quantities disabled.

        No call-time inputs.

        Returns
        -------
        Evaluator
            A ``QoiMaskEvaluator`` around :meth:`limit_evaluator`. Its normalized performance
            deficits are negative infinity in the columns of inactive quantities.

        Notes
        -----
        The box optimizer sees only deficits, so it needs the disabled columns inside the
        evaluator. Negative infinity is the neutral deficit: an inactive quantity can never
        reject a sample. Positive infinity stays, so an inactive quantity never hides a model
        rejection, and the physical deficits are unchanged, so it never hides a physical
        violation. Projections use :meth:`limit_evaluator` instead and apply the activation
        only to their labels, so their records keep the raw margins.
        """
        from ._projection import QoiMaskEvaluator

        return QoiMaskEvaluator(cast(Any, self.limit_evaluator()), self._active_mask())

    def limit_evaluator(self) -> Evaluator:
        """Return the evaluator that applies the declared limits of every quantity.

        No call-time inputs.

        Returns
        -------
        Evaluator
            The configured evaluator unchanged when it has an ``evaluate`` method. Otherwise a
            ``MappingEvaluator`` that converts raw measures with the declared limits of every
            quantity, active or not, and with the physical limits.

        Raises
        ------
        RuntimeError
            If no evaluator is configured.

        Notes
        -----
        A raw measure is an original model output; a deficit expresses its violation of a
        limit. An ``evaluate`` method already returns deficits, so its owner keeps the
        conversion. A ``response`` method or a plain function returns raw measures, which
        ``MappingEvaluator`` converts. A function receives the parameter vector as a second
        argument when parameters exist. Activation is a labeling decision, not a model
        result, so this evaluator ignores it: the deficit of an inactive quantity keeps its
        finite margin.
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

        A projection request calls this method before it draws the first sample. A caller
        can also call it to check a planned request without evaluating it.

        Parameters
        ----------
        number_samples : int | None
            Samples per model projection. ``None`` uses ``number_samples_per_plot`` and
            then 3,000. Stored-data sessions require ``None`` and select every eligible row.
        pairs : Sequence[tuple[int, int]] | None, default=None
            Ordered pairs of the request, validated as ``desired_pairs`` are. ``None`` uses
            ``desired_pairs``. A request can show other pairs, such as every ordered pair of
            a matrix view, without changing the configuration.

        Returns
        -------
        XRayWorkPlan
            Stored pairs, sample and evaluator rows, and panels.

        Raises
        ------
        TypeError
            If ``number_samples`` is neither an integer nor a real scalar.
        ValueError
            If ``number_samples`` is not a positive whole number, or the pairs times the
            samples per pair exceed 2,000,000 (see :meth:`XRayWorkPlan.validate`).

        Notes
        -----
        The rows are the pair count times the samples per pair. This total is the one
        admission rule. The counts of variables, quantities, and pairs have no separate
        limit. The rule belongs to the request, not to the configuration, so a
        configuration above it stays editable: for example, raise the samples first and
        select fewer pairs next. Python integers avoid overflow. With
        ``reuse_transposed_pair_samples``, a pair whose transpose comes earlier reuses those
        samples, so it adds sample rows but no evaluator rows; ``reused_pair_count`` counts
        these pairs.

        Stored projections count the rows inside the design space whose nondisplayed
        coordinates lie in the solution box. Panel counts can differ or equal zero.
        Their evaluator-row count is zero because stored responses need no model call.
        Stored rows bypass the sampling-work cap and remain limited by available memory.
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
        """Return one option value after its type, range, and sample-count checks.

        Parameters
        ----------
        name : str
            Option field name.
        value : object
            Proposed option value.

        Returns
        -------
        object
            The normalized value. Mapping options become read-only copies with unchanged keys
            and values. Names without a rule return their value unchanged.

        Raises
        ------
        TypeError, ValueError
            If the value has the wrong type or lies outside its documented range.

        Notes
        -----
        The check is idempotent: a value that it returned passes it again unchanged. A
        constructed domain therefore checks every option assignment, including the
        assignments that ``configure`` makes after its own check.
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
            # A workbook cell can hold surrounding white space, as in DesignOptRs. The trimmed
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
        """Raise RuntimeError for a domain without design variables.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self.variables:
            raise RuntimeError("Box X-Ray domain does not define design variables")

    def _copy_from(self, other: XRayDomain) -> None:
        """Assign every constructor field of a validated domain to this domain.

        The workbook reader validates ``other`` first. Ordinary assignments keep this
        identity and count the changed inputs as revisions.

        Parameters
        ----------
        other : XRayDomain
            Validated domain whose constructor fields are copied.

        Returns
        -------
        None
            No return value.
        """
        object.__setattr__(self, "evaluator", None)
        object.__setattr__(self, "sample_data", None)
        for item in fields(self):
            if item.init:
                setattr(self, item.name, getattr(other, item.name))


def _requirement_key(
    quantities: Sequence[QuantityOfInterest],
) -> tuple[tuple[str, float, float, bool], ...]:
    """Return the quantity values that change deficits: name, limits, and activation.

    Parameters
    ----------
    quantities : Sequence[QuantityOfInterest]
        Ordered quantity definitions whose limits determine deficits.

    Returns
    -------
    tuple of tuple[str, float, float, bool]
        Name, lower limit, upper limit, and activation of each quantity, in input
        order. Display labels and colors do not affect this requirement key.
    """
    return tuple((item.name, item.lower, item.upper, item.active) for item in quantities)


def _validate_physical_limits(lower: object, upper: object) -> None:
    """Require broadcast-compatible physical limits with no lower limit above its upper limit.

    Equal limits define an inclusive interval of zero width.

    Parameters
    ----------
    lower, upper : object
        Scalar or per-quantity physical limits; infinities mean unbounded sides.

    Returns
    -------
    None
        No return value.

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

    Existing records are kept; a mapping becomes a validated record. A repeated name
    raises ``ValueError``; ``kind`` names the record type in that message.

    Parameters
    ----------
    values : Sequence[R | Mapping[str, object]]
        Records or field mappings.
    record_type : type[R]
        Record class.
    from_mapping : Callable[[Mapping[str, object]], R]
        Builder of one record from a mapping.
    kind : str
        Record kind used in the error message.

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

    The function accepts index pairs, name pairs, or mappings with a ``DesignVariableName``
    pair. ``None`` or an empty input selects every two-variable combination. A pair needs two
    distinct in-range variables; a repeated ordered pair is rejected.

    Parameters
    ----------
    raw_pairs : object | None
        Sequence or array of pairs, or ``None``.
    variables : tuple[DesignVariable, ...]
        Domain variables that names and indices refer to.

    Returns
    -------
    tuple[tuple[int, int], ...]
        Zero-based index pairs. The default is every pair ``(i, j)`` with ``i < j`` in
        increasing order.

    Raises
    ------
    TypeError
        If the input or an entry has an unsupported type.
    ValueError
        If a pair does not hold exactly two entries, names an unknown variable, uses an
        out-of-range or repeated index, or repeats an ordered pair.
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

    The function returns ``default`` when no name matches.

    Parameters
    ----------
    mapping : Mapping[str, object]
        Record fields with text keys.
    *names : str
        Candidate names in precedence order. Match after case folding and removal
        of characters other than lowercase ASCII letters and digits.
    default : object, default=""
        Value returned when no normalized candidate name matches.

    Returns
    -------
    object
        Value of the first matching requested name, or default. If source keys
        normalize equally, the last source entry wins.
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
        Fields such as ``lower`` or ``DesignSpaceLowerBound``; names are compared without
        case or punctuation.

    Returns
    -------
    DesignVariable
        Validated variable with finite design-space and solution-box bounds.

    Raises
    ------
    ValueError
        If a bound is missing, not finite, or not real, or the record rejects the bounds.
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

    Omitted limits are unbounded, an omitted flag is active, and the omitted color and text
    take the record defaults. The active flag must be Boolean.

    Parameters
    ----------
    value : Mapping[str, object]
        Fields such as ``lower`` or ``LowerLimit``; names are compared without case or
        punctuation.

    Returns
    -------
    QuantityOfInterest
        Validated quantity. A limit can be infinite but not NaN.

    Raises
    ------
    TypeError
        If the active flag is not Boolean.
    ValueError
        If a limit is NaN or not real, or the record rejects a field.
    """
    color = np.asarray(
        _mapping_value(value, "violation_color", "ColorWhenViolated", default=(1, 0, 0)),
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
        Fields such as ``value`` and ``VariableName``; names are compared without case or
        punctuation.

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

    Parameters
    ----------
    value : ArrayLike
        Two-row bound array.

    Returns
    -------
    Box
        Box with finite ordered bounds.

    Raises
    ------
    ValueError
        If the array is not two-row or ``Box`` rejects the bounds.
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

    Parameters
    ----------
    samples : FloatArray, shape (n_rows, n_variables)
        Finite stored design rows in variable order.
    design_space, solution_box : Box
        Outer bounds and solution-box bounds in variable order. The solution box lies inside
        the design space, as :class:`XRayDomain` requires.
    pairs : Sequence[tuple[int, int]]
        Ordered pairs of two distinct zero-based variables.

    Returns
    -------
    tuple[BoolArray, ...]
        One read-only Boolean vector of length ``n_rows`` per pair, in pair order. True marks
        a row of the panel. When every panel has the same rows, all pairs share one vector.

    Notes
    -----
    A row belongs to the panel of pair ``(i, j)`` when it lies inside the design space and every
    coordinate other than ``i`` and ``j`` lies inside the solution box. This is the bound rule
    of a sampled panel, which samples ``i`` and ``j`` over the design space and the others in
    the solution box. A coordinate inside the box also lies inside the space, because the box
    lies inside the space.

    One pass marks, for each row, the coordinates outside the solution box and counts them.
    A row belongs to panel ``(i, j)`` exactly when its only outside coordinates are among ``i``
    and ``j``: when its count equals the number of its outside flags at ``i`` and ``j``. The test
    of one pair is then one comparison per row, instead of a test of every other coordinate.
    A row with three or more outside coordinates belongs to no panel. A row inside the box
    belongs to every panel, so without rows that have one or two outside coordinates every pair
    shares the vector of the rows inside the box. A caller can then select their evidence once.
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
        True for a pair ``(b, a)`` after a pair ``(a, b)``. Such a pair can reuse the
        samples of its transpose with the axes swapped.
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
        Option value, for example from a workbook cell. Text is ``true`` or ``false`` in any
        ASCII letter case, with optional surrounding white space.
    name : str
        Option name used in the error message.

    Returns
    -------
    bool
        The Boolean value.

    Raises
    ------
    ValueError
        If the value is not a recognized Boolean. Other words, such as ``yes`` or ``on``, are
        not Booleans. Text that matches only under Unicode case folding is not a Boolean,
        as in DesignOptRs.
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
    (U+017F) to ``s``. DesignOptRs compares ASCII letter case only. The ASCII test keeps one
    text from naming a keyword in one reader and failing in the other.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text.lower() if text.isascii() else None


def _positive_integer(value: object, name: str) -> int:
    """Return a positive integer from an integer or an integer-valued real scalar.

    The spreadsheet literal parser reads every workbook number as a float, so ``5000.0`` is a
    valid count here. A whole-number real becomes the equal ``int``; every other value goes
    to :func:`designoptpy.core.validation.validate_integer` with a minimum of one.

    Parameters
    ----------
    value : object
        Candidate count: a Python or NumPy integer, or a real scalar with a whole-number value.
    name : str
        Option name used in the error messages.

    Returns
    -------
    int
        Positive count, at least one.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or is neither an integer nor a real scalar.
    ValueError
        If ``value`` is a fractional or nonfinite real, or a count below one.

    Notes
    -----
    The float test comes first so a fractional count such as ``2.5`` is a wrong value of an
    accepted kind, not a wrong type. The core rule then decides every integer.
    """
    if not isinstance(value, (bool, int, np.integer)) and isinstance(value, Real):
        number = float(value)
        if not number.is_integer():
            raise ValueError(f"{name} must be a positive integer; received {number}")
        value = int(number)
    return validate_integer(value, name, minimum=1)


def _finite_float(value: object, name: str) -> float:
    """Return a finite real scalar as a float; Booleans, NaN, and infinity are rejected.

    Parameters
    ----------
    value : object
        Real scalar candidate.
    name : str
        Field name used in the error message.

    Returns
    -------
    float
        The finite value.

    Raises
    ------
    ValueError
        If ``value`` is not a finite real scalar.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _real_float(value: object, name: str) -> float:
    """Return a real scalar as a float; infinity is accepted as an unbounded limit, NaN is not.

    Parameters
    ----------
    value : object
        Real scalar candidate.
    name : str
        Field name used in the error message.

    Returns
    -------
    float
        The value in ``[-inf, inf]``.

    Raises
    ------
    ValueError
        If ``value`` is a Boolean, not real, or NaN.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or np.isnan(float(value)):
        raise ValueError(f"{name} must be a non-NaN real scalar")
    return float(value)


def _text(value: object) -> str:
    """Return ``str(value)``, or empty text for None; the text is not trimmed.

    Parameters
    ----------
    value : object
        Cell or record value. None represents absent text.

    Returns
    -------
    str
        Untrimmed string representation, or the empty string for None.
    """
    return "" if value is None else str(value)


def _optional_text(value: object) -> str | None:
    """Return the text, or None for empty text so that a record applies its default label.

    Parameters
    ----------
    value : object
        Optional cell or record text value.

    Returns
    -------
    str or None
        Untrimmed text, or None when conversion produces an empty string. Whitespace
        remains text, so only absent or empty values request the record's default label.
    """
    text = _text(value)
    return text if text else None


def _name_value_mapping(value: object, name: str) -> Mapping[str, object]:
    """Return options as a read-only mapping copy with text keys.

    The function accepts a mapping, a sequence of two-element name-value rows, an
    alternating name-value sequence, or a sequence with one alternating name-value row. A
    workbook cell ``{'color','red';'linewidth',2}`` gives the row form, and
    ``{'color','red','linewidth',2}`` gives the one-row form. A later duplicate name replaces
    an earlier one. Keys and values are not changed.

    Parameters
    ----------
    value : object
        Options in one of the accepted forms.
    name : str
        Option name used in the error message.

    Returns
    -------
    Mapping[str, object]
        Read-only snapshot of the options with text keys.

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
