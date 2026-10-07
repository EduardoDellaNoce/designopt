"""Validate Box X-Ray configuration and estimate projection work.

Define changeable domain configuration, validated records, option conversion, and
workload checks.

Notes
-----
Domain methods prepare complete replacement records before storing accepted updates.
Work plans check resource limits before allocation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import combinations
from numbers import Real
from typing import Any, Literal, cast

import numpy as np

from designopt.core import CallableMapping
from designopt.core.arrays import as_float_array, snapshot_value
from designopt.core.configuration import clone_configuration

from ._xray_types import (
    DesignParameter,
    DesignVariable,
    Evaluator,
    PlotOptions,
    QuantityOfInterest,
    Sampler,
    XRayResourceLimits,
    XRayWorkPlan,
    _validated_evaluator,
)
from .evaluation import MappingEvaluator, MeasureDeficitOptions
from .models import Box, BoxSsoOptions, FloatArray

_OPTION_ALIASES = {
    "systemevaluation": "evaluator",
    "monitor": "monitor",
    "optimizationoptions": "optimization_options",
    "maximumnumberofplotsperrow": "maximum_number_of_plots_per_row",
    "samplingmethod": "sampling_method",
    "samplingoptions": "sampling_options",
    "numberofsamplesperplot": "number_samples_per_plot",
    "markercolorscriterion": "marker_colors_criterion",
    "plotoptionsgood": "plot_options_good",
    "plotoptionsbad": "plot_options_bad",
    "plotoptionsphysicallyinfeasible": "plot_options_physically_infeasible",
    "plotoptionsintervals": "plot_options_intervals",
    "plotoptionsbox": "plot_options_box",
    "axislabelsoptions": "axis_labels_options",
    "legendoptions": "legend_options",
    "draggablelinescolor": "draggable_lines_color",
    "draggablelineoptions": "draggable_line_options",
    "patchrelativewidth": "patch_relative_width",
    "patchalpha": "patch_alpha",
    "patchoptions": "patch_options",
    "performancedeficitoptions": "performance_deficit_options",
    "physicaldeficitoptions": "physical_deficit_options",
    "physicallower": "physical_lower",
    "physicalupper": "physical_upper",
}


def _option_name(name: str) -> str:
    """Return the accepted Python field name for a public option.

    Accept Python field names or recognized workbook option names. Reject unknown or
    non-settable names.

    Notes
    -----
    For aliases, remove punctuation and compare lowercase letters and digits. The alias
    table maps the result to a field name.
    """
    if name in _OPTION_ALIASES.values():
        return name
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    try:
        return _OPTION_ALIASES[normalized]
    except KeyError as error:
        raise ValueError(f"unknown or non-settable Box X-Ray option {name!r}") from error


@dataclass(slots=True)
class XRayDomain:
    """Store validated Box X-Ray model inputs and display settings.

    Update configuration through methods that validate proposed records before storing
    them. Keep record order aligned with design and evaluator columns.
    Mapping[str, object] means options stored by string key, as in a dictionary.
    Zero-based indices start at 0; the workbook's monitor number starts at 1.

    Attributes
    ----------
    evaluator : Evaluator | None
        Evaluator or function or object that can be called that maps one design per row to deficits
        or measures.
    variables : tuple[DesignVariable, ...]
        Design variables in their configured model column order.
    quantities_of_interest : tuple[QuantityOfInterest, ...]
        Performance quantities in evaluator-output column order.
    parameters : tuple[DesignParameter, ...]
        Constant named parameters passed to function-style evaluators.
    desired_pairs : tuple[tuple[int, int], ...]
        Zero-based design-variable pairs selected for projection plots.
    monitor : int
        One-based monitor identifier.
    optimization_options : BoxSsoOptions | Mapping[str, object] | None
        Typed or mapping options for box solution space optimization.
    maximum_number_of_plots_per_row : int
        Maximum subplot columns used by the X-Ray figure layout.
    sampling_method : Sampler | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object]
        Keyword arguments forwarded only to the projection sampler.
    number_samples_per_plot : int | None
        Projection sample count per plot; ``None`` uses 3,000 unless overridden.
    marker_colors_criterion : object | None
        Which criterion selects the quantity of interest that drives sample
        marker coloring: ``"random"``, ``"worst"``, or ``None`` to disable
        criterion-based coloring.
    plot_options_good : PlotOptions
        Matplotlib options for acceptable projection samples.
    plot_options_bad : PlotOptions
        Matplotlib options for unacceptable projection samples.
    plot_options_physically_infeasible : PlotOptions
        Matplotlib options for physically infeasible samples.
    plot_options_intervals : PlotOptions
        Matplotlib options for desired and solution intervals.
    plot_options_box : PlotOptions
        Matplotlib options for solution box outlines.
    axis_labels_options : PlotOptions
        Matplotlib keyword options applied to axis labels.
    legend_options : PlotOptions
        Matplotlib keyword options applied to legends.
    draggable_lines_color : object
        Matplotlib-compatible display color.
    draggable_line_options : PlotOptions
        Matplotlib options for interactive bound lines.
    patch_relative_width : float
        Patch width as a fraction of the plotted axis span.
    patch_alpha : float
        Opacity of interval/background patches in ``[0, 1]``.
    patch_options : PlotOptions
        Additional Matplotlib keyword options for patches.
    resource_limits : XRayResourceLimits
        Required input and projection work limits. Use an explicit alternative
        policy only for a reviewed trusted workload.
    performance_deficit_options, physical_deficit_options : MeasureDeficitOptions
        Independent conversion controls for raw mapping measures. Their
        defaults preserve automatic normalization and unit weights. Evaluators
        that already return deficits own their conversion and ignore these
        domain raw-measure controls.
    physical_lower, physical_upper : scalar or vector
        Inclusive physical measure limits for raw mappings; defaults are
        ``(-inf, 0]``. Configure both limits together so both endpoints validate before the interval
        changes.
        Quantity of interest limits remain editable requirements owned by the domain.

    Notes
    -----
    A domain identity distinguishes separate model configurations. A revision counter
    tracks changes to computation inputs.
    Together, they link retained results to the inputs that produced them. Configured function
    objects can contain changeable state outside revision tracking. Optional explicit
    configuration declarations identify model inputs for result freshness checks.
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
    plot_options_good: PlotOptions = field(default_factory=dict)
    plot_options_bad: PlotOptions = field(default_factory=dict)
    plot_options_physically_infeasible: PlotOptions = field(default_factory=dict)
    plot_options_intervals: PlotOptions = field(default_factory=dict)
    plot_options_box: PlotOptions = field(default_factory=dict)
    axis_labels_options: PlotOptions = field(default_factory=dict)
    legend_options: PlotOptions = field(default_factory=dict)
    draggable_lines_color: object = "b"
    draggable_line_options: PlotOptions = field(default_factory=dict)
    patch_relative_width: float = 0.01
    patch_alpha: float = 0.01
    patch_options: PlotOptions = field(default_factory=dict)
    resource_limits: XRayResourceLimits = field(default_factory=XRayResourceLimits)
    performance_deficit_options: MeasureDeficitOptions = field(
        default_factory=MeasureDeficitOptions
    )
    physical_deficit_options: MeasureDeficitOptions = field(default_factory=MeasureDeficitOptions)
    physical_lower: object = -np.inf
    physical_upper: object = 0.0

    _revision: int = field(default=0, init=False, repr=False)
    _identity: str = field(default_factory=lambda: uuid.uuid4().hex, init=False, repr=False)

    @property
    def identity(self) -> str:
        """Return the stable identifier of this domain.

        Snapshots preserve this identifier; independently constructed domains receive
        different identifiers.

        Notes
        -----
        A generated identifier distinguishes domains even when their visible configuration
        values match. Results also record the revision.
        """
        return self._identity

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare computation inputs independently of runtime counters and display state.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            Bounds, requirements, parameters, collaborators, and computation options.
            Subclasses must declare their additional inputs to claim completeness.

        Notes
        -----
        Domain identity and revision detect domain replacements and tracked edits.
        Nested collaborator declarations also identify coefficient changes without a
        domain-field assignment. Unknown callable state remains unverifiable.
        """
        return {
            "identity": self.identity,
            "revision": self.revision,
            "variables": tuple(
                (item.name, item.lower, item.upper, item.box_lower, item.box_upper)
                for item in self.variables
            ),
            "quantities": tuple(
                (item.name, item.lower, item.upper, item.active)
                for item in self.quantities_of_interest
            ),
            "parameters": tuple((item.name, item.value) for item in self.parameters),
            "desired_pairs": self.desired_pairs,
            "evaluator": self.evaluator,
            "sampling_method": self.sampling_method,
            "sampling_options": self.sampling_options,
            "number_samples_per_plot": self.number_samples_per_plot,
            "optimization_options": self.optimization_options,
            "performance_deficit_options": self.performance_deficit_options,
            "physical_deficit_options": self.physical_deficit_options,
            "physical_lower": self.physical_lower,
            "physical_upper": self.physical_upper,
        }, type(self) is XRayDomain

    def snapshot(self) -> XRayDomain:
        """Copy the configuration and preserve its result identity.

        Return a validated copy with the same identity and revision. Clone explicitly
        configured evaluator and sampler objects through their clone_configuration methods.

        Supported nested option values are copied recursively, a deep copy of that supported data.
        Unknown evaluator and sampler objects remain shared references.

        Notes
        -----
        Value records and option values are copied through construction. Hidden configured function
        state cannot be certified read-only; session records state this limitation.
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
    def revision(self) -> int:
        """Return the computation input revision counter.

        Tracked field assignments increase the counter. Quantity display changes alone do not
        increase it.

        Notes
        -----
        Retained results compare this counter and the domain identity to detect later input
        changes. Hidden configured function changes remain outside that comparison.
        """
        return self._revision

    def __setattr__(self, name: str, value: object) -> None:
        """Store a field replacement and track relevant input changes.

        Normalize selected option values before storing them. Increment the revision for
        assignments that affect computation inputs.

        Notes
        -----
        Quantity replacements compare names, limits, and active flags. Display metadata does
        not change their input revision. Configured function objects remain shared.
        """
        semantic_change = True
        if name == "quantities_of_interest" and hasattr(self, name):
            previous = self.quantities_of_interest
            semantic_change = tuple(
                (item.name, item.lower, item.upper, item.active) for item in previous
            ) != tuple(
                (item.name, item.lower, item.upper, item.active)
                for item in cast(tuple[QuantityOfInterest, ...], value)
            )
        if name in {"sampling_options", "optimization_options"}:
            if name != "optimization_options" or (
                value is not None and not isinstance(value, BoxSsoOptions)
            ):
                value = self._validated_option(name, value)
        elif name in {
            "physical_lower",
            "physical_upper",
            "performance_deficit_options",
            "physical_deficit_options",
        }:
            value = self._validated_option(name, value)
        object.__setattr__(self, name, value)
        if (
            name
            in {
                "evaluator",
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
            }
            and hasattr(self, "_revision")
            and semantic_change
        ):
            object.__setattr__(self, "_revision", self._revision + 1)

    def __post_init__(self) -> None:
        """Validate and normalize the initial domain configuration.

        Check the evaluator, records, projection pairs, options, physical intervals, and
        resource plan. Reject invalid construction.

        Notes
        -----
        Record conversion fixes order and types. Copied option values prevent later caller
        edits from changing accepted numeric configuration.
        """
        if not isinstance(self.resource_limits, XRayResourceLimits):
            raise TypeError("resource_limits must be XRayResourceLimits")
        self.evaluator = _validated_evaluator(self.evaluator)
        self.variables = _normalize_variables(self.variables)
        self.quantities_of_interest = _normalize_quantities(self.quantities_of_interest)
        self.parameters = _normalize_parameters(self.parameters)
        self.desired_pairs = _normalize_pairs(self.desired_pairs, self.variables)
        for option in (
            "monitor",
            "optimization_options",
            "maximum_number_of_plots_per_row",
            "sampling_method",
            "sampling_options",
            "number_samples_per_plot",
            "marker_colors_criterion",
            "plot_options_good",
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
        ):
            setattr(self, option, self._validated_option(option, getattr(self, option)))
        self._validate_resource_plan()
        self._validate_physical_limits(self.physical_lower, self.physical_upper)

    @property
    def system_evaluation(self) -> Evaluator | None:
        """Return the evaluator through its compatibility property.

        Return the configured evaluator or ``None`` when no evaluator is configured.

        Returns
        -------
        Evaluator | None
            Configured evaluator, or ``None`` when evaluation is disabled.

        Notes
        -----
        This property reads ``evaluator`` directly; it does not build an adapter or change
        model inputs.
        """

        return self.evaluator

    @system_evaluation.setter
    def system_evaluation(self, value: Evaluator | None) -> None:
        """Validate and store the evaluator for this domain.

        Accept a function or object that can be called or an object with
        ``evaluate`` or ``response``. ``None`` removes the
        configured evaluator.

        Parameters
        ----------
        value : Evaluator | None
            Function or object that can be called evaluator or object providing
            ``evaluate`` or ``response``;
            ``None`` leaves the domain without an evaluation function or model.

        Notes
        -----
        Interface validation checks for a function, __call__, evaluate, or response method.
        Assigning the evaluator also
        updates the tracked input revision.
        """
        self.evaluator = _validated_evaluator(value)

    @property
    def design_space(self) -> Box:
        """Return the full design space as a bounds box.

        Reject domains without variables. Preserve the configured variable column order.

        Returns
        -------
        Box
            Design-space box assembled from the configured variable limits.

        Notes
        -----
        Build the lower and upper arrays from each variable record. A new Box represents the
        outer bounds.
        """

        self._require_variables()
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        """Return the current solution box.

        Reject domains without variables. Preserve the configured variable column order.

        Returns
        -------
        Box
            Current solution box assembled from variable solution limits.

        Notes
        -----
        Build the lower and upper arrays from each variable record's solution bounds. The
        records keep this box inside the design space.
        """

        self._require_variables()
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    @property
    def active_qoi_limits(self) -> FloatArray:
        """Return active quantity limits in a 2-by-Q array.

        Q is the number of quantities of interest. Set inactive lower and upper limits to
        negative and positive infinity.

        Returns
        -------
        FloatArray
            Lower and upper limits for active quantities of interest.

        Notes
        -----
        An unbounded interval disables that quantity's limit check without removing its
        evaluator column. The domain records remain unchanged.
        """

        limits = self.get_quantities_of_interest_limits()
        if limits.size:
            active = self.get_quantities_of_interest_active_status()
            limits[0, ~active] = -np.inf
            limits[1, ~active] = np.inf
        return limits

    def configure(
        self,
        options: Mapping[str, object] | None = None,
        /,
        **kwargs: object,
    ) -> None:
        """Apply public options using Python field names or workbook option names.

        Validate the complete proposal before storing it. Keyword arguments override matching
        entries in ``options``.

        Parameters
        ----------
        options : Mapping[str, object] | None
            Base property values keyed by Python field names or public CamelCase
            names. Every value is validated before the domain is changed.
        **kwargs : object
            Call-site property overrides. Names are canonicalized after
            ``options``, so duplicate properties take these values.

        Notes
        -----
        Canonical field names combine aliases into one proposal. Sample count plans and
        physical intervals are checked before assignments begin.
        """

        proposed: dict[str, object] = {}
        for source in (() if options is None else options.items(), kwargs.items()):
            for raw_name, value in source:
                name = _option_name(raw_name)
                proposed[name] = self._validated_option(name, value)
        if "number_samples_per_plot" in proposed:
            configured_count = proposed["number_samples_per_plot"]
            self._validate_resource_plan(
                number_samples=3_000 if configured_count is None else cast(int, configured_count)
            )
        self._validate_physical_limits(
            proposed.get("physical_lower", self.physical_lower),
            proposed.get("physical_upper", self.physical_upper),
        )
        for name, value in proposed.items():
            setattr(self, name, value)

    def set_design_variables(
        self,
        variables: Sequence[DesignVariable | Mapping[str, object]],
    ) -> None:
        """Replace the design variables and validate projection pairs.

        Retain current pairs when they remain valid. Otherwise, select all two-variable
        combinations. Reject proposals that exceed resource limits.

        Parameters
        ----------
        variables : Sequence[DesignVariable | Mapping[str, object]]
            Design variables in their configured model column order.

        Notes
        -----
        Normalize read-only variable records first. Validate the replacement work plan before
        storing either variables or pairs.
        """

        normalized = _normalize_variables(variables)
        try:
            pairs = _normalize_pairs(self.desired_pairs, normalized)
        except ValueError:
            pairs = _normalize_pairs((), normalized)
        self._validate_resource_plan(variables=normalized, pairs=pairs)
        self.variables = normalized
        self.desired_pairs = pairs

    def set_quantities_of_interest(
        self,
        quantities: Sequence[QuantityOfInterest | Mapping[str, object]],
    ) -> None:
        """Replace all declared quantities of interest.

        Validate the records and resulting resource plan before changing the domain. Preserve
        the supplied evaluator column order.

        Parameters
        ----------
        quantities : Sequence[QuantityOfInterest | Mapping[str, object]]
            Quantity definitions to validate and install in display order.

        Notes
        -----
        A tuple of validated records keeps names unique and aligns limits, active flags,
        colors, and metadata.
        """

        normalized = _normalize_quantities(quantities)
        self._validate_resource_plan(quantities=normalized)
        self.quantities_of_interest = normalized

    def set_system_parameters(
        self,
        parameters: Sequence[DesignParameter | Mapping[str, object]],
    ) -> None:
        """Replace all constant design parameters.

        Validate the complete parameter sequence before storing it. Preserve the supplied
        order for function evaluators.

        Parameters
        ----------
        parameters : Sequence[DesignParameter | Mapping[str, object]]
            Constant named parameters passed to function-style evaluators.

        Notes
        -----
        Normalization creates read-only parameter records and rejects duplicate names before
        the replacement becomes visible.
        """

        self.parameters = _normalize_parameters(parameters)

    def set_plot_desired_pairs(self, pairs: object | None = None) -> None:
        """Set projection pairs from indices or variable names.

        Use zero-based numeric indices. Empty input selects all two-variable combinations.

        Parameters
        ----------
        pairs : object | None
            Ordered pairs retained for downstream processing.

        Notes
        -----
        Pair normalization resolves names and requires two distinct valid variables. Reject
        repeated ordered pairs. Reversed pairs remain distinct because they swap plotted axes.
        Check the complete resource plan before storage.
        """

        normalized = _normalize_pairs(pairs, self.variables)
        self._validate_resource_plan(pairs=normalized)
        self.desired_pairs = normalized

    def set_solution_box(self, box: Box | object) -> None:
        """Replace all solution box bounds after validation.

        Require the box dimension to match the variables and its bounds to remain inside the
        design space.

        Parameters
        ----------
        box : Box | object
            Axis-aligned lower/upper design bounds.

        Notes
        -----
        Build all replacement variable records before assigning their tuple. A rejected record
        leaves the accepted tuple unchanged.
        """

        self.variables = self._solution_variables(box)

    def _solution_variables(self, box: Box | object) -> tuple[DesignVariable, ...]:
        """Return validated variable records for a proposed solution box.

        Accept a Box or a two-row bounds array. Reject dimension mismatches or bounds outside
        the design space.

        Parameters
        ----------
        box : Box or object
            Proposed lower and upper bounds in the current design space.

        Returns
        -------
        tuple of DesignVariable
            Validated variable records ready for a domain update after all records validate.

        Notes
        -----
        Each replacement record validates endpoint order. Preparing the complete tuple allows
        the caller to update bounds without partial changes.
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

    def with_solution_box(self, box: Box | object) -> XRayDomain:
        """Return a copied domain with the requested solution box.

        Validate the requested bounds without changing this domain.

        Parameters
        ----------
        box : Box | object
            Axis-aligned lower/upper design bounds.

        Returns
        -------
        XRayDomain
            Copy of the domain with ``box`` installed as its solution box.

        Notes
        -----
        Construct a new domain and apply the same complete-box validation used by
        ``set_solution_box``. The new domain has its own identity.
        """

        output = replace(self)
        output.set_solution_box(box)
        return output

    def update_design_box_lower_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected solution box lower bounds.

        Use a scalar for all selected variables or one value per selected variable. None or
        empty indices select all variables.

        Parameters
        ----------
        values : object
            Replacement lower solution-box bounds, scalar or aligned with ``indices``.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        The shared bound updater validates each replacement record before assigning the
        complete tuple. Bounds must remain finite, ordered, and nested.
        """

        self._update_variable_bound(values, indices, "box_lower")

    def update_design_box_upper_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected solution box upper bounds.

        Use a scalar for all selected variables or one value per selected variable. None or
        empty indices select all variables.

        Parameters
        ----------
        values : object
            Replacement upper solution-box bounds, scalar or aligned with ``indices``.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        The shared bound updater validates each replacement record before assigning the
        complete tuple. Bounds must remain finite, ordered, and nested.
        """

        self._update_variable_bound(values, indices, "box_upper")

    def update_design_space_lower_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected design space lower bounds.

        Use a scalar for all selected variables or one value per selected variable. None or
        empty indices select all variables.

        Parameters
        ----------
        values : object
            Replacement lower design-space bounds, scalar or aligned with ``indices``.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        The shared bound updater validates each replacement record before assigning the
        complete tuple. Bounds must remain finite, ordered, and nested.
        """

        self._update_variable_bound(values, indices, "lower")

    def update_design_space_upper_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected design space upper bounds.

        Use a scalar for all selected variables or one value per selected variable. None or
        empty indices select all variables.

        Parameters
        ----------
        values : object
            Replacement upper design-space bounds, scalar or aligned with ``indices``.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        The shared bound updater validates each replacement record before assigning the
        complete tuple. Bounds must remain finite, ordered, and nested.
        """

        self._update_variable_bound(values, indices, "upper")

    def _update_variable_bound(
        self,
        values: object,
        indices: object | None,
        bound: Literal["lower", "upper", "box_lower", "box_upper"],
    ) -> None:
        """Validate selected variable bounds and store the complete replacement.

        Require finite replacements for the named endpoint. Broadcast a scalar across the
        selected zero-based indices.

        Parameters
        ----------
        values : object
            Scalar or one finite replacement per selected variable.
        indices : object or None
            Zero-based variable indices; None selects every variable.
        bound : {"lower", "upper", "box_lower", "box_upper"}
            The single design-space or solution-box endpoint to update.

        Notes
        -----
        Build a temporary list of validated DesignVariable records. Assign its tuple only
        after every record passes validation.
        """
        selected = _indices(indices, len(self.variables), "design variable")
        updates = _numeric_updates(values, len(selected))
        variables = list(self.variables)
        for index, value in zip(selected, updates, strict=True):
            replacement: dict[str, Any] = {bound: float(value)}
            variables[index] = replace(variables[index], **replacement)
        self.variables = tuple(variables)

    def update_points_per_figure(self, value: object) -> None:
        """Set the requested sample count for every projection.

        Accept a positive integer, None, or empty text. Validate a projection work plan before
        storing the count.

        Parameters
        ----------
        value : object
            Positive integer sample count per pair, or None or empty text for the automatic
            count.

        Notes
        -----
        Option normalization resolves None or empty text to the automatic-count setting.
        Validate the proposed automatic fallback of 3000 samples before storing that setting.
        If the proposed workload exceeds a resource limit, retain the previous count.
        """

        proposed = cast(
            int | None,
            self._validated_option("number_samples_per_plot", value),
        )
        self._validate_resource_plan(number_samples=3_000 if proposed is None else proposed)
        self.number_samples_per_plot = proposed

    def update_quantities_of_interest_lower_limits(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected quantity of interest lower limits.

        Accept a scalar or one value per selected quantity. Reject edits when the evaluator
        already returns normalized deficits.

        Parameters
        ----------
        values : object
            Replacement lower limits, scalar or aligned with the selected quantities.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        Each quantity record checks ordered limits and rejects NaN. Infinite limits are
        allowed. Store the tuple only after all replacements validate.
        """

        if hasattr(self.evaluator, "evaluate"):
            raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
        selected = _indices(indices, len(self.quantities_of_interest), "quantity")
        updates = _numeric_updates(values, len(selected), finite=False)
        quantities = list(self.quantities_of_interest)
        for index, value in zip(selected, updates, strict=True):
            quantities[index] = replace(quantities[index], lower=float(value))
        self.quantities_of_interest = tuple(quantities)

    def update_quantities_of_interest_upper_limits(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected quantity of interest upper limits.

        Accept a scalar or one value per selected quantity. Reject edits when the evaluator
        already returns normalized deficits.

        Parameters
        ----------
        values : object
            Replacement upper limits, scalar or aligned with the selected quantities.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        Each quantity record checks ordered limits and rejects NaN. Infinite limits are
        allowed. Store the tuple only after all replacements validate.
        """

        if hasattr(self.evaluator, "evaluate"):
            raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
        selected = _indices(indices, len(self.quantities_of_interest), "quantity")
        updates = _numeric_updates(values, len(selected), finite=False)
        quantities = list(self.quantities_of_interest)
        for index, value in zip(selected, updates, strict=True):
            quantities[index] = replace(quantities[index], upper=float(value))
        self.quantities_of_interest = tuple(quantities)

    def update_quantities_of_interest_active_status(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Set active flags for selected quantities of interest.

        Accept a Boolean scalar for all selected quantities or one Boolean per selected
        quantity.

        Parameters
        ----------
        values : object
            Boolean active statuses, scalar or aligned with the selected quantities.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        Normalize the flags to the selection length and require Boolean element data type. Replacing
        complete records preserves alignment with evaluator columns.
        """

        selected = _indices(indices, len(self.quantities_of_interest), "quantity")
        statuses = np.asarray(values)
        if statuses.ndim == 0:
            statuses = np.repeat(statuses.reshape(1), len(selected))
        else:
            statuses = statuses.reshape(-1)
        if statuses.size != len(selected) or statuses.dtype.kind != "b":
            raise TypeError("active status must be a bool scalar or one bool per selected QOI")
        quantities = list(self.quantities_of_interest)
        for index, status in zip(selected, statuses, strict=True):
            quantities[index] = replace(quantities[index], active=bool(status))
        self.quantities_of_interest = tuple(quantities)

    def update_quantities_of_interest_color_when_violated(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Set violation colors for selected quantities of interest.

        Require one red-green-blue (RGB) row per selected quantity. A three-element vector is
        allowed for one selected quantity.

        Parameters
        ----------
        values : object
            One red-green-blue row per selected quantity; a three-element vector is allowed
            for one quantity.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        Each quantity record validates three finite components in [0, 1]. Colors change
        display metadata without changing computation requirements.
        """

        selected = _indices(indices, len(self.quantities_of_interest), "quantity")
        colors = np.asarray(values, dtype=float)
        if colors.shape == (3,) and len(selected) == 1:
            colors = colors.reshape(1, 3)
        if colors.shape != (len(selected), 3):
            raise ValueError("colors must contain one RGB row per selected QOI")
        quantities = list(self.quantities_of_interest)
        for index, color in zip(selected, colors, strict=True):
            color_value = cast(
                tuple[float, float, float],
                tuple(float(item) for item in color),
            )
            quantities[index] = replace(
                quantities[index],
                violation_color=color_value,
            )
        self.quantities_of_interest = tuple(quantities)

    def update_design_parameters(
        self,
        values: object | None,
        indices: object | None = None,
    ) -> None:
        """Set selected parameter values or clear all parameters.

        If values is ``None`` or empty, remove every constant parameter. Otherwise, accept a
        scalar or one value per selection.

        Parameters
        ----------
        values : object | None
            Replacement constant parameter values. None or empty input clears all parameters.
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Notes
        -----
        Finite replacements are validated in temporary records. Store the tuple only after
        every parameter validates.
        """

        if values is None or np.asarray(values).size == 0:
            self.parameters = ()
            return
        selected = _indices(indices, len(self.parameters), "parameter")
        updates = _numeric_updates(values, len(selected))
        parameters = list(self.parameters)
        for index, value in zip(selected, updates, strict=True):
            parameters[index] = replace(parameters[index], value=float(value))
        self.parameters = tuple(parameters)

    def get_design_variable_names(self) -> tuple[str, ...]:
        """Return design variable names in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Programmatic variable names in design-variable order.

        Notes
        -----
        Read the ``name`` field from each ``variables`` record. Tuple order stays aligned with
        the model columns.
        """
        return tuple(item.name for item in self.variables)

    def get_design_variable_display_names(self) -> tuple[str, ...]:
        """Return design variable display labels in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Display labels in design-variable order.

        Notes
        -----
        Read the ``display_name`` field from each ``variables`` record. Tuple order stays
        aligned with the model columns.
        """
        return tuple(cast(str, item.display_name) for item in self.variables)

    def get_design_variable_units(self) -> tuple[str, ...]:
        """Return design variable units in configured order.

        Return an empty tuple when no records are configured. Empty unit text means that no
        unit is specified.

        Returns
        -------
        tuple[str, ...]
            Unit labels in design-variable order; empty strings mean unspecified units.

        Notes
        -----
        Read the ``unit`` field from each ``variables`` record. Tuple order stays aligned with
        the model columns.
        """
        return tuple(item.unit for item in self.variables)

    def get_design_box(self, indices: object | None = None) -> FloatArray:
        """Return selected solution box bounds.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        FloatArray
            Solution-box bounds with shape ``(2, n_variables)``.

        Notes
        -----
        Read the current solution box and select its bounds columns. Shared index validation
        rejects repeated or out-of-range indices.
        """
        return _select_columns(self.solution_box.as_array(), indices)

    def get_design_space(self, indices: object | None = None) -> FloatArray:
        """Return selected design space bounds.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        FloatArray
            Outer design-space bounds with shape ``(2, n_variables)``.

        Notes
        -----
        Read the outer design space and select its bounds columns. Shared index validation
        rejects repeated or out-of-range indices.
        """
        return _select_columns(self.design_space.as_array(), indices)

    def get_quantities_of_interest_names(self) -> tuple[str, ...]:
        """Return quantity of interest names in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Quantity names in configured display order.

        Notes
        -----
        Read the ``name`` field from each ``quantities_of_interest`` record. Tuple order stays
        aligned with the model columns.
        """
        return tuple(item.name for item in self.quantities_of_interest)

    def get_quantities_of_interest_display_names(self) -> tuple[str, ...]:
        """Return quantity of interest display labels in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Quantity display labels in configured order.

        Notes
        -----
        Read the ``display_name`` field from each ``quantities_of_interest`` record. Tuple
        order stays aligned with the model columns.
        """
        return tuple(cast(str, item.display_name) for item in self.quantities_of_interest)

    def get_quantities_of_interest_units(self) -> tuple[str, ...]:
        """Return quantity of interest units in configured order.

        Return an empty tuple when no records are configured. Empty unit text means that no
        unit is specified.

        Returns
        -------
        tuple[str, ...]
            Quantity unit labels in configured order; empty strings mean unspecified units.

        Notes
        -----
        Read the ``unit`` field from each ``quantities_of_interest`` record. Tuple order stays
        aligned with the model columns.
        """
        return tuple(item.unit for item in self.quantities_of_interest)

    def get_quantities_of_interest_limits(self, indices: object | None = None) -> FloatArray:
        """Return selected quantity of interest limits.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        FloatArray
            Lower and upper limits with shape ``(2, n_quantities)``.

        Notes
        -----
        Build lower and upper rows from the quantity records, then select columns. Shared
        index validation rejects repeated or out-of-range indices.
        """
        limits = np.asarray(
            [
                [item.lower for item in self.quantities_of_interest],
                [item.upper for item in self.quantities_of_interest],
            ],
            dtype=float,
        ).reshape(2, -1)
        return _select_columns(limits, indices)

    def get_quantities_of_interest_colors_when_violated(
        self,
        indices: object | None = None,
    ) -> FloatArray:
        """Return selected quantity of interest violation colors.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        FloatArray
            Violation colors aligned with configured quantities of interest.

        Notes
        -----
        Build one red-green-blue row per quantity, then select rows. Shared index validation
        rejects repeated or out-of-range indices.
        """
        colors = np.asarray(
            [item.violation_color for item in self.quantities_of_interest],
            dtype=float,
        ).reshape(-1, 3)
        selected = _indices_or_none(indices, len(self.quantities_of_interest), "quantity")
        return colors if selected is None else colors[np.asarray(selected)]

    def get_design_parameters(self, indices: object | None = None) -> FloatArray:
        """Return selected constant parameter values.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        FloatArray
            Current design-parameter values in parameter order.

        Notes
        -----
        Read each parameter value into a floating-point vector, then select entries. Shared
        index validation rejects repeated or out-of-range indices.
        """
        values = np.asarray([item.value for item in self.parameters], dtype=float)
        selected = _indices_or_none(indices, len(self.parameters), "parameter")
        return values if selected is None else values[np.asarray(selected)]

    def get_design_parameters_comment(self, indices: object | None = None) -> tuple[str, ...]:
        """Return selected constant parameter descriptions.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        tuple[str, ...]
            Parameter comments in parameter order.

        Notes
        -----
        Read each description into a tuple, then select entries. Shared index validation
        rejects repeated or out-of-range indices.
        """
        values = tuple(item.description for item in self.parameters)
        return _select_tuple(values, indices, "parameter")

    def get_plot_desired_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return the configured projection pairs.

        Return zero-based variable index pairs in their plotting order.

        Returns
        -------
        tuple[tuple[int, int], ...]
            Zero-based variable-index pairs in plotting order.

        Notes
        -----
        The stored tuple already passed pair validation. Reading it does not regenerate
        combinations or reorder pairs.
        """
        return self.desired_pairs

    def get_quantities_of_interest_violated_text(
        self,
        indices: object | None = None,
    ) -> tuple[str, ...]:
        """Return selected quantity of interest violation labels.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        tuple[str, ...]
            Violation messages aligned with configured quantities of interest.

        Notes
        -----
        Read each violation label into a tuple, then select entries. Shared index validation
        rejects repeated or out-of-range indices.
        """
        values = tuple(item.violation_text for item in self.quantities_of_interest)
        return _select_tuple(values, indices, "quantity")

    def get_quantities_of_interest_active_status(
        self,
        indices: object | None = None,
    ) -> np.ndarray:
        """Return selected quantity of interest active flags.

        Use unique zero-based indices. None or empty indices select all entries. An explicit
        selection preserves its requested order.

        Parameters
        ----------
        indices : object | None
            Unique zero-based indices. None or empty input selects every entry.

        Returns
        -------
        np.ndarray
            Boolean active mask aligned with configured quantities of interest.

        Notes
        -----
        Read each active flag into a Boolean array, then select entries. Shared index
        validation rejects repeated or out-of-range indices.
        """
        values = np.asarray([item.active for item in self.quantities_of_interest], dtype=bool)
        selected = _indices_or_none(indices, len(self.quantities_of_interest), "quantity")
        return values if selected is None else values[np.asarray(selected)]

    def is_design_parameters_empty(self) -> bool:
        """Return whether no constant parameters are configured.

        Return True for an empty parameter tuple and False otherwise.

        Returns
        -------
        bool
            ``True`` when no design parameters are configured.

        Notes
        -----
        The tuple length describes whether a function evaluator receives constant parameter
        values.
        """
        return not self.parameters

    def get_design_parameters_names(self) -> tuple[str, ...]:
        """Return constant parameter names in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Programmatic parameter names in parameter order.

        Notes
        -----
        Read the ``name`` field from each ``parameters`` record. Tuple order stays aligned
        with the model columns.
        """
        return tuple(item.name for item in self.parameters)

    def get_design_parameters_display_names(self) -> tuple[str, ...]:
        """Return constant parameter display labels in configured order.

        Return an empty tuple when no records are configured.

        Returns
        -------
        tuple[str, ...]
            Parameter display labels in parameter order.

        Notes
        -----
        Read the ``display_name`` field from each ``parameters`` record. Tuple order stays
        aligned with the model columns.
        """
        return tuple(cast(str, item.display_name) for item in self.parameters)

    def get_design_parameters_unit(self) -> tuple[str, ...]:
        """Return constant parameter units in configured order.

        Return an empty tuple when no records are configured. Empty unit text means that no
        unit is specified.

        Returns
        -------
        tuple[str, ...]
            Parameter unit labels in parameter order; empty strings mean unspecified units.

        Notes
        -----
        Read the ``unit`` field from each ``parameters`` record. Tuple order stays aligned
        with the model columns.
        """
        return tuple(item.unit for item in self.parameters)

    def effective_evaluator(self) -> Evaluator:
        """Return an evaluator with the current quantity activation and limits.

        Reject an unavailable evaluator. Adapt raw-measure mappings and functions; wrap
        normalized-deficit evaluators with the active quantity mask.
        A raw measure is an original model quantity. A deficit expresses its violation relative to
        configured limits.

        Returns
        -------
        Evaluator
            Configured evaluator after validating that one is available.

        Notes
        -----
        An ``evaluate`` method supplies deficits, so its owner retains control of measure
        conversion.
        A ``response`` method or ordinary function supplies raw measures converted with domain
        performance and physical limits.
        Functions receive the constant parameter vector as a second argument when parameters
        exist. Otherwise, that argument is omitted.
        Inactive quantities use unbounded measure limits or disabled deficit columns while
        mandatory physical and model validity conditions remain enforced.
        """

        if self.evaluator is None:
            raise RuntimeError("Box X-Ray requires a configured system evaluator")
        if hasattr(self.evaluator, "evaluate"):
            from ._xray_evaluator import QoiMaskEvaluator

            return QoiMaskEvaluator(
                cast(Any, self.evaluator), self.get_quantities_of_interest_active_status()
            )
        limits = self.active_qoi_limits
        lower: float | FloatArray = -np.inf if limits.shape[1] == 0 else limits[0]
        upper: float | FloatArray = np.inf if limits.shape[1] == 0 else limits[1]
        mapping: object
        if hasattr(self.evaluator, "response"):
            mapping = self.evaluator
        else:
            parameters = self.get_design_parameters()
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

    @staticmethod
    def _validate_physical_limits(lower: object, upper: object) -> None:
        """Require compatible lower and upper physical intervals.

        Raise ValueError when the shapes cannot broadcast together or any lower limit exceeds
        its upper limit.

        Notes
        -----
        Broadcasting compares corresponding scalar or vector limits. Equal endpoints define an
        inclusive interval with zero width.
        """
        try:
            lower_array, upper_array = np.broadcast_arrays(
                np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
            )
        except ValueError as error:
            raise ValueError("physical limits must have compatible shapes") from error
        if np.any(lower_array > upper_array):
            raise ValueError("physical_lower must not exceed physical_upper")

    def _validated_option(self, name: str, value: object) -> object:
        """Validate one domain option and return its normalized value.

        Apply option-specific type, interval, and sample count checks. Return unhandled
        options unchanged.

        Notes
        -----
        Normalize aliases, mapping keys, and plotting names where needed. Copy changeable option
        values before they become accepted configuration.
        """
        if name == "evaluator":
            return _validated_evaluator(value)
        if name in {"performance_deficit_options", "physical_deficit_options"}:
            if not isinstance(value, MeasureDeficitOptions):
                raise TypeError(f"{name} must be MeasureDeficitOptions")
            return value
        if name in {"physical_lower", "physical_upper"}:
            array = as_float_array(value, name=name)
            if array.ndim > 1 or np.any(np.isnan(array)):
                raise ValueError(f"{name} must be a real scalar or vector without NaN")
            return float(array) if array.ndim == 0 else snapshot_value(array)
        if name == "monitor":
            return _positive_integer(value, name)
        if name == "maximum_number_of_plots_per_row":
            return _positive_integer(value, name)
        if name == "number_samples_per_plot":
            is_empty = value is None or (isinstance(value, str) and not value)
            if is_empty:
                return None
            number_samples = _positive_integer(value, name)
            if number_samples > self.resource_limits.maximum_samples_per_plot:
                raise ValueError(
                    f"{name} requests {number_samples:,} samples; the configured "
                    f"limit is {self.resource_limits.maximum_samples_per_plot:,}"
                )
            return number_samples
        if name == "sampling_method":
            if value is not None and not callable(value):
                raise TypeError("sampling_method must be callable or None")
            return value
        if name == "marker_colors_criterion":
            if value is None:
                return None
            if not isinstance(value, str) or value.casefold() not in {"random", "worst"}:
                raise ValueError("marker_colors_criterion must be 'random', 'worst', or None")
            return value.casefold()
        if name == "optimization_options":
            if value is None or isinstance(value, BoxSsoOptions):
                return value
            return _name_value_mapping(value, name)
        if name in {
            "sampling_options",
            "plot_options_good",
            "plot_options_bad",
            "plot_options_physically_infeasible",
            "plot_options_intervals",
            "plot_options_box",
            "axis_labels_options",
            "legend_options",
            "draggable_line_options",
            "patch_options",
        }:
            options = _name_value_mapping(value, name)
            return snapshot_value(
                _matplotlib_options(options)
                if name != "sampling_options"
                else {_python_keyword(key): item for key, item in options.items()}
            )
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
        return value

    def _require_variables(self) -> None:
        """Reject a domain without design variables.

        Raise RuntimeError when the variable tuple is empty.

        Notes
        -----
        Bounds construction requires at least one variable; this check prevents an empty
        domain from entering that operation.
        """
        if not self.variables:
            raise RuntimeError("Box X-Ray domain does not define design variables")

    def _validate_resource_plan(
        self,
        *,
        variables: Sequence[DesignVariable] | None = None,
        quantities: Sequence[QuantityOfInterest] | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
        number_samples: int | None = None,
    ) -> int:
        """Validate proposed projection work and return its sample count.

        Use supplied prospective records or the accepted configuration. Reject work above the
        configured limits.

        Notes
        -----
        Create a complete work plan through the common planner and return its total sample
        count after validation.
        """
        return self.create_work_plan(
            variables=variables,
            quantities=quantities,
            pairs=pairs,
            number_samples=number_samples,
        ).sample_count

    def create_work_plan(
        self,
        *,
        variables: Sequence[DesignVariable] | None = None,
        quantities: Sequence[QuantityOfInterest] | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
        number_samples: int | None = None,
    ) -> XRayWorkPlan:
        """Build a validated projection work plan before allocation.

        Use prospective records for configuration updates or accepted records for normal
        evaluation. Resolve a missing count to the domain setting, then 3,000.

        Parameters
        ----------
        variables : sequence of DesignVariable, optional
            Prospective variable configuration.
        quantities : sequence of QuantityOfInterest, optional
            Prospective quantity configuration.
        pairs : sequence of tuple[int, int], optional
            Prospective selected projection pairs.
        number_samples : int | None
            Samples per projection. ``None`` uses the domain setting and then
            the documented 3,000-sample fallback.

        Returns
        -------
        XRayWorkPlan
            Fully validated pre-allocation and export estimate.

        Notes
        -----
        Pair count times samples per pair gives total sample and evaluator rows.
        Conservative formulas estimate retained arrays, temporary arrays, and combined table
        and archive output.
        Python integer arithmetic avoids fixed-width overflow. Estimates cover library-owned
        arrays; arbitrary evaluator metadata remains outside this estimate.
        Validate the complete plan against the resource policy before returning it.
        """
        selected_variables = self.variables if variables is None else variables
        selected_quantities = self.quantities_of_interest if quantities is None else quantities
        selected_pairs = tuple(self.desired_pairs if pairs is None else pairs)
        limits = self.resource_limits
        if len(selected_variables) > limits.maximum_variables:
            raise ValueError(
                f"Box X-Ray defines {len(selected_variables):,} variables; the configured "
                f"limit is {limits.maximum_variables:,}"
            )
        if len(selected_quantities) > limits.maximum_quantities:
            raise ValueError(
                f"Box X-Ray defines {len(selected_quantities):,} quantities; the configured "
                f"limit is {limits.maximum_quantities:,}"
            )
        if len(selected_pairs) > limits.maximum_pairs:
            raise ValueError(
                f"Box X-Ray defines {len(selected_pairs):,} projection pairs; the configured "
                f"limit is {limits.maximum_pairs:,}"
            )
        count = self.number_samples_per_plot if number_samples is None else number_samples
        if count is None:
            count = 3_000
        count = _positive_integer(count, "number_samples")
        if count > limits.maximum_samples_per_plot:
            raise ValueError(
                f"Box X-Ray requests {count:,} samples per projection; the configured "
                f"limit is {limits.maximum_samples_per_plot:,}"
            )
        total = count * len(selected_pairs)
        variable_count = len(selected_variables)
        quantity_count = len(selected_quantities)

        # Estimate retained samples, deficits, labels, and a temporary working set.
        # Use Python integers to avoid fixed-width overflow. Conservative multipliers
        # allow for internal copies beyond the bytes used by current NumPy dtypes.
        bytes_per_sample = 16 * (variable_count + quantity_count) + 80
        memory_bytes = total * bytes_per_sample + len(selected_pairs) * (
            64 * (variable_count + quantity_count + 1)
        )

        # A comma-separated values row can use about 32 UTF-8 bytes per numeric field.
        # The compressed NumPy archive retains numeric projection arrays.
        # Fixed overhead accounts for headers and archive member metadata.
        csv_bytes_per_row = 32 * (variable_count + quantity_count) + 16
        npz_bytes_per_row = 8 * (variable_count + quantity_count + 3) + 2
        export_bytes = (
            total * (csv_bytes_per_row + npz_bytes_per_row) + 64 * 1024 + len(selected_pairs) * 1024
        )
        plan = XRayWorkPlan(
            pairs=selected_pairs,
            samples_per_pair=count,
            sample_count=total,
            evaluation_count=total,
            figure_count=len(selected_pairs),
            memory_estimate_bytes=memory_bytes,
            export_row_count=total,
            export_byte_estimate=export_bytes,
        )
        return plan.validate(limits)

    def plan_workload(self, number_samples: int | None = None) -> XRayWorkPlan:
        """Return the validated projection plan for this configuration.

        Optionally override samples per pair for this request.

        Parameters
        ----------
        number_samples : int | None, optional
            Samples per projection pair. ``None`` uses the configured value.

        Returns
        -------
        XRayWorkPlan
            Validated projection, evaluation, memory, figure, and export limits.

        Notes
        -----
        Delegate to the common planner so evaluation, display, and export estimates use the
        same selected pairs and resource policy.
        """
        return self.create_work_plan(number_samples=number_samples)

    def validate_projection_workload(self, number_samples: int | None = None) -> int:
        """Validate a projection request and return total samples.

        Use the requested count or the configured count, followed by the 3,000-sample
        fallback.

        Parameters
        ----------
        number_samples : int | None
            Samples per projection. ``None`` uses the configured value and
            then the documented 3,000-sample fallback.

        Returns
        -------
        int
            Total samples across all configured projection pairs.

        Notes
        -----
        The common resource planner checks pair, evaluation, memory, display, and export
        bounds before returning the count.
        """

        return self._validate_resource_plan(number_samples=number_samples)

    def _copy_from(self, other: XRayDomain) -> None:
        """Replace configurable fields from another validated domain.

        Copy constructor fields only. Keep this domain identity and update its revision
        through normal field assignments.

        Notes
        -----
        The workbook parser validates a temporary domain before invoking this method. Field
        assignment preserves option normalization and input tracking.
        """
        for item in fields(self):
            if item.init:
                setattr(self, item.name, getattr(other, item.name))


def _normalize_variables(
    values: Sequence[DesignVariable | Mapping[str, object]],
) -> tuple[DesignVariable, ...]:
    """Return design variables as a validated record tuple.

    Accept DesignVariable records or field mappings. Preserve input order and reject
    duplicate names.

    Notes
    -----
    Keep existing read-only records and construct records from mappings. Check name
    uniqueness before returning the tuple.
    """
    result = tuple(
        value if isinstance(value, DesignVariable) else _variable_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "design-variable")
    return result


def _normalize_quantities(
    values: Sequence[QuantityOfInterest | Mapping[str, object]],
) -> tuple[QuantityOfInterest, ...]:
    """Return quantities of interest as a validated record tuple.

    Accept QuantityOfInterest records or field mappings. Preserve input order and reject
    duplicate names.

    Notes
    -----
    Keep existing read-only records and construct records from mappings. Check name
    uniqueness before returning the tuple.
    """
    result = tuple(
        value if isinstance(value, QuantityOfInterest) else _quantity_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "quantity-of-interest")
    return result


def _normalize_parameters(
    values: Sequence[DesignParameter | Mapping[str, object]],
) -> tuple[DesignParameter, ...]:
    """Return constant parameters as a validated record tuple.

    Accept DesignParameter records or field mappings. Preserve input order and reject
    duplicate names.

    Notes
    -----
    Keep existing read-only records and construct records from mappings. Check name
    uniqueness before returning the tuple.
    """
    result = tuple(
        value if isinstance(value, DesignParameter) else _parameter_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "design-parameter")
    return result


def _validate_unique_names(names: Iterable[str], kind: str) -> None:
    """Reject repeated names in a record sequence.

    Use kind to identify the record category in the error.

    Notes
    -----
    Compare the sequence length with its set length. Exact name equality defines a
    duplicate.
    """
    sequence = tuple(names)
    if len(sequence) != len(set(sequence)):
        raise ValueError(f"{kind} names must be unique")


def _normalize_pairs(
    raw_pairs: object | None,
    variables: tuple[DesignVariable, ...],
) -> tuple[tuple[int, int], ...]:
    """Return validated zero-based projection pairs.

    Accept index pairs, name pairs, or pair mappings. None or empty input selects all
    two-variable combinations.

    Notes
    -----
    Resolve names against the configured variable order. Require two distinct in-range
    indices per pair. Reject duplicate ordered pairs. Preserve supplied order and orientation.
    """
    if raw_pairs is None:
        return tuple(combinations(range(len(variables)), 2))
    if isinstance(raw_pairs, np.ndarray):
        if raw_pairs.size == 0:
            return tuple(combinations(range(len(variables)), 2))
        candidates: object = raw_pairs.tolist()
    else:
        candidates = raw_pairs
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        if len(candidates) == 0:
            return tuple(combinations(range(len(variables)), 2))
        names = {item.name: index for index, item in enumerate(variables)}
        result: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for raw_pair in candidates:
            pair_value: object
            if isinstance(raw_pair, Mapping):
                pair_value = raw_pair.get(
                    "DesignVariableName",
                    raw_pair.get("design_variable_name"),
                )
            else:
                pair_value = raw_pair
            if not isinstance(pair_value, Sequence) or isinstance(pair_value, (str, bytes)):
                raise TypeError("every desired pair must be a two-element sequence")
            pair_items = tuple(pair_value)
            if len(pair_items) != 2:
                raise ValueError("every desired pair must contain exactly two variables")
            indices: list[int] = []
            for item in pair_items:
                if isinstance(item, str):
                    try:
                        indices.append(names[item])
                    except KeyError as error:
                        raise ValueError(
                            f"unknown design variable in desired pair: {item!r}"
                        ) from error
                elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                    indices.append(int(item))
                else:
                    raise TypeError("desired-pair entries must be names or zero-based integers")
            if indices[0] == indices[1] or any(
                index < 0 or index >= len(variables) for index in indices
            ):
                raise ValueError("desired pairs require two distinct valid variable indices")
            normalized_pair = (indices[0], indices[1])
            if normalized_pair in seen:
                raise ValueError("desired pairs must not contain duplicate ordered pairs")
            seen.add(normalized_pair)
            result.append(normalized_pair)
        return tuple(result)
    raise TypeError("desired pairs must be a sequence, array, or None")


def _mapping_value(mapping: Mapping[str, object], *names: str, default: object = "") -> object:
    """Read a mapping value through normalized field names.

    Try candidate names in their supplied order. Return default when no candidate matches.

    Notes
    -----
    Remove punctuation and compare lowercase letters and digits. Later mapping keys with
    the same normalized form replace earlier ones.
    """
    normalized = {re.sub(r"[^a-z0-9]", "", key.casefold()): value for key, value in mapping.items()}
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.casefold())
        if key in normalized:
            return normalized[key]
    return default


def _variable_from_mapping(value: Mapping[str, object]) -> DesignVariable:
    """Build a validated design variable from a field mapping.

    Read Python or workbook field names. Require finite design space and solution box
    bounds.

    Notes
    -----
    Normalize numeric and text fields, then let the record validate interval order,
    containment, and its required name.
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
    """Build a validated quantity of interest from a field mapping.

    Apply unbounded default limits, an active default flag, and the default violation
    color and text when omitted.

    Notes
    -----
    Resolve Python and workbook field names. Require a Boolean active flag; the record
    validates limits and color components.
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
    """Build a validated constant parameter from a field mapping.

    Read its required name and finite numeric value, with optional display metadata.

    Notes
    -----
    Normalized field lookup accepts Python and workbook names. The record validates the
    required parameter input and result rules.
    """
    return DesignParameter(
        _text(_mapping_value(value, "name", "VariableName")),
        _finite_float(_mapping_value(value, "value"), "value"),
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
    )


def _indices(indices: object | None, size: int, kind: str) -> tuple[int, ...]:
    """Return validated zero-based indices for a selection.

    None or empty input selects every index from zero through size minus one.

    Notes
    -----
    The optional-selector validator checks integer type, uniqueness, and range. Expand an
    omitted selector only after validation.
    """
    selected = _indices_or_none(indices, size, kind)
    return tuple(range(size)) if selected is None else selected


def _indices_or_none(indices: object | None, size: int, kind: str) -> tuple[int, ...] | None:
    """Validate optional indices and preserve an omitted selection.

    Return None for None or empty input. Otherwise, return unique zero-based indices in
    supplied order.

    Notes
    -----
    Flatten the selector and require integer element data type. Reject indices outside the available
    size rather than applying Python negative indexing.
    """
    if indices is None:
        return None
    array = np.asarray(indices)
    if array.size == 0:
        return None
    array = array.reshape(-1)
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise TypeError(f"{kind} indices must be zero-based integers")
    selected = tuple(int(value) for value in array)
    if len(set(selected)) != len(selected) or any(value < 0 or value >= size for value in selected):
        raise ValueError(f"{kind} indices must be unique and inside the available range")
    return selected


def _numeric_updates(values: object, count: int, *, finite: bool = True) -> FloatArray:
    """Return one validated numeric update per selected entry.

    Broadcast a scalar to count entries; flatten other inputs. Always reject NaN. If
    finite is True, also reject infinities.

    Notes
    -----
    Converting to a floating-point array gives a consistent replacement type. The length
    check prevents incomplete or extra updates.
    """
    array = np.asarray(values, dtype=float)
    array = np.repeat(array.reshape(1), count) if array.ndim == 0 else array.reshape(-1)
    if array.size != count or np.any(np.isnan(array)) or (finite and np.any(~np.isfinite(array))):
        qualifier = "finite " if finite else ""
        raise ValueError(f"update must contain one {qualifier}real value per selected entry")
    return array


def _select_columns(values: FloatArray, indices: object | None) -> FloatArray:
    """Return all columns or a validated column selection.

    None or empty indices return values unchanged. Explicit indices preserve their
    requested order.

    Notes
    -----
    Validate indices against the second array dimension before NumPy column indexing.
    """
    selected = _indices_or_none(indices, values.shape[1], "column")
    return values if selected is None else values[:, np.asarray(selected)]


def _select_tuple[T](values: tuple[T, ...], indices: object | None, kind: str) -> tuple[T, ...]:
    """Return all tuple entries or a validated selection.

    None or empty indices return values unchanged. Explicit indices preserve their
    requested order.

    Notes
    -----
    Validate indices against tuple length, then build a tuple from those positions.
    """
    selected = _indices_or_none(indices, len(values), kind)
    return values if selected is None else tuple(values[index] for index in selected)


def _box_from_array(value: object) -> Box:
    """Build a Box from a two-row bounds array.

    Require shape ``(2, dimension)``. Row zero supplies lower bounds; row one supplies
    upper bounds.

    Notes
    -----
    Convert numeric values to floating point. Box construction applies its own endpoint
    and dimension checks.
    """
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("box bounds must be a 2-by-dimension array")
    return Box(array[0], array[1])


def _positive_integer(value: object, name: str) -> int:
    """Return a positive integer from an integer-valued real scalar.

    Reject Boolean values, nonpositive values, and real values with a fractional part.

    Notes
    -----
    Keep accepted integer values exact. Convert a real scalar only when its floating-point
    value reports an integer.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, (int, np.integer)):
        integer = int(value)
        if integer >= 1:
            return integer
    elif isinstance(value, Real):
        number = float(value)
        if number.is_integer() and number >= 1:
            return int(number)
    raise ValueError(f"{name} must be a positive integer")


def _finite_float(value: object, name: str) -> float:
    """Return a finite real scalar as a Python float.

    Reject Boolean values, non-real inputs, NaN, and infinities. Use name to identify
    rejected input.

    Notes
    -----
    Check the accepted real-number types and finiteness before conversion.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _real_float(value: object, name: str) -> float:
    """Return a real scalar as a Python float while allowing infinities.

    Reject Boolean values, non-real inputs, and NaN. Use name to identify rejected input.

    Notes
    -----
    Infinite limits represent unbounded intervals, so validation excludes only NaN after
    the real-number check.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or np.isnan(float(value)):
        raise ValueError(f"{name} must be a non-NaN real scalar")
    return float(value)


def _text(value: object) -> str:
    """Return workbook text, using an empty string for None.

    Convert every other value with str without trimming it.

    Notes
    -----
    The empty string represents absent optional text consistently across record
    constructors.
    """
    return "" if value is None else str(value)


def _optional_text(value: object) -> str | None:
    """Return workbook text or None when the result is empty.

    Convert the value through the common text helper. Preserve nonempty text, including
    whitespace.

    Notes
    -----
    None lets record constructors apply display-name defaults instead of storing an empty
    label.
    """
    text = _text(value)
    return text if text else None


def _name_value_mapping(value: object, name: str) -> Mapping[str, object]:
    """Return copied options as a dictionary-like collection indexed by name.

    Accept a mapping, two-element name-value rows, or an alternating name-value sequence.
    Reject other layouts.

    Notes
    -----
    Convert keys to strings and copy the option values. Later duplicate names replace
    earlier values, as in a Python dictionary.
    """
    if isinstance(value, Mapping):
        return cast(
            Mapping[str, object], snapshot_value({str(key): item for key, item in value.items()})
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = tuple(value)
        if all(
            isinstance(row, Sequence)
            and not isinstance(row, (str, bytes))
            and len(row) == 2
            and isinstance(row[0], str)
            for row in sequence
        ):
            return cast(
                Mapping[str, object],
                snapshot_value(
                    {str(row[0]): row[1] for row in cast(tuple[Sequence[object], ...], sequence)}
                ),
            )
        if len(sequence) % 2 == 0 and all(isinstance(key, str) for key in sequence[::2]):
            return cast(
                Mapping[str, object],
                snapshot_value(
                    {
                        str(key): item
                        for key, item in zip(sequence[::2], sequence[1::2], strict=True)
                    }
                ),
            )
    raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")


def _python_keyword(name: str) -> str:
    """Convert an option name to lowercase words joined by underscores.

    Separate capital letters, replace spaces and hyphens, and collapse repeated
    underscores.

    Notes
    -----
    The normalized spelling supplies Python keyword names when no explicit plotting alias
    exists.
    """
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", name).replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", text).casefold()


_MATPLOTLIB_OPTION_ALIASES = {
    "fontsize": "fontsize",
    "fontweight": "fontweight",
    "fontfamily": "fontfamily",
    "fontstyle": "fontstyle",
    "color": "color",
    "edgecolor": "edgecolor",
    "facecolor": "facecolor",
    "linestyle": "linestyle",
    "linewidth": "linewidth",
    "marker": "marker",
    "markersize": "s",
    "markerfacecolor": "facecolors",
    "markeredgecolor": "edgecolors",
    "alpha": "alpha",
    "label": "label",
}


def _matplotlib_options(options: Mapping[str, object]) -> dict[str, object]:
    """Return plotting options with Matplotlib keyword names.

    Map recognized CamelCase names to explicit aliases. Normalize unrecognized names
    with the Python keyword converter.

    Notes
    -----
    Preserve option values while translating names. Explicit aliases handle differences
    such as marker size and marker face color.
    """
    return {
        _MATPLOTLIB_OPTION_ALIASES.get(
            re.sub(r"[^a-z0-9]", "", name.casefold()),
            _python_keyword(name),
        ): value
        for name, value in options.items()
    }
