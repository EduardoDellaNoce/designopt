"""Hold the validated Box X-Ray configuration and plan its projection work.

``XRayDomain`` stores the model inputs as read-only records: design variables, quantities of
interest, constant parameters, and projection pairs. It also stores the computation and
display options. Every edit validates a complete replacement before it stores anything.

Notes
-----
Results stay bound to the inputs that produced them. The domain declares those inputs in
``configuration_snapshot``: its identity, its revision counter, the records, the
collaborators, and the computation options. A session compares two such declarations to
decide whether a result is current. ``plan_workload`` checks the resource limits before
any array is allocated.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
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

# Assignments to these fields change the computation inputs and increment the revision.
_COMPUTATION_FIELDS = frozenset(
    {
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
)

# The automatic projection sample count when number_samples_per_plot is None.
_DEFAULT_SAMPLES_PER_PLOT = 3_000


def _option_name(name: str) -> str:
    """Return the field name for a Python field name or a workbook option name.

    A workbook option name matches after removing every character except lowercase letters and
    digits. Unknown and non-settable names raise ``ValueError``.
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
        Subplot columns of the application figure.
    sampling_method : Sampler | None
        Projection sampler, called as ``sampling_method(box, count, rng, **options)`` as
        in :func:`designopt.sso.plotting.evaluate_selective_projection`. ``None`` samples
        uniformly.
    sampling_options : Mapping[str, object]
        Keyword arguments of the sampler.
    number_samples_per_plot : int | None
        Samples of each projection. ``None`` uses 3,000.
    marker_colors_criterion : object | None
        Requirement that colors a bad sample in the application: ``"worst"``,
        ``"random"``, or ``None`` for one common color.
    plot_options_good, plot_options_bad, plot_options_physically_infeasible : PlotOptions
        Matplotlib options of the three sample classes.
    plot_options_intervals, plot_options_box : PlotOptions
        Matplotlib options of the solution interval and box lines.
    axis_labels_options, legend_options : PlotOptions
        Matplotlib options of the axis labels and the legends.
    draggable_lines_color : object
        Matplotlib color of the draggable bound lines.
    draggable_line_options : PlotOptions
        Matplotlib options of the draggable bound lines.
    patch_relative_width : float
        Half-width of the selection patch around a bound line, as a fraction of the axis
        span. It is also the hit tolerance of a bound drag.
    patch_alpha : float
        Opacity of the selection patches, in ``[0, 1]``.
    patch_options : PlotOptions
        Additional Matplotlib options of the selection patches.
    resource_limits : XRayResourceLimits
        Input and work limits. Use a raised policy only for a reviewed trusted workload.
    performance_deficit_options, physical_deficit_options : MeasureDeficitOptions
        Conversion of raw measures into normalized deficits. An ``evaluate`` method owns
        its own conversion and ignores these options.
    physical_lower, physical_upper : scalar or vector
        Inclusive physical measure limits of raw mappings, default ``(-inf, 0]``.
        Configure both together so that both endpoints validate before the interval changes.

    Notes
    -----
    The identity distinguishes separately constructed domains. The revision counts the
    assignments to computation inputs. Both are part of ``configuration_snapshot``, which a
    session compares to decide whether a result is current. A collaborator can declare its
    own inputs with ``configuration_snapshot``. Undeclared state inside a callable stays
    unverifiable.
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

    def __post_init__(self) -> None:
        """Validate and normalize the initial configuration.

        Notes
        -----
        Each assignment below passes through ``__setattr__``, so construction counts as
        revisions of the new domain. The final work plan checks the resource limits.
        """
        if not isinstance(self.resource_limits, XRayResourceLimits):
            raise TypeError("resource_limits must be XRayResourceLimits")
        self.evaluator = _validated_evaluator(self.evaluator)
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
        self.plan_workload()
        _validate_physical_limits(self.physical_lower, self.physical_upper)

    def __setattr__(self, name: str, value: object) -> None:
        """Store a field and increment the revision when a computation input changes.

        Notes
        -----
        Option mappings and physical limits are normalized on every assignment. A
        quantity replacement that changes only display metadata (labels, colors, texts)
        keeps the revision, because it does not change any deficit.
        """
        semantic_change = True
        if name == "quantities_of_interest" and hasattr(self, name):
            semantic_change = _requirement_key(self.quantities_of_interest) != _requirement_key(
                cast(tuple[QuantityOfInterest, ...], value)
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
        if name in _COMPUTATION_FIELDS and hasattr(self, "_revision") and semantic_change:
            object.__setattr__(self, "_revision", self._revision + 1)

    @property
    def identity(self) -> str:
        """Return the identifier of this domain; a snapshot keeps it, a new domain differs."""
        return self._identity

    @property
    def revision(self) -> int:
        """Return the number of accepted assignments to computation inputs."""
        return self._revision

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the computation inputs for result freshness checks.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            ``(inputs, complete)``. ``inputs`` holds the identity, the revision, the record
            values, the collaborators, and the computation options. ``complete`` is True for
            this exact class; a subclass must declare its added inputs to claim completeness.

        Notes
        -----
        :func:`designopt.core.configuration.capture_configuration` copies this
        declaration. Display settings are excluded, so a color edit keeps results current.
        Nested collaborator declarations detect coefficient edits that bypass the domain.
        """
        return {
            "identity": self.identity,
            "revision": self.revision,
            "variables": tuple(
                (item.name, item.lower, item.upper, item.box_lower, item.box_upper)
                for item in self.variables
            ),
            "quantities": _requirement_key(self.quantities_of_interest),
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
        """Return a copy with the same identity and revision for isolated computation.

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
        """Return the outer design-space box in variable order."""
        self._require_variables()
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        """Return the current solution box in variable order."""
        self._require_variables()
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    @property
    def active_qoi_limits(self) -> FloatArray:
        """Return the quantity limits as a 2-by-Q array with inactive columns unbounded.

        Row 0 holds the lower limits and row 1 the upper limits. An inactive quantity gets
        ``(-inf, inf)``, which disables its check but keeps its evaluator column.
        """
        quantities = self.quantities_of_interest
        limits = np.asarray(
            [[item.lower for item in quantities], [item.upper for item in quantities]],
            dtype=float,
        ).reshape(2, -1)
        inactive = np.asarray([not item.active for item in quantities], dtype=bool)
        limits[0, inactive] = -np.inf
        limits[1, inactive] = np.inf
        return limits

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

        Notes
        -----
        Every value, the resulting sample plan, and the physical interval are validated
        before the first assignment, so a rejected call changes nothing.
        """
        proposed: dict[str, object] = {}
        for source in (() if options is None else options.items(), kwargs.items()):
            for raw_name, value in source:
                name = _option_name(raw_name)
                proposed[name] = self._validated_option(name, value)
        if "number_samples_per_plot" in proposed:
            configured_count = proposed["number_samples_per_plot"]
            self.plan_workload(
                _DEFAULT_SAMPLES_PER_PLOT
                if configured_count is None
                else cast(int, configured_count)
            )
        _validate_physical_limits(
            proposed.get("physical_lower", self.physical_lower),
            proposed.get("physical_upper", self.physical_upper),
        )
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

        Notes
        -----
        Pairs that stay valid are kept; otherwise every two-variable combination is
        selected. The work plan of the replacement is validated before anything is stored.
        """
        normalized = _records(variables, DesignVariable, _variable_from_mapping, "design-variable")
        try:
            pairs = _normalize_pairs(self.desired_pairs, normalized)
        except ValueError:
            pairs = _normalize_pairs((), normalized)
        self.plan_workload(variables=normalized, pairs=pairs)
        self.variables = normalized
        self.desired_pairs = pairs

    def set_quantities_of_interest(
        self,
        quantities: Sequence[QuantityOfInterest | Mapping[str, object]],
    ) -> None:
        """Replace all quantities of interest after validating their records and work plan.

        Parameters
        ----------
        quantities : Sequence[QuantityOfInterest | Mapping[str, object]]
            Quantities in evaluator output column order.
        """
        normalized = _records(
            quantities, QuantityOfInterest, _quantity_from_mapping, "quantity-of-interest"
        )
        self.plan_workload(quantities=normalized)
        self.quantities_of_interest = normalized

    def set_system_parameters(
        self,
        parameters: Sequence[DesignParameter | Mapping[str, object]],
    ) -> None:
        """Replace all constant parameters; an empty sequence removes them.

        Parameters
        ----------
        parameters : Sequence[DesignParameter | Mapping[str, object]]
            Parameters in the order of the vector that a function evaluator receives.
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

        Notes
        -----
        A pair needs two distinct valid variables. A repeated ordered pair is rejected.
        A reversed pair is a different plot, because it swaps the axes.
        """
        normalized = _normalize_pairs(pairs, self.variables)
        self.plan_workload(pairs=normalized)
        self.desired_pairs = normalized

    def set_solution_box(self, box: Box | object) -> None:
        """Replace all solution-box bounds with a box inside the design space.

        Parameters
        ----------
        box : Box | object
            A ``Box`` or a two-row array with the lower bounds first.
        """
        self.variables = self._solution_variables(box)

    def with_solution_box(self, box: Box | object) -> XRayDomain:
        """Return a new domain with the requested solution box; this domain is unchanged.

        The new domain has its own identity.
        """
        output = replace(self)
        output.set_solution_box(box)
        return output

    def _solution_variables(self, box: Box | object) -> tuple[DesignVariable, ...]:
        """Return the variable records of a proposed solution box.

        Reject a dimension mismatch or a bound outside the design space. The caller stores
        the complete tuple, so a rejection changes nothing.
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
        """Return the evaluator that applies the current limits and active quantities.

        Returns
        -------
        Evaluator
            An evaluator that returns normalized deficits.

        Notes
        -----
        A raw measure is an original model output; a deficit expresses its violation of a
        limit. An ``evaluate`` method already returns deficits, so its owner keeps the
        conversion; a mask only disables the inactive columns. A ``response`` method or a
        plain function returns raw measures, which ``MappingEvaluator`` converts with the
        active limits and the physical limits. A function receives the parameter vector as a
        second argument when parameters exist. Inactive quantities never hide a model
        rejection or a physical violation.
        """
        if self.evaluator is None:
            raise RuntimeError("Box X-Ray requires a configured system evaluator")
        if hasattr(self.evaluator, "evaluate"):
            from ._xray_evaluator import QoiMaskEvaluator

            active = np.asarray([item.active for item in self.quantities_of_interest], dtype=bool)
            return QoiMaskEvaluator(cast(Any, self.evaluator), active)
        limits = self.active_qoi_limits
        lower: float | FloatArray = -np.inf if limits.shape[1] == 0 else limits[0]
        upper: float | FloatArray = np.inf if limits.shape[1] == 0 else limits[1]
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
        *,
        variables: Sequence[DesignVariable] | None = None,
        quantities: Sequence[QuantityOfInterest] | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> XRayWorkPlan:
        """Estimate and validate the work of one projection request before allocation.

        Parameters
        ----------
        number_samples : int | None
            Samples per projection. ``None`` uses ``number_samples_per_plot`` and then the
            automatic count 3,000.
        variables, quantities, pairs : sequence, optional
            Proposed records of an edit. ``None`` uses the stored records. The ``set_*``
            methods pass their proposals here, so a rejected edit changes nothing.

        Returns
        -------
        XRayWorkPlan
            Pairs, sample and evaluator rows, panels, memory, and export estimates.

        Raises
        ------
        ValueError
            If a count or an estimate exceeds the resource limits.

        Notes
        -----
        The rows are the pair count times the samples per pair. The memory estimate
        counts 16 bytes per variable and quantity value of each retained sample row plus 80
        bytes of labels and working space. A table row uses about 32 UTF-8 bytes per numeric
        field; an archive row stores 8-byte values. Python integers avoid overflow. Arrays
        that the evaluator allocates itself are outside the estimate.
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
            count = _DEFAULT_SAMPLES_PER_PLOT
        count = _positive_integer(count, "number_samples")
        if count > limits.maximum_samples_per_plot:
            raise ValueError(
                f"Box X-Ray requests {count:,} samples per projection; the configured "
                f"limit is {limits.maximum_samples_per_plot:,}"
            )
        total = count * len(selected_pairs)
        columns = len(selected_variables) + len(selected_quantities)

        # Retained samples, deficits, labels, and a temporary working set. The multipliers
        # leave room for internal copies beyond the bytes of the current NumPy dtypes.
        memory_bytes = total * (16 * columns + 80) + len(selected_pairs) * 64 * (columns + 1)
        # A table row uses about 32 UTF-8 bytes per numeric field. The archive stores the
        # numeric arrays. The fixed terms cover headers and archive member records.
        csv_bytes_per_row = 32 * columns + 16
        npz_bytes_per_row = 8 * (columns + 3) + 2
        export_bytes = (
            total * (csv_bytes_per_row + npz_bytes_per_row) + 64 * 1024 + len(selected_pairs) * 1024
        )
        return XRayWorkPlan(
            pairs=selected_pairs,
            samples_per_pair=count,
            sample_count=total,
            evaluation_count=total,
            figure_count=len(selected_pairs),
            memory_estimate_bytes=memory_bytes,
            export_row_count=total,
            export_byte_estimate=export_bytes,
        ).validate(limits)

    def _validated_option(self, name: str, value: object) -> object:
        """Return one option value after its type, range, and sample-count checks.

        Mapping options become read-only copies with Matplotlib keyword names. Names without
        a rule return their value unchanged.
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
        if name in {"monitor", "maximum_number_of_plots_per_row"}:
            return _positive_integer(value, name)
        if name == "number_samples_per_plot":
            if value is None or (isinstance(value, str) and not value):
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
        if name == "sampling_options":
            options = _name_value_mapping(value, name)
            return snapshot_value({_python_keyword(key): item for key, item in options.items()})
        if name in {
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
            return snapshot_value(_matplotlib_options(_name_value_mapping(value, name)))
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
        """Raise RuntimeError for a domain without design variables."""
        if not self.variables:
            raise RuntimeError("Box X-Ray domain does not define design variables")

    def _copy_from(self, other: XRayDomain) -> None:
        """Assign every constructor field of a validated domain to this domain.

        The workbook reader validates ``other`` first. Ordinary assignments keep this
        identity and count the changed inputs as revisions.
        """
        for item in fields(self):
            if item.init:
                setattr(self, item.name, getattr(other, item.name))


def _requirement_key(
    quantities: Sequence[QuantityOfInterest],
) -> tuple[tuple[str, float, float, bool], ...]:
    """Return the quantity values that change deficits: name, limits, and activation."""
    return tuple((item.name, item.lower, item.upper, item.active) for item in quantities)


def _validate_physical_limits(lower: object, upper: object) -> None:
    """Require broadcast-compatible physical limits with no lower limit above its upper limit.

    Equal limits define an inclusive interval of zero width.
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

    Accept index pairs, name pairs, or mappings with a ``DesignVariableName`` pair. ``None``
    or an empty input selects every two-variable combination. A pair needs two distinct
    in-range variables; a repeated ordered pair is rejected.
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

    Return ``default`` when no name matches.
    """
    normalized = {re.sub(r"[^a-z0-9]", "", key.casefold()): value for key, value in mapping.items()}
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.casefold())
        if key in normalized:
            return normalized[key]
    return default


def _variable_from_mapping(value: Mapping[str, object]) -> DesignVariable:
    """Build a design variable from Python or workbook field names; all bounds are required."""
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
    """Build a constant parameter from Python or workbook field names."""
    return DesignParameter(
        _text(_mapping_value(value, "name", "VariableName")),
        _finite_float(_mapping_value(value, "value"), "value"),
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
    )


def _box_from_array(value: object) -> Box:
    """Build a Box from a 2-by-dimension array with the lower bounds in row 0."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("box bounds must be a 2-by-dimension array")
    return Box(array[0], array[1])


def _positive_integer(value: object, name: str) -> int:
    """Return a positive integer from an integer or an integer-valued real scalar.

    Boolean values, nonpositive values, and fractional values raise ``ValueError``.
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
    """Return a finite real scalar as a float; Booleans, NaN, and infinity are rejected."""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _real_float(value: object, name: str) -> float:
    """Return a real scalar as a float; infinity is accepted as an unbounded limit, NaN is not."""
    if isinstance(value, bool) or not isinstance(value, Real) or np.isnan(float(value)):
        raise ValueError(f"{name} must be a non-NaN real scalar")
    return float(value)


def _text(value: object) -> str:
    """Return ``str(value)``, or empty text for None; the text is not trimmed."""
    return "" if value is None else str(value)


def _optional_text(value: object) -> str | None:
    """Return the text, or None for empty text so that a record applies its default label."""
    text = _text(value)
    return text if text else None


def _name_value_mapping(value: object, name: str) -> Mapping[str, object]:
    """Return options as a read-only mapping copy with text keys.

    Accept a mapping, a sequence of two-element name-value rows, or an alternating
    name-value sequence. A later duplicate name replaces an earlier one.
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
        elif len(sequence) % 2 == 0 and all(isinstance(key, str) for key in sequence[::2]):
            pairs = list(zip(sequence[::2], sequence[1::2], strict=True))
        else:
            raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")
    else:
        raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")
    return cast(Mapping[str, object], snapshot_value({str(key): item for key, item in pairs}))


def _python_keyword(name: str) -> str:
    """Convert an option name to lowercase words joined by underscores.

    A capital letter starts a new word; spaces and hyphens become underscores.
    """
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", name).replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", text).casefold()


# Workbook plotting names whose Matplotlib keyword differs from the plain conversion.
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
    """Return plotting options with Matplotlib keyword names and unchanged values.

    A known workbook plotting name uses its alias, such as ``MarkerSize`` to ``s``. Other names use
    the plain lowercase-with-underscores conversion.
    """
    return {
        _MATPLOTLIB_OPTION_ALIASES.get(
            re.sub(r"[^a-z0-9]", "", name.casefold()),
            _python_keyword(name),
        ): value
        for name, value in options.items()
    }
