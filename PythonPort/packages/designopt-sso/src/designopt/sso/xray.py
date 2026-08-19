"""Domain, workbook, and headless runtime support for Box X-Ray.

This module separates persistent domain configuration from
transient GUI state.  It keeps this ownership model while
using Python records, zero-based indices, mappings for name/value options,
and an optional Matplotlib controller.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from dataclasses import dataclass, field, fields, replace
from itertools import combinations
from numbers import Real
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import numpy as np
from designopt.core import CallableMapping
from designopt.core.io import parse_spreadsheet_value
from designopt.core.plotting.colors import (
    convert_base10hexcode_to_rgb,
    convert_color_name_or_hexcode_to_rgb,
)

from .box import optimize_box
from .evaluation import DesignEvaluator, MappingEvaluator, evaluate, label_evaluation
from .models import (
    Box,
    BoxOptimizationResult,
    BoxSsoOptions,
    FloatArray,
    RequirementSpace,
)
from .plotting import ProjectionEvaluation

type Evaluator = DesignEvaluator | Callable[[FloatArray], object]
type PlotOptions = Mapping[str, object]
type Sampler = Callable[..., object]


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
        object.__setattr__(self, "value", float(self.value))
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)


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
}


def _option_name(name: str) -> str:
    """Normalize a public option name to the internal snake-case spelling."""
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    try:
        return _OPTION_ALIASES[normalized]
    except KeyError as error:
        raise ValueError(f"unknown or non-settable Box X-Ray option {name!r}") from error


@dataclass(slots=True)
class XRayDomain:
    """Validated Box X-Ray problem definition and plotting configuration.

    Unlike the immutable value records above, this class intentionally owns
    mutable configuration.  Every mutation method validates the entire
    proposed update before committing it, so callbacks cannot leave a domain
    partially modified.

    Attributes
    ----------
    evaluator : Evaluator | None
        Evaluator or callable that maps sample-major designs to deficits or measures.
    variables : tuple[DesignVariable, ...]
        Design variables in canonical domain-column order.
    quantities_of_interest : tuple[QuantityOfInterest, ...]
        Performance quantities in evaluator-output column order.
    parameters : tuple[DesignParameter, ...]
        Constant named parameters passed to function-style evaluators.
    desired_pairs : tuple[tuple[int, int], ...]
        Zero-based design-variable pairs selected for projection plots.
    monitor : int
        One-based monitor identifier.
    optimization_options : BoxSsoOptions | Mapping[str, object] | None
        Typed or mapping-form box SSO options used by optimization.
    maximum_number_of_plots_per_row : int
        Maximum subplot columns used by the X-Ray figure layout.
    sampling_method : Sampler | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object]
        Keyword arguments forwarded only to the projection sampler.
    number_samples_per_plot : int | None
        Projection sample count per plot; ``None`` requires a call-time value.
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
        Matplotlib options for desired/solution intervals.
    plot_options_box : PlotOptions
        Matplotlib options for solution-box outlines.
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
    marker_colors_criterion: object | None = None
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

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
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
        ):
            setattr(self, option, self._validated_option(option, getattr(self, option)))

    @property
    def system_evaluation(self) -> Evaluator | None:
        """Compatibility name for the configured evaluator or mapping.

        Returns
        -------
        Evaluator | None
            Configured evaluator, or ``None`` when evaluation is disabled.
        """

        return self.evaluator

    @system_evaluation.setter
    def system_evaluation(self, value: Evaluator | None) -> None:
        """Get or set the evaluator used by this X-Ray domain.

        Parameters
        ----------
        value : Evaluator | None
            Callable evaluator or object providing ``evaluate`` or ``response``;
            ``None`` leaves the domain without an evaluation backend.
        """
        self.evaluator = _validated_evaluator(value)

    @property
    def design_space(self) -> Box:
        """Return the full design-space bounds.

        Returns
        -------
        Box
            Design-space box assembled from the configured variable limits.
        """

        self._require_variables()
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        """Return the current solution-box bounds.

        Returns
        -------
        Box
            Current solution box assembled from variable solution limits.
        """

        self._require_variables()
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    @property
    def active_qoi_limits(self) -> FloatArray:
        """Return a 2-by-Q limit array with inactive quantities disabled.

        Returns
        -------
        FloatArray
            Lower and upper limits for active quantities of interest.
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
        """Set public configuration properties using Python or workbook option names.

        Parameters
        ----------
        options : Mapping[str, object] | None
            Base property values keyed by Python field names or public CamelCase
            names. Every value is validated before the domain is mutated.
        **kwargs : object
            Call-site property overrides. Names are canonicalized after
            ``options``, so duplicate properties take these values.
        """

        proposed: dict[str, object] = {}
        for source in (() if options is None else options.items(), kwargs.items()):
            for raw_name, value in source:
                name = _option_name(raw_name)
                proposed[name] = self._validated_option(name, value)
        for name, value in proposed.items():
            setattr(self, name, value)

    def set_design_variables(
        self,
        variables: Sequence[DesignVariable | Mapping[str, object]],
    ) -> None:
        """Replace design variables and retain pairs when they remain valid.

        Parameters
        ----------
        variables : Sequence[DesignVariable | Mapping[str, object]]
            Design variables in canonical domain-column order.
        """

        normalized = _normalize_variables(variables)
        try:
            pairs = _normalize_pairs(self.desired_pairs, normalized)
        except ValueError:
            pairs = _normalize_pairs((), normalized)
        self.variables = normalized
        self.desired_pairs = pairs

    def set_quantities_of_interest(
        self,
        quantities: Sequence[QuantityOfInterest | Mapping[str, object]],
    ) -> None:
        """Replace all quantities of interest after schema validation.

        Parameters
        ----------
        quantities : Sequence[QuantityOfInterest | Mapping[str, object]]
            Quantity definitions to validate and install in display order.
        """

        self.quantities_of_interest = _normalize_quantities(quantities)

    def set_system_parameters(
        self,
        parameters: Sequence[DesignParameter | Mapping[str, object]],
    ) -> None:
        """Replace all constant parameters after schema validation.

        Parameters
        ----------
        parameters : Sequence[DesignParameter | Mapping[str, object]]
            Constant named parameters passed to function-style evaluators.
        """

        self.parameters = _normalize_parameters(parameters)

    def set_plot_desired_pairs(self, pairs: object | None = None) -> None:
        """Set zero-based numeric or variable-name plot pairs.

        Empty input selects all two-variable combinations.

        Parameters
        ----------
        pairs : object | None
            Ordered pairs retained for downstream processing.
        """

        self.desired_pairs = _normalize_pairs(pairs, self.variables)

    def set_solution_box(self, box: Box | object) -> None:
        """Replace all solution-box bounds atomically.

        Parameters
        ----------
        box : Box | object
            Axis-aligned lower/upper design bounds.
        """

        candidate = box if isinstance(box, Box) else _box_from_array(box)
        if candidate.dimension != len(self.variables):
            raise ValueError("solution box dimension differs from domain")
        if np.any(candidate.lower < self.design_space.lower) or np.any(
            candidate.upper > self.design_space.upper
        ):
            raise ValueError("solution box must remain inside the design space")
        self.variables = tuple(
            replace(
                variable,
                box_lower=float(candidate.lower[i]),
                box_upper=float(candidate.upper[i]),
            )
            for i, variable in enumerate(self.variables)
        )

    def with_solution_box(self, box: Box | object) -> XRayDomain:
        """Return a copied domain with different solution-box bounds.

        Parameters
        ----------
        box : Box | object
            Axis-aligned lower/upper design bounds.

        Returns
        -------
        XRayDomain
            Copy of the domain with ``box`` installed as its solution box.
        """

        output = replace(self)
        output.set_solution_box(box)
        return output

    def update_design_box_lower_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected solution-box lower bounds.

        Parameters
        ----------
        values : object
            Replacement lower solution-box bounds, scalar or aligned with ``indices``.
        indices : object | None
            Zero-based indices.
        """

        selected = _indices(indices, len(self.variables), "design variable")
        updates = _numeric_updates(values, len(selected))
        variables = list(self.variables)
        for index, value in zip(selected, updates, strict=True):
            current = variables[index]
            variables[index] = replace(current, box_lower=float(value))
        self.variables = tuple(variables)

    def update_design_box_upper_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected solution-box upper bounds.

        Parameters
        ----------
        values : object
            Replacement upper solution-box bounds, scalar or aligned with ``indices``.
        indices : object | None
            Zero-based indices.
        """

        selected = _indices(indices, len(self.variables), "design variable")
        updates = _numeric_updates(values, len(selected))
        variables = list(self.variables)
        for index, value in zip(selected, updates, strict=True):
            current = variables[index]
            variables[index] = replace(current, box_upper=float(value))
        self.variables = tuple(variables)

    def update_design_space_lower_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected design-space lower bounds.

        Parameters
        ----------
        values : object
            Replacement lower design-space bounds, scalar or aligned with ``indices``.
        indices : object | None
            Zero-based indices.
        """

        selected = _indices(indices, len(self.variables), "design variable")
        updates = _numeric_updates(values, len(selected))
        variables = list(self.variables)
        for index, value in zip(selected, updates, strict=True):
            current = variables[index]
            variables[index] = replace(current, lower=float(value))
        self.variables = tuple(variables)

    def update_design_space_upper_bounds(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected design-space upper bounds.

        Parameters
        ----------
        values : object
            Replacement upper design-space bounds, scalar or aligned with ``indices``.
        indices : object | None
            Zero-based indices.
        """

        selected = _indices(indices, len(self.variables), "design variable")
        updates = _numeric_updates(values, len(selected))
        variables = list(self.variables)
        for index, value in zip(selected, updates, strict=True):
            current = variables[index]
            variables[index] = replace(current, upper=float(value))
        self.variables = tuple(variables)

    def update_points_per_figure(self, value: object) -> None:
        """Set the number of evaluated samples in every projection.

        Parameters
        ----------
        value : object
            Positive integer installed as the number of samples generated for
            each configured variable-pair projection.
        """

        self.number_samples_per_plot = cast(
            int,
            self._validated_option("number_samples_per_plot", value),
        )

    def update_quantities_of_interest_lower_limits(
        self,
        values: object,
        indices: object | None = None,
    ) -> None:
        """Update selected QOI lower limits.

        Parameters
        ----------
        values : object
            Replacement lower limits, scalar or aligned with the selected quantities.
        indices : object | None
            Zero-based indices.
        """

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
        """Update selected QOI upper limits.

        Parameters
        ----------
        values : object
            Replacement upper limits, scalar or aligned with the selected quantities.
        indices : object | None
            Zero-based indices.
        """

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
        """Toggle selected QOIs, broadcasting one bool when requested.

        Parameters
        ----------
        values : object
            Boolean active statuses, scalar or aligned with the selected quantities.
        indices : object | None
            Zero-based indices.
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
        """Update selected QOI violation colors.

        Parameters
        ----------
        values : object
            Violation colors, scalar or aligned with the selected quantities.
        indices : object | None
            Zero-based indices.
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
        """Update selected parameter values; ``None`` clears all parameters.

        Parameters
        ----------
        values : object | None
            Replacement design values; ``None`` restores the per-variable defaults.
        indices : object | None
            Zero-based indices.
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
        """Return design variable names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Programmatic variable names in design-variable order.
        """
        return tuple(item.name for item in self.variables)

    def get_design_variable_display_names(self) -> tuple[str, ...]:
        """Return design variable display names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Display labels in design-variable order.
        """
        return tuple(cast(str, item.display_name) for item in self.variables)

    def get_design_variable_units(self) -> tuple[str, ...]:
        """Return design variable units in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Unit labels in design-variable order; empty strings mean unspecified units.
        """
        return tuple(item.unit for item in self.variables)

    def get_design_box(self, indices: object | None = None) -> FloatArray:
        """Return design box in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        FloatArray
            Solution-box bounds with shape ``(2, n_variables)``.
        """
        return _select_columns(self.solution_box.as_array(), indices)

    def get_design_space(self, indices: object | None = None) -> FloatArray:
        """Return design space in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        FloatArray
            Outer design-space bounds with shape ``(2, n_variables)``.
        """
        return _select_columns(self.design_space.as_array(), indices)

    def get_quantities_of_interest_names(self) -> tuple[str, ...]:
        """Return quantities of interest names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Quantity names in configured display order.
        """
        return tuple(item.name for item in self.quantities_of_interest)

    def get_quantities_of_interest_display_names(self) -> tuple[str, ...]:
        """Return quantities of interest display names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Quantity display labels in configured order.
        """
        return tuple(cast(str, item.display_name) for item in self.quantities_of_interest)

    def get_quantities_of_interest_units(self) -> tuple[str, ...]:
        """Return quantities of interest units in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Quantity unit labels in configured order; empty strings mean unspecified units.
        """
        return tuple(item.unit for item in self.quantities_of_interest)

    def get_quantities_of_interest_limits(self, indices: object | None = None) -> FloatArray:
        """Return quantities of interest limits in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        FloatArray
            Lower and upper limits with shape ``(2, n_quantities)``.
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
        """Return quantities of interest colors when violated in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        FloatArray
            Violation colors aligned with configured quantities of interest.
        """
        colors = np.asarray(
            [item.violation_color for item in self.quantities_of_interest],
            dtype=float,
        ).reshape(-1, 3)
        selected = _indices_or_none(indices, len(self.quantities_of_interest), "quantity")
        return colors if selected is None else colors[np.asarray(selected)]

    def get_design_parameters(self, indices: object | None = None) -> FloatArray:
        """Return design parameters in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        FloatArray
            Current design-parameter values in parameter order.
        """
        values = np.asarray([item.value for item in self.parameters], dtype=float)
        selected = _indices_or_none(indices, len(self.parameters), "parameter")
        return values if selected is None else values[np.asarray(selected)]

    def get_design_parameters_comment(self, indices: object | None = None) -> tuple[str, ...]:
        """Return design parameters comment in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        tuple[str, ...]
            Parameter comments in parameter order.
        """
        values = tuple(item.description for item in self.parameters)
        return _select_tuple(values, indices, "parameter")

    def get_plot_desired_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return plot desired pairs in the domain's canonical order.

        Returns
        -------
        tuple[tuple[int, int], ...]
            Zero-based variable-index pairs in plotting order.
        """
        return self.desired_pairs

    def get_quantities_of_interest_violated_text(
        self,
        indices: object | None = None,
    ) -> tuple[str, ...]:
        """Return quantities of interest violated text in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        tuple[str, ...]
            Violation messages aligned with configured quantities of interest.
        """
        values = tuple(item.violation_text for item in self.quantities_of_interest)
        return _select_tuple(values, indices, "quantity")

    def get_quantities_of_interest_active_status(
        self,
        indices: object | None = None,
    ) -> np.ndarray:
        """Return quantities of interest active status in the domain's canonical order.

        Parameters
        ----------
        indices : object | None
            Zero-based indices.

        Returns
        -------
        np.ndarray
            Boolean active mask aligned with configured quantities of interest.
        """
        values = np.asarray([item.active for item in self.quantities_of_interest], dtype=bool)
        selected = _indices_or_none(indices, len(self.quantities_of_interest), "quantity")
        return values if selected is None else values[np.asarray(selected)]

    def is_design_parameters_empty(self) -> bool:
        """Return whether design parameters empty.

        Returns
        -------
        bool
            ``True`` when no design parameters are configured.
        """
        return not self.parameters

    def get_design_parameters_names(self) -> tuple[str, ...]:
        """Return design parameters names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Programmatic parameter names in parameter order.
        """
        return tuple(item.name for item in self.parameters)

    def get_design_parameters_display_names(self) -> tuple[str, ...]:
        """Return design parameters display names in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Parameter display labels in parameter order.
        """
        return tuple(cast(str, item.display_name) for item in self.parameters)

    def get_design_parameters_unit(self) -> tuple[str, ...]:
        """Return design parameters unit in the domain's canonical order.

        Returns
        -------
        tuple[str, ...]
            Parameter unit labels in parameter order; empty strings mean unspecified units.
        """
        return tuple(item.unit for item in self.parameters)

    def effective_evaluator(self) -> Evaluator:
        """Return an evaluator honoring QOI limits and active status.

        Objects with an ``evaluate`` method already return normalized
        deficits.  Response-style mappings and ordinary functions return raw
        measures and are wrapped with the current QOI limits.  Functions
        receive the parameter-value vector as their second argument when the
        workbook defines constant parameters.

        Returns
        -------
        Evaluator
            Configured evaluator after validating that one is available.
        """

        if self.evaluator is None:
            raise RuntimeError("Box X-Ray requires a configured system evaluator")
        if hasattr(self.evaluator, "evaluate"):
            return self.evaluator
        limits = self.active_qoi_limits
        lower: float | FloatArray = -np.inf if limits.shape[1] == 0 else limits[0]
        upper: float | FloatArray = np.inf if limits.shape[1] == 0 else limits[1]
        mapping: object
        if hasattr(self.evaluator, "response"):
            mapping = self.evaluator
        else:
            parameters = self.get_design_parameters()
            mapping = CallableMapping(
                cast(Callable[..., object], self.evaluator),
                parameters=parameters,
                parameter_mode="single" if parameters.size else "omit",
            )
        return MappingEvaluator(cast(Any, mapping), lower, upper)

    def _validated_option(self, name: str, value: object) -> object:
        """Validate and normalize one mutable Box X-Ray option."""
        if name == "evaluator":
            return _validated_evaluator(value)
        if name == "monitor":
            return _positive_integer(value, name)
        if name == "maximum_number_of_plots_per_row":
            return _positive_integer(value, name)
        if name == "number_samples_per_plot":
            is_empty = value is None or (isinstance(value, str) and not value)
            return None if is_empty else _positive_integer(value, name)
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
            return (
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
        """Require valid variables before continuing."""
        if not self.variables:
            raise RuntimeError("Box X-Ray domain does not define design variables")

    def _copy_from(self, other: XRayDomain) -> None:
        """Copy all validated mutable configuration from another X-Ray domain."""
        for item in fields(self):
            setattr(self, item.name, getattr(other, item.name))


@dataclass(slots=True)
class XRaySession:
    """Mutable results, selection state, save state, and GUI handles.

    Attributes
    ----------
    domain : XRayDomain
        Validated Box X-Ray domain configuration.
    projections : tuple[ProjectionEvaluation, ...]
        Projection evaluations keyed or ordered by selected variable pair.
    evaluation_data : tuple[object, ...]
        Ordered evaluation data retained for downstream processing.
    optimization : BoxOptimizationResult | None
        Optional retained box-optimization result.
    save_directory : Path | None
        Directory used for saved session artifacts, or ``None`` when unsaved.
    selected_values : FloatArray | None
        Current design vector selected by the interactive controls.
    figure : object | None
        Matplotlib figure being formatted, saved, or retained.
    plot_axes : tuple[object, ...]
        Projection axes in selected variable-pair order; empty before plot
        construction or after a session reset.
    controls : dict[str, object]
        Structured controls consumed by ``XRaySession``.
    draggable_vertical_lines : dict[int, tuple[object, ...]]
        Vertical guide artists keyed by variable index.
    draggable_horizontal_lines : dict[int, tuple[object, ...]]
        Horizontal guide artists keyed by variable index.
    """

    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...] = ()
    evaluation_data: tuple[object, ...] = ()
    optimization: BoxOptimizationResult | None = None
    save_directory: Path | None = None
    selected_values: FloatArray | None = None
    figure: object | None = None
    plot_axes: tuple[object, ...] = ()
    controls: dict[str, object] = field(default_factory=dict)
    draggable_vertical_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)
    draggable_horizontal_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)

    def reset_for_new_domain(self, domain: XRayDomain | None = None) -> None:
        """Clear domain-dependent state while retaining the save directory.

        Parameters
        ----------
        domain : XRayDomain | None
            Validated Box X-Ray domain configuration.
        """

        if domain is not None:
            self.domain = domain
        self.projections = ()
        self.evaluation_data = ()
        self.optimization = None
        self.selected_values = None
        self.figure = None
        self.plot_axes = ()
        self.controls.clear()
        self.draggable_vertical_lines.clear()
        self.draggable_horizontal_lines.clear()

    def evaluate_projections(
        self,
        *,
        number_samples: int | None = None,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | None = None,
    ) -> tuple[ProjectionEvaluation, ...]:
        """Evaluate configured two-variable projections using domain sampling options.

        Parameters
        ----------
        number_samples : int | None
            Positive sample count for each selected variable pair. ``None``
            uses the domain setting and then a 3,000-sample fallback.
        requirement_space : RequirementSpace
            Policy used to combine performance and feasibility labels.
        rng : np.random.Generator | None
            Random generator whose state is advanced by stochastic operations.

        Returns
        -------
        tuple[ProjectionEvaluation, ...]
            Projection evaluations in the selected variable-pair order.
        """

        count = self.domain.number_samples_per_plot if number_samples is None else number_samples
        if count is None:
            count = 3_000
        count = _positive_integer(count, "number_samples")
        generator = np.random.default_rng() if rng is None else rng
        evaluator = self.domain.effective_evaluator()
        output: list[ProjectionEvaluation] = []
        evaluations: list[object] = []
        solution_box = self.domain.solution_box
        design_space = self.domain.design_space
        for pair in self.domain.desired_pairs:
            lower = solution_box.lower.copy()
            upper = solution_box.upper.copy()
            dimensions = np.asarray(pair)
            lower[dimensions] = design_space.lower[dimensions]
            upper[dimensions] = design_space.upper[dimensions]
            sampling_box = Box(lower, upper)
            samples = self._sample(sampling_box, count, generator)
            evaluation = evaluate(evaluator, samples)
            labels = label_evaluation(evaluation, requirement_space)
            requirement_violated = np.zeros(count, dtype=np.int64)
            bad = np.flatnonzero(~labels.is_good_performance)
            if bad.size:
                requirement_violated[bad] = (
                    np.argmax(evaluation.performance_deficit[bad], axis=1) + 1
                )
            output.append(
                ProjectionEvaluation(
                    pair,
                    samples,
                    labels.score,
                    labels.is_good_performance,
                    labels.is_physically_feasible,
                    requirement_violated,
                    design_space,
                    solution_box,
                )
            )
            evaluations.append(evaluation)
        self.projections = tuple(output)
        self.evaluation_data = tuple(evaluations)
        return self.projections

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> BoxOptimizationResult:
        """Run box SSO with active QOI limits and update the owned domain.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Box-SSO controls for this run. ``None`` reuses the domain's
            configured ``BoxSsoOptions`` or converts its option mapping.
        rng : np.random.Generator | None
            Random generator whose state is advanced by stochastic operations.

        Returns
        -------
        BoxOptimizationResult
            Optimization result including the best design and retained diagnostics.
        """

        selected_options = options
        if selected_options is None:
            configured = self.domain.optimization_options
            if isinstance(configured, BoxSsoOptions):
                selected_options = configured
            elif isinstance(configured, Mapping):
                from .batch import sso_stochastic_options

                selected_options = cast(
                    BoxSsoOptions,
                    sso_stochastic_options("box", configured),
                )
        self.optimization = optimize_box(
            self.domain.effective_evaluator(),
            self.domain.solution_box,
            self.domain.design_space,
            options=selected_options,
            rng=rng,
        )
        self.domain.set_solution_box(self.optimization.candidate_box)
        return self.optimization

    def export_npz(self, filename: str | Path) -> Path:
        """Save bounds, projections, evaluation data, and optimization data.

        The archive retains everything needed to reconstruct the session's plots
        and classification without a display, in one compressed NumPy file.

        Parameters
        ----------
        filename : str | Path
            Input or output path.

        Returns
        -------
        Path
            Path of the compressed NumPy archive written to disk.
        """

        path = Path(filename)
        data: dict[str, object] = {
            "design_space": self.domain.design_space.as_array(),
            "solution_box": self.domain.solution_box.as_array(),
            "qoi_limits": self.domain.get_quantities_of_interest_limits(),
            "qoi_active": self.domain.get_quantities_of_interest_active_status(),
            "design_variable_names": np.asarray(self.domain.get_design_variable_names()),
            "qoi_names": np.asarray(self.domain.get_quantities_of_interest_names()),
        }
        for index, projection in enumerate(self.projections):
            data[f"projection_{index}_dimensions"] = np.asarray(projection.dimensions)
            data[f"projection_{index}_samples"] = projection.samples
            data[f"projection_{index}_score"] = projection.score
            data[f"projection_{index}_is_good"] = projection.is_good
            data[f"projection_{index}_is_feasible"] = projection.is_feasible
            data[f"projection_{index}_requirement_violated"] = projection.requirement_violated
            if index < len(self.evaluation_data):
                evaluation = self.evaluation_data[index]
                performance = getattr(evaluation, "performance_deficit", None)
                physical = getattr(evaluation, "physical_feasibility_deficit", None)
                if performance is not None:
                    data[f"projection_{index}_performance_deficit"] = np.asarray(performance)
                if physical is not None:
                    data[f"projection_{index}_physical_feasibility_deficit"] = np.asarray(physical)
        if self.optimization is not None:
            data.update(self._optimization_arrays())
        save_archive = cast(Callable[..., None], np.savez_compressed)
        save_archive(path, **cast(dict[str, Any], data))
        return path

    def _optimization_arrays(self) -> dict[str, object]:
        """Flatten the retained box-optimization result into archive arrays.

        Returns
        -------
        dict[str, object]
            ``optimization_*`` entries covering the candidate box and, for
            each retained iteration, phase, growth rate, sample counts,
            candidate-space measures, purity, and (where retained) the
            pre-/post-trim boxes.
        """

        optimization = self.optimization
        if optimization is None:
            return {}
        iterations = optimization.iterations
        arrays: dict[str, object] = {
            "optimization_candidate_box": optimization.candidate_box.as_array(),
            "optimization_number_iterations": len(iterations),
        }
        if not iterations:
            return arrays
        arrays["optimization_phase"] = np.asarray([str(item.phase) for item in iterations])
        arrays["optimization_growth_rate"] = np.asarray([item.growth_rate for item in iterations])
        arrays["optimization_measure_before_trim"] = np.asarray(
            [item.measure_before_trim for item in iterations]
        )
        arrays["optimization_measure_after_trim"] = np.asarray(
            [item.measure_after_trim for item in iterations]
        )
        arrays["optimization_purity"] = np.asarray([item.purity for item in iterations])
        arrays["optimization_number_evaluated_samples"] = np.asarray(
            [item.number_evaluated_samples for item in iterations]
        )
        arrays["optimization_number_good_designs"] = np.asarray(
            [item.number_good_designs for item in iterations]
        )
        arrays["optimization_number_physically_feasible_designs"] = np.asarray(
            [item.number_physically_feasible_designs for item in iterations]
        )
        arrays["optimization_number_acceptable_and_useful_designs"] = np.asarray(
            [item.number_acceptable_and_useful_designs for item in iterations]
        )
        for index, item in enumerate(iterations):
            if item.box_before_trim is not None:
                arrays[f"optimization_iteration_{index}_box_before_trim"] = (
                    item.box_before_trim.as_array()
                )
            if item.box_after_trim is not None:
                arrays[f"optimization_iteration_{index}_box_after_trim"] = (
                    item.box_after_trim.as_array()
                )
        return arrays

    def export_results_table(self, filename: str | Path) -> Path:
        """Write a tabular design-sample results export as a CSV file.

        The file has one row per evaluated sample, with design-variable columns,
        one performance-deficit column per quantity of interest (the domain retains
        only deficits), and a trailing ``Good``/``Bad`` classification column. Rows
        from every evaluated projection are concatenated in projection order.
        ``.xlsx`` is not produced because the package has no workbook writer;
        see ``designopt.core.io`` for the read-only workbook support.

        Parameters
        ----------
        filename : str | Path
            Output ``.csv`` path.

        Returns
        -------
        Path
            Path of the CSV file written to disk.

        Raises
        ------
        RuntimeError
            If no projections have been evaluated yet.
        """

        if not self.projections:
            raise RuntimeError(
                "export_results_table requires evaluated projections; "
                "call evaluate_projections first"
            )
        variable_names = self.domain.get_design_variable_names()
        quantity_names = self.domain.get_quantities_of_interest_names()
        header = [
            *variable_names,
            *(f"deficit_{name}" for name in quantity_names),
            "classification",
        ]
        path = Path(filename)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for index, projection in enumerate(self.projections):
                deficit = None
                if index < len(self.evaluation_data):
                    deficit = getattr(self.evaluation_data[index], "performance_deficit", None)
                deficit_array = (
                    np.zeros((projection.samples.shape[0], 0))
                    if deficit is None
                    else np.asarray(deficit)
                )
                for row_index in range(projection.samples.shape[0]):
                    classification = "Good" if bool(projection.is_good[row_index]) else "Bad"
                    row = [
                        *projection.samples[row_index].tolist(),
                        *deficit_array[row_index].tolist(),
                        classification,
                    ]
                    writer.writerow(row)
        return path

    def _sample(
        self,
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Generate or validate internal sampling sample data."""
        sampler = self.domain.sampling_method
        if sampler is None:
            return rng.uniform(box.lower, box.upper, (count, box.dimension))
        raw = sampler(box, count, rng, **dict(self.domain.sampling_options))
        samples = np.asarray(raw, dtype=float)
        if samples.shape != (count, box.dimension) or np.any(~np.isfinite(samples)):
            raise ValueError("sampling_method must return a finite count-by-dimension array")
        if np.any(samples < box.lower) or np.any(samples > box.upper):
            raise ValueError("sampling_method returned samples outside the projection box")
        return samples


def parse_xray_workbook(
    filename: str | Path,
    domain_configuration: XRayDomain | None = None,
    gui_runtime_state: XRaySession | None = None,
    *,
    evaluator: Evaluator | None = None,
) -> tuple[XRayDomain, XRaySession]:
    """Parse the Box X-Ray five-sheet ``.xlsx`` workbook.

    The ``excel`` optional dependency supplies the workbook reader.  Explicit
    color text, packed Excel colors, and direct RGB cell fills are supported;
    no Excel installation or Windows COM automation is required.  Existing
    domain and runtime objects retain identity and are updated only after the
    complete workbook validates successfully.

    Parameters
    ----------
    filename : str | Path
        Input or output path.
    domain_configuration : XRayDomain | None
        Structured domain configuration consumed by ``parse_xray_workbook``.
    gui_runtime_state : XRaySession | None
        Structured gui runtime state consumed by ``parse_xray_workbook``.
    evaluator : Evaluator | None
        Evaluator or callable following the sample-major evaluation contract.

    Returns
    -------
    tuple[XRayDomain, XRaySession]
        X-Ray domain reconstructed from the workbook configuration.
    """

    path = _xlsx_path(filename)
    sheets = _read_workbook(path)
    variables = _variables_from_rows(sheets["Design Variables"])
    parameters = _parameters_from_rows(sheets["Constant Parameters"])
    quantities = _quantities_from_rows(sheets["Quantities of Interest"])
    raw_pairs = _pairs_from_rows(sheets["Desired Plots"])
    options = _options_from_rows(sheets["Other Options"])

    if domain_configuration is None:
        parsed = XRayDomain(evaluator=evaluator)
    elif not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain or None")
    else:
        parsed = replace(domain_configuration)
        if evaluator is not None:
            parsed.evaluator = evaluator
    parsed.set_design_variables(variables)
    parsed.set_quantities_of_interest(quantities)
    parsed.set_system_parameters(parameters)
    parsed.set_plot_desired_pairs(raw_pairs)
    parsed.configure(options)

    if domain_configuration is None:
        domain = parsed
    else:
        domain_configuration._copy_from(parsed)
        domain = domain_configuration
    if gui_runtime_state is None:
        runtime = XRaySession(domain)
    elif not isinstance(gui_runtime_state, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    else:
        gui_runtime_state.reset_for_new_domain(domain)
        runtime = gui_runtime_state
    return domain, runtime


def _normalize_variables(
    values: Sequence[DesignVariable | Mapping[str, object]],
) -> tuple[DesignVariable, ...]:
    """Normalize variables to the internal immutable representation."""
    result = tuple(
        value if isinstance(value, DesignVariable) else _variable_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "design-variable")
    return result


def _normalize_quantities(
    values: Sequence[QuantityOfInterest | Mapping[str, object]],
) -> tuple[QuantityOfInterest, ...]:
    """Normalize quantities to the internal immutable representation."""
    result = tuple(
        value if isinstance(value, QuantityOfInterest) else _quantity_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "quantity-of-interest")
    return result


def _normalize_parameters(
    values: Sequence[DesignParameter | Mapping[str, object]],
) -> tuple[DesignParameter, ...]:
    """Normalize parameters to the internal immutable representation."""
    result = tuple(
        value if isinstance(value, DesignParameter) else _parameter_from_mapping(value)
        for value in values
    )
    _validate_unique_names((item.name for item in result), "design-parameter")
    return result


def _validate_unique_names(names: Iterable[str], kind: str) -> None:
    """Validate unique names and raise on contract violations."""
    sequence = tuple(names)
    if len(sequence) != len(set(sequence)):
        raise ValueError(f"{kind} names must be unique")


def _normalize_pairs(
    raw_pairs: object | None,
    variables: tuple[DesignVariable, ...],
) -> tuple[tuple[int, int], ...]:
    """Normalize pairs to the internal immutable representation."""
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
            result.append((indices[0], indices[1]))
        return tuple(result)
    raise TypeError("desired pairs must be a sequence, array, or None")


def _mapping_value(mapping: Mapping[str, object], *names: str, default: object = "") -> object:
    """Return normalized mapping value data."""
    normalized = {re.sub(r"[^a-z0-9]", "", key.casefold()): value for key, value in mapping.items()}
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.casefold())
        if key in normalized:
            return normalized[key]
    return default


def _variable_from_mapping(value: Mapping[str, object]) -> DesignVariable:
    """Construct a design-variable record from one workbook row mapping."""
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
    """Construct a quantity-of-interest record from one workbook row mapping."""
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
    """Construct a design-parameter record from one workbook row mapping."""
    return DesignParameter(
        _text(_mapping_value(value, "name", "VariableName")),
        _finite_float(_mapping_value(value, "value"), "value"),
        _optional_text(_mapping_value(value, "display_name", "DisplayName")),
        _text(_mapping_value(value, "description")),
        _text(_mapping_value(value, "unit")),
    )


def _indices(indices: object | None, size: int, kind: str) -> tuple[int, ...]:
    """Normalize optional selectors to validated zero-based indices."""
    selected = _indices_or_none(indices, size, kind)
    return tuple(range(size)) if selected is None else selected


def _indices_or_none(indices: object | None, size: int, kind: str) -> tuple[int, ...] | None:
    """Normalize optional selectors to validated zero-based indices."""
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
    """Coerce and validate numeric updates as a numeric value."""
    array = np.asarray(values, dtype=float)
    array = np.repeat(array.reshape(1), count) if array.ndim == 0 else array.reshape(-1)
    if array.size != count or np.any(np.isnan(array)) or (finite and np.any(~np.isfinite(array))):
        qualifier = "finite " if finite else ""
        raise ValueError(f"update must contain one {qualifier}real value per selected entry")
    return array


def _select_columns(values: FloatArray, indices: object | None) -> FloatArray:
    """Select columns using validated indices or policy options."""
    selected = _indices_or_none(indices, values.shape[1], "column")
    return values if selected is None else values[:, np.asarray(selected)]


def _select_tuple[T](values: tuple[T, ...], indices: object | None, kind: str) -> tuple[T, ...]:
    """Select tuple using validated indices or policy options."""
    selected = _indices_or_none(indices, len(values), kind)
    return values if selected is None else tuple(values[index] for index in selected)


def _box_from_array(value: object) -> Box:
    """Normalize or compute internal box from array data."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("box bounds must be a 2-by-dimension array")
    return Box(array[0], array[1])


def _positive_integer(value: object, name: str) -> int:
    """Coerce a scalar positive integer while rejecting Boolean values."""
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
    """Coerce and validate finite float as a numeric value."""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _real_float(value: object, name: str) -> float:
    """Coerce and validate real float as a numeric value."""
    if isinstance(value, bool) or not isinstance(value, Real) or np.isnan(float(value)):
        raise ValueError(f"{name} must be a non-NaN real scalar")
    return float(value)


def _text(value: object) -> str:
    """Normalize a workbook cell to its textual representation."""
    return "" if value is None else str(value)


def _optional_text(value: object) -> str | None:
    """Normalize a workbook cell to its textual representation."""
    text = _text(value)
    return text if text else None


def _name_value_mapping(value: object, name: str) -> dict[str, object]:
    """Normalize a workbook option payload to a string-keyed mapping."""
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = tuple(value)
        if all(
            isinstance(row, Sequence)
            and not isinstance(row, (str, bytes))
            and len(row) == 2
            and isinstance(row[0], str)
            for row in sequence
        ):
            return {str(row[0]): row[1] for row in cast(tuple[Sequence[object], ...], sequence)}
        if len(sequence) % 2 == 0 and all(isinstance(key, str) for key in sequence[::2]):
            return {str(key): item for key, item in zip(sequence[::2], sequence[1::2], strict=True)}
    raise TypeError(f"{name} must be a mapping or a sequence of name/value pairs")


def _python_keyword(name: str) -> str:
    """Translate python keyword to the corresponding Python convention."""
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", name).replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", text).casefold()


_MATPLOTLIB_OPTION_ALIASES = {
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
    """Translate matplotlib options to the corresponding Python convention."""
    return {
        _MATPLOTLIB_OPTION_ALIASES.get(
            re.sub(r"[^a-z0-9]", "", name.casefold()),
            _python_keyword(name),
        ): value
        for name, value in options.items()
    }


def _xlsx_path(filename: str | Path) -> Path:
    """Validate and normalize an Excel workbook path."""
    if not isinstance(filename, (str, Path)):
        raise TypeError("filename must be a path or string")
    path = Path(filename)
    if path.suffix == "":
        path = path.with_suffix(".xlsx")
    elif path.suffix.casefold() != ".xlsx":
        raise ValueError("Box X-Ray input must be an .xlsx workbook")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


_SHEET_NAMES = (
    "Design Variables",
    "Constant Parameters",
    "Quantities of Interest",
    "Desired Plots",
    "Other Options",
)


type _WorkbookRow = tuple[dict[str, object], dict[str, object]]


@dataclass(frozen=True, slots=True)
class _WorksheetData:
    """Store worksheet values and cell-style metadata used during workbook parsing."""

    headers: frozenset[str]
    rows: tuple[_WorkbookRow, ...]
    theme_colors: tuple[str, ...] = ()


def _read_workbook(path: Path) -> dict[str, _WorksheetData]:
    """Read and normalize workbook."""
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designopt-sso[io]'"
        ) from error
    workbook = cast(Any, load_workbook(path, read_only=False, data_only=True))
    try:
        missing = [name for name in _SHEET_NAMES if name not in workbook.sheetnames]
        if missing:
            raise ValueError(f"Box X-Ray workbook is missing sheets: {', '.join(missing)}")
        theme_colors = _theme_colors(getattr(workbook, "loaded_theme", None))
        return {name: _worksheet_rows(workbook[name], theme_colors) for name in _SHEET_NAMES}
    finally:
        workbook.close()


def _worksheet_rows(
    worksheet: object,
    theme_colors: tuple[str, ...] = (),
) -> _WorksheetData:
    """Extract worksheet rows metadata from the workbook representation."""
    sheet = cast(Any, worksheet)
    rows = list(sheet.iter_rows())
    if not rows:
        return _WorksheetData(frozenset(), (), theme_colors)
    headers = [_canonical_header(cell.value) for cell in rows[0]]
    output: list[_WorkbookRow] = []
    for cells in rows[1:]:
        values = {
            header: cell.value for header, cell in zip(headers, cells, strict=False) if header
        }
        if not any(not _is_empty(value) for value in values.values()):
            continue
        cell_map = {header: cell for header, cell in zip(headers, cells, strict=False) if header}
        output.append((values, cell_map))
    return _WorksheetData(
        frozenset(header for header in headers if header),
        tuple(output),
        theme_colors,
    )


def _canonical_header(value: object) -> str:
    """Return the canonical header representation."""
    return re.sub(r"[^a-z0-9]", "", _text(value).casefold())


def _require_headers(
    data: _WorksheetData,
    required: Sequence[str],
    sheet: str,
) -> None:
    """Require valid headers before continuing."""
    missing = [name for name in required if name not in data.headers]
    if missing:
        raise ValueError(f"{sheet} sheet is missing columns: {', '.join(missing)}")


def _variables_from_rows(
    data: _WorksheetData,
) -> tuple[DesignVariable, ...]:
    """Parse variables records from worksheet rows."""
    required = (
        "variablename",
        "displayname",
        "description",
        "unit",
        "designspacelowerbound",
        "designspaceupperbound",
        "solutionboxlowerbound",
        "solutionboxupperbound",
    )
    _require_headers(data, required, "Design Variables")
    output: list[DesignVariable] = []
    for index, (row, _) in enumerate(data.rows, start=2):
        name = _text(row.get("variablename"))
        lower = _numeric_entry(row.get("designspacelowerbound"))
        upper = _numeric_entry(row.get("designspaceupperbound"))
        if not name or np.isnan(lower) or np.isnan(upper):
            raise ValueError(f"design variable in workbook row {index} requires a name and bounds")
        box_lower = _numeric_entry(row.get("solutionboxlowerbound"))
        box_upper = _numeric_entry(row.get("solutionboxupperbound"))
        midpoint = (lower + upper) / 2
        quarter = (upper - lower) / 4
        output.append(
            DesignVariable(
                name,
                lower,
                upper,
                midpoint - quarter if np.isnan(box_lower) else box_lower,
                midpoint + quarter if np.isnan(box_upper) else box_upper,
                _optional_text(row.get("displayname")),
                _text(row.get("description")),
                _text(row.get("unit")),
            )
        )
    if not output:
        raise ValueError("Design Variables sheet must define at least one variable")
    return tuple(output)


def _parameters_from_rows(
    data: _WorksheetData,
) -> tuple[DesignParameter, ...]:
    """Parse parameters records from worksheet rows."""
    required = ("variablename", "displayname", "description", "unit", "value")
    _require_headers(data, required, "Constant Parameters")
    return tuple(
        DesignParameter(
            _text(row.get("variablename")),
            _numeric_entry(row.get("value")),
            _optional_text(row.get("displayname")),
            _text(row.get("description")),
            _text(row.get("unit")),
        )
        for row, _ in data.rows
    )


def _quantities_from_rows(
    data: _WorksheetData,
) -> tuple[QuantityOfInterest, ...]:
    """Parse quantities records from worksheet rows."""
    required = (
        "variablename",
        "displayname",
        "description",
        "unit",
        "criticallowervalue",
        "criticaluppervalue",
        "textwhenviolated",
        "colorofpointswhereviolated",
    )
    _require_headers(data, required, "Quantities of Interest")
    output: list[QuantityOfInterest] = []
    for index, (row, cells) in enumerate(data.rows, start=2):
        name = _text(row.get("variablename"))
        if not name:
            raise ValueError(f"quantity of interest in workbook row {index} requires a name")
        lower = _numeric_entry(row.get("criticallowervalue"))
        upper = _numeric_entry(row.get("criticaluppervalue"))
        lower = -np.inf if np.isnan(lower) else lower
        upper = np.inf if np.isnan(upper) else upper
        color = _workbook_color(row, cells, data.theme_colors)
        output.append(
            QuantityOfInterest(
                name,
                lower,
                upper,
                True,
                _optional_text(row.get("displayname")),
                _text(row.get("description")),
                _text(row.get("unit")),
                color,
                _text(row.get("textwhenviolated")),
            )
        )
    return tuple(output)


def _pairs_from_rows(
    data: _WorksheetData,
) -> tuple[tuple[str, str], ...]:
    """Parse pairs records from worksheet rows."""
    required = ("designvariablexaxis", "designvariableyaxis")
    _require_headers(data, required, "Desired Plots")
    return tuple(
        (_text(row.get("designvariablexaxis")), _text(row.get("designvariableyaxis")))
        for row, _ in data.rows
    )


def _options_from_rows(
    data: _WorksheetData,
) -> dict[str, object]:
    """Parse options records from worksheet rows."""
    required = ("description", "value")
    _require_headers(data, required, "Other Options")
    return {
        _text(row.get("description")): parse_spreadsheet_value(row.get("value"))
        for row, _ in data.rows
        if _text(row.get("description"))
    }


def _numeric_entry(value: object) -> float:
    """Coerce and validate numeric entry as a numeric value."""
    if _is_empty(value):
        return np.nan
    if isinstance(value, bool):
        raise ValueError("numeric workbook entries cannot be logical values")
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", "."))
        except ValueError as error:
            raise ValueError(f"invalid numeric workbook entry {value!r}") from error
    raise ValueError(f"invalid numeric workbook entry {value!r}")


def _is_empty(value: object) -> bool:
    """Return whether a workbook cell is absent or blank."""
    return value is None or (isinstance(value, str) and not value.strip())


def _workbook_color(
    row: Mapping[str, object],
    cells: Mapping[str, object],
    theme_colors: tuple[str, ...],
) -> tuple[float, float, float]:
    """Extract workbook color metadata from the workbook representation."""
    explicit = row.get("colorofpointswhereviolated")
    if not _is_empty(explicit):
        if isinstance(explicit, str):
            parsed = parse_spreadsheet_value(explicit)
            if isinstance(parsed, np.ndarray) and parsed.size == 3:
                color = np.asarray(parsed, dtype=float).reshape(3)
            else:
                color = convert_color_name_or_hexcode_to_rgb(explicit)[0]
        else:
            color = np.asarray(explicit, dtype=float).reshape(3)
        return cast(tuple[float, float, float], tuple(float(item) for item in color))
    background = row.get("colorofpointswhereviolatedbackground")
    if not _is_empty(background):
        color = convert_base10hexcode_to_rgb(int(_numeric_entry(background))).reshape(-1, 3)[0]
        return cast(tuple[float, float, float], tuple(float(item) for item in color))
    fill_color = _cell_fill_rgb(
        cells.get("colorofpointswhereviolated"),
        theme_colors,
    )
    return (1.0, 0.0, 0.0) if fill_color is None else fill_color


def _cell_fill_rgb(
    cell: object | None,
    theme_colors: tuple[str, ...],
) -> tuple[float, float, float] | None:
    """Extract cell fill rgb metadata from the workbook representation."""
    if cell is None:
        return None
    source = cast(Any, cell)
    fill = source.fill
    if fill is None or fill.fill_type is None:
        return None
    color = fill.fgColor
    if color.type == "rgb" and color.rgb:
        text = str(color.rgb)
        text = text[-6:]
        rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    if color.type == "indexed" and color.indexed is not None:
        try:
            from openpyxl.styles.colors import COLOR_INDEX

            text = str(COLOR_INDEX[int(color.indexed)])[-6:]
            rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
            return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
        except (ImportError, IndexError, TypeError, ValueError):
            return None
    if color.type == "theme" and color.theme is not None:
        try:
            text = theme_colors[int(color.theme)]
        except (IndexError, TypeError, ValueError):
            return None
        rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
        tint = float(color.tint or 0.0)
        if tint:
            rgb = _apply_excel_tint(rgb, tint)
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    return None


def _theme_colors(raw_theme: object) -> tuple[str, ...]:
    """Extract theme colors metadata from the workbook representation."""
    if raw_theme is None:
        return ()
    if isinstance(raw_theme, str):
        source = raw_theme.encode()
    elif isinstance(raw_theme, bytes):
        source = raw_theme
    else:
        return ()
    try:
        root = ElementTree.fromstring(source)
    except ElementTree.ParseError:
        return ()
    namespace = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    scheme = root.find(".//a:clrScheme", namespace)
    if scheme is None:
        return ()
    output: list[str] = []
    for entry in scheme:
        color = next(iter(entry), None)
        if color is None:
            continue
        value = color.attrib.get("lastClr", color.attrib.get("val"))
        if value is not None and re.fullmatch(r"[0-9A-Fa-f]{6}", value):
            output.append(value)
    return tuple(output)


def _apply_excel_tint(rgb: FloatArray, tint: float) -> FloatArray:
    """Apply Excel's HLS luminance tint convention to one RGB row."""

    red, green, blue = (float(item) for item in rgb)
    hue, luminance, saturation = rgb_to_hls(red, green, blue)
    luminance = luminance * (1.0 + tint) if tint < 0 else luminance * (1.0 - tint) + tint
    return np.asarray(hls_to_rgb(hue, luminance, saturation), dtype=float)
