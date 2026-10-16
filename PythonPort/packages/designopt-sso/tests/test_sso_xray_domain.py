"""Test Box X-Ray domain records, configuration updates, and resource limits.

A Box X-Ray domain holds design variables, quantities of interest (QOIs), parameters, and plot
options. An update validates the complete request before it changes the domain, so an invalid
request leaves the domain and its revision unchanged.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designopt.sso.xray as facade
from designopt.sso import (
    Box,
    DesignEvaluation,
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
)
from designopt.sso.evaluation import MeasureDeficitOptions


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _unit_variables(count: int = 2) -> tuple[DesignVariable, ...]:
    """Construct independent unit-interval variables with a smaller initial box."""
    return tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(count))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _mutable_domain() -> XRayDomain:
    """Build independent variables, requirements and parameters for changes tests."""
    return XRayDomain(
        lambda samples, *parameters: np.zeros((len(samples), 2)),
        _variables(),
        (
            QuantityOfInterest("q1", -1, 1, violation_text="q1 bad"),
            QuantityOfInterest("q2", -2, 2, violation_color=(0, 0, 1)),
        ),
        (DesignParameter("p", 3, description="constant", unit="s"),),
    )


def _bounded_domain() -> XRayDomain:
    """Provide unequal bounds so indexed updates and selections remain observable."""
    return XRayDomain(
        variables=(DesignVariable("x", 0, 10, 2, 8), DesignVariable("y", -10, 20, -2, 12)),
        quantities_of_interest=(
            QuantityOfInterest("load", 0, 10),
            QuantityOfInterest("mass", 1, 20),
        ),
    )


def _two_row_domain(evaluator: object, **options: object) -> XRayDomain:
    """Build a two-row, two-variable model with one declared quantity."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Build a controlled small raw-measure domain."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def test_xray_records_survive_pickle_round_trip() -> None:
    """Restored records equal the originals and are the classes that the public module exports.

    Python pickle saves object data with references to their defining modules. This conversion to
    saved data is serialization.
    """
    variable = facade.DesignVariable("x", -1.0, 1.0, -0.25, 0.25)
    restored = pickle.loads(pickle.dumps(variable))
    assert restored == variable
    assert type(restored) is facade.DesignVariable
    plan = facade.XRayWorkPlan(((0, 1),), 2, 2, 2, 1, 128, 2, 256)
    assert pickle.loads(pickle.dumps(plan)) == plan
    optimization_plan = facade.XRayOptimizationWorkPlan(1, 2, 30, 10, 4_096)
    assert pickle.loads(pickle.dumps(optimization_plan)) == optimization_plan


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_parameter_records_require_finite_values(value: float) -> None:
    """Direct parameter records obey the same finite input and result rules as updates."""
    with pytest.raises(ValueError, match="design-parameter"):
        DesignParameter("p", value)


@pytest.mark.parametrize(
    "bound, expected", [("lower", 0.0), ("upper", 1.0), ("box_lower", 0.2), ("box_upper", 0.8)]
)
def test_variable_scalar_buffers_cannot_change_geometry(bound: str, expected: float) -> None:
    """Accepted zero-dimensional bounds become owning read-only Python numbers."""
    source = np.array(expected)
    values = {"lower": 0.0, "upper": 1.0, "box_lower": 0.2, "box_upper": 0.8, bound: source}
    record = DesignVariable("x", **values)
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(expected)


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_qoi_scalar_buffers_cannot_change_requirement_limits(bound: str) -> None:
    """Accepted scalar buffers cannot change future labels behind a read-only record."""
    source = np.array(0.5)
    record = QuantityOfInterest("q", **{bound: source})
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(0.5)


def test_parameter_scalar_buffers_cannot_change_parameter_values() -> None:
    """Changing the caller's scalar buffer cannot alter the stored design parameter."""
    parameter_source = np.array(2.0)
    parameter = DesignParameter("p", parameter_source)
    parameter_source[...] = 4.0
    assert parameter.value == pytest.approx(2.0)


def test_subclass_defaults_cannot_raise_resource_limits_without_confirmation() -> None:
    """Changing a Python record-field default still requires a trusted output override."""
    base_limit = XRayResourceLimits().maximum_output_rows

    @dataclass(frozen=True)
    class RaisedOutputDefaults(XRayResourceLimits):
        """Represent a caller specializing the default output budget."""

        maximum_output_rows: int = base_limit + 1

    with pytest.raises(ValueError, match="override"):
        RaisedOutputDefaults()


def test_xray_limit_increases_require_reviewed_overrides() -> None:
    """Advanced increases need the exact confirmation and remain capped."""

    with pytest.raises(ValueError, match="trusted advanced override"):
        XRayResourceLimits(maximum_pairs=513)
    with pytest.raises(ValueError, match="confirmation text"):
        XRayResourceLimits().with_trusted_advanced_override(
            {"maximum_pairs": 513},
            confirmation="yes",
        )
    raised = XRayResourceLimits().with_trusted_advanced_override(
        {"maximum_pairs": 513},
        confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
    )
    assert raised.maximum_pairs == 513
    with pytest.raises(ValueError, match="explicit destination"):
        raised.with_trusted_advanced_override(
            {"maximum_output_rows": 2_000_001},
            confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
        )
    with pytest.raises(ValueError, match="absolute cap"):
        raised.with_trusted_advanced_override(
            {"maximum_wall_time_seconds": 100_000.0},
            confirmation=XRayResourceLimits.TRUSTED_ADVANCED_CONFIRMATION,
        )


@pytest.mark.parametrize(
    ("selector", "error"),
    [
        ([0, 0], ValueError),
        ([-1], ValueError),
        ([2], ValueError),
        ([True], TypeError),
        ([0.5], TypeError),
    ],
)
def test_bound_updates_reject_invalid_selectors_without_mutation(
    selector: object, error: type[Exception]
) -> None:
    """Invalid selectors cannot partially change either solution-box endpoint."""
    domain = _bounded_domain()
    before, revision = domain.get_design_box(), domain.revision
    with pytest.raises(error, match="indices"):
        domain.update_design_box_lower_bounds(3, selector)
    np.testing.assert_allclose(domain.get_design_box(), before)
    assert domain.revision == revision


@pytest.mark.parametrize(
    ("method", "attribute", "value", "invalid"),
    [
        ("update_design_box_lower_bounds", "box_lower", 3.0, 9.0),
        ("update_design_box_upper_bounds", "box_upper", 7.0, 1.0),
        ("update_design_space_lower_bounds", "lower", -1.0, 3.0),
        ("update_design_space_upper_bounds", "upper", 11.0, 7.0),
    ],
)
def test_variable_bound_updates_are_indexed_and_atomic(
    method: str, attribute: str, value: float, invalid: float
) -> None:
    """All four public setters preserve unselected variables and reject partial updates."""
    domain = XRayDomain(
        variables=tuple(DesignVariable(name, 0.0, 10.0, 2.0, 8.0) for name in ("a", "b", "c"))
    )
    original = domain.variables
    setter = getattr(domain, method)
    setter([value, value + 0.5], [2, 0])
    assert getattr(domain.variables[2], attribute) == pytest.approx(value)
    assert getattr(domain.variables[0], attribute) == pytest.approx(value + 0.5)
    assert domain.variables[1] == original[1]
    prior, revision = domain.variables, domain.revision
    with pytest.raises(ValueError, match="bound"):
        setter([value, invalid], [2, 0])
    assert domain.variables == prior
    assert domain.revision == revision
    with pytest.raises(ValueError, match="finite"):
        setter(np.nan)
    assert domain.variables == prior
    setter(value)
    np.testing.assert_allclose(
        [getattr(variable, attribute) for variable in domain.variables],
        [value, value, value],
        atol=1e-12,
    )


def test_domain_bounds_updates_are_atomic_and_preserve_variable_metadata() -> None:
    """Bound setters retain their selected coordinate and reject an invalid box atomically."""
    domain = _mutable_domain()
    assert domain.get_plot_desired_pairs() == ((0, 1),)
    assert domain.get_design_variable_display_names() == ("x", "Y")
    assert_allclose(domain.get_design_box(), [[2, -0.5], [8, 0.5]])

    domain.update_design_box_lower_bounds([3, -0.25])
    domain.update_design_box_upper_bounds(0.75, 1)
    domain.update_design_space_lower_bounds(-2, 1)
    domain.update_design_space_upper_bounds(2, 1)
    assert_allclose(domain.get_design_box(), [[3, -0.25], [8, 0.75]])
    assert_allclose(domain.get_design_space(), [[0, -2], [10, 2]])
    before = domain.get_design_box().copy()
    with pytest.raises(ValueError):
        domain.update_design_box_lower_bounds([9, 2])
    assert_allclose(domain.get_design_box(), before)


def test_solution_box_copy_and_column_selection_preserve_source() -> None:
    """A copied box changes only the copy and selectors retain caller column order."""
    domain = _bounded_domain()
    copied = domain.with_solution_box([[3, -1], [7, 11]])
    np.testing.assert_allclose(copied.get_design_box([1, 0]), [[-1, 3], [11, 7]])
    np.testing.assert_allclose(domain.get_design_box(), [[2, -2], [8, 12]])
    np.testing.assert_allclose(copied.get_design_space([1]), [[-10], [20]])
    with pytest.raises(ValueError, match="dimension"):
        domain.set_solution_box([[1], [2]])
    with pytest.raises(ValueError, match="2-by"):
        domain.set_solution_box([1, 2])
    np.testing.assert_allclose(domain.get_design_box(), [[2, -2], [8, 12]])


def test_invalid_solution_box_leaves_the_live_domain_unchanged() -> None:
    """A box outside the design space fails without a new revision; a valid box commits once."""
    domain = XRayDomain(variables=(DesignVariable("x", 0.0, 10.0, 2.0, 8.0),))
    original, revision = domain.variables, domain.revision
    with pytest.raises(ValueError, match="design space"):
        domain.set_solution_box(Box([-1.0], [7.0]))
    assert domain.variables == original
    assert domain.revision == revision
    domain.set_solution_box(Box([3.0], [7.0]))
    assert domain.variables[0].box_lower == pytest.approx(3.0)
    assert domain.variables[0].box_upper == pytest.approx(7.0)
    assert domain.revision > revision


@pytest.mark.parametrize(
    "method",
    ["update_quantities_of_interest_lower_limits", "update_quantities_of_interest_upper_limits"],
)
def test_quantity_limit_updates_allow_infinity_and_roll_back_invalid_batch(method: str) -> None:
    """Open quantity of interest (QOI) bounds are allowed while a reversed interval rejects the
    whole update.
    """
    domain = _bounded_domain()
    setter = getattr(domain, method)
    lower = method.endswith("lower_limits")
    setter(-np.inf if lower else np.inf, [1])
    expected = [[0, -np.inf], [10, 20]] if lower else [[0, 1], [10, np.inf]]
    np.testing.assert_allclose(domain.get_quantities_of_interest_limits(), expected)
    before, revision = domain.get_quantities_of_interest_limits(), domain.revision
    with pytest.raises(ValueError, match="limits"):
        setter([-1, 30] if lower else [11, -30], [0, 1])
    np.testing.assert_allclose(domain.get_quantities_of_interest_limits(), before)
    assert domain.revision == revision


def test_quantity_activation_and_colors_support_indexed_updates_atomically() -> None:
    """Disabled quantities have open effective limits; invalid colors or masks cannot commit."""
    domain = _bounded_domain()
    domain.update_quantities_of_interest_active_status(False, [1])
    np.testing.assert_allclose(domain.active_qoi_limits, [[0, -np.inf], [10, np.inf]])
    np.testing.assert_array_equal(
        domain.get_quantities_of_interest_active_status([1, 0]), [False, True]
    )
    domain.update_quantities_of_interest_active_status([False, True])
    domain.update_quantities_of_interest_color_when_violated([0.2, 0.4, 0.6], [1])
    np.testing.assert_allclose(
        domain.get_quantities_of_interest_colors_when_violated([1]), [[0.2, 0.4, 0.6]]
    )
    before, revision = domain.quantities_of_interest, domain.revision
    for colors in ([[0, 1]], [[0, 1, 0], [2, 0, 0]]):
        with pytest.raises(ValueError, match="RGB"):
            domain.update_quantities_of_interest_color_when_violated(colors)
        assert domain.quantities_of_interest == before
    with pytest.raises(TypeError, match="bool"):
        domain.update_quantities_of_interest_active_status([1, 0])
    assert domain.quantities_of_interest == before
    assert domain.revision == revision


def test_domain_requirement_updates_preserve_limits_activation_and_colors() -> None:
    """Requirement setters select one quantity and disable only its effective bounds."""
    domain = _mutable_domain()
    domain.update_quantities_of_interest_lower_limits(-4, 1)
    domain.update_quantities_of_interest_upper_limits(6, 1)
    domain.update_quantities_of_interest_active_status(False, 1)
    domain.update_quantities_of_interest_color_when_violated((0.1, 0.2, 0.3), 1)
    assert_allclose(domain.get_quantities_of_interest_limits(1), [[-4], [6]])
    np.testing.assert_array_equal(domain.get_quantities_of_interest_active_status(), [True, False])
    assert_allclose(domain.get_quantities_of_interest_colors_when_violated(1), [[0.1, 0.2, 0.3]])
    assert np.isneginf(domain.active_qoi_limits[0, 1])
    assert np.isposinf(domain.active_qoi_limits[1, 1])


def test_normalized_evaluator_numeric_limit_edits_fail_without_mutation() -> None:
    """Already-normalized deficits cannot infer new measure thresholds."""
    domain = XRayDomain(_Deficits(), _unit_variables(), (QuantityOfInterest("q", upper=1),))
    with pytest.raises(ValueError, match="normalized-deficit"):
        domain.update_quantities_of_interest_upper_limits(0.5)
    assert domain.quantities_of_interest[0].upper == pytest.approx(1)


def test_domain_parameter_updates_preserve_parameter_metadata() -> None:
    """A parameter value changes without losing its name or authored description."""
    domain = _mutable_domain()
    assert domain.get_design_parameters_names() == ("p",)
    assert domain.get_design_parameters_comment() == ("constant",)
    domain.update_design_parameters(4, 0)
    assert_allclose(domain.get_design_parameters(), [4])


def test_workbook_style_records_normalize_names_and_metadata() -> None:
    """Workbook variable records preserve caller names, units and box bounds."""
    domain = XRayDomain()
    domain.set_design_variables(
        [
            {
                "VariableName": "span",
                "DesignSpaceLowerBound": -2,
                "DesignSpaceUpperBound": 9,
                "BoxLowerBound": 0,
                "BoxUpperBound": 7,
                "DisplayName": None,
                "Unit": "m",
            },
            {
                "name": "width",
                "lower": 0,
                "upper": 5,
                "box_lower": 1,
                "box_upper": 4,
                "display_name": "Width",
                "unit": "cm",
            },
        ]
    )

    assert domain.get_design_variable_names() == ("span", "width")

    assert domain.get_design_variable_display_names() == ("span", "Width")

    assert domain.get_design_variable_units() == ("m", "cm")

    np.testing.assert_allclose(domain.get_design_box(), [[0, 1], [7, 4]])


def test_workbook_quantity_records_preserve_display_and_violation_metadata() -> None:
    """Quantity aliases preserve caller metadata and default display names."""
    domain = XRayDomain()
    domain.set_quantities_of_interest(
        [
            {
                "VariableName": "stress",
                "LowerLimit": 1,
                "UpperLimit": 8,
                "DisplayName": "Stress",
                "Unit": "Pa",
                "ViolatedText": "overload",
            },
            {"name": "mass", "active": False},
        ]
    )

    assert domain.get_quantities_of_interest_names() == ("stress", "mass")

    assert domain.get_quantities_of_interest_display_names() == ("Stress", "mass")

    assert domain.get_quantities_of_interest_units() == ("Pa", "")

    assert domain.get_quantities_of_interest_violated_text([0]) == ("overload",)


def test_workbook_parameter_records_preserve_metadata_and_updates() -> None:
    """Parameter aliases preserve units and descriptions during indexed updates."""
    domain = XRayDomain()
    domain.set_system_parameters(
        [
            {
                "VariableName": "gravity",
                "Value": 9.8,
                "DisplayName": "Gravity",
                "Description": "acceleration",
                "Unit": "m/s2",
            },
            {"name": "factor", "value": 2},
        ]
    )

    assert domain.get_design_parameters_names() == ("gravity", "factor")

    assert domain.get_design_parameters_display_names() == ("Gravity", "factor")

    assert domain.get_design_parameters_unit() == ("m/s2", "")

    assert domain.get_design_parameters_comment([1, 0]) == ("", "acceleration")

    domain.update_design_parameters([3, 10], [1, 0])

    np.testing.assert_allclose(domain.get_design_parameters([1, 0]), [3, 10])

    domain.update_design_parameters(None)

    assert domain.is_design_parameters_empty()


@pytest.mark.parametrize(
    "pairs", [None, np.empty((0, 2)), [("y", "x")], [{"DesignVariableName": ["y", "x"]}]]
)
def test_projection_pairs_normalize_names_and_empty_selection(pairs: object) -> None:
    """Name-based pairs retain orientation and empty selection means all combinations."""
    domain = _bounded_domain()
    domain.set_plot_desired_pairs(pairs)
    assert domain.get_plot_desired_pairs() == (
        ((0, 1),) if pairs is None or isinstance(pairs, np.ndarray) else ((1, 0),)
    )


@pytest.mark.parametrize(
    ("pairs", "error"),
    [
        ("xy", TypeError),
        (["xy"], TypeError),
        ([(0,)], ValueError),
        ([("missing", "x")], ValueError),
        ([(False, 1)], TypeError),
        ([(0, 0)], ValueError),
    ],
)
def test_invalid_projection_pairs_do_not_replace_existing_pairs(
    pairs: object, error: type[Exception]
) -> None:
    """Malformed or unknown variables leave the existing projection plan usable."""
    domain = _bounded_domain()
    with pytest.raises(error, match="pair"):
        domain.set_plot_desired_pairs(pairs)
    assert domain.get_plot_desired_pairs() == ((0, 1),)


@pytest.mark.parametrize("duplicate", [((0, 1), (0, 1)), (("x", "y"), (0, 1))])
def test_pair_update_rejects_duplicate_resolved_pairs_atomically(duplicate: object) -> None:
    """Named and indexed copies of one pair cannot duplicate work or overwrite axes."""
    domain = _two_row_domain(lambda samples: samples[:, :1])
    with pytest.raises(ValueError, match="duplicate"):
        domain.set_plot_desired_pairs(duplicate)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.plan_workload().sample_count == 2
    domain.set_plot_desired_pairs(((0, 1), (1, 0)))
    assert domain.desired_pairs == ((0, 1), (1, 0))


def test_replacing_variables_discards_pairs_that_no_longer_exist() -> None:
    """Shrinking the domain rebuilds formerly invalid projection pairs."""
    domain = _bounded_domain()
    domain.set_design_variables([DesignVariable("solo", -1, 1, 0, 0.5)])
    assert domain.get_plot_desired_pairs() == ()
    assert domain.plan_workload(7).sample_count == 0


@pytest.mark.parametrize(
    ("option", "value", "error", "token"),
    [
        ("Monitor", True, ValueError, "monitor"),
        ("Monitor", 1.5, ValueError, "monitor"),
        ("SamplingMethod", 4, TypeError, "sampling_method"),
        ("MarkerColorsCriterion", "unsupported", ValueError, "marker_colors_criterion"),
        ("PatchRelativeWidth", 0, ValueError, "patch_relative_width"),
        ("PatchAlpha", 2, ValueError, "patch_alpha"),
        ("PatchAlpha", np.nan, ValueError, "patch_alpha"),
        ("PlotOptionsGood", ["Color"], TypeError, "plot_options_good"),
        ("UnknownOption", 1, ValueError, "UnknownOption"),
    ],
)
def test_invalid_configuration_is_atomic(
    option: str, value: object, error: type[Exception], token: str
) -> None:
    """A valid earlier option is not committed when another configured value is invalid."""
    domain = _bounded_domain()
    before, revision = domain.monitor, domain.revision
    with pytest.raises(error, match=token):
        domain.configure({"Monitor": 3, option: value})
    assert domain.monitor == before
    assert domain.revision == revision


def test_configuration_normalizes_legacy_options_and_keyword_overrides() -> None:
    """Name/value options normalize to Python option keywords and explicit overrides win."""
    domain = _bounded_domain()
    domain.configure(
        {
            "Monitor": 2.0,
            "PlotOptionsGood": [["MarkerSize", 7], ["EdgeColor", "red"]],
            "SamplingOptions": ["SampleOffset", 3],
            "OptimizationOptions": ["custom", 4],
            "MarkerColorsCriterion": "WORST",
        },
        monitor=3,
    )
    assert domain.monitor == 3
    assert domain.plot_options_good["s"] == 7
    assert domain.plot_options_good["edgecolor"] == "red"
    assert domain.sampling_options["sample_offset"] == 3
    assert domain.optimization_options["custom"] == 4
    assert domain.marker_colors_criterion == "worst"


def test_domain_option_aliases_normalize_configuration() -> None:
    """CamelCase names and name/value lists reach the corresponding options."""
    domain = _mutable_domain()
    domain.update_points_per_figure(25)
    domain.configure(
        {
            "PlotOptionsGood": [["MarkerSize", 12], ["Alpha", 0.5]],
            "SamplingOptions": ["Candidate Fraction", 0.25],
            "OptimizationOptions": [["MaximumIterations", 3]],
        }
    )
    assert domain.number_samples_per_plot == 25
    assert domain.plot_options_good == {"s": 12, "alpha": 0.5}
    assert domain.sampling_options == {"candidate_fraction": 0.25}
    assert domain.optimization_options == {"MaximumIterations": 3}


@pytest.mark.parametrize("form", ["mapping", "pairs", "alternating"])
@pytest.mark.parametrize("option", ["sampling_options", "optimization_options"])
def test_every_option_input_form_owns_nested_values(form: str, option: str) -> None:
    """Caller changes and public in-place changes cannot rewrite model inputs."""
    source = {"nested": {"position": np.array([0.2, 0.4]), "schedule": [1, 2]}}
    value = (
        source
        if form == "mapping"
        else list(source.items())
        if form == "pairs"
        else ["nested", source["nested"]]
    )
    domain = _constant_measure_domain()
    domain.configure(**{option: value})
    source["nested"]["position"][0] = 0.9
    source["nested"]["schedule"][0] = 20
    installed = getattr(domain, option)
    np.testing.assert_allclose(installed["nested"]["position"], [0.2, 0.4], atol=1e-12)
    assert installed["nested"]["schedule"] == (1, 2)
    with pytest.raises(TypeError):
        installed["nested"] = {}
    with pytest.raises(TypeError):
        installed["nested"]["schedule"] = ()
    with pytest.raises(ValueError):
        installed["nested"]["position"][0] = 0.9


@pytest.mark.parametrize("automatic", [None, ""])
def test_automatic_sample_update_checks_proposed_work_and_retains_previous_count(
    automatic: object,
) -> None:
    """A small old count cannot admit an automatic count above the explicit sample limit."""
    domain = _two_row_domain(
        lambda samples: samples[:, :1],
        resource_limits=XRayResourceLimits(maximum_samples_per_plot=10),
    )
    with pytest.raises(ValueError, match="samples"):
        domain.update_points_per_figure(automatic)
    assert domain.number_samples_per_plot == 2
    assert domain.plan_workload().samples_per_pair == 2
    with pytest.raises(ValueError, match="samples"):
        domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot == 2


@pytest.mark.parametrize("route", ["update", "configure"])
def test_automatic_sample_count_plans_the_documented_default(route: str) -> None:
    """An admitted automatic setting plans 3000 rows per pair.

    The update method takes None, and the option interface takes an empty cell value.
    """
    domain = _bounded_domain()
    domain.update_points_per_figure(7)
    assert domain.plan_workload().sample_count == 7
    if route == "update":
        domain.update_points_per_figure(None)
    else:
        domain.configure(NumberOfSamplesPerPlot="")
    assert domain.number_samples_per_plot is None
    assert domain.plan_workload().samples_per_pair == 3000


def test_empty_domain_requires_variables_and_evaluator_for_dependent_operations() -> None:
    """An unconfigured domain rejects work that depends on missing definitions."""
    domain = XRayDomain()
    with pytest.raises(RuntimeError, match="variables"):
        domain.get_design_box()
    with pytest.raises(RuntimeError, match="evaluator"):
        domain.effective_evaluator()
    with pytest.raises(TypeError, match="resource_limits"):
        XRayDomain(resource_limits={})


def test_raw_function_mapping_receives_parameters_and_active_qoi_limits() -> None:
    """Pass the offset parameter and classify normalized raw responses against active limits.

    The mapping returns 3 and 5. Against upper limit four, division by four gives -0.25 and 0.25.
    Disabling that requirement neutralizes its deficit even when the raw response exceeds four.
    """
    calls: list[np.ndarray] = []

    def mapping(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        calls.append(parameters.copy())
        return (samples[:, 0] + parameters[0])[:, None]

    domain = XRayDomain(
        mapping,
        _variables(),
        (QuantityOfInterest("response", upper=4),),
        (DesignParameter("offset", 2),),
    )
    evaluation = domain.effective_evaluator().evaluate(np.array([[1.0, 0.0], [3.0, 0.0]]))
    assert_allclose(evaluation.performance_deficit[:, 0], [-0.25, 0.25])
    assert_allclose(calls[0], [2])

    domain.update_quantities_of_interest_active_status(False)
    disabled = domain.effective_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert disabled.performance_deficit[0, 0] <= 0


def test_raw_mapping_conversion_policies_and_physical_limits_are_domain_owned() -> None:
    """quantity of interest (QOI) edits rebuild raw measure conversion with the existing scoped
    policies.

    The initial upper-side margin is (0.25 - 0.5) / 2 = -0.125. Nonpositive margins
    divide by weight four, giving -0.03125. After the upper limit becomes 0.1,
    the positive normalized excess 0.075 multiplies by four, giving 0.3.
    The physical margin stays 0.75 - 1 = -0.25 with unit normalization and weight.
    """
    domain = _constant_measure_domain(
        performance_deficit_options=MeasureDeficitOptions(
            normalization_factor=2.0, weight_upper_limit=4.0
        ),
        physical_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        physical_lower=-np.inf,
        physical_upper=1.0,
    )
    domain.evaluator = lambda samples: (
        np.full((len(samples), 1), 0.25),
        np.full((len(samples), 1), 0.75),
    )
    evaluation = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    np.testing.assert_allclose(evaluation.performance_deficit, [[-0.03125]], atol=1e-12)
    np.testing.assert_allclose(evaluation.physical_feasibility_deficit, [[-0.25]], atol=1e-12)
    domain.update_quantities_of_interest_upper_limits(0.1)
    updated = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    np.testing.assert_allclose(updated.performance_deficit, [[0.3]], atol=1e-12)
    np.testing.assert_allclose(updated.physical_feasibility_deficit, [[-0.25]], atol=1e-12)
