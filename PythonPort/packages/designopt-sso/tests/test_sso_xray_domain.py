"""Test Box X-Ray domain records, configuration updates, and resource limits.

A Box X-Ray domain holds design variables, quantities of interest (QOIs), parameters, and plot
options. An update validates the complete request before it changes the domain, so an invalid
request leaves the domain and its revision unchanged.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designopt.sso.xray as facade
from designopt.core.geometry import Box
from designopt.sso.evaluation import MeasureDeficitOptions
from designopt.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
)


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _bounded_domain() -> XRayDomain:
    """Provide unequal bounds so that edits of one record stay observable."""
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
    plan = facade.XRayWorkPlan(((0, 1),), 2, 2, 2, 1)
    assert pickle.loads(pickle.dumps(plan)) == plan
    optimization_plan = facade.XRayOptimizationWorkPlan(1, 2, 30, 10)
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


def test_resource_limits_accept_a_raised_value_and_reject_a_nonpositive_one() -> None:
    """A caller sets a larger limit directly; zero is not a limit and raises."""
    assert XRayResourceLimits(maximum_sheets=17).maximum_sheets == 17
    with pytest.raises(ValueError, match="maximum_sheets"):
        XRayResourceLimits(maximum_sheets=0)


def test_variable_replacement_keeps_unedited_records_and_rejects_invalid_proposals() -> None:
    """An edited record replaces only its position; an invalid mapping changes nothing."""
    domain = XRayDomain(
        variables=tuple(DesignVariable(name, 0.0, 10.0, 2.0, 8.0) for name in ("a", "b", "c"))
    )
    original = domain.variables
    variables = list(original)
    variables[2] = replace(variables[2], lower=-1.0, box_upper=9.0)
    domain.set_design_variables(variables)
    assert (domain.variables[2].lower, domain.variables[2].box_upper) == (-1.0, 9.0)
    assert domain.variables[:2] == original[:2]
    prior, revision = domain.variables, domain.revision
    reversed_box = {"name": "d", "lower": 0, "upper": 10, "box_lower": 9, "box_upper": 1}
    with pytest.raises(ValueError, match="bound"):
        domain.set_design_variables([*variables, reversed_box])
    assert domain.variables == prior
    assert domain.revision == revision


def test_solution_box_edits_keep_variable_metadata_and_reject_boxes_outside_the_space() -> None:
    """A new solution box changes only the box bounds; an outside box changes nothing."""
    domain = XRayDomain(variables=_variables())
    domain.set_solution_box([[3, -0.25], [8, 0.75]])
    assert_allclose(domain.solution_box.as_array(), [[3, -0.25], [8, 0.75]])
    assert_allclose(domain.design_space.as_array(), [[0, -1], [10, 1]])
    assert (domain.variables[0].description, domain.variables[0].unit) == ("first", "m")
    assert domain.variables[1].display_name == "Y"
    before, revision = domain.solution_box.as_array(), domain.revision
    with pytest.raises(ValueError, match="design space"):
        domain.set_solution_box([[-1, -0.25], [8, 0.75]])
    assert_allclose(domain.solution_box.as_array(), before)
    assert domain.revision == revision


def test_solution_box_copy_changes_only_the_copy() -> None:
    """A copied box changes only the copy; malformed boxes leave the source unchanged."""
    domain = _bounded_domain()
    copied = domain.with_solution_box([[3, -1], [7, 11]])
    np.testing.assert_allclose(copied.solution_box.as_array(), [[3, -1], [7, 11]])
    np.testing.assert_allclose(domain.solution_box.as_array(), [[2, -2], [8, 12]])
    np.testing.assert_allclose(copied.design_space.as_array(), [[0, -10], [10, 20]])
    with pytest.raises(ValueError, match="dimension"):
        domain.set_solution_box([[1], [2]])
    with pytest.raises(ValueError, match="2-by"):
        domain.set_solution_box([1, 2])
    np.testing.assert_allclose(domain.solution_box.as_array(), [[2, -2], [8, 12]])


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


def test_quantity_replacement_accepts_open_limits_and_rejects_reversed_limits() -> None:
    """An infinite limit removes one side; a reversed interval rejects the whole replacement."""
    domain = _bounded_domain()
    quantities = list(domain.quantities_of_interest)
    quantities[1] = replace(quantities[1], lower=-np.inf)
    domain.set_quantities_of_interest(quantities)
    assert np.isneginf(domain.quantities_of_interest[1].lower)
    prior, revision = domain.quantities_of_interest, domain.revision
    with pytest.raises(ValueError, match="limits"):
        domain.set_quantities_of_interest(
            [quantities[0], {"name": "mass", "lower": 30, "upper": -30}]
        )
    assert domain.quantities_of_interest == prior
    assert domain.revision == revision


def test_display_only_quantity_edits_keep_the_revision() -> None:
    """Colors and labels change no deficit, so they keep computed results current."""
    domain = _bounded_domain()
    revision = domain.revision
    domain.set_quantities_of_interest(
        [
            replace(domain.quantities_of_interest[0], violation_text="overload"),
            replace(domain.quantities_of_interest[1], violation_color=(0.2, 0.4, 0.6)),
        ]
    )
    assert domain.quantities_of_interest[1].violation_color == (0.2, 0.4, 0.6)
    assert domain.revision == revision
    domain.set_quantities_of_interest(
        [replace(domain.quantities_of_interest[0], upper=11), domain.quantities_of_interest[1]]
    )
    assert domain.revision > revision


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
    assert [item.name for item in domain.variables] == ["span", "width"]
    assert [item.display_name for item in domain.variables] == ["span", "Width"]
    assert [item.unit for item in domain.variables] == ["m", "cm"]
    np.testing.assert_allclose(domain.solution_box.as_array(), [[0, 1], [7, 4]])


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
    stress, mass = domain.quantities_of_interest
    assert (stress.name, stress.display_name, stress.unit) == ("stress", "Stress", "Pa")
    assert (stress.lower, stress.upper, stress.violation_text) == (1.0, 8.0, "overload")
    assert (mass.name, mass.display_name, mass.unit, mass.active) == ("mass", "mass", "", False)


def test_workbook_parameter_records_preserve_metadata_and_replacement() -> None:
    """Parameter aliases preserve units and descriptions; an empty replacement clears them."""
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
    gravity, factor = domain.parameters
    assert (gravity.display_name, gravity.description, gravity.unit) == (
        "Gravity",
        "acceleration",
        "m/s2",
    )
    assert (factor.display_name, factor.description, factor.unit) == ("factor", "", "")
    domain.set_system_parameters([replace(gravity, value=10.0), replace(factor, value=3.0)])
    np.testing.assert_allclose([item.value for item in domain.parameters], [10, 3])
    assert domain.parameters[0].description == "acceleration"
    domain.set_system_parameters(())
    assert domain.parameters == ()


@pytest.mark.parametrize(
    "pairs", [None, np.empty((0, 2)), [("y", "x")], [{"DesignVariableName": ["y", "x"]}]]
)
def test_projection_pairs_normalize_names_and_empty_selection(pairs: object) -> None:
    """Name-based pairs retain orientation and empty selection means all combinations."""
    domain = _bounded_domain()
    domain.set_plot_desired_pairs(pairs)
    assert domain.desired_pairs == (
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
    assert domain.desired_pairs == ((0, 1),)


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
    assert domain.desired_pairs == ()
    assert domain.plan_workload(7).sample_count == 0


@pytest.mark.parametrize(
    ("option", "value", "error", "token"),
    [
        ("monitor", True, TypeError, "monitor"),
        ("monitor", 1.5, ValueError, "monitor"),
        ("sampling_method", 4, TypeError, "sampling_method"),
        ("marker_colors_criterion", "unsupported", ValueError, "marker_colors_criterion"),
        ("patch_relative_width", 0, ValueError, "patch_relative_width"),
        ("patch_alpha", 2, ValueError, "patch_alpha"),
        ("patch_alpha", np.nan, ValueError, "patch_alpha"),
        ("plot_options_good", ["Color"], TypeError, "plot_options_good"),
        ("unknown_option", 1, ValueError, "unknown_option"),
        # Workbook option names belong to the workbook reader, not to configure.
        ("NumberOfSamplesPerPlot", 5, ValueError, "NumberOfSamplesPerPlot"),
    ],
)
def test_invalid_configuration_is_atomic(
    option: str, value: object, error: type[Exception], token: str
) -> None:
    """A valid earlier option is not committed when another configured value is invalid."""
    domain = _bounded_domain()
    before, revision = domain.monitor, domain.revision
    with pytest.raises(error, match=token):
        domain.configure({"monitor": 3, option: value})
    assert domain.monitor == before
    assert domain.revision == revision


def test_direct_option_assignment_applies_the_configure_checks() -> None:
    """Assigning an unknown color criterion raises and keeps the stored criterion."""
    domain = _bounded_domain()
    with pytest.raises(ValueError, match="marker_colors_criterion"):
        domain.marker_colors_criterion = "bogus"
    assert domain.marker_colors_criterion == "worst"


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
def test_configuration_above_the_total_sample_rule_stays_editable_and_the_request_rejects_it(
    automatic: object,
) -> None:
    """The domain stores an automatic count above the total-sample rule; the work plan raises.

    38 variables give 703 pairs. Two samples each are 1,406 rows; the automatic 3,000 samples
    each are 2,109,000 rows, above the limit of 2,000,000. The rule belongs to the projection
    request. Selecting fewer pairs next therefore admits the same sample setting.
    """
    domain = XRayDomain(
        lambda samples: samples[:, :1],
        tuple(DesignVariable(f"x{index}", 0, 1, 0, 1) for index in range(38)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )
    assert domain.plan_workload().sample_count == 1_406
    domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot is None
    with pytest.raises(ValueError, match="total projection samples"):
        domain.plan_workload()
    domain.set_plot_desired_pairs(((0, 1), (2, 3)))
    assert domain.plan_workload().sample_count == 6_000


@pytest.mark.parametrize("automatic", [None, ""])
def test_automatic_sample_count_plans_the_documented_default(automatic: object) -> None:
    """An admitted automatic setting, None or an empty cell value, plans 3000 rows per pair."""
    domain = _bounded_domain()
    domain.configure(number_samples_per_plot=7)
    assert domain.plan_workload().sample_count == 7
    domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot is None
    assert domain.plan_workload().samples_per_pair == 3000


def test_empty_domain_requires_variables_and_evaluator_for_dependent_operations() -> None:
    """An unconfigured domain rejects work that depends on missing definitions."""
    domain = XRayDomain()
    with pytest.raises(RuntimeError, match="variables"):
        _ = domain.solution_box
    with pytest.raises(RuntimeError, match="evaluator"):
        domain.effective_evaluator()
    with pytest.raises(TypeError, match="resource_limits"):
        XRayDomain(resource_limits={})


def test_raw_function_mapping_receives_parameters_and_masks_inactive_quantities() -> None:
    """Pass the offset parameter and keep the declared limits; only the optimizer masks.

    The mapping returns 3 and 5. Against upper limit four, division by four gives -0.25 and 0.25.
    After disabling the requirement, the raw response 102 still has the deficit
    (102 - 4) / 4 = 24.5 in ``limit_evaluator``, and the optimizer evaluator
    ``effective_evaluator`` gives the neutral deficit negative infinity.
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

    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    raw = domain.limit_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert_allclose(raw.performance_deficit[0, 0], 24.5)
    disabled = domain.effective_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert np.isneginf(disabled.performance_deficit[0, 0])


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
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=0.1)])
    updated = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    np.testing.assert_allclose(updated.performance_deficit, [[0.3]], atol=1e-12)
    np.testing.assert_allclose(updated.physical_feasibility_deficit, [[-0.25]], atol=1e-12)
