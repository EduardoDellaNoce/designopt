# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Box X-Ray domain records, configuration updates, and resource limits.

An invalid update leaves the domain and its revision unchanged.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

import designoptpy.sso.xray as facade
from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso.evaluation import MeasureDeficitOptions
from designoptpy.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
    XRaySampleData,
    XRaySession,
)


def test_stored_rows_keep_named_columns_when_records_reorder() -> None:
    """Stored rows keep their named columns and plot pair when the records reorder."""
    # Unequal coordinates and response columns expose a swap.
    source = np.array([[0.2, 0.8], [0.4, 0.6]])
    data = XRaySampleData(source, np.array([[10.0, 20.0], [30.0, 40.0]]))
    domain = XRayDomain.from_sample_data(data)
    source[:] = 99
    domain.set_design_variables(domain.variables[::-1])
    domain.set_quantities_of_interest(domain.quantities_of_interest[::-1])
    assert domain.desired_pairs == ((1, 0),)
    assert domain.sample_data is not None
    aligned = domain.sample_data.aligned(("x2", "x1"), ("q2", "q1"))
    assert_allclose(aligned.design_samples, [[0.8, 0.2], [0.6, 0.4]])
    assert_allclose(aligned.performance_measures, [[20, 10], [40, 30]])
    assert not aligned.design_samples.flags.writeable


def test_stored_source_rejects_mixed_model_transactionally() -> None:
    """A stored-data domain rejects a model and keeps its source, options, and revision."""
    domain = XRayDomain.from_sample_data(XRaySampleData(np.array([[1.0, 2.0]]), np.array([[3.0]])))
    revision = domain.revision
    with pytest.raises(ValueError, match="model or stored"):
        domain.configure(monitor=3, evaluator=lambda samples: samples)
    assert domain.monitor == 1
    assert domain.revision == revision
    with pytest.raises(ValueError, match="column names"):
        domain.set_design_variables(
            (replace(domain.variables[0], name="other"), domain.variables[1])
        )
    assert domain.variables[0].name == "x1"


def test_stored_data_work_counts_zero_evaluations_and_empty_panels() -> None:
    """A stored-data work plan counts the rows of each panel and zero evaluations."""
    data = XRaySampleData(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), np.array([[0.0], [np.inf]]))
    domain = XRayDomain.from_sample_data(
        data,
        design_space=Box(np.zeros(3), np.ones(3)),
        solution_box=Box(np.zeros(3), np.array([0.2, 0.2, 0.2])),
    )
    # No stored row has its first coordinate in [0.4, 0.6], so the panel ``(1, 2)`` is empty.
    domain.set_solution_box(Box(np.array([0.4, 0.0, 0.0]), np.array([0.6, 0.2, 0.2])))
    plan = domain.plan_workload()
    assert plan.source_mode == "stored"
    assert plan.per_pair_counts == (1, 1, 0)
    assert plan.sample_count == 2
    assert plan.evaluation_count == 0
    stored_plan = facade.XRayWorkPlan(
        ((0, 1),),
        0,
        2_000_001,
        0,
        1,
        source_mode="stored",
        per_pair_counts=(2_000_001,),
    )
    assert stored_plan.validate() is stored_plan
    with pytest.raises(ValueError, match="all eligible rows"):
        domain.plan_workload(10)


def test_stored_measure_nan_is_explicit_and_infinities_are_retained() -> None:
    """A stored NaN measure raises with its row index, and stored infinities stay observations."""
    with pytest.raises(ValueError, match="first row index 0"):
        XRaySampleData(np.array([[0.0]]), np.array([[np.nan]]))
    data = XRaySampleData(np.array([[0.0], [1.0]]), np.array([[np.inf], [-np.inf]]))
    assert np.isposinf(data.performance_measures[0, 0])
    assert np.isneginf(data.performance_measures[1, 0])


def _variables() -> tuple[DesignVariable, ...]:
    """Return two variables with unequal spans and distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _bounded_domain() -> XRayDomain:
    """Return a domain whose unequal bounds and limits expose cross-record edits."""
    return XRayDomain(
        variables=(DesignVariable("x", 0, 10, 2, 8), DesignVariable("y", -10, 20, -2, 12)),
        quantities_of_interest=(
            QuantityOfInterest("load", 0, 10),
            QuantityOfInterest("mass", 1, 20),
        ),
    )


def _two_row_domain(
    evaluator: DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation], **options: object
) -> XRayDomain:
    """Build a two-variable domain with the quantity ``q <= 0.5`` and two samples per pair.

    Parameters
    ----------
    **options : object
        Other ``XRayDomain`` constructor options.
    """
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Build a two-variable domain whose raw measure is 0.25 against the upper limit 0.5.

    Parameters
    ----------
    **options : object
        Other ``XRayDomain`` constructor options.
    """
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def test_xray_records_survive_pickle_round_trip() -> None:
    """Pickled records and work plans restore equal values and their public classes."""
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
    """A parameter record rejects NaN and infinite values."""
    with pytest.raises(ValueError, match="design-parameter"):
        DesignParameter("p", value)


@pytest.mark.parametrize(
    "bound, expected", [("lower", 0.0), ("upper", 1.0), ("box_lower", 0.2), ("box_upper", 0.8)]
)
def test_variable_scalar_buffers_cannot_change_geometry(bound: str, expected: float) -> None:
    """A variable record stores a copy of a zero-dimensional bound, not the caller buffer."""
    source = np.array(expected)
    values = {"lower": 0.0, "upper": 1.0, "box_lower": 0.2, "box_upper": 0.8, bound: source}
    record = DesignVariable("x", **values)
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(expected)


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_qoi_scalar_buffers_cannot_change_requirement_limits(bound: str) -> None:
    """A quantity record stores a copy of a scalar limit, not the caller buffer."""
    source = np.array(0.5)
    record = QuantityOfInterest("q", **{bound: source})
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(0.5)


def test_parameter_scalar_buffers_cannot_change_parameter_values() -> None:
    """A parameter record stores a copy of a scalar value, not the caller buffer."""
    parameter_source = np.array(2.0)
    parameter = DesignParameter("p", parameter_source)
    parameter_source[...] = 4.0
    assert parameter.value == pytest.approx(2.0)


def test_resource_limits_accept_a_raised_value_and_reject_a_nonpositive_one() -> None:
    """Resource limits accept a raised maximum and reject a zero maximum."""
    assert XRayResourceLimits(maximum_sheets=17).maximum_sheets == 17
    with pytest.raises(ValueError, match="maximum_sheets"):
        XRayResourceLimits(maximum_sheets=0)


def test_variable_replacement_keeps_unedited_records_and_rejects_invalid_proposals() -> None:
    """A variable edit replaces only its record; an invalid replacement changes nothing."""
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
    """A box edit keeps variable metadata; a box outside the design space changes nothing."""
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
    """A box outside the design space keeps the revision; a valid box advances it."""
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
    """An infinite limit opens one side; a reversed interval rejects the whole replacement."""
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
    """Display-only quantity edits keep the revision; a limit edit advances it."""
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
    """Workbook-style variable records keep the caller names, units, and box bounds."""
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
    """Workbook-style quantity records keep display metadata, defaults, and inactive status."""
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
    """Parameter records keep their metadata through replacement; an empty list clears them."""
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
def test_projection_pairs_normalize_names_and_empty_selection(
    pairs: FloatArray | list[tuple[str, str]] | list[dict[str, list[str]]] | None,
) -> None:
    """Named pairs keep their orientation, and an empty selection selects all combinations."""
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
    pairs: str | list[str | tuple[int | str | bool, ...]], error: type[Exception]
) -> None:
    """Malformed, unknown, Boolean, or repeated-coordinate pairs keep the existing pairs."""
    domain = _bounded_domain()
    with pytest.raises(error, match="pair"):
        domain.set_plot_desired_pairs(pairs)
    assert domain.desired_pairs == ((0, 1),)


@pytest.mark.parametrize("duplicate", [((0, 1), (0, 1)), (("x", "y"), (0, 1))])
def test_pair_update_rejects_duplicate_resolved_pairs_atomically(
    duplicate: tuple[tuple[int | str, int | str], tuple[int, int]],
) -> None:
    """Named and indexed copies of one pair raise; a reversed pair stays a distinct pair."""
    domain = _two_row_domain(lambda samples: samples[:, :1])
    with pytest.raises(ValueError, match="duplicate"):
        domain.set_plot_desired_pairs(duplicate)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.plan_workload().sample_count == 2
    domain.set_plot_desired_pairs(((0, 1), (1, 0)))
    assert domain.desired_pairs == ((0, 1), (1, 0))


def test_replacing_variables_discards_pairs_that_no_longer_exist() -> None:
    """Removing variables discards the projection pairs that refer to them."""
    domain = _bounded_domain()
    domain.set_design_variables([DesignVariable("solo", -1, 1, 0, 0.5)])
    assert domain.desired_pairs == ()
    # One variable has no two-coordinate projection, so the plan holds no rows.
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
        ("plot_options_valid", ["Color"], TypeError, "plot_options_valid"),
        ("unknown_option", 1, ValueError, "unknown_option"),
        # Option names are exact field names; another spelling names no option.
        ("NumberOfSamplesPerPlot", 5, ValueError, "NumberOfSamplesPerPlot"),
    ],
)
def test_invalid_configuration_is_atomic(
    option: str, value: bool | float | int | str | list[str], error: type[Exception], token: str
) -> None:
    """An invalid option raises and commits no other option of the same request."""
    domain = _bounded_domain()
    before, revision = domain.monitor, domain.revision
    with pytest.raises(error, match=token):
        domain.configure({"monitor": 3, option: value})
    assert domain.monitor == before
    assert domain.revision == revision


def test_direct_option_assignment_applies_the_configure_checks() -> None:
    """Direct option assignment applies the checks of ``configure``."""
    domain = _bounded_domain()
    with pytest.raises(ValueError, match="marker_colors_criterion"):
        domain.marker_colors_criterion = "bogus"
    assert domain.marker_colors_criterion == "worst"


def test_quantity_mapping_without_a_color_takes_the_record_default() -> None:
    """A quantity given as a mapping without a color gets the default of the record."""
    domain = _bounded_domain()
    domain.set_quantities_of_interest([{"name": "load", "upper": 10.0}])
    default = QuantityOfInterest("load").violation_color
    assert domain.quantities_of_interest[0].violation_color == default


def test_physical_limit_assignment_checks_the_pair_and_configure_moves_both_limits() -> None:
    """Direct limit assignment checks the order; configure checks only the complete new pair."""
    domain = _bounded_domain()
    domain.configure(physical_lower=-1.0, physical_upper=0.0)
    with pytest.raises(ValueError, match="must not exceed"):
        domain.physical_lower = 5.0
    assert domain.physical_lower == -1.0
    # Each limit alone would cross the current other limit, but the complete pair is valid.
    domain.configure(physical_lower=5.0, physical_upper=10.0)
    assert (domain.physical_lower, domain.physical_upper) == (5.0, 10.0)


@pytest.mark.parametrize("form", ["mapping", "pairs", "alternating"])
@pytest.mark.parametrize("option", ["sampling_options", "optimization_options"])
def test_every_option_input_form_owns_nested_values(form: str, option: str) -> None:
    """Each option input form stores a read-only copy of the nested values."""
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
    automatic: str | None,
) -> None:
    """The domain stores an automatic count above the total-sample rule; the work plan raises."""
    domain = XRayDomain(
        lambda samples: samples[:, :1],
        tuple(DesignVariable(f"x{index}", 0, 1, 0, 1) for index in range(38)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )
    # 38 variables give 703 pairs, so two samples per pair give 1,406 rows.
    assert domain.plan_workload().sample_count == 1_406
    domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot is None
    # The automatic 3,000 samples per pair give 2,109,000 rows, above the 2,000,000 limit.
    with pytest.raises(ValueError, match="total projection samples"):
        domain.plan_workload()
    # The rule belongs to the projection request, so fewer pairs admit the same setting.
    domain.set_plot_desired_pairs(((0, 1), (2, 3)))
    assert domain.plan_workload().sample_count == 6_000


@pytest.mark.parametrize("automatic", [None, ""])
def test_automatic_sample_count_plans_the_documented_default(automatic: str | None) -> None:
    """An automatic sample count, ``None`` or an empty cell, plans 3,000 rows per pair."""
    domain = _bounded_domain()
    domain.configure(number_samples_per_plot=7)
    assert domain.plan_workload().sample_count == 7
    domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot is None
    assert domain.plan_workload().samples_per_pair == 3000


def test_empty_domain_requires_variables_and_evaluator_for_dependent_operations() -> None:
    """An empty domain rejects operations that need variables, an evaluator, or typed limits."""
    domain = XRayDomain()
    with pytest.raises(RuntimeError, match="variables"):
        _ = domain.solution_box
    with pytest.raises(RuntimeError, match="evaluator"):
        domain.effective_evaluator()
    with pytest.raises(TypeError, match="resource_limits"):
        XRayDomain(resource_limits={})


def test_raw_function_mapping_receives_parameters_and_masks_inactive_quantities() -> None:
    """A raw mapping gets the parameters; only the optimizer evaluator masks inactive quantities."""
    calls: list[np.ndarray] = []

    def mapping(samples: FloatArray, parameters: FloatArray) -> FloatArray:
        """Record the parameters and return ``samples[:, 0] + parameters[0]`` as one column."""
        calls.append(parameters.copy())
        return (samples[:, 0] + parameters[0])[:, None]

    domain = XRayDomain(
        mapping,
        _variables(),
        (QuantityOfInterest("response", upper=4),),
        (DesignParameter("offset", 2),),
    )
    evaluation = domain.effective_evaluator().evaluate(np.array([[1.0, 0.0], [3.0, 0.0]]))
    # The responses 3 and 5 against the upper limit 4, divided by 4, give -0.25 and 0.25.
    assert_allclose(evaluation.performance_deficit[:, 0], [-0.25, 0.25])
    assert_allclose(calls[0], [2])

    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    # ``limit_evaluator`` keeps the raw margin (102 - 4) / 4 = 24.5 of the inactive quantity.
    raw = domain.limit_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert_allclose(raw.performance_deficit[0, 0], 24.5)
    # ``effective_evaluator`` gives the inactive quantity the neutral deficit negative infinity.
    disabled = domain.effective_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert np.isneginf(disabled.performance_deficit[0, 0])


def test_raw_mapping_conversion_policies_and_physical_limits_are_domain_owned() -> None:
    """A quantity edit keeps the scoped conversion policies and the physical limits."""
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
    # The margin (0.25 - 0.5) / 2 = -0.125 is nonpositive, so it is divided by the weight 4.
    np.testing.assert_allclose(evaluation.performance_deficit, [[-0.03125]], atol=1e-12)
    # The physical margin is 0.75 - 1 = -0.25 with unit normalization and weight.
    np.testing.assert_allclose(evaluation.physical_feasibility_deficit, [[-0.25]], atol=1e-12)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=0.1)])
    updated = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    # The excess (0.25 - 0.1) / 2 = 0.075 is positive, so it is multiplied by the weight 4.
    np.testing.assert_allclose(updated.performance_deficit, [[0.3]], atol=1e-12)
    np.testing.assert_allclose(updated.physical_feasibility_deficit, [[-0.25]], atol=1e-12)


def test_batch_size_field_checks_its_domain_and_keeps_results_current() -> None:
    """The batch size accepts only positive whole numbers, and a change keeps results current."""
    domain = _constant_measure_domain(desired_pairs=((0, 1),))
    assert domain.maximum_evaluation_batch_size == 10_000
    with pytest.raises(TypeError):
        domain.configure(maximum_evaluation_batch_size=True)
    for value in (2.5, 0):
        with pytest.raises(ValueError, match="maximum_evaluation_batch_size"):
            domain.configure(maximum_evaluation_batch_size=value)
    assert domain.maximum_evaluation_batch_size == 10_000
    domain.configure(maximum_evaluation_batch_size=2.0)
    assert domain.maximum_evaluation_batch_size == 2
    assert type(domain.maximum_evaluation_batch_size) is int
    session = XRaySession(domain)
    session.evaluate_projections(rng=0)
    # The batch size is a work setting, not a computation input, so the projection stays current.
    domain.maximum_evaluation_batch_size = 1
    assert session.is_current("projection")
