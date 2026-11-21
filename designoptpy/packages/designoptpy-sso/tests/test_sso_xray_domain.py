# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Box X-Ray domain records, configuration updates, and resource limits.

A Box X-Ray domain holds design variables, quantities of interest (QOIs), parameters, and plot
options. An update validates the complete request before it changes the domain, so an invalid
request leaves the domain and its revision unchanged.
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
    """Protect numeric column bindings and plot-variable identity during record reorder.

    No inputs or return value. Unequal coordinates and response columns expose a swap.
    """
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
    """Protect source exclusivity before any other option in an update changes.

    No inputs or return value. A failed update retains the sample source and monitor.
    """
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
    """Protect truthful variable panel counts without invoking a model or sampler.

    No inputs or return value. Three design coordinates produce one empty conditional panel.
    """
    data = XRaySampleData(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), np.array([[0.0], [np.inf]]))
    domain = XRayDomain.from_sample_data(
        data,
        design_space=Box(np.zeros(3), np.ones(3)),
        solution_box=Box(np.zeros(3), np.array([0.2, 0.2, 0.2])),
    )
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
    """Protect explicit missing-response errors and intentional infinity result signals.

    No inputs or return value. NaN raises; positive and negative infinity remain observations.
    """
    with pytest.raises(ValueError, match="first row index 0"):
        XRaySampleData(np.array([[0.0]]), np.array([[np.nan]]))
    data = XRaySampleData(np.array([[0.0], [1.0]]), np.array([[np.inf], [-np.inf]]))
    assert np.isposinf(data.performance_measures[0, 0])
    assert np.isneginf(data.performance_measures[1, 0])


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata.

    No inputs.

    Returns
    -------
    tuple[DesignVariable, ...]
        Two bounded design variables with distinct display metadata.

    Notes
    -----
    The x domain is [0, 10] and the y domain is [-1, 1]. Their unequal spans expose
    coordinate-order errors.
    """
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _bounded_domain() -> XRayDomain:
    """Provide unequal bounds so that edits of one record stay observable.

    No inputs.

    Returns
    -------
    XRayDomain
        Provide unequal bounds so that edits of one record stay observable.

    Notes
    -----
    Unequal variable domains and two distinct quantity intervals expose accidental cross-record
    edits.
    """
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
    """Build a two-row, two-variable model with one declared quantity.

    Parameters
    ----------
    evaluator : DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation]
        Raw mapping or normalized evaluator used to construct the controlled domain.
    **options : object
        Additional XRayDomain constructor options, such as the sampler and its scoped options.

    Returns
    -------
    XRayDomain
        A two-row, two-variable model with one declared quantity.

    Notes
    -----
    Both variable domains are [0, 1]; the single quantity has upper limit 0.5. Other options
    pass directly to XRayDomain.
    """
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Build a controlled small raw-measure domain.

    Parameters
    ----------
    **options : object
        Additional XRayDomain constructor options, including scoped deficit-conversion policies
        and physical limits.

    Returns
    -------
    XRayDomain
        A controlled small raw-measure domain.

    Notes
    -----
    The raw measure is always 0.25 against an upper limit 0.5. The two solution intervals are
    [0.2, 0.8].
    """
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def test_xray_records_survive_pickle_round_trip() -> None:
    """Restored records equal the originals and are the classes that the public module exports.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Python pickle saves object data with references to their defining modules. This conversion
    to saved data is serialization.

    Regression: Preserve public record class identity and work-plan values through pickle.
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
    """Direct parameter records obey the same finite input and result rules as updates.

    Parameters
    ----------
    value : float
        Invalid parameter value: NaN, positive infinity, or negative infinity.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A parameter is a finite model input; unavailable and unbounded values do not define that
    input.

    Regression: Reject NaN and infinite parameter values during record construction.
    """
    with pytest.raises(ValueError, match="design-parameter"):
        DesignParameter("p", value)


@pytest.mark.parametrize(
    "bound, expected", [("lower", 0.0), ("upper", 1.0), ("box_lower", 0.2), ("box_upper", 0.8)]
)
def test_variable_scalar_buffers_cannot_change_geometry(bound: str, expected: float) -> None:
    """Accepted zero-dimensional bounds become owning read-only Python numbers.

    Parameters
    ----------
    bound : str
        Record endpoint field selected by the parameterized case.
    expected : float
        Original finite bound value that must survive a caller-buffer edit.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Converting accepted zero-dimensional arrays to scalar values removes shared mutable storage.

    Regression: Prevent mutable scalar input buffers from changing stored variable bounds.
    """
    source = np.array(expected)
    values = {"lower": 0.0, "upper": 1.0, "box_lower": 0.2, "box_upper": 0.8, bound: source}
    record = DesignVariable("x", **values)
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(expected)


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_qoi_scalar_buffers_cannot_change_requirement_limits(bound: str) -> None:
    """Accepted scalar buffers cannot change future labels behind a read-only record.

    Parameters
    ----------
    bound : str
        Record endpoint field selected by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Requirement records must own numerical limits because those limits determine later deficit
    labels.

    Regression: Prevent caller scalar edits from changing stored quantity limits.
    """
    source = np.array(0.5)
    record = QuantityOfInterest("q", **{bound: source})
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(0.5)


def test_parameter_scalar_buffers_cannot_change_parameter_values() -> None:
    """Changing the caller's scalar buffer cannot alter the stored design parameter.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A frozen record needs an owning scalar value rather than a view into a mutable array.

    Regression: Prevent caller scalar edits from changing an existing parameter record.
    """
    parameter_source = np.array(2.0)
    parameter = DesignParameter("p", parameter_source)
    parameter_source[...] = 4.0
    assert parameter.value == pytest.approx(2.0)


def test_resource_limits_accept_a_raised_value_and_reject_a_nonpositive_one() -> None:
    """A caller sets a larger limit directly; zero is not a limit and raises.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A positive cap defines admitted work; zero is not a valid configurable maximum here.

    Regression: Allow explicit larger resource limits while rejecting zero limits.
    """
    assert XRayResourceLimits(maximum_sheets=17).maximum_sheets == 17
    with pytest.raises(ValueError, match="maximum_sheets"):
        XRayResourceLimits(maximum_sheets=0)


def test_variable_replacement_keeps_unedited_records_and_rejects_invalid_proposals() -> None:
    """An edited record replaces only its position; an invalid mapping changes nothing.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The complete replacement is validated before committing any domain change.

    Regression: Invalid variable replacements partially changing domain records or revision.
    """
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
    """A new solution box changes only the box bounds; an outside box changes nothing.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A solution box changes candidate bounds while the declared design-space bounds remain fixed.

    Regression: Preserve variable metadata and reject solution boxes outside the design space.
    """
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
    """A copied box changes only the copy; malformed boxes leave the source unchanged.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Copy construction separates domain state; shape validation precedes a live-domain update.

    Regression: Copied solution-box edits or malformed updates changing the source domain.
    """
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
    """A box outside the design space fails without a new revision; a valid box commits once.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Only a fully validated box within the design space can commit a new revision.

    Regression: Prevent an invalid box from changing records or advancing their revision.
    """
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
    """An infinite limit removes one side; a reversed interval rejects the whole replacement.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An infinite endpoint removes one constraint side; a lower bound above its upper bound is
    invalid.

    Regression: Preserve open quantity limits and atomic rejection of reversed intervals.
    """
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
    """Colors and labels change no deficit, so they keep computed results current.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Only changes that affect deficits require a new numerical revision.

    Regression: Distinguish display edits from numerical changes when advancing revisions.
    """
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
    """Workbook variable records preserve caller names, units and box bounds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Normalization maps workbook and Python field spellings into the same variable records.

    Regression: Preserve variable aliases, default display names, units, and candidate bounds.
    """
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
    """Quantity aliases preserve caller metadata and default display names.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Display metadata belongs to each requirement record independently of its numerical limits.

    Regression: Preserve quantity aliases, display defaults, and inactive status.
    """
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
    """Parameter aliases preserve units and descriptions; an empty replacement clears them.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Replacing values must retain supplied descriptions and units; an empty sequence clears the
    parameter list.

    Regression: Preserve parameter metadata during alias normalization, replacement, and clearing.
    """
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
    """Name-based pairs retain orientation and empty selection means all combinations.

    Parameters
    ----------
    pairs : array-like or sequence or None
        Named/indexed projection-pair request, including the deliberately invalid forms in
        rejection cases.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An empty selection requests all unordered coordinate combinations; explicit pairs retain
    their declared orientation.

    Regression: Preserve named pair orientation and automatic selection for empty pair requests.
    """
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
    """Malformed or unknown variables leave the existing projection plan usable.

    Parameters
    ----------
    pairs : str | list[str | tuple[int | str | bool, ...]]
        Named/indexed projection-pair request, including the deliberately invalid forms in
        rejection cases.
    error : type[Exception]
        Exception class expected for the deliberately invalid input.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Pair validation resolves two distinct known variables before changing the domain's
    selection.

    Regression: Malformed, unknown, boolean, or repeated-coordinate pairs replacing a valid plan.
    """
    domain = _bounded_domain()
    with pytest.raises(error, match="pair"):
        domain.set_plot_desired_pairs(pairs)
    assert domain.desired_pairs == ((0, 1),)


@pytest.mark.parametrize("duplicate", [((0, 1), (0, 1)), (("x", "y"), (0, 1))])
def test_pair_update_rejects_duplicate_resolved_pairs_atomically(
    duplicate: tuple[tuple[int | str, int | str], tuple[int, int]],
) -> None:
    """Named and indexed copies of one pair cannot duplicate work or overwrite axes.

    Parameters
    ----------
    duplicate : tuple[tuple[int | str, int | str], tuple[int, int]]
        Two differently written requests that resolve to the same oriented variable pair.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Duplicate detection uses resolved coordinate indices; reversing orientation remains a
    distinct explicit pair.

    Regression: Prevent named/indexed duplicates from duplicating projection work.
    """
    domain = _two_row_domain(lambda samples: samples[:, :1])
    with pytest.raises(ValueError, match="duplicate"):
        domain.set_plot_desired_pairs(duplicate)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.plan_workload().sample_count == 2
    domain.set_plot_desired_pairs(((0, 1), (1, 0)))
    assert domain.desired_pairs == ((0, 1), (1, 0))


def test_replacing_variables_discards_pairs_that_no_longer_exist() -> None:
    """Shrinking the domain rebuilds formerly invalid projection pairs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A one-variable domain has no two-coordinate projection and therefore plans zero sample rows.

    Regression: Prevent removed variable indices from remaining in the projection plan.
    """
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
        ("plot_options_valid", ["Color"], TypeError, "plot_options_valid"),
        ("unknown_option", 1, ValueError, "unknown_option"),
        # Option names are exact field names; another spelling names no option.
        ("NumberOfSamplesPerPlot", 5, ValueError, "NumberOfSamplesPerPlot"),
    ],
)
def test_invalid_configuration_is_atomic(
    option: str, value: bool | float | int | str | list[str], error: type[Exception], token: str
) -> None:
    """A valid earlier option is not committed when another configured value is invalid.

    Parameters
    ----------
    option : str
        Configuration field selected by the parameterized case.
    value : bool | float | int | str | list[str]
        Deliberately invalid value for the selected option, including wrong types and invalid
        scalar ranges.
    error : type[Exception]
        Exception class expected for the deliberately invalid input.
    token : str
        Option name expected in the validation diagnostic.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All supplied options must pass validation before the domain updates its settings or
    revision.

    Regression: Prevent invalid option batches from partially committing earlier valid options.
    """
    domain = _bounded_domain()
    before, revision = domain.monitor, domain.revision
    with pytest.raises(error, match=token):
        domain.configure({"monitor": 3, option: value})
    assert domain.monitor == before
    assert domain.revision == revision


def test_direct_option_assignment_applies_the_configure_checks() -> None:
    """Assigning an unknown color criterion raises and keeps the stored criterion.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Attribute assignment must use the same accepted option domain as configure.

    Regression: Prevent direct assignment from bypassing option validation.
    """
    domain = _bounded_domain()
    with pytest.raises(ValueError, match="marker_colors_criterion"):
        domain.marker_colors_criterion = "bogus"
    assert domain.marker_colors_criterion == "worst"


@pytest.mark.parametrize("form", ["mapping", "pairs", "alternating"])
@pytest.mark.parametrize("option", ["sampling_options", "optimization_options"])
def test_every_option_input_form_owns_nested_values(form: str, option: str) -> None:
    """Caller changes and public in-place changes cannot rewrite model inputs.

    Parameters
    ----------
    form : str
        Option input representation: mapping, name-value pairs, or alternating entries.
    option : str
        Configuration field selected by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each accepted input form is normalized to an independent immutable configuration snapshot.

    Regression: Prevent nested option mutation through caller storage or public access.
    """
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
    """The domain stores an automatic count above the total-sample rule; the work plan raises.

    Parameters
    ----------
    automatic : str | None
        Automatic sample-count spelling: None or an empty string.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    38 variables give 703 pairs. Two samples each are 1,406 rows; the automatic 3,000 samples
    each are 2,109,000 rows, above the limit of 2,000,000. The rule belongs to the projection
    request. Selecting fewer pairs next therefore admits the same sample setting.

    Regression: Apply total-row admission at planning while allowing configuration repair.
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
def test_automatic_sample_count_plans_the_documented_default(automatic: str | None) -> None:
    """An admitted automatic setting, None or an empty cell value, plans 3000 rows per pair.

    Parameters
    ----------
    automatic : str | None
        Automatic sample-count spelling: None or an empty string.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Automatic configuration stores no explicit count; planning resolves the documented default.

    Regression: Preserve None and empty-cell normalization to 3000 samples per pair.
    """
    domain = _bounded_domain()
    domain.configure(number_samples_per_plot=7)
    assert domain.plan_workload().sample_count == 7
    domain.configure(number_samples_per_plot=automatic)
    assert domain.number_samples_per_plot is None
    assert domain.plan_workload().samples_per_pair == 3000


def test_empty_domain_requires_variables_and_evaluator_for_dependent_operations() -> None:
    """An unconfigured domain rejects work that depends on missing definitions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A solution box needs variables, and evaluation needs a model; resource limits require their
    typed record.

    Regression: Dependent domain operations proceeding without their required definitions.
    """
    domain = XRayDomain()
    with pytest.raises(RuntimeError, match="variables"):
        _ = domain.solution_box
    with pytest.raises(RuntimeError, match="evaluator"):
        domain.effective_evaluator()
    with pytest.raises(TypeError, match="resource_limits"):
        XRayDomain(resource_limits={})


def test_raw_function_mapping_receives_parameters_and_masks_inactive_quantities() -> None:
    """Pass the offset parameter and keep the declared limits; only the optimizer masks.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The mapping returns 3 and 5. Against upper limit four, division by four gives -0.25 and
    0.25. After disabling the requirement, the raw response 102 still has the deficit
    (102 - 4) / 4 = 24.5 in ``limit_evaluator``. The optimizer evaluator
    ``effective_evaluator`` gives the neutral deficit negative infinity.

    Regression: Keep parameters and raw margins when inactive requirements are masked.
    """
    calls: list[np.ndarray] = []

    def mapping(samples: FloatArray, parameters: FloatArray) -> FloatArray:
        """Record the parameter vector and add its first value to the first sample coordinate.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
        parameters : ndarray of float
            System-parameter vector whose first entry supplies the controlled response offset.

        Returns
        -------
        ndarray of float
            Raw response column samples[:, 0] + parameters[0], of shape (n, 1).

        Notes
        -----
        Limit conversion records the measured margin; disabling a requirement changes optimizer
        labels, not raw evidence.
        """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The initial upper-side margin is (0.25 - 0.5) / 2 = -0.125. Nonpositive margins divide by
    weight four, giving -0.03125. After the upper limit becomes 0.1, the positive normalized
    excess 0.075 multiplies by four, giving 0.3. The physical margin stays 0.75 - 1 = -0.25 with
    unit normalization and weight.

    Regression: Preserve scoped conversion weights and physical limits after quantity edits.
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


def test_batch_size_field_checks_its_domain_and_keeps_results_current() -> None:
    """The batch size takes positive whole numbers, and a change keeps a projection current.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``maximum_evaluation_batch_size`` follows the count rule of ``monitor``: a Boolean is not a
    count (``TypeError``), ``2.5`` and ``0`` are counts of the wrong value (``ValueError``), and
    the whole-number real ``2.0`` becomes ``2``. The option is a work setting, not a declared
    computation input, so a change after a committed projection keeps that projection current.

    Regression: a work setting makes evidence stale, or a bad value is stored.
    """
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
    domain.maximum_evaluation_batch_size = 1
    assert session.is_current("projection")
