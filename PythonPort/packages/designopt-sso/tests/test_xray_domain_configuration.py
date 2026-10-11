"""Test Box X-Ray domain configuration and updates that validate all inputs before changing the
domain.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import DesignVariable, QuantityOfInterest, XRayDomain


def _domain() -> XRayDomain:
    """Provide unequal bounds so indexed updates and selections remain observable."""
    return XRayDomain(
        variables=(DesignVariable("x", 0, 10, 2, 8), DesignVariable("y", -10, 20, -2, 12)),
        quantities_of_interest=(
            QuantityOfInterest("load", 0, 10),
            QuantityOfInterest("mass", 1, 20),
        ),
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
    domain = _domain()
    before, revision = domain.get_design_box(), domain.revision
    with pytest.raises(error, match="indices"):
        domain.update_design_box_lower_bounds(3, selector)
    np.testing.assert_allclose(domain.get_design_box(), before)
    assert domain.revision == revision


def test_solution_box_copy_and_column_selection_preserve_source() -> None:
    """A copied box changes only the copy and selectors retain caller column order."""
    domain = _domain()
    copied = domain.with_solution_box([[3, -1], [7, 11]])
    np.testing.assert_allclose(copied.get_design_box([1, 0]), [[-1, 3], [11, 7]])
    np.testing.assert_allclose(domain.get_design_box(), [[2, -2], [8, 12]])
    np.testing.assert_allclose(copied.get_design_space([1]), [[-10], [20]])
    with pytest.raises(ValueError, match="dimension"):
        domain.set_solution_box([[1], [2]])
    with pytest.raises(ValueError, match="2-by"):
        domain.set_solution_box([1, 2])
    np.testing.assert_allclose(domain.get_design_box(), [[2, -2], [8, 12]])


@pytest.mark.parametrize(
    "method",
    ["update_quantities_of_interest_lower_limits", "update_quantities_of_interest_upper_limits"],
)
def test_quantity_limit_updates_allow_infinity_and_roll_back_invalid_batch(method: str) -> None:
    """Open quantity of interest (QOI) bounds are allowed while a reversed interval rejects the
    whole update.
    """
    domain = _domain()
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
    domain = _domain()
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
    domain = _domain()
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
    domain = _domain()
    with pytest.raises(error, match="pair"):
        domain.set_plot_desired_pairs(pairs)
    assert domain.get_plot_desired_pairs() == ((0, 1),)


def test_replacing_variables_discards_pairs_that_no_longer_exist() -> None:
    """Shrinking the domain rebuilds formerly invalid projection pairs."""
    domain = _domain()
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
    domain = _domain()
    before, revision = domain.monitor, domain.revision
    with pytest.raises(error, match=token):
        domain.configure({"Monitor": 3, option: value})
    assert domain.monitor == before
    assert domain.revision == revision


def test_configuration_normalizes_legacy_options_and_keyword_overrides() -> None:
    """Name/value options normalize to Python option keywords and explicit overrides win."""
    domain = _domain()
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


def test_empty_sample_count_restores_default_workload() -> None:
    """Clearing the configured plot count restores the documented default."""
    domain = _domain()
    domain.update_points_per_figure(7)
    assert domain.plan_workload().sample_count == 7
    domain.configure(NumberOfSamplesPerPlot="")
    assert domain.plan_workload().sample_count == 3000


def test_empty_domain_requires_variables_and_evaluator_for_dependent_operations() -> None:
    """An unconfigured domain rejects work that depends on missing definitions."""
    domain = XRayDomain()
    with pytest.raises(RuntimeError, match="variables"):
        domain.get_design_box()
    with pytest.raises(RuntimeError, match="evaluator"):
        domain.effective_evaluator()
    with pytest.raises(TypeError, match="resource_limits"):
        XRayDomain(resource_limits={})
