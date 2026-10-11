"""Check core filtering, geometry, mapping composition, integration, and truss mechanics.

Analytic fields and truss formulas supply independent expected numerical outputs.
Controlled callbacks and resource limits examine batching and evaluation boundaries.
These tests exercise Python subsystem composition with small authored inputs.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import logging
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from openpyxl import Workbook

from designopt.core.evaluation import measure_to_deficit
from designopt.core.functions import evaluate_samples
from designopt.core.geometry import Box, ConvexPolytope
from designopt.core.grid import compute_design_space_grid_value
from designopt.core.integrate import integrate_runge_kutta
from designopt.core.io import RunArchive, read_workbook_model_data
from designopt.core.mapping import (
    CallableMapping,
    ContinuousVariableMapping,
    MappingResult,
    SurrogateMapping,
)
from designopt.core.numdiff import hessian
from designopt.core.regions import select_max_distance, sort_min_distance
from designopt.core.resources import ResourceBudgetPolicy
from designopt.core.sampling import (
    HitAndRunOptions,
    latin_hypercube_sample,
    point_hit_and_run_sample,
)
from designopt.core.signal import derivative_with_low_pass_filter, low_pass_filter_first_order
from designopt.truss import (
    TrussModel,
    analyze_truss,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_dependent_material,
    evaluate_truss_bar_properties_fixed_material,
    prepare_truss_geometry,
    truss_performance_names,
    two_bar_definition,
)


def test_filter_preserves_constants_and_additive_offsets() -> None:
    """Verify that unity gain and a retained initial state preserve a constant offset."""
    times = [0, 0.1, 0.2]
    assert_allclose(low_pass_filter_first_order([5, 5, 5], times, 0.2), [5, 5, 5], atol=1e-12)
    assert_allclose(low_pass_filter_first_order([7, 12, 12], times, 0.2), [7, 8, 9.6], atol=1e-12)


def test_derivative_filter_preserves_affine_irregular_signal() -> None:
    """Verify that an irregular-time affine (a weighted sum plus a constant) input has its
    exact derivative throughout."""
    assert_allclose(derivative_with_low_pass_filter([7, 9, 13, 19], [0, 1, 3, 6]), 2, atol=1e-12)


def test_distance_ordering_is_invariant_to_coordinate_units() -> None:
    """Verify that enabled normalization preserves selections and segment lengths across units."""
    points = np.array([[0.9, 0, 3], [0.5, 0.8, 3], [0.1, 0.4, 3]])
    reference = np.array([[0, 0, 3]])
    scale = [1000, 0.01, 5]
    assert_array_equal(
        select_max_distance(reference, points),
        select_max_distance(reference * scale, points * scale),
    )
    order, length = sort_min_distance(points)
    changed_order, changed_length = sort_min_distance(points * scale)
    assert_array_equal(order, changed_order)
    assert_allclose(length, changed_length, atol=1e-12)


def test_automatic_normalization_does_not_mutate_readonly_template() -> None:
    """Verify that reusing an automatic template computes new factors for each request."""
    factor = np.array([np.nan, 2.0])
    factor.setflags(write=False)
    _, first = measure_to_deficit([[1.0, 2.0]], upper_limit=[4.0, 4.0], normalization_factor=factor)
    _, second = measure_to_deficit(
        [[1.0, 2.0]], upper_limit=[8.0, 4.0], normalization_factor=factor
    )
    assert np.isnan(factor[0])
    assert_allclose(first, [4, 2])
    assert_allclose(second, [8, 2])


@pytest.mark.parametrize("prediction", [42, [42], [[42]]])
@pytest.mark.parametrize("channel", ["performance_model", "feasibility_model"])
def test_surrogate_mapping_rejects_missing_result_rows(prediction: object, channel: str) -> None:
    """Verify that each predictive channel must return one row per requested design."""
    mapping = SurrogateMapping(**{channel: lambda _: prediction})
    with pytest.raises(ValueError, match="sample"):
        mapping.response(np.array([[0.0], [1.0]]))


def test_continuous_mapping_checks_structured_collaborator_rows() -> None:
    """Verify that functional mapping objects enforce the same row-count requirement."""

    class InvalidMapping:
        """Return a deliberately incomplete response to exercise row validation."""

        def response(self, samples: np.ndarray) -> object:
            """Return one response row even when the request contains two designs.

            The wrapper must reject this mismatch to keep designs and responses paired.
            """
            return MappingResult(np.array([[42.0]]))

    mapping = ContinuousVariableMapping(InvalidMapping(), (np.array([0.0, 1.0]),))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.array([[0.0, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("sampler", [latin_hypercube_sample, point_hit_and_run_sample])
@pytest.mark.parametrize("fixed", [False, True])
def test_samplers_support_fixed_coordinate_subspaces(
    sampler: Callable[..., np.ndarray], fixed: bool
) -> None:
    """Verify that mixed boxes vary freely and all-fixed boxes return the unique feasible
    design."""
    box = Box([0.0, 2.0], [0.0 if fixed else 1.0, 2.0])
    options = (
        {"options": HitAndRunOptions(ball_walk_probability=0)}
        if sampler is point_hit_and_run_sample
        else {}
    )
    samples = sampler(box, 8, rng=np.random.default_rng(12), **options)
    assert box.classify(samples)[0].all()
    assert_allclose(samples[:, 1], 2)
    if not fixed:
        assert np.ptp(samples[:, 0]) > 0.01
    else:
        assert_allclose(samples[:, 0], 0)


@pytest.mark.parametrize("indices", [[0.9], [True], [2**64]])
def test_functional_setup_rejects_invalid_component_indices(indices: object) -> None:
    """Verify that fractional, logical and oversized component indices cannot select other
    variables.
    """
    with pytest.raises(ValueError, match="indices"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0, [[0], [1]], [[0], [2]], [1], component_indices=[indices]
        )


@pytest.mark.parametrize("bounds", [[[2], [1]], [[np.nan], [1]], [[0j], [1j]]])
def test_functional_setup_rejects_invalid_value_bounds(bounds: object) -> None:
    """Verify that functional value bounds are ordered, real, and free of not-a-number (NaN)
    values.
    """
    with pytest.raises(ValueError, match="functional_bounds"):
        ContinuousVariableMapping.from_design_spaces(lambda _: 0, [[0], [1]], bounds, [1])


@pytest.mark.parametrize(
    "facets,equations,parameter",
    [
        ([[0.5], [1]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [2]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [1]], [[np.nan, 0], [1, -1]], "equations"),
        ([[0], [1]], [[0, 0], [1, -1]], "equations"),
        ([[0], [1]], [[-1, 1], [1, -1]], "equations"),
        (np.empty((0, 1)), np.empty((0, 2)), "facets|equations"),
    ],
)
def test_direct_polytope_rejects_invalid_facets(
    facets: object, equations: object, parameter: str
) -> None:
    """Verify that construction rejects invalid geometry and identifies its input parameter.

    Facet indices and supporting equations must agree before they can classify designs.
    """
    with pytest.raises(ValueError, match=parameter):
        ConvexPolytope(np.array([[0.0], [1.0]]), facets, equations, 1)


def test_workbook_rejects_unpaired_design_and_measure_rows(tmp_path: Path) -> None:
    """Verify that a missing response row in a real two-sheet workbook cannot silently misalign
    training.
    """
    path = tmp_path / "unpaired.xlsx"
    with closing(Workbook()) as workbook:
        workbook.active.append(["design"])
        workbook.active.append([1])
        workbook.active.append([2])
        response = workbook.create_sheet("response")
        response.append(["measure"])
        response.append([3])
        workbook.save(path)
    with pytest.raises(ValueError, match="row"):
        read_workbook_model_data(path, has_header=True)


@pytest.mark.parametrize("vectorized", [True, False])
def test_single_sample_adapter_accepts_vector_outputs(vectorized: bool) -> None:
    """Verify that a vector input is one multidimensional sample with multiple output channels."""
    assert_allclose(
        evaluate_samples(lambda x: np.asarray(x) * 2, [1, 2], vectorized=vectorized), [[2, 4]]
    )


def test_ode_rejects_overflow_in_requested_time_evolution() -> None:
    """Verify that an ordinary differential equation (ODE) rejects state overflow.

    A finite derivative can still produce an unrepresentable update over a long interval.
    """
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="ODE state"):
        integrate_runge_kutta(lambda x, t: [1e308], [0, 2], [0])


def test_single_time_ode_returns_initial_state_without_derivative_work() -> None:
    """Verify that a single-time request returns the supplied initial state.

    No time interval exists, so no ordinary differential equation (ODE) step is needed.
    """

    def unavailable_derivative(x: object, t: object) -> list[float]:
        """Fail if an initial-state query attempts derivative evaluation."""
        raise RuntimeError("Derivative is unavailable for this initial-state query")

    result = integrate_runge_kutta(unavailable_derivative, [0], [2, 3])
    assert_allclose(result.states, [[2, 3]])


def test_dimensionless_box_contains_its_unique_empty_design() -> None:
    """Verify that the unconstrained zero-dimensional product has no violating bound."""
    labels, scores = Box([], []).classify(np.empty((2, 0)))
    assert labels.all()
    assert np.isneginf(scores).all()


def test_hit_and_run_rejects_nan_radius_factor() -> None:
    """Verify that a NaN (not a number) or infinite radius update cannot disable adaptation
    validation."""
    with pytest.raises(ValueError, match="ball_walk_radius_update_factor"):
        HitAndRunOptions(ball_walk_radius_update_factor=np.nan)


@pytest.mark.parametrize("operation", ["grid", "hessian"])
def test_numerical_budgets_reject_before_callbacks(operation: str) -> None:
    """Verify that oversized work is rejected before invoking an expensive collaborator."""

    def forbidden(_: object) -> None:
        """Fail if preflight invokes the model despite the declared evaluation limit."""
        pytest.fail("callback evaluated beyond resource policy")

    policy = ResourceBudgetPolicy(maximum_evaluations=1)
    with pytest.raises(OverflowError, match="maximum_evaluations"):
        if operation == "grid":
            compute_design_space_grid_value(
                forbidden, Box([0], [1]), number_points=2, resource_policy=policy
            )
        else:
            hessian(forbidden, [[1]], resource_policy=policy)


def test_hessian_can_omit_trace_without_changing_derivatives() -> None:
    """Verify that trace retention is independent of numerical Hessian and gradient values."""
    result = hessian(lambda x: np.sum(x * x, axis=1), [[1.0, 2.0]], retain_evaluation_trace=False)
    assert_allclose(result.values[0, 0], [[2, 0], [0, 2]], atol=1e-6)
    assert_allclose(result.gradient_values[0, 0], [2, 4], atol=1e-8)
    assert result.evaluation_points.size == 0


def test_logger_only_archive_does_not_redirect_console(tmp_path: Path) -> None:
    """Verify that concurrent users can capture a selected logger without process-wide stream
    mutation.
    """
    logger = logging.Logger("audit-logger-only", level=logging.INFO)
    stdout = sys.stdout
    with RunArchive("logger", root=tmp_path, logger=logger, capture_console=False) as archive:
        assert sys.stdout is stdout
        logger.info("saved marker")
        path = archive.path
    assert "saved marker" in (path / "Console Output.txt").read_text()


@pytest.mark.parametrize("load", [0.0, -1.0])
@pytest.mark.parametrize("extra_load", [0.0, 0.3])
def test_application_trusses_support_each_loaded_degree(load: float, extra_load: float) -> None:
    """Verify that material wrappers and finite movable adapters handle zero, one and multiple
    loaded degrees of freedom (DOFs).
    """
    definition = two_bar_definition(load=load)
    forces = definition.node_forces.copy()
    forces[2, 0] = extra_load
    # A prescribed degree of freedom (DOF) is still a requested loaded displacement.
    forces[0, 0] = 0.2
    definition = replace(definition, node_forces=forces)
    basic = np.array([[0.1, 0.02, 100.0, 0.1, 0.02, 100.0]])
    fixed = evaluate_truss_bar_properties_fixed_material(
        basic, definition, density=1.0, yield_strength=10.0
    )
    dependent = evaluate_truss_bar_properties_dependent_material(
        basic,
        definition,
        density_estimator=lambda _: np.array(1.0),
        yield_strength_estimator=lambda _: np.array(10.0),
    )
    full = evaluate_truss_bar_properties(
        [[0.1, 0.02, 100.0, 1.0, 10.0, 0.1, 0.02, 100.0, 1.0, 10.0]], definition
    )
    assert_allclose(fixed.performance, dependent.performance)
    assert_allclose(fixed.performance, full.performance)
    # For symmetric bars, L=sqrt(5)/2, Kxx=8EA/(5L), and Kyy=2EA/(5L).
    # L is bar length, E is Young modulus, and A is cross-section area.
    area = 0.0036 * np.pi
    load_scale = np.sqrt(load**2 + extra_load**2 + 0.2**2)
    expected_displacement = (
        5 * np.sqrt(5) * (extra_load**2 / 16 + load**2 / 4) / (100 * area * load_scale)
    )
    expected_stresses = np.abs(
        np.array(
            [
                np.sqrt(5) * (extra_load / 4 + load / 2),
                np.sqrt(5) * (extra_load / 4 - load / 2),
            ]
        )
    ) / (10 * area)
    assert_allclose(fixed.performance[0, 0], expected_displacement, rtol=1e-12, atol=1e-12)
    assert_allclose(fixed.performance[0, 2:4], expected_stresses, rtol=1e-12, atol=1e-12)
    assert fixed.performance.shape[1] == len(truss_performance_names(definition))
    mapped = CallableMapping(lambda _: fixed.to_mapping_result()).response(np.array([[0.0]]))
    assert np.isfinite(mapped.performance).all()
    movable = partial(
        evaluate_movable_node_truss,
        definition=definition,
        cross_section_areas=1.0,
        young_moduli=100.0,
        available_measures_only=True,
    )
    movable_performance = (
        SurrogateMapping(performance_model=movable).response(np.empty((1, 0))).performance
    )
    assert np.isfinite(movable_performance).all()
    assert_allclose(movable_performance[0, 0], expected_displacement * area, rtol=1e-12, atol=1e-12)
    assert_allclose(
        movable_performance[0, 1:3], expected_stresses * 10 * area, rtol=1e-12, atol=1e-12
    )


def test_linear_truss_strain_and_reused_geometry_follow_changed_materials() -> None:
    """Verify that reused geometry preserves constitutive consistency without reusing stale
    stiffness.
    """
    model = TrussModel(
        [[0.0, 0.0], [1.0, 1.0]],
        [[0, 1]],
        [1.0],
        [1.0],
        [[0.0, 0.0], [1.0, 0.0]],
        [[True, True], [False, True]],
    )
    geometry = prepare_truss_geometry(model)
    result = analyze_truss(model, geometry=geometry)
    # Projecting axial stiffness onto the only free x coordinate gives half the axial stiffness.
    assert_allclose(result.displacements, [[0, 0], [2 * np.sqrt(2), 0]], atol=1e-12)
    assert_allclose(result.strain, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.stress, [np.sqrt(2)], atol=1e-12)
    assert_allclose(result.strain, result.stress, atol=1e-12)
    stiffened = analyze_truss(replace(model, young_moduli=np.array([2.0])), geometry=geometry)
    assert_allclose(stiffened.displacements, result.displacements / 2, atol=1e-12)
    assert_allclose(stiffened.stress, result.stress, atol=1e-12)
