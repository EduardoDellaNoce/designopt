# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check application truss measures for several loaded degrees of freedom and optional outputs.

A degree of freedom (DOF) is one nodal displacement coordinate. The symmetric two-bar truss has
bar length L = sqrt(5)/2, horizontal stiffness 8EA/(5L), and vertical stiffness 2EA/(5L), with
Young modulus E and cross-section area A. These formulas give the expected displacement in the
load direction and the bar stresses. The fixed-material wrapper expands the same bar
properties, so both tube entry points must agree.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import CallableMapping, MappingResult
from designoptpy.truss import (
    TrussApplicationDefinition,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material,
    truss_performance_names,
    two_bar_definition,
)

# A tube with outer radius 0.1 and wall thickness 0.02 has area pi*(0.1**2 - 0.08**2).
_TUBE_AREA = 0.0036 * np.pi


def _loaded_definition(load: float, extra_load: float) -> TrussApplicationDefinition:
    """Return the two-bar truss with vertical load, horizontal load, and a supported-node load.

    Parameters
    ----------
    load : float
        Applied force component in units consistent with the truss stiffness.
    extra_load : float
        Additional horizontal force component at the free node.

    Returns
    -------
    TrussApplicationDefinition
        Truss geometry, supports, loads, and properties specified above.

    Notes
    -----
    The supported node carries horizontal force 0.2. A load on a prescribed degree of freedom (DOF)
    still belongs to the requested load direction.
    """
    definition = two_bar_definition(load=load)
    forces = definition.node_forces.copy()
    forces[2, 0] = extra_load
    forces[0, 0] = 0.2
    return replace(definition, node_forces=forces)


def _expected_response(load: float, extra_load: float, area: float) -> tuple[float, np.ndarray]:
    """Return the load-direction displacement and the two bar stresses for Young's modulus 100.

    Parameters
    ----------
    load : float
        Applied force component in units consistent with the truss stiffness.
    extra_load : float
        Additional horizontal force component at the free node.
    area : float
        Positive bar cross-section area in consistent squared-length units.

    Returns
    -------
    tuple[float, np.ndarray]
        ``(displacement, np.abs(forces) / area)``.

    Notes
    -----
    The formula assumes Young's modulus 100 and two bars of length sqrt(5)/2. The force 0.2 on a
    supported coordinate contributes to load normalization, but causes no displacement.
    This reference uses ordinary double-precision magnitudes. It does not provide scaled norm
    evaluation for extreme forces.
    """
    load_scale = np.sqrt(load**2 + extra_load**2 + 0.2**2)
    displacement = 5 * np.sqrt(5) * (extra_load**2 / 16 + load**2 / 4) / (100 * area * load_scale)
    forces = np.sqrt(5) * np.array([extra_load / 4 + load / 2, extra_load / 4 - load / 2])
    return displacement, np.abs(forces) / area


@pytest.mark.parametrize("load", [0.0, -1.0])
@pytest.mark.parametrize("extra_load", [0.0, 0.3])
def test_material_wrappers_give_the_analytic_response_for_each_loaded_degree(
    load: float, extra_load: float
) -> None:
    """Zero, one, and several loaded degrees of freedom (DOFs) give the same analytic response in
    both entry points.

    Parameters
    ----------
    load : float
        Case value: ``0.0``, ``-1.0``.
    extra_load : float
        Case value: ``0.0``, ``0.3``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent tube entry points from disagreeing on projected displacement and normalized
    bar stress.
    """
    definition = _loaded_definition(load, extra_load)
    fixed = evaluate_truss_bar_properties_fixed_material(
        [[0.1, 0.02, 100.0, 0.1, 0.02, 100.0]], definition, density=1.0, yield_strength=10.0
    )
    full = evaluate_truss_bar_properties(
        [[0.1, 0.02, 100.0, 1.0, 10.0, 0.1, 0.02, 100.0, 1.0, 10.0]], definition
    )
    assert_allclose(fixed.performance, full.performance)
    displacement, stresses = _expected_response(load, extra_load, _TUBE_AREA)
    assert_allclose(fixed.performance[0, 0], displacement, rtol=1e-12, atol=1e-12)
    # Stress-to-yield ratios divide each stress by the yield strength 10.
    assert_allclose(fixed.performance[0, 2:4], stresses / 10, rtol=1e-12, atol=1e-12)
    assert fixed.performance.shape[1] == len(truss_performance_names(definition))


@pytest.mark.parametrize("load", [0.0, -1.0])
@pytest.mark.parametrize("extra_load", [0.0, 0.3])
def test_movable_truss_gives_the_analytic_response_for_each_loaded_degree(
    load: float, extra_load: float
) -> None:
    """Without density and inertia, the columns are displacement and the two bar stresses.

    Parameters
    ----------
    load : float
        Case value: ``0.0``, ``-1.0``.
    extra_load : float
        Case value: ``0.0``, ``0.3``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent movable-node evaluation from losing the load projection or adding
    unavailable optional measures.
    """
    performance = evaluate_movable_node_truss(
        np.empty((1, 0)),
        _loaded_definition(load, extra_load),
        cross_section_areas=1.0,
        young_moduli=100.0,
    ).performance
    assert performance.shape == (1, 3)
    assert np.isfinite(performance).all()
    displacement, stresses = _expected_response(load, extra_load, 1.0)
    assert_allclose(performance[0, 0], displacement, rtol=1e-12, atol=1e-12)
    assert_allclose(performance[0, 1:3], stresses, rtol=1e-12, atol=1e-12)


def test_tube_evaluator_serves_directly_as_a_mapping() -> None:
    """A mapping that calls the evaluator returns its measures and its column names.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent truss mapping composition from changing measures, feasibility deficits, or
    column names.
    """
    definition = two_bar_definition(load=-1.0)

    def evaluate(designs: np.ndarray) -> MappingResult:
        """Evaluate two unit-density tubes with yield strength ten.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Evaluate two unit-density tubes with yield strength ten.
        """
        return evaluate_truss_bar_properties_fixed_material(
            designs, definition, density=1.0, yield_strength=10.0
        )

    designs = np.array([[0.1, 0.02, 100.0, 0.1, 0.02, 100.0]])
    direct = evaluate(designs)
    mapped = CallableMapping(evaluate).response(designs)
    assert_allclose(mapped.performance, direct.performance, rtol=1e-14, atol=1e-14)
    assert_allclose(mapped.physical_feasibility, direct.physical_feasibility, atol=1e-14)
    assert mapped.metadata == truss_performance_names(definition, normalized_stress=True)


def test_thin_wall_geometry_deficit_is_wall_thickness_minus_outer_radius() -> None:
    """Thickness 0.002 and outer radius 0.02 give the satisfied deficit 0.002 - 0.02 = -0.018.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a valid thin wall from receiving the wrong thickness-minus-radius
    feasibility sign.
    """
    result = evaluate_truss_bar_properties(
        np.array([[0.02, 0.002, 200e9, 7800.0, 250e6] * 2]), two_bar_definition()
    )
    assert_allclose(result.physical_feasibility, [[-0.018, -0.018, -np.inf]], atol=1e-15)


def test_movable_node_model_reconstructs_geometry_and_optional_outputs() -> None:
    """Missing coordinates, represented by not a number (NaN), are filled for each sample.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Absent density and inertia omit the mass and buckling columns. Two symmetric bars have L =
    sqrt(5)/2 and vertical stiffness 2EA/(5L). Density 7800 gives mass 7.8*sqrt(5). The compressed
    bar has Euler buckling demand sqrt(5)/(32*pi**2); the tensioned bar has none.

    Regression: Prevent coordinate reconstruction from changing analytic responses or optional
    mass and buckling columns.
    """
    base = two_bar_definition(load=-1000.0)
    movable = TrussApplicationDefinition(
        np.array([[0.0, 0.0], [0.0, 1.0], [np.nan, np.nan]]),
        base.prescribed_displacements,
        base.node_forces,
        base.connectivity,
    )
    no_optional = evaluate_movable_node_truss(
        np.array([[1.0, 0.5]]), movable, cross_section_areas=1e-3, young_moduli=200e9
    ).performance
    assert_allclose(
        no_optional,
        [[5 * np.sqrt(5) / 800_000, 500_000 * np.sqrt(5), 500_000 * np.sqrt(5)]],
        rtol=1e-12,
        atol=1e-10,
    )
    complete = evaluate_movable_node_truss(
        np.array([[1.0, 0.5]]),
        movable,
        cross_section_areas=1e-3,
        young_moduli=200e9,
        density=7800.0,
        moments_of_inertia=1e-7,
    ).performance
    assert complete.shape == (1, 6)
    assert np.all(np.isfinite(complete))
    assert_allclose(complete[0, [0, 2, 3]], no_optional[0], rtol=1e-12)
    assert_allclose(complete[0, 1], 7.8 * np.sqrt(5), rtol=1e-12)
    assert_allclose(complete[0, -2:], [np.sqrt(5) / (32 * np.pi**2), 0.0], rtol=1e-12, atol=1e-12)
