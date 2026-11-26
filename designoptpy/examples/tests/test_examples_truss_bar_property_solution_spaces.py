# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the cases, the requirement limits, and the input checks of the element-property study.

The study runs one case per variable count per element and sample count, with three validated
methods each. The tip displacement of the initial design sets the requirement limits, and an
invalid material table stops the call before it creates a run folder. Every study call passes
``results_folder=None`` or a temporary folder and ``show_figures=False``, so no test writes into
the repository tree or opens a window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from examples.application_examples.truss_bar_property_solution_spaces import (
    BarPropertyStudy,
    run,
)


@pytest.fixture(scope="module")
def small_study() -> BarPropertyStudy:
    """Run a small element-property study of the 2-bar planar truss once for this module.

    No inputs.

    Returns
    -------
    BarPropertyStudy
        Two cases, three and then two variables per element, each with 20 samples per
        iteration, 2 iterations per phase, 10 to 100 padding rows, and 50 validation draws per
        region. No file is written and no figure is drawn.

    Notes
    -----
    A module-scoped fixture runs the searches once for the tests that read the same study.
    """
    return run(
        topology="2-bar-planar",
        variables_per_element=(3, 2),
        sample_counts=(20,),
        maximum_iterations_per_phase=2,
        minimum_padding=10,
        maximum_padding=100,
        validation_samples=50,
        results_folder=None,
        show_figures=False,
        logging_level=None,
    )


def test_bar_property_study_runs_every_case_with_three_validated_methods(
    small_study: BarPropertyStudy,
) -> None:
    """Each case holds the box, planar, and corner searches, each with its validation.

    Parameters
    ----------
    small_study : BarPropertyStudy
        Study of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The 2-bar truss has two components, one per bar. With three variables per element, bar 0
    holds columns 0 to 2 (``r, t, E``) and bar 1 columns 3 to 5. With two, the radius is fixed
    at the middle of the radius bounds, 0.11 m, and each bar holds two columns. A validation
    requests 50 draws; a component region that cannot be filled reports no in-region draw and
    an unavailable purity.

    Regression: a missing case, method, or validation, or a wrong component split.
    """
    cases = small_study.cases
    assert [(case.variables_per_element, case.sample_count) for case in cases] == [(3, 20), (2, 20)]
    layouts = [
        tuple(tuple(int(i) for i in part) for part in case.component_layout.indices)
        for case in cases
    ]
    assert layouts == [((0, 1, 2), (3, 4, 5)), ((0, 1), (2, 3))]
    assert cases[0].fixed_radius is None
    assert cases[1].fixed_radius == pytest.approx(0.11, rel=1e-15)
    for case in cases:
        assert [search.method for search in case.methods] == ["box", "planar", "corner"]
        for search in case.methods:
            validation = search.validation
            assert validation is not None
            assert validation.draw_count == 50
            if validation.empirical_purity is None:
                assert validation.in_region_count == 0
            else:
                assert 0.0 <= validation.empirical_purity <= 1.0


def test_bar_property_limits_bracket_the_midpoint_tip_displacement(
    small_study: BarPropertyStudy,
) -> None:
    """The tip displacement of the midpoint design sets limits of 0.9 and 1.1 times it.

    Parameters
    ----------
    small_study : BarPropertyStudy
        Study of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The midpoint tube has r = 0.11 m, t = 0.011 m, and E = 122.5e9 Pa. Linear interpolation
    between the 116e9 and 200e9 entries of the default table gives the density
    4759.226190476191 kg/m^3 and the yield strength 1126488095.2380953 Pa; the mass of the two
    bars is 76.86173649553633 kg. The 2-bar truss under 60 kN then has the tip displacement
    1.8954892812771585e-4 m. The two cases share the initial design, because the fixed radius
    is the middle of the radius bounds. Only column 0 has limits; every other column has
    ``-inf`` and ``+inf``.

    Regression: limits from the wrong design or column.
    """
    for case in small_study.cases:
        displacement = case.initial_performance[0]
        assert displacement == pytest.approx(1.8954892812771585e-4, rel=1e-9)
        assert case.initial_performance[1] == pytest.approx(76.86173649553633, rel=1e-9)
        assert case.performance_lower[0] == pytest.approx(0.9 * displacement, rel=1e-15)
        assert case.performance_upper[0] == pytest.approx(1.1 * displacement, rel=1e-15)
        assert np.all(case.performance_lower[1:] == -np.inf)
        assert np.all(case.performance_upper[1:] == np.inf)


def test_bar_property_study_rejects_an_invalid_material_table_before_writing(
    tmp_path: Path,
) -> None:
    """A repeated modulus raises ValueError before the run folder exists.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Empty temporary results folder of pytest.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The three sequences have length 2, so only the repeated modulus is wrong: two entries with
    one modulus give no interpolation interval.

    Regression: a repeated modulus that is accepted, or a run folder for an invalid call.
    """
    with pytest.raises(ValueError, match="material table"):
        run(
            material_youngs_modulus=(70e9, 70e9),
            material_density=(2700.0, 2700.0),
            material_yield_strength=(110e6, 110e6),
            results_folder=tmp_path,
            show_figures=False,
        )
    assert list(tmp_path.iterdir()) == []
