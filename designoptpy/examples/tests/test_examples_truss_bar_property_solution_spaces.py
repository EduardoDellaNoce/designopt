# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the cases, the requirement limits, and the input checks of the element-property study."""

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
    """Run a small element-property study of the 2-bar planar truss once for this module."""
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
    """Each case holds the box, planar, and corner searches, each with its validation."""
    cases = small_study.cases
    assert [(case.variables_per_element, case.sample_count) for case in cases] == [(3, 20), (2, 20)]
    layouts = [
        tuple(tuple(int(i) for i in part) for part in case.component_layout.indices)
        for case in cases
    ]
    # One component per bar: (r, t, E) per bar, or (t, E) when the radius is fixed.
    assert layouts == [((0, 1, 2), (3, 4, 5)), ((0, 1), (2, 3))]
    assert cases[0].fixed_radius is None
    # The fixed radius is the middle of the radius bounds.
    assert cases[1].fixed_radius == pytest.approx(0.11, rel=1e-15)
    for case in cases:
        assert [search.method for search in case.methods] == ["box", "planar", "corner"]
        for search in case.methods:
            validation = search.validation
            assert validation is not None
            assert validation.draw_count == 50
            # A component region that cannot be filled reports no in-region draw and no purity.
            if validation.empirical_purity is None:
                assert validation.in_region_count == 0
            else:
                assert 0.0 <= validation.empirical_purity <= 1.0


def test_bar_property_limits_bracket_the_midpoint_tip_displacement(
    small_study: BarPropertyStudy,
) -> None:
    """The tip displacement of the midpoint design sets limits of 0.9 and 1.1 times it."""
    for case in small_study.cases:
        # The midpoint tube has r = 0.11 m, t = 0.011 m, and E = 122.5e9 Pa. Interpolation between
        # the 116e9 and 200e9 table entries gives its density and yield strength. Under 60 kN the
        # 2-bar truss then has this tip displacement and mass. Both cases share the initial design,
        # because the fixed radius is the middle of the radius bounds.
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
    """A repeated modulus raises ``ValueError`` before the run folder exists."""
    with pytest.raises(ValueError, match="material table"):
        run(
            # All three sequences have length 2; two entries with one modulus give no interpolation
            # interval.
            material_youngs_modulus=(70e9, 70e9),
            material_density=(2700.0, 2700.0),
            material_yield_strength=(110e6, 110e6),
            results_folder=tmp_path,
            show_figures=False,
        )
    assert list(tmp_path.iterdir()) == []
