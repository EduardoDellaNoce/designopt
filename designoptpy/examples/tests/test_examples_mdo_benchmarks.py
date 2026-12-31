# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the multidisciplinary design optimization (MDO) comparison lessons."""

import numpy as np
import pytest

from designoptpy import mdo
from examples.multidisciplinary_optimization import _benchmarks, benchmarks, mixed_units


def test_failed_feedback_does_not_hide_the_other_solutions() -> None:
    """The slow iteration exhausts its sweep limit even though the equations have a root."""
    study = benchmarks.run(case="ill-conditioned", results_folder=None, show_figures=False)
    mdf, *others = study.runs
    assert not mdf.success and mdf.status == "analysis_failed"
    for result in others:
        assert result.success and result.feasible and result.design is not None
        np.testing.assert_allclose(result.design, [1.0], atol=1e-5)
        assert result.objective_value == pytest.approx(1.0, abs=1e-5)


def test_span_integration_preserves_the_lift_at_every_resolution() -> None:
    """Changing aerodynamic work must preserve the equilibrium over the design range."""
    size = np.array([0.75, 1.0, 3.0])
    lift = 3 * size / (2 * size + 1)
    for count in (1, 257):
        model, start = _benchmarks.wing(strips=count)
        analysis = mdo.analyze(model, size[:, None], initial_couplings=start)
        assert analysis.converged.all()
        np.testing.assert_allclose(analysis.values[:, 1], lift, atol=1e-9)
        np.testing.assert_allclose(analysis.values[:, 2], lift / (2 * size), atol=1e-9)


def test_two_feedback_groups_propagate_the_checked_upstream_solution() -> None:
    """The downstream loop must see each converged input even when declared first."""
    model, start = _benchmarks.loops()
    analysis = mdo.analyze(model, [[1.0], [2.0]], initial_couplings=start)
    assert analysis.converged.all()
    np.testing.assert_allclose(analysis.values, [[1.0] * 5, [2.0] * 5], atol=1e-9)


def test_convergence_can_select_an_infeasible_branch() -> None:
    """At the same design, only one of the three equilibria satisfies the requirement."""
    for seed in (-1.0, 0.0, 1.0):
        model, start = _benchmarks.branches(initial_response=seed)
        trial = mdo.formulate(model, mdo.MDF(), initial_couplings=start).evaluate([2.0])
        np.testing.assert_allclose(trial.values[0], [2, 2 * seed, 2 * seed])
        np.testing.assert_allclose(trial.inequalities[0], [1 - 2 * seed])


@pytest.mark.parametrize(("si", "area", "flow"), [(False, 2.0, 10.0), (True, 2e-6, 0.01)])
def test_wire_units_preserve_the_equilibrium_and_active_optimum(
    si: bool, area: float, flow: float
) -> None:
    """Physical coordinates must give the same cost and temperature after unit conversion."""
    model, start = mixed_units.problem(si=si, strips=7)
    form = mdo.formulate(model, mdo.MDF(), initial_couplings=start)
    a = np.array([1.0, 0.8, 1.3])
    q = np.array([1.0, 1.2, 1.2])
    trial = form.evaluate(np.column_stack((area * a, flow * q)))
    rise = 100 / (2.4 * a * q - 0.4)
    np.testing.assert_allclose(trial.values[:, 2], 2.4 * q * rise)
    np.testing.assert_allclose(trial.values[:, 3], rise)
    np.testing.assert_allclose(trial.objectives, 2 * a + q**2)
    np.testing.assert_allclose(trial.inequalities[:, 0], rise / 50 - 1, atol=1e-8)
    study = mixed_units.run(si=si, strips=7, results_folder=None, show_figures=False)
    for result in study.runs:
        assert result.success and result.feasible and result.design is not None
        np.testing.assert_allclose(result.design / [area, flow], [1, 1], atol=1e-4)
        assert result.objective_value == pytest.approx(3.0, abs=1e-6)


def test_wire_reads_the_mean_while_the_limit_reads_the_peak() -> None:
    """An inconsistent peak must change the limit without changing wire power."""
    model, start = mixed_units.problem(vector=True)
    form = mdo.formulate(model, mdo.SAND(gradient="analytical"), initial_couplings=start)
    trial = form.evaluate([2.0, 10.0, 120.0, 50.0, 90.0])
    np.testing.assert_allclose(trial.governing, [[0.0, 0.0, -10.0]], atol=1e-12)
    np.testing.assert_allclose(trial.inequalities, [[-0.1]])


def test_wire_vector_solution_agrees_with_the_active_peak_limit() -> None:
    """The analytical formulations must agree on both components in physical units."""
    study = mixed_units.run(si=True, vector=True, results_folder=None, show_figures=False)
    for result in study.runs:
        assert result.success and result.feasible and result.consistent
        assert result.objective_value == pytest.approx(3.0, abs=1e-6)
        if isinstance(result, mdo.MdoResult):
            assert result.architecture.gradient is not None
            assert result.final is not None
            np.testing.assert_allclose(
                result.final.values[0], [2e-6, 0.01, 120, 50, 100], rtol=1e-5
            )
        else:
            assert result.final is not None
            np.testing.assert_allclose(result.final.responses, [120, 50, 100], rtol=1e-5)
