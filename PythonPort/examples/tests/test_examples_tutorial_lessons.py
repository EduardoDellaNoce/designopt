"""Check the values that the tutorial lessons and starting recipes return.

Each lesson uses small controlled designs with hand-computed or bounded expected results.
Stochastic lessons, which use random samples or choices, are checked through invariants such as
bounds, positive widths, and finite values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from examples.tutorials.starting_recipes import run_budget_limited_point, run_point, run_region
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson
from examples.tutorials.tutorial_04_multi_fidelity import run as multi_fidelity
from examples.tutorials.tutorial_05_compensation import run as compensation_lesson
from examples.tutorials.tutorial_06_point_optimization import run as point_lesson
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson
from examples.tutorials.tutorial_08_requirement_spaces import run as requirement_lesson
from examples.tutorials.tutorial_09_component_solution_space import run as component_lesson


def test_mapping_lesson_returns_analytic_distances() -> None:
    """Verify hand-computed distances from the mapping lesson's teaching fixtures.

    These fixtures are controlled designs with known expected distances.
    The result retains one response column."""
    assert_allclose(mapping_lesson(), [[np.sqrt(3.0)], [0.0], [1.0]], atol=1e-12)


def test_box_lesson_returns_nonempty_region_inside_its_domain() -> None:
    """The stochastic (using random samples or choices) box result stays bounded and has
    positive width."""
    box = box_lesson().candidate_box
    assert np.all(box.lower >= -1.5) and np.all(box.upper <= 1.5)
    assert np.all(box.upper > box.lower)


def test_surrogate_lesson_returns_finite_nonnegative_validation_errors() -> None:
    """Independent held-out errors remain interpretable for both surrogate families."""
    errors = surrogate_lesson()
    assert {"polynomial", "gaussian_process"} <= errors.keys()
    assert all(np.isfinite(error) and error >= 0.0 for error in errors.values())


def test_surrogate_lesson_gaussian_process_follows_the_oscillation() -> None:
    """A constant prediction has validation RMSE 0.31, the spread of the withheld values.

    The fitted Gaussian process must do much better than that collapse.
    """
    errors = surrogate_lesson()
    assert errors["gaussian_process"] < 0.05
    assert 0.1 < errors["gaussian_process_length_scale"] < 2.0


def test_multi_fidelity_corrects_the_boundary_classification() -> None:
    """Radius 1.02 is falsely feasible at low fidelity and corrected to infeasible."""
    result = multi_fidelity()
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-1.0, 0.0404, 2.6], atol=1e-10)
    assert result.metadata is not None


def test_compensation_lesson_retains_feasible_compensating_designs() -> None:
    """Returned optimized B designs satisfy their bounds and physical requirements."""
    compensation = compensation_lesson()
    assert np.all(compensation.performance_deficit <= 1e-6)
    assert compensation.metadata is not None
    for sample in compensation.metadata.samples:
        assert sample.b_space_optimal is not None
        assert np.all((sample.b_space_optimal >= 0.0) & (sample.b_space_optimal <= 1.0))


def test_point_lesson_retains_analytic_optimum() -> None:
    """Direct point return values carry the known quadratic optimum."""
    result = point_lesson()
    assert result.success
    assert_allclose(result.point, [1.0, -2.0], atol=1e-5)


def test_batch_lesson_returns_finite_evidence_for_different_sample_budgets() -> None:
    """Seeded (using a specified random-generator initial value) study outcomes expose each
    requested variant's workload and estimate."""
    study = batch_lesson()
    runs = {run.case.id: run for run in study.runs}
    assert {"small", "large"} <= runs.keys()
    assert (
        runs["small"].case.options["number_samples"] < runs["large"].case.options["number_samples"]
    )
    assert all(np.isfinite(run.result["sample_mean"]) for run in study.runs)


def test_requirement_lesson_returns_inclusive_omega_labels() -> None:
    """The four controlled designs distinguish each requirement-space convention."""
    labels = requirement_lesson()
    assert_array_equal(labels["Omega0"][0], [True, True, False, False])
    assert_array_equal(labels["Omega1"][0], [True, False, False, False])
    assert_array_equal(labels["Omega3"][0], [True, True, False, True])


def test_component_lesson_returns_nonempty_regions_inside_their_domains() -> None:
    """Stochastic (using random samples or choices) component results satisfy physical bounds
    and viable measures."""
    components = component_lesson().candidate_regions
    for region, lower, upper in zip(components, [-2.0, -1.0], [2.0, 1.0], strict=True):
        assert region.measure > 0.0
        assert np.all(region.bounds.lower >= lower)
        assert np.all(region.bounds.upper <= upper)


def test_starting_recipes_bound_work_and_export_owned_headless_figure(tmp_path: Path) -> None:
    """The constrained answer is formula-based and the separate region check stays in its box."""
    point = run_point()
    assert_allclose(point.point, [0.5, 0.5], atol=1e-5)
    assert_allclose(point.objective_value, 0.5, atol=1e-5)
    region = run_region(iterations=2, validation_samples=20, figure_path=tmp_path / "region.png")
    assert 0.0 <= region.purity <= 1.0
    box = region.optimization.candidate_box
    assert np.all(region.validation_samples >= box.lower)
    assert np.all(region.validation_samples <= box.upper)
    assert np.all(box.lower >= -1.25) and np.all(box.upper <= 1.25)
    assert np.isfinite(region.validation_samples).all()
    assert (tmp_path / "region.png").read_bytes().startswith(b"\x89PNG")


def test_budget_limited_recipe_retains_feasible_incumbent_without_convergence() -> None:
    """One objective row preserves a checked design while exposing budget termination."""
    result = run_budget_limited_point()
    assert result.budget_exhausted and not result.converged and not result.success
    assert result.counts.objective <= 1
    assert result.counts.constraints <= 200
    assert np.all((result.point >= 0.0) & (result.point <= 2.0))
    assert np.sum(result.point) <= 1.0 + 1e-6
    assert_allclose(result.point, [0.25, 0.25], atol=1e-12)
    assert_allclose(result.objective_value, 1.125, atol=1e-12)
