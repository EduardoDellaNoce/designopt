# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the values that the tutorial lessons and starting recipes return.

Each lesson uses small controlled designs with hand-computed or bounded expected results.
Stochastic lessons use random samples or choices. Their checks use invariants such as bounds,
positive widths, and finite values, and an independent sampled purity.

Every call opts out of the default outputs explicitly. Lessons without a figure or a results
file pass ``results_folder=None`` and write no file. Lessons with a figure or a results file
record their run in a temporary folder and pass ``show_figures=False`` where they draw: the
figures are saved there as Portable Network Graphics (PNG) files and closed, ``Results.json``
holds the settings and numbers of the run, and no window opens.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from designoptpy.sso import BoxSsoOptions, CompensationEvaluationMetadata
from examples.tutorials.starting_recipes import run_budget_limited_point, run_point, run_region
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_02_box_solution_space import sampled_purity as box_purity
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson
from examples.tutorials.tutorial_04_multi_fidelity import run as multi_fidelity
from examples.tutorials.tutorial_05_compensation import lesson_options as compensation_options
from examples.tutorials.tutorial_05_compensation import run as compensation_lesson
from examples.tutorials.tutorial_06_point_optimization import run as point_lesson
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson
from examples.tutorials.tutorial_08_requirement_spaces import lesson_options as requirement_options
from examples.tutorials.tutorial_08_requirement_spaces import run as requirement_lesson
from examples.tutorials.tutorial_09_component_solution_space import (
    PRODUCT_VOLUME,
)
from examples.tutorials.tutorial_09_component_solution_space import (
    lesson_options as component_options,
)
from examples.tutorials.tutorial_09_component_solution_space import run as component_lesson
from examples.tutorials.tutorial_10_independent_replicates import run as replicate_lesson

PNG_SIGNATURE = b"\x89PNG"


def test_mapping_lesson_returns_analytic_distances_and_worked_deficits() -> None:
    """Verify the distances, the worked deficits, and the evaluator call of the mapping lesson.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Distances from [1,1,1] are sqrt(3) for the origin, zero at the target, and one for
    [2,1,1]; the result retains one response column.

    For ``2 <= y <= 5`` and scale 3, the deficit ``max((2 - y)/3, (y - 5)/3)`` is 1/3 for
    ``y = 1``, -1/3 for ``y = 3``, and 1/3 for ``y = 6``. Only the middle row is good. One
    requirement per row makes each score equal to its deficit. The distance evaluator divides
    by the limit 5: ``[3, 4, 0]`` has distance 5 and deficit 0 (good, on the limit), and
    ``[6, 0, 0]`` has distance 6 and deficit 0.2 (bad).

    Regression: the lesson teaching a deficit formula or label rule that the library does
    not implement, or the mapping changing its distances or response-column shape.
    """
    lesson = mapping_lesson(results_folder=None)
    assert_allclose(lesson.distances, [[np.sqrt(3.0)], [0.0], [1.0]], atol=1e-12)
    assert_allclose(lesson.worked_deficits, [[1 / 3], [-1 / 3], [1 / 3]], atol=1e-12)
    assert_array_equal(lesson.worked_labels, [False, True, False])
    assert_allclose(lesson.worked_scores, [1 / 3, -1 / 3, 1 / 3], atol=1e-12)
    assert_allclose(lesson.evaluator_deficits, [[0.0], [0.2]], atol=1e-12)
    assert_array_equal(lesson.evaluator_labels, [True, False])


def test_box_lesson_returns_disk_and_sphere_boxes_and_saves_their_figures(tmp_path: Path) -> None:
    """Both boxes stay in their domains, and the sphere part saves its figures and results.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figures and results.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Independent uniform samples in the disk box estimate its purity. The search aims at boxes
    whose sampled designs are acceptable, so a purity below 0.9 would mean a wrong box. The
    sphere box must lie in ``[-6, 6] ** 3`` with positive widths. The largest cube in the
    ball of radius 5 has the half-width ``5 / sqrt(3)`` and the volume
    ``(10 / sqrt(3)) ** 3 = 192.45008972987532``. Each projection pair holds 300 designs, and
    every design is good or bad, so the good and bad counts of a pair sum to 300.

    Regression: the sphere part, its figures, or its saved results disappearing, or a wrong
    analytic cube.
    """
    lesson = box_lesson(
        sphere_search_options=BoxSsoOptions(
            number_samples=40,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=3,
            save_candidate_box_before_trim=True,
            save_candidate_box_after_trim=True,
        ),
        projection_samples=300,
        validation_samples=1000,
        results_folder=tmp_path,
        show_figures=False,
    )
    box = lesson.disk.candidate_box
    assert np.all(box.lower >= -1.5) and np.all(box.upper <= 1.5)
    assert np.all(box.upper > box.lower)
    assert box_purity(box) >= 0.9
    sphere_box = lesson.sphere.candidate_box
    assert np.all(sphere_box.lower >= -6.0) and np.all(sphere_box.upper <= 6.0)
    assert np.all(sphere_box.upper > sphere_box.lower)
    assert_allclose(lesson.comparisons[1].reference_volume, 192.45008972987532, rtol=1e-15)
    for name in ("figure.png", "sphere_box.png", "sphere_projection.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    results = read_run_results(results_path)["results"]
    assert isinstance(results, dict)
    sphere = results["sphere"]
    assert isinstance(sphere, dict)
    projection = sphere["projection"]
    assert isinstance(projection, dict)
    assert projection["pairs"] == [[0, 1], [0, 2], [1, 2]]
    assert_array_equal(
        np.asarray(projection["good_counts"]) + np.asarray(projection["bad_counts"]), [300] * 3
    )


def test_surrogate_lesson_gaussian_process_follows_the_oscillation(tmp_path: Path) -> None:
    """Both validation errors are finite, and the Gaussian process beats a constant prediction.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figure.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Predicting the training mean everywhere gives a validation RMSE of about 0.31. The
    fitted Gaussian process must do much better than that collapse.

    Root mean square error (RMSE) compares predictions with independent validation
    observations.

    Regression: the surrogate tutorial collapsing its oscillatory fit to a near-constant prediction,
    or no longer saving its figure into the run folder.
    """
    errors = surrogate_lesson(results_folder=tmp_path, show_figures=False)
    assert np.isfinite(errors["polynomial"]) and errors["polynomial"] >= 0.0
    assert errors["gaussian_process"] < 0.05
    (figure_path,) = tmp_path.rglob("figure.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)


def test_multi_fidelity_corrects_the_boundary_classification() -> None:
    """Radius 1.02 is falsely feasible at low fidelity and corrected to infeasible.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The squared-radius deficit at radius 1.02 is 1.02**2-1=0.0404. The origin gives -1. The
    far radius-two point retains 0.9*4-1=2.6 because it is unambiguously infeasible.

    Regression: low-fidelity boundary mistakes surviving the tutorial's high-fidelity correction.
    """
    result = multi_fidelity(results_folder=None)
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-1.0, 0.0404, 2.6], atol=1e-10)
    assert result.metadata is not None


def test_compensation_lesson_finds_witnesses_and_a_wider_a_space_box(tmp_path: Path) -> None:
    """The demonstration finds witnesses only inside the disk, and the boxes stay in bounds.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figure and results.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``x3 = 0`` minimizes the distance of ``[x1, x2, x3]`` from the origin, so the best
    deficit of an A-space design is ``(sqrt(x1**2 + x2**2) - 5) / 5``: -1 for ``[0, 0]``,
    ``(sqrt(18) - 5) / 5 = -0.15147186257614303`` for ``[3, 3]``, and
    ``(sqrt(40.5) - 5) / 5 = 0.27279220613578553`` for ``[4.5, 4.5]``. Only the first two
    have a witness. The tolerance 1e-6 allows the witness solver tolerance. The largest
    square in the A-space disk of radius 5 has the half-width ``5 / sqrt(2)``.

    Regression: a lesson that reports a witness for an infeasible A design, a wrong analytic
    square, or no figure.
    """
    lesson = compensation_lesson(
        options=compensation_options(number_samples=40, maximum_iterations=3),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    deficits = lesson.demonstration.performance_deficit[:, 0]
    assert_allclose(deficits, [-1.0, -0.15147186257614303, 0.27279220613578553], atol=1e-6)
    assert_array_equal(deficits <= 0.0, [True, True, False])
    metadata = lesson.demonstration.metadata
    assert isinstance(metadata, CompensationEvaluationMetadata)
    for sample in metadata.samples:
        assert sample.b_space_optimal is not None
        assert np.all((sample.b_space_optimal >= -6.0) & (sample.b_space_optimal <= 6.0))
    box = lesson.compensation.candidate_box
    assert box.lower.shape == (2,)
    assert np.all(box.lower >= -6.0) and np.all(box.upper <= 6.0)
    assert_allclose(lesson.compensation_reference.upper, 5.0 / np.sqrt(2.0), rtol=1e-15)
    (figure_path,) = tmp_path.rglob("a_space_boxes.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    assert read_run_results(results_path)["run_name"] == "tutorial_05_compensation"


def test_point_lesson_reaches_the_analytic_optimum_and_saves_two_views(tmp_path: Path) -> None:
    """Steepest descent reaches [1, -2], and its two views are saved and closed.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the two views.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The quadratic minimum is [1,-2]; a 1e-5 tolerance allows iterative termination error.
    With ``show_figures=False`` and the default ``keep_figures=False``, the lesson closes
    both figures after saving them.

    Regression: the point tutorial losing its analytic optimum, saved views, or figure cleanup.
    """
    open_figures = plt.get_fignums()
    result = point_lesson(results_folder=tmp_path, show_figures=False)
    assert result.success
    assert_allclose(result.point, [1.0, -2.0], atol=1e-5)
    for name in ("dashboard.png", "line_search.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert plt.get_fignums() == open_figures


def test_batch_lesson_returns_finite_evidence_for_different_sample_budgets() -> None:
    """The study outcomes expose each requested variant's workload and estimate.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The study starts from a fixed seed, so its outcomes repeat exactly.

    Regression: the batch tutorial dropping requested workloads or returning nonfinite estimates.
    """
    study = batch_lesson(results_folder=None)
    runs = {run.case.id: run for run in study.runs}
    assert {"small", "large"} <= runs.keys()
    assert (
        runs["small"].case.options["number_samples"] < runs["large"].case.options["number_samples"]
    )
    assert all(np.isfinite(run.result["sample_mean"]) for run in study.runs)


def test_requirement_lesson_keeps_omega_labels_and_searches_each_rule(tmp_path: Path) -> None:
    """The label table is unchanged, and each rule gets a bounded box without a reference.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figures and results.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each controlled design separates performance acceptance from physical feasibility. In
    row order, good=[true,true,false,false] and feasible=[true,false,true,false]. Omega0
    accepts good; Omega1 accepts good and feasible. Omega3 accepts good or not feasible.
    The two-sphere problem has no analytic box, so every comparison must leave its reference
    and ratio unavailable, and the sampled purity and the useful fraction are fractions.

    Regression: the box search or a rule silently dropped, or a ratio invented for a problem
    without reference.
    """
    lesson = requirement_lesson(
        options=requirement_options(number_samples=40, maximum_iterations=2),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert_array_equal(lesson.labels["Omega0"][0], [True, True, False, False])
    assert_array_equal(lesson.labels["Omega1"][0], [True, False, False, False])
    assert_array_equal(lesson.labels["Omega3"][0], [True, True, False, True])
    assert list(lesson.searches) == ["Omega0", "Omega1", "Omega2", "Omega3"]
    for name, result in lesson.searches.items():
        box = result.candidate_box
        assert np.all(box.lower >= -4.0) and np.all(box.upper <= 4.0)
        row = lesson.comparisons[name]
        assert row.reference_volume is None and row.volume_ratio is None
        assert row.purity is not None and 0.0 <= row.purity <= 1.0
        assert row.useful_fraction is not None and 0.0 <= row.useful_fraction <= 1.0
    (figure_path,) = tmp_path.rglob("requirement_space_boxes.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert list(tmp_path.rglob(RUN_RESULTS_FILE))
    (omega2_views,) = tmp_path.rglob("metrics/Omega2")
    assert list(omega2_views.glob("*.png"))


def test_component_lesson_finds_a_coupled_product_and_saves_its_views(tmp_path: Path) -> None:
    """The lesson returns a two-variable and a one-variable region and saves its views.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the figures and results.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The components are ``[x1, x3]`` and ``x2``, so the first region has two dimensions and
    the second one. A disk of radius ``r`` times an interval of half-width ``h`` fits in the
    ball of radius 5 when ``r**2 + h**2 = 25``; the largest volume ``2 * pi * r**2 * h`` has
    ``h = 5 / sqrt(3)`` and ``r = 5 * sqrt(2/3)``, which gives 302.29989403903636.

    Regression: the lesson falling back to separate one-variable components, a wrong analytic
    product, or a missing evolution view.
    """
    lesson = component_lesson(
        options=component_options(number_samples=60, maximum_iterations=2),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    regions = lesson.result.candidate_regions
    assert len(regions) == 2
    assert [region.bounds.dimension for region in regions] == [2, 1]
    for region in regions:
        assert np.all(region.bounds.lower >= -6.0) and np.all(region.bounds.upper <= 6.0)
    assert all(measure is not None and measure > 0.0 for measure in lesson.component_measures)
    assert lesson.comparison.reference_volume == PRODUCT_VOLUME
    assert_allclose(PRODUCT_VOLUME, 302.29989403903636, rtol=1e-14)
    assert lesson.comparison.purity is not None and 0.0 <= lesson.comparison.purity <= 1.0
    (figure_path,) = tmp_path.rglob("components.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (evolution_folder,) = tmp_path.rglob("evolution")
    assert list(evolution_folder.rglob("*.png"))
    assert list(tmp_path.rglob(RUN_RESULTS_FILE))


def test_replicate_lesson_repeats_seeded_outcomes_and_saves_results(tmp_path: Path) -> None:
    """Replicates use the seeds ``seed + i``, repeat exactly, and keep their pairing.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives ``Results.json``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Replicate ``i`` uses the integer seed ``4 + i``, so a second call with the same settings
    gives the same outcomes. ``smaller`` samples ``20 // 2 = 10`` designs per iteration. Each
    configuration has one outcome per replicate, available or missing, so its available and
    missing counts sum to the replicate count.

    Regression: replicate seeds not reproducible, pairing lost, or unavailable outcomes
    counted as zero.
    """
    settings = {"replicate_count": 3, "maximum_iterations": 2, "number_samples": 20, "seed": 4}
    lesson = replicate_lesson(**settings, results_folder=tmp_path)
    repeated = replicate_lesson(**settings, results_folder=None)
    assert lesson.replicate_seeds == (4, 5, 6)
    assert lesson.outcomes == repeated.outcomes
    for statistics in lesson.summary:
        assert statistics.count + statistics.missing == 3
    assert lesson.cases[1].options["number_samples"] == 10
    assert lesson.cases[1].reference_id == "larger"
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    document = read_run_results(results_path)
    settings_record, results = document["settings"], document["results"]
    assert isinstance(settings_record, dict) and isinstance(results, dict)
    assert settings_record["replicate_count"] == 3
    assert results["replicate_seeds"] == [4, 5, 6]
    replicates = results["replicates"]
    assert isinstance(replicates, list) and len(replicates) == 3


def test_starting_recipes_bound_work_and_save_the_region_figure(tmp_path: Path) -> None:
    """The constrained answer is formula-based and the separate region check stays in its box.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the region run folder that receives the figure.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The constrained quadratic minimizes at [0.5,0.5] with objective 0.5. The point recipe
    writes no file; the region recipe saves its figure into a run folder below ``tmp_path``.

    Regression: recipes losing the constrained optimum, sampling outside their box, or no
    longer saving the region figure into the run folder.
    """
    point = run_point(results_folder=None)
    assert_allclose(point.point, [0.5, 0.5], atol=1e-5)
    assert_allclose(point.objective_value, 0.5, atol=1e-5)
    region = run_region(
        iterations=2, validation_samples=20, results_folder=tmp_path, show_figures=False
    )
    assert 0.0 <= region.purity <= 1.0
    box = region.optimization.candidate_box
    assert np.all(region.validation_samples >= box.lower)
    assert np.all(region.validation_samples <= box.upper)
    assert np.all(box.lower >= -1.25) and np.all(box.upper <= 1.25)
    assert np.isfinite(region.validation_samples).all()
    (figure_path,) = tmp_path.rglob("figure.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)


def test_budget_limited_recipe_retains_feasible_incumbent_without_convergence() -> None:
    """One objective row preserves a checked design while exposing budget termination.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The retained point [0.25,0.25] has objective 1.125 and satisfies the sum constraint.

    Regression: budget exits claiming convergence or losing the feasible incumbent.
    """
    result = run_budget_limited_point(results_folder=None)
    assert result.budget_exhausted and not result.converged and not result.success
    assert result.counts.objective <= 1
    assert result.counts.objective + result.counts.constraints <= 400
    assert np.all((result.point >= 0.0) & (result.point <= 2.0))
    assert np.sum(result.point) <= 1.0 + 1e-6
    assert_allclose(result.point, [0.25, 0.25], atol=1e-12)
    assert_allclose(result.objective_value, 1.125, atol=1e-12)
