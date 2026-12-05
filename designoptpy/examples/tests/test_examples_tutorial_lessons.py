# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the values that the tutorial lessons and starting recipes return."""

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
from examples.tutorials.tutorial_05_compensation import lesson_options as compensation_options
from examples.tutorials.tutorial_05_compensation import run as compensation_lesson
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
    """The mapping lesson returns the analytic distances and the library deficits and labels."""
    lesson = mapping_lesson(results_folder=None)
    # Distances from [1, 1, 1] of the origin, the target, and [2, 1, 1].
    assert_allclose(lesson.distances, [[np.sqrt(3.0)], [0.0], [1.0]], atol=1e-12)
    # For 2 <= y <= 5 and scale 3, the deficit max((2 - y)/3, (y - 5)/3) at y = 1, 3, and 6. One
    # requirement per row makes each score equal to its deficit.
    assert_allclose(lesson.worked_deficits, [[1 / 3], [-1 / 3], [1 / 3]], atol=1e-12)
    assert_array_equal(lesson.worked_labels, [False, True, False])
    assert_allclose(lesson.worked_scores, [1 / 3, -1 / 3, 1 / 3], atol=1e-12)
    # The distance evaluator divides by the limit 5: [3, 4, 0] lies on the limit, and [6, 0, 0] is
    # bad.
    assert_allclose(lesson.evaluator_deficits, [[0.0], [0.2]], atol=1e-12)
    assert_array_equal(lesson.evaluator_labels, [True, False])


def test_box_lesson_returns_disk_and_sphere_boxes_and_saves_their_figures(tmp_path: Path) -> None:
    """Both boxes stay in their domains, and the sphere part saves its figures and results."""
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
    # Independent uniform samples estimate the purity; below 0.9 would mean a wrong box.
    assert box_purity(box) >= 0.9
    sphere_box = lesson.sphere.candidate_box
    assert np.all(sphere_box.lower >= -6.0) and np.all(sphere_box.upper <= 6.0)
    assert np.all(sphere_box.upper > sphere_box.lower)
    # The largest cube in the ball of radius 5 has the volume (10 / sqrt(3)) ** 3.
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
    # Every design of a 300-design pair is good or bad.
    assert_array_equal(
        np.asarray(projection["good_counts"]) + np.asarray(projection["bad_counts"]), [300] * 3
    )


def test_box_lesson_disk_figure_names_the_disk_validation_count() -> None:
    """The disk figure states the disk validation count, not the sphere ``validation_samples``."""
    before = set(plt.get_fignums())
    try:
        box_lesson(
            sphere_search_options=BoxSsoOptions(
                number_samples=20,
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=1,
            ),
            projection_samples=10,
            validation_samples=500,
            results_folder=None,
            show_figures=False,
            keep_figures=True,
        )
        notes = [
            text.get_text()
            for number in set(plt.get_fignums()) - before
            for axes in plt.figure(number).axes
            for text in axes.texts
            if text.get_text().startswith("purity:")
        ]
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    assert notes == [
        "purity: share of good designs among 10,000\nnew uniform samples in the returned box"
    ]


def test_compensation_lesson_finds_witnesses_and_a_wider_a_space_box(tmp_path: Path) -> None:
    """The demonstration finds witnesses only inside the disk, and the boxes stay in bounds."""
    lesson = compensation_lesson(
        options=compensation_options(number_samples=40, maximum_iterations=3),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    deficits = lesson.demonstration.performance_deficit[:, 0]
    # x3 = 0 minimizes the distance, so the best deficit is (sqrt(x1**2 + x2**2) - 5) / 5 for [0,
    # 0], [3, 3], and [4.5, 4.5]. The tolerance allows the witness solver tolerance.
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
    # The largest square in the A-space disk of radius 5 has the half-width 5 / sqrt(2).
    assert_allclose(lesson.compensation_reference.upper, 5.0 / np.sqrt(2.0), rtol=1e-15)
    (figure_path,) = tmp_path.rglob("a_space_boxes.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    assert read_run_results(results_path)["run_name"] == "tutorial_05_compensation"


def test_requirement_lesson_keeps_omega_labels_and_searches_each_rule(tmp_path: Path) -> None:
    """The label table is unchanged, and each rule gets a bounded box without a reference."""
    lesson = requirement_lesson(
        options=requirement_options(number_samples=40, maximum_iterations=2),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    # In row order, good = [T, T, F, F] and feasible = [T, F, T, F]. Omega0 accepts good, Omega1
    # good and feasible, Omega3 good or not feasible.
    assert_array_equal(lesson.labels["Omega0"][0], [True, True, False, False])
    assert_array_equal(lesson.labels["Omega1"][0], [True, False, False, False])
    assert_array_equal(lesson.labels["Omega3"][0], [True, True, False, True])
    assert list(lesson.searches) == ["Omega0", "Omega1", "Omega2", "Omega3"]
    for name, result in lesson.searches.items():
        box = result.candidate_box
        assert np.all(box.lower >= -4.0) and np.all(box.upper <= 4.0)
        row = lesson.comparisons[name]
        # The two-sphere problem has no analytic box.
        assert row.reference_volume is None and row.volume_ratio is None
        assert row.purity is not None and 0.0 <= row.purity <= 1.0
        assert row.useful_fraction is not None and 0.0 <= row.useful_fraction <= 1.0
    (figure_path,) = tmp_path.rglob("requirement_space_boxes.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert list(tmp_path.rglob(RUN_RESULTS_FILE))
    (omega2_views,) = tmp_path.rglob("metrics/Omega2")
    assert list(omega2_views.glob("*.png"))


def test_component_lesson_finds_a_coupled_product_and_saves_its_views(tmp_path: Path) -> None:
    """The lesson returns a two-variable and a one-variable region and saves its views."""
    lesson = component_lesson(
        options=component_options(number_samples=60, maximum_iterations=2),
        validation_samples=500,
        results_folder=tmp_path,
        show_figures=False,
    )
    regions = lesson.result.candidate_regions
    assert len(regions) == 2
    # The components are [x1, x3] and x2.
    assert [region.bounds.dimension for region in regions] == [2, 1]
    for region in regions:
        assert np.all(region.bounds.lower >= -6.0) and np.all(region.bounds.upper <= 6.0)
    assert all(measure is not None and measure > 0.0 for measure in lesson.component_measures)
    assert lesson.comparison.reference_volume == PRODUCT_VOLUME
    # A disk of radius r times an interval of half-width h fits in the ball of radius 5 when r**2 +
    # h**2 = 25. The volume 2 * pi * r**2 * h is largest at h = 5 / sqrt(3).
    assert_allclose(PRODUCT_VOLUME, 302.29989403903636, rtol=1e-14)
    assert lesson.comparison.purity is not None and 0.0 <= lesson.comparison.purity <= 1.0
    (figure_path,) = tmp_path.rglob("components.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (evolution_folder,) = tmp_path.rglob("evolution")
    assert list(evolution_folder.rglob("*.png"))
    assert list(tmp_path.rglob(RUN_RESULTS_FILE))


def test_replicate_lesson_repeats_seeded_outcomes_and_saves_results(tmp_path: Path) -> None:
    """Replicates use the seeds ``seed + i``, repeat exactly, and keep their pairing."""
    settings = {"replicate_count": 3, "maximum_iterations": 2, "number_samples": 20, "seed": 4}
    lesson = replicate_lesson(**settings, results_folder=tmp_path)
    repeated = replicate_lesson(**settings, results_folder=None)
    assert lesson.replicate_seeds == (4, 5, 6)
    assert lesson.outcomes == repeated.outcomes
    for statistics in lesson.summary:
        assert statistics.count + statistics.missing == 3
    # The case "smaller" samples 20 // 2 designs per iteration.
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
    """The constrained point recipe finds its optimum, and the region recipe stays in its box."""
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
    """A budget exit keeps the feasible incumbent and does not claim convergence."""
    result = run_budget_limited_point(results_folder=None)
    assert result.budget_exhausted and not result.converged and not result.success
    assert result.counts.objective <= 1
    assert result.counts.objective + result.counts.constraints <= 400
    assert np.all((result.point >= 0.0) & (result.point <= 2.0))
    assert np.sum(result.point) <= 1.0 + 1e-6
    # The retained point satisfies the sum constraint and has objective 1.125.
    assert_allclose(result.point, [0.25, 0.25], atol=1e-12)
    assert_allclose(result.objective_value, 1.125, atol=1e-12)
