# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the candidate-region lessons: fit, grow, update, and trim again."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.sso import CandidateRegion
from examples.solution_spaces.candidate_region_growth_and_update import (
    CANDIDATE_METHODS,
    CandidateMethod,
    fit_and_grow,
    fit_and_update,
    run,
    trim_grow_trim,
)


def _inside(region: CandidateRegion, rows: FloatArray) -> BoolArray:
    """Return the boolean labels of the rows that a region classifies as inside."""
    return np.asarray(region.classify(rows).is_inside, dtype=bool)


@pytest.mark.parametrize("method", CANDIDATE_METHODS)
def test_grown_region_contains_the_fitted_region(method: CandidateMethod) -> None:
    """Every point inside the fitted region is inside the grown region."""
    lesson = fit_and_grow(candidate_method=method, number_samples=200, rng=7)
    radius = np.linalg.norm(lesson.samples - 0.5, axis=1)
    # Growth only moves boundaries outward, so the fitted region stays inside the grown one.
    np.testing.assert_array_equal(lesson.labels, (radius >= 0.2) & (radius <= 0.4))
    probe = np.random.default_rng(123).uniform(size=(2000, 2))
    for rows in (lesson.samples, probe):
        fitted = _inside(lesson.candidate, rows)
        assert np.all(_inside(lesson.grown_candidate, rows[fitted]))


def test_convex_hull_keeps_every_acceptable_sample() -> None:
    """The fitted hull classifies every acceptable sample as inside."""
    lesson = fit_and_grow(candidate_method="convex-hull", number_samples=200, rng=7)
    assert np.all(_inside(lesson.candidate, lesson.samples[lesson.labels]))


def test_planar_update_only_adds_cuts() -> None:
    """The updated planar region lies inside the fitted region, and its residual count is true."""
    lesson = fit_and_update(candidate_method="planar-trimming", number_samples=300, rng=11)
    assert lesson.update_trim is not None
    probe = np.random.default_rng(321).uniform(size=(2000, 2))
    for rows in (lesson.samples, lesson.new_samples, probe):
        updated = _inside(lesson.updated_candidate, rows)
        assert np.all(_inside(lesson.candidate, rows[updated]))
    new_inside = _inside(lesson.updated_candidate, lesson.new_samples)
    # residual_exclusions counts the rejected second-batch samples that the update still holds.
    residual = int(np.count_nonzero(new_inside & ~lesson.new_labels))
    assert residual == lesson.update_trim.residual_exclusions


def test_trim_grow_trim_keeps_one_region_per_component() -> None:
    """Each stage keeps one region per component, and growth contains both trimmed stages."""
    lesson = trim_grow_trim(number_samples=40, rng=3)
    stages = (lesson.candidates, lesson.grown_candidates, lesson.trimmed_candidates)
    assert all(len(regions) == 2 for regions in stages)
    np.testing.assert_array_equal(lesson.labels, np.linalg.norm(lesson.samples, axis=1) <= 4.0)
    # Growth moves anchors and the envelope outward; the second trimming only adds cuts.
    rows = np.vstack((lesson.samples, lesson.new_samples))
    for index, columns in enumerate(lesson.layout.indices):
        projected = rows[:, columns]
        grown = _inside(lesson.grown_candidates[index], projected)
        assert np.all(grown[_inside(lesson.candidates[index], projected)])
        assert np.all(grown[_inside(lesson.trimmed_candidates[index], projected)])


def test_candidate_lessons_reject_invalid_settings(tmp_path: Path) -> None:
    """Unknown representations, too few samples, and invalid rates or radii fail before a run."""
    with pytest.raises(ValueError, match="candidate_method"):
        fit_and_grow(candidate_method="hull")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="number_samples"):
        fit_and_grow(number_samples=3)
    with pytest.raises(ValueError, match="growth_rate"):
        fit_and_grow(growth_rate=-0.1)
    with pytest.raises(ValueError, match="acceptance_radius"):
        trim_grow_trim(acceptance_radius=0.0)
    with pytest.raises(ValueError, match="candidate_methods"):
        run(candidate_methods=(), results_folder=tmp_path, show_figures=False)
    # run checks its inputs before it opens the run folder.
    assert not any(tmp_path.iterdir())


def test_run_saves_three_stage_figures(tmp_path: Path) -> None:
    """A saved run holds the console output and the three stage figures."""
    # One representation exercises all three exports. The script compares both.
    run(
        candidate_methods=("convex-hull",),
        number_samples=40,
        results_folder=tmp_path,
        show_figures=False,
    )
    folders = list((tmp_path / "candidate_region_growth_and_update").iterdir())
    assert len(folders) == 1
    names = {path.name for path in folders[0].iterdir()}
    assert {
        "fit_and_grow.png",
        "fit_and_update.png",
        "trim_grow_trim.png",
        "Console Output.txt",
    } <= names
