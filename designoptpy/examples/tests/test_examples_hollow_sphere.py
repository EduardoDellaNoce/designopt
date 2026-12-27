# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the hollow-sphere studies: component solution spaces, projections, and surrogates."""

from __future__ import annotations

import os
import random
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from designoptpy.core.io import read_run_results
from designoptpy.sso import CandidateRegion, ConvexHullRegion
from designoptpy.surrogate import classify_designs
from examples.simple_examples.hollow_sphere_component_solution_spaces import (
    run as component_study,
)
from examples.simple_examples.hollow_sphere_projection import run as projection_study
from examples.simple_examples.hollow_sphere_surrogate_comparison import run as surrogate_study


def test_hollow_sphere_component_study_starts_in_a_thick_shell_and_saves_its_record(
    tmp_path: Path,
) -> None:
    """A thick shell starts at the middle radius, keeps both components, and saves its box."""
    # With radii 4 and 5, [3, 0, 0] lies inside the inner ball, so the rule starts at radius 4.5.
    study = component_study(
        inner_radius=4.0,
        maximum_iterations=1,
        number_samples=30,
        case_figures=False,
        results_folder=tmp_path,
        show_figures=False,
    )
    np.testing.assert_array_equal(study.initial_design, [4.5, 0.0, 0.0])
    assert study.component_methods == ("planar-trimming", "corner-removal")
    assert set(study.component_results) == {"planar-trimming", "corner-removal"}
    # Each method returns the xy plane (two coordinates) and the z axis (one coordinate).
    for result in study.component_results.values():
        regions = [cast(CandidateRegion, region) for region in result.candidate_regions]
        assert [region.bounds.dimension for region in regions] == [2, 1]
    (run_folder,) = (tmp_path / "hollow_sphere_component_solution_spaces").iterdir()
    assert "Box solution space computed" in (run_folder / "Console Output.txt").read_text(
        encoding="utf-8"
    )
    assert (run_folder / "solution_spaces_3d.png").is_file()
    results = read_run_results(run_folder / "Results.json")["results"]
    assert isinstance(results, dict)
    box = study.box_result.candidate_box
    assert results["box"] == {"lower": box.lower.tolist(), "upper": box.upper.tolist()}


def test_hollow_sphere_component_study_rejects_a_shell_without_thickness(tmp_path: Path) -> None:
    """Equal radii raise before any search and create no run folder."""
    # Equal radii leave only a sphere surface of good designs, which sampling cannot hit.
    with pytest.raises(ValueError, match="must be smaller than outer_radius"):
        component_study(
            inner_radius=5.0, maximum_iterations=0, results_folder=tmp_path, show_figures=False
        )
    assert not any(tmp_path.iterdir())


def test_hollow_sphere_convex_hull_method_returns_hull_regions() -> None:
    """The convex-hull method returns hull regions and draws no product without evidence."""
    study = component_study(
        component_methods=("convex-hull",),
        maximum_iterations=0,
        number_samples=10,
        results_folder=None,
        show_figures=False,
    )
    assert list(study.component_results) == ["convex-hull"]
    assert all(
        isinstance(region, ConvexHullRegion)
        for region in study.component_results["convex-hull"].candidate_regions
    )
    # Zero iterations evaluate no sample, so the hull regions hold no accepted evidence.
    assert study.product_meshes["convex-hull"].has_definition is False


def test_hollow_sphere_projection_evaluates_each_pair_with_and_without_figures(
    tmp_path: Path,
) -> None:
    """The projection draws equal designs with and without figures, and saves its record."""
    # Both runs use the seed 4, so both draw the same 4 designs per pair, 12 in all.
    saved = projection_study(number_samples=4, results_folder=tmp_path, show_figures=False)
    plain = projection_study(number_samples=4, results_folder=None, show_figures=False)
    assert [projection.samples.shape[0] for projection in saved.projections] == [4, 4, 4]
    for with_figure, without_figure in zip(saved.projections, plain.projections, strict=True):
        np.testing.assert_array_equal(with_figure.samples, without_figure.samples)
    (run_folder,) = (tmp_path / "hollow_sphere_projection").iterdir()
    assert (run_folder / "SelectiveDesignSpaceProjection.png").is_file()
    console = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Projection evaluated: 12 designs." in console
    results = read_run_results(run_folder / "Results.json")["results"]
    assert isinstance(results, dict)
    pairs = results["pairs"]
    assert isinstance(pairs, list) and len(pairs) == 3
    for pair in pairs:
        assert isinstance(pair, dict)
        good, outside, inside = (
            pair["good"],
            pair["outside_outer_radius"],
            pair["inside_inner_radius"],
        )
        assert isinstance(good, int) and isinstance(outside, int) and isinstance(inside, int)
        assert good + outside + inside == pair["samples"] == 4


def test_hollow_sphere_surrogate_records_follow_the_shell_and_the_predictions() -> None:
    """True labels follow the shell, and error masks and fractions follow the predictions."""
    # On first import, scikit-learn sets OpenMP defaults and Rich draws a style identifier.
    # Isolate only the import so the state guard still checks the entire study.
    missing = [key for key in ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK") if key not in os.environ]
    stream = random.getstate()
    try:
        import_module("sklearn.svm")
    finally:
        random.setstate(stream)
        for key in missing:
            os.environ.pop(key, None)

    study = surrogate_study(
        top_down_iterations=1,
        max_evaluations=16,
        validation_samples=300,
        results_folder=None,
        show_figures=False,
    )
    # A validation design is good when 1 <= ||x - [3, 0, 0]|| <= 3.
    distance = np.linalg.norm(study.validation_designs - np.array([3.0, 0.0, 0.0]), axis=1)
    truth = (distance >= 1.0) & (distance <= 3.0)
    np.testing.assert_array_equal(study.validation_labels, truth)
    assert list(study.validations) == [
        "top-down",
        "latin-hypercube",
        "bayesian-uncertainty",
        "svm-active",
    ]
    for validation in study.validations.values():
        predicted = validation.predicted_labels
        np.testing.assert_array_equal(validation.false_positive, predicted & ~truth)
        np.testing.assert_array_equal(validation.false_negative, ~predicted & truth)
        assert abs(validation.error_fraction - float(np.mean(predicted != truth))) <= 1e-12
    latin_mean = study.latin_hypercube_model.predict(study.validation_designs).mean
    np.testing.assert_array_equal(
        study.validations["latin-hypercube"].predicted_labels,
        classify_designs(latin_mean, 1.0, 3.0),
    )
    assert study.svm_active.model is not None
    np.testing.assert_array_equal(
        study.validations["svm-active"].predicted_labels,
        study.svm_active.model.predict(study.validation_designs).labels,
    )
    assert study.latin_hypercube_designs.shape[0] == study.top_down.design_samples.shape[0]
