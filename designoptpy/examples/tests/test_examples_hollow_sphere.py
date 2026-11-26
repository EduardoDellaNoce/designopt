# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the hollow-sphere studies: component solution spaces, projections, and surrogates.

A design is good when its distance from a center lies between an inner and an outer radius.
The studies are random, so the tests check invariants with small budgets and fixed seeds.
Every call opts out of the default outputs explicitly: it records its run in a temporary
folder or passes ``results_folder=None``, and it passes ``show_figures=False``.
"""

from __future__ import annotations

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
    """Verify the initial-design rule, both default methods, and the saved run folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With radii 4 and 5, the point ``[3, 0, 0]`` lies inside the inner ball, so the rule
    starts at the middle radius, ``[4.5, 0, 0]``. Each default method returns two regions: the
    xy plane (two coordinates) and the z axis (one coordinate). The run folder holds the
    console log with the box line, the 3D summary figure, and ``Results.json`` with the
    returned box.

    Regression: Prevent a thick shell from leaving the initial design bad, a method from
    dropping a component, or a lost figure, record, or ``Results.json``, or a results file
    whose box differs from the returned box.
    """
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
    """Verify that equal radii raise before any search or run folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder that must stay empty.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A shell with ``inner_radius == outer_radius`` has no thickness, so its good designs form
    a sphere surface that sampling cannot hit. The input check raises before the run folder.

    Regression: Prevent a shell without thickness from reaching the searches or creating a run
    folder.
    """
    with pytest.raises(ValueError, match="must be smaller than outer_radius"):
        component_study(
            inner_radius=5.0, maximum_iterations=0, results_folder=tmp_path, show_figures=False
        )
    assert not any(tmp_path.iterdir())


def test_hollow_sphere_convex_hull_method_returns_hull_regions() -> None:
    """Verify that the convex-hull name selects hull regions and draws no empty product.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Zero iterations evaluate no sample, so the hull regions retain no accepted evidence and
    the product surface has no definition.

    Regression: Prevent a method name from selecting another region class, or missing evidence
    from being drawn as a product.
    """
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
    assert study.product_meshes["convex-hull"].has_definition is False


def test_hollow_sphere_projection_evaluates_each_pair_with_and_without_figures(
    tmp_path: Path,
) -> None:
    """Verify three pair evaluations, equal designs in both branches, and the saved run.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A run with a run folder draws and saves the figure. A run without a run folder, a window,
    or a kept figure evaluates without graphics. Both use the seed 4, so both draw the same 4
    designs per pair, 12 in all. The saved ``Results.json`` counts each sampled design of a
    pair once: good, outside the outer radius, or inside the inner radius.

    Regression: Prevent a lost pair evaluation, a graphics-free path that draws other designs,
    a lost figure, record, or ``Results.json``, or pair counts that do not add up to the samples.
    """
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
    """Verify the true labels, the error masks and fractions, and the model predictions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A validation design is good when ``1 <= ||x - [3, 0, 0]|| <= 3``. For every method, a
    false positive is a predicted-good bad design, a false negative a predicted-bad good
    design, and the error fraction the share of wrong predictions. The Latin hypercube labels
    come from its model's predicted distance and the two radii; the SVM labels come from its
    classifier. The Latin hypercube uses the top-down training count. One top-down iteration
    and 16 evaluations keep the run short.

    Regression: Prevent true labels other than the shell, error masks or fractions that
    disagree with the predictions, or predictions that do not come from the trained models.
    """
    study = surrogate_study(
        top_down_iterations=1,
        max_evaluations=16,
        validation_samples=300,
        results_folder=None,
        show_figures=False,
    )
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
