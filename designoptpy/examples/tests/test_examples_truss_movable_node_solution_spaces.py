# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the studies, the reference searches, and the saved files of the movable-node study.

The study runs a box search and the selected component methods for each enabled requirement
study, with limits from the initial truss, and optional genetic-algorithm reference searches.
The fixture is a small form of the reference integration case: the 2-coordinate planar truss,
displacement and mass studies, 10 samples, 1 iteration per phase, 10 to 100 padding rows, one
sampled truss, and a population of 4 for 1 generation. Every study call passes
``results_folder=None`` or a temporary folder and ``show_figures=False``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from designoptpy.core.io import read_run_results
from designoptpy.sso import BoxOptimizationResult, ComponentOptimizationResult
from designoptpy.truss import evaluate_movable_node_truss
from examples.application_examples.truss_movable_node_solution_spaces import (
    MovableNodeSolutionSpaceStudy,
    MovableNodeStudySettings,
    run,
)

_FIXTURE: Final[MovableNodeStudySettings] = {
    "topology": "2-coordinate-planar",
    "studies": ("displacement", "mass"),
    "reference_searches": True,
    "reference_population_size": 4,
    "reference_max_iterations": 1,
    "number_samples": 10,
    "maximum_iterations_per_phase": 1,
    "minimum_padding": 10,
    "maximum_padding": 100,
    "random_truss_count": 1,
    "case_figures": False,
    "logging_level": None,
}


@pytest.fixture(scope="module")
def small_study() -> MovableNodeSolutionSpaceStudy:
    """Run the small study with reference searches and without a run folder, once.

    No inputs.

    Returns
    -------
    MovableNodeSolutionSpaceStudy
        Displacement and mass studies of ``2-coordinate-planar`` with box and planar searches,
        and their two reference searches. No file is written and no figure is drawn.
    """
    return run(**_FIXTURE, results_folder=None, show_figures=False)


def test_movable_node_study_runs_the_enabled_studies_and_methods(
    small_study: MovableNodeSolutionSpaceStudy,
) -> None:
    """Each enabled study holds a box search and one planar search with the right limits.

    Parameters
    ----------
    small_study : MovableNodeSolutionSpaceStudy
        Study of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``2-coordinate-planar`` has one movable node with two coordinates, so the layout has one
    component ``(0, 1)``, the box has two variables, and the planar search returns one region.
    No corner search runs, because ``component_methods`` keeps its default ``("planar",)``.
    The initial truss has the displacement 0.0051778629031528235 mm and the mass
    0.0005220471008800214 kg (the reference vector ``G248-movable-node-requirement-limits.json``
    holds the same values). The displacement study limits the displacement to ``[0, d0]`` and
    the mass to ``[0, +inf)``; the stresses have no limits.

    Regression: a study, method, or limit missing or misplaced.
    """
    assert [run_.kind for run_ in small_study.studies] == ["displacement", "mass"]
    for study_run in small_study.studies:
        assert [search.method for search in study_run.searches] == ["box", "planar"]
        box = study_run.searches[0].result
        planar = study_run.searches[1].result
        assert isinstance(box, BoxOptimizationResult)
        assert box.candidate_box.dimension == 2
        assert isinstance(planar, ComponentOptimizationResult)
        assert len(planar.candidate_regions) == 1
    indices = tuple(tuple(int(i) for i in part) for part in small_study.component_layout.indices)
    assert indices == ((0, 1),)
    d0, m0 = 0.0051778629031528235, 0.0005220471008800214
    assert small_study.initial_performance[:2] == pytest.approx((d0, m0), rel=1e-12)
    displacement = small_study.studies[0]
    assert displacement.performance_lower[:2].tolist() == [0.0, 0.0]
    assert np.all(displacement.performance_lower[2:] == -np.inf)
    assert displacement.performance_upper[0] == pytest.approx(d0, rel=1e-12)
    assert np.all(displacement.performance_upper[1:] == np.inf)


def test_reference_searches_report_the_selected_response(
    small_study: MovableNodeSolutionSpaceStudy,
) -> None:
    """The displacement and mass references report the model column of their designs.

    Parameters
    ----------
    small_study : MovableNodeSolutionSpaceStudy
        Study of the module fixture.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The displacement reference minimizes column 0 and the mass reference column 1 of the truss
    model. A new model evaluation of each design must give the reported objective. The
    combined study is not enabled, so no combined reference runs.

    Regression: objective from the wrong column.
    """
    study = small_study.study
    assert [reference.kind for reference in small_study.references] == ["displacement", "mass"]
    for reference, column in zip(small_study.references, (0, 1), strict=True):
        performance = evaluate_movable_node_truss(
            reference.result.design[None, :],
            study.definition,
            cross_section_areas=study.cross_section_area,
            young_moduli=study.young_modulus,
            density=study.density,
        ).performance
        assert reference.result.objective == pytest.approx(
            np.asarray(performance)[0, column], rel=1e-10
        )


@pytest.mark.slow
def test_movable_node_run_folder_holds_the_study_figures(tmp_path: Path) -> None:
    """A saved run holds the truss and comparison figures, the summary, and the results file.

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
    The fixture of the module without reference searches: two studies with two methods each
    give four rows of ``Summary.csv``. ``case_figures=False`` saves no per-method metric
    folder, but the comparison figures are always saved. ``Results.json`` keeps each measure at
    the shortest round-trip text, so the box measure reads back exactly. The slow marker
    applies because the run saves about 30 PNG files.

    Regression: missing or misnamed outputs, or a results file whose values differ from the
    returned record.
    """
    study = run(
        **{**_FIXTURE, "reference_searches": False},
        results_folder=tmp_path,
        show_figures=False,
    )
    folder = study.run_folder
    assert folder is not None
    assert (folder / "InitialTruss.png").is_file()
    assert (folder / "TrussResultDisplacement" / "InitialTrussBoxComponent.png").is_file()
    assert (folder / "TrussResultDisplacement" / "InitialRandomTrussComponent1.png").is_file()
    assert list((folder / "PerformanceComparisonDisplacement").glob("*.png"))
    assert not (folder / "PerformanceBoxDisplacement").exists()
    with (folder / "Summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["study"], row["method"]) for row in rows] == [
        ("displacement", "box"),
        ("displacement", "planar"),
        ("mass", "box"),
        ("mass", "planar"),
    ]
    assert "Mass study" in (folder / "Console Output.txt").read_text(encoding="utf-8")
    document = read_run_results(folder / "Results.json")
    assert document["run_name"] == "truss_movable_node_solution_spaces"
    results = document["results"]
    assert isinstance(results, dict)
    studies = results["studies"]
    assert isinstance(studies, list)
    assert [entry["kind"] for entry in studies] == ["displacement", "mass"]
    assert [[search["method"] for search in entry["searches"]] for entry in studies] == [
        ["box", "planar"],
        ["box", "planar"],
    ]
    box_search = studies[0]["searches"][0]
    assert box_search["normalized_measure"] == study.studies[0].searches[0].normalized_measure
