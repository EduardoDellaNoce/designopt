# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the car-crash X-Ray session example: projections, export, optimization, errors.

No test opens the X-Ray window or writes into the repository tree.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import examples.application_examples.xray_session as example
from designoptpy.sso.xray import parse_xray_workbook
from examples.application_examples import xray_stored_data
from examples.surrogate_models.data_to_model_to_solution_space import XRAY_FILE


def test_headless_run_parses_workbook_and_evaluates_all_projections() -> None:
    """A headless run parses the workbook and evaluates every pair with the crash deficits."""
    result = example.run(rng=np.random.default_rng(1), results_folder=None, show_figures=False)
    assert result.saved_directory is None
    assert result.controller is None
    assert [item.name for item in result.domain.variables] == ["F_1", "F_2", "m", "d1c", "d2c"]
    assert [item.name for item in result.domain.quantities_of_interest] == [
        "E_rem",
        "a_max",
        "order",
    ]
    expected_pairs = set(combinations(range(len(result.domain.variables)), 2))
    assert {projection.dimensions for projection in result.session.projections} == expected_pairs
    np.testing.assert_allclose(
        [item.value for item in result.domain.parameters], [15.4], atol=1e-12
    )
    # Projections evaluate with the declared limits of every quantity (limit_evaluator).
    anchor = result.domain.limit_evaluator().evaluate(
        np.array([[350e3, 350e3, 2000, 0.3, 0.3], [300e3, 400e3, 1500, 0.2, 0.4]])
    )
    np.testing.assert_allclose(
        anchor.performance_deficit,
        [[27160, -0.453125, 0], [-42130, -1 / 6, -100000]],
        rtol=1e-12,
        atol=1e-8,
    )
    for projection in result.session.projections:
        assert projection.samples.shape == (
            result.domain.number_samples_per_plot,
            len(result.domain.variables),
        )
        assert len(projection.samples) > 0
        force_1, force_2, mass, stroke_1, stroke_2 = projection.samples[:3].T
        # Deficits: kinetic energy minus absorbed work, the excess of max(F1, F2) / m
        # over 320 divided by 320, and the force order F1 - F2.
        energy = 0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2
        acceleration = np.maximum(force_1, force_2) / mass
        expected = np.column_stack(
            (energy, np.maximum(-acceleration, acceleration - 320) / 320, force_1 - force_2)
        )
        np.testing.assert_allclose(
            projection.performance_deficit[:3], expected, rtol=1e-12, atol=1e-8
        )


def test_export_run_raises_the_model_error_instead_of_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing model raises its own error from a recorded run and publishes no export."""

    def failing_model(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Raise the controlled model failure for every design batch."""
        raise RuntimeError("controlled car-crash failure")

    monkeypatch.setattr(example, "_car_crash_5d_evaluator", failing_model)
    with pytest.raises(RuntimeError, match="controlled car-crash failure"):
        example.run(number_samples_per_plot=10, results_folder=tmp_path, show_figures=False)
    # The run folder keeps its console record and workbook copy to explain the failure.
    (run_folder,) = (tmp_path / "xray_session").iterdir()
    assert list(run_folder.glob("XRay-*")) == []


def test_export_run_returns_a_folder_with_the_evaluated_projections(tmp_path: Path) -> None:
    """A recorded run exports into its run folder, and the archive keeps the session rows."""
    result = example.run(
        rng=np.random.default_rng(1),
        number_samples_per_plot=10,
        results_folder=tmp_path,
        show_figures=False,
    )
    (run_folder,) = (tmp_path / "xray_session").iterdir()
    assert result.saved_directory is not None
    assert result.saved_directory.parent == run_folder
    assert result.controller is None
    console_record = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert str(result.saved_directory) in console_record
    assert (result.saved_directory / "results.csv").is_file()
    with np.load(result.saved_directory / "data.npz") as archive:
        for index, projection in enumerate(result.session.projections):
            np.testing.assert_array_equal(
                archive[f"projection_{index}_samples"], projection.samples
            )
            np.testing.assert_array_equal(
                archive[f"projection_{index}_performance_deficit"],
                projection.performance_deficit,
            )


def test_output_choices_give_the_same_projection_samples() -> None:
    """Direct and controller runs with the same seed draw the same projection samples."""
    direct = example.run(rng=7, number_samples_per_plot=10, results_folder=None, show_figures=False)
    # Keeping the figures without showing them takes the controller path.
    kept = example.run(
        rng=7,
        number_samples_per_plot=10,
        results_folder=None,
        show_figures=False,
        keep_figures=True,
    )
    try:
        assert kept.controller is not None
        assert len(kept.session.projections) == len(direct.session.projections)
        for direct_projection, kept_projection in zip(
            direct.session.projections, kept.session.projections, strict=True
        ):
            assert kept_projection.dimensions == direct_projection.dimensions
            np.testing.assert_array_equal(kept_projection.samples, direct_projection.samples)
            np.testing.assert_array_equal(
                kept_projection.performance_deficit, direct_projection.performance_deficit
            )
    finally:
        if kept.controller is not None:
            kept.controller.close()


@pytest.mark.slow
def test_optimize_updates_the_retained_solution_box() -> None:
    """Optimization retains a new solution box that accepts more validation designs."""
    initial_domain, _ = example.parse_xray_workbook(example.WORKBOOK)
    initial_box = initial_domain.solution_box.as_array()
    result = example.run(
        optimize=True, rng=np.random.default_rng(2), results_folder=None, show_figures=False
    )
    assert result.session.optimization is not None
    assert len(result.session.optimization.iterations) > 0
    box = result.domain.solution_box
    assert not np.allclose(box.as_array(), initial_box)
    assert np.all(box.lengths > 0)
    assert np.all(result.domain.design_space.classify(box.as_array())[0])
    force_1, force_2, mass, stroke_1, stroke_2 = (box.lower + box.upper) / 2
    assert 0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2 <= 0
    assert max(force_1, force_2) / mass <= 320
    assert force_1 - force_2 <= 0
    # The same unit rows map into each box, so the comparison is paired.
    unit_samples = np.random.default_rng(19).uniform(size=(512, 5))

    def acceptable_fraction(bounds: np.ndarray) -> float:
        """Return the fraction of validation designs in ``bounds`` that meet all requirements."""
        samples = bounds[0] + unit_samples * (bounds[1] - bounds[0])
        force_1, force_2, mass, stroke_1, stroke_2 = samples.T
        accepted = (
            (0.5 * mass * 15.4**2 <= force_1 * stroke_1 + force_2 * stroke_2)
            & (np.maximum(force_1, force_2) <= 320 * mass)
            & (force_1 <= force_2)
        )
        return float(np.mean(accepted))

    assert acceptable_fraction(box.as_array()) > acceptable_fraction(initial_box)
    assert result.session.optimization.final_measure is not None
    np.testing.assert_allclose(
        result.session.optimization.final_measure, np.prod(box.lengths), rtol=1e-12
    )
    for projection in result.session.projections:
        np.testing.assert_allclose(projection.solution_box.lower, result.domain.solution_box.lower)
        np.testing.assert_allclose(projection.solution_box.upper, result.domain.solution_box.upper)


def test_monitor_option_replaces_the_workbook_monitor() -> None:
    """A requested monitor replaces the workbook monitor in the returned domain."""
    workbook_domain, _ = parse_xray_workbook(example.WORKBOOK)
    assert workbook_domain.monitor == 2
    result = example.run(rng=1, monitor=1, results_folder=None, show_figures=False)
    assert result.domain.monitor == 1


def test_workbook_and_samples_per_plot_options_replace_the_packaged_values(
    tmp_path: Path,
) -> None:
    """A given workbook and projection sample count reach the domain and every projection."""
    # The workbook asks for 1000 samples. The copy matches the packaged file, so the
    # rejection test below checks that the run reads ``workbook_file``.
    copy = Path(shutil.copy2(example.WORKBOOK, tmp_path / "copy.xlsx"))
    result = example.run(
        workbook_file=copy, number_samples_per_plot=40, results_folder=None, show_figures=False
    )
    assert result.domain.number_samples_per_plot == 40
    assert result.session.projections
    for projection in result.session.projections:
        assert len(projection.samples) == 40


@pytest.mark.parametrize("script_run", [example.run, xray_stored_data.run], ids=["model", "stored"])
def test_workbook_without_the_crash_declarations_is_rejected_before_the_run_folder(
    tmp_path: Path, script_run: Callable[..., object]
) -> None:
    """Both crash X-Ray scripts reject a workbook of another model before the run folder."""
    # This workbook declares three variables and two quantities, not the crash model.
    with pytest.raises(ValueError, match="five crash design variables"):
        script_run(workbook_file=XRAY_FILE, results_folder=tmp_path, show_figures=False)
    assert list(tmp_path.iterdir()) == []
