# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check workbook-configured car-crash projections, box optimization, and failure signals.

The X-Ray session example reads a car-crash problem from a workbook, evaluates every requested
projection without a display, and can optimize the solution box and export its evidence.
Crash formulas give the expected deficits. A failed model run must raise its own error.
Optimization is slow, so it runs in the dedicated slow-test group. The X-Ray application tests
check the export files.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import examples.application_examples.xray_session as example
from designoptpy.sso.xray import parse_xray_workbook


def test_headless_run_parses_workbook_and_evaluates_all_projections() -> None:
    """The default call needs no display and evaluates every desired pair.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The deficits are three quantities. The first is kinetic energy minus absorbed work. The
    second is the excess of the peak acceleration max(F1, F2) / m over 320, divided by 320.
    The third is the force order F1 - F2.

    Regression: the workbook example losing projection pairs or crash-limit conversion.
    """
    result = example.run(rng=np.random.default_rng(1))
    assert result.saved_directory is None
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
    """A failing model stops an export run with its own error and writes no export folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    monkeypatch : pytest.MonkeyPatch
        Pytest patch fixture that restores each changed attribute or environment variable
        after the test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The application controller keeps a model error for its window. The script raises it, so
    a failed request never returns as a result.

    Regression: failed example exports returning a result or creating an output folder.
    """

    def failing_model(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Raise the controlled model failure for every design batch.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.
        parameters : np.ndarray
            Shared nonempty real parameter vector; the first entry supplies the controlled
            raw response.

        Returns
        -------
        np.ndarray
            No response is returned; RuntimeError always interrupts evaluation.

        Notes
        -----
        The callback accepts the example's five-variable samples and parameter vector
        without evaluating physics.
        """
        raise RuntimeError("controlled car-crash failure")

    monkeypatch.setattr(example, "_car_crash_5d_evaluator", failing_model)
    with pytest.raises(RuntimeError, match="controlled car-crash failure"):
        example.run(save_directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_export_run_returns_a_folder_with_the_evaluated_projections(tmp_path: Path) -> None:
    """A successful export run returns its new folder, whose archive holds the session rows.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The script delegates the export to the X-Ray controller. The returned folder must lie in
    the requested directory, and each archived projection must keep the samples and deficits of
    the returned session in the same row order.

    Regression: the example export route losing its folder or misaligning exported rows.
    """
    result = example.run(save_directory=tmp_path, rng=np.random.default_rng(1))
    assert result.saved_directory is not None
    assert result.saved_directory.parent == tmp_path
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


@pytest.mark.slow
def test_optimize_updates_the_retained_solution_box() -> None:
    """Requesting optimization retains a box Solution Space Optimization (SSO) trace.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The returned nondegenerate region must contain a useful feasible design at its center
    and accept more independent validation designs than the initial box.

    Regression: the optimization example retaining its initial box or stale projection geometry.
    """
    initial_domain, _ = example.parse_xray_workbook(example.WORKBOOK)
    initial_box = initial_domain.solution_box.as_array()
    result = example.run(optimize=True, rng=np.random.default_rng(2))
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
    unit_samples = np.random.default_rng(19).uniform(size=(512, 5))

    def acceptable_fraction(bounds: np.ndarray) -> float:
        """Measure crash feasibility on the same independent validation designs.

        Parameters
        ----------
        bounds : np.ndarray
            Finite ordered box bounds with shape (2,5), in force, force, mass, stroke,
            stroke order.

        Returns
        -------
        float
            The fraction in [0,1] satisfying energy, acceleration, and force-order
            requirements.

        Notes
        -----
        The captured 512 uniform unit rows are mapped affinely into each box, giving a
        paired validation comparison.
        """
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
    """A requested monitor replaces the workbook value in the returned domain.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The car-crash workbook names monitor 2. A headless run builds no window, so the test
    reads the domain that a window would use.

    Regression: a caller being unable to choose the window monitor without editing the workbook.
    """
    workbook_domain, _ = parse_xray_workbook(example.WORKBOOK)
    assert workbook_domain.monitor == 2
    assert example.run(rng=1, monitor=1).domain.monitor == 1
