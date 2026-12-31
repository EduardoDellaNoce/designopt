# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check custom drivers at the boundary between Point and coordination."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from designoptpy import mdo, point
from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import scipy_minimize


def _one_sweep(driver: mdo.SubproblemDriver) -> mdo.CoordinationResult:
    def response(rows: FloatArray) -> FloatArray:
        assert np.all(np.abs(rows) <= 8)
        return rows

    x = mdo.Design("x", -2.0, bounds=(-8, 8), scale=4.0, owner="local")
    y = mdo.Output("y", bounds=(-8, 8))
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", response, (x,), (y,)),),
        objectives=(
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (y,)),
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (x,), owner="local"),
        ),
    )
    controls = mdo.CoordinationOptions(
        max_iterations=1, discipline_solvers={"local": mdo.SubproblemSolver(driver)}
    )
    return mdo.solve(model, mdo.ATC(), initial_couplings={y: 0.0}, coordination_options=controls)


def test_driver_coordinates_and_archived_decisions(tmp_path: Path) -> None:
    """A driver works in scaled coordinates while its saved history uses physical units."""

    def driver(local: point.OptimizationProblem) -> point.OptimizationResult:
        np.testing.assert_equal(local.initial_design, [[-0.5]])
        np.testing.assert_equal(local.bounds.upper, [2.0])
        return scipy_minimize(local)

    run = _one_sweep(driver)
    record = mdo.read_results(mdo.write_results(tmp_path, run))
    assert record == mdo.record_run(run)
    assert isinstance(record, mdo.CoordinationRecord)
    local, *_, system = record.history[0].decisions
    assert local.solver == f"{driver.__module__}.{driver.__qualname__}"
    np.testing.assert_equal(local.metrics["initial"], [-2.0])
    np.testing.assert_allclose(local.metrics["point"], [0.5], atol=1e-6)
    history = np.asarray(local.metrics["history"])
    np.testing.assert_allclose(history[-1, 2:], [0.5], atol=1e-6)
    assert system.solver == "scipy-minimize"
    assert isinstance(system.solver_options, Mapping)
    assert system.solver_options["method"] == "SLSQP"


def test_reject_out_of_bounds_driver_result() -> None:
    """A reported success outside the design domain must not reach the model."""

    def outside(local: point.OptimizationProblem) -> point.OptimizationResult:
        return replace(scipy_minimize(local), point=local.bounds.upper + 1)

    run = _one_sweep(outside)
    assert run.status == "subproblem_failed" and not run.success
    assert run.pending[-1].status == "infeasible"
    assert "objective_value" not in run.pending[-1].metrics


def test_failed_system_endpoint_follows_last_probe() -> None:
    """A failed stationarity check must not replace the endpoint with a probe."""

    def stalled(system: point.OptimizationProblem) -> point.OptimizationResult:
        result = scipy_minimize(system)
        system.objective(np.array([[0.75]]))
        return replace(result, success=False, status=point.OptimizationStatus.STALLED)

    x = mdo.Design("x", 0.0, bounds=(-1, 1))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u**2, (x,)),),
    )
    options = mdo.CoordinationOptions(system_solver=mdo.SubproblemSolver(stalled))
    run = mdo.solve(model, mdo.CO2(), coordination_options=options)
    assert not run.success and run.status == "subproblem_failed"
    assert run.pending[-1].status == "stalled"
    assert run.design is not None
    np.testing.assert_equal(run.design, [0.0])
