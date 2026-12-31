# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check how an extended design structure matrix represents the chosen method."""

import sys
from pathlib import Path

import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.xdsm import xdsm
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.plotting import plot_session


def _unexpected(_: FloatArray) -> FloatArray:
    """Reject evaluations while planning a solution method."""
    pytest.fail("Diagram construction called the physical model.")


def test_targets_replace_direct_connections_without_running_the_model() -> None:
    """The same model can pass an output directly or through an optimizer target."""
    x, y, z = mdo.Design("x", 0.0), mdo.Output("lift"), mdo.Output("drag")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("wing", _unexpected, (x,), (y,), algebraic=True),
            mdo.Discipline("body", _unexpected, (y,), (z,), algebraic=True),
        ),
        (mdo.Term(_unexpected, (z,)),),
    )
    direct = xdsm(model, mdo.MDF())
    keys = {node.label: node.key for node in direct.nodes}
    assert any(
        edge.source == keys["wing"] and edge.target == keys["body"] and "lift" in edge.quantities
        for edge in direct.links
    )
    assert not xdsm(model).process
    for method in (mdo.IDF(workers=2), mdo.AAO(), mdo.SAND()):
        plan = xdsm(model, method)
        system = next(node.key for node in plan.nodes if node.role == "optimizer")
        body = next(node.key for node in plan.nodes if node.label == "body")
        expected = "Trial response lift" if isinstance(method, mdo.SAND) else "Target lift"
        assert any(
            edge.source == system and edge.target == body and expected in edge.quantities
            for edge in plan.links
        )
        assert plan.process[0] == plan.process[-1] == system
        if isinstance(method, mdo.IDF):
            assert any("computed response" in n.detail for n in plan.nodes)
            _, paths = plan.phases[0]
            assert len(paths) == 2 and all(path[0] == path[-1] == system for path in paths)
        if isinstance(method, mdo.AAO):
            assert any("trial response" in n.detail for n in plan.nodes)
            assert any("Governing residuals" in e.quantities for e in plan.links)


def test_archived_subsystem_receives_only_external_targets(tmp_path: Path) -> None:
    """Reconstruct a subsystem boundary and its solver without retaining model callbacks."""
    x = mdo.Design("x", 1.0, owner="motor")
    shaft, wheel = mdo.Output("shaft"), mdo.Output("wheel")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("motor", lambda u: u, (x,), (shaft,)),
            mdo.Discipline("gear", lambda u: 2 * u, (shaft,), (wheel,)),
        ),
        (mdo.Term(lambda u: u**2, (wheel,)),),
    )
    method = mdo.ATC(parents={"motor": "drive", "gear": "drive", "drive": "system"})
    choice = mdo.SubproblemSolver("scipy-minimize", ScipyMinimizeOptions(method="COBYLA"))
    controls = mdo.CoordinationOptions(max_iterations=1, discipline_solvers={"motor": choice})
    declared = xdsm(model, method, coordination_options=controls)
    result = mdo.solve(
        model, method, coordination_options=controls, initial_couplings={shaft: 1.0, wheel: 2.0}
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    assert declared == xdsm(result) == xdsm(saved)
    drive = next(n.key for n in declared.nodes if n.label == "drive")
    root = next(n.key for n in declared.nodes if n.role == "optimizer")
    assert any(n.label == "motor" and "COBYLA" in n.detail for n in declared.nodes)
    edge = next(e for e in declared.links if e.source == root and e.target == drive)
    labels = " ".join(edge.quantities)
    assert "wheel" in labels and "shaft" not in labels
    _, targets = declared.phases[0]
    _, copies = declared.phases[-1]
    assert all(path[:2] == (root, drive) for path in targets)
    assert len(targets) == 2 and copies == tuple(path[::-1] for path in targets)
    with pytest.raises(ValueError, match="already specifies"):
        xdsm(saved, mdo.IDF())


def test_plot_needs_no_tex_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only publication export should require pyXDSM."""
    monkeypatch.setitem(sys.modules, "pyxdsm.XDSM", None)
    x, y = mdo.Design("x", 0.0), mdo.Output("y")
    model = mdo.Problem(
        (x,), (mdo.Discipline("wing", _unexpected, (x,), (y,)),), (mdo.Term(_unexpected, (y,)),)
    )
    plan = xdsm(model, mdo.CO1(system_solver="COBYLA"))
    with plot_session(show=False) as record:
        plot = plan.plot()
        record("diagram", plot)
        assert any("COBYLA" in text.get_text() for text in plot.figure.axes[0].texts)
    with pytest.raises(ImportError, match="pyXDSM"):
        plan.write_tikz(tmp_path / "plan.tikz")
