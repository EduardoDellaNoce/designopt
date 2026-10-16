"""Check calculated distribution dependencies using controlled import graphs.

Direct module imports produce distribution edges. Cycles prevent dependency ordering.
The tests use small graph inputs without scanning repository source or stored edges.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from tooling.architecture import dependency_cycle, distribution_dependencies


def test_cross_distribution_import_creates_dependency() -> None:
    """Verify that external and within-distribution imports do not create workspace edges."""
    edges = distribution_dependencies(
        {"sample.core": "core", "sample.solver": "solver"},
        {"sample.solver.method": ["sample.core.arrays", "sample.solver.options", "numpy"]},
    )
    assert "core" in edges["solver"]
    assert "solver" not in edges["solver"]
    assert "numpy" not in edges["solver"]


def test_cycle_is_rejected_from_calculated_edges() -> None:
    """Verify that mutually dependent distributions cannot be ordered for dependency loading."""
    cycle = dependency_cycle({"core": {"solver"}, "solver": {"core"}})
    assert {"core", "solver"} <= set(cycle)


def test_acyclic_dependencies_are_accepted() -> None:
    """Verify that a solver using an independent core has a valid dependency order."""
    assert not dependency_cycle({"core": set(), "solver": {"core"}})
