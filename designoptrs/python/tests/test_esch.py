# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the evolutionary strategy with Cauchy distribution (ESCH) at the Python boundary."""

import unittest
from typing import cast

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, optimize_population_domain, solve
from designoptrs.contracts import (
    FeasiblePopulationIteration,
    FeasiblePopulationResult,
    FloatArray,
)


class Esch(unittest.TestCase):
    """Check that progress and retained records describe only evaluated designs."""

    def test_progress_can_replay_mutations_without_history(self) -> None:
        """Mutations apply in draw order and selection indices refer to the combined rows."""
        batches: list[FloatArray] = []
        seen: list[FeasiblePopulationIteration] = []

        def sphere(points: FloatArray) -> FloatArray:
            batches.append(points.copy())
            return np.sum(points**2, axis=1)

        def stop(step: FeasiblePopulationIteration) -> bool:
            seen.append(step)
            return True

        result = optimize_population_domain(
            "esch",
            sphere,
            DesignBox([0.0, -1.0], [3.0, 1.0]),
            initial=[[0.0, 0.0], [3.0, 1.0]],
            integer_variables=[0],
            seed=17,
            options={
                "population_size": 2,
                "offspring_count": 3,
                "mutation_count": 12,
                "cauchy_scale": 0.25,
                "history": {"retain": False},
            },
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["history"], [])
        self.assertEqual(result["counts"]["objective"], 5)
        parents, evaluated = batches
        np.testing.assert_array_equal(evaluated[:, 0], np.rint(evaluated[:, 0]))
        details = seen[0]["details"]
        assert details is not None and details["kind"] == "esch"
        self.assertEqual(details["mutation_indices"].shape, (12, 2))
        children = details["offspring"].copy()
        for (row, column), value in zip(
            details["mutation_indices"], details["mutation_values"], strict=True
        ):
            children[row, column] = value
        np.testing.assert_array_equal(children, evaluated)
        np.testing.assert_array_equal(details["mutated"], evaluated)
        survivors = np.vstack((parents, evaluated))[details["survivor_indices"]]
        population = seen[0]["population"]
        assert population is not None
        np.testing.assert_array_equal(
            survivors, [candidate["point"] for candidate in population]
        )

    def test_workflow_keeps_the_partial_generation(self) -> None:
        """The workflow budget leaves one child for the last retained generation."""
        result = solve(
            lambda x: float(x[0] ** 2),
            [[0.0], [2.0]],
            DesignBox([0.0], [2.0]),
            solver="esch",
            integer_variables=[0],
            evaluation_budget=6,
            options={
                "seed": 19,
                "options": {
                    "population_size": 2,
                    "offspring_count": 3,
                    "mutation_count": 0,
                    "history": {"limit": 1},
                },
            },
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["objective"], 6)
        self.assertEqual(result["details"]["kind"], "population")
        run = cast(FeasiblePopulationResult, result["details"]["result"])
        self.assertEqual(run["seed"], 19)
        self.assertEqual(run["n_iterations"], 2)
        self.assertEqual(len(run["history"]), 1)
        details = run["history"][0]["details"]
        assert details is not None and details["kind"] == "esch"
        self.assertEqual(details["parent_indices"].shape, (1, 2))
        self.assertEqual(details["mutation_indices"].shape, (0, 2))

    def test_workflow_ranks_initial_parents_by_the_selected_merit(self) -> None:
        """Scalar merit can select the infeasible parent before the first generation."""
        result = solve(
            lambda x: -float(x[0]),
            [[0.0], [1.0]],
            DesignBox([0.0], [1.0]),
            solver="esch",
            constraints=lambda x: ConstraintResiduals([x[0]]),
            options={
                "feasibility": {"constraint_selection": "scalar-merit"},
                "options": {"population_size": 2, "max_iterations": 0},
            },
        )
        np.testing.assert_array_equal(result["initial_point"], [1.0])
        self.assertEqual(result["initial_objective_value"], -1.0)

    def test_boolean_mutation_count_is_rejected(self) -> None:
        """A boolean cannot silently switch off mutation."""
        with self.assertRaises(TypeError):
            optimize_population_domain(
                "esch",
                lambda x: self.fail("unexpected evaluation"),
                DesignBox([0.0], [1.0]),
                options={"mutation_count": False},
            )
