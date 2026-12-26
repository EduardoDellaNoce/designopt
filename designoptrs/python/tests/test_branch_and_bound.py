# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check mixed-integer linear search through the native Python binding."""

import unittest

import numpy as np

from designoptrs import LinearProgram, branch_and_bound
from designoptrs.contracts import BranchAndBoundIteration


class BranchAndBound(unittest.TestCase):
    """Check the integer maximum of x under 2x <= 3."""

    def setUp(self) -> None:
        """Use a relaxation with fractional optimum x = 1.5."""
        self.program = LinearProgram(
            [-1.0],
            [0.0],
            [3.0],
            constraints={"inequality_matrix": [[2.0]], "inequality_rhs": [3.0]},
            integer_variables=[0],
        )

    def test_cut_round_and_node_cap(self) -> None:
        """One Gomory cut closes the root while a plain split leaves two open nodes."""
        limited = branch_and_bound(self.program, options={"max_nodes": 1})
        self.assertEqual(limited["status"], "max_iterations")
        self.assertEqual(limited["open_nodes"], 2)
        self.assertIsNone(limited["objective_value"])
        self.assertIsNone(limited["relative_gap"])
        solved = branch_and_bound(
            self.program,
            options={
                "max_nodes": 1,
                "cuts": "gomory",
                "cut_rounds": 1,
                "history_limit": 0,
            },
        )
        self.assertEqual(solved["status"], "optimal")
        np.testing.assert_array_equal(solved["point"], [1.0])
        self.assertEqual(solved["objective_value"], -1.0)
        self.assertEqual(solved["absolute_gap"], 0.0)
        self.assertEqual(solved["global_cuts"], 1)
        self.assertEqual(solved["local_cuts"], 0)
        self.assertEqual(solved["history"], [])

    def test_live_node_and_observer_failure(self) -> None:
        """A stop preserves live node evidence and a callback exception reaches the caller."""
        nodes: list[BranchAndBoundIteration] = []

        def stop(node: BranchAndBoundIteration) -> bool:
            nodes.append(node)
            return True

        result = branch_and_bound(
            self.program,
            options={"branching": "pseudo-costs", "node_selection": "depth-first"},
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(nodes[0]["branch_variable"], 0)
        self.assertEqual(nodes[0]["counts"], result["history"][0]["counts"])
        self.assertIsNone(nodes[0]["incumbent"])

        def fail(node: BranchAndBoundIteration) -> bool:
            raise LookupError(f"node {node['iteration']}")

        with self.assertRaisesRegex(LookupError, "node 1"):
            branch_and_bound(self.program, progress=fail)

    def test_invalid_cut_options(self) -> None:
        """Unknown cut names and Boolean trial counts cannot select a solver policy."""
        with self.assertRaisesRegex(ValueError, "cuts"):
            branch_and_bound(self.program, options={"cuts": "unknown"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            branch_and_bound(self.program, options={"cut_rounds": True})
