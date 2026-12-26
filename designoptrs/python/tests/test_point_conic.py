# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check conic model ownership, progress and certificates through the Python interface."""

import unittest

import designoptrs as opt
import numpy as np
from designoptrs.contracts import ConicInteriorPointIteration


def norm_program() -> opt.ConicProgram:
    """Require the scalar design to equal or exceed the norm of [3, 4]."""
    return opt.ConicProgram(
        c=[1], A=np.empty((0, 1)), b=[], G=[[-1], [0], [0]], h=[0, 3, 4],
        cones=[opt.SecondOrderCone(dimension=3)],
    )


class ConicProgramTests(unittest.TestCase):
    """Verify conic model data and the meaning of returned solver evidence."""

    def test_packed_coordinates_and_mixed_blocks(self) -> None:
        """Keep symmetric scaling and cone order when the original arrays change."""
        matrix = opt.PositiveSemidefiniteCone(order=2)
        packed = matrix.pack([[1, 2], [2, 3]])
        np.testing.assert_allclose(packed, [1, 2 * np.sqrt(2), 3])
        np.testing.assert_allclose(matrix.unpack(packed), [[1, 2], [2, 3]])
        cones = (matrix, opt.NonnegativeCone(np.int64(1)), opt.SecondOrderCone(2))  # type: ignore[arg-type]
        coefficients = np.arange(6.0)[:, None]
        model = opt.ConicProgram([1], [[1]], [1], coefficients, np.ones(6), cones)
        coefficients.fill(0)
        model.G.fill(0)
        self.assertEqual(model.cones, cones)
        self.assertEqual([block.dimension for block in model.cones], [3, 1, 2])
        np.testing.assert_array_equal(model.G[:, 0], np.arange(6))

    def test_solution_keeps_checked_gap_and_empty_equalities(self) -> None:
        """Attach bounds to an optimum and preserve the rank of zero-length arrays."""
        program = norm_program()
        self.assertEqual(program.A.shape, (0, 1))
        result = opt.solve_conic_program(program, options={"history_limit": 1})
        self.assertEqual(result["status"], "optimal")
        self.assertTrue(result["success"])
        self.assertEqual(result["equality_multipliers"].shape, (0,))
        self.assertEqual(result["cone_multipliers"].shape, (3,))
        self.assertEqual(result["history"][-1]["iteration"], result["n_iterations"])
        np.testing.assert_allclose(result["point"], [5])
        np.testing.assert_allclose(result["slack_values"], [5, 3, 4])
        assert result["dual_lower_bound"] is not None
        assert result["duality_gap"] is not None
        self.assertLessEqual(result["dual_lower_bound"], 5)
        self.assertGreaterEqual(result["objective_value"], 5)
        self.assertLessEqual(result["duality_gap"], 1e-8)
        self.assertIsNone(result["infeasibility_certificate"])

    def test_infeasible_constant_block_preserves_signed_certificate(self) -> None:
        """Keep separating multipliers distinct from an improving ray."""
        program = opt.ConicProgram(
            [0], np.empty((0, 1)), [], np.zeros((3, 1)), [0, 3, 4], (opt.SecondOrderCone(3),)
        )
        result = opt.solve_conic_program(program)
        self.assertEqual(result["status"], "infeasible")
        witness = result["infeasibility_certificate"]
        assert witness is not None
        self.assertEqual(witness["equality_multipliers"].shape, (0,))
        self.assertGreater(witness["contradiction"], 0)
        self.assertAlmostEqual(witness["contradiction"], float(-program.h @ witness["cone_multipliers"]))
        self.assertIsNone(result["dual_infeasibility_ray"])
        self.assertIsNone(result["unbounded_ray"])

    def test_ray_fields_distinguish_a_missing_feasible_origin(self) -> None:
        """Return the improving direction only under the verified certificate type."""
        for offset, status in [(0.0, "unbounded"), (1e-8, "dual_infeasible")]:
            with self.subTest(status=status):
                program = opt.ConicProgram(
                    [-1], np.empty((0, 1)), [], [[-1], [0], [0]],
                    [0, offset, 0], [opt.PositiveSemidefiniteCone(2)],
                )
                result = opt.solve_conic_program(program)
                self.assertEqual(result["status"], status)
                self.assertFalse(result["success"])
                self.assertEqual(result["feasible"], offset == 0)
                if offset == 0:
                    self.assertIsNone(result["dual_infeasibility_ray"])
                    ray = result["unbounded_ray"]
                else:
                    self.assertIsNone(result["unbounded_ray"])
                    ray = result["dual_infeasibility_ray"]
                assert ray is not None
                self.assertEqual(ray.shape, (1,))
                self.assertGreater(ray[0], 0)

    def test_progress_without_history_preserves_exceptions(self) -> None:
        """Observe each completed pair, preserve callback errors and keep solver data separate."""
        def stop(step: ConicInteriorPointIteration) -> bool:
            self.assertEqual(step["iteration"], 1)
            step["point"].fill(np.nan)
            return True

        def fail(step: ConicInteriorPointIteration) -> bool:
            raise RuntimeError(f"failure at {step['iteration']}")

        result = opt.solve_conic_program(
            norm_program(), options={"retain_history": False}, progress=stop
        )
        self.assertEqual(result["status"], "stopped")
        self.assertTrue(np.all(np.isfinite(result["point"])))
        self.assertEqual(result["history"], [])
        self.assertEqual(result["counts"]["subproblems"], 1)
        self.assertIsNone(result["duality_gap"])
        with self.assertRaisesRegex(RuntimeError, "failure at 1"):
            opt.solve_conic_program(norm_program(), progress=fail)

    def test_invalid_controls_do_not_coerce_to_valid_dimensions_or_options(self) -> None:
        """Reject Boolean dimensions, bad blocks and malformed option overrides."""
        with self.assertRaises(TypeError):
            opt.NonnegativeCone(True)
        with self.assertRaisesRegex(ValueError, "dimension"):
            opt.SecondOrderCone(1)
        with self.assertRaisesRegex(TypeError, "cones"):
            opt.ConicProgram([1], np.empty((0, 1)), [], [[1]], [1], ("zero",))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "step_fraction"):
            opt.solve_conic_program(norm_program(), options={"step_fraction": 1})
        with self.assertRaises(TypeError):
            opt.solve_conic_program(norm_program(), options={"max_iterations": True})
        with self.assertRaisesRegex(ValueError, "unknown"):
            opt.solve_conic_program(norm_program(), options={"unknown": 2})  # type: ignore[arg-type]
