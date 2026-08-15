"""Tests for numerical, safe-I/O, and sparse truss foundations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import sys
import tempfile
import unittest
from collections.abc import Callable
from io import StringIO
from pathlib import Path

import numpy as np
from designopt.core.integrate import RungeKuttaMethod, integrate_runge_kutta
from designopt.core.io import (
    ConsoleLogging,
    ConsoleLoggingError,
    RunArchive,
    create_run_directory,
    get_date_time,
    get_number_digits_integer,
    parse_spreadsheet_value,
    save_diary_files,
)
from designopt.core.numdiff import (
    finite_difference_coefficients,
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)
from designopt.core.signal import (
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)
from designopt.point.coefficients import (
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)
from designopt.truss import TrussModel, analyze_truss, truss_strain, truss_stress
from numpy.testing import assert_allclose


class DifferentiationTests(unittest.TestCase):
    """Exercise arbitrary stencils and sample-first tensor layouts."""

    def test_coefficients_and_polynomial_signal(self) -> None:
        assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])
        coordinates = np.linspace(-2.0, 2.0, 9)
        derivative = signal_derivative(coordinates**3, coordinates, 1, 5)
        assert_allclose(derivative, 3.0 * coordinates**2, atol=1e-12)

    def test_gradient_vector_outputs(self) -> None:
        def function(points: np.ndarray) -> np.ndarray:
            return np.column_stack(
                (points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1])
            )

        result = gradient(function, [[2.0, 3.0], [1.0, -2.0]], step_size=1e-5)
        assert not isinstance(result, tuple)
        expected = np.array([[[4.0, 1.0], [3.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]])
        assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8)

    def test_gradient_evaluates_the_base_point_first_and_values_can_be_reused(self) -> None:
        result = gradient(
            lambda points: np.sum(points, axis=1),
            [[2.0, 3.0]],
            step_size=0.1,
            relative_points=[0, 1],
        )
        assert not isinstance(result, tuple)
        assert_allclose(result.evaluation_points, [[2.0, 3.0], [2.1, 3.0], [2.0, 3.1]])
        assert_allclose(result.values, [[[1.0, 1.0]]])
        reused = gradient_from_function_values(
            result.function_values,
            True,
            [-1.0, 1.0],
            [[0.1, 0.1]],
        )
        assert_allclose(reused, result.values)

    def test_gradient_evaluation_adapter_preserves_empty_constraint_output(self) -> None:
        """Injected evaluators support objective/constraint-shaped call protocols."""

        def adapter(
            function: Callable[[np.ndarray], object],
            points: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            return np.asarray(function(points)), np.empty((points.shape[0], 0))

        result = gradient(
            lambda points: np.sum(points**2, axis=1),
            [[1.0, 2.0]],
            step_size=1e-5,
            evaluation_adapter=adapter,
        )
        assert isinstance(result, tuple)
        assert_allclose(result[0].values, [[[2.0, 4.0]]], atol=1e-8)
        self.assertEqual(result[1].values.shape, (1, 0, 2))

    def test_pre_evaluated_empty_values_return_empty_gradient(self) -> None:
        """The public reuse helper returns an empty gradient for empty function values."""

        result = gradient_from_function_values([], False, [1.0], [[0.1]])
        self.assertEqual(result.shape, (0,))

    def test_hessian_quadratic(self) -> None:
        matrix = np.array([[2.0, 0.5], [0.5, 3.0]])

        def function(points: np.ndarray) -> np.ndarray:
            return np.einsum("ni,ij,nj->n", points, matrix, points)

        result = hessian(function, [[0.5, -0.2], [2.0, 3.0]], step_size=1e-3)
        assert not isinstance(result, tuple)
        assert_allclose(
            result.values[:, 0],
            np.repeat((2.0 * matrix)[None, :, :], 2, axis=0),
            atol=1e-8,
        )
        # One two-dimensional central-stencil sample uses one base point,
        # four diagonal perturbations, and four nonbase mixed perturbations.
        self.assertEqual(result.evaluation_points.shape[0], 18)
        assert result.gradient_values is not None
        expected_gradient = 2.0 * np.asarray([[0.5, -0.2], [2.0, 3.0]]) @ matrix
        assert_allclose(result.gradient_values[:, 0], expected_gradient, atol=1e-8)


class IntegrationAndSignalTests(unittest.TestCase):
    """Exercise all RK paths and signal filters."""

    def test_rk4_exponential_and_auxiliary_output(self) -> None:
        def ode(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
            return state, np.array([state[0] + time])

        times = np.linspace(0.0, 1.0, 101)
        result = integrate_runge_kutta(ode, times, [1.0], method=RungeKuttaMethod.FOURTH_ORDER)
        assert_allclose(result.states[:, 0], np.exp(times), rtol=1e-9)
        self.assertIsNotNone(result.outputs)
        assert result.outputs is not None
        assert_allclose(result.outputs[:, 0], result.states[:, 0] + times)

    def test_external_input_is_held_during_stages(self) -> None:
        def ode(
            state: np.ndarray,
            input_value: np.ndarray,
            time: float,
        ) -> np.ndarray:
            del state, time
            return input_value

        result = integrate_runge_kutta(
            ode,
            [0.0, 1.0, 2.0],
            [0.0],
            [[1.0], [2.0], [100.0]],
            method=RungeKuttaMethod.FOURTH_ORDER,
        )
        assert_allclose(result.states[:, 0], [0.0, 1.0, 3.0])

    def test_filters_preserve_shapes_and_cubic_spencer(self) -> None:
        time = np.linspace(0.0, 1.0, 21)
        signal = np.sin(time)
        self.assertEqual(low_pass_filter_first_order(signal, time).shape, signal.shape)
        self.assertEqual(derivative_with_low_pass_filter(signal, time).shape, signal.shape)
        x = np.arange(21, dtype=float)
        assert_allclose(spencer_smoothing(x**3), x**3, atol=1e-10)


class CoefficientTests(unittest.TestCase):
    """Exercise exact affine and symmetric quadratic recovery."""

    def test_affine_multioutput(self) -> None:
        def function(points: np.ndarray) -> np.ndarray:
            return points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]

        coefficients = extract_affine_coefficients(function, 2)
        assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]])
        assert_allclose(coefficients.constant, [5.0, 6.0])

    def test_quadratic_cross_terms(self) -> None:
        matrix = np.array([[2.0, 0.75], [0.75, -1.0]])

        def function(points: np.ndarray) -> np.ndarray:
            return (
                np.einsum("ni,ij,nj->n", points, matrix, points)
                + points @ [3.0, 4.0]
                + 5.0
            )

        coefficients = extract_quadratic_coefficients(function, 2)
        assert_allclose(coefficients.quadratic[0], matrix)
        assert_allclose(coefficients.linear[0], [3.0, 4.0])
        assert_allclose(coefficients.constant, [5.0])

    def test_empty_function_returns_typed_empty_coefficients(self) -> None:
        """Absent coefficient callbacks produce empty typed records."""

        affine = extract_affine_coefficients(None, 3)
        quadratic = extract_quadratic_coefficients([], 3)
        assert not isinstance(affine, tuple)
        assert not isinstance(quadratic, tuple)
        self.assertEqual(affine.linear.shape, (0, 3))
        self.assertEqual(affine.constant.shape, (0,))
        self.assertEqual(quadratic.quadratic.shape, (0, 3, 3))
        self.assertEqual(quadratic.linear.shape, (0, 3))
        self.assertEqual(quadratic.constant.shape, (0,))

    def test_standard_form_program_extraction_and_validation(self) -> None:
        """Numeric probes recover the standard-form coefficients and validate the model."""

        coefficients = extract_program_coefficients(
            lambda points: points[:, 0] ** 2 + points[:, 0] * points[:, 1] + 3.0,
            lambda points: np.column_stack((points[:, 0] - 2.0, -points[:, 1] - 1.0)),
            [lambda points: points[:, 0] + points[:, 1] - 4.0],
            2,
            programming="quadratic",
        )
        assert coefficients.quadratic is not None
        assert_allclose(coefficients.quadratic, [[2.0, 1.0], [1.0, 0.0]])
        assert_allclose(coefficients.linear, [0.0, 0.0])
        self.assertEqual(coefficients.constant, 3.0)
        assert_allclose(coefficients.inequality, [[1.0, 0.0], [0.0, -1.0]])
        assert_allclose(coefficients.inequality_bound, [2.0, 1.0])
        assert_allclose(coefficients.equality, [[1.0, 1.0]])
        assert_allclose(coefficients.equality_bound, [4.0])
        with self.assertRaisesRegex(ValueError, "not of the requested polynomial degree"):
            extract_program_coefficients(
                lambda points: points[:, 0] ** 3,
                None,
                None,
                1,
                programming="quadratic",
            )


class SpreadsheetAndArchiveTests(unittest.TestCase):
    """Exercise the inert literal grammar and scoped run folders."""

    def test_safe_literal_grammar(self) -> None:
        assert_allclose(parse_spreadsheet_value("[1 2; 3,4]"), [[1, 2], [3, 4]])
        self.assertEqual(parse_spreadsheet_value("true"), True)
        self.assertEqual(parse_spreadsheet_value("'it''s safe'"), "it's safe")
        cell = parse_spreadsheet_value("{'red', [1 2]; false, {3, 'x'}}")
        self.assertIsInstance(cell, list)
        assert isinstance(cell, list)
        self.assertEqual(cell[0][0], "red")
        assert_allclose(cell[0][1], [[1, 2]])
        malicious = "__import__('os').system('bad')"
        self.assertEqual(parse_spreadsheet_value(malicious), malicious)

    def test_malformed_literals_raise(self) -> None:
        for literal in ("[1 2", "[1; 2 3]", "{1,}", "{1;2,3}"):
            with self.subTest(literal=literal), self.assertRaises(ValueError):
                parse_spreadsheet_value(literal)

    def test_run_archive_collision_logging_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = create_run_directory(root, "case")
            second = create_run_directory(root, "case")
            self.assertNotEqual(first, second)
            logger = logging.getLogger("sso-test-run-archive")
            logger.setLevel(logging.INFO)
            original_stdout = sys.stdout
            original_stderr = sys.stderr
            with RunArchive("logged", root=root, logger=logger) as archive:
                logger.info("recorded")
                print("standard output marker")
                print("standard error marker", file=sys.stderr)
                path = archive.path
            self.assertIs(sys.stdout, original_stdout)
            self.assertIs(sys.stderr, original_stderr)
            assert path is not None
            diary = (path / "Console Output.txt").read_text(encoding="utf-8")
            self.assertIn("recorded", diary)
            self.assertIn("standard output marker", diary)
            self.assertIn("standard error marker", diary)
            with self.assertRaises(ValueError):
                create_run_directory(root, "../escape")

    def test_logging_compatibility_helpers(self) -> None:
        """Timestamp, digit, logger, and diary facades preserve their contracts."""

        self.assertRegex(get_date_time(), r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
        assert_allclose(get_number_digits_integer([0, 9, 10, -10]), [1, 1, 2, 2])
        stream = StringIO()
        logger = ConsoleLogging("info", [stream])
        logger.info("value=%d", 4)
        self.assertEqual(stream.getvalue(), "value=4")
        diagnostic_stream = StringIO()
        diagnostic_logger = ConsoleLogging("warn", [diagnostic_stream])
        diagnostic_logger.warn("ConsoleLoggingTest:Warning", "warning value=%d", 4)
        self.assertEqual(diagnostic_stream.getvalue(), "warning value=4")
        diagnostic_logger.warn("time: %s", "now")
        self.assertEqual(diagnostic_stream.getvalue(), "warning value=4time: now")
        with self.assertRaisesRegex(ConsoleLoggingError, "error value=9") as raised:
            diagnostic_logger.error("ConsoleLoggingTest:Error", "error value=%d", 9)
        self.assertEqual(raised.exception.diagnostic_identifier, "ConsoleLoggingTest:Error")
        self.assertEqual(
            diagnostic_stream.getvalue(),
            "warning value=4time: nowerror value=9",
        )
        with (
            tempfile.TemporaryDirectory() as temporary,
            save_diary_files("case", root=temporary, start_diary=False) as archive,
        ):
            self.assertIsNotNone(archive.path)


class TrussTests(unittest.TestCase):
    """Exercise direct stiffness, prescribed DOFs, signs, and mechanisms."""

    def test_one_dimensional_bar(self) -> None:
        model = TrussModel(
            node_positions=np.array([[0.0], [2.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=np.array([2.0]),
            young_moduli=np.array([100.0]),
            node_forces=np.array([[0.0], [10.0]]),
            prescribed_displacements=np.array([[0.0], [np.nan]]),
        )
        result = analyze_truss(model)
        assert_allclose(result.displacements, [[0.0], [0.1]])
        assert_allclose(result.reactions, [[-10.0], [0.0]])
        assert_allclose(result.axial_forces, [[-10.0, 10.0]])
        assert_allclose(result.strain, [0.05])
        assert_allclose(result.stress, [5.0])

    def test_prescribed_displacement_and_helpers(self) -> None:
        model = TrussModel(
            node_positions=np.array([[0.0], [1.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=2.0,
            young_moduli=10.0,
            node_forces=np.zeros((2, 1)),
            prescribed_displacements=np.array([[0.0], [0.1]]),
        )
        result = analyze_truss(model)
        assert_allclose(result.reactions, [[-2.0], [2.0]])
        assert_allclose(
            truss_strain(model.node_positions, result.displacements, model.connectivity), [0.1]
        )
        assert_allclose(truss_stress(result.axial_forces, 2.0), [1.0])

    def test_mechanism_is_rejected(self) -> None:
        model = TrussModel(
            node_positions=np.array([[0.0, 0.0], [1.0, 0.0]]),
            connectivity=np.array([[0, 1]]),
            cross_section_areas=1.0,
            young_moduli=1.0,
            node_forces=np.zeros((2, 2)),
            prescribed_displacements=np.array([[0.0, 0.0], [np.nan, np.nan]]),
        )
        with self.assertRaises(ValueError):
            analyze_truss(model)

    def test_fractional_and_nonfinite_connectivity_are_rejected(self) -> None:
        """Mechanics entry points reject node indices before integer casting."""

        positions = np.array([[0.0], [1.0]])
        displacements = np.array([[0.0], [0.1]])
        for connectivity in (
            np.array([[0.0, 1.9]]),
            np.array([[0.0, np.nan]]),
            np.array([[0.0, np.inf]]),
        ):
            with self.subTest(connectivity=connectivity), self.assertRaises(ValueError):
                truss_strain(positions, displacements, connectivity)

        with self.assertRaises(ValueError):
            TrussModel(
                node_positions=positions,
                connectivity=np.array([[0.0, 1.9]]),
                cross_section_areas=1.0,
                young_moduli=1.0,
                node_forces=np.zeros((2, 1)),
                prescribed_displacements=np.array([[0.0], [np.nan]]),
            )


if __name__ == "__main__":
    unittest.main()
