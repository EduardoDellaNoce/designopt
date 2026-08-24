"""Behavioral tests for differentiation, integration, filtering, and I/O.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from designopt.core.integrate import RungeKuttaMethod, integrate_runge_kutta
from designopt.core.io import (
    ConsoleLogging,
    ConsoleLoggingError,
    RunArchive,
    archive_files,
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
from designopt.core.resources import ResourceBudgetPolicy
from designopt.core.signal import (
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)


class DifferentiationTests(unittest.TestCase):
    """Exercise arbitrary stencils and sample-first tensor layouts."""

    def test_coefficients_and_polynomial_signal(self) -> None:
        assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])
        coordinates = np.linspace(-2.0, 2.0, 9)
        derivative = signal_derivative(coordinates**3, coordinates, 1, 5)
        assert_allclose(derivative, 3.0 * coordinates**2, atol=1e-12)

    def test_signal_derivative_reuses_repeated_boundary_stencils(self) -> None:
        """Long signals solve each unique finite-difference stencil only once."""

        signal = np.linspace(-3.0, 3.0, 1_000) ** 3
        with patch(
            "designopt.core.numdiff.finite_difference_coefficients",
            wraps=finite_difference_coefficients,
        ) as coefficient_solver:
            derivative = signal_derivative(signal, 0.01, 1, 7)
        self.assertLessEqual(coefficient_solver.call_count, 7)
        self.assertEqual(derivative.shape, signal.shape)

    def test_gradient_vector_outputs(self) -> None:
        def function(points: np.ndarray) -> np.ndarray:
            return np.column_stack((points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1]))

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


class IntegrationTests(unittest.TestCase):
    """Exercise Runge--Kutta state, auxiliary output, and held-input paths."""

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


class SignalFilteringTests(unittest.TestCase):
    """Check every signal-filtering contract, rejections included."""

    def test_spencer_smoothing_preserves_cubic_signal(self) -> None:
        """Spencer's weights and the quadratic edge rule reproduce cubics."""

        sample_points = np.arange(-10.0, 11.0)
        signal = sample_points**3 - 2.0 * sample_points**2 + 3.0 * sample_points + 1.0
        assert_allclose(spencer_smoothing(signal), signal, atol=1e-12)

    def test_spencer_smoothing_preserves_input_shape_and_edges(self) -> None:
        """The first and last three samples are returned unchanged."""

        signal = np.arange(1.0, 22.0)
        smoothed = spencer_smoothing(signal)
        self.assertEqual(smoothed.shape, signal.shape)
        assert_allclose(smoothed[:3], signal[:3])
        assert_allclose(smoothed[-3:], signal[-3:])

    def test_spencer_smoothing_rejects_short_signals(self) -> None:
        """Fewer than nine samples cannot fill the smoothing neighborhood."""

        with self.assertRaisesRegex(ValueError, "at least nine samples"):
            spencer_smoothing(np.arange(1.0, 9.0))

    def test_spencer_smoothing_rejects_matrix_input(self) -> None:
        """Only one-dimensional signals are accepted."""

        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            spencer_smoothing(np.ones((3, 3)))

    def test_low_pass_filter_first_order_has_known_step_response(self) -> None:
        """Trapezoidal integration reproduces the known step response."""

        filtered = low_pass_filter_first_order([0.0, 5.0, 5.0], [0.0, 0.1, 0.2], 0.2)
        assert_allclose(filtered, [0.0, 1.25, 3.4375], atol=1e-12)

    def test_low_pass_filter_first_order_rejects_invalid_inputs(self) -> None:
        """Time-vector length, monotonicity, and time constant are validated."""

        with self.assertRaisesRegex(ValueError, "time_values must contain 2 entries"):
            low_pass_filter_first_order([1.0, 2.0], [0.0, 1.0, 2.0], 0.1)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            low_pass_filter_first_order([1.0, 2.0], [1.0, 0.0], 0.1)
        with self.assertRaisesRegex(ValueError, "filter_time_constant must be positive"):
            low_pass_filter_first_order([1.0, 2.0], [0.0, 1.0], 0.0)

    def test_derivative_filter_caps_initial_stencil_for_short_signal(self) -> None:
        """The forward stencil shrinks to the available samples and stays finite."""

        derivative = derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 1.0)
        self.assertEqual(derivative.shape, (2,))
        self.assertTrue(np.all(np.isfinite(derivative)))
        with self.assertRaisesRegex(ValueError, "at least two strictly increasing"):
            derivative_with_low_pass_filter([1.0], [0.0], 1.0)


class MatrixManipulationSubstitutionTests(unittest.TestCase):
    """Check that NumPy ``reshape`` gives row-major flattening and its exact inverse."""

    def test_row_major_reshape_replaces_matrix_to_column_vector_helpers(self) -> None:
        """``reshape`` reproduces row-major flattening and its exact inverse."""

        matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        flattened = matrix.reshape(-1)
        assert_allclose(flattened, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        assert_allclose(flattened.reshape(matrix.shape), matrix)
        rectangular = np.arange(12.0).reshape(3, 4)
        assert_allclose(rectangular.reshape(-1).reshape(3, 4), rectangular)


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

    def test_spreadsheet_literal_resource_limits(self) -> None:
        """Cell parsing rejects excessive text, nesting, and element counts."""

        with self.assertRaisesRegex(ValueError, "characters"):
            parse_spreadsheet_value("12345", maximum_text_length=4)
        nested = "1"
        for _ in range(4):
            nested = "{" + nested + "}"
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            parse_spreadsheet_value(nested, maximum_nesting_depth=3)
        with self.assertRaisesRegex(ValueError, "more than 3 elements"):
            parse_spreadsheet_value("[1 2; 3 4]", maximum_elements=3)
        with self.assertRaisesRegex(ValueError, "more than 2 elements"):
            parse_spreadsheet_value("{1, {2, 3}}", maximum_elements=2)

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

    def test_run_directory_creation_is_atomic_under_concurrency(self) -> None:
        """Concurrent callers receive distinct directories without a check-create race."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ThreadPoolExecutor(max_workers=8) as executor:
                paths = tuple(executor.map(lambda _: create_run_directory(root, "case"), range(8)))
        self.assertEqual(len(paths), len(set(paths)))

    def test_run_archive_rejects_out_of_order_stream_cleanup(self) -> None:
        """Nested logging contexts cannot close a stream still owned by another archive."""

        with tempfile.TemporaryDirectory() as temporary:
            original_stdout = sys.stdout
            first = RunArchive("first", root=Path(temporary))
            second = RunArchive("second", root=Path(temporary))
            first.__enter__()
            second.__enter__()
            with self.assertRaisesRegex(RuntimeError, "last-in, first-out"):
                first.__exit__(None, None, None)
            second.__exit__(None, None, None)
            first.__exit__(None, None, None)
            self.assertIs(sys.stdout, original_stdout)

    def test_run_archive_records_resource_evidence_and_cleans_failed_entry(self) -> None:
        """Run evidence captures limits, while invalid estimates create no partial run."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = ResourceBudgetPolicy(maximum_samples=321)
            with RunArchive(
                "evidence",
                root=root,
                start_logging=False,
                resource_policy=policy,
                work_estimates={"projection_samples": 123},
            ) as archive:
                assert archive.path is not None
                payload = json.loads(
                    (archive.path / "Resource Policy.json").read_text(encoding="utf-8")
                )
            self.assertEqual(payload["policy"]["maximum_samples"], 321)
            self.assertEqual(payload["work_estimates"]["projection_samples"], 123)

            with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                RunArchive(
                    "invalid",
                    root=root,
                    start_logging=False,
                    resource_policy=policy,
                    work_estimates={"bad": -1},
                ).__enter__()
            self.assertFalse((root / "RESULTS" / "invalid").exists())

    def test_archive_files_preserves_paths_and_rejects_link_escape(self) -> None:
        """Archive copies cannot flatten collisions or follow links outside search roots."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            (search / "left").mkdir(parents=True)
            (search / "right").mkdir()
            run.mkdir()
            (search / "left" / "data.txt").write_text("left", encoding="utf-8")
            (search / "right" / "data.txt").write_text("right", encoding="utf-8")
            copied = archive_files(
                run,
                ("left/data.txt", "right/data.txt"),
                (search,),
            )
            self.assertEqual(
                tuple(path.relative_to(run / "Files") for path in copied),
                (Path("left/data.txt"), Path("right/data.txt")),
            )

            outside = root / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link = search / "escape.txt"
            try:
                os.symlink(outside, link)
            except OSError:
                link.write_text("inside", encoding="utf-8")
                real_resolve = Path.resolve

                def escaped_resolve(path: Path, *args: object, **kwargs: object) -> Path:
                    if path == link:
                        return outside
                    return real_resolve(path, *args, **kwargs)  # type: ignore[arg-type]

                with (
                    patch.object(Path, "resolve", escaped_resolve),
                    self.assertRaisesRegex(ValueError, "outside its search folder"),
                ):
                    archive_files(run, ("escape.txt",), (search,))
            else:
                with self.assertRaisesRegex(ValueError, "outside its search folder"):
                    archive_files(run, ("escape.txt",), (search,))

    def test_archive_files_rolls_back_a_failed_copy_batch(self) -> None:
        """A mid-copy failure preserves the complete prior archive atomically."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            search.mkdir()
            (run / "Files").mkdir(parents=True)
            (run / "Files" / "prior.txt").write_text("prior", encoding="utf-8")
            (search / "first.txt").write_text("first", encoding="utf-8")
            (search / "second.txt").write_text("second", encoding="utf-8")
            copy_calls = 0

            def failing_copy(source: Path, target: Path) -> None:
                nonlocal copy_calls
                copy_calls += 1
                if copy_calls == 2:
                    raise OSError("injected copy failure")
                target.write_bytes(source.read_bytes())

            with (
                patch("designopt.core.io.run_archive.shutil.copy2", side_effect=failing_copy),
                self.assertRaisesRegex(OSError, "injected copy failure"),
            ):
                archive_files(run, ("first.txt", "second.txt"), (search,))

            self.assertEqual((run / "Files" / "prior.txt").read_text(encoding="utf-8"), "prior")
            self.assertFalse((run / "Files" / "first.txt").exists())
            self.assertFalse((run / "Files" / "second.txt").exists())
            self.assertEqual(tuple(run.glob(".Files-*-*")), ())

    def test_archive_files_recovers_a_process_interrupted_swap(self) -> None:
        """The next locked update restores prior files after the directory-swap crash window."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            backup = run / ".Files-backup-00000000000000000000000000000001"
            stage = run / ".Files-stage-00000000000000000000000000000001"
            search.mkdir()
            backup.mkdir(parents=True)
            stage.mkdir()
            (backup / "prior.txt").write_text("prior", encoding="utf-8")
            (stage / "uncommitted.txt").write_text("new", encoding="utf-8")
            (search / "added.txt").write_text("added", encoding="utf-8")

            archive_files(run, ("added.txt",), (search,))

            self.assertEqual((run / "Files" / "prior.txt").read_text(), "prior")
            self.assertEqual((run / "Files" / "added.txt").read_text(), "added")
            self.assertFalse((run / "Files" / "uncommitted.txt").exists())
            self.assertEqual(tuple(run.glob(".Files-*-*")), ())

    def test_archive_files_serializes_same_run_updates_and_rejects_existing_links(self) -> None:
        """Concurrent additions cannot lose updates and prior linked trees fail closed."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            search.mkdir()
            run.mkdir()
            (search / "first.txt").write_text("first", encoding="utf-8")
            (search / "second.txt").write_text("second", encoding="utf-8")
            start = Barrier(2)

            def _archive(name: str) -> tuple[Path, ...]:
                """Start both same-run archive transactions together."""
                start.wait(5)
                return archive_files(run, (name,), (search,))

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = tuple(
                    executor.submit(_archive, name) for name in ("first.txt", "second.txt")
                )
                for future in futures:
                    future.result()
            self.assertEqual((run / "Files" / "first.txt").read_text(), "first")
            self.assertEqual((run / "Files" / "second.txt").read_text(), "second")

            outside = root / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            linked = run / "Files" / "linked.txt"
            try:
                os.symlink(outside, linked)
            except OSError:
                return
            with self.assertRaisesRegex(ValueError, "link or reparse point"):
                archive_files(run, (), (search,))

    def test_archive_files_lock_serializes_cross_process_updates(self) -> None:
        """A second process cannot enter one run transaction while its lock is held."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            search.mkdir()
            run.mkdir()
            (search / "data.txt").write_text("data", encoding="utf-8")
            holder_script = (
                "import sys\n"
                "from pathlib import Path\n"
                "from designopt.core.io.run_archive import _exclusive_archive_lock\n"
                "with _exclusive_archive_lock(Path(sys.argv[1])):\n"
                "    print('locked', flush=True)\n"
                "    sys.stdin.readline()\n"
            )
            contender_script = (
                "import sys\n"
                "from pathlib import Path\n"
                "from designopt.core.io import archive_files\n"
                "print('attempting', flush=True)\n"
                "archive_files(Path(sys.argv[1]), ('data.txt',), (Path(sys.argv[2]),))\n"
                "print('committed', flush=True)\n"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", holder_script, str(run)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            contender: subprocess.Popen[str] | None = None
            try:
                assert holder.stdout is not None
                self.assertEqual(holder.stdout.readline().strip(), "locked")
                contender = subprocess.Popen(
                    [sys.executable, "-c", contender_script, str(run), str(search)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                assert contender.stdout is not None
                self.assertEqual(contender.stdout.readline().strip(), "attempting")
                with self.assertRaises(subprocess.TimeoutExpired):
                    contender.wait(timeout=0.25)
            finally:
                if holder.stdin is not None:
                    holder.stdin.write("\n")
                    holder.stdin.flush()
                holder.wait(timeout=5)
            assert contender is not None
            self.assertEqual(contender.wait(timeout=5), 0)
            assert contender.stdout is not None
            self.assertEqual(contender.stdout.readline().strip(), "committed")
            self.assertEqual((run / "Files" / "data.txt").read_text(), "data")

    def test_archive_files_rejects_a_linked_lock_file(self) -> None:
        """The synchronization file cannot redirect locking outside the run tree."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            search = root / "search"
            run.mkdir()
            search.mkdir()
            outside = root / "outside.lock"
            outside.write_bytes(b"x")
            try:
                os.symlink(outside, run / ".Files.lock")
            except OSError:
                return
            with self.assertRaisesRegex(ValueError, "owned regular file"):
                archive_files(run, (), (search,))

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


if __name__ == "__main__":
    unittest.main()
