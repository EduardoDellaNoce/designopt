"""Check differentiation, integration, filtering, and input/output (I/O) behavior.

Analytic numeric results and controlled filesystem fixtures verify public input
and result rules and archive recovery. Fixtures are files and collaborators that set up
the controlled test conditions.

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
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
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


@contextmanager
def _directory_link(target: Path, link: Path) -> Iterator[None]:
    """Create a real link to the test directory and remove only the link on exit.

    Windows junctions are directory redirections and test whether archives reject redirected
    paths. They do not require symbolic-link privileges. POSIX systems use an operating-system
    directory symbolic link. Failure to create a required controlled test data fails the test
    instead of skipping it.
    """
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    else:
        os.symlink(target, link, target_is_directory=True)
    try:
        yield
    finally:
        if os.name == "nt":
            os.rmdir(link)
        else:
            link.unlink()


def _archive_tree(root: Path) -> dict[Path, bytes | None]:
    """Read the controlled archive's visible directories and exact file returned values."""
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


class DifferentiationTests(unittest.TestCase):
    """Check finite-difference point patterns and arrays with samples on the first axis."""

    def test_coefficients_and_polynomial_signal(self) -> None:
        """Check centered first-derivative weights and the analytic derivative of a cubic signal.

        Unit offsets [-1, 0, 1] give (f(1) - f(-1)) / 2, hence weights [-0.5, 0, 0.5].
        The five-point local polynomial rule differentiates a cubic exactly apart from roundoff.
        For the controlled signal f(x) = x**3, the independent derivative is 3 * x**2.
        """
        assert_allclose(finite_difference_coefficients([-1, 0, 1], 1), [-0.5, 0.0, 0.5])
        coordinates = np.linspace(-2.0, 2.0, 9)
        derivative = signal_derivative(coordinates**3, coordinates, 1, 5)
        assert_allclose(derivative, 3.0 * coordinates**2, atol=1e-12)

    def test_signal_derivative_is_accurate_for_a_long_polynomial_signal(self) -> None:
        """Long signals retain the expected derivative at boundaries and inside."""

        coordinates = np.linspace(-3.0, 3.0, 1_000)
        derivative = signal_derivative(coordinates**3, coordinates, 1, 7)
        assert_allclose(derivative, 3.0 * coordinates**2, rtol=2e-10, atol=2e-10)

    def test_gradient_vector_outputs(self) -> None:
        """Check two output gradients at two controlled sample points.

        Derivative axes are sample, output, and variable, in that order. For f1 = x**2 + y,
        the variable derivatives are [2*x, 1]. For f2 = x*y, they are [y, x]. Substitution
        at (2, 3) and (1, -2) gives the two literal output-gradient blocks below.
        """

        def function(points: np.ndarray) -> np.ndarray:
            return np.column_stack((points[:, 0] ** 2 + points[:, 1], points[:, 0] * points[:, 1]))

        result = gradient(function, [[2.0, 3.0], [1.0, -2.0]], step_size=1e-5)
        assert not isinstance(result, tuple)
        expected = np.array([[[4.0, 1.0], [3.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]])
        assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8)

    def test_gradient_values_can_be_reused(self) -> None:
        """The public derivative function using stored evaluations reproduces a linear gradient."""
        result = gradient(
            lambda points: np.sum(points, axis=1),
            [[2.0, 3.0]],
            step_size=0.1,
            relative_points=[0, 1],
        )
        assert not isinstance(result, tuple)
        assert_allclose(result.values, [[[1.0, 1.0]]])
        reused = gradient_from_function_values(
            result.function_values,
            True,
            [-1.0, 1.0],
            [[0.1, 0.1]],
        )
        assert_allclose(reused, result.values)

    def test_gradient_evaluation_adapter_preserves_empty_constraint_output(self) -> None:
        """A caller-supplied evaluation adapter preserves objective values and an empty constraint
        result.
        """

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
        """Known empty response and dimension axes survive derivative reuse."""

        result = gradient_from_function_values(
            np.empty((0, 2)), False, [-0.5, 0.5], np.empty((0, 3))
        )
        self.assertEqual(result.shape, (0, 2, 3))

    def test_hessian_quadratic(self) -> None:
        """For symmetric matrix A, the quadratic x^T A x has gradient 2Ax and Hessian 2A."""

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
        assert result.gradient_values is not None
        expected_gradient = 2.0 * np.asarray([[0.5, -0.2], [2.0, 3.0]]) @ matrix
        assert_allclose(result.gradient_values[:, 0], expected_gradient, atol=1e-8)


class IntegrationTests(unittest.TestCase):
    """Check Runge--Kutta states, extra outputs, and inputs held constant per interval."""

    def test_rk4_exponential_and_auxiliary_output(self) -> None:
        """Check fourth-order Runge--Kutta states and the extra output at stored times.

        The ordinary differential equation x' = x with x(0) = 1 has the analytic solution exp(t).
        The fixed 0.01 intervals make fourth-order integration accurate to the stated tolerance.
        The supplied extra output is x + t and must use the state at each stored time.
        """

        def ode(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
            return state, np.array([state[0] + time])

        times = np.linspace(0.0, 1.0, 101)
        result = integrate_runge_kutta(ode, times, [1.0], method=RungeKuttaMethod.FOURTH_ORDER)
        assert_allclose(result.states[:, 0], np.exp(times), rtol=1e-9)
        self.assertIsNotNone(result.outputs)
        assert result.outputs is not None
        assert_allclose(result.outputs[:, 0], result.states[:, 0] + times)

    def test_external_input_is_held_during_stages(self) -> None:
        """Check that each interval uses its left endpoint's input at every internal stage.

        For x' = u and x(0) = 0, a held input changes the state by u times the interval length.
        Inputs 1 and 2 act on [0, 1] and [1, 2], giving states 0, 1, and 3. The final input
        100 has no later interval, so it does not change the final state.
        """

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
    """Check polynomial preservation, filter step response, and rejection of invalid inputs."""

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

        with self.assertRaisesRegex(ValueError, "signal_values"):
            spencer_smoothing(np.arange(1.0, 9.0))

    def test_spencer_smoothing_rejects_matrix_input(self) -> None:
        """Only one-dimensional signals are accepted."""

        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            spencer_smoothing(np.ones((3, 3)))

    def test_low_pass_filter_first_order_has_known_step_response(self) -> None:
        """The implicit trapezoidal update matches hand-derived step values."""

        filtered = low_pass_filter_first_order([0.0, 5.0, 5.0], [0.0, 0.1, 0.2], 0.2)
        assert_allclose(filtered, [0.0, 1.0, 2.6], atol=1e-12)

    def test_low_pass_filter_first_order_rejects_invalid_inputs(self) -> None:
        """Time-vector length, monotonicity, and time constant are validated."""

        with self.assertRaisesRegex(ValueError, "time_values"):
            low_pass_filter_first_order([1.0, 2.0], [0.0, 1.0, 2.0], 0.1)
        with self.assertRaisesRegex(ValueError, "increasing"):
            low_pass_filter_first_order([1.0, 2.0], [1.0, 0.0], 0.1)
        with self.assertRaisesRegex(ValueError, "filter_time_constant"):
            low_pass_filter_first_order([1.0, 2.0], [0.0, 1.0], 0.0)

    def test_derivative_filter_caps_initial_stencil_for_short_signal(self) -> None:
        """The capped two-point finite-difference evaluation set retains the exact derivative of a
        constant-slope signal.
        """

        derivative = derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 1.0)
        self.assertEqual(derivative.shape, (2,))
        assert_allclose(derivative, [1.0, 1.0], rtol=1e-12, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "samples"):
            derivative_with_low_pass_filter([1.0], [0.0], 1.0)


class SpreadsheetAndArchiveTests(unittest.TestCase):
    """Check non-executing literal parsing and scoped run directories."""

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
        """Incomplete delimiters, empty cells, and unequal row widths identify the grammar error."""

        for literal, token in (
            ("[1 2", "square brackets"),
            ("[1; 2 3]", "equal width"),
            ("{1,}", "elements"),
            ("{1;2,3}", "equal width"),
        ):
            with self.subTest(literal=literal), self.assertRaisesRegex(ValueError, token):
                parse_spreadsheet_value(literal)

    def test_spreadsheet_literal_resource_limits(self) -> None:
        """Cell parsing rejects excessive text, nesting, and element counts."""

        with self.assertRaisesRegex(ValueError, "characters"):
            parse_spreadsheet_value("12345", maximum_text_length=4)
        nested = "1"
        for _ in range(4):
            nested = "{" + nested + "}"
        with self.assertRaisesRegex(ValueError, "nesting"):
            parse_spreadsheet_value(nested, maximum_nesting_depth=3)
        with self.assertRaisesRegex(ValueError, "elements"):
            parse_spreadsheet_value("[1 2; 3 4]", maximum_elements=3)
        with self.assertRaisesRegex(ValueError, "elements"):
            parse_spreadsheet_value("{1, {2, 3}}", maximum_elements=2)

    def test_run_directory_creation_preserves_existing_collisions(self) -> None:
        """Repeated directory requests return distinct paths inside the supplied root."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = create_run_directory(root, "case")
            second = create_run_directory(root, "case")
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_run_archive_captures_logging_and_restores_console_streams(self) -> None:
        """The diary contains supplied markers and exit restores the original console streams."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            logger = logging.getLogger("sso-test-run-archive")
            self.addCleanup(logger.setLevel, logger.level)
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

    def test_run_directory_rejects_parent_traversal(self) -> None:
        """A folder name cannot escape the supplied root through a parent path component."""

        with (
            tempfile.TemporaryDirectory() as temporary,
            self.assertRaisesRegex(ValueError, "folder_name"),
        ):
            create_run_directory(Path(temporary), "../escape")

    def test_run_directory_creation_is_atomic_under_concurrency(self) -> None:
        """Concurrent callers receive distinct directories without a gap between checking and
        creating that could select the same path twice.
        """

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ThreadPoolExecutor(max_workers=8) as executor:
                paths = tuple(executor.map(lambda _: create_run_directory(root, "case"), range(8)))
            self.assertEqual(len(paths), len(set(paths)))
            for path in paths:
                self.assertTrue(path.is_dir())
                self.assertTrue(path.resolve().is_relative_to(root.resolve()))

    def test_run_archive_rejects_out_of_order_stream_cleanup(self) -> None:
        """Nested logging contexts cannot close a stream still owned by another archive."""

        with tempfile.TemporaryDirectory() as temporary:
            original_stdout = sys.stdout
            first = RunArchive("first", root=Path(temporary))
            second = RunArchive("second", root=Path(temporary))
            first.__enter__()
            try:
                second.__enter__()
                try:
                    with self.assertRaisesRegex(RuntimeError, "last-in, first-out"):
                        first.__exit__(None, None, None)
                finally:
                    second.__exit__(None, None, None)
            finally:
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
            self.assertEqual(
                [path.read_text(encoding="utf-8") for path in copied], ["left", "right"]
            )

            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "data.txt"
            sentinel.write_text("outside", encoding="utf-8")
            with (
                _directory_link(outside, search / "escape"),
                self.assertRaisesRegex(ValueError, "outside its search folder"),
            ):
                archive_files(run, ("escape/data.txt",), (search,))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "outside")

    def test_archive_files_preserves_prior_bytes_after_a_conflicting_batch(self) -> None:
        """A destination cannot be both file and directory; failure leaves prior bytes intact."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            second_search = root / "second-search"
            run = root / "run"
            search.mkdir()
            (second_search / "entry").mkdir(parents=True)
            run.mkdir()
            (search / "prior.txt").write_text("prior", encoding="utf-8")
            archive_files(run, ("prior.txt",), (search,))
            prior_tree = _archive_tree(run)
            (search / "first.txt").write_text("first", encoding="utf-8")
            (search / "entry").write_text("file", encoding="utf-8")
            (second_search / "entry" / "child.txt").write_text("child", encoding="utf-8")

            # Both source paths exist. Their destinations conflict regardless of copy order.
            # A real filesystem failure exercises atomic batch behavior without replacing copy2.
            with self.assertRaisesRegex(OSError, "entry"):
                archive_files(
                    run,
                    ("first.txt", "entry", "entry/child.txt"),
                    (search, second_search),
                )

            self.assertEqual((run / "Files" / "prior.txt").read_text(encoding="utf-8"), "prior")
            self.assertFalse((run / "Files" / "first.txt").exists())
            self.assertFalse((run / "Files" / "entry").exists())
            self.assertEqual(_archive_tree(run), prior_tree)

    @pytest.mark.slow
    def test_archive_files_recovers_a_process_interrupted_swap(self) -> None:
        """A bounded interrupted update recovers prior bytes and discards uncommitted data."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            search.mkdir()
            run.mkdir()
            (search / "prior.txt").write_text("prior", encoding="utf-8")
            archive_files(run, ("prior.txt",), (search,))
            prior_tree = _archive_tree(run)
            (search / "uncommitted.txt").write_text("new", encoding="utf-8")
            (search / "added.txt").write_text("added", encoding="utf-8")

            interrupted = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("archive_interruption_probe.py")),
                    str(run),
                    str(search),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(interrupted.returncode, 73, interrupted.stdout + interrupted.stderr)

            archive_files(run, ("added.txt",), (search,))

            self.assertEqual((run / "Files" / "prior.txt").read_text(), "prior")
            self.assertEqual((run / "Files" / "added.txt").read_text(), "added")
            self.assertFalse((run / "Files" / "uncommitted.txt").exists())
            self.assertEqual(_archive_tree(run), prior_tree | {Path("Files/added.txt"): b"added"})

    def test_archive_files_serializes_same_run_updates(self) -> None:
        """Concurrent additions retain both files rather than replacing each other's state."""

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

    def test_archive_files_rejects_existing_archive_links(self) -> None:
        """A redirected archive subtree is rejected without altering its outside target."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            search = root / "search"
            run = root / "run"
            search.mkdir()
            run.mkdir()
            (search / "prior.txt").write_text("prior", encoding="utf-8")
            archive_files(run, ("prior.txt",), (search,))
            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "sentinel.txt"
            sentinel.write_text("outside", encoding="utf-8")
            with (
                _directory_link(outside, run / "Files" / "linked"),
                self.assertRaisesRegex(ValueError, "link or reparse point"),
            ):
                archive_files(run, (), (search,))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "outside")

    @pytest.mark.slow
    def test_archive_files_preserves_concurrent_process_additions(self) -> None:
        """Concurrent public archive additions retain both distinct returned values."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            run.mkdir()
            for name in ("first", "second"):
                (root / name).write_text(name, encoding="utf-8")
            script = (
                "import sys\n"
                "from pathlib import Path\n"
                "from designopt.core.io import archive_files\n"
                "archive_files(Path(sys.argv[1]), (sys.argv[2],), (Path(sys.argv[3]),))\n"
            )
            processes = []
            try:
                for name in ("first", "second"):
                    processes.append(
                        subprocess.Popen(
                            [sys.executable, "-c", script, str(run), name, str(root)],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                    )
                for process in processes:
                    _, error = process.communicate(timeout=30)
                    self.assertEqual(process.returncode, 0, error)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                    process.communicate(timeout=10)
            self.assertEqual((run / "Files" / "first").read_text(), "first")
            self.assertEqual((run / "Files" / "second").read_text(), "second")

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
            if os.name == "nt":
                os.link(outside, run / ".Files.lock")
            else:
                os.symlink(outside, run / ".Files.lock")
            with self.assertRaisesRegex(ValueError, "owned regular file"):
                archive_files(run, (), (search,))
            self.assertEqual(outside.read_bytes(), b"x")

    def test_timestamp_uses_portable_result_folder_grammar(self) -> None:
        """Timestamp output remains suitable for the documented result-folder naming format."""

        self.assertRegex(get_date_time(), r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")

    def test_integer_digit_counts_include_zero_and_negative_values(self) -> None:
        """Digit counts exclude the sign and retain one digit for zero."""

        assert_allclose(get_number_digits_integer([0, 9, 10, -10]), [1, 1, 2, 2])

    def test_console_logger_formats_supplied_values(self) -> None:
        """The logger writes the caller's formatted message to its supplied stream."""

        stream = StringIO()
        logger = ConsoleLogging("info", [stream])
        logger.info("observation_alpha value=%d", 4)
        self.assertIn("observation_alpha", stream.getvalue())
        self.assertRegex(stream.getvalue(), r"\b4\b")

    def test_warning_logger_appends_identifier_and_format_routes(self) -> None:
        """Warning identifier and ordinary format routes append the requested messages."""

        diagnostic_stream = StringIO()
        diagnostic_logger = ConsoleLogging("warn", [diagnostic_stream])
        diagnostic_logger.warn("ConsoleLoggingTest:Warning", "warning_observation value=%d", 4)
        first_output = diagnostic_stream.getvalue()
        self.assertIn("warning_observation", first_output)
        self.assertRegex(first_output, r"\b4\b")
        diagnostic_logger.warn("time: %s", "runtime_marker")
        self.assertTrue(diagnostic_stream.getvalue().startswith(first_output))
        self.assertIn("runtime_marker", diagnostic_stream.getvalue())

    def test_error_logger_preserves_the_owned_identifier(self) -> None:
        """An error logs the supplied message and carries its caller-owned identifier."""

        diagnostic_stream = StringIO()
        diagnostic_logger = ConsoleLogging("warn", [diagnostic_stream])
        with self.assertRaises(ConsoleLoggingError) as raised:
            diagnostic_logger.error("ConsoleLoggingTest:Error", "failure_observation value=%d", 9)
        self.assertEqual(raised.exception.diagnostic_identifier, "ConsoleLoggingTest:Error")
        self.assertIn("failure_observation", str(raised.exception))
        self.assertIn("failure_observation", diagnostic_stream.getvalue())
        self.assertRegex(diagnostic_stream.getvalue(), r"\b9\b")

    def test_diary_facade_creates_an_archive_without_capturing_streams(self) -> None:
        """Disabling diary capture still creates the requested run and stores returned values."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "payload.txt").write_bytes(b"controlled payload")
            original_stdout, original_stderr = sys.stdout, sys.stderr
            with save_diary_files(
                "case", ("payload.txt",), root=root, start_diary=False
            ) as archive:
                assert archive.path is not None
                self.assertTrue(archive.path.is_dir())
                self.assertTrue(archive.path.resolve().is_relative_to(root.resolve()))
                self.assertEqual(
                    (archive.path / "Files" / "payload.txt").read_bytes(), b"controlled payload"
                )
                self.assertIs(sys.stdout, original_stdout)
                self.assertIs(sys.stderr, original_stderr)


if __name__ == "__main__":
    unittest.main()
