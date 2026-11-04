# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check run directories, run archives, archived file copies, and console logging.

An archive update copies a batch of files into the run folder ``Files`` as one unit. A handled
failure restores the prior bytes, and a link out of the search or run tree is rejected.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core import InputLimits
from designoptpy.core.io import (
    ConsoleLogging,
    ConsoleLoggingError,
    RunArchive,
    archive_files,
    create_run_directory,
    get_date_time,
    get_number_digits_integer,
    save_diary_files,
)


@contextmanager
def _directory_link(target: Path, link: Path) -> Iterator[None]:
    """Create a directory redirection and remove only that link on exit.

    Parameters
    ----------
    target : Path
        Directory path to reference; it may be absent for a dangling-link case.
    link : Path
        Unused temporary path at which to create the directory link.

    Yields
    ------
    None
        Control to the caller while the link exists; cleanup removes the link without touching its
        target.

    Notes
    -----
    Windows uses a junction without symbolic-link privilege. POSIX uses a directory symbolic link.
    Creation failures fail the test.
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
    """Capture relative paths and exact file bytes below a directory.

    Parameters
    ----------
    root : Path
        Existing controlled archive tree to inspect.

    Returns
    -------
    dict[Path, bytes | None]
        Mapping from relative paths to file bytes, or None for directories.

    Notes
    -----
    Including directory entries detects partial updates as well as altered file content. The fixture
    tree must contain readable ordinary entries.
    """
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _search_and_run(tmp_path: Path) -> tuple[Path, Path]:
    """Create separate empty search and run directories.

    Parameters
    ----------
    tmp_path : Path
        Unused pytest-owned temporary directory for both child folders.

    Returns
    -------
    tuple[Path, Path]
        Pair of paths to the new search and run directories.

    Notes
    -----
    Separate roots make source containment and destination transaction behavior observable.
    """
    search = tmp_path / "search"
    run = tmp_path / "run"
    search.mkdir()
    run.mkdir()
    return search, run


def test_run_directory_creation_preserves_existing_collisions(tmp_path: Path) -> None:
    """Check run directory creation preserves existing collisions.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Repeating the same requested name must allocate another path rather than reuse or replace the
    first run.

    Regression: Run-directory name collisions must preserve both distinct directories.
    """
    first = create_run_directory(tmp_path, "case")
    second = create_run_directory(tmp_path, "case")
    assert first != second
    assert first.is_dir()
    assert second.is_dir()


def test_direct_results_folder_records_console_and_cleans_failed_entry(tmp_path: Path) -> None:
    """Check explicit result destinations and failed-entry cleanup.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned directory for the run folders and console log.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Regression: An explicit destination must receive the named run hierarchy directly.
    A rejected archive-input path must remove its new run without removing a completed run.
    """
    results_folder = tmp_path / "studies"
    with RunArchive("lesson", results_folder=results_folder) as archive:
        assert archive.path is not None
        path = archive.path
        assert path.parent == results_folder / "lesson"
        print("direct destination marker")
    assert "direct destination marker" in (path / "Console Output.txt").read_text(encoding="utf-8")
    failed = RunArchive(
        "lesson",
        results_folder=results_folder,
        root=tmp_path,
        archive_files=("../outside-input.txt",),
    )
    with pytest.raises(ValueError):
        failed.__enter__()
    assert failed.path is None
    assert list((results_folder / "lesson").iterdir()) == [path]
    assert not (results_folder / "RESULTS").exists()


def test_run_directory_creation_is_atomic_under_concurrency(tmp_path: Path) -> None:
    """Check run directory creation is atomic under concurrency.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Eight requests race for one name. Atomic directory creation must preserve every run inside the
    requested parent.

    Regression: Concurrent run-directory creation must allocate unique contained directories.
    """
    with ThreadPoolExecutor(max_workers=8) as executor:
        paths = tuple(executor.map(lambda _: create_run_directory(tmp_path, "case"), range(8)))
    assert len(paths) == len(set(paths))
    for path in paths:
        assert path.is_dir()
        assert path.resolve().is_relative_to(tmp_path.resolve())


def test_run_directory_rejects_parent_traversal(tmp_path: Path) -> None:
    """Check run directory rejects parent traversal.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The name ../escape resolves outside the allowed parent and must fail validation.

    Regression: Run-directory names must not escape their parent through traversal.
    """
    with pytest.raises(ValueError, match="folder_name"):
        create_run_directory(tmp_path, "../escape")


@pytest.mark.parametrize("target_exists", [True, False], ids=["existing-target", "missing-target"])
def test_run_archive_entry_rejects_a_redirected_results_folder(
    tmp_path: Path, target_exists: bool
) -> None:
    """Check run archive entry rejects a redirected results folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    target_exists : bool
        Whether the outside link target exists or is deliberately dangling.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A link from root/RESULTS to a folder outside the root must not receive a run directory.

    A link whose target is missing, a dangling link, raises the same ``ValueError``.

    Regression: Redirected RESULTS folders must fail even when their link target is missing.
    """
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    if target_exists:
        outside.mkdir()
    with _directory_link(outside, root / "RESULTS"):
        with (
            pytest.raises(ValueError, match="RESULTS"),
            RunArchive("case", root=root, start_logging=False),
        ):
            pass
        if target_exists:
            assert list(outside.iterdir()) == []
        else:
            assert not outside.exists()


def test_run_archive_captures_logging_and_restores_console_streams(tmp_path: Path) -> None:
    """Check run archive captures logging and restores console streams.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The archive owns temporary stream redirection and one logger handler. Exiting the context must
    retain all markers in the diary and release the redirection.

    Regression: Archive capture must save both streams and restore their identity.
    """
    logger = logging.Logger("run-archive-capture", level=logging.INFO)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with RunArchive("logged", root=tmp_path, logger=logger) as archive:
        logger.info("recorded")
        print("standard output marker")
        print("standard error marker", file=sys.stderr)
        path = archive.path
    assert sys.stdout is original_stdout
    assert sys.stderr is original_stderr
    assert path is not None
    diary = (path / "Console Output.txt").read_text(encoding="utf-8")
    assert "recorded" in diary
    assert "standard output marker" in diary
    assert "standard error marker" in diary


def test_run_archive_rejects_out_of_order_stream_cleanup(tmp_path: Path) -> None:
    """Check run archive rejects out of order stream cleanup.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Stream restoration follows a last-in, first-out stack; finally blocks close both contexts even
    when the ownership check fails.

    Regression: Nested archive streams must reject cleanup in the wrong order.
    """
    original_stdout = sys.stdout
    first = RunArchive("first", root=tmp_path)
    second = RunArchive("second", root=tmp_path)
    first.__enter__()
    try:
        second.__enter__()
        try:
            with pytest.raises(RuntimeError, match="last-in, first-out"):
                first.__exit__(None, None, None)
        finally:
            second.__exit__(None, None, None)
    finally:
        first.__exit__(None, None, None)
    assert sys.stdout is original_stdout


def test_run_archive_records_resource_evidence_and_cleans_failed_entry(tmp_path: Path) -> None:
    """Check run archive records resource evidence and cleans failed entry.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The policy records 321 allowed rows and 123 estimated samples. A negative estimate is invalid
    and must leave no run directory.

    Regression: Archives must retain resource evidence and remove a failed entry.
    """
    limits = InputLimits(maximum_rows=321)
    with RunArchive(
        "evidence",
        root=tmp_path,
        start_logging=False,
        input_limits=limits,
        work_estimates={"projection_samples": 123},
    ) as archive:
        assert archive.path is not None
        payload = json.loads((archive.path / "Resource Policy.json").read_text(encoding="utf-8"))
    assert payload["policy"]["maximum_rows"] == 321
    assert payload["work_estimates"]["projection_samples"] == 123
    with pytest.raises(ValueError, match="finite nonnegative"):
        RunArchive(
            "invalid",
            root=tmp_path,
            start_logging=False,
            input_limits=limits,
            work_estimates={"bad": -1},
        ).__enter__()
    assert not (tmp_path / "RESULTS" / "invalid").exists()


def test_run_archive_reentry_is_rejected_and_logging_ownership_is_released(tmp_path: Path) -> None:
    """Check run archive reentry is rejected and logging ownership is released.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The active path cannot change. Records after exit stay outside the diary, and a later entry
    receives a new path.

    Regression: Active archive reentry must fail, and completed logging ownership must permit reuse.
    """
    logger = logging.Logger("owned-archive", level=logging.INFO)
    archive = RunArchive("case", root=tmp_path, logger=logger, capture_console=False)
    with archive:
        path = archive.path
        with pytest.raises(RuntimeError, match="active"):
            archive.__enter__()
        assert archive.path == path
        logger.info("during marker")
    logger.info("outside marker")
    assert path is not None
    output = (path / "Console Output.txt").read_text(encoding="utf-8")
    assert "during marker" in output
    assert "outside marker" not in output
    with archive:
        logger.info("second marker")
        second = archive.path
    assert second is not None and second != path
    assert "second marker" in (second / "Console Output.txt").read_text(encoding="utf-8")


def test_run_archive_cleanup_failure_releases_file_and_allows_reuse(tmp_path: Path) -> None:
    """Check run archive cleanup failure releases file and allows reuse.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    On Windows an open diary handle prevents deletion. Deleting the first diary and reading the next
    one verifies cleanup and reuse.

    Regression: Handler-detach failure must release the diary file and permit a later archive entry.
    """

    class FailingDetachLogger(logging.Logger):
        """Remove the handler, then raise one controlled cleanup failure."""

        fail_detach = True

        def removeHandler(self, handler: logging.Handler) -> None:  # noqa: N802
            """Detach a logger handler, then raise once to simulate cleanup failure.

            Parameters
            ----------
            handler : logging.Handler
                Logging handler owned by the active RunArchive context.

            Returns
            -------
            None
                No value. Raises RuntimeError on the first removal only, after detaching the
                handler.

            Notes
            -----
            Detachment must release ownership even when later cleanup reports failure.
            """
            super().removeHandler(handler)
            if self.fail_detach:
                self.fail_detach = False
                raise RuntimeError("detach failure")

    logger = FailingDetachLogger("failure", level=logging.INFO)
    archive = RunArchive("case", root=tmp_path, logger=logger, capture_console=False)
    with pytest.raises(RuntimeError, match="detach"), archive:
        path = archive.path
        logger.info("first marker")
    assert path is not None
    # On Windows, deletion fails if the file stream remains open.
    (path / "Console Output.txt").unlink()
    with archive:
        logger.info("recovered marker")
        recovered_path = archive.path
    assert recovered_path is not None
    assert "recovered marker" in (recovered_path / "Console Output.txt").read_text(encoding="utf-8")


def test_diary_facade_creates_an_archive_without_capturing_streams(tmp_path: Path) -> None:
    """Check diary facade creates an archive without capturing streams.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A run folder and copied payload remain available without process-wide stream replacement.

    Regression: Disabled diary capture must still archive files without stream changes.
    """
    (tmp_path / "payload.txt").write_bytes(b"controlled payload")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with save_diary_files("case", ("payload.txt",), root=tmp_path, start_diary=False) as archive:
        assert archive.path is not None
        assert archive.path.is_dir()
        assert archive.path.resolve().is_relative_to(tmp_path.resolve())
        assert (archive.path / "Files" / "payload.txt").read_bytes() == b"controlled payload"
        assert sys.stdout is original_stdout
        assert sys.stderr is original_stderr


def test_archive_files_preserves_paths_and_rejects_link_escape(tmp_path: Path) -> None:
    """Check archive files preserves paths and rejects link escape.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Equal basenames in different subfolders remain distinct. The outside sentinel must retain its
    bytes when link traversal is rejected.

    Regression: Archiving must preserve relative paths and reject escaping source links.
    """
    search, run = _search_and_run(tmp_path)
    (search / "left").mkdir()
    (search / "right").mkdir()
    (search / "left" / "data.txt").write_text("left", encoding="utf-8")
    (search / "right" / "data.txt").write_text("right", encoding="utf-8")
    copied = archive_files(run, ("left/data.txt", "right/data.txt"), (search,))
    assert tuple(path.relative_to(run / "Files") for path in copied) == (
        Path("left/data.txt"),
        Path("right/data.txt"),
    )
    assert [path.read_text(encoding="utf-8") for path in copied] == ["left", "right"]

    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "data.txt"
    sentinel.write_text("outside", encoding="utf-8")
    with (
        _directory_link(outside, search / "escape"),
        pytest.raises(ValueError, match="outside its search folder"),
    ):
        archive_files(run, ("escape/data.txt",), (search,))
    assert sentinel.read_text(encoding="utf-8") == "outside"


def test_archive_files_preserves_prior_bytes_after_a_conflicting_batch(tmp_path: Path) -> None:
    """Check archive files preserves prior bytes after a conflicting batch.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The destination "entry" cannot be both a file and a directory, in any copy order.

    Regression: Conflicting archive destinations must roll back the whole batch.
    """
    search, run = _search_and_run(tmp_path)
    second_search = tmp_path / "second-search"
    (second_search / "entry").mkdir(parents=True)
    (search / "prior.txt").write_text("prior", encoding="utf-8")
    archive_files(run, ("prior.txt",), (search,))
    prior_tree = _archive_tree(run)
    (search / "first.txt").write_text("first", encoding="utf-8")
    (search / "entry").write_text("file", encoding="utf-8")
    (second_search / "entry" / "child.txt").write_text("child", encoding="utf-8")

    with pytest.raises(OSError, match="entry"):
        archive_files(run, ("first.txt", "entry", "entry/child.txt"), (search, second_search))

    assert (run / "Files" / "prior.txt").read_text(encoding="utf-8") == "prior"
    assert not (run / "Files" / "first.txt").exists()
    assert not (run / "Files" / "entry").exists()
    assert _archive_tree(run) == prior_tree


@pytest.mark.slow
def test_archive_files_recovers_a_process_interrupted_swap(tmp_path: Path) -> None:
    """Check archive files recovers a process interrupted swap.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The probe process exits with code 73 after the destination move and before cleanup.

    Regression: The next archive update must recover a process-interrupted destination swap.
    """
    search, run = _search_and_run(tmp_path)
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
    assert interrupted.returncode == 73, interrupted.stdout + interrupted.stderr

    archive_files(run, ("added.txt",), (search,))

    assert (run / "Files" / "prior.txt").read_text() == "prior"
    assert (run / "Files" / "added.txt").read_text() == "added"
    assert not (run / "Files" / "uncommitted.txt").exists()
    assert _archive_tree(run) == prior_tree | {Path("Files/added.txt"): b"added"}


def test_archive_files_serializes_same_run_updates(tmp_path: Path) -> None:
    """Check archive files serializes same run updates.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A barrier starts both updates together. Serialization must preserve the additions from both
    threads.

    Regression: Concurrent updates within one process must not lose either archived file.
    """
    search, run = _search_and_run(tmp_path)
    (search / "first.txt").write_text("first", encoding="utf-8")
    (search / "second.txt").write_text("second", encoding="utf-8")
    start = Barrier(2)

    def archive(name: str) -> tuple[Path, ...]:
        """Wait for a competing update, then archive the named source file.

        Parameters
        ----------
        name : str
            Relative filename in the captured search directory, either first.txt or second.txt.

        Returns
        -------
        tuple[Path, ...]
            Tuple of committed destination paths returned by archive_files.

        Notes
        -----
        The two-thread barrier makes overlapping updates exercise serialization for one run
        directory.
        """
        start.wait(5)
        return archive_files(run, (name,), (search,))

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = tuple(executor.submit(archive, name) for name in ("first.txt", "second.txt"))
        for future in futures:
            future.result()
    assert (run / "Files" / "first.txt").read_text() == "first"
    assert (run / "Files" / "second.txt").read_text() == "second"


@pytest.mark.slow
def test_archive_files_preserves_concurrent_process_additions(tmp_path: Path) -> None:
    """Check archive files preserves concurrent process additions.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two isolated interpreters update the same run folder. Both must exit successfully and leave
    their distinct files.

    Regression: Concurrent processes must not overwrite one another's archive additions.
    """
    run = tmp_path / "run"
    run.mkdir()
    for name in ("first", "second"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from designoptpy.core.io import archive_files\n"
        "archive_files(Path(sys.argv[1]), (sys.argv[2],), (Path(sys.argv[3]),))\n"
    )
    processes = []
    try:
        for name in ("first", "second"):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", script, str(run), name, str(tmp_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for process in processes:
            _, error = process.communicate(timeout=30)
            assert process.returncode == 0, error
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)
    assert (run / "Files" / "first").read_text() == "first"
    assert (run / "Files" / "second").read_text() == "second"


def test_archive_files_rejects_existing_archive_links(tmp_path: Path) -> None:
    """Check archive files rejects existing archive links.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Rejecting the linked subtree must leave the outside sentinel unchanged.

    Regression: Existing links inside an archive must fail before further updates.
    """
    search, run = _search_and_run(tmp_path)
    (search / "prior.txt").write_text("prior", encoding="utf-8")
    archive_files(run, ("prior.txt",), (search,))
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("outside", encoding="utf-8")
    with (
        _directory_link(outside, run / "Files" / "linked"),
        pytest.raises(ValueError, match="link or reparse point"),
    ):
        archive_files(run, (), (search,))
    assert sentinel.read_text(encoding="utf-8") == "outside"


def test_archive_files_rejects_a_linked_lock_file(tmp_path: Path) -> None:
    """Check archive files rejects a linked lock file.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A hard link on Windows or symbolic link on POSIX points at an outside file, whose bytes must
    remain unchanged.

    Regression: A linked archive lock file must not be treated as an owned regular lock.
    """
    search, run = _search_and_run(tmp_path)
    outside = tmp_path / "outside.lock"
    outside.write_bytes(b"x")
    if os.name == "nt":
        os.link(outside, run / ".Files.lock")
    else:
        os.symlink(outside, run / ".Files.lock")
    with pytest.raises(ValueError, match="owned regular file"):
        archive_files(run, (), (search,))
    assert outside.read_bytes() == b"x"


def test_timestamp_uses_portable_result_folder_grammar() -> None:
    """Check timestamp uses portable result folder grammar.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fixed-width year, month, day, hour, minute, and second fields use only digits, hyphens, and one
    underscore.

    Regression: Timestamp names must retain the portable result-folder grammar.
    """
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", get_date_time())


def test_digit_counts_preserve_decimal_boundaries_and_integer_minima() -> None:
    """Check digit counts preserve decimal boundaries and integer minima.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Counts exclude the sign; -2**63 has 19 digits and 2**64 - 1 has 20 digits.

    Regression: Digit counts must preserve decimal boundaries and integer minima.
    """
    values = np.array(
        [[0, 9, -10], [999999999999999, 999999999999999999, -(2**63)]], dtype=np.int64
    )
    assert_array_equal(get_number_digits_integer(values), [[1, 1, 2], [15, 18, 19]])
    assert_array_equal(get_number_digits_integer(np.array([2**64 - 1], dtype=np.uint64)), [20])


def test_digit_counts_truncate_fractions_and_preserve_unavailable_placeholders() -> None:
    """Check digit counts truncate fractions and preserve unavailable placeholders.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fractional magnitudes below ten use one digit; -10.5 truncates to -10 and uses two. Nonfinite
    values retain the documented one-digit placeholder.

    Regression: Digit counting must truncate fractions and retain unavailable-value placeholders.
    """
    values = [0.1, -0.01, 9.9, -10.5, np.nan, np.inf, -np.inf]
    assert_array_equal(get_number_digits_integer(values), [1, 1, 1, 2, 1, 1, 1])


def test_console_logger_formats_supplied_values() -> None:
    """Check console logger formats supplied values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The decimal placeholder must become value=4 while the original observation marker remains
    visible.

    Regression: Console logging must apply supplied format arguments.
    """
    stream = StringIO()
    logger = ConsoleLogging("info", [stream])
    logger.info("observation_alpha value=%d", 4)
    assert "observation_alpha" in stream.getvalue()
    assert "value=4" in stream.getvalue()


def test_warning_logger_appends_identifier_and_format_routes() -> None:
    """Check warning logger appends identifier and format routes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both an identifier-bearing warning and a time format append usable text to the same stream.

    Regression: Warnings must append and distinguish identifiers from format strings.
    """
    stream = StringIO()
    logger = ConsoleLogging("warn", [stream])
    logger.warn("ConsoleLoggingTest:Warning", "warning_observation value=%d", 4)
    first_output = stream.getvalue()
    assert "warning_observation" in first_output
    assert "value=4" in first_output
    logger.warn("time: %s", "runtime_marker")
    assert stream.getvalue().startswith(first_output)
    assert "runtime_marker" in stream.getvalue()


def test_error_logger_preserves_the_owned_identifier() -> None:
    """Check error logger preserves the owned identifier.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The raised ConsoleLoggingError and stream output must both contain the failure marker; the
    exception also retains the identifier in its ``diagnostic_identifier`` attribute.

    Regression: Logged errors must retain their owned identifier and formatted message.
    """
    stream = StringIO()
    logger = ConsoleLogging("warn", [stream])
    with pytest.raises(ConsoleLoggingError) as raised:
        logger.error("ConsoleLoggingTest:Error", "failure_observation value=%d", 9)
    assert raised.value.diagnostic_identifier == "ConsoleLoggingTest:Error"
    assert "failure_observation" in str(raised.value)
    assert "failure_observation" in stream.getvalue()
    assert "value=9" in stream.getvalue()
