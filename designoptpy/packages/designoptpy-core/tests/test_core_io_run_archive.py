# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check run directories, run archives, archived file copies, and console logging."""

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
    """Create a directory link (a junction on Windows) and remove only the link on exit."""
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
    """Snapshot the tree below ``root``; directory entries make a partial update visible."""
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _search_and_run(tmp_path: Path) -> tuple[Path, Path]:
    """Create separate empty search and run directories below ``tmp_path``."""
    search = tmp_path / "search"
    run = tmp_path / "run"
    search.mkdir()
    run.mkdir()
    return search, run


def test_run_directory_creation_preserves_existing_collisions(tmp_path: Path) -> None:
    """A repeated run name gets a new directory and keeps the first one."""
    first = create_run_directory(tmp_path, "case")
    second = create_run_directory(tmp_path, "case")
    assert first != second
    assert first.is_dir()
    assert second.is_dir()


def test_direct_results_folder_records_console_and_cleans_failed_entry(tmp_path: Path) -> None:
    """An explicit results folder holds the run; a rejected entry removes only its new run."""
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
    """Concurrent requests for one run name get distinct directories inside the parent."""
    with ThreadPoolExecutor(max_workers=8) as executor:
        paths = tuple(executor.map(lambda _: create_run_directory(tmp_path, "case"), range(8)))
    assert len(paths) == len(set(paths))
    for path in paths:
        assert path.is_dir()
        assert path.resolve().is_relative_to(tmp_path.resolve())


def test_run_directory_rejects_parent_traversal(tmp_path: Path) -> None:
    """A run name with ``..`` cannot escape its parent folder."""
    with pytest.raises(ValueError, match="folder_name"):
        create_run_directory(tmp_path, "../escape")


@pytest.mark.parametrize("target_exists", [True, False], ids=["existing-target", "missing-target"])
def test_run_archive_entry_rejects_a_redirected_results_folder(
    tmp_path: Path, target_exists: bool
) -> None:
    """A linked RESULTS folder is rejected, also when its link target is missing."""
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
    """The diary records logs and both console streams, and exit restores the streams."""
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
    """Nested archives that exit out of last-in, first-out order raise on stream cleanup."""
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
    """The archive records the resource policy; an invalid estimate leaves no run folder."""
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
    """Reentry of an active archive fails, and a later entry logs to a new run folder."""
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
    """A handler-detach failure still releases the diary file and permits a later entry."""

    class FailingDetachLogger(logging.Logger):
        """Remove the handler, then raise one controlled cleanup failure."""

        fail_detach = True

        def removeHandler(self, handler: logging.Handler) -> None:  # noqa: N802
            """Detach the handler, then raise once to simulate a cleanup failure."""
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
    """``save_diary_files`` without a diary archives files and keeps the console streams."""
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
    """Archived files keep relative paths; a source link out of the search folder fails."""
    search, run = _search_and_run(tmp_path)
    (search / "left").mkdir()
    (search / "right").mkdir()
    # Equal file names in two subfolders must stay distinct in the archive.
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
    """A batch with conflicting destinations rolls back and keeps the prior archive bytes."""
    search, run = _search_and_run(tmp_path)
    second_search = tmp_path / "second-search"
    (second_search / "entry").mkdir(parents=True)
    (search / "prior.txt").write_text("prior", encoding="utf-8")
    archive_files(run, ("prior.txt",), (search,))
    prior_tree = _archive_tree(run)
    (search / "first.txt").write_text("first", encoding="utf-8")
    (search / "entry").write_text("file", encoding="utf-8")
    (second_search / "entry" / "child.txt").write_text("child", encoding="utf-8")

    # The destination "entry" cannot be both a file and a directory, in any copy order.
    with pytest.raises(OSError, match="entry"):
        archive_files(run, ("first.txt", "entry", "entry/child.txt"), (search, second_search))

    assert (run / "Files" / "prior.txt").read_text(encoding="utf-8") == "prior"
    assert not (run / "Files" / "first.txt").exists()
    assert not (run / "Files" / "entry").exists()
    assert _archive_tree(run) == prior_tree


@pytest.mark.slow
def test_archive_files_recovers_a_process_interrupted_swap(tmp_path: Path) -> None:
    """The next archive update recovers a swap that a process exit interrupted."""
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
    # The probe exits with code 73 after the destination move and before cleanup.
    assert interrupted.returncode == 73, interrupted.stdout + interrupted.stderr

    archive_files(run, ("added.txt",), (search,))

    assert (run / "Files" / "prior.txt").read_text() == "prior"
    assert (run / "Files" / "added.txt").read_text() == "added"
    assert not (run / "Files" / "uncommitted.txt").exists()
    assert _archive_tree(run) == prior_tree | {Path("Files/added.txt"): b"added"}


def test_archive_files_serializes_same_run_updates(tmp_path: Path) -> None:
    """Concurrent thread updates of one run folder keep the files from both threads."""
    search, run = _search_and_run(tmp_path)
    (search / "first.txt").write_text("first", encoding="utf-8")
    (search / "second.txt").write_text("second", encoding="utf-8")
    start = Barrier(2)

    def archive(name: str) -> tuple[Path, ...]:
        """Wait for the competing thread, then archive the named file."""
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
    """Concurrent process updates of one run folder keep the files from both processes."""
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
    """A link inside an existing archive fails the update and leaves its target unchanged."""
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
    """A linked archive lock file is rejected, and its target bytes stay unchanged."""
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
    """The timestamp uses fixed-width digit fields with hyphens and one underscore."""
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", get_date_time())


def test_digit_counts_preserve_decimal_boundaries_and_integer_minima() -> None:
    """Digit counts are exact at decimal boundaries and at the integer extremes."""
    # Counts exclude the sign: -2**63 has 19 digits, and 2**64 - 1 has 20 digits.
    values = np.array(
        [[0, 9, -10], [999999999999999, 999999999999999999, -(2**63)]], dtype=np.int64
    )
    assert_array_equal(get_number_digits_integer(values), [[1, 1, 2], [15, 18, 19]])
    assert_array_equal(get_number_digits_integer(np.array([2**64 - 1], dtype=np.uint64)), [20])


def test_digit_counts_truncate_fractions_and_preserve_unavailable_placeholders() -> None:
    """Digit counts truncate fractions and give nonfinite values one placeholder digit."""
    # -10.5 truncates to -10, so it has two digits.
    values = [0.1, -0.01, 9.9, -10.5, np.nan, np.inf, -np.inf]
    assert_array_equal(get_number_digits_integer(values), [1, 1, 1, 2, 1, 1, 1])


def test_console_logger_formats_supplied_values() -> None:
    """Console logging applies the supplied format arguments."""
    stream = StringIO()
    logger = ConsoleLogging("info", [stream])
    logger.info("observation_alpha value=%d", 4)
    assert "observation_alpha" in stream.getvalue()
    assert "value=4" in stream.getvalue()


def test_warning_logger_appends_formatted_messages() -> None:
    """Successive warnings append to one stream, each formatted with its own arguments."""
    stream = StringIO()
    logger = ConsoleLogging("warn", [stream])
    logger.warn("warning_observation value=%d", 4)
    first_output = stream.getvalue()
    assert "warning_observation" in first_output
    assert "value=4" in first_output
    # A colon in the message, as in a time format, is ordinary format text.
    logger.warn("time: %s", "runtime_marker")
    assert stream.getvalue().startswith(first_output)
    assert "runtime_marker" in stream.getvalue()


def test_error_logger_raises_and_records_the_formatted_message() -> None:
    """A logged error is written and raised with the same formatted message."""
    stream = StringIO()
    logger = ConsoleLogging("warn", [stream])
    with pytest.raises(ConsoleLoggingError) as raised:
        logger.error("failure_observation value=%d", 9)
    assert str(raised.value) == "failure_observation value=9"
    assert "failure_observation" in stream.getvalue()
    assert "value=9" in stream.getvalue()
