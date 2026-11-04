# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check staged output files: commit on success, restoration after failure, and cleanup.

The context writes new bytes to temporary files and replaces the destinations only after a
normal exit. Controlled replacement and rendering failures show that previous destination
contents survive handled failures.
"""

from pathlib import Path

import pytest

from designoptpy.core.io import staged_output_files


def test_success_commits_existing_and_new_output_bytes(tmp_path: Path) -> None:
    """Check success commits existing and new output bytes.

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
    Normal context exit publishes all completed temporary output files.

    Regression: Staged outputs must publish completed bytes only after successful context exit.
    """
    previous = tmp_path / "previous.txt"
    added = tmp_path / "added.txt"
    previous.write_bytes(b"old")
    with staged_output_files((previous, added)) as staged:
        staged[0].write_bytes(b"new first")
        staged[1].write_bytes(b"new second")
        assert previous.read_bytes() == b"old"
        assert not added.exists()
    assert previous.read_bytes() == b"new first"
    assert added.read_bytes() == b"new second"
    assert set(tmp_path.iterdir()) == {previous, added}


def test_render_failure_preserves_previous_outputs(tmp_path: Path) -> None:
    """Check render failure preserves previous outputs.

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
    An exception while writing temporary output bytes never commits partial data.

    Regression: Rendering failures must preserve prior files and avoid partial new outputs.
    """
    previous = tmp_path / "previous.txt"
    added = tmp_path / "added.txt"
    previous.write_bytes(b"old")
    with (
        pytest.raises(RuntimeError, match="fixture_render_failure"),
        staged_output_files((previous, added)) as staged,
    ):
        staged[0].write_bytes(b"incomplete")
        raise RuntimeError("fixture_render_failure")
    assert previous.read_bytes() == b"old"
    assert not added.exists()
    assert set(tmp_path.iterdir()) == {previous}


@pytest.mark.parametrize("first_exists", [False, True])
def test_commit_failure_restores_prior_file_set(tmp_path: Path, first_exists: bool) -> None:
    """Check commit failure restores prior file set.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    first_exists : bool
        Whether rollback must restore an existing first file or remove a newly created file.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A later replacement failure undoes both new and overwritten outputs.

    Regression: Late commit failure must restore overwritten and new destinations.
    """
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    second.write_bytes(b"old second")
    if first_exists:
        first.write_bytes(b"old first")

    def reject_second(source: Path, destination: Path) -> None:
        """Replace the first destination and fail on the second one.

        Parameters
        ----------
        source : Path
            Completed staging file supplied by the transaction.
        destination : Path
            Requested final output path.

        Returns
        -------
        None
            No value. Moves source to destination, or raises OSError for the captured second path.

        Notes
        -----
        A later commit failure tests rollback after an earlier output was already replaced.
        """
        if destination == second:
            raise OSError("fixture_commit_failure")
        source.replace(destination)

    with (
        pytest.raises(OSError, match="fixture_commit_failure"),
        staged_output_files((first, second), replace_output=reject_second) as staged,
    ):
        staged[0].write_bytes(b"new first")
        staged[1].write_bytes(b"new second")
    assert second.read_bytes() == b"old second"
    if first_exists:
        assert first.read_bytes() == b"old first"
    else:
        assert not first.exists()
    expected_paths = {first, second} if first_exists else {second}
    assert set(tmp_path.iterdir()) == expected_paths


def test_directory_destination_preserves_existing_file(tmp_path: Path) -> None:
    """Check directory destination preserves existing file.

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
    An invalid counterpart destination cannot overwrite a completed file.

    Regression: An invalid directory destination must fail before overwriting a valid file.
    """
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_bytes(b"old first")
    second.mkdir()
    with pytest.raises(ValueError, match="destinations"), staged_output_files((first, second)):
        pytest.fail("invalid destinations must be rejected before staging")
    assert first.read_bytes() == b"old first"
    assert second.is_dir()


def test_overlapping_destinations_are_rejected(tmp_path: Path) -> None:
    """Check overlapping destinations are rejected.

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
    A file cannot have two ambiguous temporary replacements in one transaction.

    Regression: Equivalent destination paths must be rejected as an ambiguous transaction.
    """
    destination = tmp_path / "output.txt"
    destination.write_bytes(b"old")
    with (
        pytest.raises(ValueError, match="destinations"),
        staged_output_files((destination, tmp_path / "." / "output.txt")),
    ):
        pytest.fail("overlapping destinations must be rejected before staging")
    assert destination.read_bytes() == b"old"


def test_recovery_failure_retains_prior_bytes_and_original_error(tmp_path: Path) -> None:
    """Check recovery failure retains prior bytes and original error.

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
    A blocked restoration preserves a recovery copy and all failure evidence.

    Regression: Failed restoration must retain recoverable bytes and the original commit failure.
    """
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_bytes(b"old first")
    second.write_bytes(b"old second")

    def block_recovery(source: Path, destination: Path) -> None:
        """Create a restoration obstacle after a later commit fails.

        Parameters
        ----------
        source : Path
            Completed staging file supplied by the transaction.
        destination : Path
            Requested final output path.

        Returns
        -------
        None
            No value. Performs the first replacement; for the second, changes the first destination
            to a directory and raises OSError.

        Notes
        -----
        The controlled obstacle prevents rollback replacement, so recovery copies and the original
        failure must both survive.
        """
        if destination == second:
            first.unlink()
            first.mkdir()
            raise OSError("fixture_commit_failure")
        source.replace(destination)

    with (
        pytest.raises(BaseExceptionGroup) as caught,
        staged_output_files((first, second), replace_output=block_recovery) as staged,
    ):
        staged[0].write_bytes(b"new first")
        staged[1].write_bytes(b"new second")
    assert second.read_bytes() == b"old second"
    recovery_copy = next(
        path for path in tmp_path.glob("*.backup") if path.read_bytes() == b"old first"
    )
    assert str(recovery_copy) in str(caught.value)
    assert any("fixture_commit_failure" in str(error) for error in caught.value.exceptions)


def test_cleanup_failure_still_removes_other_staging_files(tmp_path: Path) -> None:
    """Check cleanup failure still removes other staging files.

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
    Cleanup attempts every temporary and preserves the render failure.

    Regression: One cleanup failure must not prevent cleanup of the other temporary files.
    """
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_bytes(b"old first")
    with (
        pytest.raises(BaseExceptionGroup) as caught,
        staged_output_files((first, second)) as staged,
    ):
        staged[0].unlink()
        staged[0].mkdir()
        raise RuntimeError("fixture_render_failure")
    assert first.read_bytes() == b"old first"
    assert not staged[1].exists()
    assert not second.exists()
    assert any(isinstance(error, RuntimeError) for error in caught.value.exceptions)
    assert any(isinstance(error, OSError) for error in caught.value.exceptions)
