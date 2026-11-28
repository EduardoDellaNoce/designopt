# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the short retry of a staged rename that Windows refuses.

``rename_staged`` retries a rename that fails with a Windows access-denied error for about 2 s
and then gives up with the original error. The tests inject the rename, the Windows flag, and
the wait, so they touch no file, do not sleep, and run the same way on every system.
"""

import errno
from pathlib import Path

import pytest

from designoptpy.core.io import rename_staged

_STAGED = Path("staged")
_DESTINATION = Path("destination")


class _AccessDeniedError(PermissionError):
    """Permission error that carries the Windows access-denied code (5) on every system.

    Python sets ``OSError.winerror`` only on Windows. The class attribute supplies the code
    on other systems too, so the tests do not depend on the system that runs them.
    """

    winerror = 5


def test_windows_access_denied_rename_succeeds_after_two_refusals() -> None:
    """Check that a rename refused twice on Windows succeeds on the third attempt.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The injected rename fails twice with the access-denied error and then succeeds. The call
    must return normally after three attempts and two waits, each wait positive.

    Regression: a virus scanner or the search indexer that briefly holds a staged file open
    must not make a figure, archive, or export publication fail on Windows.
    """
    attempts: list[tuple[Path, Path]] = []
    waits: list[float] = []

    def refuse_twice(staged: Path, destination: Path) -> None:
        """Record one rename attempt and refuse the first two."""
        attempts.append((staged, destination))
        if len(attempts) <= 2:
            raise _AccessDeniedError(errno.EACCES, "Access is denied")

    rename_staged(_STAGED, _DESTINATION, rename=refuse_twice, is_windows=True, wait=waits.append)

    assert attempts == [(_STAGED, _DESTINATION)] * 3
    assert len(waits) == 2
    assert all(seconds > 0.0 for seconds in waits)


def test_lasting_windows_refusal_raises_the_original_error_after_the_bound() -> None:
    """Check that a lasting refusal raises the rename error after about 2 s of waits.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The injected rename always fails with a new access-denied error. The documented bound is
    waits of 1.91 s in all; after the last wait, the error of the last attempt must propagate
    unchanged.

    Regression: a lasting refusal must not stall the caller, and the retry must not hide or
    replace the error that a single rename gives.
    """
    errors: list[_AccessDeniedError] = []
    waits: list[float] = []

    def refuse_always(staged: Path, destination: Path) -> None:
        """Refuse every rename attempt with a new access-denied error."""
        errors.append(_AccessDeniedError(errno.EACCES, "Access is denied"))
        raise errors[-1]

    with pytest.raises(_AccessDeniedError) as raised:
        rename_staged(
            _STAGED, _DESTINATION, rename=refuse_always, is_windows=True, wait=waits.append
        )

    assert raised.value is errors[-1]
    assert sum(waits) == pytest.approx(1.91)
    assert len(errors) == len(waits) + 1
