# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the bounded retry of a staged rename that Windows refuses.

The tests inject the rename, the Windows flag, and the wait, so they run on every system.
"""

import errno
from pathlib import Path

import pytest

from designoptpy.core.io import rename_staged

_STAGED = Path("staged")
_DESTINATION = Path("destination")


class _AccessDeniedError(PermissionError):
    """Permission error with the Windows access-denied code (5) on every system."""

    winerror = 5


def test_windows_access_denied_rename_succeeds_after_two_refusals() -> None:
    """A staged rename that Windows refuses twice, as a virus scanner can, then succeeds."""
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
    """A lasting refusal raises the original error after about 2 s of waits."""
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
    # The documented retry bound is 1.91 s of waits in all.
    assert sum(waits) == pytest.approx(1.91)
    assert len(errors) == len(waits) + 1
