# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fail a test that leaves global process state changed, and a run that writes source files.

Tests on one worker share one Python process. A test that changes global state and does not
restore it can change the outcome of a later test, so the test order would decide the result.
The guard records this global state before each test and compares it after the test and its
function-scope fixtures end:

- the current folder;
- the import search path, ``sys.path``;
- the environment variables, ``os.environ``, without the changes that pytest and the first
  import of a binary package make (see ``IGNORED_VARIABLES`` and :func:`comparable_environment`);
- the global random stream of the ``random`` module;
- the legacy global random stream of NumPy, ``numpy.random``, when NumPy was imported before
  the test.

A changed item fails the test in its teardown and names the change. A fixture of a wider
scope, such as a module or session fixture, ends after this comparison. The guard therefore
also compares the state after collection with the state after the last test, when every
fixture has ended; a change there fails the run. Pytest already restores the warning filters
after each test, and the component ``conftest.py`` files close the new pyplot figures of each
test, so the guard does not check them.

The guard also compares the workspace source files at the start and at the end of the run.
The selection is that of :func:`tooling.repository.workspace_source_files`, so generated
output folders, such as ``RESULTS`` and ``.artifacts``, are not compared. A new, changed, or
removed source file fails the run. A file that an editor saves during the run also fails it,
so run the tests at a coherent checkpoint.
"""

from __future__ import annotations

import os
import random
import sys
from collections.abc import Generator, Iterator
from dataclasses import dataclass, fields
from pathlib import Path

import pytest

from tooling.repository import workspace_source_files

#: Snapshot of one source file: its size in bytes and its modification time in nanoseconds.
FileStamp = tuple[int, int]

#: Environment variables that tools set outside the control of a test: pytest sets
#: ``PYTEST_CURRENT_TEST`` for each test phase, and PySide6 sets its enumeration option when a
#: test imports it first.
IGNORED_VARIABLES = frozenset({"PYTEST_CURRENT_TEST", "PYSIDE6_OPTION_PYTHON_ENUM"})
# Session storage keys of the source snapshot at the start of the run and of the global state
# after collection.
_SOURCE_STAMPS = pytest.StashKey[dict[str, FileStamp]]()
_COLLECTED_STATE = pytest.StashKey["GlobalState"]()


@dataclass(frozen=True)
class GlobalState:
    """Store the global process state that a test must restore.

    Parameters
    ----------
    current_folder : str
        Current working folder.
    import_path : tuple of str
        Entries of ``sys.path``, in order.
    environment : tuple of (str, str)
        Comparable environment variables (see :func:`comparable_environment`).
    python_random : tuple of int or float or None
        Flattened state of the global stream of the ``random`` module.
    numpy_random : tuple of str or bytes or int or float, or None
        State of the legacy global NumPy stream, with the key array as bytes. None when NumPy
        is not imported.
    """

    current_folder: str
    import_path: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    python_random: tuple[int | float | None, ...]
    numpy_random: tuple[str | bytes | int | float, ...] | None


def comparable_environment() -> tuple[tuple[str, str], ...]:
    """Return the environment variables that a test must restore, sorted by name.

    The result leaves out ``IGNORED_VARIABLES``. It also leaves out each ``PATH`` entry inside
    the Python environment (``sys.prefix``): on Windows, a binary package, such as PySide6,
    adds its library folder to ``PATH`` when a test imports it first.

    Returns
    -------
    tuple of (str, str)
        Name and value of each variable.
    """
    prefix = os.path.normcase(os.path.join(sys.prefix, ""))
    variables = dict(os.environ)
    for name in IGNORED_VARIABLES:
        variables.pop(name, None)
    for name in [name for name in variables if name.upper() == "PATH"]:
        entries = variables[name].split(os.pathsep)
        variables[name] = os.pathsep.join(
            entry for entry in entries if not os.path.normcase(entry).startswith(prefix)
        )
    return tuple(sorted(variables.items()))


def global_state() -> GlobalState:
    """Return the current global process state.

    The function reads ``numpy`` only from the modules already imported, so it does not load
    NumPy into a run that does not use it.

    Returns
    -------
    GlobalState
        A snapshot that compares equal to an unchanged state.
    """
    version, internal, gauss = random.getstate()
    numpy = sys.modules.get("numpy")
    numpy_random: tuple[str | bytes | int | float, ...] | None = None
    if numpy is not None:
        name, keys, position, has_gauss, cached_gaussian = numpy.random.get_state(legacy=True)
        numpy_random = (name, keys.tobytes(), position, has_gauss, cached_gaussian)
    return GlobalState(
        current_folder=os.getcwd(),
        import_path=tuple(sys.path),
        environment=comparable_environment(),
        python_random=(version, *internal, gauss),
        numpy_random=numpy_random,
    )


def state_changes(before: GlobalState, after: GlobalState) -> list[str]:
    """Return one readable line per item of the global state that changed.

    Parameters
    ----------
    before, after : GlobalState
        Snapshots before and after one test.

    Returns
    -------
    list of str
        Empty when the state is unchanged. An environment change names each added, removed,
        or changed variable, but not its value.
    """
    changes: list[str] = []
    for field in fields(GlobalState):
        if getattr(before, field.name) == getattr(after, field.name):
            continue
        if field.name == "numpy_random" and before.numpy_random is None:
            # The test imported NumPy, so no earlier state of its stream exists.
            continue
        if field.name == "environment":
            old, new = dict(before.environment), dict(after.environment)
            names = sorted(
                name for name in old.keys() | new.keys() if old.get(name) != new.get(name)
            )
            changes.append(f"environment variables changed: {', '.join(names)}")
        elif field.name == "import_path":
            added = [entry for entry in after.import_path if entry not in before.import_path]
            removed = [entry for entry in before.import_path if entry not in after.import_path]
            changes.append(f"sys.path changed: added {added}, removed {removed}")
        elif field.name == "current_folder":
            changes.append(f"current folder changed to {after.current_folder}")
        else:
            changes.append(f"{field.name.replace('_', ' ')} stream consumed or reseeded")
    return changes


@pytest.fixture(autouse=True)
def _global_state_is_restored() -> Iterator[None]:
    """Fail the test in teardown if it left the global process state changed.

    A plugin autouse fixture is set up before the fixtures of the test, so it ends after them,
    and their teardown, such as that of ``monkeypatch``, has already restored its changes.
    """
    before = global_state()
    yield
    changes = state_changes(before, global_state())
    if changes:
        pytest.fail("Test left global state changed: " + "; ".join(changes), pytrace=False)


def source_stamps(root: Path) -> dict[str, FileStamp]:
    """Return the size and modification time of each selected source file below ``root``.

    Parameters
    ----------
    root : pathlib.Path
        Workspace root.

    Returns
    -------
    dict of str to FileStamp
        Keys are paths relative to ``root``, with forward slashes.
    """
    stamps: dict[str, FileStamp] = {}
    for path in workspace_source_files(root):
        status = path.stat()
        stamps[path.relative_to(root).as_posix()] = (status.st_size, status.st_mtime_ns)
    return stamps


def source_changes(before: dict[str, FileStamp], after: dict[str, FileStamp]) -> list[str]:
    """Return the sorted relative paths of new, changed, and removed source files.

    Parameters
    ----------
    before, after : dict of str to FileStamp
        Results of :func:`source_stamps` at the start and at the end of the run.

    Returns
    -------
    list of str
        One path per difference.
    """
    return sorted(
        path for path in before.keys() | after.keys() if before.get(path) != after.get(path)
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Record the source files of the workspace root at the start of the run.

    Parameters
    ----------
    session : pytest.Session
        Starting session. Its ``rootpath`` is the workspace root.
    """
    session.stash[_SOURCE_STAMPS] = source_stamps(session.config.rootpath)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Record the global state after collection, which imports the test modules.

    Parameters
    ----------
    session : pytest.Session
        Session after collection.
    """
    session.stash[_COLLECTED_STATE] = global_state()


@pytest.hookimpl(wrapper=True)
def pytest_runtestloop(session: pytest.Session) -> Generator[None, object, object]:
    """Fail the run if the global state after the tests differs from the state after collection.

    The teardown of the last test ends every fixture, including the session fixtures. The
    comparison runs right after the test loop, before pytest restores its start folder. A
    change counts as a failed test, so the run fails, and the function prints each change.

    Parameters
    ----------
    session : pytest.Session
        Session that runs the tests.

    Returns
    -------
    object
        The result of the test loop, unchanged.
    """
    result = yield
    collected = session.stash.get(_COLLECTED_STATE, None)
    if collected is not None:
        changes = state_changes(collected, global_state())
        if changes:
            session.testsfailed += 1
            message = "The test run left global state changed: " + "; ".join(changes)
            print("\n" + message)
            # A distributed worker sends shouldfail to the controller. Its local failure
            # count alone cannot fail the run because this check has no test report.
            if hasattr(session.config, "workerinput"):
                session.shouldfail = message
    return result


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Change a successful exit status to ``TESTS_FAILED`` if the run changed a source file.

    Another status, such as a test failure, is kept, so the original failure stays visible.
    The function prints each changed path.

    Parameters
    ----------
    session : pytest.Session
        Finished session. Its ``exitstatus`` can change.
    """
    before = session.stash.get(_SOURCE_STAMPS, None)
    if before is None:
        return
    changed = source_changes(before, source_stamps(session.config.rootpath))
    if changed:
        if session.exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print("The test run wrote into the workspace source: " + ", ".join(changed))
