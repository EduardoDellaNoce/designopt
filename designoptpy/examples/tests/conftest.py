# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Keep example tests off the desktop: draw Qt windows offscreen and close new figures.

Pytest reads this file before it imports the test modules of this folder. The workspace
``conftest.py`` selects the noninteractive Agg plotting backend. Each component that has
tests which create pyplot figures keeps the same figure cleanup in its own
``tests/conftest.py``.

Example functions save their results and show their figures by default, so each test opts
out explicitly. The automatic fixtures protect against a missed opt-out.
"""

import os
import random
import sys
from collections.abc import Iterator
from importlib import import_module

import pytest


@pytest.fixture(scope="session")
def load_svm() -> None:
    """Load the support vector machine dependency without changing the state under test."""
    # On first import, scikit-learn sets OpenMP defaults and Rich draws a style identifier.
    # Restore state before the lesson runs so the state guard still checks the entire lesson.
    defaults = {key: os.environ.get(key) for key in ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK")}
    stream = random.getstate()
    try:
        import_module("sklearn.svm")
    finally:
        random.setstate(stream)
        for key, value in defaults.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture(autouse=True, scope="session")
def draw_qt_windows_offscreen() -> Iterator[None]:
    """Set ``QT_QPA_PLATFORM=offscreen`` for the whole test session and restore it after.

    No inputs.

    Yields
    ------
    None
        Control returns to the test session. After the last test, the variable returns to
        its previous value, or is removed if it was not set.

    Notes
    -----
    Qt reads ``QT_QPA_PLATFORM`` when an application object starts and selects its window
    platform from it. The offscreen platform draws windows into memory. A test that misses
    ``show_figures=False`` on an X-Ray example therefore opens no desktop window and does not
    wait for a user to close it. The value replaces an ambient setting, as the workspace
    ``conftest.py`` does for ``MPLBACKEND``. This session-scoped autouse fixture starts once,
    before the first test of this folder, and cleans up when the test session ends.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("QT_QPA_PLATFORM", "offscreen")
        yield


@pytest.fixture(autouse=True)
def close_figures_created_by_the_test() -> Iterator[None]:
    """Close the Matplotlib figures that the current test opened, after success or failure.

    No inputs.

    Yields
    ------
    None
        Control returns to the test. After the test, figures whose numbers did not exist
        before it are closed. Figures that existed before the test stay open, so a fixture
        with a wider scope can keep its own figure.

    Notes
    -----
    The fixture reads ``matplotlib.pyplot`` only from the modules already imported. A test
    that never imports pyplot pays no import cost, and this file does not load Matplotlib.
    The fixture also closes figures that a lesson keeps open with ``keep_figures=True``.
    Figures made directly with ``matplotlib.figure.Figure`` are not registered with pyplot;
    the test that makes one releases it. An autouse fixture applies to every test without
    being named in the test signature.
    """
    pyplot = sys.modules.get("matplotlib.pyplot")
    existing = set(pyplot.get_fignums()) if pyplot is not None else set()
    try:
        yield
    finally:
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            for number in set(pyplot.get_fignums()) - existing:
                pyplot.close(number)
