# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Close the Matplotlib figures that each test of this component opens.

Pytest reads this file before it imports the test modules of this folder. The file belongs
to the component, so the cleanup also applies when the component tests run alone, for
example in an extracted source distribution (sdist). An sdist does not contain the
workspace ``conftest.py``, which selects the noninteractive Agg plotting backend; set
``MPLBACKEND=Agg`` for such a run.
"""

import sys
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def close_figures_created_by_the_test() -> Iterator[None]:
    """Close the Matplotlib figures that the current test opened, after success or failure.

    No input arguments.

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
    Figures made directly with ``matplotlib.figure.Figure`` are not registered with pyplot;
    the test that makes one releases it. An autouse fixture applies to every test without
    being named in the test signature.

    Regression: Tests must close their new pyplot figures after success or failure without
    closing figures owned by an enclosing fixture.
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
