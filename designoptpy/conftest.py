# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Configure every DesignOptPy pytest run: headless plotting and complete execution.

Pytest reads this root configuration file before it imports any test module.

1. Plotting is headless. The file sets ``MPLBACKEND=Agg`` before any import can load
   Matplotlib. A plotting backend is the implementation that renders figures; Agg draws into
   memory and opens no window. The assignment replaces an ambient value, such as ``TkAgg``,
   because an interactive backend can open windows and makes some figure tests fail
   nondeterministically. Child processes that tests start inherit the same setting.
2. The shared completeness policy is loaded. A pytest plugin adds test-run behavior through
   named functions called by pytest. Qualification means the required local checks completed
   successfully; skipped tests leave that evidence incomplete. Call-phase outcomes establish
   that selected test bodies ran instead of only being collected.

Figure cleanup is not here. Each component whose tests create pyplot figures closes them in
its own ``tests/conftest.py``, because a component source distribution contains that file
but not this one.
"""

import os

os.environ["MPLBACKEND"] = "Agg"

pytest_plugins = ("tooling.pytest_policy",)
