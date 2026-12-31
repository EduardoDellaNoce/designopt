# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Configure every DesignOptPy pytest run: a headless plotting backend and two test policies.

Pytest reads this root file before it imports any test module.

1. Plotting is headless. A plotting backend is the Matplotlib part that renders figures.
   The file sets ``MPLBACKEND=Agg`` before any import can load Matplotlib. Agg draws into
   memory and opens no window. The assignment replaces an ambient value, such as
   ``TkAgg``, because an interactive backend can open windows and makes some figure tests
   fail nondeterministically. Child processes that tests start inherit the setting.
2. The plugin ``tooling.pytest_policy`` adds the strict skip policy (``--fail-on-skips``).
   Its module docstring defines the policy.
3. The plugin ``tooling.pytest_state_guard`` fails a test that leaves global process state
   changed, such as the current folder or an environment variable, and a run that writes
   into the workspace source. Its module docstring lists the checked state.

Figure cleanup is not here. Each component whose tests create pyplot figures closes them in
its own ``tests/conftest.py``, because a component source distribution contains that file
but not this one.
"""

import os

os.environ["MPLBACKEND"] = "Agg"

# Each worker already runs alongside other processes. Avoid a second level of
# parallelism in linear algebra libraries unless the caller chose a thread count.
if "PYTEST_XDIST_WORKER" in os.environ:
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

pytest_plugins = ("tooling.pytest_policy", "tooling.pytest_state_guard")
