# Optional Python extension

This crate converts Python inputs and outputs for native DesignOpt workflows.
It contains no replacement numerical algorithms.
Enable its `python` feature to compile PyO3 0.30 and rust-numpy 0.30 bindings.
Without that feature, the crate has no Python or NumPy dependency.

The package configuration is `../../pyproject.toml`.
The public package, documentation, type stubs, and tests are in `../../python`.
See `../../python/README.md` for build steps and numerical contracts.

Inputs are checked by the numerical crates. Python records own their arrays.
Callback adapters copy numerical inputs and keep Python attached to the interpreter.
Native errors become Python exceptions. Original Python callback exceptions are retained.

The continuation binds component regions, composite model work, product families,
counted derivative and line-search callbacks, constrained methods, and population workflows.
Surrogate interfaces include native model families and explicit Python model factories.
Core interfaces include custom derivative plans, grouped outputs, mapping setup, and retained sampling evidence.
Native file readers, staged output, and scientific SVG rendering use explicit resource limits.
Headless XRay sessions keep native configuration stamps, captured inputs, checked commits, and final worker evidence.

The component interface guides in `../../python` define each supported protocol.
They retain missing values, actual work counts, and method-specific termination evidence.
Live Python region and model providers remain on their creating thread.
An explicit background-job factory is a separate transfer boundary.
No binding uses an unsafe Send or Sync assertion.
