# Optional Python extension

This crate converts Python inputs and outputs for native DesignOpt workflows.
It contains no replacement numerical algorithms.
Enable its `python` feature to compile PyO3 0.30 and rust-numpy 0.30 bindings.
Without that feature, the crate has no Python or NumPy dependency.

Python retains its PyO3 conversion path. Shared native types own scoring and SSO policy names,
constrained callback applicability, and named evaluation counters.
Python keeps NumPy coercion, generator probes, opaque metadata identity, and original callback exceptions.
No generic bridge value tree is inserted into this path.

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
Native file readers and staged output retain their component-specific input and transaction limits.
X-Ray execution limits now contain only a cooperative deadline and separate projection-request admission.
Portable sessions and diagnostic archives use independent input limits.
Headless XRay sessions keep native configuration stamps, captured inputs, checked commits, and final worker evidence.

The component interface guides in `../../python` define each supported protocol.
They retain missing values, actual row/batch counts, and method-specific termination evidence.
Point results separate solver stopping from final qualification; unavailable feasibility remains `None`.
Stencil plans expose per-sample fitted layouts. Removed scalar layout and distance-policy interfaces have no aliases.
GP options use original-unit standard deviations and unconstrained log-coordinate optimization.
X-Ray schema 3 preserves typed numeric channels and portable metadata availability.
Shared Python schemas and exports remain root-owned integration work; source descriptions do not establish qualification.
Live Python region and model providers remain on their creating thread.
An explicit background-job factory is a separate transfer boundary.
No binding uses an unsafe Send or Sync assertion.
