# Contributing

Keep changes inside the owning distribution and preserve the dependency graph
documented in `docs/architecture.md`. Cross-distribution imports must use the
installed `designopt.*` namespace; never reach into another package's `src`
tree. Do not add `designopt/__init__.py`, because `designopt` is a PEP 420
namespace shared by multiple wheels.

Public APIs use snake_case, complete type hints, sample-major arrays, and
validated dataclasses. Stochastic functions receive an explicit
`numpy.random.Generator` and must not mutate global random state. Add focused
tests to the owning package for every behavior change; cross-package workflows
belong in `examples/tests`.

Document modules and callables with PEP 257 docstrings in the NumPy style used
by the API reference. A public function, class, method, or property must explain
its purpose and contract rather than merely restate its name. Include
`Parameters`, `Returns` or `Yields`, and verified `Raises` sections whenever
they apply. Record array orientation and shape, units, accepted conventions,
sentinel values, side effects, and important algorithmic semantics. Add
`Notes`, `Examples`, `References`, and `See Also` when they help a caller use
the API correctly. Nontrivial private helpers and executable example entry
points require the same practical explanations, even when they are omitted
from the public API reference. Verify every documented statement against the
Python implementation.

The Python workspace deliberately uses local verification scripts rather than
GitHub Actions or GitLab CI. From `PythonPort`, prepare the locked environment
and run the relevant local test script while editing:

```shell
uv sync --locked --all-packages --group dev --group docs
uv run python run_all_tests.py packages/designopt-core/tests
```

Before requesting review, run `uv run python run_local_quality_checks.py` and
inspect its JUnit and coverage output below `artifacts/`. Before a release or
important handoff, run `uv run python run_pre_release_checks.py`; it composes
the source, typing, dependency, documentation, isolation, wheel, test,
and coverage gates that protect the whole workspace. Nox sessions remain
available for focused isolation checks.

Record user-visible changes under `## Unreleased` in the owning distribution's
`CHANGELOG.md`. Versions are independent; do not synchronize unrelated
projects. Use `prepare_release.py <distribution> <version> --dry-run` to inspect
a proposed metadata update, then run it without `--dry-run` when ready. The
helper updates metadata and `uv.lock` only—it does not publish, tag, or push.
The full policy and commands are documented in `docs/releasing.md`.

Plot tests must use a noninteractive backend and close figures. Optional
dependencies belong behind actionable import errors. New library source files
and example code are MIT OR Apache-2.0.
