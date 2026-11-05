# Changelog

## Unreleased

First-release summary. No version of the `designoptpy` umbrella has been released yet.
This file covers the umbrella distribution, the examples, and the workspace tooling.
Each component distribution and the X-Ray application has its own changelog:
[core](packages/designoptpy-core/CHANGELOG.md), [point](packages/designoptpy-point/CHANGELOG.md),
[surrogate](packages/designoptpy-surrogate/CHANGELOG.md), [SSO](packages/designoptpy-sso/CHANGELOG.md),
[truss](packages/designoptpy-truss/CHANGELOG.md), and [X-Ray](apps/designoptpy-xray/CHANGELOG.md).

- **Breaking:** the workspace is DesignOptPy. The umbrella distribution is `designoptpy`, the component distributions are
  `designoptpy-core`, `designoptpy-point`, `designoptpy-surrogate`, `designoptpy-sso`, and `designoptpy-truss`, the application is
  `designoptpy-xray`, and the import namespace is `designoptpy`. Before, they were `designopt`, `designopt-*`, and `designopt`.
  No alias keeps the old names. The component folders are `packages/designoptpy-*` and `apps/designoptpy-xray`.
- Umbrella: `designoptpy` contains no code of its own. It installs `designoptpy-core[all]`, `designoptpy-point[all]`,
  `designoptpy-surrogate`, `designoptpy-sso`, `designoptpy-truss`, and `designoptpy-xray`. It declares no extras.
- Examples (`examples/`, MIT OR Apache-2.0 license, not published): nine numbered tutorials with bounded starting recipes,
  mathematical examples and benchmark studies, and physical applications.
  The applications cover trusses, bars with varying area, a bead slide, car crashes, an X-Ray session, and quadrotor drones.
  The examples have no changelog of their own.
- Learning workflows accept `results_folder` for a new timestamped console log and their optional default figures.
  They keep their existing typed return values and copy no source files into run folders.
  Box and component tutorials expose their typed search settings and random generators.
  Other lessons expose relevant fitting settings, fidelity thresholds, solver limits, and sample counts.
  Defaults retain the existing Python work budgets and analytical problem definitions.
  Benchmark acquisition uses the accurate `gaussian_straddle_acquisition` name.
  Compensation examples use the metadata and invalid-design terminology of the evaluation API.
  Benchmark plots read output names and units from the benchmark catalogue.
- Application examples use `car_crash_good_geometry` and `CrashGoodGeometry` for performance geometry.
  The geometry result no longer selects an initial design. Callers can choose the returned box center.
  The brachistochrone reference exposes root-solver tolerances, iteration limits, and endpoint tolerance.
  Bead-slide help explains the quadratic sampling grid, exact straight-segment time, and about `3*eps` rounding bound.
  `engineering_applications.run()` returns the reference solution and the numerical descent time.
  Quadrotor evaluation reads component columns, catalogue values, demand factors, and costs from one table.
  Recorded application runs copy no source files. The X-Ray example copies only its input workbook
  and routes exports into the run folder unless an explicit export directory is given.
- Add `application_examples.xray_stored_data.run`: evaluate a seeded car-crash campaign once, then explore the stored responses.
  The example supports headless use, the interactive window, exports, and a full-observation run archive.
- Static checks: `run_local_quality_checks.py` runs Ruff, the repository policy check, mypy, the import source check, and import-linter.
- Behavior tests: `run_all_tests.py` runs pytest in its own process tree with a deadline and records the duration of each test file.
- Security checks: `run_security_checks.py` runs Bandit, a credential-name check, and pip-audit.
- Package checks: `run_pre_release_checks.py` builds wheels and source distributions (sdists) from one source snapshot,
  installs them in isolation, and runs smoke tests and the slow end-to-end tests.
  `--release-support` adds the security, Python runtime, and dependency-range stages.
- Nox sessions call the same runners, so each check has one definition.
- Each run writes its reports to a new `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` folder. The checks need no Git metadata.
  The runners print report paths before checks start. Static-quality reports also record their artifact folder.
  Test-folder discovery skips generated results, reports, and artifacts folders in any letter case.
- Requirements: Python 3.12 to 3.14. `uv.lock` records one exact development environment.
- Limits: no package index is selected, so the workspace has no publication step.
  Runtime distributions exclude the quadrotor catalogue snapshots in `examples/`.

[CONTRIBUTING.md](CONTRIBUTING.md) describes the checks and the release procedure.
