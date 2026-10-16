# Changelog

## Unreleased

- Behavior change: The example crash models `car_crash_2d` and `car_crash_5d` in
  `examples/application_examples/engineering_applications.py` return the peak acceleration `max(F1, F2) / m`, the largest
  acceleration of the two crash stages, instead of the second-stage acceleration `F2 / m`. Rows with
  `F1 <= F2` are unchanged. A row with `F1 > F2` now reports `F1 / m`; for example, `F1 = 600 kN`, `F2 = 400 kN`, and
  `m = 2000 kg` give 300 m/s² instead of 200 m/s². Both models now reject negative forces, a nonpositive mass, and a
  negative speed with `ValueError` that names the parameter. `car_crash_2d` also rejects a nonpositive critical
  displacement and `car_crash_5d` a negative one. Before, signed values were accepted.
  The deformation-order finiteness error is removed, because finite nonnegative forces cannot overflow `F1 - F2`.
  The X-Ray session example `xray_session.py` evaluates the peak acceleration through `car_crash_5d`. Its workbook
  `data/XRayInputCarCrash.xlsx` describes the acceleration channel as "Maximum acceleration during the crash,
  max(F_1, F_2)/m" and its violation as "Acceleration exceeds the allowed maximum". Before, both texts named the
  second-stage acceleration `F_2/m`. The limits are
  unchanged.
- The workspace README states the supported Matplotlib range, `matplotlib>=3.11,<4`, and CONTRIBUTING states that the
  `dependencies-minimum` session tests its lower edge. `uv.lock` records the new ranges.
- Security checks: `run_security_checks.py` is now the one security entry point, and the Nox `security` session calls it.
  It runs Bandit, a credential-name check, and pip-audit, and it fails when any of them fails.
  The credential-name check rejects a nonempty string literal assigned to `api_key`, `apikey`, or `private_key`.
  Bandit's hard-coded password rules do not match these names.
  Retired custom rules, now covered by Bandit: `eval` (B307), `exec` (B102), `pickle.load`/`pickle.loads` (B301),
  `marshal.load`/`marshal.loads` (B302), `yaml.load` (B506), `subprocess(..., shell=True)` (B602),
  and string literals assigned to `password`, `passwd`, `secret`, `secret_key`, `access_token`, or `auth_token` (B105-B107).
  The Bandit scan now also covers `noxfile.py` and `conftest.py`. With file or folder arguments, the command scans
  only those paths and does not run the dependency audit.
- Test timing: `run_all_tests.py` records the duration of each test file in `--timing-file`
  (default `artifacts/test-timing.json`) and prints the ten slowest files.
  Retired measurements: session and per-file collection time, setup, call, and teardown phase sums, per-test and
  per-file wall spans, per-test timing rows, subtest outcome counts, the runner phase and overhead tables, the child
  process overhead, and the timing files `local-quality-timing.json` and `pre-release-timing.json`.
  `tooling/timing.py` is removed. Each check stage still records its duration, and it now prints its status and
  duration when it ends.
- Process cleanup: each test and check command runs in its own process tree (`tooling/process_tree.py`, which replaces
  `tooling/process_scope.py`). The tree is killed when the command exits, at its deadline (exit code 124), and on
  cancellation, including descendants whose parent already exited. The Windows job keeps its kill-on-close limit.
  Retired: abandoned-work reporting and exit code 125. A run whose descendants outlive its main process now returns the
  main process's status after the cleanup. On POSIX systems, cleanup sends SIGKILL to the process group at once
  instead of SIGTERM and then, after one second, SIGKILL.
- Publication safeguards: the package session writes the SHA-256 digests of the tested archives to
  `distributions/SHA256SUMS`. `package_checks_passed` now requires that file to name one wheel and one sdist of each
  distribution, with digests that match the files. `publish_qualified_artifacts.py` checks the report verdict and
  `SHA256SUMS`, and `--publish` uploads the verified archives with `uv publish`. `--publish` now requires `--publish-url`,
  because no package index is selected, and it still requires the release-support checks.
  Retired: the release attestation (`--attestation`, `--write-attestation-template`, and the independent-review and
  publication-owner records), the ownership locks `.qualification.lock` and `.release-preparation.lock`, and the
  tamper-evidence states. These states are the evidence baseline and freshness checks, the retained-file hash
  inventory, the source inventory and source identity, the `source_unchanged` and `candidate_unchanged` drift flags,
  the provisional `completion_pending` report, the refusal to reuse a completed artifact folder, the private upload
  copies and their second hash check, and the unsigned provenance statement `qualification-provenance.intoto.json`.
  The CycloneDX software bill of materials `qualification-sbom.cdx.json` is also retired;
  `qualification-inputs/uv.lock` still records the tested dependency versions.
  The stage fields `declared_outputs` and `environment` and the report fields `evidence` and `review_attestation` are
  removed, and the report policy version is 7. `tooling/publication.py` and `tooling/paths.py` are removed;
  the publish step lives in `publish_qualified_artifacts.py`.
- Release preparation: `prepare_release.py` is the one release script for all seven distributions. It runs
  `uv version --package <distribution> <version> --no-sync`, which writes the version and refreshes `uv.lock`, and then
  dates the changelog notes. Retired: the hand-written TOML version editor, the candidate lock generated in an isolated
  copy, the release-plan input snapshot, the write preflight, the byte-for-byte rollback, the dry-run evidence digest,
  and `--skip-lock`. A dry run no longer resolves the lock.
- Nox sessions: `matrix`, `dependencies-minimum`, and `dependencies-latest` build a wheel of every distribution, install
  each wheel through a direct file reference, and run the behavior tests against the installed wheels. A package index
  therefore cannot supply another distribution with the same name. The minimum session passes each declared
  third-party requirement directly, so the `lowest-direct` resolution applies to it. The matrix install no longer
  passes `--prerelease allow`, and the dependency-range sessions no longer install pytest-cov.
  The dependency-range sessions no longer name `test_surrogate_resource_limits.py`, which the removal of surrogate
  resource governance deleted; until this fix, both sessions stopped before they ran a test.
  Retired: the archive member re-derivation of the `package` session (`validate_artifact_contents`, with its exact
  wheel and sdist member lists, generated-file and unsafe-path rejection, and byte comparison of package and license
  files with the source) and the hand-written dependency-closure resolver `workspace_installs`.
  `uv export` now lists the workspace projects that a session needs.
- Tooling tests are grouped by behavior: `test_tooling_behavior_test_runner.py`, `test_tooling_process_tree.py`,
  `test_tooling_pre_release_checks.py`, `test_tooling_local_quality_checks.py`, `test_tooling_publication.py`,
  `test_tooling_release_preparation.py`, `test_tooling_security_checks.py`, and `test_tooling_source_selection.py`.
  Tests of retired behavior are deleted.

- Remove `PythonPort/docs/`, `mkdocs.yml`, the MkDocs build hooks `tooling/docs_api.py` and `tooling/docs_examples.py`,
  the nox `docs` session, the `docs` stage of `run_pre_release_checks.py --release-support`, and the `docs` dependency group.
  The method explanations, result contracts, and options moved into the component READMEs.
  The component table, the solve-and-check example, and the task guide moved into the workspace README.
  Component boundaries, engineering rules, local checks, and the release procedure moved into `CONTRIBUTING.md`.
  Trust boundaries and the security gate moved into `SECURITY.md`. First-run help moved into `examples/README.md`.
  Statements about removed machinery, such as `ResourceBudgetPolicy`, `resource_policy`, and `WorkbookReadLimits`, were dropped.
  The workspace README no longer states that `solve` accepts the wrapper names.
  The repository policy stage still checks local links and heading fragments in every authored Markdown file.
  It now uses GitHub heading identifiers everywhere; the MkDocs-specific anchor rules and their tests are removed.
  Python-Markdown, which renders the files for this check, moved from the `docs` group into the `dev` group.
  Use `uv sync --locked --all-packages --group dev`.
- The point example `examples/simple_examples/point_optimization.py` calls `solve` with solver names and workflow
  options instead of the removed `optimization_*_wrapper` functions. Its results are bit-identical.
  The workspace README no longer states that `solve` accepts the wrapper names.
- Example crash models use plain formulas in ordinary engineering magnitudes; the exact-rational and exponent-scaled
  rescue arithmetic is removed. A crash response that is not finite raises ValueError that names the response.
  An acceleration that underflows to zero is no longer an error. Removing the rescue arithmetic left in-domain results
  bit-identical.
- The point, sso, and surrogate READMEs refer to the core README section
  "Evaluator and mapping results" for evaluator and mapping result forms instead of restating them.

- The repository policy stage of `run_local_quality_checks.py` checks lazily loaded package initializers.
  For each initializer with an `_EXPORT_MODULES` map, the `TYPE_CHECKING` imports, the map, and the literal `__all__`
  must list the same names, and the imports and the map must name the same owning module.
  The diagnostic names the package and the mismatched names. The check parses source and imports no package.

- Rename the pre-release report field and verdict `release_qualified` to `package_checks_passed`.
  The required stages contain no behavior test suite, so the old name claimed more than the checks establish.
  Describe the installed-archive check as a short smoke test of public functions.

- Explain compensation acceptance bands, catalogue-hull limits, and family search guarantees in learning examples.
  Check projection classes through plotted data without prescribing a palette.
- Clarify cross-package test destinations.

- Remove duplicate root metadata diagnostics.
  Describe complete example-source displays accurately. Keep static, behavior, and package qualification separate.
- Expand scientific explanations across guides, tutorials, and examples. Preserve selected defaults and independent Python distributions.
  Use focused, controlled behavior fixtures instead of redundant assertions and incidental implementation assumptions.

- Allow caller-supplied benchmark figures for interactive learning. Keep unmanaged, headless figures as the automated default.
  Explain signed crash responses in the example workbook without changing its numerical settings.
- Clarify local execution, archive, and release contracts. Remove unused private forwarding layers.
  Use independent temporary source and archive fixtures in qualification tests. Preserve separate static, behavior, and package lanes.

- Require execution outcomes in strict local behavior qualification. Ignore ambient pytest selection options in strict runs.
  Expose a configurable suite deadline. Keep diagnostic selection available separately.
- Check documentation links in their rendered context. Literal code examples do not create links or heading anchors.
  Add narrowly scoped docstring-presence lint.
- Stabilize the teaching cycloid and fleet formulas on extreme finite inputs. Preserve caller-owned figures and interactive analysis.
  Document physical units and signed arithmetic in both independent Python crash-model entry points.

- Remove the general performance qualification runner and its timing and scaling thresholds.
  Keep numerical correctness and explicit work-limit checks in component tests.

- Separate static quality checks from behavior tests. Run both commands before review.
  Qualify current source without Git, using explicit file selection.
- Preserve engineering infinity signals through evaluation and solver adapters.
  Keep rejected model results separate from finite requirement violations and finite solver placeholders.
- Qualify generated population starts and returned archives independently.
  Keep Bayesian objective and constraints attached to the same observation.
  Normalize small search directions before testing progress and report unrepresentable motion separately.
- Reconstruct planar geometry in normalized coordinates and remove box-redundant cuts before counting work.
  Preserve small domains, fixed slices, and extreme finite endpoints.
  Unavailable geometry cannot certify component convergence or break otherwise equal trimming choices.
- Capture explicit producing-input configuration in X-Ray results.
  Detect changed declared model inputs without inspecting counters or caches.
  Keep unverifiable and missing configuration evidence distinct.
- Honor Boolean output masks, including zero selected columns, without calling prediction backends.
  Preserve recognized Gaussian-process recovery and propagate unrelated callback failures.
- Bound automatic candidate pools and retain independent physical-evaluation ledgers.
  Exhausted initialization returns no model. Repeated observations remain available when explicitly enabled.
- Separate uncertainty calibration coverage from physical batch size.
  Missing error evidence leaves the threshold unavailable and defaults to physical evaluation.
- Stream teaching benchmark evaluation in bounded batches.
  Keep full statistics and report actual retained projection and training rows separately from requests.
- Provide independently installable core, point, surrogate, solution space optimization (SSO), truss, and
  X-Ray distributions, with `designopt` as the complete-family installer.
- Align documented numerical definitions and selected defaults: inactive
  requirements are neutral, distances use
  one pooled scale, Gaussian process (GP) predictions default to response uncertainty, learning
  avoids repeated evaluations by default, singleton grids use their midpoint,
  and singleton palettes use their first color.
- Repair simplex certificates and semidefinite quadratic programming (QP) directions on mixed coordinate
  scales, preserve accepted versus rejected line-search evidence, normalize
  constraint penalties, and report feasibility, convergence, maximum permitted work, actual
  evaluation rows, and useful completion separately from retained history.
- Make Bayesian success require the requested feasible objective threshold.
  Preserve usable budget-limited designs through a separate useful-completion
  flag, including when no iteration history is retained.
- Stabilize weighted scoring, classification, and regression metrics on extreme
  finite values and zero-weight rows.
  Report adjusted R-squared (R²) only when a model or caller supplies the predictor count.
- Repair compensation witness selection and cache evidence. A witness is a feasible design; a cache stores previous results.
  Repair fast-forward trusted
  ranges and validity channels, generated starts, workbook header choice,
  integer validation, and initial-time ordinary differential equation (ODE) queries.
- Align box/component trimming around full-product viable retention,
  deterministic geometry ties, normalized geometry convergence plus purity,
  hard total evaluation budgets with phase caps, and purity acceptance before
  consolidation trimming. Keep useful shape points limited to intermediate
  construction and expose unavailable custom-search evidence explicitly.
- Add bounded family enumeration, work controls, proof-aware infeasibility
  caches, measure estimates that cannot be changed, and accurate streaming and work-count evidence. A bounded search miss does not certify an infeasible intersection.
- Harden X-Ray snapshots, independent saved copies of state, and stale-result rejection, raw response columns and their validity records, projection work limits,
  exports that restore previous files after handled failure, and background-worker start/stop diagnostics.
  Background threads report residual callbacks, supplied functions still running after timeout, honestly.
- Preserve caller-owned figures, axes, random generators, diaries, and files in
  plotting, batch, examples, and archive workflows. Test Windows archive link
  containment using unprivileged Windows junctions and hard links.
  Junctions redirect directory paths. Hard links give a file another name on the same filesystem.
- Correct independent engineering and benchmark models, including truss scalar
  load-direction displacement and mechanism diagnostics, validated bead
  endpoints, Hartman constants, and the negative five-well Shekel band [-8,-5].
- Retain typed application programming interfaces (APIs) with one design per array row, executable examples/tutorials, optional
  dependencies, Python solvers with inspectable calculation steps, surrogate families, and public
  array/geometry helpers in their owning distributions.
- Keep all qualification local: strict tests and coverage, source-style and declared-type checks,
  rules for allowed imports, documentation, security, supported Python/dependency combinations,
  and installed wheel and source-distribution checks.
  A wheel is an installable Python archive. A source distribution (sdist) contains the files needed to build it. Public publication remains a separate action.
- Share workspace discovery and keep comparison tests in explicitly selected test groups.
  Check retained optimizer populations against their numerical objectives and declare Pillow for image exports.
- Provide clear central placeholders for undecided public repository, support,
  and security-reporting destinations, with asset rights tracked separately.
