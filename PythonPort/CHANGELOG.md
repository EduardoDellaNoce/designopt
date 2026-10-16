# Changelog

## Unreleased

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
  An acceleration that underflows to zero is no longer an error. In-domain results are bit-identical.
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
- Clarify release evidence, approval identity checks, POSIX process groups, and cross-package test destinations.
  Supply release and publication failure collaborators at their operation boundaries. Preserve default execution and cleanup.

- Correct publication failure stages. Missing or unreadable retained archives and private-storage failures return status 2.
  Uploader launch failures still return status 127. Preserve approval, byte verification, private copies, and cleanup.
- Report isolated dependency-lock preparation before its blocking work starts. Remove duplicate root metadata diagnostics.
  Describe complete example-source displays accurately. Keep static, behavior, and package qualification separate.
- Expand scientific explanations across guides, tutorials, and examples. Preserve selected defaults and independent Python distributions.
  Use focused, controlled behavior fixtures instead of redundant assertions and incidental implementation assumptions.

- Allow caller-supplied benchmark figures for interactive learning. Keep unmanaged, headless figures as the automated default.
  Explain signed crash responses in the example workbook without changing its numerical settings.
- Clarify local execution, archive, and release contracts. Remove unused private forwarding layers.
  Use independent temporary source and archive fixtures in qualification tests. Preserve separate static, behavior, and package lanes.

- Require execution outcomes in strict local behavior qualification. Ignore ambient pytest selection options in strict runs.
  Own worker descendants and expose a configurable suite deadline. Keep diagnostic selection available separately.
- Check documentation links in their rendered context. Literal code examples do not create links or heading anchors.
  Add narrowly scoped docstring-presence lint.
- Bind release preparation to the selected project version and retained dependency lock.
  Finalize qualification only after owned cleanup. Upload verified private archive copies in the separate publication command.
  Validate packaged legal-file bytes against their declared sources.
- Stabilize the teaching cycloid and fleet formulas on extreme finite inputs. Preserve caller-owned figures and interactive analysis.
  Document physical units and signed arithmetic in both independent Python crash-model entry points.

- Remove the general performance qualification runner and its timing and scaling thresholds.
  Keep numerical correctness and explicit work-limit checks in component tests.

- Separate static quality checks from behavior tests. Run both commands before review.
  Qualify current source without Git, using explicit file selection and content hashes.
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
  installed wheel and source-distribution checks, and saved evidence tied to the checked source.
  A wheel is an installable Python archive. A source distribution (sdist) contains the files needed to build it. Public publication remains a separate action.
- Make release tools own worker processes, retain cancellation and infrastructure
  evidence, protect verified inputs and contained bundles, and reject stale or
  concurrent preparation. Share workspace discovery and keep comparison tests in explicitly selected test groups.
  Check retained optimizer populations against their numerical objectives and declare Pillow for image exports.
- Provide clear central placeholders for undecided public repository, support,
  and security-reporting destinations, with asset rights tracked separately.
