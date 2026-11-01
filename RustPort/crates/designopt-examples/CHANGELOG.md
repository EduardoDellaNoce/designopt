# Changelog

## Unreleased

### UAV seed repair

- `repair_seed` now uses damped BFGS curvature and Armijo backtracking with sufficient-decrease fraction 1e-4.
  `SeedRepairOptions` gains `line_search`. SciPy SLSQP uses the same kinds of step.
  With the catalogue in `designopt-applications/data/quadrotor_catalogues`, all five stored starts now qualify. Before, none qualified.
  Shared SQP defaults do not change.

### Rust audit remediation: examples

- Add `application_xray_stored_data` (default 50000 rows), `data_to_model_to_solution_space`, `inspect_optimization_decisions`,
  `population_search`, `truss_movable_nodes`, and `application_uav_product_family` (needs `catalogue-io` and a caller-owned catalogue folder).
  Left out as low relevance: the ellipsoid and hollow-sphere geometry examples, the benchmark visualization examples,
  the two-variable car-crash score and point demos, and the truss bar-properties example.
- Tutorial 06 teaches steepest descent with a line search, as the Python lesson does.
- `LessonOptions::from_env_for` admits only the options that a lesson uses. Lessons without a plot reject `--output`.
- Tutorial 09 no longer checks a termination value that rejection sampling cannot return. Exhausted sampling raises an error.
- The UAV seed example takes its default constraint tolerance from `DEFAULT_CONSTRAINT_TOLERANCE`.

- Rename the analytic crash helper and record to `car_crash_good_geometry` and `CrashGoodGeometry`.
  Their region satisfies performance requirements; the model has no physical feasibility requirement.
  Remove the derived center seed. Callers choose their initial design independently.
  Preserve the force polygon and largest-box arithmetic.

### Observations and engineering applications

- Retain exact Bayesian selected-observation identity, optional newest-row fitting windows, productive model evidence,
  and requested fresh final qualification. Preserve historical best-feasible observations separately.
- Default point Bayesian searches to 100 acquisition starts with a fixed squared-exponential/constant GP family.
- Aggregate likelihood work and recovery counts from per-output GP diagnostics; preserve each output's optimizer and failure evidence.
- Add PCHIP continuous-area bar stiffness, explicit trapezoidal compliance, and independent validation studies.
- Add signed stable cycloid endpoint errors and analytic crash-region inscribed boxes.
- Add UAV seed qualification and native SQP repair with caller-owned catalogue data.
  Independently verify original deficits and bounds; do not infer acceptance from solver success.

## 2026-10-22

- Use explicit optional phase counts in the component tutorial after automatic phase planning was added.
- Explain the default sequential quadratic programming search in the compensation tutorial.
- Report unavailable component product measures explicitly when the initial geometry work limit prevents measurement.
- Add a public mapped beam mass recipe with explicit response selection, fixed residual scales, separate physical work, and optional deterministic response reuse.
- Plot the point tutorial's retained objective history against actual iteration coordinates, preserving record gaps.
- The global compensation example explicitly selects physical-violation recovery for initial and final evidence ranking.
- Add a native Bayesian point workflow with observed feasible incumbents and separate physical, fitting, and acquisition budgets.
- Retain optional fitting evidence and always report actual likelihood work and reduced-model fallback counts.
- Add an explicit native differential-evolution compensation adapter with optional local polishing, typed leaf-work limits, and owned witnesses.
- Package the shipped crash workbook and register its actual native evaluator in a headless default launcher. Keep desktop support optional.
- Declare the headless no-argument runtime contract in package metadata, including when optional desktop support is available.
- Add frictionless bead functional design, exact linear-segment time, cycloid endpoint solving, and independent refinement checks.

- Add native Rust tutorials for mapping, requirements, sampling, box and component solution spaces, and point optimization.
- Add native surrogate validation, multi-fidelity correction, compensation, batch sampling, and sequential boundary learning lessons.
- Add truss, constant-force crash, product-family, and X-Ray application examples.
- Add optional diagnostic retention and native SVG exports without a display.
- Document numerical domains, physical units, work limits, result signals, and known analytic references.
