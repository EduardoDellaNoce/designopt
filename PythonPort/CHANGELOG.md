# Changelog

## Unreleased

- Provide independently installable core, point, surrogate, solution-space optimization (SSO), truss, and
  X-Ray distributions, with `designopt` as the complete-family installer.
- Align documented numerical definitions and selected defaults: inactive
  requirements are neutral, distances use
  one pooled scale, Gaussian process (GP) predictions default to response uncertainty, learning
  avoids repeated evaluations by default, singleton grids use their midpoint,
  and singleton palettes use their first color.
- Repair simplex certificates and semidefinite quadratic programming (QP) directions on mixed coordinate
  scales, preserve accepted versus rejected line-search evidence, normalize
  constraint penalties, and report feasibility, convergence, budgets, actual
  evaluation rows, and useful completion separately from retained history.
- Make Bayesian success require the requested feasible objective threshold.
  Preserve usable budget-limited designs through a separate useful-completion
  flag, including when no iteration history is retained.
- Stabilize weighted scoring, classification, and regression metrics on extreme
  finite values and zero-weight rows.
  Report adjusted R-squared (R²) only when a model or caller supplies the predictor count.
- Repair compensation witness selection and cache evidence, fast-forward trusted
  ranges and validity channels, generated starts, workbook header choice,
  integer validation, and initial-time ordinary differential equation (ODE) queries.
- Align box/component trimming around full-product viable retention,
  deterministic geometry ties, normalized geometry convergence plus purity,
  hard total evaluation budgets with phase caps, and purity acceptance before
  consolidation trimming. Keep useful shape points limited to intermediate
  construction and expose unavailable custom-search evidence explicitly.
- Add bounded family enumeration, work controls, proof-aware infeasibility
  caches, immutable measure estimates, and accurate streaming and work-count evidence. A bounded search miss does not certify an infeasible intersection.
- Harden X-Ray snapshots, stale-result rejection, raw response and validity
  metadata, projection budgets, transactional exports, and worker lifecycle
  diagnostics. Background threads report residual callbacks honestly.
- Preserve caller-owned figures, axes, random generators, diaries, and files in
  plotting, batch, examples, and archive workflows. Test Windows archive link
  containment using unprivileged native junctions and hard links.
- Correct independent engineering and benchmark models, including truss scalar
  load-direction displacement and mechanism diagnostics, validated bead
  endpoints, Hartman constants, and the negative five-well Shekel band [-8,-5].
- Retain typed sample-major application programming interfaces (APIs), executable examples/tutorials, optional
  dependencies, native transparent solvers, surrogate families, and public
  array/geometry helpers in their owning distributions.
- Keep all qualification local: strict tests and coverage, lint and types,
  dependency contracts, documentation, security, supported runtime/dependency
  matrices, installed wheel/sdist checks, measured performance, and immutable evidence bound to the qualified source. Public publication remains a separate action.
- Make release tools own worker processes, retain cancellation and infrastructure
  evidence, protect verified inputs and contained bundles, and reject stale or
  concurrent preparation. Share workspace discovery and keep comparison lanes opt-in.
  Require measured performance populations and declare Pillow for image exports.
- Provide clear central placeholders for undecided public repository, support,
  and security-reporting destinations, with asset rights tracked separately.
