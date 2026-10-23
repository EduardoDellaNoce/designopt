# Changelog

## Worker completion — 2026-10-23

- Add `JobCompletion` and `XRayWorker::poll_completion` with independent job and final-progress results.
- Capture final counts and elapsed time in the worker, excluding delayed polling time.
- Preserve actual returned work after cancellation, evaluator errors, and caught evaluator panics.
- Keep result-only `poll` behavior and worker ownership until the finished thread is joined.
- Report unavailable final progress explicitly after progress-lock or uncaught shutdown failures.

## Continuation — 2026-10-22

- Add selectable projection samplers, versioned numerical options, and native uniform and Latin-hypercube policies.
- Validate all returned sample rows, coordinates, and mixed projection/solution bounds before model work.
- Preserve actual sampler calls and optional predictor work without replacing unavailable counts with zero.
- Preserve numerical currentness, selection, and exports after display-only edits. Render current labels and colors.
- Add optional live evaluator/sampler input declarations, explicit verification status, and input-aware snapshot factories.
- Exclude undeclared counters and caches from numerical freshness. Detect declared coefficient and signed-zero changes.
- Extend cooperative deadline checks to sampler and configuration-observer returns while preserving worker ownership.
- Version portable sessions as schema 2. Preserve producing declarations and mark detached observations unverifiable.
- Retain historical evidence when read-time resource limits differ. Preserve input stamps in native diagnostic archives.

## 0.1.0 — 2026-10-22

- Add a standalone Rust Box X-Ray domain, session, projection, and box SSO workflow.
- Add native mutable measure and deficit evaluator adapters and a typed compiled-model registry.
- Preserve two-variable design-space sampling and other-variable solution-box sampling.
- Preserve raw measures, effective and raw deficits, requirement labels, rejection signals, and seeded provenance.
- Add configuration freshness checks, cached nearest-sample selection, and atomic result commits.
- Add one-worker background execution with cooperative cancellation, deadlines, and actual progress counts.
- Add native CSV, colored SVG, versioned JSON session, and workbook configuration import/export.
- Add optional egui/eframe desktop controls and window-free rendering qualification.
- Add the compiled three-variable sphere/sum demo and command-line launcher.
- Accept shipped crash-workbook monitor and maximum-column options with native monitor planning and responsive grid layout.
- Add exact retained SSO diagnostic archives, explicit unavailable fields, historical provenance, and overwrite refusal.
- State limits for hidden model state, in-process cancellation, workbook formatting, and portable optimization diagnostics.
