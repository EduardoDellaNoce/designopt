# Changelog

## Unreleased

- Add named, immutable stored observations and data-only two-variable projections.
  Retain original row indices, unequal or empty panels, and zero evaluator/sampler work.
  Store the full source in version 4 portable sessions and validate imported row provenance.
- Add observed-only box trimming with reduced passes and a 200-pass default cap.
  Preserve native greedy trimming arithmetic and report actual row and search-completeness evidence.
  Unsampled designs remain untested. The operation does not install bounds implicitly.
- Read and write real `Stored Samples` workbook columns with exact names and optional physical responses.
  Keep native structural limits on every loaded sheet; data replacement does not bypass file preflight.
- Remove the constant `hard_deadline_enforced` field from projection and optimization plans.
  Add projection `source_mode` and `per_pair_counts`. Deadline behavior remains cooperative.

### Request admission and evidence

- Keep configurations editable above request admission.
  Limit each projection request to two million total samples before worker submission.
- Retain raw normalized primary deficits. Apply activation only to performance decisions and keep physical deficits mandatory.
  Remove duplicate raw-deficit fields without aliases.
- Add exact projection work plans, capped optimization row bounds, typed numeric channel bytes, and complete in-memory batch metadata.
- Move portable sessions to schema 3 and reject older schemas.
  Preserve portable availability declarations without serializing opaque callback objects.

### Independent resource controls

- Reduce XRayResourceLimits to its cooperative deadline, defaulting to one hour.
  Remove execution, output-byte, and per-panel sample caps without aliases.
- Add separate 200 MiB portable-session input limits and use ArchiveLimits for diagnostic readers.
  Keep workbook input limits and failed-bundle cleanup independent.
- Retain four-panel default pagination and explicit cooperative-deadline documentation.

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
