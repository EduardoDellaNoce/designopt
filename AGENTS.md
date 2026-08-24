# Structure and helpers
- Keep the repository root free of new subdirectories. Unless the user
  explicitly requests a new top-level folder, place new files within an
  existing owning directory.
- Avoid generic helper packages and duplicate utilities. Search first; keep
  broadly reusable validators in one shared place, updating callers and
  tests.
- Treat extraction as production work: every new helper needs the full
  repository-style help/license header and focused independent tests.

# Documentation
- Verify documentation against the implementation instead of shortening it.
- Document new test files and test functions to the same standard as production
  functions.

# Behavior and refactoring
- Preserve behavior and semantic signals while refactoring. Preserve existing
  defaults. If documentation and behavior conflict and the intended contract
  is unclear, ask before changing behavior.
- Console-aware orchestrators may call smaller, silent helpers that can be 
  tested without side effects.
- Give each helper one scoped options structure containing only what it needs;
  do not also pass duplicate standalone options or values. Build invariant
  option structures outside loops.
- Check obvious counterpart paths before finishing a change, especially
  box/component, objective/constraint, and exploration/consolidation flows.

# Tests, figures, and paths
- All project QA and CI-equivalent qualification is executed locally. Do not
  add or restore GitLab CI, GitHub Actions, or another hosted CI workflow for
  this repository. Use the relevant local check lanes, retaining their
  evidence below the ignored `artifacts` directory.
- Add meaningful regression tests for changed behavior and direct tests for
  extracted helpers. Do not name test functions so they can shadow production
  functions.
- Do not change global plotting defaults. Apply formatting to the specific figure,
  axes, and legend; keep automated figures invisible and clean them up.
