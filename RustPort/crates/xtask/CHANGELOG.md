# Qualification runner changes

## 2026-10-24

- Pass the workspace-relative manifest to Cargo from the explicit workspace working directory.
  This prevents Windows verbatim paths from dropping source files during package discovery.
  Keep canonical paths for workspace identity and artifact containment checks.

## 2026-10-23

- Build each Cargo example with its metadata-declared required features. Keep ordinary library release controls unchanged.
- Validate native example feature requests before compilation. Follow dependency aliases and resolved external dependency identities.
- Reject active GUI and Python markers, including renamed or transitive optional dependencies and native metadata overrides.
- Record refused builds without a fabricated child exit code. Preserve continued checking and fail-fast behavior.

## 0.1.0 — 2026-10-22

- Add dynamic package and declared dependency discovery through Cargo metadata.
- Separate behavior tests, static checks, and package qualification.
- Retain command output, elapsed time, exit codes, and a JSON result file.
- Default to native packages and fail on the first failed command.
- Add explicit Python, graphical interface, and development lanes.
- Add continued checking after failures without changing the failed result.
- Discover and run current native Cargo binary entry points during behavior qualification.
- Run native lessons without arguments and retain each binary's output and exit code.
- Keep headless engines with disabled optional GUI dependencies in native qualification.
- Expose both native and GUI configurations for packages with an optional `gui` feature.
- Enable optional GUI features only in the explicit GUI lane and keep GUI-capable runtime binaries unexecuted.
- Reject GUI feature activation through native workspace dependency paths.
- Document copied launcher execution outside the build directory to avoid Windows executable replacement conflicts.
- Add an explicit headless or manual binary runtime policy, independent from optional GUI feature availability.
- Add an explicit Cargo target directory override for short Windows snapshot build paths. Keep the isolated default and record the effective directory.
