# Local Rust qualification

`xtask` runs local quality assurance and retains command evidence.
It reads the current workspace through `cargo metadata`.
It does not read Git metadata or require a Git checkout.
It does not establish feature parity with DesignOptPy.

## Prepare the installed compiler

Use the existing compiler described in [PORTING.md](PORTING.md#local-toolchain).
Run these commands from the repository root in PowerShell.
They change the current process environment only.

```powershell
$env:PATH = (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:PATH
$env:CARGO_HOME = Join-Path $PWD '.cargo-home'
$qaBuild = Join-Path $PWD 'designoptrs/target'
cargo build --manifest-path designoptrs/Cargo.toml --package xtask --target-dir $qaBuild
if ($LASTEXITCODE -ne 0) { throw 'xtask build failed.' }
$qaLaunch = Join-Path $PWD ('.artifacts/' + (Get-Date -Format 'yyyy-MM-dd-HH-mm-ss') + '_qualification-runner')
New-Item -ItemType Directory -Path $qaLaunch | Out-Null
$qa = Join-Path $qaLaunch 'xtask.exe'
Copy-Item -LiteralPath (Join-Path $qaBuild 'debug/xtask.exe') -Destination $qa
```

The first command adds `%USERPROFILE%\.cargo\bin`, where the rustup installer puts `cargo`, to `PATH` for this process only.
If `cargo` is installed in another folder, put that folder on `PATH` instead.
`CARGO_HOME` selects `.cargo-home`, the repository-local registry cache, which Git ignores.
`xtask` gives the same folder to every Cargo command that it starts, so the launcher build and the checks share one cache.
`$qaBuild` is Cargo's default build folder `designoptrs/target`, which Git ignores.
`--target-dir` names it explicitly, so the copy command finds the new `xtask.exe` even when the environment sets `CARGO_TARGET_DIR`.

The runner uses `serde`, `serde_json`, `proc-macro2`, `syn`, `toml_edit`, and the Rust standard library.
Rust syntax parsing excludes comments and literals from source checks. TOML parsing reads lint and release settings.
It does not install a compiler, Python, or a graphical interface runtime.
The copied launcher runs outside the build directory.
Windows can then replace `debug/xtask.exe` during a concurrent or later Cargo build.
Do not run the build-directory executable during workspace qualification.
Wait for the copied launcher to exit before replacing or removing that launcher file.

## Run separate check groups

Use a new result directory for each invocation.
The parent directory must exist beneath this repository's `.artifacts` directory.
An existing result directory is an error. Earlier evidence remains intact.

```powershell
& $qa inventory --artifacts .artifacts/2026-10-22_native-inventory
& $qa test --artifacts .artifacts/2026-10-22_native-tests
& $qa static --artifacts .artifacts/2026-10-22_native-static
& $qa package --artifacts .artifacts/2026-10-22_native-package
```

`all` runs behavior tests, static checks, and package qualification in separate groups.
The behavior group runs current native Cargo binary targets with a headless runtime policy, each with its metadata-declared required features.
It passes the program arguments that the package metadata declares (see below): first the package opt-out list, then the list of the binary.
A binary without declared arguments runs without arguments.
A manual runtime policy requires an explicit runtime invocation.
Cargo metadata supplies binary targets. No tutorial or application list requires maintenance.
Use it after the current workspace reaches a coherent checkpoint.
Select a package during parallel implementation to avoid unrelated builds.

```powershell
& $qa test --package designopt-core --artifacts .artifacts/2026-10-22_core-tests
& $qa test --package designopt-examples --artifacts .artifacts/2026-10-22_native-lessons
& $qa all --continue-all --artifacts .artifacts/2026-10-22_native-qualification
```

Default behavior stops command execution after the first failure.
Later planned checks receive `not_run` status.
`--continue-all` runs later independent checks after failures.
Both policies return failure if any required command fails.
Metadata failure always stops selection because no valid package graph is available.

`--offline` prevents Cargo network access.
`--locked` requires an unchanged `Cargo.lock`.
Neither option is implicit. Cargo can update the local lockfile and repository-local dependency cache.
The runner passes `Cargo.toml` relative to its explicit workspace working directory.
This avoids Windows verbatim-path errors in Cargo package discovery.
Canonical paths still identify the workspace and restrict output folders.
`--cargo PATH` selects an existing Cargo executable. It does not install one.
Use `--manifest-path PATH` when running a copied executable against another source workspace.
This path must name the workspace-root `Cargo.toml`.

`--target-dir PATH` explicitly selects the Cargo build directory.
The JSON records the effective absolute path as `target_directory`.
Relative paths use the caller's current directory.
Without this option, each result folder uses its own `build` directory.
The runner ignores inherited `CARGO_TARGET_DIR` for this default.
This avoids using a build directory locked by a parent Cargo test process.

Use a short target path for deeply nested source snapshots on Windows.
Some Microsoft linker paths fail before Cargo can create an executable.
Run these commands after other Cargo commands using this target have finished:
Set `$snapshotManifest` to the extracted workspace manifest first.
Set `$snapshotResults` to a new folder beneath that snapshot's `.artifacts` folder.

```powershell
$shortTarget = Join-Path $PWD ('.artifacts/' + (Get-Date -Format 'yyyy-MM-dd') + '_snapshot-build')
& $qa test --manifest-path $snapshotManifest --artifacts $snapshotResults --target-dir $shortTarget --offline
```

The target folder name follows the pattern `.artifacts/<YYYY-MM-DD>_<purpose>`, with the current date and the purpose `snapshot-build`.
The runner creates the folder when it is missing.
The explicit target can be reused for sequential checks on the same day.
Keep it beneath `.artifacts`. Do not share a locked target with a parent Cargo process.
`.artifacts` is disposable. When the target folder was deleted, the next check builds everything again.

## Current source selection

`cargo metadata --format-version 1 --no-deps` supplies all workspace members.
The runner saves package names, targets, source paths, features, and declared dependencies.
It calculates workspace dependency relationships from dependency paths.
These include optional, development, build, and target-specific dependencies.
They are declared relationships, rather than a resolved external dependency graph.

No package count, source inventory, or dependency list requires manual maintenance.
The runner adds no coverage threshold, language parity inventory, or asset hash check.

The default `native` lane includes headless engines whose optional GUI dependencies are disabled by default.
It excludes Python bindings, development tools, and packages with active default GUI dependencies.
Package metadata can declare a lane explicitly:

```toml
[package.metadata.qualification]
lane = "development" # native, python, gui, development, or foreign
binary_runtime = "manual" # headless or manual; independent from feature availability
```

Without explicit metadata, a `python` feature or a `pyo3` or `numpy` dependency selects the Python lane.
A default-enabled `gui` feature or an active known graphical dependency selects the GUI lane.
An optional disabled GUI dependency preserves the native engine lane.
A package with a `gui` feature also supports the explicit GUI lane.
The JSON records its default `lane` and all `available_lanes`.
The recognized graphical dependencies are `eframe`, `egui`, `tauri`, `iced`, `gtk4`, and `winit`.
Other packages use the native lane.
Use explicit metadata for a runtime dependency that these markers do not identify.
The classifier is not a complete runtime dependency audit.

`binary_runtime = "headless"` declares that every binary runs headless with its declared opt-out arguments.
Such binaries run automatically in the native behavior group, even when the package offers an optional `gui` feature.
`binary_runtime = "manual"` keeps binary entry points out of automatic execution.
The inventory records the selected `binary_runtime` policy.
Without explicit metadata, known GUI-capable packages use manual execution. Other native packages use headless execution.
Use an explicit headless policy for lessons whose optional GUI requires a separate command-line flag.

A plain run of an example binary is made for a person: it saves its results and opens its figures.
Qualification therefore opts out explicitly. The package declares the opt-out arguments that every executed binary receives.
A study whose default run is very long also declares the arguments of its documented fast run:

```toml
[package.metadata.qualification]
binary_default_arguments = ["--no-save"]
binary_arguments = { application_continuous_area_stiffness = ["--fast-first-run"] }
```

The behavior group then runs `cargo run --bin NAME -- DEFAULT_ARGUMENTS BINARY_ARGUMENTS` for each binary.
For example, the continuous-area study receives `--no-save --fast-first-run`.
Each entry is a list of strings. A missing entry adds no argument.
The behavior group does not execute the default run of a binary with a fast-run entry. Run it explicitly when its full result matters.

Native selection rejects nonoptional workspace dependency paths into another lane.
It also rejects optional paths enabled by default package features.
It propagates declared workspace dependency feature requests and rejects active GUI or Python features and known runtime dependencies.
This check applies even when package metadata declares the native lane explicitly.
Dependency aliases do not hide the original `pyo3`, `numpy`, or graphical package names.
Default Cargo features stay enabled. The runner does not silently test a cheaper feature configuration.
Numerical native packages therefore qualify without loading the optional Python binding crate.

Optional lanes require explicit commands:

```powershell
& $qa test --lane python --artifacts .artifacts/2026-10-22_python-rust-tests
& $qa static --lane python --artifacts .artifacts/2026-10-22_python-rust-static
& $qa all --lane gui --artifacts .artifacts/2026-10-22_gui-rust-qualification
& $qa all --lane development --artifacts .artifacts/2026-10-22_development-qualification
```

The runner enables the matching `python` or `gui` package feature when present.
An empty lane fails with a diagnostic. It does not report successful qualification.
`--package NAME` selects exact current package names within the chosen lane.
A package without the selected lane causes a diagnostic.

The Python lane checks Rust binding compilation and Rust tests.
It does not build wheels, install Python packages, or test Python imports and callbacks.
Use the maintained Python qualification instructions for those checks.
The GUI lane checks Rust source and builds. It does not verify graphical interaction.
For example, `designopt-xray` belongs to both native and GUI qualification configurations.
Its default features build the headless engine. `--lane gui` enables `designopt-xray/gui` for GUI qualification.
Its manual binary runtime policy excludes automatic entry-point execution in both configurations.

### Foreign Rust qualification

Use the explicit `foreign` lane for `designopt-bridge` and `designopt-capi`.
All five commands accept this lane:

```powershell
& $qa inventory --lane foreign --artifacts .artifacts/2026-10-25_foreign-inventory
& $qa test --lane foreign --artifacts .artifacts/2026-10-25_foreign-rust-tests
& $qa static --lane foreign --artifacts .artifacts/2026-10-25_foreign-rust-static
& $qa package --lane foreign --artifacts .artifacts/2026-10-25_foreign-rust-package
& $qa all --lane foreign --continue-all --artifacts .artifacts/2026-10-25_foreign-rust-all
```

Use a fresh result directory for each invocation.
`--package NAME` restricts Cargo commands to current packages in this lane.
The foreign architecture checks still inspect both boundary packages and current workspace source.
Both boundary packages must exist and declare `lane = "foreign"`.
Native selection excludes them. Existing Python, GUI, and development behavior stays unchanged.
Foreign selection retains Cargo default features. It does not enable a feature named `foreign`.
Foreign behavior runs Cargo tests. It does not execute binary entry points automatically.
Package examples remain compile-only checks.

Every foreign command validates declared dependencies from current Cargo metadata.
The C API may depend only on the current safe bridge package.
It must declare that bridge as a normal, nonoptional workspace path dependency.
The bridge may declare these dependencies:
`designopt-core`, `designopt-point`, `designopt-sso`, `designopt-regions`, `designopt-surrogate`, `designopt-truss`,
`ndarray`, `nalgebra`, `rand`, `rand_chacha`, `serde`, and `serde_json`.
DesignOptRs crate dependencies must reference their current workspace paths.
These are architectural dependency choices. They are not an operation inventory.

Checks inspect aliases, optional dependencies, development dependencies, build dependencies, and target-specific dependencies.
Inactive declared edges also participate. Target conditions are not evaluated.
The reachable workspace graph must exclude Python, GUI, plotting, X-Ray, and application dependencies.
Known Python and GUI dependency names cannot hide behind aliases.
`designopt-io` remains permitted through numerical packages. Direct bridge access remains forbidden.
This check does not resolve or audit transitive registry dependencies.

Foreign static qualification adds one in-process source check before package static commands.
It requires `workspace.lints.rust.unsafe_code = "forbid"`.
Every workspace package except the C API must keep workspace lint inheritance.
The C API manifest must deny `unsafe_code` and `clippy::undocumented_unsafe_blocks`.
Discovered Rust `unsafe` tokens may occur only in `designopt-capi/src/ffi`.
Comments and string literals do not count as code tokens.
These checks preserve the numerical crates' unsafe prohibition.
They do not prove that an unsafe operation is correct.

The source check rejects an explicit release panic setting other than `unwind`.
An absent release panic setting retains Cargo's unwind default.
This check inspects workspace source settings. It does not establish the effective compiler environment.

The source check discovers `dopt_` function declarations from the actual C API header.
It recognizes current `DOPT_API` declarations with one return-type token and excludes function-pointer fields.
Unsupported declaration structures require checker review. A C compiler must check the full C syntax separately.
It compares those names with discovered direct Rust exports and current transport-macro exports.
It understands the current `export!` and `scalar_accessor!` forms and checks their forwarding structure.
Unsupported export macro structures, explicit `export_name`, and include-generated items require checker review.
No stored symbol count or per-operation list controls the comparison.
New exports, including `dopt_error_details`, enter the calculated sets automatically.
An empty set, duplicate name, or unequal set fails the check.
This checks source names. Separate compiler/link tests must check signatures and emitted symbols.

Strict foreign Clippy commands additionally deny `clippy::undocumented_unsafe_blocks` and `clippy::missing_safety_doc`.
Clippy checks unsafe documentation. Source text matching does not certify safety comments or pointer validity.

A successful foreign Cargo run qualifies the selected Rust commands only.
Run separate C++ compiler, header, link, and runtime tests.
Keep C++17 as the public minimum. Repeat C++ qualification in explicitly required C++17 and C++20 modes.
Use separate build directories, the same wrapper sources, and the same native library.
Compile the generator, current behavior sources, and examples. Run the behavior tests and examples in each mode.
Follow the [C++ standard qualification instructions](cpp/README.md#build-with-cmake) and retain each mode's compiler flags.
Run separate Julia precompile and runtime tests.
The runner invokes neither wrapper. It does not claim those tests ran.
No coverage threshold, language parity inventory, stored verification total, or asset hash requirement is added.

## What each group establishes

| Group | Commands | Evidence and limits |
| --- | --- | --- |
| Behavior | `cargo test --package NAME` | Runs default library, integration, binary, and documentation tests. Cargo determines available test targets. |
| Behavior | `cargo run --package NAME --bin TARGET` | Executes current native binaries with a headless runtime policy. Captures output and exit codes. |
| Static | `cargo fmt --package NAME -- --check` | Checks formatting without modifying source files. |
| Static | `cargo clippy --package NAME --all-targets -- -D warnings` | Checks selected package targets with warnings treated as errors. |
| Static | `cargo doc --package NAME --no-deps` | Builds package documentation with Rust documentation warnings treated as errors. |
| Package | `cargo package --package NAME --list --allow-dirty` | Records the package content list. Dirty worktrees are allowed; Git metadata is unnecessary. |
| Package | `cargo package --package NAME --no-verify --allow-dirty` | Creates archives only for packages without path dependencies. It does not compile extracted archives. |
| Package | `cargo build --package NAME --release` | Builds release artifacts from workspace source. |
| Package | `cargo build --package NAME --release --example TARGET [--features NAME/FEATURE,...]` | Builds each current example with its declared required features. It never executes them. |

Path dependencies can reference unpublished workspace packages.
Such packages receive content-listing and workspace release-build checks only.
The report explicitly records missing archive and isolated-build evidence.
Even a successful archive command does not qualify registry publication.
Cargo can reject package listings when dependency versions or package metadata are invalid.
The runner retains that failure rather than hiding it.

Cargo metadata supplies each example's `required-features` list.
The runner adds those features only to that example's build command.
The ordinary library release build retains the selected lane and its default features.
Featureless examples receive no additional feature argument.

Native required-feature requests must pass validation before compilation.
The runner first expands declared features and checks workspace dependency paths.
It then resolves full Cargo metadata for that request, including external package identities.
Feature expansion starts at the selected package and follows active dependency aliases and requested dependency features.
Renamed and transitive optional dependencies cannot hide known Python or GUI runtime markers.
Unrelated workspace roots do not supply the traversal's requested feature set.
The guard remains conservative about declared target conditions and does not prove arbitrary dependency runtime behavior.

An unsafe request receives failed command evidence with its planned arguments and a rejection reason.
No child process starts for that refused build, so its numeric exit code is unavailable.
Continue-all still runs independent examples. Fail-fast records later commands as not run.
Use an explicit optional runtime lane when an example requires GUI or Python support.
The runner never executes Cargo examples in any lane.

Cargo binary targets and Cargo example targets have different roles here.
Binary targets under `src/bin` can provide executable native lessons and applications.
The behavior group runs their main functions after the package's tests.
It passes the declared opt-out arguments. For `designopt-examples`, `--no-save` keeps every lesson from writing files or opening a viewer.
It does not pass `--diagnostics` or `--output`.
Each binary follows the selected failure policy and receives its own command evidence.
An unsuccessful binary exit makes the overall qualification fail.
Missing binary features fail the explicit Cargo run command.
Development and optional runtime lanes do not execute binary entry points automatically.
This avoids invoking argument-dependent development tools during their own qualification.
Packages with optional GUI support can declare headless binary defaults through the runtime policy.
Manual runtime policies preserve native library tests and builds while excluding binary entry-point execution.
The report records this runtime limit explicitly.
For X-Ray, the actual no-argument command requires a desktop build and otherwise returns an error.
Run its documented `--headless` command explicitly for numerical command-line work.
Run its documented GUI command explicitly to open a window.
The qualification runner does not infer command-line arguments from binary names.
Cargo example targets remain compile-only package checks.

Commands inherit the caller's installed toolchain and compiler environment.
Cargo, Rust compiler, rustfmt, Clippy, and Rust documentation tools must exist when required.
Missing products return failure with their command diagnostic.
No optional product is treated as successfully checked when absent.

## Retained results and process behavior

Each result folder contains `results.json` and separate command output logs.
Build products use that folder's `build` subdirectory by default.
`--target-dir PATH` selects a different build directory explicitly.
Every child receives repository-local `CARGO_HOME` and the effective build directory as `CARGO_TARGET_DIR`.
The JSON records that effective directory in `target_directory`.
The JSON records:

- The selected command, runtime lane, and failure policy.
- Start time and elapsed time in milliseconds.
- Current package metadata and declared workspace dependency relationships.
- Each executable, argument list, status, numeric exit code, and launch error.
- Separate stdout and stderr file paths for each executed command.
- Explicit qualification limits and the final overall status.

Exit code `0` means every required selected command passed.
Exit code `1` means a check or workspace selection failed.
Exit code `2` means input validation or evidence writing failed.
No numeric child exit code is available when validation refuses a build, process creation fails, or termination supplies no code.

The runner checkpoints JSON before and after each command.
An interrupted run can retain `running` status. This is incomplete evidence.
The runner does not impose a time limit or terminate process trees.
The coordinating task must enforce its external deadline.

Windows child processes use `CREATE_NO_WINDOW`.
The runner sets `MPLBACKEND=Agg`, `QT_QPA_PLATFORM=offscreen`, and `PYTHONDONTWRITEBYTECODE=1` for children.
It never runs Cargo example targets or opens a figure itself.
Automatically executed native binary entry points must not write files or require interaction when they receive their declared opt-out arguments.
A package whose binaries save files or open a viewer by default must declare that opt-out in `binary_default_arguments`.
Package tests and binaries remain responsible for their own process and graphical behavior.
No process-wide or persistent system environment is changed.

Source files are not snapshotted during a run.
Run qualification at a coherent checkpoint and retain results from that source state.
The separate launcher avoids executable replacement conflicts. It does not isolate concurrent source edits or Cargo lockfiles.
