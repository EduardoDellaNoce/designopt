# Contributing

Read [`AGENTS.md`](../AGENTS.md) first. It holds the repository rules for language, documentation, tests,
quality assurance, and reports. This guide adds what is specific to DesignOptRs: the toolchain, the local checks,
the promotion of DesignOptPy behavior, and the release.

Refer to a DesignOptPy file in plain text, never with a Markdown link: give the path from the repository root and the
section name in quotation marks. Some checks copy only one implementation folder, and a link across folders breaks there.

## Prepare the installed compiler

DesignOptRs needs a current stable Rust toolchain and a platform linker. On Windows, use the `x86_64-pc-windows-msvc`
toolchain with the Microsoft C++ build tools. Local qualification uses Rust 1.99.1. No command here installs a toolchain.
Run these PowerShell commands from the repository root. They change only the current process:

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

The first line puts the rustup folder on `PATH`. If `cargo` is elsewhere, put that folder on `PATH` instead.
`.cargo-home` is a repository-local registry cache that Git ignores. `xtask` gives it to every Cargo command it starts.
The launcher is copied because Windows cannot replace a running executable:
a Cargo build during qualification would otherwise fail to write `debug/xtask.exe`.

## Local qualification

`xtask` is the local quality assurance runner. It reads the workspace through `cargo metadata`, so no package list,
source inventory, or dependency list needs manual upkeep, and it needs no Git metadata.
`xtask --help` lists every option. Give each run a new folder below `.artifacts`. An existing folder is an error,
so earlier evidence stays intact.

```powershell
& $qa test --artifacts .artifacts/2026-12-03_native-tests
& $qa test --package designopt-core --artifacts .artifacts/2026-12-03_core-tests
& $qa all --continue-all --artifacts .artifacts/2026-12-03_native-qualification
```

`inventory` saves the package metadata. `all` runs the `test`, `static`, and `package` groups, in that order.
The run stops at the first failure unless `--continue-all` is given. Both policies return failure if any check fails.
`--offline` and `--locked` are never implicit. Each result folder has its own `build` directory by default,
so a run never waits for a build directory that another Cargo process locks. `--target-dir` selects another one,
for example a short path when a deep Windows path makes the linker fail.

| Group | Commands | What it protects |
| --- | --- | --- |
| Behavior | `cargo test`, then `cargo run --bin NAME` for each headless binary | Library, integration, and documentation tests pass, and every headless lesson binary exits successfully. |
| Static | The repository policy in the runner process, then `cargo fmt -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo doc --no-deps` | The repository rules (layout, crate and PyPI names, README images, no deprecation shims, terminology; the module docs of `crates/xtask/src/repository.rs` list them), formatting, lints as errors, and documentation builds with broken intra-doc links as errors. |
| Package | `cargo package --list`, `cargo package` for crates without path dependencies, optimized builds | Cargo verifies publishable archives without path dependencies. Unpublished archives use `--no-verify`. The [release sequence](#release) also verifies crates with path dependencies. |

The static group checks local Markdown links and images inside DesignOptRs.
It checks heading fragments in Markdown targets and skips external URLs and paths outside DesignOptRs.

The opt-in Git hook `.githooks/pre-commit` runs `cargo fmt --check` for each package that the commit changes,
and the `static` group of the `xtask` package when a commit changes `designoptrs/`. That group runs the repository policy of the whole workspace.
Changes under `designoptrs/python/` or to `designoptrs/pyproject.toml` also run `ruff check python`.
The hook looks for Ruff in `designoptrs/.venv`, then on `PATH`, then in the offline `uvx` cache.
Run `uvx ruff --version` once to populate the cache if needed.
Turn the hook on once per clone with `git config core.hooksPath .githooks`.
The setting applies to every worktree of the clone, and each worktree runs its own copy of the hook.
The hook builds in `target` and reads the working tree.
It warns when a staged file also has unstaged changes.
The hook uses the repository's Cargo registry cache when present unless you set `CARGO_HOME`.
Build `xtask` once with the commands above before working offline.
After a failed check, the hook prints the report path if the runner wrote a report.
`git commit --no-verify` skips it once. It does not replace the lanes above.

Exit code `0` means every selected check passed, `1` means a check failed, and `2` means invalid input or a report
error. `results.json` records each command with its arguments, status, exit code, and log paths. A command after a
fail-fast stop has the status `not_run`, and a report left at `running` after an interruption is incomplete evidence.
An empty lane selection fails rather than passing. The runner sets
`MPLBACKEND=Agg` and `QT_QPA_PLATFORM=offscreen` for child processes. It sets no time limit, and it does not snapshot
the source, so run it at a coherent checkpoint.

After a test, static or package step fails, the runner prints a retry command with `--step`.
The exact label selects the failed step and its prerequisites. A partial pass covers only that selection.
The report records the label in `selected_step`. Each retry needs a new result folder.
Rebuild the runner before retrying a change to `xtask` itself.

### Lanes and package metadata

A lane is a set of packages that qualify together. The default `native` lane holds the headless engines.
The `python`, `gui`, `development`, and `foreign` lanes need `--lane NAME`, and the runner enables the matching
`python` or `gui` feature. Native selection rejects an active Python or GUI dependency, also behind an alias or an
enabled optional feature, so the numerical crates qualify without the optional bindings. Default features stay
enabled, so the runner never tests a cheaper configuration than users get. A package can declare its lane and the
arguments of its binaries:

```toml
[package.metadata.qualification]
lane = "development"             # native, python, gui, development, or foreign
binary_runtime = "manual"        # headless binaries run in the behavior group; manual ones never do
binary_default_arguments = ["--no-save"]
binary_arguments = { application_continuous_area_stiffness = ["--fast-first-run"] }
```

A plain example run is made for a person: it saves results and opens figures. The behavior group therefore passes
`binary_default_arguments` to every binary, then the binary's own `binary_arguments`, such as a fast run of a long
study. A binary that writes files or needs interaction with these arguments is a defect.

The Python lane checks the Rust binding only. Also build and test the `designoptrs` package as
[Build the Python package](#build-the-python-package) describes.
The GUI lane checks builds, not graphical interaction.
The lanes test `designopt-plotting` without its raster features. After a change to GIF or PNG export, run
`cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo doc --no-deps` with
`-p designopt-plotting --features gif-export,figure-export`.

### Foreign Rust qualification

The `foreign` lane holds `designopt-bridge` and `designopt-capi`. Every command accepts it:

```powershell
& $qa all --lane foreign --continue-all --artifacts .artifacts/2026-12-03_foreign-rust-all
```

The lane adds architecture checks that keep the C interface small and safe:

- The C API may depend only on the bridge. Neither may reach Python, GUI, plotting, X-Ray, or application crates,
  also through aliases or optional, development, build, or target-specific dependencies.
- The workspace forbids `unsafe` code. Only `designopt-capi/src/ffi` may hold it, and Clippy denies undocumented
  unsafe blocks there. The checks do not prove that an unsafe operation is correct.
- The release profile must keep `panic = "unwind"`, because the C API catches panics at the boundary.
- The `dopt_` declarations of the C header must equal the Rust exports. Both sets are computed from the source.

These checks cover Rust only. Also [test the C++ interface](#test-the-c-interface) and
[test the Julia package](#test-the-julia-package).

### Build the Python package

Create an isolated Python environment and install `maturin` and `numpy` in it. From `designoptrs`:

```powershell
maturin develop --manifest-path crates/designopt-python/Cargo.toml --features python
python -m unittest discover -s python/tests -v
uvx ruff check python
```

`maturin build` creates an installable wheel instead. Both commands use the optimized release profile, which
`pyproject.toml` selects, because every numerical call from Python runs in this extension. Add `--profile dev` for a
faster build while you change the bindings; numerical calls then run many times slower. Set `RUSTFLAGS` to
`-C target-cpu=native` for a build that uses every vector instruction of the build processor. Do not distribute that
wheel: it fails on processors without those instructions, and its seeded results can differ in the last digits.
Ruff checks annotations, public docstrings, and indentation with the rules in [pyproject.toml](pyproject.toml).
[compare_trim.py](python/qualification/compare_trim.py) optionally compares box trimming with DesignOptPy.

Run the [Python lessons](python/examples/README.md) separately against the installed package.
From `designoptrs`, run `python python/qualification/run_examples.py`.

For release qualification, build the source distribution from a Git checkout.
Maturin includes the tracked workspace members because `Cargo.lock` covers all of them.
Stage new source files before this check. From `designoptrs`, cache the dependencies and run the offline check.

```powershell
cargo fetch --locked
python python/qualification/check_sdist.py
```

The check extracts the archive, compares its lockfile with the workspace copy, and runs locked Cargo metadata.
It then builds a locked wheel from the extracted sources without installing it.

### Test the C++ interface

Build `designopt-capi` in release mode first. This loop builds and tests the [C++ interface](cpp/README.md) in C++17
and C++20 modes against the same native library, from the repository root on Windows:

```powershell
$designoptCmakeRoot = Join-Path $PWD ('.artifacts/' + (Get-Date -Format 'yyyy-MM-dd-HH-mm-ss') + '_cpp-standards-qualification')
foreach ($designoptStandard in @(17, 20)) {
    $designoptCmakeOutput = Join-Path $designoptCmakeRoot "cpp$designoptStandard"
    New-Item -ItemType Directory -Path $designoptCmakeOutput -ErrorAction Stop | Out-Null
    Write-Host "Configure and build C++$designoptStandard."
    cmake -S designoptrs/cpp -B $designoptCmakeOutput `
        "-DCMAKE_CXX_STANDARD=$designoptStandard" "-DCMAKE_CXX_STANDARD_REQUIRED=ON" `
        "-DDESIGNOPT_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll.lib" `
        "-DDESIGNOPT_RUNTIME_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll" `
        "-DDESIGNOPT_CPP_BUILD_TESTS=ON" `
        1> "$designoptCmakeOutput/configure.stdout.log" 2> "$designoptCmakeOutput/configure.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard configuration failed." }
    cmake --build $designoptCmakeOutput --config Release `
        1> "$designoptCmakeOutput/build.stdout.log" 2> "$designoptCmakeOutput/build.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard compilation failed." }
    Write-Host "Run C++$designoptStandard behavior tests."
    ctest --test-dir $designoptCmakeOutput -C Release --output-on-failure `
        1> "$designoptCmakeOutput/behavior.stdout.log" 2> "$designoptCmakeOutput/behavior.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard behavior tests failed." }
    Write-Host "Run C++$designoptStandard lessons."
    cmake --build $designoptCmakeOutput --config Release --target designopt_check_examples
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard lessons failed." }
}
```

`CMAKE_CXX_STANDARD_REQUIRED` makes configuration fail when the compiler cannot provide the requested mode.
CMake discovers `tests/test_*.cpp` automatically and keeps plain `assert` active in every configuration.
The separate lesson target discovers [example programs](cpp/examples/README.md) recursively.
Each source file needs a unique stem. Local qualification uses MSVC 14.51.

### Test the Julia package

Run the suite in a copy under `.artifacts`, because `Pkg` can write `Project.toml` and `Manifest.toml`.
Use two Julia threads, which the owner-thread tests need. From the repository root:

```powershell
$juliaQualificationName = [DateTime]::Now.ToString('yyyy-MM-dd-HH-mm-ss') + '_julia-package-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$juliaQualificationRoot = Join-Path (Join-Path (Get-Location).Path '.artifacts') $juliaQualificationName
New-Item -ItemType Directory -Path $juliaQualificationRoot -ErrorAction Stop | Out-Null
$juliaPackageCopy = Join-Path $juliaQualificationRoot 'DesignOptRsWrapper'
Copy-Item -LiteralPath 'designoptrs/julia/DesignOptRsWrapper' -Destination $juliaPackageCopy -Recurse -ErrorAction Stop
$juliaQualifiedLibrary = (Resolve-Path -LiteralPath 'designoptrs/target/release/designopt_c.dll' -ErrorAction Stop).Path
$juliaPreviousThreads = [Environment]::GetEnvironmentVariable('JULIA_NUM_THREADS', 'Process')
$juliaPreviousLibrary = [Environment]::GetEnvironmentVariable('DESIGNOPTRS_LIBRARY', 'Process')
try {
    $env:JULIA_NUM_THREADS = '2'
    $env:DESIGNOPTRS_LIBRARY = $juliaQualifiedLibrary
    julia --startup-file=no --history-file=no --threads=2 "--project=$juliaPackageCopy" -e 'using Pkg; Pkg.test()' `
        1> (Join-Path $juliaQualificationRoot 'stdout.log') 2> (Join-Path $juliaQualificationRoot 'stderr.log')
    if ($LASTEXITCODE -ne 0) { throw "Julia package qualification failed. Read logs in $juliaQualificationRoot." }
    julia --startup-file=no --history-file=no "--project=$juliaPackageCopy" "$juliaPackageCopy/test/run_examples.jl"
    if ($LASTEXITCODE -ne 0) { throw "Julia lessons failed." }
} finally {
    [Environment]::SetEnvironmentVariable('JULIA_NUM_THREADS', $juliaPreviousThreads, 'Process')
    [Environment]::SetEnvironmentVariable('DESIGNOPTRS_LIBRARY', $juliaPreviousLibrary, 'Process')
}
```

The full suite requires every family test file and fails with the name of a missing one.
`DESIGNOPT_JULIA_FOUNDATION_ONLY=1` runs only the transport checks, for an explicitly partial run.
Local qualification uses Julia 1.13.2.

## Native code rules

- The ndarray `s!` macro conflicts with the workspace `unsafe_code = "forbid"` lint. Slice with `slice_axis`,
  `slice_axis_mut`, `Axis`, and `Slice`.
- Prepare a new crate outside the `crates/*` glob, and move it in when it is complete. A half-written member breaks
  every workspace build. Keep the workspace lint settings in such a staging copy.
- Follow the [native conventions](README.md#conventions): one sample per row, `f64`, `None` for unavailable
  values, and `log` records instead of printing in library crates.

## DesignOptPy is the reference

DesignOptPy is the reference for learning, research, and experimentation. DesignOptRs is the stable, fast
implementation. DesignOptRs holds no numerical capability, option, result field, or result signal that DesignOptPy
lacks. A result signal is a value that tells the caller what happened, such as a status, a flag, or a stop reason.
Performance work that keeps the results, the language interfaces, and the lessons of `designopt-examples` are exempt.

The reason is one place to settle each contract. Research changes contracts often, and DesignOptPy carries that cost
alone until a behavior is settled. An item that exists only in DesignOptRs has no reference, so no test can show that
the implementations agree on it.

A **promotion** moves one confirmed DesignOptPy behavior into the DesignOptRs library crate that owns its domain.
A **counterpart** is the public DesignOptRs item with the same behavior under the shared names. A **marker** is the
DesignOptPy text that labels an item Not yet in DesignOptRs or Python only.
`designoptpy/CONTRIBUTING.md`, section "Stability labels and promotion", gives its format.
DesignOptRs documentation carries no label.

## Promote a DesignOptPy behavior

### A confirmed behavior

A behavior is confirmed when it is merged, documented, and passes the full DesignOptPy local checks, has no open
defect or planned interface change, has final shared names, and a maintainer selected it.
A port of an unsettled behavior copies its defects. Every later fix must then reach both implementations and every interface.

### Steps

1. Start from a commit that contains the confirmed behavior. This commit is the promotion base.
2. Take the shared names from DesignOptPy (see [Shared names](#shared-names)).
3. Write the reference vectors from DesignOptPy at the promotion base (see [Reference vectors](#reference-vectors)).
4. Implement the behavior natively in the owning crate. Keep the whole contract: options, defaults, validation,
   outputs, result signals, unavailable values, and edge cases. Do not call Python.
5. Test it. One test reads each vector file, and behavior tests cover the validation errors. Native ChaCha8 seeds do
   not reproduce NumPy draws, so test random behavior through invariants with a fixed seed.
6. If the port shows a DesignOptPy defect or an unclear contract, stop. Fix DesignOptPy first, write the vectors
   again, then continue. A fix only in DesignOptRs would make DesignOptRs the reference for that behavior.
7. Document the new public items and add one entry under `## Unreleased` in [CHANGELOG.md](CHANGELOG.md).
8. Expose the behavior in the interfaces that already expose its domain (see the [C++ guide](cpp/README.md)
   and the [Julia guide](julia/DesignOptRsWrapper/README.md)).
   A new option of an exposed function must reach that interface. Interface tests check only that values reach the
   native code and come back. The exposure can follow in a later change.
9. In the same change as steps 4 and 5, remove the DesignOptPy marker, because the marker states that no counterpart exists.
10. Run `uv run python run_local_quality_checks.py` from `designoptpy`, `& $qa test` and `& $qa static` (each with a new `--artifacts` folder) for each
    changed crate, and the lane of each changed interface.

### Reference vectors

A reference vector file is a small JSON file with deterministic inputs and the expected DesignOptPy outputs of one
behavior. Native tests read it, so DesignOptRs keeps the behavior without a Python runtime.

- Write it with a short script that calls the public DesignOptPy functions. Run the script in `.artifacts` and do
  not commit it, so the DesignOptRs tree does not depend on the DesignOptPy sources.
- Use one JSON object with `description` and `cases`. The description names the functions, the behavior, and the
  tolerance. Each case uses the DesignOptPy argument and field names. Include the edge and error cases.
- Write strict JSON with `json.dumps(..., allow_nan=False)`. Encode NaN and infinity as
  `{"state": "nonfinite", "value": "nan"}` (or `"positive_infinity"`, `"negative_infinity"`), and `None` as
  `{"state": "unavailable"}`. Strict readers such as `serde_json` reject a bare `NaN`.
- Put the file at `crates/<crate>/tests/data/reference-vectors/<behavior-name>.json`. Add an entry to the
  crate's `SOURCE-LICENSE.txt` with the producing functions and the test that reads the file.
- Enable the `float_roundtrip` feature of the `serde_json` development dependency, as
  `crates/designopt-regions/Cargo.toml` does. The default parser can read a value one unit in the last place off.

Compare counts, indices, Booleans, text, and order exactly. For floats, use the tightest tolerance that the arithmetic
supports, for example a relative `1e-12` when both implementations evaluate the same formula: math libraries can round
`exp` and similar functions differently in the last places. Cancellation, long accumulations, and underflow break
relative bounds. Use an absolute tolerance scaled to the terms there, and state the reason in the description.
Random behavior has no reference vector, because no fixed output can agree across random generators.

### Shared names

DesignOptPy names are the reference: options, option values, result fields, status values, and the keys of shared
file formats. Field names follow the component, so point optimization keeps `max_iterations` and solution spaces keep
`maximum_iterations`. A choice is an enum whose `as_str()` and serde name equal the DesignOptPy value. Check the set at
compile time with `designopt_core::assert_choice_names!`. Rename a wrong name in DesignOptPy first, without an alias.
One spelling lets one table, workbook, or saved record mean the same thing in both implementations.

## Change a promoted behavior

A contract change of a stable item lands in both implementations in one change: change DesignOptPy, write the
affected vectors again, make DesignOptRs match, then update the interfaces. Add a behavior test in each language
that fails without the change, and a changelog entry in each implementation. Without the new vectors, the DesignOptRs
tests still pass but no longer protect the DesignOptPy behavior. Removing a counterpart restores the marker and
needs a maintainer decision.

## Release

1. Prepare the Python distributions in step 1 of `designoptpy/CONTRIBUTING.md`, section "Versions and releases".
   Set the new version in `[workspace.package]` and in the `version` of each internal dependency entry of
   [Cargo.toml](Cargo.toml) and the crate manifests, and in [pyproject.toml](pyproject.toml) for the `designoptrs`
   Python package. crates.io needs a version on every path dependency.
2. Rename the `## Unreleased` heading of [CHANGELOG.md](CHANGELOG.md) to `## <version> - <date>`.
3. Use the same clean commit for all checks. Follow [Prepare the installed compiler](#prepare-the-installed-compiler).
   From the repository root, check the lock and the publication candidate before the lessons.
   The dry run must compile the extracted publishable crates, including those with workspace dependencies.

   ```powershell
   $target = Join-Path $qaLaunch 'build'
   cargo publish --manifest-path designoptrs/Cargo.toml --workspace --dry-run --locked --target-dir $target
   if ($LASTEXITCODE -ne 0) { throw 'Publication dry run failed.' }
   ```

4. Run only the three qualification commands in step 2 of `designoptpy/CONTRIBUTING.md`, section "Versions and releases".
   Run the Rust lanes below in sequence. One shared target lets Cargo reuse compatible builds without lock contention.
   Each command prints the plan and records its own results. No result from another run counts as a pass.

   ```powershell
   foreach ($lane in 'development', 'native', 'gui', 'python', 'foreign') {
       & $qa all --locked --lane $lane --target-dir $target --artifacts (Join-Path $qaLaunch $lane)
       if ($LASTEXITCODE -ne 0) { throw "$lane qualification failed." }
   }
   ```

5. [Build and test the Python package](#build-the-python-package), including the wheel from the source distribution.
   [Test C++](#test-the-c-interface) and [test Julia](#test-the-julia-package) against the release library in
   `$target/release`. Use that path in place of `designoptrs/target/release` in the interface commands.
6. Publish the library crates with `cargo publish -p <crate>`, dependencies first, starting with `designopt-core`.
   `designopt-examples`, `designopt-python`, and `xtask` declare `publish = false`.
7. Push a tag `v<version>`. The workflow `.github/workflows/release.yml` builds the `designoptrs` wheels for
   CPython 3.11 to 3.14 and the source archive, and uploads them to PyPI with the DesignOptPy distributions.

### Exhaustive lesson builds

The native lane runs each headless lesson once. Both native and GUI lanes keep their tests.
The package group uses `cargo check --release --bins` for the unpublished lessons.
It links the lesson named by `release_binary` in [the lesson manifest](examples/Cargo.toml) in both configurations.
That lesson calls the native X-Ray window with the GUI feature.
Cargo still builds the shipped libraries, bindings and Cargo example targets in release mode.
The report lists the other binaries in `omitted_release_links`.
An optimization or link failure specific to one of them can escape this check.
To link every lesson before publishing, run these additional commands after step 4.

```powershell
foreach ($lane in 'native', 'gui') {
    & $qa package --locked --lane $lane --package designopt-examples --exhaustive --target-dir $target --artifacts (Join-Path $qaLaunch "exhaustive-$lane")
    if ($LASTEXITCODE -ne 0) { throw "$lane lesson builds failed." }
}
```
