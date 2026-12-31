//! Run the local quality assurance of the DesignOptRs workspace without reading Git metadata.
//!
//! Each package belongs to one qualification lane (native, python, gui, development, or foreign), which selects
//! the features and checks that apply to it. The `gui` lane holds the graphical user interface (GUI) packages.
//! Cargo metadata supplies the package names, source targets, and declared dependencies, so a new package or
//! binary needs no edit here. `xtask --help` lists the commands, and `CONTRIBUTING.md` shows how to build and run
//! the runner.
//! Each run writes the output and status of every check to a new folder below `.artifacts`. A pass covers only
//! the executed checks on the source state of that run.

mod foreign;
mod repository;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const HELP: &str = "Local Rust qualification

Usage: xtask <inventory|test|static|package|all> --artifacts <directory> [options]

Commands:
  inventory       Save Cargo package, target, feature, and dependency metadata.
  test            Run behavior tests and native binary entry points.
  static          Check the repository policy, formatting, Clippy warnings, and Rust documentation.
  package         Check package contents, eligible archives, and optimized builds.
  all             Run test, static, and package lanes separately, in that order.

Options:
  --artifacts PATH     Required new folder beneath the repository .artifacts folder.
  --manifest-path PATH Workspace Cargo.toml (default: this source workspace).
  --target-dir PATH    Explicit Cargo build directory; useful for short snapshot paths.
  --package NAME       Select an exact workspace package; repeat for more packages.
  --step LABEL         Run only this exact test, static, or package step and its prerequisites.
  --lane NAME          native (default), python, gui, development, or foreign.
  --exhaustive         Link all lesson binaries in release mode with package or all.
  --fail-fast          Stop after the first failed command (default).
  --continue-all       Continue independent checks after failures; still exit with failure.
  --offline            Disallow Cargo network access.
  --locked             Require an unchanged Cargo.lock.
  --cargo PATH         Cargo executable (default: CARGO, or cargo on PATH).
  -h, --help           Print this help.

Native selection excludes optional runtime and development packages.
Python and GUI lanes activate matching python or gui features when present.
Foreign checks cover Rust only. C++ and Julia require separate compiler and runtime tests.
Native binaries with a headless runtime policy run with the arguments that package
metadata declares: first the package-level opt-out list (binary_default_arguments),
such as --no-save, then the list of the binary (binary_arguments), such as a fast run.
Unknown GUI-capable binary runtimes require explicit invocation.
Cargo example targets are compiled, never executed. For unpublished lessons with a
release_binary, package checks every binary and links the representative in release mode.
After a test, static, or package step fails, xtask suggests a partial retry when it can quote the command safely.
The label includes the package name when present. A partial pass covers only the selected step.
No toolchain is installed.
Exit codes: 0 = selected checks passed; 1 = a check failed; 2 = invalid input or report error.
";

#[derive(Debug)]
struct Options {
    action: String,
    artifacts: PathBuf,
    manifest: PathBuf,
    target: Option<PathBuf>,
    packages: BTreeSet<String>,
    step: Option<String>,
    lane: String,
    exhaustive: bool,
    continue_all: bool,
    offline: bool,
    locked: bool,
    cargo: String,
}

impl Options {
    /// A named retry selects one check within its group. Metadata validation always runs first.
    fn selects_step(&self, label: &str) -> bool {
        self.step
            .as_deref()
            .is_none_or(|selected| selected == label)
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct Dependency {
    name: String,
    rename: Option<String>,
    path: Option<PathBuf>,
    kind: Option<String>,
    optional: bool,
    uses_default_features: bool,
    features: Vec<String>,
    target: Option<String>,
    req: String,
}

#[derive(Clone, Deserialize, Serialize)]
struct Target {
    name: String,
    kind: Vec<String>,
    src_path: PathBuf,
    #[serde(default, rename = "required-features")]
    required_features: Vec<String>,
    test: bool,
    doctest: bool,
}

#[derive(Clone, Deserialize, Serialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    manifest_path: PathBuf,
    dependencies: Vec<Dependency>,
    targets: Vec<Target>,
    features: BTreeMap<String, Vec<String>>,
    metadata: serde_json::Value,
    /// Registries that may receive the package: None for any registry, empty for none (`publish = false`).
    #[serde(default)]
    publish: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    workspace_members: Vec<String>,
    packages: Vec<Package>,
    resolve: Option<Resolution>,
}

#[derive(Deserialize)]
struct Resolution {
    nodes: Vec<ResolvedPackage>,
}

#[derive(Deserialize)]
struct ResolvedPackage {
    id: String,
    deps: Vec<ResolvedDependency>,
}

#[derive(Deserialize)]
struct ResolvedDependency {
    name: String,
    pkg: String,
}

#[derive(Serialize)]
struct PackageInventory {
    #[serde(flatten)]
    package: Package,
    lane: String,
    available_lanes: Vec<String>,
    binary_runtime: String,
    workspace_dependencies: Vec<String>,
}

struct CargoCheck<'a> {
    package: &'a Package,
    label: String,
    arguments: Vec<String>,
    required_features: &'a [String],
}

#[derive(Serialize)]
struct Step {
    group: String,
    label: String,
    program: String,
    arguments: Vec<String>,
    status: String,
    exit_code: Option<i32>,
    error: Option<String>,
    elapsed_ms: u128,
    stdout: PathBuf,
    stderr: PathBuf,
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    status: String,
    action: String,
    lane: String,
    failure_policy: String,
    started_unix_ms: u128,
    elapsed_ms: u128,
    workspace_root: PathBuf,
    cargo_home: PathBuf,
    target_directory: PathBuf,
    selected_packages: Vec<String>,
    omitted_release_links: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_step: Option<String>,
    packages: Vec<PackageInventory>,
    limitations: Vec<String>,
    error: Option<String>,
    steps: Vec<Step>,
    #[serde(skip_serializing_if = "Option::is_none")]
    foreign_source: Option<foreign::SourceInventory>,
}

struct Runner {
    options: Options,
    report: Report,
    started: Instant,
    stopped: bool,
}

/// Parse the command line, run the selected checks, and return the exit code that `HELP` documents.
fn main() -> ExitCode {
    let arguments: Vec<String> = env::args().skip(1).collect();
    if arguments
        .iter()
        .any(|value| value == "--help" || value == "-h")
    {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    match parse_options(arguments).and_then(run) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("xtask: {error}");
            ExitCode::from(2)
        }
    }
}

/// Parse the command-line arguments into [`Options`]. Relative paths stay relative to the current directory.
fn parse_options(arguments: Vec<String>) -> Result<Options, String> {
    let mut values = arguments.into_iter();
    let action = values.next().ok_or_else(|| HELP.to_owned())?;
    if !["inventory", "test", "static", "package", "all"].contains(&action.as_str()) {
        return Err(format!("unknown command {action:?}; use --help"));
    }
    let mut options = Options {
        action,
        artifacts: PathBuf::new(),
        manifest: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml"),
        target: None,
        packages: BTreeSet::new(),
        step: None,
        lane: "native".to_owned(),
        exhaustive: false,
        continue_all: false,
        offline: false,
        locked: false,
        cargo: env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()),
    };
    let mut failure_policy = None;
    while let Some(argument) = values.next() {
        match argument.as_str() {
            "--artifacts" | "--manifest-path" | "--target-dir" | "--package" | "--lane"
            | "--cargo" | "--step" => {
                let value = values
                    .next()
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| format!("{argument} requires a value"))?;
                match argument.as_str() {
                    "--artifacts" => options.artifacts = PathBuf::from(value),
                    "--manifest-path" => options.manifest = PathBuf::from(value),
                    "--target-dir" => options.target = Some(PathBuf::from(value)),
                    "--package" => {
                        options.packages.insert(value);
                    }
                    "--lane" => options.lane = value,
                    "--step" => {
                        if options.step.is_some()
                            || matches!(options.action.as_str(), "inventory" | "all")
                        {
                            return Err("use --step once with test, static, or package".to_owned());
                        }
                        options.step = Some(value);
                    }
                    _ => options.cargo = value,
                }
            }
            "--continue-all" | "--fail-fast" => {
                if failure_policy
                    .as_ref()
                    .is_some_and(|previous| previous != &argument)
                {
                    return Err("--fail-fast and --continue-all are mutually exclusive".to_owned());
                }
                options.continue_all = argument == "--continue-all";
                failure_policy = Some(argument);
            }
            "--offline" => options.offline = true,
            "--exhaustive" if matches!(options.action.as_str(), "package" | "all") => {
                options.exhaustive = true;
            }
            "--locked" => options.locked = true,
            _ => return Err(format!("unknown option {argument:?}")),
        }
    }
    if options.artifacts.as_os_str().is_empty() {
        return Err("--artifacts requires a new result folder".to_owned());
    }
    if !["native", "python", "gui", "development", "foreign"].contains(&options.lane.as_str()) {
        return Err(format!("unknown lane {:?}", options.lane));
    }
    Ok(options)
}

/// Return a local path without the Windows extended-length prefix `\\?\`.
///
/// `canonicalize` adds this prefix on Windows. Cargo then passes it to rustc and to the
/// MSVC linker. With the prefix, `link.exe` stops with `LNK1181: cannot open input file
/// '.obj'` for the binaries with the longest names when the target directory is deep. The
/// plain form names the same folder and links. A network path (`\\?\UNC\`) stays unchanged,
/// because removing the prefix would not give a valid path.
///
/// The result names the same location, spelled for child build processes.
fn without_extended_length_prefix(path: &Path) -> PathBuf {
    match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
        Some(plain) if !plain.starts_with(r"UNC\") => PathBuf::from(plain),
        _ => path.to_path_buf(),
    }
}

/// Create the result folder, run the selected checks, and return whether every check passed.
/// The result folder must be new and below the repository `.artifacts` folder, so no earlier result is overwritten.
fn run(mut options: Options) -> Result<bool, String> {
    options.manifest = options
        .manifest
        .canonicalize()
        .map_err(|error| format!("workspace manifest: {error}"))?;
    let workspace = options
        .manifest
        .parent()
        .ok_or("manifest has no parent directory")?
        .to_path_buf();
    let repository = workspace
        .parent()
        .ok_or("workspace has no repository parent")?
        .to_path_buf();
    // The workspace location supplies paths. Git metadata is neither read nor required.
    let artifact_root = repository.join(".artifacts");
    fs::create_dir_all(&artifact_root).map_err(io_error)?;
    let artifact_root = artifact_root.canonicalize().map_err(io_error)?;
    let requested = if options.artifacts.is_absolute() {
        options.artifacts.clone()
    } else {
        env::current_dir()
            .map_err(io_error)?
            .join(&options.artifacts)
    };
    // Canonicalize the parent before writing. This also rejects symlinks outside .artifacts.
    let name = requested
        .file_name()
        .ok_or("result folder needs a final directory name")?;
    let parent = requested
        .parent()
        .ok_or("result folder needs a parent directory")?;
    let parent = parent
        .canonicalize()
        .map_err(|error| format!("result parent must exist: {error}"))?;
    if !parent.starts_with(&artifact_root) {
        return Err(format!(
            "result folder must be below {}",
            artifact_root.display()
        ));
    }
    options.artifacts = parent.join(name);
    fs::create_dir(&options.artifacts).map_err(|error| format!("new result folder: {error}"))?;
    // An explicit directory can avoid Windows linker limits for deeply nested snapshots.
    // Do not inherit CARGO_TARGET_DIR: a parent Cargo test can hold that directory's lock.
    let target_directory = if let Some(target) = &options.target {
        if target.as_os_str().is_empty() {
            return Err("--target-dir requires a nonempty directory path".to_owned());
        }
        let target = if target.is_absolute() {
            target.clone()
        } else {
            env::current_dir().map_err(io_error)?.join(target)
        };
        fs::create_dir_all(&target).map_err(|error| format!("Cargo target directory: {error}"))?;
        target
            .canonicalize()
            .map_err(|error| format!("Cargo target directory: {error}"))?
    } else {
        options.artifacts.join("build")
    };
    let report = Report {
        schema_version: 1,
        status: "running".to_owned(),
        action: options.action.clone(),
        lane: options.lane.clone(),
        failure_policy: if options.continue_all { "continue-all" } else { "fail-fast" }.to_owned(),
        started_unix_ms: SystemTime::now().duration_since(UNIX_EPOCH).map_err(|error| error.to_string())?.as_millis(),
        elapsed_ms: 0,
        workspace_root: workspace,
        cargo_home: repository.join(".cargo-home"),
        target_directory,
        selected_packages: Vec::new(),
        omitted_release_links: Vec::new(),
        selected_step: options.step.clone(),
        packages: Vec::new(),
        limitations: vec![
            "Results describe these commands and this source state. They do not establish feature or language parity.".to_owned(),
            "Metadata records declared workspace dependencies, including optional and target-specific edges. It is not a resolved external dependency audit.".to_owned(),
            "Native selection uses explicit package metadata or known Python/GUI dependency and feature markers. Default features remain enabled.".to_owned(),
            "Binaries with required features take caller-owned input, so this group only compiles them. Native binaries with a headless runtime policy run with the opt-out arguments that package metadata declares for every binary, then the arguments it declares for one binary, such as a fast run. Manual binary runtime policies require explicit invocation. Cargo example targets are compiled, never executed. Python import, wheel installation, and graphical interaction require separate qualification.".to_owned(),
            "Cargo commands use live sources. Run at a coherent checkpoint; concurrent edits can invalidate results.".to_owned(),
        ],
        error: None,
        steps: Vec::new(),
        foreign_source: None,
    };
    let mut runner = Runner {
        options,
        report,
        started: Instant::now(),
        stopped: false,
    };
    if let Some(label) = &runner.options.step {
        runner.report.limitations.push(format!(
            "Partial run. The result covers only {label:?} and its prerequisites."
        ));
    }
    runner.save()?;
    if let Err(error) = runner.qualify() {
        runner.report.error = Some(error);
    }
    let passed = runner.report.error.is_none()
        && runner
            .report
            .steps
            .iter()
            .all(|step| step.status == "passed");
    runner.report.status = if passed { "passed" } else { "failed" }.to_owned();
    runner.save()?;
    let scope = if runner.options.step.is_some() {
        " (partial)"
    } else {
        ""
    };
    println!(
        "{}{scope}: {}",
        runner.report.status,
        runner.options.artifacts.join("results.json").display()
    );
    if !passed {
        if let Some(error) = &runner.report.error {
            eprintln!("{error}");
        }
        runner.print_retries();
    }
    let count = |status: &str| {
        runner
            .report
            .steps
            .iter()
            .filter(|step| step.status == status)
            .count()
    };
    println!(
        "Checks: {} failed, {} not run, 0 prior results reused. Optimized links omitted by policy: {}.",
        count("failed"),
        count("not_run"),
        runner.report.omitted_release_links.len()
    );
    Ok(passed)
}

impl Runner {
    /// Suggest one fresh invocation per failed check. The runner rebuilds the commands from current metadata.
    fn print_retries(&self) {
        let Ok(executable) = env::current_exe() else {
            return;
        };
        let path = |value: &Path| without_extended_length_prefix(value).display().to_string();
        for (index, step) in self.report.steps.iter().enumerate() {
            if step.status != "failed"
                || !matches!(step.group.as_str(), "test" | "static" | "package")
            {
                continue;
            }
            let mut args = vec![
                path(&executable),
                step.group.clone(),
                "--step".to_owned(),
                step.label.clone(),
                "--artifacts".to_owned(),
                format!("{}_retry-{}", path(&self.options.artifacts), index + 1),
                "--manifest-path".to_owned(),
                path(&self.options.manifest),
                "--lane".to_owned(),
                self.options.lane.clone(),
                "--cargo".to_owned(),
                self.options.cargo.clone(),
            ];
            for package in &self.options.packages {
                args.extend(["--package".to_owned(), package.clone()]);
            }
            if self.options.target.is_some() {
                args.extend([
                    "--target-dir".to_owned(),
                    path(&self.report.target_directory),
                ]);
            }
            if self.options.offline {
                args.push("--offline".to_owned());
            }
            if self.options.locked {
                args.push("--locked".to_owned());
            }
            if self.options.exhaustive && step.group == "package" {
                args.push("--exhaustive".to_owned());
            }
            // PowerShell treats typographic apostrophes as delimiters too. Avoid ambiguous commands.
            if args
                .iter()
                .any(|arg| arg.contains(char::is_control) || arg.contains(['‘', '’', '‚', '‛']))
            {
                continue;
            }
            let (shell, prefix, escape) = if cfg!(windows) {
                ("PowerShell", "& ", "''")
            } else {
                ("sh", "", "'\\''")
            };
            let command = args
                .iter()
                .map(|arg| format!("'{}'", arg.replace('\'', escape)))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!("Partial retry ({shell}): {prefix}{command}");
        }
    }

    /// Write the current report and elapsed time to `results.json`.
    /// An interrupted run keeps the status `running`, so it cannot pass for a completed run.
    fn save(&mut self) -> Result<(), String> {
        self.report.elapsed_ms = self.started.elapsed().as_millis();
        let output = File::create(self.options.artifacts.join("results.json")).map_err(io_error)?;
        serde_json::to_writer_pretty(output, &self.report).map_err(|error| error.to_string())
    }

    /// Run one command, record its output streams, elapsed time, and status, and return whether it passed.
    /// After a failure under fail-fast, record the step as `not_run` instead. A process that fails to start or ends
    /// by a signal has no exit code.
    fn step(
        &mut self,
        group: &str,
        label: String,
        program: String,
        arguments: Vec<String>,
    ) -> Result<bool, String> {
        let number = self.report.steps.len() + 1;
        let stdout = self
            .options
            .artifacts
            .join(format!("{number:03}-{group}.stdout.log"));
        let stderr = self
            .options
            .artifacts
            .join(format!("{number:03}-{group}.stderr.log"));
        let mut step = Step {
            group: group.to_owned(),
            label,
            program,
            arguments,
            status: if self.stopped { "not_run" } else { "running" }.to_owned(),
            exit_code: None,
            error: None,
            elapsed_ms: 0,
            stdout,
            stderr,
        };
        if self.stopped {
            step.error = Some("not run after an earlier failure under fail-fast".to_owned());
            self.report.steps.push(step);
            self.save()?;
            return Ok(false);
        }
        let stdout_file = File::create(&step.stdout).map_err(io_error)?;
        let stderr_file = File::create(&step.stderr).map_err(io_error)?;
        println!("running [{group}] {}", step.label);
        io::stdout().flush().map_err(io_error)?;
        self.report.steps.push(step);
        self.save()?;
        let step = self
            .report
            .steps
            .last_mut()
            .ok_or("missing running command")?;
        let started = Instant::now();
        let mut command = Command::new(&step.program);
        command
            .args(&step.arguments)
            .current_dir(&self.report.workspace_root)
            .env("CARGO_HOME", &self.report.cargo_home)
            .env(
                "CARGO_TARGET_DIR",
                without_extended_length_prefix(&self.report.target_directory),
            )
            .env("CARGO_TERM_COLOR", "never")
            .env(
                "RUSTDOCFLAGS",
                format!(
                    "{} -D rustdoc::broken_intra_doc_links",
                    env::var("RUSTDOCFLAGS").unwrap_or_default()
                ),
            )
            .env("MPLBACKEND", "Agg")
            .env("QT_QPA_PLATFORM", "offscreen")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::null())
            .stdout(stdout_file)
            .stderr(stderr_file);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW applies only to this process.
        }
        match command.status() {
            Ok(status) => {
                step.exit_code = status.code();
                step.status = if status.success() { "passed" } else { "failed" }.to_owned();
                if !status.success() {
                    step.error = Some(format!("process returned {status}"));
                }
            }
            Err(error) => {
                step.status = "failed".to_owned();
                step.error = Some(format!("could not execute {}: {error}", step.program));
                let mut output = OpenOptions::new()
                    .append(true)
                    .open(&step.stderr)
                    .map_err(io_error)?;
                writeln!(
                    output,
                    "{}",
                    step.error.as_deref().unwrap_or("process launch failed")
                )
                .map_err(io_error)?;
            }
        }
        step.elapsed_ms = started.elapsed().as_millis();
        let passed = step.status == "passed";
        println!(
            "{} [{group}] {} ({} ms)",
            step.status, step.label, step.elapsed_ms
        );
        if !passed && !self.options.continue_all {
            self.stopped = true;
        }
        self.save()?;
        Ok(passed)
    }

    /// Append the manifest path and the `--offline` and `--locked` options to Cargo subcommand arguments.
    /// The result goes directly to Cargo, without a shell.
    fn cargo_arguments(&self, arguments: &[&str]) -> Vec<String> {
        let mut arguments: Vec<String> = arguments
            .iter()
            .map(|argument| (*argument).to_owned())
            .collect();
        arguments.extend([
            "--manifest-path".to_owned(),
            // Child commands run in the workspace root. Relative paths avoid Windows verbatim-prefix discovery errors.
            "Cargo.toml".to_owned(),
        ]);
        if self.options.offline {
            arguments.push("--offline".to_owned());
        }
        if self.options.locked {
            arguments.push("--locked".to_owned());
        }
        arguments
    }

    /// Record a refused command as a failed step without an exit code. No child process starts.
    /// Under fail-fast, the later steps do not run.
    fn reject_command(
        &mut self,
        group: &str,
        label: String,
        arguments: Vec<String>,
        reason: String,
    ) -> Result<(), String> {
        let number = self.report.steps.len() + 1;
        let stdout = self
            .options
            .artifacts
            .join(format!("{number:03}-{group}.stdout.log"));
        let stderr = self
            .options
            .artifacts
            .join(format!("{number:03}-{group}.stderr.log"));
        File::create(&stdout).map_err(io_error)?;
        let reason = format!("command was not executed: {reason}");
        fs::write(&stderr, &reason).map_err(io_error)?;
        println!("failed [{group}] {label}: {reason}");
        self.report.steps.push(Step {
            group: group.to_owned(),
            label,
            program: self.options.cargo.clone(),
            arguments,
            status: "failed".to_owned(),
            exit_code: None,
            error: Some(reason),
            elapsed_ms: 0,
            stdout,
            stderr,
        });
        if !self.options.continue_all {
            self.stopped = true;
        }
        self.save()
    }

    /// Check that the required features of a native target activate no GUI, Python, or nonnative dependency.
    /// Return the reason for a refusal, or `None` when both the declared and the resolved dependency checks pass.
    /// The resolved check reads full Cargo metadata, which identifies external and renamed dependencies.
    fn native_example_features(
        &mut self,
        package: &Package,
        requested: &[String],
    ) -> Result<Option<String>, String> {
        let selected = std::slice::from_ref(package);
        if let Err(reason) =
            validate_native_dependencies(selected, &self.report.packages, requested, None)
        {
            return Ok(Some(reason));
        }
        let mut arguments = self.cargo_arguments(&["metadata", "--format-version", "1"]);
        arguments.extend([
            "--features".to_owned(),
            requested
                .iter()
                .map(|feature| format!("{}/{feature}", package.name))
                .collect::<Vec<_>>()
                .join(","),
        ]);
        if !self.step(
            "inventory",
            format!("{}: native example feature metadata", package.name),
            self.options.cargo.clone(),
            arguments,
        )? {
            return Ok(Some(
                "required-feature metadata failed; native safety could not be checked".to_owned(),
            ));
        }
        let output = &self
            .report
            .steps
            .last()
            .ok_or("missing feature metadata step")?
            .stdout;
        let metadata: Metadata =
            match serde_json::from_reader(File::open(output).map_err(io_error)?) {
                Ok(metadata) => metadata,
                Err(error) => {
                    return Ok(Some(format!("invalid required-feature metadata: {error}")));
                }
            };
        if metadata.resolve.is_none() {
            return Ok(Some(
                "required-feature metadata has no resolved dependency graph".to_owned(),
            ));
        }
        Ok(validate_native_dependencies(
            selected,
            &self.report.packages,
            requested,
            Some(&metadata),
        )
        .err())
    }

    /// Read the workspace packages from Cargo metadata, select the packages of the lane, and run the check groups.
    /// A metadata failure ends the run, also under `--continue-all`, because no package selection exists without it.
    fn qualify(&mut self) -> Result<(), String> {
        let arguments = self.cargo_arguments(&["metadata", "--format-version", "1", "--no-deps"]);
        if !self.step(
            "inventory",
            "Cargo metadata".to_owned(),
            self.options.cargo.clone(),
            arguments,
        )? {
            return Err("Cargo metadata failed; no package selection is available".to_owned());
        }
        let metadata_file = self
            .report
            .steps
            .last()
            .ok_or("missing metadata result")?
            .stdout
            .clone();
        let metadata: Metadata =
            serde_json::from_reader(File::open(metadata_file).map_err(io_error)?)
                .map_err(|error| format!("invalid Cargo metadata: {error}"))?;
        if metadata.workspace_root.canonicalize().map_err(io_error)? != self.report.workspace_root {
            return Err("--manifest-path must name the workspace-root Cargo.toml".to_owned());
        }
        let packages: Vec<Package> = metadata
            .packages
            .into_iter()
            .filter(|package| metadata.workspace_members.contains(&package.id))
            .collect();
        for package in &packages {
            let lane = package_lane(package)?;
            let mut available_lanes = vec![lane.clone()];
            if package.features.contains_key("gui") && lane != "gui" {
                available_lanes.push("gui".to_owned());
            }
            let dependencies = package
                .dependencies
                .iter()
                .filter_map(|dependency| {
                    packages
                        .iter()
                        .find(|candidate| dependency_matches(dependency, candidate))
                        .map(|candidate| candidate.name.clone())
                })
                .collect();
            self.report.packages.push(PackageInventory {
                package: package.clone(),
                lane,
                available_lanes,
                binary_runtime: binary_runtime(package)?,
                workspace_dependencies: dependencies,
            });
        }
        self.report
            .packages
            .sort_by(|left, right| left.package.name.cmp(&right.package.name));
        for requested in &self.options.packages {
            let package = self
                .report
                .packages
                .iter()
                .find(|package| &package.package.name == requested)
                .ok_or_else(|| format!("unknown workspace package {requested:?}"))?;
            if !package.available_lanes.contains(&self.options.lane) {
                return Err(format!(
                    "package {requested} supports lanes {:?}; requested lane {}",
                    package.available_lanes, self.options.lane
                ));
            }
        }
        let selected: Vec<Package> = self
            .report
            .packages
            .iter()
            .filter(|package| package.available_lanes.contains(&self.options.lane))
            .filter(|package| {
                self.options.packages.is_empty()
                    || self.options.packages.contains(&package.package.name)
            })
            .map(|package| package.package.clone())
            .collect();
        if selected.is_empty() {
            return Err(format!(
                "no workspace packages matched lane {}",
                self.options.lane
            ));
        }
        if self.options.lane == "native" {
            validate_native_dependencies(&selected, &self.report.packages, &[], None)?;
        }
        if self.options.lane == "foreign" {
            foreign::validate_dependencies(&self.report.packages)?;
            self.report.limitations.push("Foreign Cargo checks qualify Rust commands only. Separate C++ compiler/link/runtime tests and Julia precompile/runtime tests are required. Neither wrapper was executed by this runner.".to_owned());
            self.report.limitations.push("Foreign dependency checks inspect all declared workspace edges, including optional and target-specific edges. They do not audit transitive registry dependencies.".to_owned());
            self.report.limitations.push("Foreign source checks compare discovered header and Rust export names. They do not prove signatures, linked symbols, pointer safety, callback correctness, or language parity. Strict Clippy checks unsafe documentation.".to_owned());
        }
        self.report.selected_packages = selected
            .iter()
            .map(|package| package.name.clone())
            .collect();
        self.save()?;
        if self.options.action == "inventory" {
            return Ok(());
        }
        let mut plan = Vec::new();
        const REPOSITORY: &str = "repository policy";
        const FOREIGN: &str = "foreign source policy and header exports";
        println!("Planned checks for {}:", self.options.lane);
        for group in ["test", "static", "package"] {
            if self.options.action != "all" && self.options.action != group {
                continue;
            }
            if group == "static" {
                if self.options.selects_step(REPOSITORY) {
                    println!("  [static] {REPOSITORY}");
                }
                if self.options.lane == "foreign" && self.options.selects_step(FOREIGN) {
                    println!("  [static] {FOREIGN}");
                }
            }
            let mut checks = Vec::new();
            for package in &selected {
                checks.extend(self.package_checks(group, package)?);
            }
            for check in &checks {
                println!("  [{group}] {}", check.label);
            }
            plan.push((group, checks));
        }
        if !self.report.omitted_release_links.is_empty() {
            println!(
                "  {} other lesson binaries will be checked without an optimized link. Use --exhaustive to link them.",
                self.report.omitted_release_links.len()
            );
        }
        if self.options.step.is_none() {
            self.step(
                "toolchain",
                "Cargo version".to_owned(),
                self.options.cargo.clone(),
                vec!["--version".to_owned()],
            )?;
            self.step(
                "toolchain",
                "Rust compiler version".to_owned(),
                "rustc".to_owned(),
                vec!["--version".to_owned()],
            )?;
        }
        for (group, checks) in plan {
            if group == "static" {
                self.in_process_step(REPOSITORY, "xtask:repository-policy", |report, _| {
                    repository::check_repository(&report.workspace_root, &report.packages)
                })?;
            }
            if group == "static" && self.options.lane == "foreign" {
                let inventory =
                    self.in_process_step(FOREIGN, "xtask:foreign-source", |report, artifacts| {
                        foreign::check_sources(
                            &report.workspace_root,
                            &report.packages,
                            &artifacts.join("foreign-source-snapshot"),
                        )
                    })?;
                if inventory.is_some() {
                    self.report.foreign_source = inventory;
                    self.save()?;
                }
            }
            for check in checks {
                if self.options.lane == "native"
                    && !check.required_features.is_empty()
                    && !self.stopped
                    && let Some(reason) =
                        self.native_example_features(check.package, check.required_features)?
                {
                    self.reject_command(group, check.label, check.arguments, reason)?;
                    continue;
                }
                self.step(
                    group,
                    check.label,
                    self.options.cargo.clone(),
                    check.arguments,
                )?;
            }
        }
        if let Some(label) = &self.options.step
            && !self
                .report
                .steps
                .iter()
                .any(|step| step.group == self.options.action && step.label == *label)
        {
            return Err(format!(
                "no matching {} step {label:?}",
                self.options.action
            ));
        }
        Ok(())
    }

    /// Run one source check in this process and record it as one static step without an exit code.
    /// `check` reads the report and the result folder. It returns the evidence, which the step saves as JSON in its
    /// stdout log, or the reason for the failure. The function returns the evidence of a passed check.
    fn in_process_step<T: Serialize>(
        &mut self,
        label: &str,
        program: &str,
        check: impl FnOnce(&Report, &Path) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        if !self.options.selects_step(label) {
            return Ok(None);
        }
        let number = self.report.steps.len() + 1;
        let stdout = self
            .options
            .artifacts
            .join(format!("{number:03}-static.stdout.log"));
        let stderr = self
            .options
            .artifacts
            .join(format!("{number:03}-static.stderr.log"));
        self.report.steps.push(Step {
            group: "static".to_owned(),
            label: label.to_owned(),
            program: program.to_owned(),
            arguments: Vec::new(),
            status: if self.stopped { "not_run" } else { "running" }.to_owned(),
            exit_code: None,
            error: None,
            elapsed_ms: 0,
            stdout: stdout.clone(),
            stderr: stderr.clone(),
        });
        self.save()?;
        if self.stopped {
            self.report
                .steps
                .last_mut()
                .ok_or("missing source step")?
                .error = Some("not run after an earlier failure under fail-fast".to_owned());
            self.save()?;
            return Ok(None);
        }
        println!("running [static] {label}");
        io::stdout().flush().map_err(io_error)?;
        File::create(&stderr).map_err(io_error)?;
        let started = Instant::now();
        let result = check(&self.report, &self.options.artifacts);
        let step = self.report.steps.last_mut().ok_or("missing source step")?;
        step.elapsed_ms = started.elapsed().as_millis();
        let evidence = match result {
            Ok(evidence) => {
                serde_json::to_writer_pretty(File::create(stdout).map_err(io_error)?, &evidence)
                    .map_err(|error| error.to_string())?;
                step.status = "passed".to_owned();
                Some(evidence)
            }
            Err(reason) => {
                File::create(stdout).map_err(io_error)?;
                fs::write(stderr, &reason).map_err(io_error)?;
                step.status = "failed".to_owned();
                step.error = Some(reason);
                if !self.options.continue_all {
                    self.stopped = true;
                }
                None
            }
        };
        println!(
            "{} [static] {} ({} ms)",
            step.status, step.label, step.elapsed_ms
        );
        self.save()?;
        Ok(evidence)
    }

    /// Plan one check group (`test`, `static`, or `package`) for one package, with the feature of the lane.
    /// The native `test` group also runs each binary of a headless package with the arguments of
    /// [`binary_arguments`], but only builds a binary with required features. A package with path dependencies
    /// gets a package listing, but no archive.
    fn package_checks<'a>(
        &mut self,
        group: &str,
        package: &'a Package,
    ) -> Result<Vec<CargoCheck<'a>>, String> {
        let mut commands: Vec<(&str, Vec<&str>, &[String])> = match group {
            "test" => vec![("behavior tests", vec!["test"], &[])],
            "static" => vec![
                ("format", vec!["fmt"], &[]),
                ("Clippy", vec!["clippy", "--all-targets"], &[]),
                ("documentation", vec!["doc", "--no-deps"], &[]),
            ],
            _ => vec![(
                "package listing",
                vec!["package", "--list", "--allow-dirty"],
                &[],
            )],
        };
        let runtime = binary_runtime(package)?;
        if group == "test" && self.options.lane == "native" && runtime == "manual" {
            self.report.limitations.push(format!("{}: native engine tests run with default features. The manual binary runtime policy excludes entry-point execution; invoke the documented runtime explicitly.", package.name));
        }
        if group == "test" && self.options.lane == "native" && runtime == "headless" {
            // Cargo test executes test harnesses. It does not execute each binary's main function.
            // Discover entry points from metadata so new lessons need no runner inventory edit.
            for target in package
                .targets
                .iter()
                .filter(|target| target.kind.iter().any(|kind| kind == "bin"))
            {
                // A required feature marks a binary that needs caller-owned input, such as
                // catalogue files. It takes arguments, so this group only compiles it.
                let action = if target.required_features.is_empty() {
                    "run"
                } else {
                    "build"
                };
                commands.push((
                    target.name.as_str(),
                    vec![action, "--bin", &target.name],
                    &target.required_features,
                ));
            }
        }
        if group == "package" {
            if package
                .dependencies
                .iter()
                .any(|dependency| dependency.path.is_some())
            {
                self.report.limitations.push(format!("{}: package listing only; path dependencies prevent an isolated publication claim. Archive creation and isolated compilation were not checked.", package.name));
            } else if package.publish.as_deref() == Some(&[]) {
                commands.push((
                    "unpublished archive without verification",
                    vec!["package", "--no-verify", "--allow-dirty"],
                    &[],
                ));
            } else {
                commands.push((
                    "package archive verification",
                    vec!["package", "--allow-dirty"],
                    &[],
                ));
            }
            let representative = release_binary(package)?;
            if let Some(binary) = representative.filter(|_| !self.options.exhaustive) {
                commands.push((
                    "check lesson binaries",
                    vec!["check", "--release", "--bins"],
                    &[],
                ));
                let mut build = vec!["build", "--release", "--bin", binary];
                if package
                    .targets
                    .iter()
                    .any(|target| target.kind.iter().any(|kind| kind == "lib"))
                {
                    build.push("--lib");
                }
                commands.push(("representative release build", build, &[]));
                if self.options.step.is_none() {
                    self.report.omitted_release_links.extend(
                        package
                            .targets
                            .iter()
                            .filter(|target| {
                                target.kind.iter().any(|kind| kind == "bin")
                                    && target.name != binary
                            })
                            .map(|target| format!("{}: {}", package.name, target.name)),
                    );
                }
            } else {
                commands.push(("release build", vec!["build", "--release"], &[]));
            }
            // Cargo skips feature-gated binaries in both --bins and a plain package build.
            if representative.is_some() {
                for target in package.targets.iter().filter(|target| {
                    !target.required_features.is_empty()
                        && target.kind.iter().any(|kind| kind == "bin")
                }) {
                    let action = if self.options.exhaustive {
                        "build"
                    } else {
                        "check"
                    };
                    commands.push((
                        &target.name,
                        vec![action, "--release", "--bin", &target.name],
                        &target.required_features,
                    ));
                }
            }
            for target in package
                .targets
                .iter()
                .filter(|target| target.kind.iter().any(|kind| kind == "example"))
            {
                // Required features belong only to this example's build.
                // The default library build above retains the selected lane's controls.
                commands.push((
                    target.name.as_str(),
                    vec!["build", "--release", "--example", &target.name],
                    &target.required_features,
                ));
            }
        }
        let mut checks = Vec::new();
        for (label, command, required_features) in commands {
            let step_label = if command[0] == "run" {
                format!("{}: binary {label}", package.name)
            } else {
                format!("{}: {label}", package.name)
            };
            if !self.options.selects_step(&step_label) {
                continue;
            }
            let is_format = command[0] == "fmt";
            let is_clippy = command[0] == "clippy";
            // Cargo fmt is a separate product. It does not accept Cargo's network flags.
            let mut arguments = if is_format {
                vec![
                    "fmt".to_owned(),
                    "--manifest-path".to_owned(),
                    "Cargo.toml".to_owned(),
                ]
            } else {
                self.cargo_arguments(&command)
            };
            arguments.extend(["--package".to_owned(), package.name.clone()]);
            let mut requested = required_features.to_vec();
            if !is_format
                && package.features.contains_key(&self.options.lane)
                && self.options.lane != "native"
                && self.options.lane != "foreign"
            {
                requested.push(self.options.lane.clone());
            }
            if !requested.is_empty() {
                arguments.extend([
                    "--features".to_owned(),
                    requested
                        .iter()
                        .map(|feature| format!("{}/{feature}", package.name))
                        .collect::<Vec<_>>()
                        .join(","),
                ]);
            }
            if is_format {
                arguments.extend(["--".to_owned(), "--check".to_owned()]);
            }
            if is_clippy {
                arguments.extend(["--".to_owned(), "-D".to_owned(), "warnings".to_owned()]);
                if self.options.lane == "foreign" {
                    arguments.extend([
                        "-D".to_owned(),
                        "clippy::undocumented_unsafe_blocks".to_owned(),
                        "-D".to_owned(),
                        "clippy::missing_safety_doc".to_owned(),
                    ]);
                }
            }
            // Every executed binary receives the package opt-out arguments, such as `--no-save`.
            // A long study adds the program arguments of its documented fast run.
            if command[0] == "run" {
                let program = binary_arguments(package, label)?;
                if !program.is_empty() {
                    arguments.push("--".to_owned());
                    arguments.extend(program);
                }
            }
            checks.push(CargoCheck {
                package,
                label: step_label,
                arguments,
                required_features,
            });
        }
        Ok(checks)
    }
}

/// Only an unpublished lesson package can opt into a representative optimized link.
/// A maintainer selects a lesson that uses the optional runtime in the GUI configuration.
fn release_binary(package: &Package) -> Result<Option<&str>, String> {
    let Some(value) = package
        .metadata
        .get("qualification")
        .and_then(|metadata| metadata.get("release_binary"))
    else {
        return Ok(None);
    };
    if package.publish.as_deref() != Some(&[]) || binary_runtime(package)? != "headless" {
        return Err(format!(
            "{}: release_binary requires an unpublished headless package",
            package.name
        ));
    }
    let binary = value
        .as_str()
        .ok_or("release_binary must be a binary name")?;
    if !package.targets.iter().any(|target| {
        target.name == binary
            && target.required_features.is_empty()
            && target.kind.iter().any(|kind| kind == "bin")
    }) {
        return Err(format!(
            "{}: release_binary {binary:?} must name a binary without required features",
            package.name
        ));
    }
    Ok(Some(binary))
}

/// Return the qualification lane of a package.
/// `package.metadata.qualification.lane` wins and must name a known lane. Otherwise a Python feature or dependency
/// selects `python`, a GUI feature or dependency active by default selects `gui`, and every other package is
/// `native`. An optional GUI feature that is off by default keeps the package native.
fn package_lane(package: &Package) -> Result<String, String> {
    if let Some(lane) = package
        .metadata
        .get("qualification")
        .and_then(|metadata| metadata.get("lane"))
    {
        let lane = lane
            .as_str()
            .ok_or("package.metadata.qualification.lane must be a string")?;
        if !["native", "python", "gui", "development", "foreign"].contains(&lane) {
            return Err(format!(
                "{} has unknown qualification lane {lane:?}",
                package.name
            ));
        }
        return Ok(lane.to_owned());
    }
    if package.features.contains_key("python")
        || package
            .dependencies
            .iter()
            .any(|dependency| python_dependency(&dependency.name))
    {
        return Ok("python".to_owned());
    }
    let enabled = enabled_features(package, true, &[]);
    if enabled.contains("gui")
        || package.dependencies.iter().any(|dependency| {
            gui_dependency(&dependency.name) && dependency_active(dependency, &enabled)
        })
    {
        return Ok("gui".to_owned());
    }
    Ok("native".to_owned())
}

/// Reject a GUI, Python, or nonnative dependency that a native request activates, directly or transitively.
/// `requested` features apply to each selected package, together with its default features. `resolved`, the full
/// Cargo metadata, identifies external and renamed dependencies; without it, only workspace path edges are followed.
fn validate_native_dependencies(
    selected: &[Package],
    inventory: &[PackageInventory],
    requested: &[String],
    resolved: Option<&Metadata>,
) -> Result<(), String> {
    let mut pending: Vec<(&Package, BTreeSet<String>)> = selected
        .iter()
        .map(|package| (package, enabled_features(package, true, requested)))
        .collect();
    let mut seen: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    while let Some((package, mut enabled)) = pending.pop() {
        if let Some(previous) = seen.get(package.id.as_str()) {
            if enabled.is_subset(previous) {
                continue;
            }
            enabled.extend(previous.iter().cloned());
        }
        seen.insert(&package.id, enabled.clone());
        if enabled.contains("gui") || gui_dependency(&package.name) {
            return Err(format!(
                "native package {} activates GUI features or dependencies; select the GUI lane",
                package.name
            ));
        }
        if enabled.contains("python") || python_dependency(&package.name) {
            return Err(format!(
                "native package {} activates Python features or dependencies; select the Python lane",
                package.name
            ));
        }
        for dependency in package
            .dependencies
            .iter()
            .filter(|dependency| dependency_active(dependency, &enabled))
        {
            let targets = dependency_targets(package, dependency, inventory, resolved);
            if resolved.is_some() && targets.is_empty() {
                // Registry packages can declare development dependencies absent from this resolved build graph.
                continue;
            }
            if gui_dependency(&dependency.name) {
                return Err(format!(
                    "native package {} activates GUI features or dependencies; select the GUI lane",
                    package.name
                ));
            }
            if python_dependency(&dependency.name) {
                return Err(format!(
                    "native package {} activates Python features or dependencies; select the Python lane",
                    package.name
                ));
            }
            for target in targets {
                if let Some(nonnative) = inventory.iter().find(|candidate| {
                    candidate.package.id == target.id && candidate.lane != "native"
                }) {
                    return Err(format!(
                        "native package {} requires {} from lane {}",
                        package.name, target.name, nonnative.lane
                    ));
                }
                let name = dependency.rename.as_ref().unwrap_or(&dependency.name);
                let mut requested = dependency.features.clone();
                // Strong dependency features activate an optional dependency. Weak features only propagate after activation.
                for feature in &enabled {
                    if let Some(feature) = feature
                        .strip_prefix(&format!("{name}/"))
                        .or_else(|| feature.strip_prefix(&format!("{name}?/")))
                    {
                        requested.push(feature.to_owned());
                    }
                }
                pending.push((
                    target,
                    enabled_features(target, dependency.uses_default_features, &requested),
                ));
            }
        }
    }
    Ok(())
}

/// Return the packages that one dependency edge of `parent` names: the resolved packages when `resolved` is
/// given, which can hold several versions, and otherwise the matching workspace packages. Aliases count.
fn dependency_targets<'a>(
    parent: &Package,
    dependency: &Dependency,
    inventory: &'a [PackageInventory],
    resolved: Option<&'a Metadata>,
) -> Vec<&'a Package> {
    if let Some(metadata) = resolved {
        let alias = dependency
            .rename
            .as_ref()
            .unwrap_or(&dependency.name)
            .replace('-', "_");
        return metadata
            .resolve
            .as_ref()
            .into_iter()
            .flat_map(|resolution| &resolution.nodes)
            .filter(|node| node.id == parent.id)
            .flat_map(|node| &node.deps)
            .filter(|edge| {
                edge.name == alias
                    || (dependency.rename.is_none()
                        && metadata.packages.iter().any(|package| {
                            package.id == edge.pkg && package.name == dependency.name
                        }))
            })
            .filter_map(|edge| {
                metadata
                    .packages
                    .iter()
                    .find(|package| package.id == edge.pkg)
            })
            .collect();
    }
    inventory
        .iter()
        .filter(|candidate| dependency_matches(dependency, &candidate.package))
        .map(|candidate| &candidate.package)
        .collect()
}

/// Expand the requested features, and the `default` feature when `defaults` is true, through the feature table of
/// the package. The result keeps local names and dependency markers such as `dep:name` and `name/feature`.
fn enabled_features(package: &Package, defaults: bool, requested: &[String]) -> BTreeSet<String> {
    let mut pending = requested.to_vec();
    if defaults {
        pending.push("default".to_owned());
    }
    let mut enabled = BTreeSet::new();
    while let Some(feature) = pending.pop() {
        if !enabled.insert(feature.clone()) {
            continue;
        }
        if let Some(children) = package.features.get(&feature) {
            pending.extend(children.iter().cloned());
        }
    }
    enabled
}

/// Return whether a dependency is active: nonoptional, or named by an enabled feature or dependency marker.
/// Aliases count. Target-platform conditions are not evaluated.
fn dependency_active(dependency: &Dependency, enabled: &BTreeSet<String>) -> bool {
    let name = dependency.rename.as_ref().unwrap_or(&dependency.name);
    !dependency.optional
        || enabled.contains(name)
        || enabled.contains(&format!("dep:{name}"))
        || enabled
            .iter()
            .any(|feature| feature.starts_with(&format!("{name}/")))
}

/// Return whether a Cargo package name is a known graphical runtime. The result does not say that it is active.
fn gui_dependency(name: &str) -> bool {
    ["eframe", "egui", "tauri", "iced", "gtk4", "winit"].contains(&name)
}

/// Return whether a Cargo package name is a known Python binding dependency. The result does not say that it is
/// active.
fn python_dependency(name: &str) -> bool {
    ["pyo3", "numpy"].contains(&name)
}

/// Return whether the binaries of a package can open a graphical runtime, even an optional one.
/// [`binary_runtime`] then selects the `manual` policy when the package declares none.
fn gui_capable(package: &Package) -> bool {
    package.features.contains_key("gui")
        || package
            .dependencies
            .iter()
            .any(|dependency| gui_dependency(&dependency.name))
}

/// Return the binary runtime policy of a package: `headless` binaries run in the native `test` group, and
/// `manual` binaries do not. `package.metadata.qualification.binary_runtime` wins, so a package with optional GUI
/// support can declare `headless`. Otherwise a GUI-capable package is `manual`.
fn binary_runtime(package: &Package) -> Result<String, String> {
    if let Some(runtime) = package
        .metadata
        .get("qualification")
        .and_then(|metadata| metadata.get("binary_runtime"))
    {
        let runtime = runtime
            .as_str()
            .ok_or("package.metadata.qualification.binary_runtime must be a string")?;
        if !["headless", "manual"].contains(&runtime) {
            return Err(format!(
                "{} has unknown binary runtime policy {runtime:?}",
                package.name
            ));
        }
        return Ok(runtime.to_owned());
    }
    Ok(if gui_capable(package) {
        "manual"
    } else {
        "headless"
    }
    .to_owned())
}

/// Return the program arguments that the `test` group passes to one headless binary.
/// The list starts with `package.metadata.qualification.binary_default_arguments`, which every executed
/// binary of the package receives. A package whose binaries save files or open viewers by default
/// declares its opt-out here, such as `["--no-save"]`. The list continues with
/// `package.metadata.qualification.binary_arguments.<binary>`, such as a documented fast run.
/// A missing entry adds no argument. An entry that is not a list of strings fails.
fn binary_arguments(package: &Package, binary: &str) -> Result<Vec<String>, String> {
    let qualification = package.metadata.get("qualification");
    let defaults = qualification.and_then(|metadata| metadata.get("binary_default_arguments"));
    let specific = qualification
        .and_then(|metadata| metadata.get("binary_arguments"))
        .and_then(|arguments| arguments.get(binary));
    let mut arguments = string_list(package, "binary_default_arguments", defaults)?;
    arguments.extend(string_list(
        package,
        &format!("binary_arguments.{binary}"),
        specific,
    )?);
    Ok(arguments)
}

/// Return the strings of an optional `package.metadata.qualification.<key>` list.
/// A missing entry gives an empty list. An entry that is not a list of strings fails with an error that names the key.
fn string_list(
    package: &Package,
    key: &str,
    entry: Option<&serde_json::Value>,
) -> Result<Vec<String>, String> {
    let Some(entry) = entry else {
        return Ok(Vec::new());
    };
    entry
        .as_array()
        .and_then(|values| {
            values
                .iter()
                .map(|value| value.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| {
            format!(
                "{}: package.metadata.qualification.{key} must be a list of strings",
                package.name
            )
        })
}

/// Return whether a path dependency names the directory of a workspace package, after canonicalization.
/// A dependency without a path, or a directory that does not exist, never matches.
fn dependency_matches(dependency: &Dependency, package: &Package) -> bool {
    match (dependency.path.as_ref(), package.manifest_path.parent()) {
        (Some(path), Some(directory)) => match (path.canonicalize(), directory.canonicalize()) {
            (Ok(path), Ok(directory)) => path == directory,
            _ => false,
        },
        _ => false,
    }
}

/// Convert an input/output error into its message.
fn io_error(error: io::Error) -> String {
    error.to_string()
}
