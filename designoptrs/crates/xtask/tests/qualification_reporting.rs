//! Qualification CLI behavior: option validation, package discovery, lanes, and truthful failure reports.

use serde_json::Value;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    /// Create an isolated Rust workspace below the test artifact directory.
    fn new() -> Self {
        let target = env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir);
        // Keep nested linker paths short without changing any system long-path setting.
        let output = target
            .ancestors()
            .find(|path| path.file_name().is_some_and(|name| name == ".artifacts"))
            .unwrap_or(&target);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = output.join(format!(
            "xtq-{}-{:?}-{nonce:x}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(root.join("designoptrs")).expect("create test workspace");
        fs::create_dir(root.join(".artifacts")).expect("create artifact root");
        fs::write(
            root.join("designoptrs/Cargo.toml"),
            "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n",
        )
        .expect("write workspace manifest");
        let fixture = Self { root };
        fixture.add_package("native_first", "");
        fixture.add_package("optional_python", "[features]\npython = []\n");
        fixture
    }

    /// Add a small library package with extra manifest text to this fixture.
    fn add_package(&self, name: &str, extra_manifest: &str) {
        let package = self.root.join("designoptrs/crates").join(name);
        fs::create_dir_all(package.join("src")).expect("create package source folder");
        fs::write(package.join("Cargo.toml"), format!("[package]\nname = {name:?}\nversion = \"0.1.0\"\nedition = \"2024\"\n{extra_manifest}"))
            .expect("write package manifest");
        fs::write(package.join("src/lib.rs"), "//! Fixture library.\n")
            .expect("write package source");
    }

    /// Run the qualification CLI on this fixture and return its captured output.
    fn execute(&self, action: &str, folder: &str, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_xtask"))
            .arg(action)
            .arg("--manifest-path")
            .arg(self.root.join("designoptrs/Cargo.toml"))
            .arg("--artifacts")
            .arg(self.root.join(".artifacts").join(folder))
            .arg("--offline")
            .arg("--cargo")
            .arg(env!("CARGO"))
            .args(extra)
            .output()
            .expect("run qualification CLI")
    }

    /// Read and parse the `results.json` file of one fixture output folder.
    fn report(&self, folder: &str) -> Value {
        serde_json::from_slice(
            &fs::read(
                self.root
                    .join(".artifacts")
                    .join(folder)
                    .join("results.json"),
            )
            .expect("result file exists"),
        )
        .expect("result JSON is valid")
    }
}

impl Drop for Fixture {
    /// Remove all fixture files, also during unwinding.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Invalid CLI options return a usage error and a diagnostic before any check runs.
#[test]
fn invalid_options_reject_conflicting_policies_and_unknown_lanes() {
    for options in [
        vec![
            "inventory",
            "--artifacts",
            "unused",
            "--fail-fast",
            "--continue-all",
        ],
        vec!["inventory", "--artifacts", "unused", "--lane", "unknown"],
        vec!["test", "--artifacts", "unused", "--exhaustive"],
        vec![
            "all",
            "--artifacts",
            "unused",
            "--step",
            "repository policy",
        ],
        vec!["inventory"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
            .args(options)
            .output()
            .expect("run CLI");
        assert_eq!(output.status.code(), Some(2));
        assert!(
            !output.stderr.is_empty(),
            "invalid input needs a diagnostic"
        );
    }
}

/// Inventory discovers new packages without Git metadata, excludes optional Python packages by default, and keeps existing evidence.
#[test]
fn inventory_discovers_current_packages_without_git_metadata() {
    let fixture = Fixture::new();
    fixture.add_package(
        "native_added_later",
        "[dependencies]\nnative_first = { path = \"../native_first\" }\n",
    );
    assert!(!fixture.root.join(".git").exists());
    let output = fixture.execute("inventory", "current", &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = fixture.report("current");
    assert_eq!(report["status"], "passed");
    assert_eq!(
        report["selected_packages"],
        serde_json::json!(["native_added_later", "native_first"])
    );
    let packages = report["packages"].as_array().expect("package inventory");
    let added = packages
        .iter()
        .find(|package| package["name"] == "native_added_later")
        .expect("new package");
    assert_eq!(
        added["workspace_dependencies"],
        serde_json::json!(["native_first"])
    );
    assert!(
        packages
            .iter()
            .any(|package| package["name"] == "optional_python" && package["lane"] == "python")
    );
    let repeated = fixture.execute("inventory", "current", &[]);
    assert_eq!(
        repeated.status.code(),
        Some(2),
        "existing evidence must not be overwritten"
    );
}

/// An explicit target directory receives the Cargo products and appears in the result.
#[test]
fn explicit_target_directory_receives_cargo_products_and_is_reported() {
    let fixture = Fixture::new();
    // A headless binary shows that the override reaches both compilation and binary execution.
    fs::write(
        fixture.root.join("designoptrs/crates/native_first/src/main.rs"),
        "/// Report successful headless execution.\nfn main() { println!(\"target override binary ran\"); }\n",
    )
    .expect("write headless fixture binary");
    let target = fixture.root.join(".artifacts/short-build");
    let output = fixture.execute(
        "test",
        "target-override",
        &[
            "--package",
            "native_first",
            "--target-dir",
            target.to_str().expect("fixture target path"),
        ],
    );
    let report = fixture.report("target-override");
    assert!(
        output.status.success(),
        "{}\n{report}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        Path::new(
            report["target_directory"]
                .as_str()
                .expect("reported target")
        ),
        target.canonicalize().expect("created target directory")
    );
    assert!(
        target
            .join("debug")
            .join(format!("native_first{}", env::consts::EXE_SUFFIX))
            .is_file(),
        "Cargo must put the executable in the selected directory"
    );
    assert!(
        !fixture
            .root
            .join(".artifacts/target-override/build")
            .exists(),
        "the default directory must remain unused"
    );
}

/// A missing Cargo executable fails the run and records a machine-readable launch error.
#[test]
fn missing_required_product_records_failure_without_a_success_signal() {
    let fixture = Fixture::new();
    // Inject a nonexistent path instead of changing the environment or the tool installation.
    let missing = fixture.root.join("missing-cargo-executable");
    let output = fixture.execute(
        "inventory",
        "missing-product",
        &["--cargo", missing.to_str().expect("fixture path")],
    );
    assert_eq!(output.status.code(), Some(1));
    let report = fixture.report("missing-product");
    assert_eq!(report["status"], "failed");
    assert_eq!(report["steps"][0]["status"], "failed");
    assert!(report["steps"][0]["exit_code"].is_null());
    assert!(
        report["steps"][0]["error"]
            .as_str()
            .expect("launch error")
            .contains("missing-cargo-executable")
    );
    for stream in ["stdout", "stderr"] {
        let path = report["steps"][0][stream].as_str().expect("log path");
        assert!(Path::new(path).is_file(), "both output logs must exist");
    }
}

/// Fail-fast stops later checks after a failed behavior test, and continued checking runs them but keeps the failure.
#[test]
fn failure_policy_controls_later_checks_without_hiding_failure() {
    let fixture = Fixture::new();
    // native_first fails to compile; native_second is an independent passing test target.
    fixture.add_package("native_second", "");
    fs::write(
        fixture
            .root
            .join("designoptrs/crates/native_first/src/lib.rs"),
        "compile_error!(\"intentional test fixture failure\");\n",
    )
    .expect("write deliberate compile error");
    for (folder, policy, expected_later) in [
        ("fail-fast", "--fail-fast", "not_run"),
        ("continued", "--continue-all", "passed"),
    ] {
        let output = fixture.execute("test", folder, &[policy]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = fixture.report(folder);
        assert_eq!(report["status"], "failed");
        let steps = report["steps"].as_array().expect("command results");
        let first = steps
            .iter()
            .find(|step| step["label"] == "native_first: behavior tests")
            .expect("first test command");
        assert_eq!(first["status"], "failed");
        assert_eq!(first["exit_code"], 101);
        let later = steps
            .iter()
            .find(|step| step["label"] == "native_second: behavior tests")
            .expect("later test command");
        let diagnostic = later["stderr"]
            .as_str()
            .and_then(|path| fs::read_to_string(path).ok())
            .unwrap_or_default();
        assert_eq!(later["status"], expected_later, "{diagnostic}");
    }
}

/// Native selection rejects an optional Python workspace dependency that a default feature activates.
#[test]
fn native_inventory_rejects_default_enabled_python_dependency() {
    let fixture = Fixture::new();
    fixture.add_package("native_first", "[dependencies]\noptional_python = { path = \"../optional_python\", optional = true }\n[features]\ndefault = [\"dep:optional_python\"]\n");
    let output = fixture.execute("inventory", "default-python", &[]);
    assert_eq!(output.status.code(), Some(1));
    let report = fixture.report("default-python");
    assert_eq!(report["status"], "failed");
    assert!(
        report["error"]
            .as_str()
            .expect("selection diagnostic")
            .contains("requires optional_python from lane python")
    );
}

/// Foreign selection picks only the bridge and C API, and default native selection excludes both.
#[test]
fn foreign_inventory_selects_declared_packages_and_preserves_native_selection() {
    let fixture = Fixture::new();
    fixture.add_package("designopt-core", "");
    fixture.add_package("designopt-bridge", "[package.metadata.qualification]\nlane = \"foreign\"\n[dependencies]\ndesignopt-core = { path = \"../designopt-core\" }\n");
    fixture.add_package("designopt-capi", "[package.metadata.qualification]\nlane = \"foreign\"\n[dependencies]\ndesignopt-bridge = { path = \"../designopt-bridge\" }\n");
    assert!(!fixture.root.join(".git").exists());
    for (folder, extra, expected) in [
        (
            "foreign-current",
            vec!["--lane", "foreign"],
            serde_json::json!(["designopt-bridge", "designopt-capi"]),
        ),
        (
            "native-with-foreign",
            vec![],
            serde_json::json!(["designopt-core", "native_first"]),
        ),
    ] {
        let output = fixture.execute("inventory", folder, &extra);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = fixture.report(folder);
        assert_eq!(report["status"], "passed");
        assert_eq!(report["selected_packages"], expected);
    }
}

/// Inventory rejects a C API dependency that bypasses the bridge, also through an optional renamed edge.
#[test]
fn foreign_inventory_rejects_a_declared_dependency_outside_the_capi_boundary() {
    let fixture = Fixture::new();
    fixture.add_package("designopt-core", "");
    fixture.add_package(
        "designopt-bridge",
        "[package.metadata.qualification]\nlane = \"foreign\"\n",
    );
    fixture.add_package("designopt-capi", "[package.metadata.qualification]\nlane = \"foreign\"\n[dependencies]\ndesignopt-bridge = { path = \"../designopt-bridge\" }\nnative_alias = { package = \"designopt-core\", path = \"../designopt-core\", optional = true }\n");
    let output = fixture.execute(
        "inventory",
        "foreign-wrong-boundary",
        &["--lane", "foreign"],
    );
    assert_eq!(output.status.code(), Some(1));
    let report = fixture.report("foreign-wrong-boundary");
    assert_eq!(report["status"], "failed");
    let diagnostic = report["error"].as_str().expect("boundary diagnostic");
    assert!(
        diagnostic.contains("designopt-capi declares forbidden dependency designopt-core"),
        "{diagnostic}"
    );
    assert!(diagnostic.contains("native_alias"), "{diagnostic}");
    // Only inventory steps ran: the rejection occurs before any compilation or runtime command.
    assert!(
        report["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .all(|step| step["group"] == "inventory")
    );
}

/// Discovered headless binaries run without options despite optional GUI support, and their failed exit codes are kept.
#[test]
fn native_binary_discovery_runs_entry_points_and_preserves_exit_codes() {
    let fixture = Fixture::new();
    fixture.add_package("native_first", "[features]\ndefault = []\ngui = []\n[package.metadata.qualification]\nbinary_runtime = \"headless\"\n");
    // No binary is named in the manifest. One exits with code 7; the other passes only with no options.
    let binary_directory = fixture.root.join("designoptrs/crates/native_first/src/bin");
    fs::create_dir(&binary_directory).expect("create binary source folder");
    fs::write(
        binary_directory.join("first_discovered.rs"),
        "/// Return a deliberate fixture exit code.\nfn main() { std::process::exit(7); }\n",
    )
    .expect("write unsuccessful native binary");
    fs::write(binary_directory.join("newly_added.rs"), "/// Require no command-line options and report execution.\nfn main() { assert_eq!(std::env::args_os().count(), 1); println!(\"new binary ran with no options\"); }\n")
        .expect("write newly added native binary");
    let output = fixture.execute(
        "test",
        "binary-qualification",
        &["--package", "native_first", "--continue-all"],
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = fixture.report("binary-qualification");
    assert_eq!(report["status"], "failed");
    let steps = report["steps"].as_array().expect("command results");
    let unsuccessful = steps
        .iter()
        .find(|step| step["label"] == "native_first: binary first_discovered")
        .expect("automatically discovered unsuccessful binary");
    assert_eq!(unsuccessful["status"], "failed");
    assert_eq!(unsuccessful["exit_code"], 7);
    let retry = String::from_utf8_lossy(&output.stderr);
    assert!(
        retry.contains("Partial retry") && retry.contains("--step"),
        "{retry}"
    );
    assert!(
        retry.contains("native_first: binary first_discovered") && retry.contains("--offline"),
        "{retry}"
    );
    assert!(!retry.contains("newly_added"), "{retry}");
    let successful = steps
        .iter()
        .find(|step| step["label"] == "native_first: binary newly_added")
        .expect("automatically discovered new binary");
    let diagnostic = fs::read_to_string(successful["stderr"].as_str().expect("stderr log"))
        .expect("read binary diagnostic");
    assert_eq!(successful["status"], "passed", "{diagnostic}");
    let stdout = fs::read_to_string(successful["stdout"].as_str().expect("stdout log"))
        .expect("read binary output");
    assert!(stdout.contains("new binary ran with no options"));
}

/// A partial retry selects the named step alone and fails if the step no longer exists.
#[test]
fn retry_runs_only_the_requested_step_and_requires_a_match() {
    let fixture = Fixture::new();
    let label = "native_first: format";
    let output = fixture.execute("static", "retry", &["--step", label]);
    let report = fixture.report("retry");
    assert!(output.status.success(), "{report}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("partial"));
    assert_eq!(report["selected_step"], label);
    let steps = report["steps"].as_array().expect("recorded steps");
    let checks: Vec<_> = steps
        .iter()
        .filter(|step| step["group"] != "inventory")
        .collect();
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0]["label"], label);
    let missing = fixture.execute("static", "missing", &["--step", "removed: format"]);
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(fixture.report("missing")["status"], "failed");
}

/// Each executed binary receives the package default arguments, then its own arguments, and the report records all of them.
#[test]
fn headless_binaries_receive_package_default_then_per_binary_arguments() {
    let fixture = Fixture::new();
    fixture.add_package("native_first", "[package.metadata.qualification]\nbinary_runtime = \"headless\"\nbinary_default_arguments = [\"--no-save\"]\nbinary_arguments = { long_study = [\"--fast-first-run\"] }\n");
    let binaries = fixture.root.join("designoptrs/crates/native_first/src/bin");
    fs::create_dir(&binaries).expect("create binary source folder");
    for (name, expected) in [
        ("plain_lesson", "[\"--no-save\"]"),
        ("long_study", "[\"--no-save\", \"--fast-first-run\"]"),
    ] {
        fs::write(
            binaries.join(format!("{name}.rs")),
            format!("/// Fail unless the declared arguments arrive in order.\nfn main() {{ let arguments: Vec<String> = std::env::args().skip(1).collect(); assert_eq!(format!(\"{{arguments:?}}\"), {expected:?}); }}\n"),
        )
        .expect("write argument-checking binary");
    }
    let output = fixture.execute("test", "binary-arguments", &["--package", "native_first"]);
    let report = fixture.report("binary-arguments");
    assert!(
        output.status.success(),
        "{}\n{report}",
        String::from_utf8_lossy(&output.stderr)
    );
    let steps = report["steps"].as_array().expect("command results");
    for (name, expected) in [
        ("plain_lesson", vec!["--no-save"]),
        ("long_study", vec!["--no-save", "--fast-first-run"]),
    ] {
        let step = steps
            .iter()
            .find(|step| step["label"] == format!("native_first: binary {name}"))
            .expect("executed binary");
        assert_eq!(step["status"], "passed");
        let arguments: Vec<&str> = step["arguments"]
            .as_array()
            .expect("recorded arguments")
            .iter()
            .map(|value| value.as_str().expect("argument text"))
            .collect();
        let separator = arguments
            .iter()
            .position(|argument| *argument == "--")
            .expect("program argument separator");
        assert_eq!(arguments[separator + 1..], expected[..]);
    }
}

/// A headless engine stays in the native lane, and its optional GUI runs only in the explicit GUI lane.
#[test]
fn headless_engine_and_optional_gui_have_separate_qualification_configurations() {
    let fixture = Fixture::new();
    fixture.add_package(
        "eframe",
        "[package.metadata.qualification]\nlane = \"gui\"\n",
    );
    fs::write(
        fixture.root.join("designoptrs/crates/eframe/src/lib.rs"),
        "//! Local graphical dependency fixture.\npub const READY: bool = true;\n",
    )
    .expect("write graphical dependency fixture");
    fixture.add_package("native_engine", "[dependencies]\neframe = { path = \"../eframe\", optional = true }\n[features]\ndefault = []\ngui = [\"dep:eframe\"]\n");
    fs::write(fixture.root.join("designoptrs/crates/native_engine/src/lib.rs"), "//! Headless numerical engine fixture.\n#[cfg(all(test, feature = \"gui\"))]\nmod tests {\n    /// Check that the explicit GUI lane activates its optional dependency.\n    #[test]\n    fn optional_gui_dependency_is_active() { assert!(eframe::READY); }\n}\n")
        .expect("write optional graphical feature check");
    fs::write(fixture.root.join("designoptrs/crates/native_engine/src/main.rs"), "/// Fail if qualification invokes this GUI-capable runtime without explicit instructions.\nfn main() { std::process::exit(9); }\n")
        .expect("write GUI-capable binary guard");
    fixture.add_package(
        "native_application",
        "[dependencies]\nnative_engine = { path = \"../native_engine\" }\n",
    );
    let inventory = fixture.execute("inventory", "headless-inventory", &[]);
    assert!(
        inventory.status.success(),
        "{}",
        String::from_utf8_lossy(&inventory.stderr)
    );
    let report = fixture.report("headless-inventory");
    let selected = report["selected_packages"]
        .as_array()
        .expect("selected packages");
    assert!(selected.contains(&serde_json::json!("native_engine")));
    assert!(selected.contains(&serde_json::json!("native_application")));
    assert!(!selected.contains(&serde_json::json!("eframe")));
    let engine = report["packages"]
        .as_array()
        .expect("package inventory")
        .iter()
        .find(|package| package["name"] == "native_engine")
        .expect("headless engine metadata");
    assert_eq!(engine["lane"], "native");
    assert_eq!(
        engine["available_lanes"],
        serde_json::json!(["native", "gui"])
    );
    for (folder, extra, expects_gui) in [
        ("headless-tests", vec!["--package", "native_engine"], false),
        (
            "gui-tests",
            vec!["--package", "native_engine", "--lane", "gui"],
            true,
        ),
    ] {
        let output = fixture.execute("test", folder, &extra);
        let report = fixture.report(folder);
        assert!(
            output.status.success(),
            "{}\n{report}",
            String::from_utf8_lossy(&output.stderr)
        );
        let steps = report["steps"].as_array().expect("command results");
        assert!(!steps.iter().any(|step| {
            step["label"]
                .as_str()
                .is_some_and(|label| label.contains(": binary "))
        }));
        let behavior = steps
            .iter()
            .find(|step| step["label"] == "native_engine: behavior tests")
            .expect("engine behavior command");
        let stdout = fs::read_to_string(behavior["stdout"].as_str().expect("stdout log"))
            .expect("read engine evidence");
        assert_eq!(
            stdout.contains("optional_gui_dependency_is_active"),
            expects_gui
        );
    }
    fixture.add_package(
        "native_application",
        "[dependencies]\nnative_engine = { path = \"../native_engine\", features = [\"gui\"] }\n",
    );
    let invalid = fixture.execute(
        "inventory",
        "unexpected-gui",
        &["--package", "native_application"],
    );
    assert_eq!(invalid.status.code(), Some(1));
    let report = fixture.report("unexpected-gui");
    assert!(
        report["error"]
            .as_str()
            .expect("GUI activation error")
            .contains("activates GUI")
    );
}

/// The behavior group compiles a binary with its required features enabled.
#[test]
fn behavior_group_compiles_binaries_with_required_features() {
    let fixture = Fixture::new();
    fixture.add_package("native_first", "[features]\ndefault = []\ncatalogue = []\n[[bin]]\nname = \"catalogue_lesson\"\npath = \"src/bin/catalogue_lesson.rs\"\nrequired-features = [\"catalogue\"]\n");
    let binaries = fixture.root.join("designoptrs/crates/native_first/src/bin");
    fs::create_dir(&binaries).expect("create binary folder");
    fs::write(
        binaries.join("catalogue_lesson.rs"),
        "#[cfg(not(feature = \"catalogue\"))]\ncompile_error!(\"catalogue feature was not enabled\");\n/// Report successful execution.\nfn main() { println!(\"catalogue lesson ran\"); }\n",
    )
    .expect("write feature-required binary");
    let output = fixture.execute("test", "required-features", &["--package", "native_first"]);
    let report = fixture.report("required-features");
    assert!(
        output.status.success(),
        "{}\n{report}",
        String::from_utf8_lossy(&output.stderr)
    );
    let step = report["steps"]
        .as_array()
        .expect("command evidence")
        .iter()
        .find(|step| step["label"] == "native_first: catalogue_lesson")
        .expect("binary command");
    assert_eq!(step["status"], "passed");
}

/// A new lesson must compile in the GUI lane even when only the representative links.
#[test]
fn lesson_links_are_selective_and_exhaustive_on_request() {
    let fixture = Fixture::new();
    fixture.add_package(
        "lessons",
        r#"publish = false
[features]
gui = []
[package.metadata.qualification]
binary_runtime = "headless"
release_binary = "window"
"#,
    );
    let binaries = fixture.root.join("designoptrs/crates/lessons/src/bin");
    fs::create_dir(&binaries).unwrap();
    fs::write(binaries.join("window.rs"), "fn main() {}").unwrap();
    let added = binaries.join("added.rs");
    fs::write(
        &added,
        "#[cfg(feature = \"gui\")] compile_error!(\"broken GUI lesson\"); fn main() {}",
    )
    .unwrap();
    let gui = ["--package", "lessons", "--lane", "gui"];
    let failed = fixture.execute("package", "broken", &gui);
    assert_eq!(failed.status.code(), Some(1));
    let report = fixture.report("broken");
    let check = report["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|step| step["label"] == "lessons: check lesson binaries")
        .unwrap();
    assert_eq!(check["status"], "failed", "{report}");
    assert!(
        fs::read_to_string(check["stderr"].as_str().unwrap())
            .unwrap()
            .contains("broken GUI lesson")
    );
    fs::write(&added, "fn main() {}").unwrap();
    for (folder, options, exhaustive) in [
        ("native", vec!["--package", "lessons"], false),
        ("gui", gui.to_vec(), false),
        (
            "all-links",
            vec!["--package", "lessons", "--exhaustive"],
            true,
        ),
    ] {
        let output = fixture.execute("package", folder, &options);
        let report = fixture.report(folder);
        assert!(output.status.success(), "{report}");
        let release = Path::new(report["target_directory"].as_str().unwrap()).join("release");
        let linked = |name: &str| {
            release
                .join(format!("{name}{}", env::consts::EXE_SUFFIX))
                .is_file()
        };
        assert!(linked("window"));
        assert_eq!(linked("added"), exhaustive);
        assert_eq!(
            report["omitted_release_links"]
                .as_array()
                .unwrap()
                .is_empty(),
            exhaustive
        );
    }
}

/// A package listing alone can pass when an excluded source file breaks the extracted library.
#[test]
fn incomplete_archive_fails_package_verification() {
    let fixture = Fixture::new();
    fixture.add_package("incomplete", "exclude = [\"src/needed.rs\"]\n");
    let source = fixture.root.join("designoptrs/crates/incomplete/src");
    fs::write(source.join("lib.rs"), "mod needed;").unwrap();
    fs::write(source.join("needed.rs"), "").unwrap();
    let output = fixture.execute("package", "incomplete", &["--package", "incomplete"]);
    assert_eq!(output.status.code(), Some(1));
    let report = fixture.report("incomplete");
    let steps = report["steps"].as_array().unwrap();
    let verification = steps
        .iter()
        .find(|step| step["label"] == "incomplete: package archive verification")
        .unwrap();
    assert_eq!(verification["status"], "failed", "{report}");
    assert!(
        fs::read_to_string(verification["stderr"].as_str().unwrap())
            .unwrap()
            .contains("needed")
    );
}

/// Package qualification builds plain and feature-required examples without running them, and builds the library without features.
#[test]
fn package_examples_enable_required_native_features_and_preserve_default_builds() {
    let fixture = Fixture::new();
    fixture.add_package("native_first", "[features]\ndefault = []\ncatalogue = []\n[[example]]\nname = \"catalogue\"\nrequired-features = [\"catalogue\"]\n");
    let examples = fixture
        .root
        .join("designoptrs/crates/native_first/examples");
    fs::create_dir(&examples).expect("create example folder");
    fs::write(examples.join("plain.rs"), "/// Compile only. Execution must not occur.\nfn main() { panic!(\"example must not execute\"); }\n").expect("write featureless example");
    fs::write(examples.join("catalogue.rs"), "#[cfg(not(feature = \"catalogue\"))]\ncompile_error!(\"catalogue feature was not enabled\");\n/// Compile only. Execution must not occur.\nfn main() { panic!(\"example must not execute\"); }\n").expect("write feature-required example");
    let output = fixture.execute("package", "native-examples", &["--package", "native_first"]);
    let report = fixture.report("native-examples");
    assert!(
        output.status.success(),
        "{}\n{report}",
        String::from_utf8_lossy(&output.stderr)
    );
    let steps = report["steps"].as_array().expect("command evidence");
    for (name, features) in [
        ("plain", None),
        ("catalogue", Some("native_first/catalogue")),
    ] {
        let step = steps
            .iter()
            .find(|step| step["label"] == format!("native_first: {name}"))
            .expect("example command");
        assert_eq!(step["status"], "passed");
        let arguments = step["arguments"].as_array().expect("command arguments");
        let feature_position = arguments
            .iter()
            .position(|argument| argument == "--features");
        assert_eq!(
            feature_position.map(|index| arguments[index + 1].as_str().expect("feature argument")),
            features
        );
        let product = Path::new(
            report["target_directory"]
                .as_str()
                .expect("target directory"),
        )
        .join("release/examples")
        .join(format!("{name}{}", env::consts::EXE_SUFFIX));
        assert!(
            product.is_file(),
            "required example product missing: {}",
            product.display()
        );
    }
    let library = steps
        .iter()
        .find(|step| step["label"] == "native_first: release build")
        .expect("default library command");
    assert!(
        !library["arguments"]
            .as_array()
            .expect("library arguments")
            .iter()
            .any(|argument| argument == "--features")
    );
    assert!(!steps.iter().any(|step| step["arguments"][0] == "run"));
}

/// Example features that reach GUI or Python dependencies, also through renamed or external aliases, are refused before any build.
#[test]
fn native_example_features_reject_runtime_dependencies_before_build_and_preserve_policy() {
    let fixture = Fixture::new();
    // Each marker crate fails to compile, so any build that reaches it fails.
    for name in ["eframe", "pyo3", "numpy"] {
        fixture.add_package(
            name,
            "[package.metadata.qualification]\nlane = \"native\"\n",
        );
        fs::write(
            fixture
                .root
                .join("designoptrs/crates")
                .join(name)
                .join("src/lib.rs"),
            "compile_error!(\"a forbidden runtime dependency was compiled\");\n",
        )
        .expect("write forbidden dependency marker");
    }
    let external = fixture.root.join("external_bridge");
    fs::create_dir_all(external.join("src")).expect("create external bridge source");
    fs::write(external.join("Cargo.toml"), "[package]\nname = \"external_bridge\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n[dependencies]\narray_api = { package = \"numpy\", path = \"../designoptrs/crates/numpy\", optional = true }\n[features]\ndefault = []\nbinding = [\"dep:array_api\"]\n").expect("write external bridge manifest");
    fs::write(
        external.join("src/lib.rs"),
        "//! External dependency fixture.\n",
    )
    .expect("write external bridge library");
    fixture.add_package("native_first", "[package.metadata.qualification]\nlane = \"native\"\n[dependencies]\ndisplay_api = { package = \"eframe\", path = \"../eframe\", optional = true }\npython_api = { package = \"pyo3\", path = \"../pyo3\", optional = true }\nbridge_alias = { package = \"external_bridge\", path = \"../../../external_bridge\", optional = true, default-features = false }\n[features]\ndefault = []\nneeds_gui = [\"dep:display_api\"]\nneeds_python = [\"dep:python_api\"]\nneeds_transitive_python = [\"bridge_alias/binding\"]\n[[example]]\nname = \"forbidden_gui\"\nrequired-features = [\"needs_gui\"]\n[[example]]\nname = \"forbidden_python\"\nrequired-features = [\"needs_python\"]\n[[example]]\nname = \"forbidden_transitive\"\nrequired-features = [\"needs_transitive_python\"]\n");
    let examples = fixture
        .root
        .join("designoptrs/crates/native_first/examples");
    fs::create_dir(&examples).expect("create guarded example folder");
    for name in [
        "forbidden_gui",
        "forbidden_python",
        "forbidden_transitive",
        "z_independent",
    ] {
        fs::write(examples.join(format!("{name}.rs")), "/// Compile only. Execution must not occur.\nfn main() { panic!(\"example must not execute\"); }\n").expect("write guarded example");
    }
    for (folder, policy, later_status) in [
        ("guard-fast", "--fail-fast", "not_run"),
        ("guard-all", "--continue-all", "passed"),
    ] {
        let output = fixture.execute("package", folder, &["--package", "native_first", policy]);
        assert_eq!(output.status.code(), Some(1));
        let report = fixture.report(folder);
        let steps = report["steps"].as_array().expect("guard command evidence");
        let gui = steps
            .iter()
            .find(|step| step["label"] == "native_first: forbidden_gui")
            .expect("GUI refusal");
        assert_eq!(gui["status"], "failed");
        assert!(gui["exit_code"].is_null(), "the refused build must not run");
        assert!(
            gui["error"]
                .as_str()
                .expect("GUI diagnostic")
                .contains("activates GUI")
        );
        let later = steps
            .iter()
            .find(|step| step["label"] == "native_first: z_independent")
            .expect("independent example");
        assert_eq!(later["status"], later_status);
        if policy == "--continue-all" {
            for name in ["forbidden_python", "forbidden_transitive"] {
                let blocked = steps
                    .iter()
                    .find(|step| step["label"] == format!("native_first: {name}"))
                    .expect("Python refusal");
                assert_eq!(blocked["status"], "failed");
                assert!(blocked["exit_code"].is_null());
                assert!(
                    blocked["error"]
                        .as_str()
                        .expect("Python diagnostic")
                        .contains("activates Python")
                );
            }
            assert!(
                steps.iter().any(|step| step["label"]
                    == "native_first: native example feature metadata"
                    && step["status"] == "passed"),
                "external transitive dependencies need resolved metadata"
            );
        }
        assert!(!steps.iter().any(|step| step["arguments"][0] == "run"));
        assert!(
            !steps.iter().any(|step| step["arguments"][0] == "build"
                && step["arguments"]
                    .as_array()
                    .is_some_and(|arguments| arguments
                        .iter()
                        .any(|argument| argument == "--features"))
                && step["exit_code"].is_number()),
            "no forbidden featureful build may start"
        );
    }
}
