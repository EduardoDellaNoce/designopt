//! Protect current transport grammar and truthful header/export mismatch failures.
//!
//! These fixtures call the source checker directly. They launch no compiler or runtime.

use super::{SourceInventory, check_sources};
use crate::{Dependency, Package, PackageInventory};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const SOURCE: &str = include_str!("fixtures/current_transport.rs.txt");
const HEADER: &str = "typedef int dopt_status;\nstruct callback { dopt_status (*invoke)(void); };\nDOPT_API int dopt_plain(void);\nDOPT_API int dopt_prepared(void);\nDOPT_API int dopt_multiple_outputs(void);\nDOPT_API int dopt_scalar(void);\nDOPT_API int dopt_direct(void);\n";

struct Fixture {
    root: PathBuf,
    inventory: Vec<PackageInventory>,
}

impl Fixture {
    /// Create a disposable source workspace with injected Cargo metadata and supplied C API text.
    /// Inputs are Rust and header text. Output owns all files and removes them after the test.
    fn new(source: &str, header: &str) -> Self {
        let target = env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir);
        let output = target
            .ancestors()
            .find(|path| path.file_name().is_some_and(|name| name == ".artifacts"))
            .unwrap_or(&target);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = output.join(format!("xtf-{}-{nonce:x}", std::process::id()));
        let mut fixture = Self {
            root,
            inventory: Vec::new(),
        };
        let workspace = fixture.root.join("designoptrs");
        let bridge = workspace.join("crates/designopt-bridge");
        let capi = workspace.join("crates/designopt-capi");
        fs::create_dir_all(bridge.join("src")).expect("create bridge source");
        fs::create_dir_all(capi.join("src/ffi")).expect("create C API source");
        fs::create_dir_all(capi.join("include")).expect("create C header folder");
        fs::write(
            workspace.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/*\"]\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
        ).expect("write workspace manifest");
        fs::write(
            bridge.join("Cargo.toml"),
            "[package]\nname = \"designopt-bridge\"\nversion = \"0.1.0\"\n[lints]\nworkspace = true\n[package.metadata.qualification]\nlane = \"foreign\"\n",
        ).expect("write bridge manifest");
        fs::write(bridge.join("src/lib.rs"), "//! Fixture bridge.\n").expect("write bridge source");
        fs::write(
            capi.join("Cargo.toml"),
            "[package]\nname = \"designopt-capi\"\nversion = \"0.1.0\"\n[dependencies]\ndesignopt-bridge = { path = \"../designopt-bridge\" }\n[lints.rust]\nunsafe_code = \"deny\"\n[lints.clippy]\nundocumented_unsafe_blocks = \"deny\"\n[package.metadata.qualification]\nlane = \"foreign\"\n",
        ).expect("write C API manifest");
        fs::write(
            capi.join("src/lib.rs"),
            "//! Fixture C API.\n#[allow(unsafe_code)]\npub mod ffi;\n",
        )
        .expect("write C API source");
        fs::write(capi.join("src/ffi/mod.rs"), source).expect("write transport source");
        fs::write(capi.join("include/designopt.h"), header).expect("write C header");
        let dependency = Dependency {
            name: "designopt-bridge".to_owned(),
            rename: None,
            path: Some(bridge.clone()),
            kind: None,
            optional: false,
            uses_default_features: true,
            features: Vec::new(),
            target: None,
            req: "*".to_owned(),
        };
        let mut inventory = Vec::new();
        for (name, directory, dependencies) in [
            ("designopt-bridge", bridge, Vec::new()),
            ("designopt-capi", capi, vec![dependency]),
        ] {
            inventory.push(PackageInventory {
                package: Package {
                    id: name.to_owned(),
                    name: name.to_owned(),
                    version: "0.1.0".to_owned(),
                    manifest_path: directory.join("Cargo.toml"),
                    dependencies,
                    targets: Vec::new(),
                    features: BTreeMap::new(),
                    metadata: serde_json::json!({"qualification": {"lane": "foreign"}}),
                },
                lane: "foreign".to_owned(),
                available_lanes: vec!["foreign".to_owned()],
                binary_runtime: "manual".to_owned(),
                workspace_dependencies: if name == "designopt-capi" {
                    vec!["designopt-bridge".to_owned()]
                } else {
                    Vec::new()
                },
            });
        }
        fixture.inventory = inventory;
        fixture
    }

    /// Check this fixture's captured source and names without launching Cargo.
    /// Output is current source evidence or the source-check diagnostic.
    fn inspect(&self) -> Result<SourceInventory, String> {
        check_sources(
            &self
                .root
                .join("designoptrs")
                .canonicalize()
                .expect("workspace path"),
            &self.inventory,
            &self.root.join(".artifacts/source-snapshot"),
        )
    }
}

impl Drop for Fixture {
    /// Remove the unique source workspace and captured evidence, including after a failed assertion.
    /// The owned path comes only from Fixture::new.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Current plain, prepared-output, scalar, and direct exports match the fixture's header declarations.
/// Exact current macro definitions exercise separate arm validation without any production symbol count.
#[test]
fn current_transport_forms_match_discovered_header_declarations() {
    let fixture = Fixture::new(SOURCE, HEADER);
    let evidence = fixture.inspect().unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(evidence.header_declarations, evidence.rust_exports);
    for name in [
        "dopt_plain",
        "dopt_prepared",
        "dopt_multiple_outputs",
        "dopt_scalar",
        "dopt_direct",
    ] {
        assert!(
            evidence.rust_exports.contains(name),
            "missing fixture export {name}"
        );
    }
}

/// Unknown syntax, missing definitions, missing exports, undeclared exports, and duplicate names remain failures.
/// Each mutation uses a fresh source-only fixture and retains the existing failure category.
#[test]
fn unsupported_or_inconsistent_transport_sources_fail_closed() {
    let cases = [
        (
            SOURCE.replace("outputs = [out];", "buffers = [out];"),
            HEADER.to_owned(),
            "expected outputs clause or function body",
        ),
        (
            SOURCE.replace("outputs = [out];", "outputs = [];"),
            HEADER.to_owned(),
            "outputs requires at least one output name",
        ),
        (
            SOURCE.replace(
                "outputs = [$($output:ident),+ $(,)?];",
                "buffers = [$($output:ident),+ $(,)?];",
            ),
            HEADER.to_owned(),
            "unsupported or duplicate export macro matcher",
        ),
        (
            "export! { fn dopt_plain() error = error; {} }".to_owned(),
            "DOPT_API int dopt_plain(void);".to_owned(),
            "missing local export macro export",
        ),
        (
            SOURCE.replace(
                "scalar_accessor!(dopt_scalar, u8, Bool, u8::from, \"Bool\");",
                "",
            ),
            HEADER.to_owned(),
            "missing Rust exports [\"dopt_scalar\"]",
        ),
        (
            format!("{SOURCE}\n#[unsafe(no_mangle)] pub extern \"C\" fn dopt_extra() {{}}\n"),
            HEADER.to_owned(),
            "undeclared Rust exports [\"dopt_extra\"]",
        ),
        (
            format!("{SOURCE}\nexport! {{ fn dopt_plain() error = error; {{}} }}\n"),
            HEADER.to_owned(),
            "duplicate or non-dopt_ export dopt_plain",
        ),
    ];
    for (source, header, expected) in cases {
        let fixture = Fixture::new(&source, &header);
        let error = match fixture.inspect() {
            Ok(_) => panic!("source check must reject the fixture"),
            Err(error) => error,
        };
        assert!(
            error.contains(expected),
            "expected {expected:?}; got {error}"
        );
    }
}
