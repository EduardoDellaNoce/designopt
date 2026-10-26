//! Check the declared foreign boundary and current application binary interface (ABI) source names.
//!
//! These checks inspect source structure. Clippy checks unsafe documentation.
//! Separate C++ and Julia compiler and runtime tests must qualify the wrappers.

use crate::{Package, PackageInventory, dependency_matches, gui_dependency, python_dependency};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use syn::parse::{Parse, ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::visit::Visit;
use syn::{Attribute, Expr, Ident, ItemFn, ItemMacro, LitStr, Meta, Signature, Token, Type};
use toml_edit::{DocumentMut, Item};

#[cfg(test)]
#[path = "../tests/foreign/source_exports.rs"]
mod tests;

/// Current source evidence, calculated without stored symbol counts or operation lists.
#[derive(Serialize)]
pub(super) struct SourceInventory {
    sources: Vec<PathBuf>,
    unsafe_sources: Vec<PathBuf>,
    header: PathBuf,
    header_declarations: BTreeSet<String>,
    rust_exports: BTreeSet<String>,
    source_snapshots: BTreeMap<PathBuf, PathBuf>,
}

/// Validate every declared bridge and C API dependency against the architecture boundary.
/// Input is current Cargo workspace metadata. Success returns no value; failure names the offending edge.
/// Optional, development, build, and target-specific edges all participate, even when inactive.
pub(super) fn validate_dependencies(inventory: &[PackageInventory]) -> Result<(), String> {
    let bridge = foreign_package(inventory, "designopt-bridge")?;
    let capi = foreign_package(inventory, "designopt-capi")?;
    let allowed_bridge = [
        "designopt-core",
        "designopt-point",
        "designopt-sso",
        "designopt-regions",
        "designopt-surrogate",
        "ndarray",
        "nalgebra",
        "rand",
        "rand_chacha",
        "serde",
        "serde_json",
    ];
    for package in [bridge, capi] {
        for dependency in &package.dependencies {
            let allowed = if package.name == "designopt-capi" {
                dependency.name == "designopt-bridge"
            } else {
                allowed_bridge.contains(&dependency.name.as_str())
            };
            if !allowed {
                return Err(format!(
                    "foreign boundary: {} declares forbidden dependency {} (alias {:?}, kind {:?}, target {:?})",
                    package.name,
                    dependency.name,
                    dependency.rename,
                    dependency.kind,
                    dependency.target
                ));
            }
            if dependency.name.starts_with("designopt-")
                && !inventory.iter().any(|candidate| {
                    candidate.package.name == dependency.name
                        && dependency_matches(dependency, &candidate.package)
                })
            {
                return Err(format!(
                    "foreign boundary: {} must use the current workspace path for {}",
                    package.name, dependency.name
                ));
            }
        }
    }
    if !capi.dependencies.iter().any(|dependency| {
        dependency.name == bridge.name && dependency.kind.is_none() && !dependency.optional
    }) {
        return Err(
            "foreign boundary: designopt-capi requires a nonoptional normal dependency on designopt-bridge".to_owned(),
        );
    }
    let mut pending = vec![bridge, capi];
    let mut seen = BTreeSet::new();
    while let Some(package) = pending.pop() {
        if !seen.insert(&package.id) {
            continue;
        }
        for dependency in &package.dependencies {
            let excluded = [
                "designopt-python",
                "designopt-truss",
                "designopt-plotting",
                "designopt-xray",
                "designopt-applications",
            ]
            .contains(&dependency.name.as_str())
                || gui_dependency(&dependency.name)
                || python_dependency(&dependency.name);
            if excluded {
                return Err(format!(
                    "foreign boundary: reachable package {} declares excluded dependency {}",
                    package.name, dependency.name
                ));
            }
            // designopt-io is allowed through numerical packages, but never directly from the bridge.
            pending.extend(inventory.iter().filter_map(|candidate| {
                dependency_matches(dependency, &candidate.package).then_some(&candidate.package)
            }));
        }
    }
    Ok(())
}

/// Find one required package and require its explicit foreign classification.
/// Input is the current inventory and package name. Output borrows that package or explains its absence.
fn foreign_package<'a>(
    inventory: &'a [PackageInventory],
    name: &str,
) -> Result<&'a Package, String> {
    let found = inventory
        .iter()
        .find(|candidate| candidate.package.name == name)
        .ok_or_else(|| format!("foreign boundary: missing workspace package {name}"))?;
    if found.lane != "foreign" {
        return Err(format!(
            "foreign boundary: {name} must declare qualification lane foreign"
        ));
    }
    Ok(&found.package)
}

/// Check current workspace lints, unsafe source locations, panic policy, and header/export names.
/// Inputs are the workspace root, metadata, and snapshot directory. Output records files and equal symbol sets.
/// Source name equality does not prove signatures, linker exports, pointer validity, or wrapper execution.
pub(super) fn check_sources(
    workspace: &Path,
    inventory: &[PackageInventory],
    snapshot_directory: &Path,
) -> Result<SourceInventory, String> {
    validate_dependencies(inventory)?;
    let mut captured = BTreeMap::new();
    let manifest_path = workspace.join("Cargo.toml");
    let manifest = parse_manifest(
        &manifest_path,
        &capture_source(&manifest_path, workspace, snapshot_directory, &mut captured)?,
    )?;
    if manifest_item(&manifest, &["workspace", "lints", "rust", "unsafe_code"]).and_then(lint_level)
        != Some("forbid")
    {
        return Err(
            "foreign source policy: workspace.lints.rust.unsafe_code must remain forbid".to_owned(),
        );
    }
    if let Some(panic) = manifest
        .get("profile")
        .and_then(|item| item.get("release"))
        .and_then(|item| item.get("panic"))
        && panic.as_str() != Some("unwind")
    {
        return Err(
            "foreign source policy: profile.release.panic must be unwind or absent".to_owned(),
        );
    }
    let capi = foreign_package(inventory, "designopt-capi")?;
    let capi_root = capi
        .manifest_path
        .parent()
        .ok_or("C API manifest has no parent")?;
    let ffi_root = capi_root
        .join("src/ffi")
        .canonicalize()
        .map_err(|error| format!("C API src/ffi: {error}"))?;
    let mut evidence = SourceInventory {
        sources: Vec::new(),
        unsafe_sources: Vec::new(),
        header: capi_root.join("include/designopt.h"),
        header_declarations: BTreeSet::new(),
        rust_exports: BTreeSet::new(),
        source_snapshots: BTreeMap::new(),
    };
    let mut exports = Exports::default();
    for entry in inventory {
        let package = &entry.package;
        let manifest = parse_manifest(
            &package.manifest_path,
            &capture_source(
                &package.manifest_path,
                workspace,
                snapshot_directory,
                &mut captured,
            )?,
        )?;
        if package.name == "designopt-capi" {
            if manifest_item(&manifest, &["lints", "rust", "unsafe_code"]).and_then(lint_level)
                != Some("deny")
                || manifest_item(
                    &manifest,
                    &["lints", "clippy", "undocumented_unsafe_blocks"],
                )
                .and_then(lint_level)
                    != Some("deny")
            {
                return Err("foreign source policy: designopt-capi must deny unsafe_code and Clippy undocumented_unsafe_blocks in its manifest".to_owned());
            }
        } else if manifest
            .get("lints")
            .and_then(|item| item.get("workspace"))
            .and_then(Item::as_bool)
            != Some(true)
        {
            return Err(format!(
                "foreign source policy: {} must inherit workspace lints, including unsafe_code = forbid",
                package.name
            ));
        }
        let root = package
            .manifest_path
            .parent()
            .ok_or("package manifest has no parent")?;
        let mut sources = BTreeSet::new();
        discover_sources(root, &mut sources)?;
        // A Cargo target can live outside the usual src, tests, examples, or benches directories.
        for target in &package.targets {
            if target
                .src_path
                .extension()
                .is_some_and(|extension| extension == "rs")
            {
                sources.insert(
                    target
                        .src_path
                        .canonicalize()
                        .map_err(|error| error.to_string())?,
                );
            }
        }
        for source in sources {
            let text = capture_source(&source, workspace, snapshot_directory, &mut captured)?;
            let tokens = TokenStream::from_str(&text)
                .map_err(|error| format!("{}: invalid Rust tokens: {error}", source.display()))?;
            let flat = flatten(tokens);
            if flat.iter().any(|token| token == "unsafe") {
                if package.name != "designopt-capi" || !source.starts_with(&ffi_root) {
                    return Err(format!(
                        "foreign source policy: unsafe token outside designopt-capi/src/ffi: {}",
                        source.display()
                    ));
                }
                evidence.unsafe_sources.push(source.clone());
            }
            if package.name == "designopt-capi" {
                let syntax = syn::parse_file(&text)
                    .map_err(|error| format!("{}: {error}", source.display()))?;
                exports.visit_file(&syntax);
                if let Some(error) = exports.error.take() {
                    return Err(format!("{}: {error}", source.display()));
                }
            }
            evidence.sources.push(source);
        }
    }
    exports.finish()?;
    evidence.rust_exports = exports.names;
    let header = capture_source(
        &evidence.header,
        workspace,
        snapshot_directory,
        &mut captured,
    )?;
    // The current C99 header uses lexical tokens shared with Rust. A C compiler must check C syntax separately.
    let tokens = TokenStream::from_str(&header).map_err(|error| {
        format!(
            "{}: unsupported header tokens: {error}",
            evidence.header.display()
        )
    })?;
    let flat = flatten(tokens);
    for (index, declaration) in flat.windows(3).enumerate() {
        // A callback field such as dopt_status (*invoke)(...) declares no exported dopt_status function.
        if declaration[0].starts_with("dopt_") && declaration[1] == "(" && declaration[2] != "*" {
            // Current exports use DOPT_API, one return-type token, and a direct function declarator.
            if index < 2 || flat[index - 2] != "DOPT_API" {
                return Err(format!(
                    "unsupported C header dopt_ declaration {}; expected DOPT_API and a direct function declarator",
                    declaration[0]
                ));
            }
            if !evidence.header_declarations.insert(declaration[0].clone()) {
                return Err(format!(
                    "duplicate C header function declaration: {}",
                    declaration[0]
                ));
            }
        }
    }
    if evidence.header_declarations.is_empty() || evidence.rust_exports.is_empty() {
        return Err(
            "foreign source policy: header declarations and Rust exports must both be nonempty"
                .to_owned(),
        );
    }
    if evidence.header_declarations != evidence.rust_exports {
        let missing: Vec<_> = evidence
            .header_declarations
            .difference(&evidence.rust_exports)
            .collect();
        let extra: Vec<_> = evidence
            .rust_exports
            .difference(&evidence.header_declarations)
            .collect();
        return Err(format!(
            "foreign header/export mismatch: missing Rust exports {missing:?}; undeclared Rust exports {extra:?}"
        ));
    }
    // Retain exactly the inputs compared above. Refuse a pass if those live inputs changed during inspection.
    for (source, text) in captured {
        if fs::read_to_string(&source).map_err(|error| format!("{}: {error}", source.display()))?
            != text
        {
            return Err(format!(
                "foreign source changed during inspection: {}; rerun at a coherent checkpoint",
                source.display()
            ));
        }
        let relative = source
            .strip_prefix(workspace)
            .map_err(|error| error.to_string())?;
        evidence
            .source_snapshots
            .insert(source.clone(), snapshot_directory.join(relative));
    }
    evidence.sources.sort();
    evidence.sources.dedup();
    evidence.unsafe_sources.sort();
    Ok(evidence)
}

/// Retain the exact source text used by a check below its result directory.
/// Inputs are one workspace file, output directory, and capture map. Output is unmodified UTF-8 text.
/// Repeated reads use the same captured version. The caller checks live-source stability before passing.
fn capture_source(
    path: &Path,
    workspace: &Path,
    snapshot_directory: &Path,
    captured: &mut BTreeMap<PathBuf, String>,
) -> Result<String, String> {
    let path = path
        .canonicalize()
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if let Some(text) = captured.get(&path) {
        return Ok(text.clone());
    }
    let relative = path.strip_prefix(workspace).map_err(|_| {
        format!(
            "foreign source lies outside the workspace: {}",
            path.display()
        )
    })?;
    let snapshot = snapshot_directory.join(relative);
    fs::create_dir_all(snapshot.parent().ok_or("source snapshot has no parent")?)
        .map_err(|error| format!("source snapshot: {error}"))?;
    let text = fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    fs::write(snapshot, &text).map_err(|error| format!("source snapshot: {error}"))?;
    captured.insert(path, text.clone());
    Ok(text)
}

/// Parse captured Cargo manifest text, preserving its original path in errors.
/// Inputs are the source path and frozen text. Output is a TOML document; no source file changes.
fn parse_manifest(path: &Path, text: &str) -> Result<DocumentMut, String> {
    text.parse()
        .map_err(|error| format!("{}: {error}", path.display()))
}

/// Find a nested TOML item without panicking when a required setting is absent.
/// Inputs are a document and key path. Output borrows the optional setting.
fn manifest_item<'a>(manifest: &'a DocumentMut, keys: &[&str]) -> Option<&'a Item> {
    keys.iter()
        .try_fold(manifest.as_item(), |item, key| item.get(*key))
}

/// Read either Cargo lint syntax: a level string or a table containing level.
/// Input is a parsed TOML item. Output is its optional borrowed level string.
fn lint_level(item: &Item) -> Option<&str> {
    item.as_str()
        .or_else(|| item.get("level").and_then(Item::as_str))
}

/// Find actual Rust files recursively without Git metadata or following symbolic links.
/// Inputs are a package directory and output set. Build and evidence directories are excluded.
fn discover_sources(directory: &Path, sources: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    for entry in
        fs::read_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?
    {
        let entry = entry.map_err(|error| error.to_string())?;
        let kind = entry.file_type().map_err(|error| error.to_string())?;
        let path = entry.path();
        if kind.is_symlink() {
            return Err(format!(
                "foreign source discovery refuses symbolic links: {}",
                path.display()
            ));
        }
        if kind.is_dir() {
            if !["target", ".artifacts", ".git"]
                .iter()
                .any(|name| entry.file_name() == *name)
            {
                discover_sources(&path, sources)?;
            }
        } else if kind.is_file() && path.extension().is_some_and(|extension| extension == "rs") {
            sources.insert(path.canonicalize().map_err(|error| error.to_string())?);
        }
    }
    Ok(())
}

/// Flatten lexical tokens while retaining group delimiters and treating literals as indivisible values.
/// Input tokens omit comments. Output never treats words inside strings or documentation as code.
fn flatten(tokens: TokenStream) -> Vec<String> {
    let mut flat = Vec::new();
    for token in tokens {
        match token {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                flat.push(open.to_owned());
                flat.extend(flatten(group.stream()));
                flat.push(close.to_owned());
            }
            other => flat.push(other.to_string()),
        }
    }
    flat
}

/// Identify a contiguous token sequence without reading inside literal strings.
/// Inputs are flattened tokens and a structural pattern. Output reports whether the pattern occurs.
fn contains(tokens: &[String], pattern: &[&str]) -> bool {
    tokens.windows(pattern.len()).any(|window| {
        window
            .iter()
            .map(String::as_str)
            .eq(pattern.iter().copied())
    })
}

/// Discover direct C exports and the two current transport macro forms.
/// This state tracks source symbols and macro definitions, rather than numerical operations.
#[derive(Default)]
struct Exports {
    names: BTreeSet<String>,
    definitions: BTreeMap<String, Vec<MacroArm>>,
    used: BTreeSet<String>,
    error: Option<String>,
}

impl Exports {
    /// Record one source export or retain a duplicate/non-ABI-name diagnostic.
    /// Input is a Rust identifier. This mutates the discovered symbol set without executing code.
    fn insert(&mut self, name: String) {
        if !name.starts_with("dopt_") || !self.names.insert(name.clone()) {
            self.error = Some(format!(
                "foreign source policy: duplicate or non-dopt_ export {name}"
            ));
        }
    }

    /// Require every transport macro arm to forward its name into one C export.
    /// Input is collected syntax. Output rejects unsupported matchers and expansions without counting exported symbols.
    fn finish(&self) -> Result<(), String> {
        let mut required = self.used.clone();
        required.extend(self.definitions.keys().cloned());
        for name in &required {
            let arms = self.definitions.get(name).ok_or_else(|| {
                format!("foreign source policy: missing local export macro {name}")
            })?;
            let patterns: &[&str] = if name == "export" {
                &[
                    "$(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) error = $error:expr; $body:block",
                    "$(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) error = $error:expr; outputs = [$($output:ident),+ $(,)?]; $body:block",
                ]
            } else {
                &["$name:ident, $ty:ty, $variant:ident, $convert:expr, $label:literal"]
            };
            let expected = patterns
                .iter()
                .map(|pattern| TokenStream::from_str(pattern).map(flatten))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| format!("invalid supported transport grammar: {error}"))?;
            let mut matchers = BTreeSet::new();
            for arm in arms {
                let matcher = flatten(arm.matcher.clone());
                if !expected.contains(&matcher) || !matchers.insert(matcher) {
                    return Err(format!(
                        "foreign source policy: unsupported or duplicate {name} macro matcher; update the source checker before qualification"
                    ));
                }
                let expansion = flatten(arm.expansion.clone());
                let valid = if name == "export" {
                    contains(
                        &expansion,
                        &[
                            "#",
                            "[",
                            "unsafe",
                            "(",
                            "no_mangle",
                            ")",
                            "]",
                            "pub",
                            "unsafe",
                            "extern",
                            "\"C\"",
                            "fn",
                            "$",
                            "name",
                            "(",
                        ],
                    ) && expansion
                        .iter()
                        .filter(|token| token.as_str() == "no_mangle")
                        .count()
                        == 1
                } else {
                    contains(&expansion, &["export", "!", "{"])
                        && contains(&expansion, &["fn", "$", "name", "("])
                        && expansion
                            .iter()
                            .filter(|token| token.as_str() == "export")
                            .count()
                            == 1
                };
                if !valid || expansion.iter().any(|token| token == "export_name") {
                    return Err(format!(
                        "foreign source policy: unsupported {name} export macro arm; update the source checker before qualification"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One declarative macro arm, with its input matcher and emitted token template kept separate.
struct MacroArm {
    matcher: TokenStream,
    expansion: TokenStream,
}

impl Parse for MacroArm {
    /// Parse a parenthesized matcher followed by a braced expansion.
    /// Input is one macro arm. Output rejects other delimiters and leaves semicolon separators to the caller.
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let matcher: TokenTree = input.parse()?;
        let TokenTree::Group(matcher) = matcher else {
            return Err(input.error("expected a parenthesized transport macro matcher"));
        };
        if matcher.delimiter() != Delimiter::Parenthesis {
            return Err(input.error("expected a parenthesized transport macro matcher"));
        }
        input.parse::<Token![=>]>()?;
        let expansion: TokenTree = input.parse()?;
        let TokenTree::Group(expansion) = expansion else {
            return Err(input.error("expected a braced transport macro expansion"));
        };
        if expansion.delimiter() != Delimiter::Brace {
            return Err(input.error("expected a braced transport macro expansion"));
        }
        Ok(Self {
            matcher: matcher.stream(),
            expansion: expansion.stream(),
        })
    }
}

impl<'ast> Visit<'ast> for Exports {
    /// Collect an explicitly unmangled C function and visit its nested syntax.
    /// Input is a parsed function. Output updates names or a diagnostic; export_name attributes require checker review.
    fn visit_item_fn(&mut self, function: &'ast ItemFn) {
        let mut unmangled = false;
        for attribute in &function.attrs {
            let meta = if attribute.path().is_ident("unsafe") {
                attribute.parse_args::<Meta>().ok()
            } else {
                Some(attribute.meta.clone())
            };
            if let Some(meta) = meta {
                if meta.path().is_ident("export_name") {
                    self.error = Some(
                        "foreign source policy: export_name requires source checker review"
                            .to_owned(),
                    );
                }
                unmangled |= meta.path().is_ident("no_mangle");
            }
        }
        if unmangled {
            if function
                .sig
                .abi
                .as_ref()
                .and_then(|abi| abi.name.as_ref())
                .map(LitStr::value)
                .as_deref()
                != Some("C")
            {
                self.error = Some(
                    "foreign source policy: an unmangled export must declare extern C".to_owned(),
                );
            } else {
                self.insert(function.sig.ident.to_string());
            }
        }
        syn::visit::visit_item_fn(self, function);
    }

    /// Collect transport macro definitions and parse their current invocation syntax.
    /// Input is one macro item. Unknown export-producing macros and include-generated items require checker review.
    fn visit_item_macro(&mut self, item: &'ast ItemMacro) {
        if item.mac.path.is_ident("macro_rules") {
            let name = item
                .ident
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_default();
            let flat = flatten(item.mac.tokens.clone());
            if ["export", "scalar_accessor"].contains(&name.as_str()) {
                match Punctuated::<MacroArm, Token![;]>::parse_terminated
                    .parse2(item.mac.tokens.clone())
                {
                    Ok(arms) if !arms.is_empty() => {
                        if self
                            .definitions
                            .insert(name.clone(), arms.into_iter().collect())
                            .is_some()
                        {
                            self.error = Some(format!(
                                "foreign source policy: duplicate transport macro {name}"
                            ));
                        }
                    }
                    Ok(_) => {
                        self.error = Some(format!(
                            "foreign source policy: empty transport macro {name}"
                        ));
                    }
                    Err(error) => {
                        self.error = Some(format!(
                            "foreign source policy: unsupported {name} macro definition: {error}"
                        ));
                    }
                }
            } else if flat.iter().any(|token| {
                ["no_mangle", "export_name", "export", "scalar_accessor"].contains(&token.as_str())
            }) {
                self.error = Some(format!(
                    "foreign source policy: unsupported export-producing macro {name}"
                ));
            }
            return;
        }
        let parsed = if item.mac.path.is_ident("export") {
            self.used.insert("export".to_owned());
            syn::parse2::<ExportInput>(item.mac.tokens.clone()).map(|input| input.name)
        } else if item.mac.path.is_ident("scalar_accessor") {
            self.used
                .extend(["scalar_accessor".to_owned(), "export".to_owned()]);
            syn::parse2::<ScalarInput>(item.mac.tokens.clone()).map(|input| input.name)
        } else {
            if item.mac.path.is_ident("include") {
                self.error = Some(
                    "foreign source policy: include-generated C API items require checker review"
                        .to_owned(),
                );
            }
            return;
        };
        match parsed {
            Ok(name) => self.insert(name.to_string()),
            Err(error) => {
                self.error = Some(format!(
                    "foreign source policy: unsupported export invocation: {error}"
                ));
            }
        }
    }
}

struct ExportInput {
    name: Ident,
}

impl Parse for ExportInput {
    /// Parse an export invocation, including an optional prepared-output clause before its body.
    /// Input is a macro token stream. Output keeps the name; unknown clauses and trailing tokens fail.
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let _attributes = input.call(Attribute::parse_outer)?;
        let signature: Signature = input.parse()?;
        let error: Ident = input.parse()?;
        if error != "error" {
            return Err(syn::Error::new(
                error.span(),
                "expected error output binding",
            ));
        }
        input.parse::<Token![=]>()?;
        input.parse::<Expr>()?;
        input.parse::<Token![;]>()?;
        if input.peek(Ident) {
            let clause: Ident = input.parse()?;
            if clause != "outputs" {
                return Err(syn::Error::new(
                    clause.span(),
                    "expected outputs clause or function body",
                ));
            }
            input.parse::<Token![=]>()?;
            let outputs;
            syn::bracketed!(outputs in input);
            let names = Punctuated::<Ident, Token![,]>::parse_terminated(&outputs)?;
            if names.is_empty() {
                return Err(outputs.error("outputs requires at least one output name"));
            }
            input.parse::<Token![;]>()?;
        }
        input.parse::<syn::Block>()?;
        Ok(Self {
            name: signature.ident,
        })
    }
}

struct ScalarInput {
    name: Ident,
}

impl Parse for ScalarInput {
    /// Parse a scalar accessor's name, type, variant, conversion, and label.
    /// Input is a macro token stream. Output retains the export name without a per-accessor list.
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![,]>()?;
        input.parse::<Type>()?;
        input.parse::<Token![,]>()?;
        input.parse::<Ident>()?;
        input.parse::<Token![,]>()?;
        input.parse::<Expr>()?;
        input.parse::<Token![,]>()?;
        input.parse::<LitStr>()?;
        Ok(Self { name })
    }
}
