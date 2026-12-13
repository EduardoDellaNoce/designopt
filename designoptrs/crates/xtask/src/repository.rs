//! Check the repository rules of the DesignOptRs folder: layout, names, README images, and conventions.
//!
//! These checks enforce repository rules, not product behavior. They read the current files and the Cargo
//! metadata, so a new crate or file needs no inventory update, and they need no Git metadata. Each rule has an
//! identifier, which each diagnostic names:
//!
//! - `implementation-file`: the workspace root holds `README.md`, `CHANGELOG.md`, `LICENSE-MIT`,
//!   `LICENSE-APACHE`, and `NOTICE`, and no other changelog exists.
//! - `crate-name`: a crate that can be published has a name that starts with `designopt-`. No crate name ends
//!   with `-rs` or `_rs`, because the Rust API Guidelines (C-CASE) advise against this suffix.
//! - `distribution-name`: the PyPI name in each `pyproject.toml` starts with `designoptrs`.
//! - `coverage-threshold`: no configuration file sets a coverage threshold (`fail_under`).
//! - `readme-image`: a README image is a file in the `media` folder, of at most [`MEDIA_SIZE_LIMIT`] bytes.
//!   A Rust or Python source file names its file stem, as the program that makes it does. PyPI (the Python
//!   Package Index) cannot resolve a relative path, so a README that a `pyproject.toml` names as its `readme`
//!   links images with an absolute URL that starts with [`RAW_CONTENT_PREFIX`]. Every other README uses relative
//!   paths.
//! - `compatibility-shim`: no item has a `#[deprecated]` attribute. DesignOpt keeps no alias for an older
//!   interface.
//! - `terminology`: source and Markdown text writes the nouns "solution spaces" and "physical feasibility"
//!   without a hyphen. A compound adjective keeps the hyphen ("solution-space study"), and a quoted or code
//!   name keeps its spelling. The check reads the word after the term, across a line break: a plural term, no
//!   word, or a word in [`NOUN_FOLLOWERS`] marks a noun. It does not find a noun followed by another word, such
//!   as a verb.

use crate::PackageInventory;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;
use toml_edit::DocumentMut;

#[cfg(test)]
#[path = "../tests/repository/policy.rs"]
mod tests;

/// Files that the implementation folder holds at its root.
const IMPLEMENTATION_FILES: [&str; 5] = [
    "README.md",
    "CHANGELOG.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "NOTICE",
];
/// Start of the absolute image URL in a README that PyPI shows. A path below the workspace root follows it.
const RAW_CONTENT_PREFIX: &str =
    "https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptrs/";
/// Largest size of a README image in bytes. Git keeps every version of a binary file.
const MEDIA_SIZE_LIMIT: u64 = 2_000_000;
/// File name extensions of images in the `media` folder, in lowercase.
const MEDIA_EXTENSIONS: [&str; 6] = ["gif", "jpeg", "jpg", "png", "svg", "webp"];
/// File name extensions of the source and Markdown files that the `terminology` rule reads.
const PROSE_EXTENSIONS: [&str; 8] = ["rs", "md", "py", "pyi", "jl", "cpp", "hpp", "h"];
/// Terms whose noun has no hyphen, in lowercase. `\u{2d}` is the hyphen, so this list passes its own rule.
const HYPHENATED_TERMS: [&str; 2] = ["solution\u{2d}space", "physical\u{2d}feasibility"];
/// Words that follow a noun but never a compound adjective.
const NOUN_FOLLOWERS: [&str; 20] = [
    "a", "an", "are", "as", "at", "be", "by", "for", "from", "in", "is", "of", "on", "that", "the",
    "to", "was", "were", "which", "with",
];
/// Folders of build products, caches, environments, and local output. The file walk skips them at every depth.
const SKIPPED_FOLDERS: [&str; 12] = [
    "target",
    ".artifacts",
    ".git",
    ".cargo-home",
    ".venv",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
];

/// The files and crates that [`check_repository`] inspected.
#[derive(Debug, Serialize)]
pub(super) struct RepositoryInventory {
    files: usize,
    rust_files: usize,
    crates: Vec<String>,
    media: Vec<PathBuf>,
}

/// Check every rule of the module documentation for the workspace at `workspace`.
///
/// `packages` is the Cargo metadata of the workspace crates. The error lists one diagnostic per line, each with
/// its rule identifier and path. A file that cannot be read or parsed is a diagnostic too.
pub(super) fn check_repository(
    workspace: &Path,
    packages: &[PackageInventory],
) -> Result<RepositoryInventory, String> {
    // The diagnostics print each path, so they use the form without the Windows `\\?\` prefix.
    let workspace = &crate::without_extended_length_prefix(workspace);
    let mut files = Vec::new();
    discover_files(workspace, &mut files)?;
    files.sort();
    let mut errors = Vec::new();
    implementation_files(workspace, &files, &mut errors);
    crate_names(packages, &mut errors);
    let pypi_readmes = python_metadata(&files, &mut errors);
    coverage_thresholds(&files, &mut errors);
    let media = readme_images(workspace, &files, &pypi_readmes, &mut errors);
    let rust_files = rust_sources(&files, &mut errors);
    terminology(&files, &mut errors);
    if errors.is_empty() {
        Ok(RepositoryInventory {
            files: files.len(),
            rust_files,
            crates: packages
                .iter()
                .map(|package| package.package.name.clone())
                .collect(),
            media,
        })
    } else {
        Err(errors.join("\n"))
    }
}

/// Add every file below `directory` to `files`, without the folders in [`SKIPPED_FOLDERS`].
/// A symbolic link fails, because it can alias source or form a cycle.
fn discover_files(directory: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in
        fs::read_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?
    {
        let entry = entry.map_err(|error| error.to_string())?;
        let kind = entry.file_type().map_err(|error| error.to_string())?;
        let path = entry.path();
        if kind.is_symlink() {
            return Err(format!(
                "repository policy refuses symbolic links: {}",
                path.display()
            ));
        }
        if kind.is_dir() {
            if !SKIPPED_FOLDERS
                .iter()
                .any(|name| entry.file_name() == *name)
            {
                discover_files(&path, files)?;
            }
        } else if kind.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

/// Add an `implementation-file` diagnostic per missing implementation file and per extra changelog.
fn implementation_files(workspace: &Path, files: &[PathBuf], errors: &mut Vec<String>) {
    for name in IMPLEMENTATION_FILES {
        if !workspace.join(name).is_file() {
            errors.push(format!(
                "implementation-file: {}: missing",
                workspace.join(name).display()
            ));
        }
    }
    for path in files {
        let name = file_name(path).to_lowercase();
        if name.starts_with("changelog") && *path != workspace.join("CHANGELOG.md") {
            errors.push(format!(
                "implementation-file: {}: keep one CHANGELOG.md, at the root",
                path.display()
            ));
        }
    }
}

/// Add a `crate-name` diagnostic per crate name that breaks the rule of the module documentation.
fn crate_names(packages: &[PackageInventory], errors: &mut Vec<String>) {
    for package in packages {
        let package = &package.package;
        let publishable = package
            .publish
            .as_ref()
            .is_none_or(|registries| !registries.is_empty());
        if publishable && !package.name.starts_with("designopt-") {
            errors.push(format!(
                "crate-name: {}: a publishable crate starts with designopt-",
                package.name
            ));
        }
        if package.name.ends_with("-rs") || package.name.ends_with("_rs") {
            errors.push(format!(
                "crate-name: {}: remove the -rs suffix",
                package.name
            ));
        }
    }
}

/// Add a `distribution-name` diagnostic per `pyproject.toml` whose PyPI name does not start with `designoptrs`.
/// Return the README files that the `pyproject.toml` files name as `readme`; PyPI shows these files.
fn python_metadata(files: &[PathBuf], errors: &mut Vec<String>) -> Vec<PathBuf> {
    let mut readmes = Vec::new();
    for path in files
        .iter()
        .filter(|path| file_name(path) == "pyproject.toml")
    {
        let document = match read(path).and_then(|text| {
            text.parse::<DocumentMut>()
                .map_err(|error| format!("{}: {error}", path.display()))
        }) {
            Ok(document) => document,
            Err(error) => {
                errors.push(format!("distribution-name: {error}"));
                continue;
            }
        };
        let Some(project) = document.get("project") else {
            continue;
        };
        let name = project
            .get("name")
            .and_then(|item| item.as_str())
            .unwrap_or_default();
        if !name.starts_with("designoptrs") {
            errors.push(format!(
                "distribution-name: {}: PyPI name {name:?} must start with designoptrs",
                path.display()
            ));
        }
        let readme = project.get("readme").and_then(|item| {
            item.as_str()
                .or_else(|| item.get("file").and_then(|file| file.as_str()))
        });
        if let (Some(readme), Some(folder)) = (readme, path.parent()) {
            readmes.push(folder.join(readme));
        }
    }
    readmes
}

/// Add a `coverage-threshold` diagnostic per configuration file (TOML, INI, CFG, `.coveragerc`, `noxfile.py`)
/// that names `fail_under` or `fail-under` outside a full-line comment.
fn coverage_thresholds(files: &[PathBuf], errors: &mut Vec<String>) {
    for path in files {
        let name = file_name(path);
        let configuration = [".toml", ".ini", ".cfg"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
            || name == ".coveragerc"
            || name == "noxfile.py";
        if configuration
            && read(path).is_ok_and(|text| {
                // A full-line comment can explain the absence of a threshold.
                text.lines()
                    .filter(|line| !line.trim_start().starts_with(['#', ';']))
                    .map(str::to_lowercase)
                    .any(|line| line.contains("fail_under") || line.contains("fail-under"))
            })
        {
            errors.push(format!(
                "coverage-threshold: {}: remove the coverage threshold",
                path.display()
            ));
        }
    }
}

/// Add a `terminology` diagnostic per hyphenated noun in the source and Markdown files.
fn terminology(files: &[PathBuf], errors: &mut Vec<String>) {
    for path in files {
        let prose = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| PROSE_EXTENSIONS.contains(&extension));
        // A file that cannot be read is a diagnostic of another rule.
        let Some(text) = prose.then(|| read(path).ok()).flatten() else {
            continue;
        };
        for line in hyphenated_nouns(&text) {
            errors.push(format!(
                "terminology: {}:{line}: write the noun without a hyphen",
                path.display()
            ));
        }
    }
}

/// Return the line numbers of the hyphenated nouns in `text`, in order.
///
/// A term is skipped after a letter, a digit, `_`, `-`, a quote, a backtick, or `/`, and before a letter, a digit,
/// `_`, `-`, a quote, a backtick, or a file name extension. These are names, options, paths, and file names.
fn hyphenated_nouns(text: &str) -> Vec<usize> {
    let name_mark = |character: char| character.is_alphanumeric() || "_-\"'`".contains(character);
    // ASCII lowercase keeps every byte offset.
    let lower = text.to_ascii_lowercase();
    let mut lines = Vec::new();
    for term in HYPHENATED_TERMS {
        for (start, _) in lower.match_indices(term) {
            if lower[..start]
                .chars()
                .next_back()
                .is_some_and(|before| name_mark(before) || before == '/')
            {
                continue;
            }
            let mut rest = &lower[start + term.len()..];
            let plural = term.ends_with("space") && rest.starts_with('s');
            if plural {
                rest = &rest[1..];
            }
            let mut after = rest.chars();
            match after.next() {
                Some(next) if name_mark(next) => continue,
                Some('.')
                    if after
                        .next()
                        .is_some_and(|next| next.is_alphanumeric() || next == '_') =>
                {
                    continue;
                }
                _ => {}
            }
            let word: String = rest
                .trim_start_matches(|character: char| {
                    character.is_whitespace() || "#/*>!".contains(character)
                })
                .chars()
                .take_while(|character| character.is_alphabetic())
                .collect();
            if plural || word.is_empty() || NOUN_FOLLOWERS.contains(&word.as_str()) {
                lines.push(lower[..start].matches('\n').count() + 1);
            }
        }
    }
    lines.sort_unstable();
    lines
}

/// Add the `readme-image` diagnostics and return the images of the `media` folder.
fn readme_images(
    workspace: &Path,
    files: &[PathBuf],
    pypi_readmes: &[PathBuf],
    errors: &mut Vec<String>,
) -> Vec<PathBuf> {
    let media = workspace.join("media");
    for document in files.iter().filter(|path| file_name(path) == "README.md") {
        let text = match read(document) {
            Ok(text) => text,
            Err(error) => {
                errors.push(format!("readme-image: {error}"));
                continue;
            }
        };
        let shown_by_pypi = pypi_readmes
            .iter()
            .any(|readme| same_file(readme, document));
        for image in markdown_images(&text) {
            let destination = if shown_by_pypi {
                let Some(path) = image.strip_prefix(RAW_CONTENT_PREFIX) else {
                    errors.push(format!(
                        "readme-image: {}: PyPI shows it, so {image:?} must start with {RAW_CONTENT_PREFIX}",
                        document.display()
                    ));
                    continue;
                };
                workspace.join(path)
            } else if image.contains("://")
                || image.starts_with(['/', '\\'])
                || image.as_bytes().get(1) == Some(&b':')
            {
                // A rooted or drive path depends on the checkout location, like an absolute URL.
                errors.push(format!(
                    "readme-image: {}: {image:?} must be a relative path",
                    document.display()
                ));
                continue;
            } else {
                document.parent().unwrap_or(workspace).join(&image)
            };
            let in_media = destination
                .parent()
                .is_some_and(|folder| same_file(folder, &media));
            if !in_media || !destination.is_file() {
                errors.push(format!(
                    "readme-image: {}: {image:?} is not a file in media/",
                    document.display()
                ));
            }
        }
    }
    let sources: Vec<String> = files
        .iter()
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "rs" || extension == "py")
        })
        .filter_map(|path| read(path).ok())
        .collect();
    let images: Vec<PathBuf> = files
        .iter()
        .filter(|path| path.parent() == Some(media.as_path()))
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    MEDIA_EXTENSIONS.contains(&extension.to_lowercase().as_str())
                })
        })
        .cloned()
        .collect();
    for image in &images {
        let size = fs::metadata(image)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        if size > MEDIA_SIZE_LIMIT {
            errors.push(format!(
                "readme-image: {}: {size} bytes, more than {MEDIA_SIZE_LIMIT}",
                image.display()
            ));
        }
        let stem = image
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default();
        if !sources.iter().any(|source| source.contains(stem)) {
            errors.push(format!(
                "readme-image: {}: no Rust or Python file names it, so no program makes it",
                image.display()
            ));
        }
    }
    images
}

/// Return the target of each Markdown image and HTML image outside code, line by line, Markdown images first.
///
/// The scanner reads inline images (`![text](target "title")`), reference images (`![text][label]`,
/// `![text][]`, and `![label]`, resolved through their `[label]: target` definitions), and HTML images with a
/// single- or double-quoted `src`. It skips fenced code blocks (with backticks or tildes) and inline code spans.
/// It reads one line at a time, so it does not read an image whose syntax spans two lines.
fn markdown_images(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    // The open fence: its marker character and the length of its marker run.
    let mut fence: Option<(char, usize)> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        let marker = ['`', '~'].into_iter().find_map(|marker| {
            let run = trimmed.len() - trimmed.trim_start_matches(marker).len();
            (run >= 3).then_some((marker, run, trimmed[run..].trim().is_empty()))
        });
        match (fence, marker) {
            (None, Some((marker, run, _))) => fence = Some((marker, run)),
            // A closing fence has the same character, at least the same length, and no info text.
            (Some((open, length)), Some((marker, run, bare)))
                if open == marker && run >= length && bare =>
            {
                fence = None
            }
            (None, None) => lines.push(without_code_spans(line)),
            _ => {}
        }
    }
    let mut definitions = BTreeMap::new();
    for line in &lines {
        if let Some(rest) = line.trim_start().strip_prefix('[')
            && let Some((label, target)) = rest.split_once("]:")
            && let Some(target) = target.split_whitespace().next()
        {
            definitions.insert(
                label.to_lowercase(),
                target.trim_matches(['<', '>']).to_owned(),
            );
        }
    }
    let mut images = Vec::new();
    for line in &lines {
        let mut rest = line.as_str();
        while let Some(start) = rest.find("![") {
            rest = &rest[start + 2..];
            let Some(close) = rest.find(']') else {
                break;
            };
            let text = &rest[..close];
            rest = &rest[close + 1..];
            if let Some(inline) = rest.strip_prefix('(') {
                let end = inline.find(')').unwrap_or(inline.len());
                if let Some(target) = inline[..end].split_whitespace().next() {
                    images.push(target.trim_matches(['<', '>']).to_owned());
                }
                rest = &inline[end..];
                continue;
            }
            let label = match rest.strip_prefix('[') {
                Some(reference) => {
                    let end = reference.find(']').unwrap_or(reference.len());
                    rest = &reference[end..];
                    if reference[..end].is_empty() {
                        text
                    } else {
                        &reference[..end]
                    }
                }
                None => text,
            };
            // An undefined reference is literal text, not an image.
            if let Some(target) = definitions.get(&label.to_lowercase()) {
                images.push(target.clone());
            }
        }
        let mut rest = line.as_str();
        while let Some(start) = rest.find("<img") {
            rest = &rest[start + 4..];
            let Some(source) = rest.find("src=") else {
                break;
            };
            rest = &rest[source + 4..];
            let Some(quote) = rest
                .chars()
                .next()
                .filter(|quote| *quote == '"' || *quote == '\'')
            else {
                continue;
            };
            rest = &rest[1..];
            let end = rest.find(quote).unwrap_or(rest.len());
            images.push(rest[..end].to_owned());
            rest = &rest[end..];
        }
    }
    images
}

/// Return `line` without its inline code spans. A run of backticks opens a span that the next run of exactly the
/// same length closes; an unmatched run is literal text.
fn without_code_spans(line: &str) -> String {
    let mut prose = String::new();
    let mut rest = line;
    while let Some(start) = rest.find('`') {
        prose.push_str(&rest[..start]);
        let run = backtick_run(&rest[start..]);
        let after = &rest[start + run..];
        // The closing run has exactly the length of the opening run.
        let mut offset = 0;
        let close = loop {
            let Some(found) = after[offset..].find('`') else {
                break None;
            };
            let length = backtick_run(&after[offset + found..]);
            if length == run {
                break Some(offset + found);
            }
            offset += found + length;
        };
        match close {
            Some(end) => rest = &after[end + run..],
            None => {
                prose.push_str(&rest[start..start + run]);
                rest = after;
            }
        }
    }
    prose.push_str(rest);
    prose
}

/// Return the number of backticks at the start of `text`.
fn backtick_run(text: &str) -> usize {
    text.len() - text.trim_start_matches('`').len()
}

/// Parse each Rust file and add the `compatibility-shim` diagnostics. Return the file count.
fn rust_sources(files: &[PathBuf], errors: &mut Vec<String>) -> usize {
    let mut count = 0;
    for path in files
        .iter()
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
    {
        count += 1;
        let syntax = match read(path).and_then(|text| {
            syn::parse_file(&text).map_err(|error| format!("{}: {error}", path.display()))
        }) {
            Ok(syntax) => syntax,
            Err(error) => {
                errors.push(format!("rust-source: {error}"));
                continue;
            }
        };
        let mut visitor = ConventionVisitor {
            path,
            errors: &mut *errors,
        };
        visitor.visit_file(&syntax);
    }
    count
}

/// Record the `#[deprecated]` attributes.
struct ConventionVisitor<'a> {
    path: &'a Path,
    errors: &'a mut Vec<String>,
}

impl<'ast> Visit<'ast> for ConventionVisitor<'_> {
    fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
        if attribute.path().is_ident("deprecated") {
            self.errors.push(format!(
                "compatibility-shim: {}: remove the #[deprecated] item",
                self.path.display()
            ));
        }
    }
}

/// Return the file name of `path` as text, or an empty string.
fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
}

/// Read a UTF-8 file, with the path in the error.
fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Return whether two paths name the same existing file or folder.
fn same_file(left: &Path, right: &Path) -> bool {
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}
