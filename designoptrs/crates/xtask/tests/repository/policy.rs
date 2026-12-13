//! Repository-policy acceptance of a compliant folder and rejection of each rule violation.
//! The fixtures are small disposable folders; the checks read them directly and launch no command.

use super::{check_repository, hyphenated_nouns, parse_markdown};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Disposable implementation folder, removed on drop, also after a failed assertion.
struct Fixture {
    root: PathBuf,
}

impl Fixture {
    /// Create a compliant implementation folder below the result folder of the run, or the temporary folder.
    fn new() -> Self {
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
        let fixture = Self {
            root: output.join(format!("xtr-{}-{nonce:x}", std::process::id())),
        };
        for name in ["CHANGELOG.md", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE"] {
            fixture.write(name, "text\n");
        }
        fixture.write("README.md", "![chart](media/chart.png)\n");
        fixture.write("media/chart.png", "image");
        fixture.write("python/README.md", "![chart](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptrs/media/chart.png)\n");
        fixture.write(
            "pyproject.toml",
            "[project]\nname = \"designoptrs\"\nreadme = \"python/README.md\"\n",
        );
        fixture.write(
            "src/lib.rs",
            "//! Fixture.\n/// Write the chart file.\npub fn chart() -> &'static str { \"chart\" }\n",
        );
        fixture
    }

    /// Write `text` to `relative` below the fixture root, with its parent folders.
    fn write(&self, relative: &str, text: &str) {
        let path = self.root.join(relative);
        fs::create_dir_all(path.parent().expect("fixture parent")).expect("create fixture folder");
        fs::write(path, text).expect("write fixture file");
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for Fixture {
    /// Remove the fixture folder.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Image targets come from inline, reference, and HTML images outside code, without link titles.
#[test]
fn image_targets_skip_code_and_resolve_references() {
    let text = concat!(
        "![a](one.png \"title\") <img alt=\"b\" src='two.gif'> ![c][logo] `![d](code.png)`\n",
        "~~~~\n~~~\n![e](fenced.png)\n~~~~\n`a ``` ![f](span.png) `\n",
        "`unmatched ``![g](double.png)``\n[link](four.png) ![undefined][none]\n\n[logo]: <three.svg>\n",
    );
    assert_eq!(
        parse_markdown(text).images,
        ["one.png", "two.gif", "three.svg"]
    );
}

/// A local target or heading can disappear even when every Markdown document still parses.
#[test]
fn markdown_links_check_local_files_and_rendered_headings() {
    let fixture = Fixture::new();
    fixture.write(
        "Guide book.md",
        "# API & `x_y`!\n## **API** & x_y\n[local](#api--x_y)\n",
    );
    fixture.write(
        "docs/index.md",
        concat!(
            "[duplicate][guide] [folder](../media/) [external](https://example.com/)\n",
            "[outside](../../AGENTS.md) `[ignored](missing)` Note[^1]\n",
            "~~~\n[ignored](missing)\n~~~\n\n",
            "[guide]: ../Guide%20book.md?view=1#api--x%5Fy-1\n",
            "\n[^1]: word\n",
        ),
    );
    check_repository(fixture.path(), &[]).expect("all links resolve");
    fixture.write(
        "docs/index.md",
        "[file](missing.md) [section](../Guide%20book.md#old) [case](../readme.md)\n",
    );
    let errors = check_repository(fixture.path(), &[]).expect_err("broken links");
    for target in ["missing.md", "../Guide%20book.md#old", "../readme.md"] {
        assert!(
            errors
                .lines()
                .any(|line| line.starts_with("markdown-link: ")
                    && line.contains("index.md")
                    && line.contains(target)),
            "{errors}"
        );
    }
}

/// Hyphenated nouns are found, and compound adjectives, names, options, and file names are kept.
#[test]
fn hyphenated_nouns_skip_adjectives_and_names() {
    // "~" stands for the hyphen, so that this file does not violate the rule itself.
    let text = concat!(
        "A solution~space\u{a0}study, a physical~feasibility\n/// requirement, `solution~spaces`,\n",
        "measure_choice=\"physical~feasibility\", --physical~feasibility-weight, and\n",
        "solution~spaces.png are allowed. The Solution~space of a problem, its\n",
        "physical~feasibility.\nThe solution~spaces fit.\n",
    )
    .replace('~', "-");
    assert_eq!(hyphenated_nouns(&text), [4, 5, 6]);
}

/// A compliant folder passes, and each rule violation gives a diagnostic with its rule identifier.
#[test]
fn each_rule_violation_names_its_rule() {
    let fixture = Fixture::new();
    check_repository(fixture.path(), &[]).expect("compliant fixture");
    fs::remove_file(fixture.path().join("NOTICE")).expect("remove notice");
    fixture.write("crates/one/CHANGELOG.md", "text\n");
    fixture.write("python/pyproject.toml", "[project]\nname = \"other\"\n");
    fixture.write("coverage.cfg", "[report]\nfail_under = 90\n");
    fixture.write("comment.cfg", "# No fail_under threshold.\n");
    fixture.write(
        "crates/one/README.md",
        "![remote](https://example.com/x.png)\n",
    );
    fixture.write("media/orphan.gif", "image");
    fixture.write("src/more.rs", "#[deprecated]\npub fn old() {}\n");
    fixture.write("docs/terms.md", &"The solution~spaces.\n".replace('~', "-"));
    let errors = check_repository(fixture.path(), &[]).expect_err("violations");
    for rule in [
        "implementation-file: ",
        "distribution-name: ",
        "coverage-threshold: ",
        "readme-image: ",
        "compatibility-shim: ",
        "terminology: ",
    ] {
        assert!(errors.contains(rule), "missing {rule} in\n{errors}");
    }
    assert!(errors.contains("orphan.gif"), "{errors}");
    assert!(errors.contains("x.png"), "{errors}");
    assert!(!errors.contains("comment.cfg"), "{errors}");
}
