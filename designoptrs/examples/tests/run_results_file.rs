//! Protect the format of the structured results file `Results.json` and where a run writes it.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::DesignOptError;
use designopt_examples::run_results::{
    RUN_RESULTS_FILE, matrix, number, numbers, optional_number, read_run_results,
    run_results_document,
};
use designopt_examples::{Capabilities, RunOptions};
use ndarray::array;
use serde_json::{Value, json};

const TEXT_ONLY: Capabilities = Capabilities {
    diagnostics: false,
    figures: false,
};

/// A unique folder path below the system temporary folder. The folder is removed on drop.
struct ScratchFolder(PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path that no other test or process uses.
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(std::env::temp_dir().join(format!(
            "designopt-run-results-{label}-{}-{nonce:x}",
            std::process::id()
        )))
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that a test wrote, also when the test fails.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Read one reference vector of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

/// The helpers build the DesignOptPy results document of the G218 vector, and a `null` is an input error.
#[test]
fn run_results_encoding_matches_the_reference_vector() {
    let vector = reference_vector("G218-run-results-encoding.json");
    let settings = json!({
        "seed": 4,
        "fraction": number(0.25),
        "limit": optional_number(None),
    });
    let results = json!({
        "values": numbers([1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
        "flags": [true, false],
        "matrix": matrix(array![[1.0, 2.0], [3.0, 4.0]].view()),
        "nested": {"space": "Omega2", "count": 3, "missing": optional_number(None)},
    });
    let document = run_results_document("reference-vector", 0.5, settings, results).unwrap();
    // Exact `serde_json::Value` equality holds, because the parser has `float_roundtrip`.
    let mut expected = vector["document"].clone();
    expected["implementation"] = Value::from("DesignOptRs");
    assert_eq!(document, expected);
    assert_eq!(
        document["settings"], vector["inputs"]["settings"],
        "the settings tags equal the tagged inputs"
    );

    let with_null = run_results_document(
        "reference-vector",
        0.5,
        json!({}),
        json!({"values": [1.0, Value::Null]}),
    );
    match with_null {
        Err(DesignOptError::InvalidInput(message)) => {
            assert!(message.contains("null at results.values[1]"), "{message}");
        }
        other => panic!("a null value must be an input error, not {other:?}"),
    }
}

/// `write_results` writes nothing under `--no-save` and a complete file into a run folder.
#[test]
fn run_results_file_is_written_only_into_a_run_folder() {
    let parent = ScratchFolder::new("write");
    let unsaved = RunOptions::new("lesson", TEXT_ONLY)
        .parse(["--no-save"])
        .unwrap()
        .start()
        .unwrap();
    unsaved
        .write_results(json!({"seed": 4}), json!({"value": number(1.5)}))
        .unwrap();
    unsaved.finish().unwrap();
    assert!(!parent.0.exists(), "a run without a folder writes no file");

    let output = parent.0.to_string_lossy().into_owned();
    let saved = RunOptions::new("lesson", TEXT_ONLY)
        .parse(["--output", output.as_str()])
        .unwrap()
        .start()
        .unwrap();
    let folder = saved.folder().unwrap().to_path_buf();
    saved
        .write_results(json!({"seed": 4}), json!({"value": number(1.5)}))
        .unwrap();
    saved.finish().unwrap();
    let text = fs::read_to_string(folder.join(RUN_RESULTS_FILE)).unwrap();
    assert!(text.ends_with("}\n"), "one final newline");
    let document: Value = serde_json::from_str(&text).unwrap();
    for key in [
        "schema",
        "run_name",
        "implementation",
        "elapsed_seconds",
        "settings",
        "results",
    ] {
        assert!(document.get(key).is_some(), "missing envelope key {key}");
    }
    assert_eq!(document["schema"], "designopt.run-results/1");
    assert_eq!(document["run_name"], "lesson");
    assert_eq!(document["implementation"], "DesignOptRs");
    assert!(document["elapsed_seconds"].as_f64().unwrap() >= 0.0);
    assert_eq!(document["settings"]["seed"], 4);
    assert!(
        !folder.join(format!(".{RUN_RESULTS_FILE}.tmp")).exists(),
        "no temporary file remains"
    );
}

/// `write_results_as` writes a plain `.json` file name into the run folder and rejects every other name first.
#[test]
fn write_results_as_accepts_only_plain_json_file_names() {
    let parent = ScratchFolder::new("names");
    let output = parent.0.to_string_lossy().into_owned();
    let run = RunOptions::new("lesson", TEXT_ONLY)
        .parse(["--output", output.as_str()])
        .unwrap()
        .start()
        .unwrap();
    let folder = run.folder().unwrap().to_path_buf();
    let listing = || -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&folder)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let before = listing();
    for name in [
        "a/b.json",
        "a\\b.json",
        // A drive-relative path and an alternate data stream on Windows.
        "D:b.json",
        "ab:c.json",
        ".json",
        "b.txt",
    ] {
        let result = run.write_results_as(name, json!({"seed": 4}), json!({"value": number(1.5)}));
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{name}: {result:?}"
        );
        assert_eq!(listing(), before, "{name} wrote a file");
    }
    run.write_results_as(
        "checkpoint-product-1.json",
        json!({"seed": 4}),
        json!({"value": number(1.5)}),
    )
    .unwrap();
    assert!(folder.join("checkpoint-product-1.json").is_file());
    assert!(!folder.join(".checkpoint-product-1.json.tmp").exists());
    run.finish().unwrap();
}

/// The reader accepts a written results file and rejects foreign files with the texts of the DesignOptPy reader.
#[test]
fn read_run_results_rejects_foreign_files() {
    let folder = ScratchFolder::new("read");
    fs::create_dir_all(&folder.0).unwrap();
    let valid = run_results_document(
        "lesson",
        0.5,
        json!({"seed": 4}),
        json!({"value": number(1.5)}),
    )
    .unwrap();
    let write = |name: &str, text: &str| -> PathBuf {
        let path = folder.0.join(name);
        fs::write(&path, text).unwrap();
        path
    };
    let path = write("valid.json", &serde_json::to_string(&valid).unwrap());
    assert_eq!(read_run_results(&path).unwrap(), valid);
    let mut other = valid.clone();
    other["schema"] = Value::from("other/1");
    let mut null = valid.clone();
    null["results"]["value"] = Value::Null;
    let mut tag = valid.clone();
    tag["results"]["value"] = json!({"state": "missing"});
    let mut short = valid.clone();
    short.as_object_mut().unwrap().remove("results");
    let text = |value: &Value| serde_json::to_string(value).unwrap();
    for (name, contents, expected) in [
        (
            "schema.json",
            text(&other),
            "unsupported run results schema: other/1",
        ),
        (
            "nan.json",
            text(&valid).replace("1.5", "NaN"),
            "is not strict JSON",
        ),
        ("null.json", text(&null), "holds null at results.value"),
        (
            "tag.json",
            text(&tag),
            "holds an unknown tag at results.value",
        ),
        ("short.json", text(&short), "lacks the key results"),
        (
            "array.json",
            "[1, 2]".to_string(),
            "must hold one JSON object",
        ),
    ] {
        match read_run_results(&write(name, &contents)) {
            Err(DesignOptError::InvalidInput(message)) => {
                assert!(message.contains(expected), "{name}: {message}")
            }
            other => panic!("{name}: expected an input error, got {other:?}"),
        }
    }
}
