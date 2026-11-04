//! Protect the defaults of a stored-data domain, the replacement-row workbook path, and stored-row display text.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::workbook::{CellValue, WorkbookLimits, write_xlsx};
use designopt_xray::workbook::{
    configuration_workbook, read_xray_workbook, read_xray_workbook_with_samples,
};
use designopt_xray::{
    JobControl, OKABE_ITO, StoredDataOptions, XRayDomain, XRayResourceLimits, XRaySampleData,
    XRaySession, XRaySourceMode, compute_stored_projections,
};
use ndarray::{Array2, array};
use std::path::PathBuf;

/// Remove a scratch file when the test ends, also after a failed assertion.
struct ScratchFile(PathBuf);

impl Drop for ScratchFile {
    /// Delete the file. A missing file is not an error.
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Build unnamed sample data with the given design columns and one performance column.
fn unnamed_data(designs: Array2<f64>) -> XRaySampleData {
    let rows = designs.nrows();
    XRaySampleData::new(
        designs.view(),
        Array2::zeros((rows, 1)).view(),
        None,
        vec![],
        vec![],
    )
    .unwrap()
}

/// Default bounds extend each observed range by 2 percent at each end, give a constant column a half-width,
/// and clip each bound to the finite float range. Missing names, no limits, and the Okabe-Ito colors complete the domain.
/// This protects against a stored-data domain that needs hand-built bounds or fails on a constant column.
#[test]
fn stored_data_defaults_extend_each_observed_range_by_two_percent() {
    let designs = array![
        [0.0, 5.0, -f64::MAX],
        [10.0, 5.0, -f64::MAX / 2.0],
        [4.0, 5.0, -f64::MAX / 4.0]
    ];
    let domain =
        XRayDomain::from_stored_data(unnamed_data(designs), &StoredDataOptions::default()).unwrap();
    let config = domain.config();
    let names: Vec<&str> = config.variables.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names, ["x1", "x2", "x3"]);
    assert_eq!(config.quantities[0].name, "q1");
    assert_eq!(config.quantities[0].lower, f64::NEG_INFINITY);
    assert_eq!(config.quantities[0].upper, f64::INFINITY);
    assert_eq!(config.quantities[0].violation_color, OKABE_ITO[0]);
    // Range 10 gives a margin of 0.2 at each end.
    assert!((config.variables[0].lower + 0.2).abs() < 1e-12);
    assert!((config.variables[0].upper - 10.2).abs() < 1e-12);
    // A constant column of value 5 gets the half-width max(|5|, 1) / 2 = 2.5.
    assert_eq!(
        (config.variables[1].lower, config.variables[1].upper),
        (2.5, 7.5)
    );
    // The lower end next to the largest float overflows and is clipped back to it.
    assert_eq!(config.variables[2].lower, -f64::MAX);
    assert!(config.variables[2].upper.is_finite());
    // The solution box equals the design space.
    assert!(
        config
            .variables
            .iter()
            .all(|v| v.box_lower == v.lower && v.box_upper == v.upper)
    );
    assert_eq!(config.desired_pairs.len(), 3);
}

/// A color override replaces the palette. A wrong number of colors is an error, not a silent truncation.
#[test]
fn stored_data_color_override_replaces_the_palette() {
    let data = unnamed_data(array![[0.0, 0.0], [1.0, 1.0]]);
    let options = StoredDataOptions {
        quantity_colors: Some(vec![[1, 2, 3]]),
        ..Default::default()
    };
    let domain = XRayDomain::from_stored_data(data.clone(), &options).unwrap();
    assert_eq!(domain.config().quantities[0].violation_color, [1, 2, 3]);
    let wrong = StoredDataOptions {
        quantity_colors: Some(vec![[1, 2, 3], [4, 5, 6]]),
        ..Default::default()
    };
    assert!(XRayDomain::from_stored_data(data, &wrong).is_err());
}

/// With replacement rows, the file reader does not read the Stored Samples sheet or parse its physical-column option.
/// This protects against a malformed or large stored sheet blocking a valid replacement.
#[test]
fn replacement_rows_skip_the_stored_samples_sheet_of_a_workbook() {
    let data = unnamed_data(array![[0.0, 0.0], [1.0, 1.0]]);
    let domain = XRayDomain::from_stored_data(data.clone(), &Default::default()).unwrap();
    let mut workbook = configuration_workbook(domain.config()).unwrap();
    let stored = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Stored Samples")
        .unwrap();
    stored.rows = vec![vec![CellValue::Error("malformed stored sheet".into())]];
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    options.rows.last_mut().unwrap()[1] = CellValue::Text("not a JSON list".into());
    let path = std::env::temp_dir().join(format!(
        "designopt-xray-skip-stored-{}.xlsx",
        std::process::id()
    ));
    let _scratch = ScratchFile(path.clone());
    write_xlsx(&path, &workbook, &WorkbookLimits::default()).unwrap();
    let limits = XRayResourceLimits::default();
    assert!(read_xray_workbook(&path, "", "", &limits, &WorkbookLimits::default()).is_err());
    let config =
        read_xray_workbook_with_samples(&path, &limits, &WorkbookLimits::default(), data.clone())
            .unwrap();
    assert_eq!(config.source_mode(), XRaySourceMode::Stored);
    assert_eq!(config.sample_data.unwrap().number_rows(), 2);
}

/// A name that starts like a spreadsheet formula leaves the CSV as text, and the selected-row summary names the source.
/// This protects against formula injection through workbook names and a stored plot that says "Model response".
#[test]
fn stored_export_guards_formula_names_and_summarizes_the_stored_response() {
    let designs = array![[0.5, 0.5], [0.4, 0.4]];
    let performance = array![[2.0], [0.0]];
    let data = XRaySampleData::new(
        designs.view(),
        performance.view(),
        None,
        vec![" =x".into(), "y".into()],
        vec!["q".into()],
    )
    .unwrap();
    let options = StoredDataOptions {
        quantity_upper: Some(vec![1.0]),
        ..Default::default()
    };
    let domain = XRayDomain::from_stored_data(data, &options).unwrap();
    let control = JobControl::new(30.0).unwrap();
    let result = compute_stored_projections(&domain, 0, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let csv = String::from_utf8(session.results_csv().unwrap()).unwrap();
    let first_row = csv.lines().nth(1).unwrap();
    assert!(first_row.contains(",' =x,y,"), "{first_row}");
    let selected = session.select_nearest(0, 0.4, 0.4).unwrap();
    assert_eq!(
        selected.response_summary(true),
        "Stored response: available; Physical feasibility: not required"
    );
}

/// The native GUI opens a stored source and draws every stored row without a model or a window.
/// This protects against a stored source that the GUI rejects or draws as an empty model workflow.
#[cfg(feature = "gui")]
#[test]
fn native_gui_renders_stored_rows_without_a_model() {
    let data = unnamed_data(array![[0.0, 0.0], [1.0, 1.0], [0.5, 0.25]]);
    let domain = XRayDomain::from_stored_data(data, &StoredDataOptions::default()).unwrap();
    let control = JobControl::new(30.0).unwrap();
    let result = compute_stored_projections(&domain, 0, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let registry = designopt_xray::EvaluatorRegistry::default();
    let mut app = designopt_xray::gui::XRayApp::new(session, registry, 0);
    let output = app.render_headless(1280.0, 900.0).unwrap();
    assert_eq!(output.displayed_panels, 1);
    assert_eq!(output.displayed_samples, 3);
    assert!(app.last_error().is_none());
}
