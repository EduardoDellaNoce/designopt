//! Protect the cell values of the shared X-Ray workbook sheets: number text, blank solution bounds, colors, style
//! rows, physical limits, and the rows that the writer adds.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::workbook::{CellValue, WorkbookData};
use designopt_xray::workbook::{configuration_from_workbook, configuration_workbook};
use designopt_xray::{
    DesignVariable, LegendStyleOptions, LineStyleCode, LineStyleOptions, MarkerCode,
    MarkerStyleOptions, PaintColor, PatchStyleOptions, ProjectionSampling, QuantityOfInterest,
    TextStyleOptions, XRayConfig, XRayDisplayOptions, XRayResourceLimits, XRaySampleData,
};

/// Write the shared sheets of a model configuration with variables `x` and `y` on [0.3, 0.9] and one quantity `q`.
/// The `Native Configuration` sheet is removed, so the shared sheets alone give every value.
fn shared_workbook() -> WorkbookData {
    let variables = ["x", "y"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.3, 0.9, 0.4, 0.8).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("q", 0.0, 1.0).unwrap()];
    let config = XRayConfig::new(variables, quantities, "model").unwrap();
    let mut workbook = configuration_workbook(&config).unwrap();
    workbook
        .sheets
        .retain(|sheet| sheet.name != "Native Configuration");
    workbook
}

/// Return a copy of `workbook` with the cell of `column` in the first data row of `sheet` replaced by `value`.
fn with_cell(workbook: &WorkbookData, sheet: &str, column: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let rows = &mut workbook
        .sheets
        .iter_mut()
        .find(|item| item.name == sheet)
        .unwrap()
        .rows;
    let index = rows[0]
        .iter()
        .position(|cell| *cell == CellValue::Text(column.into()))
        .unwrap();
    rows[1][index] = value;
    workbook
}

/// Return a copy of `workbook` with the value of the Other Options row `name` replaced by `value`.
fn with_option(workbook: &WorkbookData, name: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    let row = options
        .rows
        .iter_mut()
        .find(|row| row[0] == CellValue::Text(name.into()))
        .unwrap();
    row[1] = value;
    workbook
}

/// Read a workbook cell tree with the model identity of `shared_workbook`.
fn read(workbook: &WorkbookData) -> designopt_xray::Result<XRayConfig> {
    configuration_from_workbook(workbook, "model", "1", &XRayResourceLimits::default())
}

/// Protects the shared number token of the numeric sheets and the decimal comma of the real-scalar Other Options.
/// Regression: the same text read as a limit in one reader and failed in the other.
#[test]
fn numeric_sheet_text_uses_the_shared_number_token() {
    let workbook = shared_workbook();
    let text = |value: &str| CellValue::Text(value.into());
    let quantities = "Quantities of Interest";
    let upper = read(&with_cell(
        &workbook,
        quantities,
        "Critical Upper Value",
        text("INF"),
    ))
    .unwrap();
    assert_eq!(upper.quantities[0].upper, f64::INFINITY);
    // The text `nan` means not given, as a blank cell does, so a blank lower limit removes that side.
    let lower = read(&with_cell(
        &workbook,
        quantities,
        "Critical Lower Value",
        text("nan"),
    ))
    .unwrap();
    assert_eq!(lower.quantities[0].lower, f64::NEG_INFINITY);
    let variables = "Design Variables";
    let bound = read(&with_cell(
        &workbook,
        variables,
        "Design Space Upper Bound",
        text("1d0"),
    ))
    .unwrap();
    assert_eq!(bound.variables[0].upper, 1.0);
    for rejected in ["1_000", "1e999"] {
        let changed = with_cell(
            &workbook,
            variables,
            "Design Space Upper Bound",
            text(rejected),
        );
        let error = read(&changed).expect_err(rejected);
        assert!(
            error.to_string().contains("Design Space Upper Bound"),
            "{error}"
        );
    }
    let monitor = read(&with_option(&workbook, "monitor", text("2,0"))).unwrap();
    assert_eq!(monitor.monitor, 2);
    assert!(read(&with_option(&workbook, "monitor", text("1,5"))).is_err());
}

/// Protects the default box of blank solution bounds, computed with the box interpolation rule of both cores.
/// Regression: the two readers gave different default boxes for one file, in the last bit.
#[test]
fn blank_solution_bounds_use_the_box_interpolation_rule() {
    let workbook = shared_workbook();
    let variables = "Design Variables";
    let blank = with_cell(
        &with_cell(
            &workbook,
            variables,
            "Solution Box Lower Bound",
            CellValue::Empty,
        ),
        variables,
        "Solution Box Upper Bound",
        CellValue::Empty,
    );
    let variable = &read(&blank).unwrap().variables[0];
    assert_eq!(variable.box_lower.to_bits(), 0.45_f64.to_bits());
    assert_eq!(variable.box_upper.to_bits(), 0.75_f64.to_bits());
}

/// Protects the portable violation color forms and their Matplotlib values.
/// Regression: the same color cell drew different colors in the two readers.
#[test]
fn violation_color_text_uses_the_shared_forms() {
    let workbook = shared_workbook();
    let color = |value: &str| {
        read(&with_cell(
            &workbook,
            "Quantities of Interest",
            "Color of points where violated",
            CellValue::Text(value.into()),
        ))
        .map(|config| config.quantities[0].violation_color)
    };
    assert_eq!(color("y").unwrap(), [191, 191, 0]);
    assert_eq!(color(" Yellow ").unwrap(), [255, 255, 0]);
    assert_eq!(color("[0.5 0.5 0.5]").unwrap(), [128, 128, 128]);
    for rejected in ["0.5 0.5 0.5", "(1,0,0)", "Y", "#+f0000"] {
        assert!(color(rejected).is_err(), "{rejected}");
    }
}

/// Read a reference vector of this crate as JSON.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Read the violation color of the first quantity after `text` replaced its `Color of points where violated` cell.
fn violation_color(text: &str) -> designopt_xray::Result<[u8; 3]> {
    read(&with_cell(
        &shared_workbook(),
        "Quantities of Interest",
        "Color of points where violated",
        CellValue::Text(text.into()),
    ))
    .map(|config| config.quantities[0].violation_color)
}

/// Every case of `G045-violation-color-text.json` gives the DesignOptPy color: Matplotlib names in any letter case,
/// `C<n>` cycle colors, gray levels, hexadecimal codes of every width, and `#rgba` forms, or an error.
/// Fixture: the shared sheets of `shared_workbook` with the case text in the first violation color cell.
/// Tolerance: the bytes `round(255 * rgb)` of the Python channels compare exactly.
/// Regression: a valid Matplotlib name, gray level, or `#rgba` form is rejected, or a value differs from DesignOptPy.
#[test]
fn violation_color_text_follows_the_python_color_rules() {
    let vector = reference_vector("G045-violation-color-text.json");
    for case in vector["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let result = violation_color(text);
        if case.get("error").is_some() {
            assert!(result.is_err(), "{text}");
            continue;
        }
        let expected: Vec<u8> = case["rgb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| (255.0 * value.as_f64().unwrap()).round() as u8)
            .collect();
        assert_eq!(result.unwrap().to_vec(), expected, "{text}");
    }
}

/// Return a copy of `workbook` with one more Other Options row.
fn with_row(workbook: &WorkbookData, name: &str, value: &str) -> WorkbookData {
    let mut workbook = workbook.clone();
    workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap()
        .rows
        .push(vec![
            CellValue::Text(name.into()),
            CellValue::Text(value.into()),
        ]);
    workbook
}

/// Style cells read their portable keys: marker codes, sizes, the paint `none`, Matplotlib line style spellings, and
/// one-row RGB literals. A value outside its domain and a one-column RGB literal fail.
/// Fixture: the shared sheets of `shared_workbook` with one more style row.
/// Regression: a style value is accepted outside its domain, or a value that DesignOptPy cannot draw is accepted.
#[test]
fn style_cells_read_portable_keys_and_reject_others() {
    let workbook = shared_workbook();
    let display = |name: &str, value: &str| {
        read(&with_row(&workbook, name, value)).map(|config| config.display)
    };
    let valid = display("plot_options_valid", "{'marker','D';'s',25}").unwrap();
    assert_eq!(valid.plot_options_valid.marker, Some(MarkerCode::Diamond));
    assert_eq!(valid.plot_options_valid.s, Some(25.0));
    let bad = display("plot_options_bad", "{'facecolors','none'}").unwrap();
    assert_eq!(bad.plot_options_bad.facecolors, Some(PaintColor::None));
    let intervals = display("plot_options_intervals", "{'linestyle','dashed'}").unwrap();
    assert_eq!(
        intervals.plot_options_intervals.linestyle,
        Some(LineStyleCode::Dashed)
    );
    assert!(display("plot_options_valid", "{'alpha',1.5}").is_err());
    assert!(display("plot_options_valid", "{'marker','d'}").is_err());
    assert!(display("draggable_line_options", "{'color',[1;0;0]}").is_err());
    let line = display("draggable_line_options", "{'color',[1 0 0]}").unwrap();
    assert_eq!(line.draggable_line_options.color, Some([255, 0, 0]));
}

/// Build a stored configuration with variables `x` and `y`, the quantity `q`, and the physical quantities `m1` and
/// `m2` with the given limits, and write its workbook with the `Native Configuration` sheet.
fn stored_workbook(lower: [f64; 2], upper: [f64; 2]) -> WorkbookData {
    let variables = ["x", "y"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.3, 0.9, 0.4, 0.8).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("q", 0.0, 1.0).unwrap()];
    let mut config = XRayConfig::new(variables, quantities, "unused").unwrap();
    config.physical_quantities = ["m1", "m2"]
        .into_iter()
        .zip(lower.into_iter().zip(upper))
        .map(|(name, (lower, upper))| QuantityOfInterest::new(name, lower, upper).unwrap())
        .collect();
    let points = ndarray::array![[0.5, 0.5], [0.6, 0.7]];
    let performance = ndarray::array![[0.5], [0.2]];
    let physical = ndarray::array![[-1.5, -1.5], [-0.5, -1.5]];
    let data = XRaySampleData::new(
        points.view(),
        performance.view(),
        Some(physical.view()),
        vec!["x".into(), "y".into()],
        vec!["q".into()],
    )
    .unwrap();
    config.evaluator_id.clear();
    config.evaluator_version.clear();
    config.sample_data = Some(data);
    configuration_workbook(&config).unwrap()
}

/// Return the limits of the physical quantities of a stored workbook.
fn physical_limits(workbook: &WorkbookData) -> designopt_xray::Result<Vec<(f64, f64)>> {
    configuration_from_workbook(workbook, "", "", &XRayResourceLimits::default()).map(|config| {
        config
            .physical_quantities
            .iter()
            .map(|quantity| (quantity.lower, quantity.upper))
            .collect()
    })
}

/// The `physical_lower` and `physical_upper` rows set the limits of the named physical quantities in order. A vector
/// with another entry count fails. Without the rows, the limits are `(-inf, 0]`, also when the native sheet holds
/// other limits.
/// Fixture: a stored workbook with two physical columns, written with the limits `[-1 -2]` and `0`.
/// Regression: a vector applies to the wrong quantity, or a missing row keeps a stale native value.
#[test]
fn physical_limit_rows_set_named_physical_quantities() {
    let workbook = stored_workbook([-1.0, -2.0], [0.0, 0.0]);
    assert_eq!(
        physical_limits(&workbook).unwrap(),
        [(-1.0, 0.0), (-2.0, 0.0)]
    );
    let three = with_option(
        &workbook,
        "physical_lower",
        CellValue::Text("[-1 -2 -3]".into()),
    );
    let error = physical_limits(&three).unwrap_err();
    assert!(
        error.to_string().contains(
            "physical_lower has 3 entries; the configuration has 2 physical feasibility quantities"
        ),
        "{error}"
    );
    let column = with_option(
        &workbook,
        "physical_lower",
        CellValue::Text("[-3;-4]".into()),
    );
    assert_eq!(
        physical_limits(&column).unwrap(),
        [(-3.0, 0.0), (-4.0, 0.0)]
    );
    let mut absent = workbook.clone();
    absent
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap()
        .rows
        .retain(|row| {
            row[0] != CellValue::Text("physical_lower".into())
                && row[0] != CellValue::Text("physical_upper".into())
        });
    assert_eq!(
        physical_limits(&absent).unwrap(),
        [(f64::NEG_INFINITY, 0.0), (f64::NEG_INFINITY, 0.0)]
    );
}

/// A configuration with display options, Latin hypercube sampler options, nondefault physical limits, and a batch
/// size of 7 reads back unchanged from its workbook: the Other Options rows carry these values.
/// Fixture: a model configuration with two variables, one quantity, and two physical quantities.
/// Regression: the writer loses a shared option.
#[test]
fn written_workbooks_read_back_the_new_options() {
    let variables = ["x", "y"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.3, 0.9, 0.4, 0.8).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("q", 0.0, 1.0).unwrap()];
    let mut config = XRayConfig::new(variables, quantities, "model").unwrap();
    config.physical_quantities = vec![
        QuantityOfInterest::new("m1", -1.0, 2.0).unwrap(),
        QuantityOfInterest::new("m2", f64::NEG_INFINITY, 3.5).unwrap(),
    ];
    config.batch_size = 7;
    config.projection_sampling = ProjectionSampling {
        id: "latin-hypercube".into(),
        version: "1".into(),
        options: serde_json::json!({"scramble": false}),
    };
    config.display = XRayDisplayOptions {
        plot_options_valid: MarkerStyleOptions {
            marker: Some(MarkerCode::FilledPlus),
            s: Some(30.5),
            facecolors: Some(PaintColor::Rgb([68, 119, 170])),
            edgecolors: Some(PaintColor::None),
            linewidths: Some(0.5),
            alpha: Some(0.75),
        },
        plot_options_intervals: LineStyleOptions {
            linestyle: Some(LineStyleCode::None),
            ..Default::default()
        },
        plot_options_box: LineStyleOptions {
            color: Some([10, 20, 30]),
            linewidth: Some(2.0),
            linestyle: Some(LineStyleCode::DashDot),
            alpha: Some(0.5),
        },
        axis_labels_options: TextStyleOptions {
            fontsize: Some(11.0),
            color: Some([1, 2, 3]),
        },
        legend_options: LegendStyleOptions {
            fontsize: Some(8.0),
        },
        draggable_lines_color: Some([200, 100, 0]),
        patch_relative_width: Some(0.05),
        patch_alpha: Some(0.2),
        patch_options: PatchStyleOptions {
            facecolor: Some(PaintColor::None),
            edgecolor: Some(PaintColor::Rgb([0, 0, 0])),
            linewidth: Some(1.0),
        },
        ..Default::default()
    };
    config.validate().unwrap();
    let reread = read(&configuration_workbook(&config).unwrap()).unwrap();
    assert_eq!(reread.display, config.display);
    assert_eq!(reread.projection_sampling, config.projection_sampling);
    assert_eq!(reread.physical_quantities, config.physical_quantities);
    assert_eq!(reread.batch_size, 7);
}

/// A change of the display options keeps the numerical configuration, so retained projections stay current.
/// Fixture: the model configuration of `shared_workbook`.
/// Regression: a style edit makes evidence stale.
#[test]
fn display_options_keep_projection_evidence_current() {
    let config = read(&shared_workbook()).unwrap();
    let mut styled = config.clone();
    styled.display.legend_options.fontsize = Some(14.0);
    styled.display.patch_relative_width = Some(0.1);
    assert_eq!(
        styled.numerical_configuration().unwrap(),
        config.numerical_configuration().unwrap()
    );
}

/// The violation color `none` in any ASCII letter case fails with the message that DesignOptPy also gives.
/// Fixture: the shared sheets of `shared_workbook`.
/// Regression: `none` silently becomes black violation markers.
#[test]
fn color_none_is_rejected() {
    for text in ["none", "None", " NONE "] {
        let error = violation_color(text).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the color 'none' draws nothing; choose a visible color"),
            "{error}"
        );
    }
}

/// A unique temporary folder that a test owns and removes when it ends.
struct TemporaryFolder(std::path::PathBuf);

impl TemporaryFolder {
    /// Create an empty folder below the operating system temporary folder, named after `label`.
    fn new(label: &str) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "designopt-xray-{label}-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TemporaryFolder {
    /// Remove only this folder and the files that the test wrote into it.
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write the OpenDocument archive of one G332 vector case: `mimetype` first and stored, then the other members with
/// deflate. A `null` member text writes no member.
fn write_opendocument_case(path: &std::path::Path, case: &serde_json::Value) {
    use std::io::Write;
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("mimetype", stored).unwrap();
    zip.write_all(case["mimetype"].as_str().unwrap().as_bytes())
        .unwrap();
    for (member, key) in [
        ("META-INF/manifest.xml", "manifest_xml"),
        ("content.xml", "content_xml"),
        ("styles.xml", "styles_xml"),
    ] {
        if let Some(text) = case[key].as_str() {
            zip.start_file(member, deflated).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
    }
    std::fs::write(path, zip.finish().unwrap().into_inner()).unwrap();
}

/// Decode a vector number: a JSON number, or the nonfinite tag.
fn vector_number(value: &serde_json::Value) -> f64 {
    match value.get("state") {
        None => value.as_f64().unwrap(),
        Some(_) => match value["value"].as_str().unwrap() {
            "nan" => f64::NAN,
            "positive_infinity" => f64::INFINITY,
            "negative_infinity" => f64::NEG_INFINITY,
            other => panic!("unknown nonfinite tag {other}"),
        },
    }
}

/// The `xray-workbook` case of `G332-opendocument-readers.json`, read from an `.ods` file with `read_xray_workbook`,
/// gives the configuration of DesignOptPy: the variable names, design and solution bounds, quantity names and
/// limits (a blank lower limit is `-inf`), the desired pair, `number_samples_per_plot`, and the violation color of
/// the blank color cell from the background of the parent common style of its automatic style. The case has no
/// Stored Samples sheet, so the reader records the evaluator ID `examples.constant_force_crash` and binds no model.
/// Comparison: numbers exact; the color as the bytes `round(255 * rgb)` of the Python channels.
/// Regression: an `.ods` X-Ray workbook is rejected, or its fill colors become the default red.
#[test]
fn opendocument_workbook_follows_the_python_reference_vector() {
    let folder = TemporaryFolder::new("opendocument");
    let vector = reference_vector("G332-opendocument-readers.json");
    let case = vector["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "xray-workbook")
        .unwrap();
    let path = folder.0.join("xray-workbook.ods");
    write_opendocument_case(&path, case);
    let config = designopt_xray::workbook::read_xray_workbook(
        &path,
        "examples.constant_force_crash",
        "1",
        &XRayResourceLimits::default(),
        &designopt_io::workbook::WorkbookLimits::default(),
    )
    .unwrap();
    let expected = &case["expected"];
    let numbers = |key: &str| -> Vec<f64> {
        expected[key]
            .as_array()
            .unwrap()
            .iter()
            .map(vector_number)
            .collect()
    };
    let texts = |key: &str| -> Vec<String> {
        expected[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_owned())
            .collect()
    };
    let variables = &config.variables;
    assert_eq!(
        variables.iter().map(|v| v.name.clone()).collect::<Vec<_>>(),
        texts("variable_names")
    );
    assert_eq!(
        variables.iter().map(|v| v.lower).collect::<Vec<_>>(),
        numbers("design_lower")
    );
    assert_eq!(
        variables.iter().map(|v| v.upper).collect::<Vec<_>>(),
        numbers("design_upper")
    );
    assert_eq!(
        variables.iter().map(|v| v.box_lower).collect::<Vec<_>>(),
        numbers("solution_lower")
    );
    assert_eq!(
        variables.iter().map(|v| v.box_upper).collect::<Vec<_>>(),
        numbers("solution_upper")
    );
    let quantities = &config.quantities;
    assert_eq!(
        quantities
            .iter()
            .map(|q| q.name.clone())
            .collect::<Vec<_>>(),
        texts("quantity_names")
    );
    assert_eq!(
        quantities.iter().map(|q| q.lower).collect::<Vec<_>>(),
        numbers("quantity_lower")
    );
    assert_eq!(
        quantities.iter().map(|q| q.upper).collect::<Vec<_>>(),
        numbers("quantity_upper")
    );
    let colors = expected["violation_colors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rgb| {
            let channels = rgb.as_array().unwrap();
            [0, 1, 2].map(|index| (255.0 * channels[index].as_f64().unwrap()).round() as u8)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        quantities
            .iter()
            .map(|q| q.violation_color)
            .collect::<Vec<_>>(),
        colors
    );
    let pairs = expected["desired_pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| [0, 1].map(|index| pair[index].as_u64().unwrap() as usize))
        .collect::<Vec<_>>();
    assert_eq!(config.desired_pairs, pairs);
    assert_eq!(
        config.samples_per_pair as u64,
        expected["number_samples_per_plot"].as_u64().unwrap()
    );
    // An `.ods` file gets the identity record of an `.xlsx` file.
    let record = config.source_workbook.unwrap();
    assert_eq!(record.size_bytes, std::fs::metadata(&path).unwrap().len());
    assert_eq!(record.sha256.len(), 64);
}

/// Copy the crash workbook of this crate into `folder` as `name`, set its modification time to
/// 2000-02-29T12:34:56.1234567Z (a multiple of 100 nanoseconds, the Windows file-time resolution), and return the path.
fn timed_crash_workbook(folder: &std::path::Path, name: &str) -> std::path::PathBuf {
    let source =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/XRayInputCarCrash.xlsx");
    let path = folder.join(name);
    std::fs::copy(source, &path).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_modified(std::time::UNIX_EPOCH + std::time::Duration::new(951_827_696, 123_456_700))
        .unwrap();
    path
}

/// Read a workbook file with the registered crash evaluator ID, which binds no model.
fn read_crash_workbook(path: &std::path::Path) -> XRayConfig {
    designopt_xray::workbook::read_xray_workbook(
        path,
        "examples.constant_force_crash",
        "1",
        &XRayResourceLimits::default(),
        &designopt_io::workbook::WorkbookLimits::default(),
    )
    .unwrap()
}

/// Reading a copy of the crash workbook records its identity as DesignOptPy records it: the absolute path of the
/// copy without a Windows verbatim prefix, the file size, the modification time `2000-02-29T12:34:56.123456700Z`, and
/// the SHA-256 digest of the bytes. The session JSON holds the record in its configuration, and a restored session
/// keeps it. Fixture: `tests/data/XRayInputCarCrash.xlsx`, 14,441 bytes, whose digest was computed with Python
/// `hashlib.sha256`. Comparison: exact.
/// Regression: the import loses its provenance or writes another time format than DesignOptPy.
#[test]
fn reading_a_workbook_file_records_its_path_size_time_and_digest() {
    let folder = TemporaryFolder::new("identity");
    let path = timed_crash_workbook(&folder.0, "crash.xlsx");
    let config = read_crash_workbook(&path);
    let record = config.source_workbook.clone().unwrap();
    assert!(!record.path.starts_with(r"\\?\"), "{}", record.path);
    assert!(std::path::Path::new(&record.path).is_absolute());
    assert_eq!(
        std::fs::canonicalize(&record.path).unwrap(),
        std::fs::canonicalize(&path).unwrap()
    );
    assert_eq!(record.size_bytes, 14_441);
    assert_eq!(
        record.modified_utc.as_deref(),
        Some("2000-02-29T12:34:56.123456700Z")
    );
    assert_eq!(
        record.sha256,
        "88a16476fe63a2a032d357f45f6f4bed4decb9a21d2f77188a3423d702a1f6f1"
    );
    let session =
        designopt_xray::XRaySession::new(designopt_xray::XRayDomain::new(config).unwrap());
    let bytes = session.session_json().unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        json["configuration"]["source_workbook"]["modified_utc"],
        "2000-02-29T12:34:56.123456700Z"
    );
    let restored = designopt_xray::XRaySession::from_session_json(
        &bytes,
        &XRayResourceLimits::default(),
        &designopt_xray::SessionInputLimits::default(),
    )
    .unwrap();
    assert_eq!(restored.domain.config().source_workbook, Some(record));
}

/// Two copies of one workbook at different paths give different identity records and the same numerical
/// configuration, the text that the freshness checks compare. A workbook value tree gives no record, also when its
/// `Native Configuration` JSON holds one.
/// Regression: provenance makes evidence stale, or a value tree carries a record that no file read made.
#[test]
fn workbook_identity_does_not_change_the_numerical_configuration() {
    let folder = TemporaryFolder::new("identity-copies");
    let first = read_crash_workbook(&timed_crash_workbook(&folder.0, "first.xlsx"));
    let second = read_crash_workbook(&timed_crash_workbook(&folder.0, "second.xlsx"));
    assert_ne!(first.source_workbook, second.source_workbook);
    assert_eq!(
        first.source_workbook.as_ref().unwrap().sha256,
        second.source_workbook.as_ref().unwrap().sha256
    );
    assert_eq!(
        first.numerical_configuration().unwrap(),
        second.numerical_configuration().unwrap()
    );
    let mut native = configuration_workbook(&first).unwrap();
    let native_sheet = native
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Native Configuration")
        .unwrap();
    // A hand-written native record with an identity does not reach the value-tree result.
    let CellValue::Text(json) = &native_sheet.rows[1][1] else {
        panic!("native configuration cell is text");
    };
    let mut record: serde_json::Value = serde_json::from_str(json).unwrap();
    record["source_workbook"] = serde_json::to_value(&first.source_workbook).unwrap();
    native_sheet.rows[1][1] = CellValue::Text(record.to_string());
    let tree = configuration_from_workbook(
        &native,
        "examples.constant_force_crash",
        "1",
        &XRayResourceLimits::default(),
    )
    .unwrap();
    assert_eq!(tree.source_workbook, None);
}
