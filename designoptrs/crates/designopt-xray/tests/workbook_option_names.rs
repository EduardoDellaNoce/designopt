//! Protect the exact Other Options names of X-Ray workbooks in the reader and the writer.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::workbook::{CellValue, WorkbookData, WorkbookLimits, read_workbook};
use designopt_sso::{RequirementSpace, TrimmingOrderMode};
use designopt_xray::workbook::{configuration_from_workbook, configuration_workbook};
use designopt_xray::{ProjectionView, XRayConfig, XRayResourceLimits};

/// Read the shipped crash workbook as a cell tree.
fn crash_workbook() -> WorkbookData {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/XRayInputCarCrash.xlsx");
    read_workbook(path, &WorkbookLimits::default()).unwrap()
}

/// Return a copy of `workbook` with one more Other Options row.
fn with_option(workbook: &WorkbookData, name: &str, value: CellValue) -> WorkbookData {
    let mut workbook = workbook.clone();
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    options.rows.push(vec![CellValue::Text(name.into()), value]);
    workbook
}

/// Read a workbook cell tree with the crash model identity.
fn read(workbook: &WorkbookData) -> designopt_xray::Result<XRayConfig> {
    configuration_from_workbook(
        workbook,
        "examples.constant_force_crash",
        "1",
        &XRayResourceLimits::default(),
    )
}

/// Protects exact option names: snake_case names map to their fields, and any other name fails, blank or not.
/// The regression is a reader that accepts spelling variants, or that skips an unknown name when its value is blank.
/// Regression: the two readers accepted different Boolean and enumerated text for the same option.
#[test]
fn other_options_names_are_exact_and_checked_before_values() {
    let workbook = crash_workbook();
    let base = read(&workbook).unwrap();
    assert_eq!(base.samples_per_pair, 1000);
    let changed = with_option(
        &with_option(&workbook, "initial_view", CellValue::Text("Matrix".into())),
        "reuse_transposed_pair_samples",
        CellValue::Text("TRUE".into()),
    );
    let config = read(&changed).unwrap();
    assert_eq!(config.projection_view, ProjectionView::Matrix);
    assert!(config.reuse_samples_of_equivalent_pairs);
    // Values go through the shared literal grammar first, then the DesignOptPy checks:
    // surrounding white space and ASCII letter case do not matter, and a quoted or numeric Boolean is a Boolean.
    let option = |name: &str, value: &str| {
        read(&with_option(&workbook, name, CellValue::Text(value.into())))
    };
    assert_eq!(
        option("initial_view", " Matrix ").unwrap().projection_view,
        ProjectionView::Matrix
    );
    assert_eq!(
        option("initial_view", "''").unwrap().projection_view,
        ProjectionView::Normal
    );
    for flag in ["'TRUE'", "1.0"] {
        assert!(
            option("reuse_transposed_pair_samples", flag)
                .unwrap()
                .reuse_samples_of_equivalent_pairs,
            "{flag}"
        );
    }
    for (name, value) in [
        ("reuse_transposed_pair_samples", "yes"),
        ("reuse_transposed_pair_samples", "2"),
        ("marker_colors_criterion", "'worst\""),
        ("marker_colors_criterion", "''"),
        ("initial_view", "sideways"),
    ] {
        let error = option(name, value).expect_err(value);
        assert!(error.to_string().contains(name), "{name} {value}: {error}");
    }
    // `[]`, `[ ]`, and a blank value keep the default. A row without a name is ignored.
    let unchanged = with_option(
        &with_option(
            &workbook,
            "maximum_evaluation_batch_size",
            CellValue::Text("[]".into()),
        ),
        "  ",
        CellValue::Text("ignored".into()),
    );
    assert_eq!(read(&unchanged).unwrap().batch_size, base.batch_size);
    assert_eq!(
        option("maximum_evaluation_batch_size", "[ ]")
            .unwrap()
            .batch_size,
        base.batch_size
    );
    for name in [
        "Monitor",
        "Initial View",
        "Number Of Samples Per Plot",
        "samples_per_pair",
        "monitor ",
        "evaluator",
    ] {
        for value in [CellValue::Empty, CellValue::Number(3.0)] {
            let error = read(&with_option(&workbook, name, value)).unwrap_err();
            assert!(error.to_string().contains(name), "{name}: {error}");
        }
    }
    assert!(read(&with_option(&workbook, "monitor", CellValue::Number(1.0))).is_err());
}

/// Every Other Options name of the DesignOptPy reader reads with a valid value: the evaluation batch size, the sampler
/// options, the style, patch, and legend rows, and the physical limits. The native name `batch_size` fails, and a
/// style key without a native element fails with its name and the native keys.
/// Fixture: the shipped crash workbook (a model source without physical quantities) with one more row.
/// Regression: a DesignOptPy workbook name is rejected by the native reader.
#[test]
fn shared_option_names_include_style_sampling_and_physical_limits() {
    let workbook = crash_workbook();
    let read_row = |name: &str, value: &str| {
        read(&with_option(&workbook, name, CellValue::Text(value.into())))
    };
    for (name, value) in [
        ("maximum_evaluation_batch_size", "7"),
        ("sampling_options", "{}"),
        ("plot_options_valid", "{'marker','o'}"),
        ("plot_options_bad", "{'s',30}"),
        ("plot_options_physically_infeasible", "{'edgecolors','k'}"),
        ("plot_options_intervals", "{'linestyle','none'}"),
        ("plot_options_box", "{'linewidth',2}"),
        ("axis_labels_options", "{'fontsize',12}"),
        ("legend_options", "{'fontsize',9}"),
        ("draggable_lines_color", "#4477AA"),
        ("draggable_line_options", "{'color','red'}"),
        ("patch_relative_width", "0,05"),
        ("patch_alpha", "0.2"),
        ("patch_options", "{'facecolor','none'}"),
        ("physical_lower", "-1"),
        ("physical_upper", "0"),
    ] {
        if let Err(error) = read_row(name, value) {
            panic!("{name} = {value}: {error}");
        }
    }
    let config = read_row("maximum_evaluation_batch_size", "7").unwrap();
    assert_eq!(config.batch_size, 7);
    let error = read_row("batch_size", "7").unwrap_err();
    assert!(error.to_string().contains("'batch_size'"), "{error}");
    let error = read_row("plot_options_valid", "{'zorder',3}").unwrap_err();
    assert!(
        error.to_string().contains(
            "workbook option 'plot_options_valid' key 'zorder' has no native X-Ray implementation; the native keys are marker, s, facecolors, edgecolors, linewidths, alpha"
        ),
        "{error}"
    );
}

/// Protects the writer names: a written workbook uses the reader's names and reads back to the same options.
/// The regression is a writer row that its own reader rejects, or a lost value.
/// Regression: the reader accepted only JSON optimization options, and the writer lost them for DesignOptPy.
/// Regression: the native sheet silently supplied a shared option value that DesignOptPy cannot see.
/// Regression: the writer rounded a count above 2^53 to the nearest double instead of failing.
/// Regression: the `optimization_options` cell could not hold `requirement_space`, so a workbook lost
/// the requirement space of the optimization, and DesignOptPy read another one than this reader.
/// Regression: the cell left out `leanness_order`, so a workbook lost a nondefault leanness order.
#[test]
fn written_other_options_use_the_reader_names() {
    let mut config = read(&crash_workbook()).unwrap();
    config.monitor = 3;
    config.maximum_number_of_plots_per_row = 5;
    config.projection_view = ProjectionView::Matrix;
    config.requirement_space = RequirementSpace::Omega1;
    let mut optimization = config.effective_optimization_options();
    optimization.trimming.slack = 0.3;
    optimization.exploration_samples = vec![10, 20];
    optimization.trimming.maximum_passes = None;
    optimization.leanness_order = TrimmingOrderMode::ScoreDescending;
    config.optimization_options = Some(optimization);
    let workbook = configuration_workbook(&config).unwrap();
    let options = workbook
        .sheets
        .iter()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    let names: Vec<String> = options.rows[1..]
        .iter()
        .map(|row| match &row[0] {
            CellValue::Text(name) => name.clone(),
            other => panic!("option name cell {other:?}"),
        })
        .collect();
    assert_eq!(
        names,
        [
            "monitor",
            "maximum_number_of_plots_per_row",
            "number_samples_per_plot",
            "marker_colors_criterion",
            "initial_view",
            "reuse_transposed_pair_samples",
            "optimization_options",
            "maximum_evaluation_batch_size",
        ]
    );
    // Without the native JSON sheet, the Other Options rows alone carry these values.
    let mut shared = workbook.clone();
    shared
        .sheets
        .retain(|sheet| sheet.name != "Native Configuration");
    let reread = read(&shared).unwrap();
    assert_eq!(reread.monitor, 3);
    assert_eq!(reread.maximum_number_of_plots_per_row, 5);
    assert_eq!(reread.samples_per_pair, config.samples_per_pair);
    assert_eq!(reread.projection_view, ProjectionView::Matrix);
    assert_eq!(reread.requirement_space, RequirementSpace::Omega1);
    let restored = reread.optimization_options.as_ref().unwrap();
    assert_eq!(restored.trimming.slack, 0.3);
    assert_eq!(restored.exploration_samples, [10, 20]);
    assert_eq!(restored.trimming.maximum_passes, None);
    assert_eq!(restored.leanness_order, TrimmingOrderMode::ScoreDescending);
    // Every portable field reads back. The other fields are the defaults on both sides.
    assert_eq!(
        serde_json::to_value(restored).unwrap(),
        serde_json::to_value(config.optimization_options.as_ref().unwrap()).unwrap()
    );
    // With the native sheet, a blank shared row gives the default, as in DesignOptPy.
    let mut blank_monitor = workbook.clone();
    let options = blank_monitor
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    let row = options
        .rows
        .iter_mut()
        .find(|row| row[0] == CellValue::Text("monitor".into()))
        .unwrap();
    row[1] = CellValue::Empty;
    assert_eq!(read(&blank_monitor).unwrap().monitor, 1);
    // Without the cell, the requirement space is the default, also when the native sheet holds another one.
    let mut no_cell = workbook.clone();
    no_cell
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap()
        .rows
        .retain(|row| row[0] != CellValue::Text("optimization_options".into()));
    assert_eq!(
        read(&no_cell).unwrap().requirement_space,
        RequirementSpace::Omega2
    );
    // A configuration without options but with another requirement space still writes the cell.
    let mut space_only = config.clone();
    space_only.optimization_options = None;
    space_only.requirement_space = RequirementSpace::Omega3;
    let reread = read(&configuration_workbook(&space_only).unwrap()).unwrap();
    assert_eq!(reread.requirement_space, RequirementSpace::Omega3);
    assert_eq!(
        serde_json::to_value(reread.effective_optimization_options()).unwrap(),
        serde_json::to_value(space_only.effective_optimization_options()).unwrap()
    );
    // 2^53 + 1 has no exact double, so the writer fails instead of writing 2^53.
    let mut huge = config.clone();
    if let Some(options) = huge.optimization_options.as_mut() {
        options.maximum_function_evaluations = Some((1 << 53) + 1);
    }
    let error =
        configuration_workbook(&huge).expect_err("2^53 + 1 has no exact spreadsheet number");
    assert!(
        error.to_string().contains("exact spreadsheet number"),
        "{error}"
    );
}
