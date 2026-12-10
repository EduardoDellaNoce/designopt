//! Protect native export round-trips and preflight rejection without requiring a visible window.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_xray::workbook::{configuration_from_workbook, configuration_workbook};
use designopt_xray::{
    BundleEvidence, JobControl, MeasuresEvaluator, XRayDomain, XRayError, XRayResourceLimits,
    XRaySession, compute_projections, demo,
};

/// Return a small current session whose inactive requirements exercise explicit infinity encoding.
fn current_session() -> XRaySession {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 16;
    config.batch_size = 7;
    config.quantities[0].active = false;
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let result =
        compute_projections(&domain, &mut model, 9, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    session
}

/// Portable JSON preserves signed infinity, full samples, current freshness, and explicit compiled model identity.
#[test]
fn session_roundtrip_retains_numeric_evidence_without_loading_model_code() {
    let session = current_session();
    let bytes = session.session_json().unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("-Infinity"));
    assert!(!text.contains("NaN"));
    let restored =
        XRaySession::from_session_json(&bytes, &XRayResourceLimits::default(), &Default::default())
            .unwrap();
    assert!(restored.projections_current());
    assert_ne!(restored.domain.identity(), session.domain.identity());
    let a = session.projection_result().unwrap();
    let b = restored.projection_result().unwrap();
    let (a, b) = (a.projections[0].arrays(), b.projections[0].arrays());
    assert_eq!(a.samples, b.samples);
    assert_eq!(a.performance_deficit, b.performance_deficit);
    let csv = restored.results_csv().unwrap();
    let reader = designopt_io::csv::CsvOptions {
        max_rows: 100,
        ..Default::default()
    };
    let rows = designopt_io::csv::read_csv(csv.as_slice(), &reader, true).unwrap();
    assert_eq!(rows.len(), 49);
    assert!(rows[0].contains(&"performance_measure:squared_radius".into()));
    let svg = restored.projection_svg(0, 900, 600).unwrap();
    assert_eq!(svg.plotted, 16);
    assert_eq!(svg.skipped, 0);
    assert!(svg.svg.contains("<path"));
}

/// The styled projection export draws the configured violation colors and texts, and the bundle export draws the same styled projection.
#[test]
fn styled_projection_export_uses_the_quantity_colors() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 64;
    config.quantities[0].violation_text = "radius too large".into();
    config.quantities[1].violation_text = "sum outside its range".into();
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let result =
        compute_projections(&domain, &mut model, 9, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let config = session.domain.config().clone();
    let style = designopt_xray::projection_style(&config).unwrap();
    assert_eq!(style.requirement_colors.len(), 2);
    let styled = session
        .projection_svg_with_style(
            0,
            &style,
            &designopt_plotting::FigureOptions::default(),
            &designopt_plotting::AxesOptions::default(),
        )
        .unwrap();
    let projection = &session.projection_result().unwrap().projections[0];
    let violated: Vec<usize> = (0..projection.len())
        .filter_map(|row| {
            let labels = projection.row_labels(row);
            labels
                .violated_requirement
                .filter(|_| !labels.model_rejected)
        })
        .collect();
    for (index, quantity) in config.quantities.iter().enumerate() {
        assert!(
            violated.contains(&index),
            "fixture violates quantity {index}"
        );
        let [r, g, b] = quantity.violation_color;
        assert!(styled.svg.contains(&format!("#{r:02x}{g:02x}{b:02x}")));
        assert!(styled.svg.contains(&quantity.violation_text));
    }
    assert!(styled.svg.contains(">Box bounds<"));
    let bundle = session.projection_svg(0, 640, 480).unwrap();
    assert!(bundle.svg.contains(">Box bounds<"));
    assert!(bundle.svg.contains("radius too large"));
    assert_eq!(bundle.plotted, styled.plotted);
}

/// Return a current session of the demo configuration after `edit`, with 64 samples per pair and seed 9.
fn styled_session(edit: impl FnOnce(&mut designopt_xray::XRayConfig)) -> XRaySession {
    let mut config = demo::configuration().unwrap();
    // With 64 samples per pair and seed 9, the first projection violates both quantities.
    config.samples_per_pair = 64;
    edit(&mut config);
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let result =
        compute_projections(&domain, &mut model, 9, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    session
}

/// The display options of the configuration reach the styled projection export, and default display options give the export style.
#[test]
fn styled_projection_export_applies_the_display_options() {
    use designopt_xray::{LineStyleCode, MarkerCode, PaintColor};
    let plain = styled_session(|_| {});
    let config = plain.domain.config();
    use designopt_plotting::style::MarkerShape;
    use designopt_plotting::{LineOptions, MarkerOptions};
    // A default violation text names the requirement and its limit instead.
    let expected = designopt_plotting::ProjectionStyle {
        requirement_colors: config
            .quantities
            .iter()
            .map(|q| q.violation_color)
            .collect(),
        requirement_labels: vec![
            "Squared radius above 0.65".to_string(),
            "Coordinate sum outside \u{2212}0.8 to 0.8".to_string(),
        ],
        valid_options: MarkerOptions {
            shape: Some(MarkerShape::Circle),
            filled: Some(true),
            outline: Some(true),
            size: Some(2.0 / 3.0),
            edge_shade: Some(0.55),
            label: Some("Good design".to_string()),
            ..MarkerOptions::default()
        },
        bad_options: MarkerOptions {
            filled: Some(true),
            outline: Some(true),
            edge_shade: Some(0.55),
            ..MarkerOptions::default()
        },
        infeasible_options: MarkerOptions {
            label: Some("Physically infeasible".to_string()),
            ..MarkerOptions::default()
        },
        interval_options: LineOptions {
            color: Some([68, 68, 68]),
            width: Some(0.8),
            dash: Some(vec![1.0, 2.0]),
            opacity: Some(0.7),
        },
        box_options: LineOptions {
            color: Some([0, 0, 0]),
            width: Some(1.9),
            ..LineOptions::default()
        },
        requirement_shapes: vec![
            MarkerShape::TriangleUp,
            MarkerShape::Square,
            MarkerShape::TriangleDown,
            MarkerShape::Diamond,
            MarkerShape::FilledCross,
            MarkerShape::FilledPlus,
        ],
        engineering_ticks: true,
        outside_color: Some([236, 236, 236]),
        interval_label: "Box bounds".to_string(),
        box_label: "Solution box".to_string(),
        items: "samples",
        outside_label: "Outside the design space".to_string(),
        legend_beside: true,
        grid: false,
        ..designopt_plotting::ProjectionStyle::default()
    };
    assert_eq!(designopt_xray::projection_style(config).unwrap(), expected);

    let session = styled_session(|config| {
        config.display.plot_options_bad.marker = Some(MarkerCode::Square);
        config.display.plot_options_bad.facecolors = Some(PaintColor::Rgb([0x12, 0x34, 0x56]));
        config.display.plot_options_intervals.linestyle = Some(LineStyleCode::None);
        config.display.axis_labels_options.fontsize = Some(18.0);
        config.display.axis_labels_options.color = Some([0x65, 0x43, 0x21]);
        config.display.legend_options.fontsize = Some(12.0);
    });
    let style = designopt_xray::projection_style(session.domain.config()).unwrap();
    assert_eq!(
        style.bad_options.shape,
        Some(designopt_plotting::style::MarkerShape::Square)
    );
    assert_eq!(style.bad_options.color, Some([0x12, 0x34, 0x56]));
    assert_eq!(style.bad_options.filled, Some(true));
    assert!(!style.plot_intervals);
    assert_eq!(
        style.axis_label_options,
        designopt_plotting::TextOptions {
            font_size: Some(18.0),
            color: Some([0x65, 0x43, 0x21]),
        }
    );
    assert_eq!(style.legend_options.font_size, Some(12.0));
    let svg = session
        .projection_svg_with_style(
            0,
            &style,
            &designopt_plotting::FigureOptions::default(),
            &designopt_plotting::AxesOptions::default(),
        )
        .unwrap();
    assert!(svg.svg.contains("#123456"));
    assert!(!svg.svg.contains(">Box bounds<"));
    assert!(
        svg.svg
            .contains("font-size=\"25\" fill=\"#654321\">x</text>")
    );
    assert!(svg.svg.contains("font-size=\"16.67\">"));
}

/// Without a marker criterion, the styled export draws every violated row in the one shared class "Bad design", as the window does.
#[test]
fn styled_projection_export_draws_one_bad_class_without_a_marker_criterion() {
    let session = styled_session(|config| {
        config.marker_criterion = None;
        config.quantities[0].violation_text = "radius too large".into();
        config.quantities[1].violation_text = "sum outside its range".into();
    });
    let config = session.domain.config();
    let style = designopt_xray::projection_style(config).unwrap();
    assert_eq!(
        style.requirement_colors,
        vec![designopt_plotting::style::BAD_COLOR]
    );
    assert_eq!(style.requirement_labels, vec!["Bad design".to_string()]);
    let projection = &session.projection_result().unwrap().projections[0];
    let violated: Vec<usize> = (0..projection.len())
        .filter_map(|row| {
            let labels = projection.row_labels(row);
            labels
                .violated_requirement
                .filter(|_| !labels.model_rejected)
        })
        .collect();
    assert!(violated.contains(&0) && violated.contains(&1));
    let svg = session
        .projection_svg_with_style(
            0,
            &style,
            &designopt_plotting::FigureOptions::default(),
            &designopt_plotting::AxesOptions::default(),
        )
        .unwrap();
    assert!(
        svg.svg
            .contains(&format!("Bad design ({})", violated.len()))
    );
    assert!(!svg.svg.contains("violates requirement"));
    for quantity in &config.quantities {
        assert!(!svg.svg.contains(&quantity.violation_text));
    }
}

/// A dense styled export keeps every mark and adds the class shares inside the solution box to the key.
#[test]
fn dense_styled_projection_export_lists_the_class_shares_in_the_box() {
    let export = |samples: usize, empty_box: bool| {
        let session = styled_session(|config| {
            config.samples_per_pair = samples;
            if empty_box {
                // A box of zero width in x_1 holds none of the random samples.
                config.variables[0].box_upper = config.variables[0].box_lower;
            }
        });
        let style = designopt_xray::projection_style(session.domain.config()).unwrap();
        session
            .projection_svg_with_style(
                0,
                &style,
                &designopt_plotting::FigureOptions::default(),
                &designopt_plotting::AxesOptions::default(),
            )
            .unwrap()
    };
    let sparse = export(64, false);
    assert!(!sparse.svg.contains(">Good design: "));
    // The note wraps into several lines; the words of the text elements, joined, hold the sentence.
    let words = |svg: &str| {
        svg.split("</text>")
            .filter_map(|element| element.rsplit_once('>').map(|(_, text)| text))
            .flat_map(str::split_whitespace)
            .collect::<Vec<_>>()
            .join(" ")
    };
    let dense = export(1600, false);
    assert_eq!(dense.plotted, 1600);
    assert!(words(&dense.svg).contains("overlap at this density; the legend lists"));
    assert!(dense.svg.contains(">Inside the solution box:"));
    assert!(dense.svg.contains(">Good design: "));
    // Without rows inside the box, the note promises no shares.
    let empty = export(1600, true);
    assert!(words(&empty.svg).contains("overlap at this density."));
    assert!(!words(&empty.svg).contains("the legend lists"));
    assert!(!empty.svg.contains(">Good design: "));
}

/// The marker area `s`, edge width `linewidths`, and opacity `alpha` reach the styled export in the units of the window.
#[test]
fn styled_projection_export_applies_marker_sizes_edge_widths_and_opacities() {
    let session = styled_session(|config| {
        let bad = &mut config.display.plot_options_bad;
        bad.s = Some(400.0);
        // 10.8 points are 15 pixels. The first projection violates the first quantity, so it draws crosses.
        bad.linewidths = Some(10.8);
        bad.alpha = Some(0.35);
        config.display.plot_options_intervals.alpha = Some(0.4);
    });
    let style = designopt_xray::projection_style(session.domain.config()).unwrap();
    assert_eq!(style.bad_options.area, Some(400.0));
    assert_eq!(style.bad_options.edge_width, Some(10.8));
    assert_eq!(style.bad_options.opacity, Some(0.35));
    assert_eq!(style.interval_options.opacity, Some(0.4));
    let svg = session
        .projection_svg_with_style(
            0,
            &style,
            &designopt_plotting::FigureOptions::default(),
            &designopt_plotting::AxesOptions::default(),
        )
        .unwrap();
    assert!(svg.svg.contains("stroke-width=\"15.00\""), "cross strokes");
    assert!(svg.svg.contains("opacity=\"0.35\""), "mark opacity");
    assert!(svg.svg.contains("stroke-opacity=\"0.40\""), "guide opacity");
}

/// A set display key that the projection figure cannot draw is an input error that names the key.
#[test]
fn styled_projection_rejects_display_keys_without_a_figure_control() {
    use designopt_xray::PaintColor;
    let rejection = |edit: &dyn Fn(&mut designopt_xray::XRayConfig), name: &str| {
        let mut config = demo::configuration().unwrap();
        edit(&mut config);
        let error = designopt_xray::projection_style(&config).unwrap_err();
        assert!(
            matches!(&error, XRayError::InvalidInput(message) if message.contains(name)),
            "{name}: {error}"
        );
    };
    rejection(
        &|config| config.display.patch_options.edgecolor = Some(PaintColor::Rgb([0; 3])),
        "patch_options",
    );
    rejection(
        &|config| config.display.draggable_lines_color = Some([0, 0, 255]),
        "draggable_lines_color",
    );
    rejection(
        &|config| config.display.plot_options_valid.edgecolors = Some(PaintColor::Rgb([0; 3])),
        "plot_options_valid key 'edgecolors'",
    );
}

/// The projection figure converts line widths from points to pixels with the factor 100/72, and the style keeps points.
#[test]
fn styled_projection_export_converts_line_widths_from_points_to_pixels() {
    let session = styled_session(|config| {
        config.display.plot_options_intervals.linewidth = Some(7.2);
        config.display.plot_options_box.linewidth = Some(7.2);
    });
    let style = designopt_xray::projection_style(session.domain.config()).unwrap();
    assert_eq!(style.interval_options.width, Some(7.2));
    assert_eq!(style.box_options.width, Some(7.2));
    let svg = session
        .projection_svg_with_style(
            0,
            &style,
            &designopt_plotting::FigureOptions::default(),
            &designopt_plotting::AxesOptions::default(),
        )
        .unwrap();
    // 7.2 points times 100/72 give 10 pixels.
    assert!(svg.svg.contains("stroke-width=\"10.00\""));
    assert!(!svg.svg.contains("stroke-width=\"7.20\""));
}

/// A `+` or `x` mark takes its stroke color from `facecolors` and its width from `linewidths`, as in Matplotlib (INT2A-R3-01).
#[test]
fn styled_projection_draws_plus_and_cross_marks_in_the_face_color() {
    use designopt_xray::{MarkerCode, PaintColor};
    // No default layer uses `#ff0000`, so every stroke in that color comes from the bad marks.
    let red = PaintColor::Rgb([0xff, 0, 0]);
    for marker in [MarkerCode::Cross, MarkerCode::Plus] {
        for (facecolors, edgecolors, drawn) in [
            (PaintColor::None, red, false),
            (red, PaintColor::None, true),
        ] {
            let session = styled_session(|config| {
                config.quantities[0].violation_text = "radius too large".into();
                config.quantities[1].violation_text = "sum outside its range".into();
                let bad = &mut config.display.plot_options_bad;
                bad.marker = Some(marker);
                bad.linewidths = Some(2.0);
                bad.facecolors = Some(facecolors);
                bad.edgecolors = Some(edgecolors);
            });
            let config = session.domain.config();
            let style = designopt_xray::projection_style(config).unwrap();
            let svg = session
                .projection_svg_with_style(
                    0,
                    &style,
                    &designopt_plotting::FigureOptions::default(),
                    &designopt_plotting::AxesOptions::default(),
                )
                .unwrap()
                .svg;
            let projection = &session.projection_result().unwrap().projections[0];
            let mut counts = [0usize; 2];
            for row in 0..projection.len() {
                let labels = projection.row_labels(row);
                assert!(!labels.model_rejected, "the fixture rejects no row");
                if let Some(k) = labels.violated_requirement {
                    counts[k] += 1;
                }
            }
            assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
            for (quantity, count) in config.quantities.iter().zip(counts) {
                let label = format!("{} ({count})", quantity.violation_text);
                assert!(svg.contains(&label), "{marker:?}: no {label}");
            }
            // 2 points are 2.78 pixels; each of the two requirement classes adds one legend key.
            let strokes = svg
                .matches("stroke=\"#ff0000\" stroke-width=\"2.78\" stroke-linecap=\"round\"")
                .count();
            if drawn {
                assert_eq!(
                    strokes,
                    counts[0] + counts[1] + 2,
                    "{marker:?}: rows and keys"
                );
            } else {
                assert!(
                    !svg.contains("#ff0000"),
                    "{marker:?}: a stroke in the edge color"
                );
            }
        }
    }
}

/// Native workbook values retain all computational inputs while overriding evaluator identity explicitly.
#[test]
fn workbook_roundtrip_retains_labels_pairs_active_masks_and_native_settings() {
    let session = current_session();
    let config = session.domain.config();
    let workbook = configuration_workbook(config).unwrap();
    let restored = configuration_from_workbook(
        &workbook,
        "compiled.other",
        "2",
        &XRayResourceLimits::default(),
    )
    .unwrap();
    assert_eq!(restored.variables, config.variables);
    assert_eq!(restored.quantities, config.quantities);
    assert_eq!(restored.parameters, config.parameters);
    assert_eq!(restored.desired_pairs, config.desired_pairs);
    assert_eq!(restored.samples_per_pair, 16);
    assert_eq!(restored.monitor, config.monitor);
    assert_eq!(
        restored.maximum_number_of_plots_per_row,
        config.maximum_number_of_plots_per_row
    );
    assert_eq!(restored.evaluator_id, "compiled.other");
    assert_eq!(restored.evaluator_version, "2");
}

/// Projection requests reject excessive work while configurations stay editable; stale exports preserve earlier evidence.
#[test]
fn resource_limits_reject_work_and_stale_exports_without_partial_results() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 666_667;
    let oversized = XRayDomain::new(config).unwrap();
    assert!(oversized.config().plan_workload().is_err());
    let mut session = current_session();
    let mut changed = session.domain.config().clone();
    changed.parameters[0].value = 2.0;
    session.domain.replace_config(changed).unwrap();
    assert!(matches!(session.results_csv(), Err(XRayError::StaleResult)));
    assert!(matches!(
        session.session_json(),
        Err(XRayError::StaleResult)
    ));
    let mut registry = demo::registry().unwrap();
    let mut config = demo::configuration().unwrap();
    config.evaluator_id = "not.compiled".into();
    assert!(registry.create(&config).is_err());
    assert!(
        registry
            .register(
                "demo.sphere",
                "1",
                std::sync::Arc::new(|| Box::new(MeasuresEvaluator {
                    evaluator: demo::measures
                }))
            )
            .is_err()
    );
}

/// A public `BundleEvidence` copy writes the bundle of the session at the copy, also after a later edit.
#[test]
fn bundle_evidence_writes_the_copied_bundle_after_the_session_changes() {
    let mut session = current_session();
    let evidence: BundleEvidence = session.bundle_evidence().unwrap();
    let mut changed = session.domain.config().clone();
    changed.parameters[0].value = 2.0;
    session.domain.replace_config(changed).unwrap();
    assert!(matches!(
        session.bundle_evidence(),
        Err(XRayError::StaleResult)
    ));
    let folder = TemporaryFolder::new("bundle-evidence");
    let files = evidence.write(folder.0.join("bundle")).unwrap();
    assert!(files.iter().any(|path| path.ends_with("results.csv")));
}

/// Native egui creates and tessellates actual cached sample shapes without creating a desktop window.
#[cfg(feature = "gui")]
#[test]
fn native_gui_renders_all_visible_cached_samples_without_a_window() {
    let session = current_session();
    let mut app = designopt_xray::gui::XRayApp::new(session, demo::registry().unwrap(), 0);
    let output = app.render_headless(1280.0, 1200.0).unwrap();
    assert_eq!(output.displayed_panels, 3);
    assert_eq!(output.displayed_samples, 48);
    assert!(output.shapes > 50);
    assert!(output.primitives > 0);
    assert!(!app.is_busy());
    assert!(app.last_error().is_none());
    // Four tiles fit the tall panel as two rows of two, which gives larger plots than one row of three.
    assert_eq!(output.displayed_columns, 2);
    let mut config = app.session.domain.config().clone();
    config.variables.truncate(2);
    config.desired_pairs = vec![[0, 1]];
    app.session.domain.replace_config(config).unwrap();
    let historical = app.render_headless(1280.0, 1200.0).unwrap();
    assert_eq!(historical.displayed_panels, 3);
    assert!(!app.session.projections_current());
}

/// The shipped crash workbook maps its Other Options names without a model or Python, also from already read values.
#[test]
fn shipped_crash_workbook_maps_monitor_and_projection_layout() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/XRayInputCarCrash.xlsx");
    let config = designopt_xray::workbook::read_xray_workbook(
        &path,
        "examples.constant_force_crash",
        "1",
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(config.variables.len(), 5);
    assert_eq!(config.quantities.len(), 3);
    // An unmapped option name would give the defaults instead of 2, 4, and 1000.
    assert_eq!(config.monitor, 2);
    assert_eq!(config.maximum_number_of_plots_per_row, 4);
    assert_eq!(config.samples_per_pair, 1000);
    assert_eq!(config.evaluator_id, "examples.constant_force_crash");
    // The sheet holds no color text. Its theme and direct cell fills are the author's colors.
    // This protects against a reader that drops the fills and draws each quantity in the default color.
    let colors: Vec<[u8; 3]> = config
        .quantities
        .iter()
        .map(|q| q.violation_color)
        .collect();
    assert_eq!(colors, [[237, 125, 49], [208, 0, 178], [0, 176, 240]]);
    let mut stored_sheet = None;
    let chosen = designopt_xray::workbook::read_xray_workbook_choosing_evaluator(
        &path,
        |stored| {
            stored_sheet = Some(stored);
            "examples.constant_force_crash"
        },
        "1",
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(stored_sheet, Some(false));
    assert_eq!(
        serde_json::to_string(&chosen).unwrap(),
        serde_json::to_string(&config).unwrap()
    );
}

/// Monitor planning and responsive grid planning are deterministic without accessing an actual display.
#[cfg(feature = "gui")]
#[test]
fn monitor_and_grid_plans_preserve_requested_display_semantics() {
    use designopt_xray::gui::{
        MonitorGeometry, egui::Vec2, plan_monitor_placement, projection_grid,
    };
    let monitors = vec![
        MonitorGeometry {
            name: "Primary".into(),
            origin: [0.0, 0.0],
            size: [1920.0, 1080.0],
            is_primary: true,
        },
        MonitorGeometry {
            name: "Secondary".into(),
            origin: [1920.0, 0.0],
            size: [1920.0, 1080.0],
            is_primary: false,
        },
    ];
    let placement = plan_monitor_placement(&monitors, 9).unwrap();
    assert_eq!(placement.selected_monitor, 2);
    assert!(placement.physical_position[0] > 1920.0);
    assert!(plan_monitor_placement(&monitors, 0).is_err());
    let columns = |width: f32| {
        projection_grid(Vec2::new(width, 800.0), 3, 6)
            .unwrap()
            .columns
    };
    assert_eq!(columns(1000.0), 3);
    assert_eq!(columns(600.0), 2);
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

/// Decode a vector matrix of numbers and nonfinite tags.
fn vector_matrix(value: &serde_json::Value) -> ndarray::Array2<f64> {
    let rows = value.as_array().unwrap();
    let width = rows[0].as_array().unwrap().len();
    ndarray::Array2::from_shape_fn((rows.len(), width), |(row, column)| {
        vector_number(&rows[row][column])
    })
}

/// Return a current stored session of variables `names` on [0, 1], the quantity `q`, one physical measure, and the given rows.
fn stored_results_session(
    names: [&str; 2],
    units: [&str; 2],
    designs: ndarray::Array2<f64>,
    measures: ndarray::Array2<f64>,
    physical: ndarray::Array2<f64>,
) -> XRaySession {
    let variables = names
        .into_iter()
        .zip(units)
        .map(|(name, unit)| {
            let mut variable =
                designopt_xray::DesignVariable::new(name, 0.0, 1.0, 0.0, 1.0).unwrap();
            variable.unit = unit.into();
            variable
        })
        .collect();
    let mut quantity =
        designopt_xray::QuantityOfInterest::new("q", f64::NEG_INFINITY, 1.0).unwrap();
    quantity.unit = "N".into();
    let mut config =
        designopt_xray::XRayConfig::new(variables, vec![quantity], "unused-model").unwrap();
    config
        .physical_quantities
        .push(designopt_xray::QuantityOfInterest::new("physical", f64::NEG_INFINITY, 0.0).unwrap());
    let data = designopt_xray::XRaySampleData::new(
        designs.view(),
        measures.view(),
        Some(physical.view()),
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_samples(config, data).unwrap();
    let result =
        designopt_xray::compute_stored_projections(&domain, 0, &JobControl::new(30.0).unwrap())
            .unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    session
}

/// Write the results workbook of `session` to `folder/<name>` and read every sheet back without marker decoding.
fn written_results_workbook(
    session: &XRaySession,
    folder: &std::path::Path,
    name: &str,
) -> designopt_io::workbook::WorkbookData {
    let path = folder.join(name);
    session.export_results_workbook(&path).unwrap();
    let limits = designopt_io::workbook::WorkbookLimits {
        decode_markers: false,
        ..Default::default()
    };
    designopt_io::workbook::read_workbook(&path, &limits).unwrap()
}

/// The results workbook of `G050-results-workbook.json` holds the `Results` and `Columns` cells of the DesignOptPy file.
#[test]
fn results_workbook_matches_the_python_reference_cells() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G050-results-workbook.json");
    let vector: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let domain = &vector["domain"];
    let variables = domain["variables"].as_array().unwrap();
    for variable in variables {
        for (key, value) in [
            ("lower", 0.0),
            ("upper", 1.0),
            ("box_lower", 0.0),
            ("box_upper", 1.0),
        ] {
            assert_eq!(variable[key].as_f64().unwrap(), value, "fixture bounds");
        }
    }
    let quantity = &domain["quantities"][0];
    assert_eq!(quantity["name"], "q");
    assert_eq!(quantity["unit"], "N");
    assert_eq!(vector_number(&quantity["lower"]), f64::NEG_INFINITY);
    assert_eq!(vector_number(&quantity["upper"]), 1.0);
    assert_eq!(vector_number(&domain["physical_lower"]), f64::NEG_INFINITY);
    assert_eq!(vector_number(&domain["physical_upper"]), 0.0);
    assert_eq!(vector["pairs"], serde_json::json!([[0, 1]]));
    let rows = &domain["stored_rows"];
    let names = [0, 1].map(|index| variables[index]["name"].as_str().unwrap());
    let units = [0, 1].map(|index| variables[index]["unit"].as_str().unwrap());
    let session = stored_results_session(
        names,
        units,
        vector_matrix(&rows["design_samples"]),
        vector_matrix(&rows["performance_measures"]),
        vector_matrix(&rows["physical_measures"]),
    );
    let folder = TemporaryFolder::new("results-workbook");
    let workbook = written_results_workbook(&session, &folder.0, "results.xlsx");
    let sheet_names: Vec<&str> = workbook
        .sheets
        .iter()
        .map(|sheet| sheet.name.as_str())
        .collect();
    assert_eq!(sheet_names, ["Results", "Columns"]);
    for sheet in &workbook.sheets {
        let expected = vector["expected"][&sheet.name].as_array().unwrap();
        assert_eq!(sheet.rows.len(), expected.len(), "{}", sheet.name);
        for (row_index, (row, expected_row)) in sheet.rows.iter().zip(expected).enumerate() {
            let expected_row = expected_row.as_array().unwrap();
            assert!(
                row.len() <= expected_row.len(),
                "{} row {row_index}",
                sheet.name
            );
            for (column, expected_cell) in expected_row.iter().enumerate() {
                let cell = row
                    .get(column)
                    .unwrap_or(&designopt_io::workbook::CellValue::Empty);
                let place = format!("{} row {row_index} column {column}", sheet.name);
                match (expected_cell, cell) {
                    (serde_json::Value::Null, designopt_io::workbook::CellValue::Empty) => {}
                    (
                        serde_json::Value::Bool(value),
                        designopt_io::workbook::CellValue::Bool(cell),
                    ) => {
                        assert_eq!(cell, value, "{place}");
                    }
                    (
                        serde_json::Value::String(value),
                        designopt_io::workbook::CellValue::Text(cell),
                    ) => {
                        assert_eq!(cell, value, "{place}");
                    }
                    (
                        serde_json::Value::Number(value),
                        designopt_io::workbook::CellValue::Number(cell),
                    ) => {
                        let value = value.as_f64().unwrap();
                        assert!(
                            (cell - value).abs() <= 1e-15 * value.abs(),
                            "{place}: {cell} {value}"
                        );
                    }
                    (expected_cell, cell) => {
                        panic!("{place}: {cell:?} differs from {expected_cell}")
                    }
                }
            }
        }
    }
}

/// A variable named like an Excel error value, such as `#N/A`, stays a text cell in the results workbook.
#[test]
fn results_workbook_keeps_names_that_equal_error_values_as_text() {
    let session = stored_results_session(
        ["#N/A", "#DIV/0!"],
        ["", ""],
        ndarray::array![[0.2, 0.2], [0.4, 0.6]],
        ndarray::array![[0.5], [2.0]],
        ndarray::array![[-1.0], [-1.0]],
    );
    let folder = TemporaryFolder::new("error-names");
    let workbook = written_results_workbook(&session, &folder.0, "results.xlsx");
    let text = |value: &str| designopt_io::workbook::CellValue::Text(value.into());
    let results = &workbook.sheets[0].rows;
    assert_eq!(results[0][3], text("#N/A"));
    assert_eq!(results[0][4], text("#DIV/0!"));
    for row in &results[1..] {
        assert_eq!(row[1], text("#N/A"));
        assert_eq!(row[2], text("#DIV/0!"));
    }
    let columns = &workbook.sheets[1].rows;
    assert_eq!(columns[4][0], text("#N/A"));
    assert_eq!(columns[4][2], text("#N/A"));
    assert_eq!(columns[5][0], text("#DIV/0!"));
    assert_eq!(columns[5][2], text("#DIV/0!"));
}

/// A name over 32,767 cell characters after the apostrophe rule fails with the DesignOptPy message before any file exists.
#[test]
fn results_workbook_rejects_names_longer_than_a_text_cell() {
    let folder = TemporaryFolder::new("long-names");
    // The second name has 32,767 characters, and 32,768 with the apostrophe.
    for (index, name) in ["a".repeat(32_768), format!("={}", "b".repeat(32_766))]
        .iter()
        .enumerate()
    {
        let session = stored_results_session(
            [name.as_str(), "y"],
            ["", ""],
            ndarray::array![[0.2, 0.2]],
            ndarray::array![[0.5]],
            ndarray::array![[-1.0]],
        );
        let path = folder.0.join(format!("long-{index}.xlsx"));
        let start: String = apostrophe_rule_text(name).chars().take(40).collect();
        match session.export_results_workbook(&path) {
            Err(XRayError::InvalidInput(message)) => assert_eq!(
                message,
                format!(
                    "the results workbook holds at most 32,767 characters in a text cell; \
                     rename '{start}...', which has 32,768 characters"
                ),
                "{index}"
            ),
            other => panic!("{index}: unexpected result {other:?}"),
        }
        assert!(!path.exists(), "{index}");
    }
}

/// Return the cell text of a name after the apostrophe rule of the results workbook, for the expected message.
fn apostrophe_rule_text(name: &str) -> String {
    if name
        .trim_start_matches(' ')
        .starts_with(['=', '+', '-', '@', '\t', '\r', '\n'])
    {
        format!("'{name}")
    } else {
        name.to_owned()
    }
}

/// Exporting a results workbook to an existing path returns `Io` and leaves the file unchanged.
#[test]
fn results_workbook_refuses_an_existing_file() {
    let session = stored_results_session(
        ["x", "y"],
        ["", ""],
        ndarray::array![[0.2, 0.2]],
        ndarray::array![[0.5]],
        ndarray::array![[-1.0]],
    );
    let folder = TemporaryFolder::new("existing-results");
    let path = folder.0.join("results.xlsx");
    std::fs::write(&path, b"earlier evidence").unwrap();
    assert!(matches!(
        session.export_results_workbook(&path),
        Err(XRayError::Io(_))
    ));
    assert_eq!(std::fs::read(&path).unwrap(), b"earlier evidence");
}
