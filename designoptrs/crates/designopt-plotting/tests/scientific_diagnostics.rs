// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scientific plot behavior from small known numerical inputs. No windows are created.

use designopt_plotting::*;
use ndarray::{Array3, array};

/// Check XML structure and reject nonfinite coordinates in numerical SVG attributes.
fn check_xml(plot: &SvgPlot) {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
    for invalid in ["=\"NaN", "=\"inf", "=\"-inf"] {
        assert!(!plot.svg.contains(invalid));
    }
}

/// Marching tetrahedra keep the crossing coordinates and triangle count of a near-level field.
#[test]
fn near_level_isosurface_keeps_its_triangle_count() {
    let values = Array3::from_shape_vec(
        (2, 2, 2),
        vec![-1e-20, 1.0, 1.0, -1e-20, -1e-20, -1e-20, -1e-20, -1e-20],
    )
    .unwrap();
    // Six corners lie just below the level and two above, which gives three triangles.
    // Crossings computed from the far edge end gave four, so the limit of three failed.
    let axis = [0.0, 1.0];
    let limits = FieldLimits {
        max_primitives: 3,
        ..FieldLimits::default()
    };
    let surface = isosurfaces_3d(&axis, &axis, &axis, values.view(), &[0.0], &limits).unwrap();
    assert_eq!(surface.triangles.len(), 3);
}

/// Layered figures retain real coordinates, missing gaps, labels, and shared item limits.
#[test]
fn layered_diagnostics_keep_coordinates_gaps_bands_and_legends() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions {
        x_limits: Some((0.0, 20.0)),
        y_limits: Some((0.0, 10.0)),
        ..AxesOptions::default()
    };
    let series = Series2d {
        label: "mean < response".into(),
        points: vec![[1.0, 2.0], [10.0, f64::NAN], [20.0, 6.0]],
        color: [1, 2, 3],
        style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
        dashed: false,
    };
    let band = Band2d {
        label: "supplied envelope".into(),
        values: vec![
            [1.0, 1.0, 3.0],
            [10.0, f64::NAN, f64::NAN],
            [20.0, 5.0, 7.0],
        ],
        color: [20, 30, 40],
        order: CoordinateOrder::StrictlyIncreasing,
    };
    let refs = [ReferenceLine::Vertical {
        value: 10.0,
        label: "consolidation".into(),
        color: [100, 100, 100],
    }];
    let plot = diagnostic_svg(
        std::slice::from_ref(&series),
        std::slice::from_ref(&band),
        &refs,
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (4, 2));
    assert!(plot.svg.contains("mean &lt; response"));
    assert!(plot.svg.contains("consolidation"));
    // The missing middle record breaks the line: two separate moves, no connecting segment.
    // Only the clipped data group counts; the legend above it repeats the series style.
    let data = &plot.svg[plot.svg.find("clip-path=").unwrap()..];
    let line = data
        .split("<path d=\"")
        .find(|element| element.contains("stroke=\"#010203\""))
        .expect("the series line is drawn");
    let path = &line[..line.find('"').unwrap()];
    assert_eq!(
        (path.matches('M').count(), path.matches('L').count()),
        (2, 0)
    );
    assert_eq!(data.matches("fill=\"#010203\"").count(), 2);
    check_xml(&plot);
    assert!(
        diagnostic_svg(
            std::slice::from_ref(&series),
            &[band],
            &[],
            &FigureOptions {
                max_points: 5,
                ..options.clone()
            },
            &options_axes
        )
        .is_err()
    );
    let reverse = Series2d {
        points: vec![[2.0, 1.0], [1.0, f64::NAN]],
        ..series
    };
    assert!(
        diagnostic_svg(
            std::slice::from_ref(&reverse),
            &[],
            &[],
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(
        diagnostic_svg(
            &[Series2d {
                style: SeriesStyle::Line(CoordinateOrder::AsProvided),
                dashed: false,
                ..reverse
            }],
            &[],
            &[],
            &options,
            &options_axes
        )
        .is_ok()
    );
}

/// Return the data clip rectangle `(x, y, width, height)` of an SVG figure.
fn data_clip(svg: &str) -> (f64, f64, f64, f64) {
    let start = svg.find("<clipPath id=\"data\"><rect ").expect("data clip");
    let rect = &svg[start..svg[start..].find("/>").expect("rect end") + start];
    let value = |key: &str| {
        let at = rect.find(&format!(" {key}=\"")).expect("attribute") + key.len() + 3;
        rect[at..at + rect[at..].find('"').unwrap()]
            .parse::<f64>()
            .unwrap()
    };
    (value("x"), value("y"), value("width"), value("height"))
}

/// `equal_aspect: Some(true)` gives one screen scale, and `None` keeps the figure of `Some(false)`.
#[test]
fn diagnostic_equal_aspect_option_sets_one_screen_scale() {
    let series = [Series2d {
        label: String::new(),
        points: vec![[0.0, 0.0], [16.0, 14.0]],
        color: style::BLUE,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: false,
    }];
    let figure = FigureOptions::default();
    let axes = |equal_aspect: Option<bool>| AxesOptions {
        x_limits: Some((0.0, 16.0)),
        y_limits: Some((0.0, 14.0)),
        equal_aspect,
        ..AxesOptions::default()
    };
    let one_scale = diagnostic_svg(&series, &[], &[], &figure, &axes(Some(true))).unwrap();
    // The margins settle over the layout passes, so the ratio holds within 1 %, not exactly.
    let (_, _, width, height) = data_clip(&one_scale.svg);
    assert!(
        ((width / height) / (16.0 / 14.0) - 1.0).abs() <= 0.01,
        "{width} by {height}"
    );
    let independent = diagnostic_svg(&series, &[], &[], &figure, &axes(Some(false))).unwrap();
    let default = diagnostic_svg(&series, &[], &[], &figure, &axes(None)).unwrap();
    assert_eq!(default.svg, independent.svg);
    let (_, _, width, height) = data_clip(&independent.svg);
    assert!(((width / height) / (16.0 / 14.0) - 1.0).abs() > 0.01);
}

/// `legend_columns: Some(1)` gives each legend entry its own row.
#[test]
fn diagnostic_legend_columns_option_sets_one_entry_per_row() {
    let series: Vec<Series2d> = ["a", "b", "c"]
        .iter()
        .enumerate()
        .map(|(index, label)| Series2d {
            label: (*label).into(),
            points: vec![[0.0, index as f64], [1.0, index as f64 + 1.0]],
            color: style::BLUE,
            style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        })
        .collect();
    let rows = |legend_columns: Option<usize>| {
        let axes = AxesOptions {
            legend_columns,
            ..AxesOptions::default()
        };
        let plot = diagnostic_svg(&series, &[], &[], &FigureOptions::default(), &axes).unwrap();
        // The baseline of each legend text; entries of one row share it.
        let mut baselines: Vec<String> = ["a", "b", "c"]
            .iter()
            .map(|label| {
                let end = plot.svg.find(&format!(">{label}</text>")).unwrap();
                let start = plot.svg[..end].rfind(" y=\"").unwrap() + 4;
                plot.svg[start..end].split('"').next().unwrap().to_string()
            })
            .collect();
        baselines.dedup();
        baselines.len()
    };
    assert_eq!(rows(None), 1);
    assert_eq!(rows(Some(1)), 3);
}

/// Known linear fields yield the correct contour plane and avoid missing-cell interpolation.
#[test]
fn sampled_boundaries_retain_plane_positions_and_missing_cells() {
    let limits = FieldLimits::default();
    let colored = heatmap_svg(
        &[0.0, 1.0, 2.0],
        &[0.0, 1.0],
        array![[2.0, f64::NAN]].view(),
        "response (N)",
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((colored.plotted, colored.skipped), (1, 1));
    assert!(colored.svg.contains("response (N)"));
    check_xml(&colored);
    assert_eq!(
        level_crossings_1d(&[0.0, 1.0, 2.0, 3.0], &[-1.0, 0.0, 0.0, 1.0], 0.0, &limits).unwrap(),
        vec![1.0, 2.0]
    );
    assert!(
        level_crossings_1d(&[0.0, 1.0, 2.0], &[-1.0, f64::NAN, 1.0], 0.0, &limits)
            .unwrap()
            .is_empty()
    );
    let contour = contours_2d(
        &[0.0, 2.0],
        &[0.0, 3.0],
        array![[-1.0, 1.0], [-1.0, 1.0]].view(),
        &[0.0],
        &limits,
    )
    .unwrap();
    assert_eq!(contour.segments.len(), 2);
    for s in &contour.segments {
        for p in s.points {
            assert!((p[0] - 1.0).abs() < 1e-14);
        }
    }
    check_xml(
        &contour_svg(
            &contour,
            "",
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap(),
    );
    let missing = contours_2d(
        &[0.0, 2.0],
        &[0.0, 3.0],
        array![[-1.0, 1.0], [f64::NAN, 1.0]].view(),
        &[0.0, 1.0],
        &limits,
    )
    .unwrap();
    assert!(missing.segments.is_empty());
    assert_eq!(missing.skipped_cells, 1);
    let field = Array3::from_shape_fn((2, 2, 2), |(_, _, x)| if x == 0 { -1.0 } else { 1.0 });
    let surface = isosurfaces_3d(
        &[0.0, 2.0],
        &[0.0, 3.0],
        &[0.0, 4.0],
        field.view(),
        &[0.0],
        &limits,
    )
    .unwrap();
    assert!(!surface.triangles.is_empty());
    for t in &surface.triangles {
        for p in t.points {
            assert!((p[0] - 1.0).abs() < 1e-14);
        }
    }
    let scene = isosurface_scene(&surface, 0.6).unwrap();
    let plot = scene3d_svg(
        &scene,
        &Camera3d::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!(plot.plotted, surface.triangles.len());
    check_xml(&plot);
    assert!(
        contours_2d(
            &[0.0, 2.0],
            &[0.0, 3.0],
            array![[-1.0, 1.0], [-1.0, 1.0]].view(),
            &[0.0],
            &FieldLimits {
                max_primitives: 1,
                ..limits
            }
        )
        .is_err()
    );
}

/// Truss overlays preserve original geometry and area widths, and distinguish missing responses.
#[test]
fn truss_response_diagram_retains_overlay_widths_and_member_counts() {
    let nodes = array![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0]];
    let displacement = array![[0.0, 0.0], [0.0, 0.2], [0.0, 0.5]];
    let data = TrussData {
        node_positions: nodes.view(),
        connectivity: &[[0, 1], [1, 2]],
        cross_section_areas: Some(&[1.0, 2.0]),
        element_response: Some(&[5.0, f64::NAN]),
        node_displacements: Some(displacement.view()),
    };
    let plot = truss_diagnostic_svg(
        &data,
        &TrussPlotOptions {
            show_bar_numbers: true,
            response_label: "stress (Pa)".into(),
            ..TrussPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (1, 1));
    assert!(plot.svg.contains("stroke-dasharray"));
    assert!(plot.svg.contains("stroke-width=\"3\""));
    assert!(plot.svg.contains("stress (Pa)"));
    check_xml(&plot);
    let sphere = ellipsoid_scene(
        [0.0; 3],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        4,
        8,
        &FieldLimits::default(),
    )
    .unwrap();
    assert_eq!(sphere.triangles.len(), 48);
    check_xml(
        &scene3d_svg(
            &sphere,
            &Camera3d::default(),
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap(),
    );
    check_xml(
        &ellipse_svg(
            [0.0; 2],
            [1.0, 2.0],
            30.0,
            32,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap(),
    );
}

/// Paired-data panels keep independent clipping and bounded total repeated sample records.
#[test]
fn scatter_matrix_panels_have_independent_clip_paths() {
    let data = array![[0.0, 1.0, 2.0], [1.0, f64::NAN, 3.0]];
    let names = vec!["x".into(), "y".into(), "response".into()];
    let plot = scatter_matrix_svg(
        data.view(),
        &names,
        None,
        None,
        &MatrixLayout {
            pairs: MatrixPairs::LowerTriangle,
            ..MatrixLayout::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (4, 2));
    assert!(plot.svg.contains("panel-0-data"));
    assert!(plot.svg.contains("panel-2-data"));
    assert!(!plot.svg.contains("url(#data)"));
    check_xml(&plot);
    let nested = svg_grid(&[plot.clone(), plot], 2).unwrap();
    let mut reader = quick_xml::Reader::from_str(&nested.svg);
    let mut identifiers = std::collections::BTreeSet::new();
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(tag) | quick_xml::events::Event::Empty(tag) => {
                for attribute in tag.attributes() {
                    let attribute = attribute.unwrap();
                    if attribute.key.as_ref() == b"id" {
                        assert!(
                            identifiers.insert(attribute.value.into_owned()),
                            "panel IDs must stay distinct in nested grids"
                        );
                    }
                }
            }
            quick_xml::events::Event::Eof => break,
            _ => (),
        }
    }
    assert!(
        scatter_matrix_svg(
            data.view(),
            &names,
            None,
            None,
            &MatrixLayout {
                pairs: MatrixPairs::LowerTriangle,
                ..MatrixLayout::default()
            },
            &FigureOptions {
                max_points: 5,
                ..FigureOptions::default()
            },
            &AxesOptions::default(),
        )
        .is_err()
    );
}
