//! SVG behavior checks without windows or a browser.

use designopt_plotting::{
    AxesOptions, BoxOverlay, FigureOptions, HistoryLine, HistoryOrder, SvgPlot, boxes_svg,
    heatmap_svg, history_svg, history_xy_svg, intervals_svg, population_svg, scatter_svg,
    scatter_svg_colored_with_boxes, surrogate_svg, truss_svg,
};
use ndarray::array;

/// Check that a generated SVG is well-formed XML with finite numerical attributes.
fn check_svg(plot: &SvgPlot) {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
    assert!(!plot.svg.contains("=\"NaN"));
    assert!(!plot.svg.contains("=\"inf"));
    assert!(!plot.svg.contains("=\"-inf"));
    assert!(plot.svg.starts_with("<svg "));
    assert!(plot.svg.ends_with("</svg>"));
}

/// Retain category colors and solution bounds while escaping labels and reporting omitted samples.
#[test]
fn colored_projection_retains_categories_overlays_and_missing_counts() {
    let points = array![[0., 1.], [2., 3.], [f64::NAN, 4.]];
    let colors = [[128, 128, 128], [255, 100, 0], [0, 255, 0]];
    let bounds = [BoxOverlay {
        lower: [0., 0.],
        upper: [1., 2.],
        color: [10, 20, 30],
        label: String::new(),
        dashed: false,
    }];
    let options = FigureOptions {
        title: "x < y & \"quoted\"".into(),
        ..FigureOptions::default()
    };
    let options_axes = AxesOptions::default();
    let plot = scatter_svg_colored_with_boxes(
        points.view(),
        &colors,
        &[],
        &bounds,
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (2, 1));
    assert!(plot.svg.contains("#808080"));
    assert!(plot.svg.contains("#ff6400"));
    assert!(plot.svg.contains("#0a141e"));
    assert!(plot.svg.contains("x &lt; y &amp; &quot;quoted&quot;"));
    check_svg(&plot);
    assert!(scatter_svg(points.view(), Some(&[true]), &options, &options_axes).is_err());
}

/// History gaps remain gaps. Extreme finite coordinates produce a finite SVG.
#[test]
fn history_gaps_and_extreme_axes_remain_truthful() {
    let plot = history_svg(
        &[1., f64::NAN, 3., 4.],
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let (_, path) = history_display(&plot);
    assert_eq!(path.matches('M').count(), 2);
    assert_eq!(path.matches('L').count(), 1);
    check_svg(&plot);
    let points = array![[-f64::MAX, -f64::MAX], [f64::MAX, f64::MAX]];
    check_svg(
        &scatter_svg(
            points.view(),
            None,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap(),
    );
    let empty = array![[f64::NAN, f64::INFINITY]];
    let plot = scatter_svg(
        empty.view(),
        None,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (0, 1));
    check_svg(&plot);
}

/// Read the displayed horizontal marker positions and the history line from a valid SVG.
fn history_display(plot: &SvgPlot) -> (Vec<f64>, String) {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut positions = Vec::new();
    let mut line = String::new();
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(tag) | quick_xml::events::Event::Empty(tag) => {
                let attributes: Vec<(Vec<u8>, String)> = tag
                    .attributes()
                    .map(|attribute| {
                        let attribute = attribute.unwrap();
                        let value = std::str::from_utf8(&attribute.value).unwrap().to_owned();
                        (attribute.key.as_ref().to_vec(), value)
                    })
                    .collect();
                let value = |key: &[u8]| attributes.iter().find(|a| a.0 == key).map(|a| &a.1);
                if tag.name().as_ref() == b"circle" {
                    positions.push(value(b"cx").unwrap().parse::<f64>().unwrap());
                }
                // The history line is the one path with rounded joins.
                if tag.name().as_ref() == b"path" && value(b"stroke-linejoin").is_some() {
                    line = value(b"d").unwrap().clone();
                }
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    positions.sort_by(f64::total_cmp);
    (positions, line)
}

/// Nonuniform coordinates retain their relative positions, range, and missing-record line gaps.
#[test]
fn explicit_history_retains_spacing_range_and_missing_gaps() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions {
        x_label: "Iteration".into(),
        ..AxesOptions::default()
    };
    let coordinates = [1.0, 10.0, 20.0];
    let complete = history_xy_svg(
        &coordinates,
        &[100., 200., 300.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    let (positions, _) = history_display(&complete);
    let displayed_fraction = (positions[1] - positions[0]) / (positions[2] - positions[0]);
    assert!((displayed_fraction - 9.0 / 19.0).abs() < 1e-5);
    check_svg(&complete);

    let missing_middle = history_xy_svg(
        &coordinates,
        &[100., f64::NAN, 300.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    let (remaining, line) = history_display(&missing_middle);
    assert_eq!((missing_middle.plotted, missing_middle.skipped), (2, 1));
    assert_eq!(remaining, vec![positions[0], positions[2]]);
    assert_eq!(line.matches('M').count(), 2);
    assert_eq!(line.matches('L').count(), 0);
    check_svg(&missing_middle);

    let missing_first = history_xy_svg(
        &coordinates,
        &[f64::NAN, 200., 300.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    // Equal screen positions show that the horizontal range still includes coordinate 1.
    let (remaining, _) = history_display(&missing_first);
    assert_eq!((missing_first.plotted, missing_first.skipped), (2, 1));
    assert_eq!(remaining, vec![positions[1], positions[2]]);
    let missing_coordinate = history_xy_svg(
        &[1., f64::NAN, 20.],
        &[100., 200., 300.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!(
        (missing_coordinate.plotted, missing_coordinate.skipped),
        (2, 1)
    );
    assert_eq!(
        history_display(&missing_coordinate).1.matches('M').count(),
        2
    );
}

/// Ordering, matching lengths, and item bounds remain explicit across missing records and repeated coordinates.
#[test]
fn explicit_history_enforces_order_and_input_bounds() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    assert_eq!(HistoryOrder::default(), HistoryOrder::StrictlyIncreasing);
    assert!(
        history_xy_svg(
            &[1., 1., 20.],
            &[100., 200., 300.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &options,
            &options_axes
        )
        .is_err()
    );
    let repeated = history_xy_svg(
        &[1., 1., 20.],
        &[100., 200., 300.],
        HistoryOrder::Nondecreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    let positions = history_display(&repeated).0;
    assert_eq!(positions[0], positions[1]);
    assert_eq!((repeated.plotted, repeated.skipped), (3, 0));
    assert!(
        history_xy_svg(
            &[1., 0., 20.],
            &[100., f64::NAN, 300.],
            HistoryOrder::Nondecreasing,
            HistoryLine::Straight,
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., f64::NAN, 0.],
            &[100., 200., 300.],
            HistoryOrder::Nondecreasing,
            HistoryLine::Straight,
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10.],
            &[100.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10., 20.],
            &[100., 200., 300.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &FigureOptions {
                max_points: 2,
                ..options.clone()
            },
            &options_axes
        )
        .is_err()
    );
    let empty = history_xy_svg(
        &[],
        &[],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!((empty.plotted, empty.skipped), (0, 0));
    check_svg(&empty);
}

/// Render generic box, grid, population, surrogate, and truss fixtures, with shape failures rejected.
#[test]
fn numerical_exports_accept_small_generic_inputs_and_reject_bad_shapes() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    check_svg(&intervals_svg(&[0., 1.], &[0., 2.], &options, &options_axes).unwrap());
    check_svg(
        &boxes_svg(
            array![[0., 0.], [1., 1.]].view(),
            array![[0., 0.], [2., 3.]].view(),
            &options,
            &options_axes,
        )
        .unwrap(),
    );
    let grid = heatmap_svg(
        &[0., 1., 2.],
        &[0., 1.],
        array![[0., f64::NAN]].view(),
        "",
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!((grid.plotted, grid.skipped), (1, 1));
    check_svg(&grid);
    check_svg(
        &population_svg(
            array![[0., 1., 2.], [1., 0., 3.]].view(),
            0,
            1,
            Some(&[0, 1]),
            &options,
            &options_axes,
        )
        .unwrap(),
    );
    check_svg(
        &surrogate_svg(
            &[0., 1.],
            &[0.1, 1.1],
            Some(&[0.2, 0.1]),
            &options,
            &options_axes,
        )
        .unwrap(),
    );
    let nodes = array![[0., 0.], [1., 0.], [0., 1.]];
    check_svg(
        &truss_svg(
            nodes.view(),
            &[[0, 1], [1, 2]],
            [0, 1],
            Some(&[-1., 2.]),
            None,
            1.,
            None,
            None,
            "",
            ["positive", "negative"],
            &options,
            &options_axes,
        )
        .unwrap(),
    );
    assert!(
        truss_svg(
            nodes.view(),
            &[[0, 99]],
            [0, 1],
            None,
            None,
            1.,
            None,
            None,
            "",
            ["positive", "negative"],
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(
        heatmap_svg(
            &[0., 0.],
            &[0., 1.],
            array![[1.]].view(),
            "",
            &options,
            &options_axes
        )
        .is_err()
    );
    assert!(intervals_svg(&[2.], &[1.], &options, &options_axes).is_err());
    assert!(surrogate_svg(&[0.], &[0.], Some(&[-1.]), &options, &options_axes).is_err());
}

/// Axis spans that floating-point numbers resolve poorly still produce a finite SVG.
#[test]
fn nearly_unresolvable_axes_still_finish() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions {
        x_limits: Some((1e16, 1e16 + 4.0)),
        ..AxesOptions::default()
    };
    check_svg(&history_svg(&[1.0, 2.0], &options, &options_axes).unwrap());
    check_svg(
        &designopt_plotting::ellipse_svg(
            [0.0; 2],
            [5e-323; 2],
            0.0,
            8,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap(),
    );
}

/// A colored scatter names every category with its count and rejects an unnamed row color.
#[test]
fn colored_scatter_names_every_category_with_its_count() {
    use designopt_plotting::ColorCategory;
    use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR};
    let points = array![[0., 1.], [2., 3.], [1., f64::NAN], [3., 0.]];
    let colors = [GOOD_COLOR, BAD_COLOR, GOOD_COLOR, GOOD_COLOR];
    let categories = [
        ColorCategory {
            color: GOOD_COLOR,
            label: "good design".into(),
        },
        ColorCategory {
            color: BAD_COLOR,
            label: "bad design".into(),
        },
    ];
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    let plot = scatter_svg_colored_with_boxes(
        points.view(),
        &colors,
        &categories,
        &[],
        &options,
        &options_axes,
    )
    .unwrap();
    check_svg(&plot);
    assert!(plot.svg.contains(">good design (2)<"));
    assert!(plot.svg.contains(">bad design (1)<"));
    assert!(
        scatter_svg_colored_with_boxes(
            points.view(),
            &colors,
            &categories[..1],
            &[],
            &options,
            &options_axes
        )
        .is_err()
    );
}

/// A step history holds each value until the next record.
#[test]
fn step_history_holds_values_until_the_next_record() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    let plot = history_xy_svg(
        &[0., 10., 20.],
        &[3., 2., 1.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Step,
        &options,
        &options_axes,
    )
    .unwrap();
    check_svg(&plot);
    let line = plot
        .svg
        .split("<path d=\"")
        .find(|path| path.starts_with('M') && path.contains('H'))
        .expect("a step line");
    let line = &line[..line.find('"').unwrap()];
    // Two steps: each is a horizontal segment and a vertical jump.
    assert_eq!(line.matches('H').count(), 2);
    assert_eq!(line.matches('V').count(), 2);
    assert!(!line.contains('L'));
}

/// A diverging key keeps zero grey on a lopsided range, and a signed heatmap colors zero grey.
#[test]
fn diverging_keys_keep_zero_grey_on_lopsided_ranges() {
    use designopt_plotting::style::diverging_color;
    use designopt_plotting::{TrussData, TrussPlotOptions, truss_diagnostic_svg};
    let [r, g, b] = diverging_color(0.5);
    let grey = format!("#{r:02x}{g:02x}{b:02x}");
    let nodes = array![[0., 0.], [1., 0.], [0.5, 1.]];
    let plot = truss_diagnostic_svg(
        &TrussData {
            node_positions: nodes.view(),
            connectivity: &[[0, 1], [1, 2], [2, 0]],
            cross_section_areas: None,
            element_response: Some(&[-5.0, 0.0, 0.5]),
            node_displacements: None,
        },
        &TrussPlotOptions {
            // With these limits the zero stop lies next to the end stop and could be merged away.
            response_limits: Some((-1e16, 1.0)),
            ..TrussPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_svg(&plot);
    assert!(plot.svg.contains(&format!("stop-color=\"{grey}\"")));
    let heatmap = heatmap_svg(
        &[0., 1., 2., 3.],
        &[0., 1.],
        array![[-0.2, 0.0, 3.0]].view(),
        "",
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert!(
        heatmap
            .svg
            .contains(&format!("fill=\"{grey}\"><title>0</title>"))
    );
}

/// A box history counts finite bound pairs, leaves gaps for missing bounds, and rejects reversals.
#[test]
fn box_history_counts_bound_pairs_and_rejects_reversed_bounds() {
    use designopt_plotting::box_history_svg;
    let lower = array![[0., 1.], [0.5, f64::NAN], [1., 2.]];
    let upper = array![[4., 5.], [3.5, 4.], [3., 3.]];
    let names = ["x1 (mm)".to_string(), "x2 (mm)".to_string()];
    let options = FigureOptions::default();
    let plot = box_history_svg(
        lower.view(),
        upper.view(),
        &names,
        None,
        None,
        None,
        &options,
    )
    .unwrap();
    check_svg(&plot);
    assert_eq!((plot.plotted, plot.skipped), (5, 1));
    let reversed = array![[5., 1.], [0.5, 1.], [1., 2.]];
    assert!(
        box_history_svg(
            reversed.view(),
            upper.view(),
            &names,
            None,
            None,
            None,
            &options
        )
        .is_err()
    );
}

/// A box history is `figure.height` tall until its panels reach the 60-pixel data minimum.
#[test]
fn box_history_fills_the_figure_height() {
    use designopt_plotting::box_history_svg;
    let root_height = |variables: usize, height: u32| {
        let lower = ndarray::Array2::from_shape_fn((2, variables), |(row, _)| row as f64);
        let upper = lower.mapv(|value| value + 3.0);
        let names: Vec<String> = (1..=variables).map(|j| format!("x{j}")).collect();
        let figure = FigureOptions {
            height,
            ..FigureOptions::default()
        };
        let plot = box_history_svg(
            lower.view(),
            upper.view(),
            &names,
            None,
            None,
            None,
            &figure,
        )
        .unwrap();
        let root = &plot.svg[plot.svg.find("<svg").unwrap()..];
        let start = root.find(" height=\"").unwrap() + 9;
        let end = start + root[start..].find('"').unwrap();
        root[start..end].parse::<u32>().unwrap()
    };
    for (variables, height) in [(1, 396), (2, 396), (3, 397), (5, 801)] {
        assert_eq!(root_height(variables, height), height);
    }
    assert!(root_height(12, 396) > 396);
}

/// A candidate slice with more intervals than `figure.max_points` is an input error.
#[test]
fn candidate_slice_geometry_respects_max_points() {
    use designopt_plotting::{CandidateSliceData, candidate_slice_svg};
    let data = CandidateSliceData {
        dimensions: vec![0],
        envelope: vec![[0.0, 10.0]],
        fixed_variables: vec![0.0],
        intervals: vec![[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]],
        ..CandidateSliceData::default()
    };
    let draw = |max_points: usize| {
        let figure = FigureOptions {
            max_points,
            ..FigureOptions::default()
        };
        candidate_slice_svg(&data, &[], &figure, &AxesOptions::default())
    };
    assert_eq!(draw(3).unwrap().plotted, 3);
    assert!(matches!(
        draw(2),
        Err(designopt_plotting::DesignOptError::InvalidInput(message)) if message.contains("max_points")
    ));
}

/// A residual plot states its error and coverage and counts nonfinite samples as omitted.
#[test]
fn surrogate_residuals_report_error_and_coverage() {
    use designopt_plotting::surrogate_residual_svg;
    let plot = surrogate_residual_svg(
        &[1., 2., 3., f64::NAN],
        &[1.5, 2., 2.5, 1.],
        Some(&[1., 1., 0.1, 1.]),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_svg(&plot);
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    // Residuals 0.5, 0, -0.5: RMSE sqrt(1/6) = 0.408 and mean residual 0.000 (shared decimals);
    // two of three within one deviation.
    assert!(plot.svg.contains("root-mean-square error 0.408"));
    assert!(
        plot.svg
            .contains("mean residual (prediction minus observation) 0.000")
    );
    assert!(plot.svg.contains("2 of 3 observations (67 %) within"));
}

/// A classified scatter matrix counts classes and in-box samples and rejects a reversed box.
#[test]
fn classified_scatter_matrix_names_classes_and_box() {
    use designopt_plotting::{MatrixLayout, scatter_matrix_svg};
    let samples = array![[0.2, 0.3], [0.9, 0.8], [0.5, f64::NAN]];
    let names = ["x1 (mm)".to_string(), "x2 (mm)".to_string()];
    let good = [true, false, true];
    let low = [0.0, 0.0];
    let high = [0.6, 0.6];
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    let plot = scatter_matrix_svg(
        samples.view(),
        &names,
        Some(&good),
        Some((&low, &high)),
        &MatrixLayout::default(),
        &options,
        &options_axes,
    )
    .unwrap();
    check_svg(&plot);
    // The sample with a missing coordinate is not counted in either class.
    assert!(plot.svg.contains(">good design (1)<"));
    assert!(plot.svg.contains(">bad design (1)<"));
    assert!(plot.svg.contains("box (projection on each pair)"));
    // Only the first sample lies inside the box in both variables.
    assert!(plot.svg.contains(">inside the box in all variables (1)<"));
    let reversed = [0.7, 0.0];
    assert!(
        scatter_matrix_svg(
            samples.view(),
            &names,
            Some(&good),
            Some((&reversed, &high)),
            &MatrixLayout::default(),
            &options,
            &options_axes
        )
        .is_err()
    );
}

/// The scatter-matrix footer counts samples once, not once per panel.
#[test]
fn scatter_matrix_footer_counts_samples() {
    use designopt_plotting::{MatrixLayout, scatter_matrix_svg};
    let nan = f64::NAN;
    let samples = array![[0.1, 0.2, 0.3], [0.4, nan, 0.6], [nan, nan, 0.9]];
    let names = ["a".to_string(), "b".to_string(), "c".to_string()];
    let plot = scatter_matrix_svg(
        samples.view(),
        &names,
        None,
        None,
        &MatrixLayout::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    // The footer wraps at the figure width; its counts are what the test protects.
    assert!(
        plot.svg
            .contains(">3 samples, 6 scatter panels and 3 histograms; samples shown: 2;<")
    );
    assert!(
        plot.svg
            .contains(">with a nonfinite value: 2 (1 in no panel)<")
    );
}

/// The lower triangle keeps the diagonal histograms on one count scale, the measure tint marks only
/// measure-variable panels, and the measure-variable layout draws one panel per measure and design
/// variable.
#[test]
fn scatter_matrix_layouts_choose_their_panels() {
    use designopt_plotting::{MatrixLayout, MatrixPairs, scatter_matrix_svg};
    // The nonfinite sample makes the footer note, which names the panels, appear.
    let samples = array![
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.7],
        [0.8, 0.9, 0.2],
        [f64::NAN, 0.5, 0.5]
    ];
    let names = ["x1".to_string(), "x2".to_string(), "f1".to_string()];
    let draw = |pairs, measure_count| {
        scatter_matrix_svg(
            samples.view(),
            &names,
            None,
            None,
            &MatrixLayout {
                pairs,
                measure_count,
            },
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
    };
    let lower = draw(MatrixPairs::LowerTriangle, 1).unwrap().svg;
    assert!(lower.contains("diagonal: histogram of each column on one count scale"));
    // One histogram labels its count scale with 0 and the peak.
    assert_eq!(lower.matches("class=\"count-scale\"").count(), 1);
    let scale = &lower[lower.find("class=\"count-scale\"").unwrap()..];
    let labels: Vec<&str> = scale[..scale.find("</g>").unwrap()]
        .split("<text ")
        .skip(1)
        .map(|text| {
            let rest = text.split_once('>').unwrap().1;
            &rest[..rest.find('<').unwrap()]
        })
        .collect();
    assert_eq!(labels, ["0", "2"]);
    // Two of the three pairs, (x1, f1) and (x2, f1), pair a measure with a design variable.
    assert_eq!(lower.matches("fill=\"#7193BC\"").count(), 2);
    assert!(lower.contains("4 samples, 3 scatter panels and 3 histograms"));
    let split = draw(MatrixPairs::MeasureVariable, 1).unwrap().svg;
    assert!(split.contains("4 samples, 2 scatter panels;"));
    assert!(!split.contains("count scale"));
    assert!(draw(MatrixPairs::MeasureVariable, 0).is_err());
    assert!(draw(MatrixPairs::Full, 3).is_err());
}

/// A histogram peak of one sample takes the singular noun in the matrix note.
#[test]
fn matrix_note_names_a_peak_of_one_sample() {
    use designopt_plotting::{MatrixLayout, scatter_matrix_svg};
    let svg = scatter_matrix_svg(
        array![[0.0, 1.0], [1.0, 0.0]].view(),
        &["a".to_string(), "b".to_string()],
        None,
        None,
        &MatrixLayout::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
    .svg;
    assert!(svg.contains("0 to 1 sample, marked"));
}

/// A calibration curve counts observations, labels its 100 % ends, and rejects invalid deviations.
#[test]
fn calibration_curve_counts_observations_and_rejects_bad_deviations() {
    use designopt_plotting::surrogate_calibration_svg;
    let options = FigureOptions::default();
    let plot = surrogate_calibration_svg(
        &[1., 2., 3., f64::NAN],
        &[1.5, 2., 2.5, 1.],
        &[1., 1., 0.1, 1.],
        &options,
    )
    .unwrap();
    check_svg(&plot);
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    assert!(
        plot.svg
            .contains("Gaussian central intervals of 3 predictions")
    );
    assert!(
        plot.svg
            .contains("observations shown: 3; omitted as nonfinite: 1")
    );
    // Both axes (horizontal "middle", vertical "end" anchored) label their 100 % end.
    assert!(plot.svg.contains("text-anchor=\"middle\">100</text>"));
    assert!(plot.svg.contains("text-anchor=\"end\">100</text>"));
    assert!(surrogate_calibration_svg(&[1.], &[1., 2.], &[1.], &options).is_err());
    assert!(surrogate_calibration_svg(&[1.], &[1.], &[-1.], &options).is_err());
}

/// A short diverging key keeps its zero label.
#[test]
fn short_diverging_key_keeps_zero_label() {
    use designopt_plotting::{TrussData, TrussPlotOptions, truss_diagnostic_svg};
    // A long, shallow truss gives a short equal-scale data area and so a short key.
    let nodes = array![[0., 0.], [40., 0.], [20., 2.]];
    let plot = truss_diagnostic_svg(
        &TrussData {
            node_positions: nodes.view(),
            connectivity: &[[0, 1], [1, 2], [2, 0]],
            cross_section_areas: None,
            element_response: Some(&[-120.0, 94.9, 10.0]),
            node_displacements: None,
        },
        &TrussPlotOptions::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_svg(&plot);
    // Key tick labels carry only x and y attributes; axis tick labels also carry text-anchor.
    let key_zero = plot
        .svg
        .match_indices("\">0</text>")
        .any(|(index, _)| plot.svg[..index].ends_with(|c: char| c.is_ascii_digit()));
    assert!(key_zero, "the key has no 0 label");
}

/// The calibration view, like `surrogate_svg`, counts a residual of exactly one sigma as inside.
#[test]
fn calibration_one_sigma_share_matches_the_surrogate_note() {
    use designopt_plotting::surrogate_calibration_svg;
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    let plot = surrogate_calibration_svg(&[0.0], &[1.0], &[1.0], &options).unwrap();
    assert!(plot.svg.contains("68.3 (±1σ) → 100 %"));
    let parity = surrogate_svg(&[0.0], &[1.0], Some(&[1.0]), &options, &options_axes).unwrap();
    assert!(
        parity
            .svg
            .contains("1 of 1 observations (100 %) within ±1 standard deviation")
    );
}

/// The surrogate note states a finite error and mean residual for extreme residuals.
#[test]
fn surrogate_note_survives_extreme_residuals() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions::default();
    let huge = surrogate_svg(
        &[-1e308, 0., 0., 0.],
        &[1e308, 0., 0., 0.],
        None,
        &options,
        &options_axes,
    )
    .unwrap();
    let tiny = surrogate_svg(
        &[1e308, 0.],
        &[1e308, 1e-100],
        None,
        &options,
        &options_axes,
    )
    .unwrap();
    // sqrt((2e308)^2 / 4) = 1e308; sqrt((1e-100)^2 / 2) = 7.07e-101 and mean 5e-101.
    assert!(huge.svg.contains("root-mean-square error 1×10^308"));
    assert!(tiny.svg.contains("root-mean-square error 7.07×10^−101"));
    assert!(tiny.svg.contains("5×10^−101"));
}

/// The diverging map is grey at zero and gives equal magnitudes of either sign equal lightness.
#[test]
fn diverging_map_is_grey_at_zero_and_symmetric_in_lightness() {
    use designopt_plotting::style::{SIGNED_ZERO_COLOR, diverging_color};
    fn lightness(color: [u8; 3]) -> f64 {
        let linear = color.map(|channel| {
            let c = f64::from(channel) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        let y = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
        116.0 * y.cbrt() - 16.0
    }
    assert_eq!(diverging_color(0.5), SIGNED_ZERO_COLOR);
    let mut previous = lightness(SIGNED_ZERO_COLOR);
    for step in 1..=10 {
        let magnitude = 0.05 * f64::from(step);
        let below = lightness(diverging_color(0.5 - magnitude));
        let above = lightness(diverging_color(0.5 + magnitude));
        assert!(
            (below - above).abs() < 1.5,
            "{below} vs {above} at {magnitude}"
        );
        assert!(below < previous, "lightness must fall with the magnitude");
        previous = below;
    }
}

/// Return the CIELAB (D65) color of `color` as a viewer with `vision` sees it: `None` for normal
/// vision, otherwise a Machado, Oliveira, and Fernandes (2009) severity-1 matrix on linear sRGB.
fn simulated_lab(color: [u8; 3], vision: Option<&[[f64; 3]; 3]>) -> [f64; 3] {
    let encoded = color.map(|channel| f64::from(channel) / 255.0);
    let mut linear = encoded.map(|c| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    if let Some(matrix) = vision {
        linear = std::array::from_fn(|i| {
            (0..3)
                .map(|j| matrix[i][j] * linear[j])
                .sum::<f64>()
                .clamp(0.0, 1.0)
        });
    }
    let to_xyz = [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ];
    let white = [0.95047, 1.0, 1.08883];
    let f: [f64; 3] = std::array::from_fn(|i| {
        let t = (0..3).map(|j| to_xyz[i][j] * linear[j]).sum::<f64>() / white[i];
        if t > (6.0f64 / 29.0).powi(3) {
            t.cbrt()
        } else {
            t / (3.0 * (6.0f64 / 29.0).powi(2)) + 4.0 / 29.0
        }
    });
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

/// Return the CIEDE2000 color difference of two CIELAB colors (Sharma, Wu, and Dalal, 2005).
fn ciede2000([l1, a1, b1]: [f64; 3], [l2, a2, b2]: [f64; 3]) -> f64 {
    let mean_chroma = (a1.hypot(b1) + a2.hypot(b2)) / 2.0;
    let g = 0.5 * (1.0 - (mean_chroma.powi(7) / (mean_chroma.powi(7) + 25f64.powi(7))).sqrt());
    let (a1, a2) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (c1, c2) = (a1.hypot(b1), a2.hypot(b2));
    let hue = |b: f64, a: f64| b.atan2(a).to_degrees().rem_euclid(360.0);
    let (h1, h2) = (hue(b1, a1), hue(b2, a2));
    let dh = if c1 * c2 == 0.0 {
        0.0
    } else {
        (h2 - h1 + 180.0).rem_euclid(360.0) - 180.0
    };
    let big_dh = 2.0 * (c1 * c2).sqrt() * (dh / 2.0).to_radians().sin();
    let (mean_l, mean_c) = ((l1 + l2) / 2.0, (c1 + c2) / 2.0);
    let mean_h = if c1 * c2 == 0.0 {
        h1 + h2
    } else if (h1 - h2).abs() <= 180.0 {
        (h1 + h2) / 2.0
    } else if h1 + h2 < 360.0 {
        (h1 + h2 + 360.0) / 2.0
    } else {
        (h1 + h2 - 360.0) / 2.0
    };
    let cos = |degrees: f64| degrees.to_radians().cos();
    let t =
        1.0 - 0.17 * cos(mean_h - 30.0) + 0.24 * cos(2.0 * mean_h) + 0.32 * cos(3.0 * mean_h + 6.0)
            - 0.20 * cos(4.0 * mean_h - 63.0);
    let rotation = -(60.0 * (-((mean_h - 275.0) / 25.0).powi(2)).exp())
        .to_radians()
        .sin()
        * 2.0
        * (mean_c.powi(7) / (mean_c.powi(7) + 25f64.powi(7))).sqrt();
    let sl = 1.0 + 0.015 * (mean_l - 50.0).powi(2) / (20.0 + (mean_l - 50.0).powi(2)).sqrt();
    let (sc, sh) = (1.0 + 0.045 * mean_c, 1.0 + 0.015 * mean_c * t);
    let (dl, dc, dh) = ((l2 - l1) / sl, (c2 - c1) / sc, big_dh / sh);
    (dl * dl + dc * dc + dh * dh + rotation * dc * dh).sqrt()
}

/// Role colors, the diverging-map ends, and the ring stay apart under simulated deficiencies.
#[test]
fn role_colors_stay_distinct_under_color_vision_deficiency() {
    use designopt_plotting::style::{
        BAD_COLOR, BLUE, GOOD_COLOR, INFEASIBLE_RING_COLOR, ITEM_COLORS, NEUTRAL_COLOR,
        PHASE_COLOR, diverging_color,
    };
    // Machado, Oliveira, and Fernandes (2009): protanopia, deuteranopia, tritanopia.
    const MATRICES: [[[f64; 3]; 3]; 3] = [
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
    ];
    // Sharma, Wu, and Dalal (2005), test pair 1.
    let sharma = ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
    assert!((sharma - 2.0425).abs() < 1e-4, "{sharma}");
    let worst = |first: [u8; 3], second: [u8; 3]| {
        std::iter::once(None)
            .chain(MATRICES.iter().map(Some))
            .map(|vision| ciede2000(simulated_lab(first, vision), simulated_lab(second, vision)))
            .fold(f64::INFINITY, f64::min)
    };
    let mut roles = ITEM_COLORS.to_vec();
    roles.extend([GOOD_COLOR, BAD_COLOR, NEUTRAL_COLOR, PHASE_COLOR]);
    for (index, &first) in roles.iter().enumerate() {
        for &second in &roles[index + 1..] {
            // Tol blue and Tol green are 8.6 apart under tritanopia, the rarest deficiency;
            // every other pair is at least 11.7 apart (mauve and light grey, deuteranopia).
            let blue_green = [first, second] == [BLUE, GOOD_COLOR];
            let minimum = if blue_green { 8.5 } else { 11.5 };
            let distance = worst(first, second);
            assert!(distance >= minimum, "{first:?} {second:?}: {distance}");
        }
    }
    assert!(worst(diverging_color(0.0), diverging_color(1.0)) >= 20.0);
    assert!(worst(diverging_color(0.45), diverging_color(0.55)) >= 20.0);
    assert!(worst(INFEASIBLE_RING_COLOR, BAD_COLOR) >= 20.0);
}

/// The gradient of a diverging key shows the member color of each value, also near zero.
#[test]
fn diverging_key_gradient_matches_the_member_colors() {
    use designopt_plotting::style::diverging_color;
    use designopt_plotting::{TrussData, TrussPlotOptions, truss_diagnostic_svg};
    let nodes = array![[0., 0.], [1., 0.], [0.5, 1.]];
    let plot = truss_diagnostic_svg(
        &TrussData {
            node_positions: nodes.view(),
            connectivity: &[[0, 1], [1, 2], [2, 0]],
            cross_section_areas: None,
            element_response: Some(&[-0.1, 0.0, 1.0]),
            node_displacements: None,
        },
        &TrussPlotOptions {
            response_limits: Some((-1.0, 3.0)),
            ..TrussPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    let gradient = plot.svg.split("<linearGradient").nth(1).unwrap();
    let gradient = gradient.split("</linearGradient>").next().unwrap();
    let stops: Vec<(f64, [f64; 3])> = gradient
        .split("<stop offset=\"")
        .skip(1)
        .map(|stop| {
            let (offset, rest) = stop.split_once('"').unwrap();
            let color = rest.split("stop-color=\"#").nth(1).unwrap();
            let channel = |i: usize| f64::from(u8::from_str_radix(&color[i..i + 2], 16).unwrap());
            (
                offset.parse().unwrap(),
                [channel(0), channel(2), channel(4)],
            )
        })
        .collect();
    for value in [-1.0, -0.6, -0.3, -0.1, -0.05, 0.05, 0.1, 0.3, 1.0, 2.0, 3.0] {
        let position = (value + 1.0) / 4.0;
        let after = stops
            .iter()
            .position(|(offset, _)| *offset >= position)
            .unwrap();
        let (o1, c1) = stops[after];
        let (o0, c0) = if after == 0 {
            stops[0]
        } else {
            stops[after - 1]
        };
        let t = if o1 > o0 {
            (position - o0) / (o1 - o0)
        } else {
            1.0
        };
        let fraction = if value < 0.0 {
            0.5 - 0.5 * value / -1.0
        } else {
            0.5 + 0.5 * value / 3.0
        };
        let member = diverging_color(fraction);
        for i in 0..3 {
            let key = c0[i] + t * (c1[i] - c0[i]);
            assert!(
                (key - f64::from(member[i])).abs() <= 3.0,
                "value {value}: key {key} vs member {} in channel {i}",
                member[i]
            );
        }
    }
}
