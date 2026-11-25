//! SVG behavior checks without windows or a browser.

use designopt_plotting::{
    BoxOverlay, HistoryLine, HistoryOrder, PlotOptions, SvgPlot, boxes_svg, heatmap_svg,
    history_svg, history_xy_svg, intervals_svg, population_svg, scatter_svg,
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
    let options = PlotOptions {
        title: "x < y & \"quoted\"".into(),
        ..PlotOptions::default()
    };
    let plot =
        scatter_svg_colored_with_boxes(points.view(), &colors, &[], &bounds, &options).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (2, 1));
    assert!(plot.svg.contains("#808080"));
    assert!(plot.svg.contains("#ff6400"));
    assert!(plot.svg.contains("#0a141e"));
    assert!(plot.svg.contains("x &lt; y &amp; &quot;quoted&quot;"));
    check_svg(&plot);
    assert!(scatter_svg(points.view(), Some(&[true]), &options).is_err());
}

/// History gaps remain gaps. Extreme finite coordinates produce a finite SVG.
#[test]
fn history_gaps_and_extreme_axes_remain_truthful() {
    let plot = history_svg(&[1., f64::NAN, 3., 4.], &PlotOptions::default()).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let (_, path) = history_display(&plot);
    assert_eq!(path.matches('M').count(), 2);
    assert_eq!(path.matches('L').count(), 1);
    check_svg(&plot);
    let points = array![[-f64::MAX, -f64::MAX], [f64::MAX, f64::MAX]];
    check_svg(&scatter_svg(points.view(), None, &PlotOptions::default()).unwrap());
    let empty = array![[f64::NAN, f64::INFINITY]];
    let plot = scatter_svg(empty.view(), None, &PlotOptions::default()).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (0, 1));
    check_svg(&plot);
}

/// Read displayed horizontal marker positions and the history line from valid SVG.
/// Numerical parsing avoids depending on decimal formatting or fixed plot margins.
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
    let options = PlotOptions {
        x_label: "Iteration".into(),
        ..Default::default()
    };
    let coordinates = [1.0, 10.0, 20.0];
    let complete = history_xy_svg(
        &coordinates,
        &[100., 200., 300.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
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
    let options = PlotOptions::default();
    assert_eq!(HistoryOrder::default(), HistoryOrder::StrictlyIncreasing);
    assert!(
        history_xy_svg(
            &[1., 1., 20.],
            &[100., 200., 300.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &options
        )
        .is_err()
    );
    let repeated = history_xy_svg(
        &[1., 1., 20.],
        &[100., 200., 300.],
        HistoryOrder::Nondecreasing,
        HistoryLine::Straight,
        &options,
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
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., f64::NAN, 0.],
            &[100., 200., 300.],
            HistoryOrder::Nondecreasing,
            HistoryLine::Straight,
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10.],
            &[100.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10., 20.],
            &[100., 200., 300.],
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &PlotOptions {
                max_points: 2,
                ..options.clone()
            }
        )
        .is_err()
    );
    let empty = history_xy_svg(
        &[],
        &[],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
    )
    .unwrap();
    assert_eq!((empty.plotted, empty.skipped), (0, 0));
    check_svg(&empty);
}

/// Render generic box, grid, population, surrogate, and truss fixtures, with shape failures rejected.
#[test]
fn numerical_exports_accept_small_generic_inputs_and_reject_bad_shapes() {
    let options = PlotOptions::default();
    check_svg(&intervals_svg(&[0., 1.], &[0., 2.], &options).unwrap());
    check_svg(
        &boxes_svg(
            array![[0., 0.], [1., 1.]].view(),
            array![[0., 0.], [2., 3.]].view(),
            &options,
        )
        .unwrap(),
    );
    let grid = heatmap_svg(
        &[0., 1., 2.],
        &[0., 1.],
        array![[0., f64::NAN]].view(),
        &options,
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
        )
        .unwrap(),
    );
    check_svg(&surrogate_svg(&[0., 1.], &[0.1, 1.1], Some(&[0.2, 0.1]), &options).unwrap());
    let nodes = array![[0., 0.], [1., 0.], [0., 1.]];
    check_svg(
        &truss_svg(
            nodes.view(),
            &[[0, 1], [1, 2]],
            [0, 1],
            Some(&[-1., 2.]),
            None,
            1.,
            &options,
        )
        .unwrap(),
    );
    assert!(truss_svg(nodes.view(), &[[0, 99]], [0, 1], None, None, 1., &options).is_err());
    assert!(heatmap_svg(&[0., 0.], &[0., 1.], array![[1.]].view(), &options).is_err());
    assert!(intervals_svg(&[2.], &[1.], &options).is_err());
    assert!(surrogate_svg(&[0.], &[0.], Some(&[-1.]), &options).is_err());
}

/// Axis spans that floating-point numbers resolve poorly still produce a finite SVG.
/// Regression: tick loops did not end near 1e16, where k and k + 1 round to the same number, and
/// the equal-scale tick search did not end for subnormal spans.
#[test]
fn nearly_unresolvable_axes_still_finish() {
    let options = PlotOptions {
        x_limits: Some((1e16, 1e16 + 4.0)),
        ..PlotOptions::default()
    };
    check_svg(&history_svg(&[1.0, 2.0], &options).unwrap());
    check_svg(
        &designopt_plotting::ellipse_svg([0.0; 2], [5e-323; 2], 0.0, 8, &PlotOptions::default())
            .unwrap(),
    );
}

/// Named colors give a legend with finite-sample counts, and a row color without a name is
/// rejected, so a legend never omits a drawn category.
/// Regression: colored scatters drew categories without any legend.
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
    let options = PlotOptions::default();
    let plot =
        scatter_svg_colored_with_boxes(points.view(), &colors, &categories, &[], &options).unwrap();
    check_svg(&plot);
    assert!(plot.svg.contains(">good design (2)<"));
    assert!(plot.svg.contains(">bad design (1)<"));
    assert!(
        scatter_svg_colored_with_boxes(points.view(), &colors, &categories[..1], &[], &options)
            .is_err()
    );
}

/// A step history holds each value until the next coordinate, so it never draws values between
/// records that the history did not have.
/// Regression: best-so-far histories were joined by sloped segments.
#[test]
fn step_history_holds_values_until_the_next_record() {
    let options = PlotOptions::default();
    let plot = history_xy_svg(
        &[0., 10., 20.],
        &[3., 2., 1.],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Step,
        &options,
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

/// A diverging color key whose range is far from symmetric keeps zero at the grey center, and a
/// signed heatmap colors a zero cell grey.
/// Regression: with limits (-1e16, 1), the zero stop of the key gradient was deduplicated away.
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
            response_limits: Some((-1e16, 1.0)),
            ..TrussPlotOptions::default()
        },
        &PlotOptions::default(),
    )
    .unwrap();
    check_svg(&plot);
    assert!(plot.svg.contains(&format!("stop-color=\"{grey}\"")));
    let heatmap = heatmap_svg(
        &[0., 1., 2., 3.],
        &[0., 1.],
        array![[-0.2, 0.0, 3.0]].view(),
        &PlotOptions::default(),
    )
    .unwrap();
    assert!(
        heatmap
            .svg
            .contains(&format!("fill=\"{grey}\"><title>0</title>"))
    );
}

/// A box history counts every finite bound pair once, leaves a gap for a missing bound, and
/// rejects reversed bounds.
/// Regression: none; protects the new box-convergence view (`box_history_svg`).
#[test]
fn box_history_counts_bound_pairs_and_rejects_reversed_bounds() {
    use designopt_plotting::box_history_svg;
    let lower = array![[0., 1.], [0.5, f64::NAN], [1., 2.]];
    let upper = array![[4., 5.], [3.5, 4.], [3., 3.]];
    let names = ["x1 (mm)".to_string(), "x2 (mm)".to_string()];
    let options = PlotOptions::default();
    let plot = box_history_svg(lower.view(), upper.view(), &names, None, &options).unwrap();
    check_svg(&plot);
    assert_eq!((plot.plotted, plot.skipped), (5, 1));
    let reversed = array![[5., 1.], [0.5, 1.], [1., 2.]];
    assert!(box_history_svg(reversed.view(), upper.view(), &names, None, &options).is_err());
}

/// A residual plot states the root-mean-square error, the mean residual, and the share of
/// observations within one standard deviation, and counts nonfinite samples as omitted.
/// Regression: none; protects the new surrogate residual view (`surrogate_residual_svg`).
#[test]
fn surrogate_residuals_report_error_and_coverage() {
    use designopt_plotting::surrogate_residual_svg;
    let plot = surrogate_residual_svg(
        &[1., 2., 3., f64::NAN],
        &[1.5, 2., 2.5, 1.],
        Some(&[1., 1., 0.1, 1.]),
        &PlotOptions::default(),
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
    assert!(plot.svg.contains("67 % of 3 observations within"));
}

/// A classified scatter matrix counts good and bad samples in its legend, draws the projected box,
/// counts the samples inside the box in all variables,
/// and rejects a reversed box.
/// Regression: none; protects the classified matrix view (`scatter_matrix_svg` with labels).
#[test]
fn classified_scatter_matrix_names_classes_and_box() {
    use designopt_plotting::scatter_matrix_svg;
    let samples = array![[0.2, 0.3], [0.9, 0.8], [0.5, f64::NAN]];
    let names = ["x1 (mm)".to_string(), "x2 (mm)".to_string()];
    let good = [true, false, true];
    let low = [0.0, 0.0];
    let high = [0.6, 0.6];
    let options = PlotOptions::default();
    let plot = scatter_matrix_svg(
        samples.view(),
        &names,
        Some(&good),
        Some((&low, &high)),
        false,
        &options,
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
            false,
            &options
        )
        .is_err()
    );
}

/// A calibration curve counts finite observations, names its method in the note, labels the
/// 100 % ends of its axes, and rejects mismatched lengths and negative standard deviations.
/// Regression: tick-label thinning left the 0-100 % axes labeled 0, 40, 80 without 100.
#[test]
fn calibration_curve_counts_observations_and_rejects_bad_deviations() {
    use designopt_plotting::surrogate_calibration_svg;
    let options = PlotOptions::default();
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

/// A short diverging key keeps its zero label, the change of sign.
/// Regression: the clearance kept from the key ends was applied between interior ticks, so a
/// 108-pixel truss key showed 50 and -50 but no 0.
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
        &PlotOptions::default(),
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

/// The calibration view counts an observation exactly one standard deviation away as inside
/// the ±1 standard deviation interval, as the surrogate note does.
/// Regression: the marked level took z from a quantile round trip (0.99999996), so |r| = σ
/// counted as outside and the view disagreed with `surrogate_svg`.
#[test]
fn calibration_one_sigma_share_matches_the_surrogate_note() {
    use designopt_plotting::surrogate_calibration_svg;
    let options = PlotOptions::default();
    let plot = surrogate_calibration_svg(&[0.0], &[1.0], &[1.0], &options).unwrap();
    assert!(plot.svg.contains("68.3 (±1σ) → 100 %"));
    let parity = surrogate_svg(&[0.0], &[1.0], Some(&[1.0]), &options).unwrap();
    assert!(
        parity
            .svg
            .contains("100 % of 1 observations within ±1 standard deviation")
    );
}

/// The surrogate note states a representable root-mean-square error and mean residual for
/// extreme inputs: a residual near the largest float and a tiny residual next to a huge value.
/// Regression: squaring or subtracting first overflowed (an "unavailable" error) or erased the
/// tiny residual (an error of zero).
#[test]
fn surrogate_note_survives_extreme_residuals() {
    let options = PlotOptions::default();
    let huge = surrogate_svg(&[-1e308, 0., 0., 0.], &[1e308, 0., 0., 0.], None, &options).unwrap();
    let tiny = surrogate_svg(&[1e308, 0.], &[1e308, 1e-100], None, &options).unwrap();
    // sqrt((2e308)^2 / 4) = 1e308; sqrt((1e-100)^2 / 2) = 7.07e-101 and mean 5e-101.
    assert!(huge.svg.contains("root-mean-square error 1×10^308"));
    assert!(tiny.svg.contains("root-mean-square error 7.07×10^−101"));
    assert!(tiny.svg.contains("5×10^−101"));
}

/// The diverging map shows zero as its 3:1 grey and magnitude as lightness: equal magnitudes of
/// opposite sign have the same CIELAB lightness L*, which falls from zero to both ends.
/// Regression: a lighter center (#C8C8C8) or an arm lighter than the center made the sign change
/// how strong a magnitude looks, also in grayscale print.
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

/// The gradient of a diverging key shows the color of each value at its key position, also near
/// zero and on asymmetric limits, where the map bends between its anchors.
/// Regression: the gradient had stops only at even positions, at zero, and at the middle of each
/// arm, so with limits (-1, 3) the key showed about #748CA3 where a member of -0.1 is #548EC9.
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
        &PlotOptions::default(),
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
