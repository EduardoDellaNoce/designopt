//! SVG behavior checks without windows or a browser.

use designopt_plotting::{
    BoxOverlay, HistoryOrder, PlotOptions, SvgPlot, boxes_svg, heatmap_svg, history_svg,
    history_xy_svg, intervals_svg, population_svg, scatter_svg, scatter_svg_colored_with_boxes,
    surrogate_svg, truss_svg,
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
    }];
    let options = PlotOptions {
        title: "x < y & \"quoted\"".into(),
        ..PlotOptions::default()
    };
    let plot = scatter_svg_colored_with_boxes(points.view(), &colors, &bounds, &options).unwrap();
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
            &options
        )
        .is_err()
    );
    let repeated = history_xy_svg(
        &[1., 1., 20.],
        &[100., 200., 300.],
        HistoryOrder::Nondecreasing,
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
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., f64::NAN, 0.],
            &[100., 200., 300.],
            HistoryOrder::Nondecreasing,
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10.],
            &[100.],
            HistoryOrder::StrictlyIncreasing,
            &options
        )
        .is_err()
    );
    assert!(
        history_xy_svg(
            &[1., 10., 20.],
            &[100., 200., 300.],
            HistoryOrder::StrictlyIncreasing,
            &PlotOptions {
                max_points: 2,
                ..options.clone()
            }
        )
        .is_err()
    );
    let empty = history_xy_svg(&[], &[], HistoryOrder::StrictlyIncreasing, &options).unwrap();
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
