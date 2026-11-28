//! Protects the logarithmic and symmetric logarithmic axes, stem history lines, and the history
//! renderer names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AxisScale, CoordinateOrder, DesignOptError, HistoryLine, HistoryOrder, HistoryRenderer,
    PlotOptions, ReferenceLine, Result, Series2d, SeriesStyle, SvgPlot, diagnostic_svg,
    ellipse_svg, history_svg, history_xy_svg, scatter_svg,
};
use ndarray::array;
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Convert a JSON list of numbers into a vector; the strings "nan", "inf", and "-inf" stand for
/// the nonfinite values.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| match item.as_str() {
            Some("nan") => f64::NAN,
            Some("inf") => f64::INFINITY,
            Some("-inf") => f64::NEG_INFINITY,
            Some(other) => panic!("unknown number text {other}"),
            None => item.as_f64().expect("number"),
        })
        .collect()
}

/// The drawn elements of an SVG figure that the tests read.
#[derive(Default)]
struct Drawing {
    /// Centers of all circles.
    circles: Vec<(f64, f64)>,
    /// `d`, `stroke`, and whether `stroke-linejoin` is set, of every path.
    paths: Vec<(String, String, bool)>,
    /// The data clip rectangle: left, top, width, height.
    clip: (f64, f64, f64, f64),
}

/// Parse an SVG document completely and collect its circles, paths, and data clip rectangle.
fn drawing(plot: &SvgPlot) -> Drawing {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut result = Drawing::default();
    let mut in_clip = false;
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
                let text = |key: &[u8]| attributes.iter().find(|a| a.0 == key).map(|a| a.1.clone());
                let number = |key: &[u8]| text(key).unwrap().parse::<f64>().unwrap();
                match tag.name().as_ref() {
                    b"clipPath" => in_clip = text(b"id").as_deref() == Some("data"),
                    b"rect" if in_clip => {
                        result.clip = (
                            number(b"x"),
                            number(b"y"),
                            number(b"width"),
                            number(b"height"),
                        );
                        in_clip = false;
                    }
                    b"circle" => result.circles.push((number(b"cx"), number(b"cy"))),
                    b"path" => result.paths.push((
                        text(b"d").unwrap_or_default(),
                        text(b"stroke").unwrap_or_default(),
                        text(b"stroke-linejoin").is_some(),
                    )),
                    _ => {}
                }
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    result
}

/// Return the axis scale of a `transforms` case of the vector file.
fn case_scale(case: &Value) -> AxisScale {
    match case["scale"].as_str().expect("scale") {
        "log" => AxisScale::Log,
        "symlog" => AxisScale::SymmetricLog {
            linear_threshold: case["linear_threshold"].as_f64().expect("threshold"),
        },
        other => panic!("unknown scale {other}"),
    }
}

/// Every vertical position of a logarithmic or symmetric logarithmic axis equals the Matplotlib
/// axes fraction that DesignOptPy draws, and a symmetric logarithmic axis names its threshold.
///
/// Fixture: `G347-axis-scales.json`, `transforms`; `diagnostic_svg` with one unlabeled scatter at
/// `x = 0.5`, `x_limits` `[0, 1]`, and the case limits as `y_limits`. Each circle center has
/// `cy = top + height (1 - fraction)` with `top` and `height` of the data clip rectangle.
/// Tolerance: 0.01 pixel (circle centers carry two decimals, the clip rectangle three).
/// Regression: the linear part drawn with `linscale` instead of `linscale / (1 - 1/10)`, a wrong
/// sign rule below zero, or a missing threshold note.
#[test]
fn axis_positions_match_the_reference_vector() {
    let vector = reference_vector("G347-axis-scales.json");
    for case in vector["transforms"].as_array().expect("transforms") {
        let scale = case_scale(case);
        let limits = numbers(&case["limits"]);
        let values = numbers(&case["values"]);
        let fractions = numbers(&case["fractions"]);
        let series = Series2d {
            label: String::new(),
            points: values.iter().map(|&v| [0.5, v]).collect(),
            color: designopt_plotting::style::BLUE,
            style: SeriesStyle::Scatter,
            dashed: false,
        };
        let options = PlotOptions {
            x_limits: Some((0.0, 1.0)),
            y_limits: Some((limits[0], limits[1])),
            y_scale: scale,
            ..PlotOptions::default()
        };
        let plot = diagnostic_svg(&[series], &[], &[], &options).unwrap();
        assert_eq!((plot.plotted, plot.skipped), (values.len(), 0), "{case}");
        let figure = drawing(&plot);
        let (_, top, _, height) = figure.clip;
        assert_eq!(figure.circles.len(), values.len(), "{case}");
        for ((_, cy), fraction) in figure.circles.iter().zip(&fractions) {
            let expected = top + height * (1.0 - fraction);
            assert!((cy - expected).abs() <= 0.01, "{case}: {cy} != {expected}");
        }
        let note = plot.svg.contains("vertical scale: linear up to");
        assert_eq!(note, scale != AxisScale::Log, "{case}");
    }
}

/// A symmetric logarithmic axis with a tiny threshold draws extreme finite values at their true
/// positions, although the ratio `|v| / t` of such a value exceeds the `f64` range.
///
/// Fixture: threshold `t = 1e-300`, so `s(v) = sign(v) (c + log10(|v|) + 300)` beyond `t`, with
/// `c = 2/3`. (1) `history_xy_svg` with values `[1e20, 1e100, 1e300]` and automatic limits: all
/// three records are drawn, and the middle marker lies at `(400 - 320) / (600 - 320)` of the way
/// between the outer markers. (2) `diagnostic_svg` with values `[-1e300, -1, 0, 1, 1e300]` and
/// explicit limits `[-1e300, 1e300]`: each circle center has `cy = top + height (1 - f)` with
/// `f = (s(v) - s(low)) / (s(high) - s(low))`. (3) `diagnostic_svg` with the explicit limits
/// `[2e299, 5e299]`, which hold no decade: the linear tick rule labels the data range with the
/// shared factor `×10^299`. Tolerance: 0.01 pixel for a center against the clip rectangle, and
/// 0.015 pixel for the middle marker against two other rounded centers.
/// Regression: the overflowing ratio counted finite values as nonpositive omissions and wrote NaN
/// coordinates, and the overflowing inverse labeled the ticks with the largest `f64` value.
#[test]
fn symmetric_logarithmic_axis_places_extreme_finite_values() {
    let threshold = 1e-300;
    let scale = AxisScale::SymmetricLog {
        linear_threshold: threshold,
    };
    let history = history_xy_svg(
        &[0.0, 1.0, 2.0],
        &[1e20, 1e100, 1e300],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &PlotOptions {
            y_scale: scale,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    assert_eq!((history.plotted, history.skipped), (3, 0));
    assert!(!history.svg.contains("NaN") && !history.svg.contains("nonpositive"));
    let circles = drawing(&history).circles;
    assert_eq!(circles.len(), 3);
    let middle = circles[0].1 + (circles[2].1 - circles[0].1) * (80.0 / 280.0);
    assert!((circles[1].1 - middle).abs() <= 0.015, "{circles:?}");

    let c = 0.6 / 0.9;
    let scaled = |v: f64| {
        if v == 0.0 {
            0.0
        } else {
            v.signum() * (c + v.abs().log10() + 300.0)
        }
    };
    let values = [-1e300, -1.0, 0.0, 1.0, 1e300];
    let series = Series2d {
        label: String::new(),
        points: values.iter().map(|&v| [0.5, v]).collect(),
        color: designopt_plotting::style::BLUE,
        style: SeriesStyle::Scatter,
        dashed: false,
    };
    let limited = |limits: (f64, f64)| PlotOptions {
        x_limits: Some((0.0, 1.0)),
        y_limits: Some(limits),
        y_scale: scale,
        ..PlotOptions::default()
    };
    let plot = diagnostic_svg(&[series], &[], &[], &limited((-1e300, 1e300))).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (5, 0));
    assert!(!plot.svg.contains("NaN"));
    let figure = drawing(&plot);
    let (_, top, _, height) = figure.clip;
    assert_eq!(figure.circles.len(), values.len());
    for ((_, cy), value) in figure.circles.iter().zip(values) {
        let fraction = (scaled(value) - scaled(-1e300)) / (scaled(1e300) - scaled(-1e300));
        let expected = top + height * (1.0 - fraction);
        assert!((cy - expected).abs() <= 0.01, "{value}: {cy} != {expected}");
    }

    let narrow = Series2d {
        label: String::new(),
        points: vec![[0.5, 3e299]],
        color: designopt_plotting::style::BLUE,
        style: SeriesStyle::Scatter,
        dashed: false,
    };
    let plot = diagnostic_svg(&[narrow], &[], &[], &limited((2e299, 5e299))).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (1, 0));
    assert!(
        plot.svg
            .contains("×10<tspan baseline-shift=\"super\" font-size=\"75%\">299</tspan>"),
        "{}",
        plot.svg
    );
}

/// The wide-range rule gives the DesignOptPy scale for every recorded value list.
///
/// Fixture: `G347-axis-scales.json`, `log_if_wide`. Tolerance: exact (a scale name).
/// Regression: a ratio of exactly 100 made logarithmic, a nonpositive value accepted, or a
/// nonfinite value not ignored.
#[test]
fn wide_value_rule_matches_the_reference_vector() {
    let vector = reference_vector("G347-axis-scales.json");
    for case in vector["log_if_wide"].as_array().expect("log_if_wide") {
        let scale = AxisScale::log_if_wide(numbers(&case["values"]));
        assert_eq!(scale.as_str(), case["expected"].as_str().unwrap(), "{case}");
    }
}

/// On logarithmic axes, decades have equal lengths, and a zero coordinate is omitted and counted.
///
/// Fixture: coordinates `[0, 1, 10, 100]` and values `[5, 1e3, 1e1, 1e-1]` with both scales `Log`.
/// The record at coordinate 0 has no position. The three drawn markers are equally spaced
/// horizontally and vertically (one and two decades apart). Tolerance: 0.01 pixel.
/// Regression: a zero coordinate drawn at a false position, or omitted without a count.
#[test]
fn logarithmic_history_spaces_decades_equally_and_counts_nonpositive_records() {
    let options = PlotOptions {
        x_scale: AxisScale::Log,
        y_scale: AxisScale::Log,
        ..PlotOptions::default()
    };
    let plot = history_xy_svg(
        &[0.0, 1.0, 10.0, 100.0],
        &[5.0, 1e3, 1e1, 1e-1],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Straight,
        &options,
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let circles = drawing(&plot).circles;
    assert_eq!(circles.len(), 3);
    let (dx1, dx2) = (circles[1].0 - circles[0].0, circles[2].0 - circles[1].0);
    let (dy1, dy2) = (circles[1].1 - circles[0].1, circles[2].1 - circles[1].1);
    assert!(dx1 > 0.0 && (dx1 - dx2).abs() <= 0.01, "{circles:?}");
    assert!(dy1 > 0.0 && (dy1 - dy2).abs() <= 0.01, "{circles:?}");
    assert!(plot.svg.contains(
        "records shown: 3; omitted as nonfinite: 0; omitted as nonpositive on a log axis: 1"
    ));
}

/// A stem history draws one stem from the zero baseline to each finite value, and none for a
/// missing value.
///
/// Fixture: coordinates `[0, 1, 2, 3]` and values `[1, -2, NaN, 3]` with `HistoryLine::Stem` at
/// the default options. The stem path has three vertical segments; each starts at the height of
/// the baseline and ends at a marker center; the baseline lies inside the data area and spans
/// the drawn coordinates. Tolerance: 0.01 pixel.
/// Regression: stems from the lower axis edge instead of zero, or a stem for a missing value.
#[test]
fn stem_history_draws_one_stem_per_finite_record() {
    let plot = history_xy_svg(
        &[0.0, 1.0, 2.0, 3.0],
        &[1.0, -2.0, f64::NAN, 3.0],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Stem,
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let figure = drawing(&plot);
    let (left, top, width, height) = figure.clip;
    // The baseline is the one path drawn with an absolute horizontal command.
    let baselines: Vec<&String> = figure
        .paths
        .iter()
        .filter(|(d, _, _)| d.contains('H'))
        .map(|(d, _, _)| d)
        .collect();
    assert_eq!(baselines.len(), 1, "{:?}", figure.paths);
    let parts: Vec<f64> = baselines[0]
        .trim_start_matches('M')
        .split([',', 'H'])
        .map(|v| v.parse().unwrap())
        .collect();
    let (x0, zero, x1) = (parts[0], parts[1], parts[2]);
    assert!(zero > top && zero < top + height, "baseline {zero}");
    assert!(x0 >= left && x1 <= left + width && x0 < x1);
    // The stems are the blue path of vertical segments, without the rounded joins of a line.
    let stems: Vec<&String> = figure
        .paths
        .iter()
        .filter(|(d, stroke, joined)| stroke == "#4477aa" && !joined && d.contains('V'))
        .map(|(d, _, _)| d)
        .collect();
    assert_eq!(stems.len(), 1, "{:?}", figure.paths);
    let segments: Vec<(f64, f64, f64)> = stems[0]
        .split('M')
        .filter(|s| !s.is_empty())
        .map(|segment| {
            let values: Vec<f64> = segment
                .split([',', 'V'])
                .map(|v| v.parse().unwrap())
                .collect();
            (values[0], values[1], values[2])
        })
        .collect();
    assert_eq!(segments.len(), 3);
    assert_eq!(figure.circles.len(), 3);
    for ((x, start, end), (cx, cy)) in segments.iter().zip(&figure.circles) {
        assert!((start - zero).abs() <= 0.01, "{segments:?}");
        assert!(
            (x - cx).abs() <= 0.01 && (end - cy).abs() <= 0.01,
            "{segments:?}"
        );
    }
    // The second value is negative, so its stem goes down from zero.
    assert!(segments[1].2 > zero && segments[0].2 < zero);
}

/// Every scale request that a figure cannot draw is an input error.
///
/// Fixture: a logarithmic axis with limits from 0; symmetric logarithmic thresholds 0 and NaN;
/// `equal_aspect: Some(true)` with a logarithmic axis; `scatter_svg` (a plot with its own frame)
/// and `ellipse_svg` (a user of the shared diagnostic layout) with a logarithmic axis; stems on a
/// logarithmic vertical axis; and a horizontal reference line at 0 on a logarithmic vertical axis.
/// Regression: a scale silently ignored (an input without effect), or a value drawn where the
/// axis cannot show it.
#[test]
fn axis_scale_requests_that_cannot_be_drawn_are_rejected() {
    let rejected = |result: Result<SvgPlot>| matches!(result, Err(DesignOptError::InvalidInput(_)));
    let log_y = PlotOptions {
        y_scale: AxisScale::Log,
        ..PlotOptions::default()
    };
    let history = [1.0, 2.0];
    assert!(rejected(history_svg(
        &history,
        &PlotOptions {
            y_limits: Some((0.0, 1.0)),
            ..log_y.clone()
        }
    )));
    for linear_threshold in [0.0, f64::NAN] {
        let options = PlotOptions {
            y_scale: AxisScale::SymmetricLog { linear_threshold },
            ..PlotOptions::default()
        };
        assert!(rejected(history_svg(&history, &options)));
    }
    let equal = PlotOptions {
        x_scale: AxisScale::Log,
        equal_aspect: Some(true),
        ..PlotOptions::default()
    };
    assert!(rejected(history_svg(&history, &equal)));
    let linear_only = |result: Result<SvgPlot>| matches!(result, Err(DesignOptError::InvalidInput(message)) if message.contains("linear axes only"));
    let points = array![[1.0, 1.0], [2.0, 3.0]];
    assert!(linear_only(scatter_svg(points.view(), None, &log_y)));
    assert!(linear_only(ellipse_svg(
        [1.0, 1.0],
        [0.5, 0.5],
        0.0,
        16,
        &log_y
    )));
    assert!(rejected(history_xy_svg(
        &[1.0, 2.0],
        &[1.0, 2.0],
        HistoryOrder::StrictlyIncreasing,
        HistoryLine::Stem,
        &log_y
    )));
    let series = Series2d {
        label: String::new(),
        points: vec![[1.0, 1.0], [2.0, 10.0]],
        color: designopt_plotting::style::BLUE,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: false,
    };
    let reference = ReferenceLine::Horizontal {
        value: 0.0,
        label: "zero".into(),
        color: designopt_plotting::style::NEUTRAL_COLOR,
    };
    assert!(rejected(diagnostic_svg(
        std::slice::from_ref(&series),
        &[],
        &[reference],
        &log_y
    )));
    assert!(diagnostic_svg(&[series], &[], &[], &log_y).is_ok());
}

/// The history renderer and history line names equal the DesignOptPy `line_type` spellings and
/// read back under the choice-name rule, and each renderer maps to its line shape and axis scales.
///
/// Fixture: every `HistoryRenderer` and `HistoryLine`, `Line` in another letter case, and the near
/// misses `semilog-y` and `straight`. Regression: a renderer name or mapping that differs from
/// DesignOptPy.
#[test]
fn history_renderer_names_round_trip() {
    for renderer in HistoryRenderer::ALL {
        assert_eq!(
            HistoryRenderer::from_name(renderer.as_str()),
            Some(renderer)
        );
    }
    for line in [HistoryLine::Straight, HistoryLine::Step, HistoryLine::Stem] {
        assert_eq!(HistoryLine::from_name(line.as_str()), Some(line));
    }
    let names: Vec<&str> = HistoryRenderer::ALL.iter().map(|r| r.as_str()).collect();
    assert_eq!(
        names,
        ["line", "stairs", "stem", "semilogx", "semilogy", "loglog"]
    );
    assert_eq!(
        HistoryRenderer::from_name("Line"),
        Some(HistoryRenderer::Line)
    );
    assert_eq!(HistoryRenderer::from_name("semilog-y"), None);
    assert_eq!(HistoryLine::from_name("straight"), None);
    assert_eq!(HistoryRenderer::SemilogY.line(), HistoryLine::Straight);
    assert_eq!(HistoryRenderer::SemilogY.y_scale(), AxisScale::Log);
    assert_eq!(HistoryRenderer::SemilogY.x_scale(), AxisScale::Linear);
    assert_eq!(HistoryRenderer::LogLog.x_scale(), AxisScale::Log);
    assert_eq!(HistoryRenderer::Stairs.line(), HistoryLine::Step);
    assert_eq!(HistoryRenderer::Stem.line(), HistoryLine::Stem);
    assert_eq!(
        AxisScale::SymmetricLog {
            linear_threshold: 1.0
        }
        .as_str(),
        "symlog"
    );
}
