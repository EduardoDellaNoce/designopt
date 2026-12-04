//! Protect the clipping of far-out coordinates: a line between distant endpoints keeps its exact visible part, and
//! no written coordinate is infinite or NaN, for coordinates up to `f64::MAX`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{SvgPlot, svg_grid};

/// Return a one-panel figure grid of a 640 x 579 document with the given drawing.
fn grid_of(drawing: &str) -> SvgPlot {
    let panel = SvgPlot {
        svg: format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"579\" viewBox=\"0 0 640 579\"><rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>{drawing}</svg>"
        ),
        plotted: 1,
        skipped: 0,
        hidden_back_faces: 0,
    };
    svg_grid(&[panel], 1).unwrap()
}

/// Return the numbers of every `d` attribute of a document, one list per attribute.
fn path_numbers(svg: &str) -> Vec<Vec<f64>> {
    svg.split(" d=\"")
        .skip(1)
        .map(|data| {
            data[..data.find('"').unwrap()]
                .split(|c: char| c.is_ascii_alphabetic() || c == ',' || c == ' ')
                .filter(|token| !token.is_empty())
                .map(|token| token.parse().unwrap())
                .collect()
        })
        .collect()
}

/// Lines between distant exact endpoints stay on their exact line and reach the band edges.
#[test]
fn distant_lines_through_the_canvas_stay_on_their_exact_line() {
    // Every endpoint is an exact float on its line, so the written points must lie on it.
    let powers = [(60, 93), (93, 60), (66, 81), (75, 75), (89, 62), (93, 93)];
    for k in [3.0_f64, 0.5, -1.75, 64.0] {
        let mut distances: Vec<(f64, f64)> = powers
            .iter()
            .map(|&(p, q)| (2.0_f64.powi(p), 2.0_f64.powi(q)))
            .collect();
        if k == 3.0 {
            distances.push((1e20, 1e22));
        }
        // The band [-640, 1280] x [-640, 1219] holds the part of y = k x between these two x values.
        let (y_low, y_high) = if k > 0.0 {
            (-640.0, 1219.0)
        } else {
            (1219.0, -640.0)
        };
        let x_low = (-640.0_f64).max(y_low / k);
        let x_high = 1280.0_f64.min(y_high / k);
        let (low, high) = ([x_low, k * x_low], [x_high, k * x_high]);
        for (t1, t2) in distances {
            let (start, end) = ([-t1, -k * t1], [t2, k * t2]);
            for (from, to, first, last) in [(start, end, low, high), (end, start, high, low)] {
                let figure = grid_of(&format!(
                    "<path d=\"M{},{}L{},{}\" fill=\"none\" stroke=\"#444444\" stroke-width=\"1.6\"/>",
                    from[0], from[1], to[0], to[1]
                ));
                let paths = path_numbers(&figure.svg);
                assert!(
                    !paths.is_empty(),
                    "k = {k}, from {from:?} to {to:?}: the line was removed"
                );
                let numbers = &paths[0];
                let case = format!("k = {k}, from {from:?} to {to:?}: {numbers:?}");
                assert!(numbers.len() >= 4, "{case}");
                for point in numbers.chunks(2) {
                    let distance = (point[1] - k * point[0]).abs() / (1.0 + k * k).sqrt();
                    assert!(
                        distance <= 0.01,
                        "{case}: {point:?} lies {distance} px off the line"
                    );
                }
                let gap = |point: &[f64], expected: [f64; 2]| {
                    (point[0] - expected[0]).hypot(point[1] - expected[1])
                };
                assert!(gap(&numbers[..2], first) <= 0.01, "{case}: start");
                assert!(
                    gap(&numbers[numbers.len() - 2..], last) <= 0.01,
                    "{case}: end"
                );
            }
        }
    }
}

/// Coordinates up to `f64::MAX` write only finite numbers near the canvas, solid and dashed.
#[test]
fn huge_coordinates_write_only_finite_numbers() {
    let max = f64::MAX;
    let shapes = [
        format!("<path d=\"M{},100L{},100\"", -0.75 * max, 0.75 * max),
        format!("<path d=\"M{},{}L{},{}\"", -max, -max, max, max),
        format!("<path d=\"M{},5L{},7\"", -1e300, 1e300),
        format!("<path d=\"M100,300L130,{}L400,200\"", -max),
        format!(
            "<path d=\"M{},{}L{},{}L{},{}L{},{}Z\" fill=\"#bbbbbb\"",
            -max, max, max, -max, max, max, -max, -max
        ),
        format!(
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
            -max, -max, max, max
        ),
    ];
    let mut drawing = String::new();
    for shape in &shapes {
        let fill = if shape.contains("fill=") {
            ""
        } else {
            " fill=\"none\""
        };
        drawing.push_str(&format!(
            "{shape}{fill} stroke=\"#444444\" stroke-width=\"1.6\"/>"
        ));
        drawing.push_str(&format!(
            "{shape}{fill} stroke=\"#444444\" stroke-width=\"1.6\" stroke-dasharray=\"5.92 2.56\"/>"
        ));
    }
    let figure = grid_of(&drawing);
    assert!(
        !figure.svg.contains("NaN") && !figure.svg.contains("inf"),
        "{}",
        figure.svg
    );
    let paths = path_numbers(&figure.svg);
    assert!(paths.len() >= 2 * shapes.len() - 2, "{}", figure.svg);
    for value in paths.iter().flatten() {
        assert!(
            // 1920 pixels is three figure sides, the outer clipping band.
            value.is_finite() && value.abs() <= 1920.0,
            "{value} in {}",
            figure.svg
        );
    }
}
