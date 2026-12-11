//! Private tests of the number text and the tick labels of the figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AxesOptions, Axis, Canvas, Decor, FigureOptions, Ticks, key_end_number, level_labels, number,
    text_width,
};

/// The number text rounds to three significant digits first, as DesignOptPy does.
#[test]
fn number_rounds_to_three_significant_digits_before_choosing_its_form() {
    assert_eq!(number(3609.5), "3610");
    assert_eq!(number(1118.0), "1120");
    assert!(number(99960.0).starts_with("1×10<tspan"));
}

/// Automatic ticks label every tick with one decimal count; whole numbers have no decimals.
#[test]
fn tick_labels_share_the_decimals_of_the_step_and_drop_them_on_whole_numbers() {
    let quarters = Ticks::new(
        Axis {
            low: 0.0,
            high: 1.0,
        },
        4,
        false,
    );
    assert_eq!(quarters.labels, ["0", "0.25", "0.50", "0.75", "1"]);
    let halves = Ticks::new(
        Axis {
            low: -1.0,
            high: 1.0,
        },
        4,
        false,
    );
    assert_eq!(halves.labels, ["−1", "−0.5", "0", "0.5", "1"]);
}

/// When the first nice step holds fewer than two ticks, the next smaller nice steps are tried in
/// turn, as Matplotlib's `MaxNLocator` does: 0.1 to 0.9 in two bins gives 0.25, 0.5, 0.75.
#[test]
fn ticks_walk_back_through_smaller_nice_steps_until_two_fit() {
    for (low, high, count, expected) in [
        (0.1, 0.9, 2, vec![0.25, 0.5, 0.75]),
        (-0.9, -0.1, 2, vec![-0.75, -0.5, -0.25]),
        (1.1, 1.9, 1, vec![1.25, 1.5, 1.75]),
        (-1.9, -1.1, 1, vec![-1.75, -1.5, -1.25]),
    ] {
        let ticks = Ticks::new(Axis { low, high }, count, false);
        assert_eq!(ticks.values.len(), expected.len(), "{low}..{high}");
        for (value, wanted) in ticks.values.iter().zip(&expected) {
            assert!(
                (value - wanted).abs() < 1e-12,
                "{low}..{high}: {:?}",
                ticks.values
            );
        }
    }
}

/// Horizontal tick labels leave a gap of at least 16 pixels, also when several bin counts give
/// the same step: a 306-pixel figure with the limits 10001 to 10002 and 0 to 1 starts at six
/// ticks 0.2 apart, which five bins keep, and keeps its long labels apart.
#[test]
fn horizontal_tick_labels_stay_apart_on_a_narrow_figure() {
    let figure = FigureOptions {
        width: 306,
        ..FigureOptions::default()
    };
    let axes = AxesOptions {
        x_limits: Some((10001.0, 10002.0)),
        y_limits: Some((0.0, 1.0)),
        ..AxesOptions::default()
    };
    let canvas = Canvas::new(
        &figure,
        &axes,
        Axis {
            low: 10001.0,
            high: 10002.0,
        },
        Axis {
            low: 0.0,
            high: 1.0,
        },
        &Decor::default(),
    )
    .unwrap();
    let marker = "\" text-anchor=\"middle\">";
    let labels: Vec<(f64, &str)> = canvas
        .svg
        .split("<text x=\"")
        .skip(1)
        .filter_map(|rest| {
            let (x, after) = rest.split_once('"')?;
            let label = after.split_once(marker)?.1.split('<').next()?;
            label
                .starts_with(|c: char| c.is_ascii_digit())
                .then(|| (x.parse().ok(), label))
                .and_then(|(x, label)| Some((x?, label)))
        })
        .collect();
    assert!(labels.len() >= 2, "{labels:?}");
    let size = figure.text().axes;
    for pair in labels.windows(2) {
        let needed = text_width(pair[0].1, size).max(text_width(pair[1].1, size)) + 16.0;
        assert!(pair[1].0 - pair[0].0 >= needed - 0.01, "{labels:?}");
    }
}

/// Factored key ends are mantissas of the tick factor, padded to the tick decimals.
#[test]
fn factored_key_end_labels_are_padded_mantissas_of_the_tick_factor() {
    for (low, high, ends) in [
        (1.5e-5, 1.8e-5, ["1.50", "1.80"]),
        (-1.8e-5, -1.5e-5, ["−1.80", "−1.50"]),
    ] {
        let ticks = Ticks::new(Axis { low, high }, 6, false);
        assert_eq!(ticks.decimals, Some(2));
        assert!(ticks.factor.is_some());
        assert!(ticks.labels.iter().any(|label| label.ends_with("1.55")));
        assert_eq!(key_end_number(low, &ticks), ends[0]);
        assert_eq!(key_end_number(high, &ticks), ends[1]);
    }
}

/// Ticks near both ends of the floating-point range keep a nice step, not only the two ends.
#[test]
fn ticks_at_the_ends_of_the_floating_point_range_keep_their_nice_step() {
    for high in [1e-307, 1e308] {
        let ticks = Ticks::new(Axis { low: 0.0, high }, 4, false);
        assert_eq!(
            ticks.labels,
            ["0", "0.25", "0.50", "0.75", "1"],
            "0 to {high:e}"
        );
    }
}

/// Key labels of levels on a large offset differ from each other.
#[test]
fn key_levels_on_a_large_offset_get_distinct_labels() {
    for levels in [
        [1e6, 1e6 + 0.2, 1e6 + 0.4, 1e6 + 0.6],
        [1000.1, 1000.2, 1000.3, 1000.4],
        [0.001, 0.001 + 1e-18, 0.001 + 2e-18, 0.001 + 3e-18],
    ] {
        let labels = level_labels(&levels);
        let distinct: std::collections::BTreeSet<_> = labels.iter().collect();
        assert_eq!(distinct.len(), levels.len(), "{labels:?}");
    }
    assert_eq!(level_labels(&[1.5, 2.0, 2.25]), ["1.50", "2", "2.25"]);
}
