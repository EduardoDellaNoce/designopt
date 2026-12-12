//! Private tests of the legend grid and the legend key glyphs of the figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Handle, LegendEntry, LegendGrid, handle_center, legend_grid_or_rows};
use crate::svg_elements;

/// A legend grid aligns the entries of each column, as a Matplotlib legend does.
#[test]
fn legend_grid_aligns_the_entries_of_each_column() {
    let grid = LegendGrid::new(&[(0, 50.0), (1, 100.0), (2, 60.0), (3, 90.0)], 250.0, 10.0);
    assert_eq!(grid.rows, [[0, 1], [2, 3]]);
    assert_eq!(grid.lefts, [[0.0, 70.0], [0.0, 70.0]]);
    assert_eq!(grid.width, 170.0);
}

/// Entries of unequal width are packed when a regular grid needs more rows.
#[test]
fn legend_grid_packs_unequal_entries_when_the_grid_needs_more_rows() {
    let items = [
        (0, 200.0),
        (1, 20.0),
        (2, 20.0),
        (3, 20.0),
        (4, 20.0),
        (5, 20.0),
    ];
    let grid = LegendGrid::new(&items, 255.0, 10.0);
    assert_eq!(grid.rows, [vec![0], vec![1, 2, 3, 4, 5]]);
}

/// A legend key draws its glyph at the center of its handle.
#[test]
fn key_glyph_sits_at_the_handle_center() {
    // Legend size 10: the handle is 16 pixels long.
    assert_eq!(handle_center(0.0, 10.0), 8.0);
}

/// Assert that every horizontal text of `svg` that `checked` accepts lies inside `[0, width]`,
/// and that one text at least is checked.
fn assert_texts_inside(svg: &str, width: f64, checked: impl Fn(&str) -> bool) {
    let elements = svg_elements::elements(svg);
    let texts: Vec<usize> = (0..elements.len())
        .filter(|&i| {
            elements[i].name == "text" && !elements[i].attributes.contains_key("transform")
        })
        .filter(|&i| checked(&elements[i].markup))
        .collect();
    assert!(!texts.is_empty());
    for i in texts {
        let text = &elements[i];
        let size: f64 = svg_elements::inherited(&elements, i, "font-size")
            .expect("font size")
            .parse()
            .expect("numeric font size");
        let length = crate::fonts::text_width(&text.markup, size);
        let anchor = text
            .attributes
            .get("text-anchor")
            .map_or("start", String::as_str);
        let start = text.number("x")
            - match anchor {
                "middle" => length / 2.0,
                "end" => length,
                _ => 0.0,
            };
        let end = start + length;
        assert!(
            start >= 0.0 && end <= width,
            "{:?} spans [{start:.2}, {end:.2}], outside [0, {width}]",
            text.markup
        );
    }
}

/// A two-group classifier legend stays inside a single-column figure.
#[test]
fn grouped_classifier_legend_fits_a_single_column() {
    use crate::style::{FigureColumn, FigureShape};
    let samples = ndarray::array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let region = crate::CandidateSliceData {
        dimensions: vec![0, 1],
        envelope: vec![[0.0, 1.0], [0.0, 1.0]],
        filled_triangles: vec![[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0]]],
        ..crate::CandidateSliceData::default()
    };
    let figure = crate::FigureOptions::with_shape(FigureShape::Square, FigureColumn::Single);
    let plot = crate::classifier_training_svg(
        samples.view(),
        crate::ClassLabels::Boolean {
            labels: &[false, true, true],
            positive_class: None,
        },
        None,
        Some(&region),
        &figure,
        &crate::AxesOptions::default(),
    )
    .unwrap();
    assert_texts_inside(&plot.svg, 340.0, |_| true);
}

/// A headed comparison legend of long run labels stays inside a single-column figure.
#[test]
fn headed_comparison_legend_fits_a_single_column() {
    use crate::{SsoComparisonOptions, SsoComparisonRun, SsoPhase, SsoRunHistory, SsoRunKind};
    let history = |kind| SsoRunHistory {
        kind,
        phase: vec![
            SsoPhase::Exploration,
            SsoPhase::Exploration,
            SsoPhase::Consolidation,
        ],
        evaluations: vec![20; 3],
        cumulative_evaluations: vec![20, 40, 60],
        purity: vec![0.5, 0.75, 1.0],
        measure_before_trim: vec![2.0, 2.4, 1.5],
        measure_after_trim: vec![1.5, 1.8, 1.5],
        growth_rate: vec![0.1, 0.12, f64::NAN],
        cumulative_time: vec![0.1, 0.2, 0.3],
        ..SsoRunHistory::default()
    };
    let run = |kind| SsoComparisonRun {
        history: history(kind),
        label: Some("iteration growth rate = 0.125".into()),
        ..SsoComparisonRun::default()
    };
    let options = SsoComparisonOptions {
        column: crate::style::FigureColumn::Single,
        ..SsoComparisonOptions::default()
    };
    let views = crate::sso_comparison_views(
        &[run(SsoRunKind::Box)],
        &[run(SsoRunKind::Component)],
        &options,
    )
    .unwrap();
    let view = views.iter().find(|view| view.name == "Measure").unwrap();
    // The legend texts: the two headers and the run labels (end labels add the method).
    assert_texts_inside(&view.plot.svg, 340.0, |markup| {
        markup.ends_with("runs:") || markup == "iteration growth rate = 0.125"
    });
}

/// A grid of fixed columns that is too wide keeps the entry order, or the order of its column
/// groups when its columns are groups.
#[test]
fn too_wide_column_grid_keeps_the_entry_order() {
    let entries: Vec<LegendEntry> = (0..6)
        .map(|k| LegendEntry {
            text: format!("entry number {k}"),
            handle: Handle::Marker {
                color: [0, 0, 0],
                shape: super::Shape::Circle,
            },
        })
        .collect();
    let order = |groups| -> Vec<usize> {
        legend_grid_or_rows(&entries, 3, groups, 250.0, 12.0)
            .rows
            .concat()
    };
    assert_eq!(order(false), [0, 1, 2, 3, 4, 5]);
    assert_eq!(order(true), [0, 3, 1, 4, 2, 5]);
}
