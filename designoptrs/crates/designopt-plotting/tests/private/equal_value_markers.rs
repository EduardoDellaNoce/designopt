//! Protects the equal-value test of the nested history markers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

/// Return a history panel of two variable curves on a value axis of `renderer`.
fn panel(first: Vec<f64>, second: Vec<f64>, renderer: HistoryRenderer) -> HistoryPanel<'static> {
    let curve = |column: usize, values: Vec<f64>| Curve {
        label: format!("x{column}"),
        values,
        color: item_color(column),
        shape: Shape::of_series(column),
        dash: None,
        open: false,
    };
    HistoryPanel::new(
        &[0.0, 1.0, 2.0],
        vec![curve(0, first), curve(1, second)],
        "value".into(),
        HistoryScales::of(renderer),
    )
}

/// A difference that is visible on the panel gets no equal-value ring, also on a large offset.
#[test]
fn offset_values_that_differ_on_the_panel_are_not_nested() {
    let offset = panel(
        vec![1e6, 1e6 + 1e-2, 1e6 + 2e-2],
        vec![1e6 + 1e-4, 1e6 + 3e-2, 1e6 + 1e-2],
        HistoryRenderer::Line,
    );
    assert!(nested_markers(&offset).is_empty());
    let small = panel(
        vec![1e-13, 1e-8, 1e-3],
        vec![5e-13, 1e-2, 1e-1],
        HistoryRenderer::SemilogY,
    );
    assert!(nested_markers(&small).is_empty());
}

/// Equal values get one ring, wherever the panel sits on the value axis.
#[test]
fn equal_values_are_nested() {
    let offset = panel(
        vec![1e6, 1e6 + 1e-2, 1e6 + 2e-2],
        vec![1e6, 1e6 + 3e-2, 1e6 + 1e-2],
        HistoryRenderer::Line,
    );
    assert_eq!(nested_markers(&offset), vec![(0, 1, 0)]);
    // A span of -1e308 to 1e308 overflows a plain subtraction; the start stays the only match.
    let wide = panel(
        vec![0.0, -1e308, 1e308],
        vec![0.0, 1e308, -1e308],
        HistoryRenderer::Line,
    );
    assert_eq!(nested_markers(&wide), vec![(0, 1, 0)]);
}
