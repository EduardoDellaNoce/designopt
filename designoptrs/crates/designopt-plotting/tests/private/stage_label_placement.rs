//! Private test of the joint label placement of the population stage views.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Label, Obstacles, named_entry, place_labels, sample_line};

/// A stage label takes a free position: no marker, link, or other label under its text.
#[test]
fn stage_label_moves_off_markers_links_and_other_labels() {
    // A 200 x 200 pixel area: markers fill the right half, a link crosses the lower left.
    let area = [0.0, 0.0, 200.0, 200.0];
    let mut obstacles = Obstacles::default();
    for i in 0..9 {
        for j in 0..19 {
            obstacles
                .marks
                .push([110.0 + 10.0 * f64::from(i), 10.0 + 10.0 * f64::from(j), 4.0]);
        }
    }
    sample_line(&mut obstacles.lines, (0.0, 140.0), (100.0, 140.0));
    let label = |y: f64| Label {
        stack: None,
        joined: false,
        point: (100.0, y),
        forms: vec![vec!["member".into()]],
        widths: vec![45.0],
    };
    let (spots, failed) = place_labels(&[label(100.0), label(90.0)], 10.0, area, &obstacles);
    assert_eq!(failed, 0);
    let [a, b] = [spots[0].rect, spots[1].rect];
    assert!(a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1]);
    for rect in [a, b] {
        let inside = |x: f64, y: f64| x >= rect[0] && x <= rect[2] && y >= rect[1] && y <= rect[3];
        assert!(!obstacles.marks.iter().any(|m| inside(m[0], m[1])));
        assert!(!obstacles.lines.iter().any(|&(x, y)| inside(x, y)));
    }
}

/// Moved ring names follow the role word of their legend entry.
#[test]
fn moved_ring_names_follow_the_role_word_of_the_legend_entry() {
    assert_eq!(
        named_entry("competing members", "members 1, 2"),
        "competing members 1, 2"
    );
    assert_eq!(
        named_entry("candidates of the highlighted couple", "candidates 1, 2"),
        "candidates 1, 2 of the highlighted couple"
    );
}
