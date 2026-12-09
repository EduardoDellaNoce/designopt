//! Private tests of the callout placement of the SSO figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{CalloutStyle, FrameText, Rect, place_callouts};
use crate::FigureText;

/// A leader through a dense marker cluster loses to a leader through one marker.
#[test]
fn callout_leader_avoids_a_dense_marker_cluster() {
    let anchor = (300.0, 150.0);
    // The axes are 20 pixels high, so only text beside the point fits: to the right or to the
    // left. Three markers lie on the right leader, between its clearance samples, so it has the
    // better clearance. One marker lies on the left leader.
    let markers = [
        (anchor.0 + 11.1, anchor.1),
        (anchor.0 + 20.3, anchor.1),
        (anchor.0 + 29.4, anchor.1),
        (anchor.0 - 10.5, anchor.1),
    ];
    // `None` between the points breaks the path, so the figure has markers and no segments.
    let mut path = vec![Some(anchor)];
    for marker in markers {
        path.extend([None, Some(marker)]);
    }
    let rect = Rect {
        left: 0.0,
        top: anchor.1 - 10.0,
        width: 600.0,
        height: 20.0,
    };
    let placed = place_callouts(
        &[(0, "last, $k = 40$".to_string())],
        &path,
        rect,
        &(Vec::new(), Vec::new()),
        CalloutStyle {
            ring: 6.5,
            marker: 3.5,
            size: FigureText::STANDARD.text,
        },
        FrameText::of(FigureText::STANDARD),
    );
    let leader = &placed[0];
    assert!(
        leader.end.0 < anchor.0,
        "leader {:?} to {:?}",
        leader.start,
        leader.end
    );
}
