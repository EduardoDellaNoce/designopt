//! The shortcuts of the 3D paint order skip only overlap tests that cannot order a pair, so the
//! paint order stays that of the plain overlap tests.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Camera3d, ClipBuffers, Cover, Depth, Line3d, LineLayer, LinePattern, MIN_OVERLAP, PLAIN_ORDER,
    Part, Point3d, PointRole, Scene3d, SceneMarker, Triangle3d, clip_depths, gaps_within, join_box,
    overlap, scene3d_svg, segment_part, too_thin,
};
use crate::{AxesOptions, FigureOptions};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a random part near `center`, of about `size`: a triangle, a segment rectangle, or a
/// needle whose ends lie a few representable numbers apart.
fn random_part(rng: &mut ChaCha8Rng, center: f64, size: f64) -> Part {
    let point = |rng: &mut ChaCha8Rng| {
        let mut p = [0.0; 3].map(|_| center + size * rng.random_range(-1.0..1.0));
        p[2] = size * rng.random_range(-1.0..1.0);
        p
    };
    let a = point(rng);
    match rng.random_range(0..3) {
        0 => {
            let (b, c) = (point(rng), point(rng));
            let turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let corners = if turn >= 0.0 { [a, b, c] } else { [a, c, b] };
            Part::new(
                Cover::Polygon(corners.iter().map(|v| [v[0], v[1]]).collect()),
                Depth {
                    at: a,
                    slope: [rng.random_range(-2.0..2.0), rng.random_range(-2.0..2.0)],
                },
            )
        }
        kind => {
            let b = if kind == 1 {
                point(rng)
            } else {
                let mut b = a;
                for _ in 0..rng.random_range(1..4) {
                    let k = rng.random_range(0..3);
                    b[k] = if rng.random_bool(0.5) {
                        b[k].next_up()
                    } else {
                        b[k].next_down()
                    };
                }
                b
            };
            let half = size * rng.random_range(0.01..0.5);
            segment_part(a, b, half).unwrap_or_else(|| {
                Part::new(
                    Cover::Disc([a[0], a[1]], half),
                    Depth {
                        at: a,
                        slope: [0.0, 0.0],
                    },
                )
            })
        }
    }
}

/// A needle overlaps nothing, and a pair within reach gets no order, as the clip finds.
#[test]
fn shortcuts_agree_with_the_overlap_test() {
    let mut rng = ChaCha8Rng::seed_from_u64(175);
    let mut buffers = ClipBuffers::default();
    let (mut needles, mut within, mut overlaps) = (0, 0, 0);
    // Pixel units from ordinary to extreme ratios of coordinate to pixel (2^-51 near 1).
    for (center, unit) in [
        (0.0, 1.0),
        (100.0, 0.05),
        (1.0, 2f64.powi(-51)),
        (1e6, 1e-6),
        // Side tests in the subnormal range.
        (0.0, 2f64.powi(-520)),
    ] {
        let min_area = MIN_OVERLAP * unit * unit;
        for _ in 0..20_000 {
            let size = unit * [0.3, 3.0, 30.0][rng.random_range(0..3)];
            let (a, b) = (
                random_part(&mut rng, center, size),
                random_part(&mut rng, center, size),
            );
            let region = join_box(&a.bounds, &b.bounds);
            if too_thin(&a, &region, min_area) && matches!(b.cover, Cover::Polygon(_)) {
                needles += 1;
                assert!(overlap(&a, &b, min_area, &mut buffers).is_none());
                assert!(overlap(&b, &a, min_area, &mut buffers).is_none());
            }
            let reach = unit * rng.random_range(0.0..10.0);
            let skipped = clip_depths(&a).is_some_and(|d| gaps_within(d, &b, reach));
            if let Some((_, corners)) = overlap(&a, &b, min_area, &mut buffers) {
                overlaps += 1;
                let gaps: Vec<f64> = corners
                    .iter()
                    .map(|&p| b.depth.at(p) - a.depth.at(p))
                    .collect();
                if skipped {
                    within += 1;
                    assert!(!gaps.iter().all(|&g| g < -reach) && !gaps.iter().all(|&g| g > reach));
                }
            }
        }
    }
    assert!(
        needles > 2000 && within > 2000 && overlaps > 10_000,
        "{needles} {within} {overlaps}"
    );
}

/// Return a scene of two translucent surfaces with needle faces, a segment, and markers of about
/// `size` around the point `[center; 3]`, in a frame of half width `half`.
fn generated_scene(rng: &mut ChaCha8Rng, center: f64, half: f64, size: f64) -> Scene3d {
    let mut triangles = Vec::new();
    for (color, closed) in [([200, 40, 40], true), ([40, 40, 200], false)] {
        for _ in 0..60 {
            let a: [f64; 3] = [0.0; 3].map(|_| center + size * rng.random_range(-1.0..1.0));
            let mut b = a.map(|v| v + 0.4 * size * rng.random_range(-1.0..1.0));
            let mut c = a.map(|v| v + 0.4 * size * rng.random_range(-1.0..1.0));
            // Every third face is degenerate: its corners lie one representable number apart.
            if triangles.len() % 3 == 0 {
                b = a.map(f64::next_up);
                c = [a[0].next_down(), a[1], a[2].next_up()];
            }
            triangles.push(Triangle3d {
                points: [a, b, c],
                color,
                opacity: 0.4,
                closed_surface: closed,
            });
        }
    }
    let point = |position: [f64; 3]| Point3d {
        position,
        color: [0, 0, 0],
        radius: 3.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    };
    Scene3d {
        points: vec![point([center; 3]), point([center + 0.6 * size; 3])],
        lines: vec![Line3d {
            points: [[center - size; 3], [center + size; 3]],
            color: [0, 0, 0],
            width: 1.0,
            pattern: LinePattern::Solid,
            opacity: 1.0,
            layer: LineLayer::Data,
        }],
        triangles,
        axis_limits: Some([[center - half, center + half]; 3]),
        ..Scene3d::default()
    }
}

/// The shortcuts keep the SVG of generated scenes, from wide faces to sub-pixel faces and at an
/// extreme ratio of coordinate to pixel.
#[test]
fn shortcuts_keep_the_paint_order_of_generated_scenes() {
    let mut rng = ChaCha8Rng::seed_from_u64(175);
    for (center, half, size) in [
        (0.0, 1.0, 0.5),
        (0.0, 30.0, 0.5),
        (0.0, 300.0, 0.5),
        (1.0, 1e-13, 4e-14),
    ] {
        let scene = generated_scene(&mut rng, center, half, size);
        let render = |plain: bool| {
            PLAIN_ORDER.set(plain);
            let plot = scene3d_svg(
                &scene,
                &Camera3d::default(),
                &FigureOptions::default(),
                &AxesOptions::default(),
            );
            PLAIN_ORDER.set(false);
            plot.unwrap().svg
        };
        assert!(render(false) == render(true), "frame half width {half}");
    }
}

/// A narrow part whose side tests underflow is no needle (review case of #175: the clip then
/// keeps every corner of the other part).
#[test]
fn part_with_underflowing_side_tests_is_no_needle() {
    let square = |side: f64, low: f64| {
        Part::new(
            Cover::Polygon(vec![
                [low, low],
                [low + side, low],
                [low + side, low + side],
                [low, low + side],
            ]),
            Depth {
                at: [0.0; 3],
                slope: [0.0, 0.0],
            },
        )
    };
    let (thin, other) = (square(1e-250, 0.0), square(2e-75, -1e-75));
    let mut buffers = ClipBuffers::default();
    assert!(overlap(&other, &thin, 1e-160, &mut buffers).is_some());
    assert!(!too_thin(
        &thin,
        &join_box(&thin.bounds, &other.bounds),
        1e-160
    ));
}
