//! Protect the closed region surfaces of 3D candidate slices: their faces wind outward and close
//! the region, and the scene renderer skips their back faces while it still counts them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignBox, Result};
use designopt_plotting::*;
use ndarray::{ArrayView2, array};

/// Return the 3D slice of the ball `|x| <= 0.8` over the envelope `[0, 1]^3` at the grid step 0.1.
/// The ball center is a corner of the envelope, so the region meets three envelope faces and the
/// surface has flat caps there. The score `|x|^2 - 0.64` is negative inside.
fn ball_slice(upper_z: f64) -> CandidateSliceData {
    let bounds = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    let envelope = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, upper_z]).unwrap();
    let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let scores: Vec<f64> = rows
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|x| x * x).sum::<f64>() - 0.64)
            .collect();
        Ok((scores.iter().map(|&s| s <= 0.0).collect(), scores))
    };
    let options = CandidatePlotOptions {
        step_size: Some(0.1),
        ..CandidatePlotOptions::default()
    };
    candidate_slice(
        &bounds,
        &envelope,
        &[0, 1, 2],
        &[0.0, 0.0, 0.0],
        &mut classifier,
        &options,
    )
    .unwrap()
}

/// The faces of a 3D candidate slice form a closed surface with outward winding, and only that
/// surface is marked closed.
///
/// Fixture: the ball slice of [`ball_slice`], and the same classifier over the planar envelope
/// `z = 0`. Expected: `closed_surface` is true; every directed edge `(a, b)` of a face occurs as
/// often as its reverse `(b, a)`, with vertices snapped to 1e-9 (no boundary and one consistent
/// winding); the signed volume
/// `sum(v0 · (v1 × v2)) / 6` is positive and within 10 % of the ball octant volume `π 0.8^3 / 6`
/// (the surface interpolates the grid scores, so it is not exact). The planar slice is an open
/// sheet: `closed_surface` is false.
///
/// Regression: marching tetrahedra triangles in an order that does not follow the field (then the
/// renderer culls visible faces), a surface with holes at the envelope faces, or a planar sheet
/// that is marked closed.
#[test]
fn candidate_slice_surface_is_closed_and_winds_outward() {
    let slice = ball_slice(1.0);
    assert!(slice.closed_surface);
    assert!(!slice.faces.is_empty());
    // Two faces can compute one crossing point along an edge in opposite directions, which gives
    // vertices that differ in the last bits; the edge check snaps vertices to 1e-9 first.
    let key = |index: usize| slice.vertices[index].map(|v| (v * 1e9).round() as i64);
    let mut edges = BTreeMap::<([i64; 3], [i64; 3]), i64>::new();
    for face in &slice.faces {
        for k in 0..3 {
            let (a, b) = (key(face[k]), key(face[(k + 1) % 3]));
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    assert!(edges.values().all(|&balance| balance == 0));
    let volume: f64 = slice
        .faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|index| slice.vertices[index]);
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
        })
        .sum();
    let octant = std::f64::consts::PI * 0.8f64.powi(3) / 6.0;
    assert!(volume > 0.0);
    assert!(
        (volume - octant).abs() < 0.1 * octant,
        "{volume} vs {octant}"
    );

    let sheet = ball_slice(0.0);
    assert!(!sheet.faces.is_empty());
    assert!(!sheet.closed_surface);
}

/// A translucent closed region skips its back faces in the SVG but counts them as drawn surface
/// triangles, and an open surface draws every face.
///
/// Fixture: the ball slice of [`ball_slice`] through `candidate_slice_scene` at opacity 0.25 (its
/// triangles plus the 12 dashed envelope edges), drawn by `scene3d_svg` with the default camera and
/// options; then the same scene with every closed-surface mark cleared. Expected with the marks:
/// `hidden_back_faces` is positive and below the face count; `plotted` counts every face and edge;
/// the SVG writes `faces - hidden_back_faces` face paths (`<path color=`) in one group with the
/// 0.8-pixel seam; the count note reads
/// "shown: 12 segments, F surface triangles (H hidden back faces not drawn); omitted as
/// nonfinite: 0". Expected without the marks: no hidden face, every face written, the same
/// `plotted`, and the note without the parenthesis.
///
/// Regression: culled faces that leave the counts (a changed result signal), culled faces of an
/// open surface, or culled faces that the SVG still writes.
#[test]
fn closed_region_scene_skips_and_counts_back_faces() {
    let slice = ball_slice(1.0);
    let faces = slice.faces.len();
    let scene = candidate_slice_scene(&slice, 0.25).unwrap();
    assert!(scene.triangles.iter().all(|t| t.closed_surface));
    let plot = scene3d_svg(&scene, &Camera3d::default(), &PlotOptions::default()).unwrap();
    let hidden = plot.hidden_back_faces;
    assert!(hidden > 0 && hidden < faces, "{hidden} of {faces}");
    assert_eq!((plot.plotted, plot.skipped), (faces + 12, 0), "counts");
    assert_eq!(
        plot.svg.matches("<path color=\"").count(),
        faces - hidden,
        "faces"
    );
    assert_eq!(
        plot.svg
            .matches("stroke=\"currentColor\" stroke-width=\"0.8\"")
            .count(),
        1,
        "one group with the wide seam"
    );
    assert!(plot.svg.contains(&format!(
        "shown: 12 segments, {faces} surface triangles ({hidden} hidden back faces not drawn); omitted as nonfinite: 0"
    )));

    let mut open = scene.clone();
    for triangle in &mut open.triangles {
        triangle.closed_surface = false;
    }
    let plot = scene3d_svg(&open, &Camera3d::default(), &PlotOptions::default()).unwrap();
    assert_eq!(plot.hidden_back_faces, 0);
    assert_eq!((plot.plotted, plot.skipped), (faces + 12, 0));
    assert_eq!(plot.svg.matches("<path color=\"").count(), faces);
    assert!(plot.svg.contains(&format!(
        "shown: 12 segments, {faces} surface triangles; omitted as nonfinite: 0"
    )));
}
