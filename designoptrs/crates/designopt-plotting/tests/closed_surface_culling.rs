//! Protect the closed region surfaces of 3D candidate slices: their faces wind outward and close
//! the region, only a surface that is closed as returned is marked closed, and the scene renderer
//! skips the back faces of marked surfaces while it still counts them.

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
    // The edge check compares vertex coordinates snapped to 1e-9, so it does not depend on how
    // the slice joins its vertices.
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

/// A region that the map to physical coordinates collapses into one plane is not marked closed,
/// so every one of its faces is drawn, at any coordinate scale.
///
/// Fixture: for each scale `s` of 1, 2^-600, and 2^600, bounds and envelope `[10 s, 11 s]^3` at the
/// grid step 0.25, the score `(z - 10 s) / s`, and the acceptance `score <= 0`, so only the grid
/// layer `z = 10 s` is accepted. The two sides of the extracted surface lie closer together than
/// the rounding step of `10 s`, so the physical map joins them into one open sheet. The scene is
/// drawn at opacity 0.25 from above (elevation 90 degrees). Expected for each scale: the slice has
/// faces, `closed_surface` is false, no back face is hidden, and the SVG writes one face path per
/// face.
///
/// Regression: a mark set from the envelope shape alone, which marked this open sheet closed, so
/// the renderer culled all of its faces and the region disappeared from above; and an area test of
/// the dropped faces whose physical cross products underflow at s = 2^-600 (or overflow at
/// s = 2^600), which reported the sheet faces as flat and marked the sheet closed again.
#[test]
fn collapsed_region_is_unmarked_and_draws_every_face() {
    for s in [1.0, 2f64.powi(-600), 2f64.powi(600)] {
        let cube =
            DesignBox::new(array![10.0, 10.0, 10.0] * s, array![11.0, 11.0, 11.0] * s).unwrap();
        let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
            let scores: Vec<f64> = rows
                .rows()
                .into_iter()
                .map(|row| (row[2] - 10.0 * s) / s)
                .collect();
            Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
        };
        let options = CandidatePlotOptions {
            step_size: Some(0.25),
            ..CandidatePlotOptions::default()
        };
        let slice = candidate_slice(
            &cube,
            &cube,
            &[0, 1, 2],
            &[10.0 * s, 10.0 * s, 10.0 * s],
            &mut classifier,
            &options,
        )
        .unwrap();
        let faces = slice.faces.len();
        assert!(faces > 0, "s = {s:e}");
        assert!(!slice.closed_surface, "s = {s:e}");
        let scene = candidate_slice_scene(&slice, 0.25).unwrap();
        let camera = Camera3d {
            elevation: 90.0,
            ..Camera3d::default()
        };
        let plot = scene3d_svg(&scene, &camera, &PlotOptions::default()).unwrap();
        assert_eq!(plot.hidden_back_faces, 0, "s = {s:e}");
        assert_eq!(
            plot.svg.matches("<path color=\"").count(),
            faces,
            "s = {s:e}"
        );
    }
}

/// Marching tetrahedra wind every triangle toward the values above the level, also on huge and
/// tiny axes.
///
/// Fixture: one voxel with the axes `[0, s]` on all three coordinates, for `s` = 1, 1e200, and
/// 1e-200, and the linear fields `g · u` of the local corner coordinates `u` (0 or 1 per axis),
/// with `g = (±1, ±2, ±4)` (all eight sign choices) and the levels -6.5 to 6.5 in steps of 1. The
/// eight corner values of one field are distinct integers and no level equals one of them, so the
/// levels give every split of the corners by a plane of that field. Expected: each value of `s`
/// gives triangles, and every triangle normal `(p1 - p0) × (p2 - p0)`, computed from `p / s` so that
/// the test itself cannot overflow, has a positive dot product with `g`, the direction of the
/// field gradient.
///
/// Regression: a winding test in physical coordinates, whose products overflow at s = 1e200 and
/// underflow at s = 1e-200, so the order is not corrected and triangles face inward.
#[test]
fn isosurface_winding_follows_the_field_on_huge_and_tiny_axes() {
    let levels: Vec<f64> = (0..14).map(|k| f64::from(k) - 6.5).collect();
    for s in [1.0, 1e200, 1e-200] {
        let axis = [0.0, s];
        let mut triangles = 0;
        for signs in 0..8 {
            let g: [f64; 3] = std::array::from_fn(|k| {
                let weight = f64::from(1 << k);
                if signs & (1 << k) == 0 {
                    weight
                } else {
                    -weight
                }
            });
            let values = ndarray::Array3::from_shape_fn((2, 2, 2), |(z, y, x)| {
                g[0] * x as f64 + g[1] * y as f64 + g[2] * z as f64
            });
            let surface = isosurfaces_3d(
                &axis,
                &axis,
                &axis,
                values.view(),
                &levels,
                &FieldLimits::default(),
            )
            .unwrap();
            for triangle in &surface.triangles {
                let p = triangle.points.map(|point| point.map(|value| value / s));
                let u: [f64; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
                let v: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
                let normal = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let side: f64 = (0..3).map(|i| normal[i] * g[i]).sum();
                assert!(side > 0.0, "s = {s}, g = {g:?}, level {}", triangle.level);
            }
            triangles += surface.triangles.len();
        }
        assert!(triangles > 0, "s = {s}");
    }
}

/// Marching tetrahedra wind every triangle away from the corner below the level, also when every
/// crossing lies a rounding step from that corner.
///
/// Fixture: one voxel with the axes `[-1e200, 0]` on all three coordinates, level 0, the value
/// -1e-200 at the corner `[1, 1, 1]` (physical `(0, 0, 0)`), and 1 at the other corners. Every
/// crossing lies at the fraction 1e-200 of its edge from that corner, so in voxel offsets every
/// crossing rounds onto the corner, while the physical crossings stay distinct (coordinates 0 and
/// -1). Expected: triangles exist, and each normal `(p1 - p0) × (p2 - p0)` has a positive dot
/// product with `p0 - c`, where `c = (0, 0, 0)` is the corner below the level.
///
/// Regression: a winding test from interpolated voxel coordinates, whose normal is zero here, so
/// all six triangles faced inward.
#[test]
fn isosurface_winding_holds_when_crossings_round_onto_a_corner() {
    let axis = [-1e200, 0.0];
    let mut values = ndarray::Array3::from_elem((2, 2, 2), 1.0);
    values[[1, 1, 1]] = -1e-200;
    let surface = isosurfaces_3d(
        &axis,
        &axis,
        &axis,
        values.view(),
        &[0.0],
        &FieldLimits::default(),
    )
    .unwrap();
    assert!(!surface.triangles.is_empty());
    for triangle in &surface.triangles {
        let p = triangle.points;
        let u: [f64; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
        let v: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
        let normal = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let away: f64 = (0..3).map(|i| normal[i] * p[0][i]).sum();
        assert!(away > 0.0, "{p:?}");
    }
}
