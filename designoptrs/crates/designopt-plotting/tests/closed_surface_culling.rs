//! Closed surfaces of 3D candidate slices: outward winding, the closed mark, and back-face culling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignBox, Result};
use designopt_plotting::*;
use ndarray::{ArrayView2, array};

/// Return the 3D slice of the ball `|x| <= 0.8` centered at a corner of `[0, 1]^3`, at step 0.1.
fn ball_slice(upper_z: f64) -> CandidateSliceData {
    // The ball meets three envelope faces, so the surface has flat caps there.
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

/// A 3D candidate slice surface is closed and winds outward; a planar slice is not marked closed.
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
    // The surface interpolates grid scores, so its volume is only within 10 % of the octant.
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

/// A translucent closed region skips its back faces in the SVG but still counts them as drawn.
#[test]
fn closed_region_scene_skips_and_counts_back_faces() {
    let slice = ball_slice(1.0);
    let faces = slice.faces.len();
    let scene = candidate_slice_scene(&slice, 0.25).unwrap();
    assert!(scene.triangles.iter().all(|t| t.closed_surface));
    let plot = scene3d_svg(
        &scene,
        &Camera3d::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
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
    let plot = scene3d_svg(
        &open,
        &Camera3d::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!(plot.hidden_back_faces, 0);
    assert_eq!((plot.plotted, plot.skipped), (faces + 12, 0));
    assert_eq!(plot.svg.matches("<path color=\"").count(), faces);
    assert!(plot.svg.contains(&format!(
        "shown: 12 segments, {faces} surface triangles; omitted as nonfinite: 0"
    )));
}

/// A region that the physical map collapses into a plane is not marked closed and draws all faces.
#[test]
fn collapsed_region_is_unmarked_and_draws_every_face() {
    // Only the layer z = 10 s is accepted, and its two sides round to one plane: an open sheet.
    // The scales 2^-600 and 2^600 make physical cross products underflow and overflow.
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
        let plot = scene3d_svg(
            &scene,
            &camera,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap();
        assert_eq!(plot.hidden_back_faces, 0, "s = {s:e}");
        assert_eq!(
            plot.svg.matches("<path color=\"").count(),
            faces,
            "s = {s:e}"
        );
    }
}

/// Marching tetrahedra wind every triangle toward higher field values, also on huge and tiny axes.
#[test]
fn isosurface_winding_follows_the_field_on_huge_and_tiny_axes() {
    // The corner values are distinct integers and the levels are not, so the levels give every
    // planar split of the corners. The normal uses `p / s`, so the test itself cannot overflow.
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

/// Marching tetrahedra wind triangles away from the low corner when all crossings round onto it.
#[test]
fn isosurface_winding_holds_when_crossings_round_onto_a_corner() {
    let axis = [-1e200, 0.0];
    let mut values = ndarray::Array3::from_elem((2, 2, 2), 1.0);
    // Each crossing lies 1e-200 of its edge from this corner: in voxel offsets it rounds onto the
    // corner, while the physical crossings stay distinct.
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
        // The low corner is the origin, so `p0 - c` is `p0`.
        let away: f64 = (0..3).map(|i| normal[i] * p[0][i]).sum();
        assert!(away > 0.0, "{p:?}");
    }
}
