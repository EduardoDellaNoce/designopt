//! Protect candidate plotting admission, label decisions, interpolation, and degenerate envelopes.
//!
//! These fixtures inspect detached geometry. They create no figures and require no graphical backend.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_plotting::{CandidatePlotOptions, candidate_slice};
use ndarray::{ArrayView2, array};

/// Count default grids without allocating them, and reject invalid fractional steps.
#[test]
fn grid_admission_counts_queried_nodes_before_classification() {
    assert_eq!(
        CandidatePlotOptions::default().plan(2).unwrap().node_count,
        1_002_001
    );
    assert_eq!(
        CandidatePlotOptions::default().plan(3).unwrap().node_count,
        1_030_301
    );
    for step in [0.0, -0.1, 2.0, f64::NAN, f64::INFINITY] {
        assert!(
            CandidatePlotOptions {
                step_size: Some(step),
                ..Default::default()
            }
            .plan(1)
            .is_err()
        );
    }
    for dimensions in 1usize..=3 {
        let nodes = 3usize.pow(dimensions as u32);
        let options = CandidatePlotOptions {
            step_size: Some(0.5),
            maximum_grid_points: Some(nodes - 1),
            ..Default::default()
        };
        assert!(options.plan(dimensions).is_err());
        assert_eq!(
            CandidatePlotOptions {
                maximum_grid_points: Some(nodes),
                ..options
            }
            .plan(dimensions)
            .unwrap()
            .node_count,
            nodes
        );
    }
}

/// Equal fractional segments and explicit query batches preserve the affine interval crossings.
#[test]
fn interval_crossings_and_membership_batches_preserve_raw_scores() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut batches = Vec::new();
    let mut query = |samples: ArrayView2<'_, f64>| {
        batches.push(samples.column(0).to_vec());
        let scores: Vec<_> = samples
            .column(0)
            .iter()
            .map(|x| (x - 0.45).abs() - 0.25)
            .collect();
        Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
    };
    let data = candidate_slice(
        &bounds,
        &bounds,
        &[0],
        &[f64::NAN],
        &mut query,
        &CandidatePlotOptions {
            step_size: Some(0.3),
            membership_batch_size: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(batches, vec![vec![0.0, 0.25], vec![0.5, 0.75], vec![1.0]]);
    assert_eq!(data.query_count, 5);
    assert_eq!(data.classification_batches, 3);
    assert_eq!(data.intervals.len(), 1);
    assert!((data.intervals[0][0] - 0.2).abs() < 1e-12);
    assert!((data.intervals[0][1] - 0.7).abs() < 1e-12);
}

/// Authoritative all-inside labels draw a complete square even when every interpolation score is NaN.
/// The interior fill uses two triangles per grid row, not two per cell.
/// This regression protects the filled area and the size bound of 2D slice geometry and its SVG.
#[test]
fn unknown_scores_keep_the_entire_inside_envelope() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut query = |samples: ArrayView2<'_, f64>| {
        Ok((vec![true; samples.nrows()], vec![f64::NAN; samples.nrows()]))
    };
    let data = candidate_slice(
        &bounds,
        &bounds,
        &[0, 1],
        &[f64::NAN; 2],
        &mut query,
        &CandidatePlotOptions {
            step_size: Some(0.5),
            membership_batch_size: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(data.query_count, 9);
    assert_eq!(data.classification_batches, 1);
    let area: f64 = data
        .filled_triangles
        .iter()
        .map(|[a, b, c]| {
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() / 2.0
        })
        .sum();
    assert!((area - 1.0).abs() < 1e-12);
    // Three nodes per axis give two rows of interior cells.
    assert_eq!(data.filled_triangles.len(), 4);
}

/// Affine scores place the closed plane exactly; a collapsed envelope produces one sheet or no drawable surface.
#[test]
fn closed_affine_surfaces_preserve_plane_position_and_fixed_intervals() {
    let bounds = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    let options = CandidatePlotOptions {
        step_size: Some(0.25),
        ..Default::default()
    };
    let mut plane = |samples: ArrayView2<'_, f64>| {
        let scores: Vec<_> = samples.column(0).iter().map(|x| x - 0.2).collect();
        Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
    };
    let data = candidate_slice(
        &bounds,
        &bounds,
        &[0, 1, 2],
        &[f64::NAN; 3],
        &mut plane,
        &options,
    )
    .unwrap();
    assert!(!data.faces.is_empty());
    assert!(
        data.vertices
            .iter()
            .all(|point| point[0] >= 0.0 && point[0] <= 0.2 + 1e-12)
    );
    assert!(
        data.vertices
            .iter()
            .any(|point| (point[0] - 0.2).abs() < 1e-12)
    );
    let mut inside = |samples: ArrayView2<'_, f64>| {
        Ok((vec![true; samples.nrows()], vec![f64::NAN; samples.nrows()]))
    };
    let sheet = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 0.0]).unwrap();
    let data = candidate_slice(
        &bounds,
        &sheet,
        &[0, 1, 2],
        &[f64::NAN; 3],
        &mut inside,
        &options,
    )
    .unwrap();
    assert!(!data.faces.is_empty());
    assert!(data.vertices.iter().all(|point| point[2] == 0.0));
    let line = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 0.0, 0.0]).unwrap();
    let data = candidate_slice(
        &bounds,
        &line,
        &[0, 1, 2],
        &[f64::NAN; 3],
        &mut inside,
        &options,
    )
    .unwrap();
    assert!(data.faces.is_empty());
}

/// Tiny affine scores with exact zero nodes follow the documented zero replacement instead of an unconditional affine-exact claim.
/// The 2D fill and the 3D surface both give the accepted zero node at `x1 = 0.5` the interior score `-spacing(1)`.
///
/// Regression: the 2D candidate fill taking the exact-zero rule of the learning-progress maps, which ends the
/// fill at the zero node instead of one step later.
#[test]
fn accepted_zero_replacement_keeps_the_one_step_accuracy_limit_explicit() {
    let mut query = |samples: ArrayView2<'_, f64>| {
        let scores: Vec<_> = samples
            .column(0)
            .iter()
            .map(|x| 1e-20 * (x - 0.5))
            .collect();
        Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
    };
    let options = CandidatePlotOptions {
        step_size: Some(0.5),
        ..Default::default()
    };
    let expected = 0.5 + 0.5 * f64::EPSILON / (f64::EPSILON + 5e-21);
    let bounds = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    let data = candidate_slice(
        &bounds,
        &bounds,
        &[0, 1, 2],
        &[f64::NAN; 3],
        &mut query,
        &options,
    )
    .unwrap();
    let maximum = data
        .vertices
        .iter()
        .map(|point| point[0])
        .fold(0.0f64, f64::max);
    assert!((maximum - expected).abs() < 1e-12);
    assert!(maximum <= 1.0 && maximum > 0.5);
    let square = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let data = candidate_slice(
        &square,
        &square,
        &[0, 1],
        &[f64::NAN; 2],
        &mut query,
        &options,
    )
    .unwrap();
    let maximum = data
        .filled_triangles
        .iter()
        .flatten()
        .map(|point| point[0])
        .fold(0.0f64, f64::max);
    assert!((maximum - expected).abs() < 1e-12, "{maximum}");
}

/// Coarse-to-fine classification is an option. For a convex region larger than a coarse cell,
/// it gives the same geometry as the full grid in 2D and 3D with far fewer queries. An island
/// smaller than a coarse cell changes no coarse label, so the option misses it while the default
/// full grid finds it. This protects the default thoroughness and the stated tradeoff of the option.
#[test]
fn coarse_to_fine_option_saves_queries_but_can_miss_a_small_island() {
    let disk = |samples: ArrayView2<'_, f64>| {
        let scores: Vec<f64> = samples
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|x| (x - 0.5) * (x - 0.5)).sum::<f64>() - 0.09)
            .collect();
        Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
    };
    for (dimension, step, stride) in [(2usize, 0.002, 8usize), (3, 0.02, 4)] {
        let bounds = DesignBox::new(
            ndarray::Array1::zeros(dimension),
            ndarray::Array1::ones(dimension),
        )
        .unwrap();
        let axes: Vec<usize> = (0..dimension).collect();
        let fixed = vec![0.0; dimension];
        let full_options = CandidatePlotOptions {
            step_size: Some(step),
            ..Default::default()
        };
        let coarse_options = CandidatePlotOptions {
            coarse_grid_stride: Some(stride),
            ..full_options.clone()
        };
        let mut query = disk;
        let full =
            candidate_slice(&bounds, &bounds, &axes, &fixed, &mut query, &full_options).unwrap();
        let coarse =
            candidate_slice(&bounds, &bounds, &axes, &fixed, &mut query, &coarse_options).unwrap();
        assert_eq!(
            full.query_count,
            full_options.plan(dimension).unwrap().node_count
        );
        assert!(2 * coarse.query_count < full.query_count);
        assert_eq!(coarse.filled_triangles, full.filled_triangles);
        assert_eq!(coarse.vertices, full.vertices);
        assert_eq!(coarse.faces, full.faces);
    }
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut island = |samples: ArrayView2<'_, f64>| {
        let scores: Vec<f64> = samples
            .rows()
            .into_iter()
            .map(|row| (row[0] - 0.53).abs().max((row[1] - 0.53).abs()) - 0.004)
            .collect();
        Ok((scores.iter().map(|&score| score <= 0.0).collect(), scores))
    };
    let full_options = CandidatePlotOptions {
        step_size: Some(0.01),
        ..Default::default()
    };
    let full = candidate_slice(
        &bounds,
        &bounds,
        &[0, 1],
        &[0.0, 0.0],
        &mut island,
        &full_options,
    )
    .unwrap();
    let coarse = candidate_slice(
        &bounds,
        &bounds,
        &[0, 1],
        &[0.0, 0.0],
        &mut island,
        &CandidatePlotOptions {
            coarse_grid_stride: Some(8),
            ..full_options
        },
    )
    .unwrap();
    assert!(!full.filled_triangles.is_empty());
    assert!(coarse.filled_triangles.is_empty());
}
