//! Compare the facet-normal and the linear-programming membership tests of a convex hull.
//! From `designoptrs`: `cargo run -p designopt-examples --bin convex_hull_membership`.
//! A plain run saves `Console Output.txt` and `convex_hull_membership.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson has no options of its own.
//!
//! Problem: decide whether four query points lie in the convex hull of five points, a 2-by-1 rectangle plus
//! one interior point. The lesson classifies the same queries with two methods and compares the labels.
//! Then it tries both methods on three points of one line segment. The rectangle has area 2. The first two
//! queries lie inside it and the last two outside it. The three segment points span one direction only
//! (their affine rank is 1).
//!
//! The run prints the hull area, one table row per query with the label and the score of each method, the facet
//! scores with all digits, whether the methods agree, the rank error of the segment hull, and the segment labels of
//! the linear-programming method. The figure shows the hull edges and the queries that the facet method classifies.
//!
//! Theory. A point is in the convex hull when nonnegative weights that sum to one reproduce its coordinates.
//! Such a weighted sum is a convex combination. The facet method computes the hull boundary faces (facets)
//! and their inward unit normals once. A query is inside when it lies on the inner side of every facet plane,
//! so each further query costs only dot products. The method needs a hull that spans every coordinate
//! direction (a full-dimensional hull). The linear-programming (LP) method solves one feasibility linear
//! program per query for the convex-combination weights. It builds no facets, so it also classifies queries
//! against a lower-dimensional point set, such as a segment in the plane, but each query costs one solver
//! call. Both methods agree on full-dimensional hulls, up to their boundary tolerances.
//!
//! The automatic facet tolerance moves each facet plane outward by a few units in the last place, so the facet
//! scores are close to, but not exactly, `[-0.5, -0.1, 0.5, 0.1]`. Their last digits can differ between platforms;
//! the labels are the contract.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::format_general;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{BAD_COLOR, FigureColumn, FigureShape, GOOD_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, diagnostic_svg,
};
use designopt_regions::{
    FacePointPreference, FacetMembershipOptions, GeometryStatus, GeometryWorkPolicy,
    InwardHullFacets, LinearProgrammingMembershipOptions, RegionError, compute_convex_hull,
    find_convex_hull_facet_normal_inside, is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
};
use ndarray::{Array2, ArrayView2, array};

/// Return the printed name of a membership label: `"inside"` for true and `"outside"` for false.
fn label(inside: bool) -> &'static str {
    if inside { "inside" } else { "outside" }
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Compare the facet-normal and the linear-programming membership tests of a convex hull.";

/// Classify fixed queries with both hull membership methods, print the comparison, and save the figure.
///
/// Reference result: the hull area is 2; the facet and LP labels are both `[true, true, false, false]`; the LP
/// scores are `[-1, -1, 1, 1]`; the segment hull is a `Degenerate` geometry error with affine rank 1; and the
/// segment LP labels are `[true, false]`. The run returns an error when any of these checks fails.
/// Limits: the facet scores depend on the automatic tolerance in their last digits; the LP labels near a
/// boundary depend on the solver tolerance.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    // The corners of the rectangle [0, 2] x [0, 1] and its center.
    let points = array![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [1.0, 0.5]];
    // Two queries inside the rectangle, then two outside it.
    let query_points = array![[1.0, 0.5], [1.9, 0.9], [2.5, 0.5], [-0.1, 0.2]];
    // Three points of one segment in the plane, and one query on it and one beside it.
    let segment_points = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let segment_query_points = array![[1.5, 1.5], [1.0, 0.0]];
    let policy = GeometryWorkPolicy::default();

    // Facet method: facets and inward normals once, then one dot product per facet.
    let InwardHullFacets {
        facet_points,
        inward_normals,
        facet_indices,
        measure: area,
        ..
    } = find_convex_hull_facet_normal_inside(points.view(), FacePointPreference::Center, &policy)?;
    say!(
        out,
        "Hull area: {} (the 2-by-1 rectangle)",
        format_general(area, 6)
    );
    // No facet offset: the lesson shows the automatic tolerance alone.
    let facet = is_in_convex_hull_with_facet_normal(
        facet_points.view(),
        inward_normals.view(),
        query_points.view(),
        &FacetMembershipOptions::default(),
    )?;
    // LP method: one feasibility program per query for the convex-combination weights.
    let linear_programming = is_in_convex_hull_linear_programming(
        points.view(),
        query_points.view(),
        &LinearProgrammingMembershipOptions::default(),
        &policy,
    )?;
    say!(
        out,
        "query            facet label  facet score  LP label  LP score"
    );
    for (index, query) in query_points.rows().into_iter().enumerate() {
        say!(
            out,
            "[{:5.2}, {:5.2}]   {:>11}  {:11.3e}  {:>8}  {:>8}",
            query[0],
            query[1],
            label(facet.is_inside[index]),
            facet.score[index],
            label(linear_programming.is_inside[index]),
            format_general(linear_programming.score[index], 6)
        );
    }
    // The automatic tolerance moves each facet plane outward by a few units in the last place,
    // so the scores differ from the plain signed distances in the last digits.
    say!(
        out,
        "Facet scores with all digits (the automatic tolerance shifts them slightly): {:?}",
        facet.score.to_vec()
    );
    let agree = facet.is_inside == linear_programming.is_inside;
    say!(out, "Both methods agree on every query: {agree}");

    // The segment spans one direction, so its hull has no area and no facet normals.
    let segment_rank_error = match compute_convex_hull(segment_points.view(), &policy) {
        Err(
            error @ RegionError::GeometryUnavailable {
                status: GeometryStatus::Degenerate,
                ..
            },
        ) => error.to_string(),
        Err(error) => {
            return Err(format!(
                "the segment hull must fail with a Degenerate geometry error, not: {error}"
            )
            .into());
        }
        Ok(_) => return Err("the segment hull must fail its rank test, but it succeeded".into()),
    };
    say!(out, "Segment hull: {segment_rank_error}");
    let segment = is_in_convex_hull_linear_programming(
        segment_points.view(),
        segment_query_points.view(),
        &LinearProgrammingMembershipOptions::default(),
        &policy,
    )?;
    let segment_labels: Vec<String> = segment_query_points
        .rows()
        .into_iter()
        .zip(&segment.is_inside)
        .map(|(query, inside)| {
            format!(
                "[{}, {}] {}",
                format_general(query[0], 6),
                format_general(query[1], 6),
                label(*inside)
            )
        })
        .collect();
    say!(out, "Segment LP labels: {}", segment_labels.join(", "));
    say!(
        out,
        "The facet method needs a full-dimensional hull; the LP method does not, at the cost of one linear program per query."
    );

    // Self-check of the known analytic answers.
    let expected = [true, true, false, false];
    // A NaN area fails this test, so it cannot pass the check.
    let area_is_two = (area - 2.0).abs() <= 1e-12;
    if !area_is_two
        || facet.is_inside.to_vec() != expected
        || linear_programming.is_inside.to_vec() != expected
        || segment.is_inside.to_vec() != [true, false]
    {
        return Err(
            "hull membership disagrees with the known labels: area 2, labels [true, true, false, false], segment labels [true, false]"
                .into(),
        );
    }

    if out.folder().is_some() {
        let plot = membership_svg(
            points.view(),
            &facet_indices,
            query_points.view(),
            &facet.is_inside.to_vec(),
        )?;
        out.write_svg("convex_hull_membership.svg", &plot)?;
    }
    out.finish()?;
    Ok(())
}

/// Draw the hull edges and the queries classified by the facet method.
///
/// Inputs: the hull `points` (one point per row), the zero-based `facet_indices` (one edge per row, two point
/// rows each), the `query_points`, and the facet labels `inside` (one per query).
/// Output: the SVG figure. The inside queries come first (green circles) and the outside queries second (red
/// squares), so the marker rule of `diagnostic_svg` gives the two classes different shapes. The hull edges form
/// one line series with a NaN record between edges; each NaN record counts as skipped.
/// Errors: the input errors of `diagnostic_svg`.
fn membership_svg(
    points: ArrayView2<'_, f64>,
    facet_indices: &Array2<usize>,
    query_points: ArrayView2<'_, f64>,
    inside: &[bool],
) -> designopt_core::Result<designopt_plotting::SvgPlot> {
    let queries = |wanted: bool| -> Vec<[f64; 2]> {
        query_points
            .rows()
            .into_iter()
            .zip(inside)
            .filter(|(_, label)| **label == wanted)
            .map(|(row, _)| [row[0], row[1]])
            .collect()
    };
    let mut edges = Vec::new();
    for facet in facet_indices.rows() {
        if !edges.is_empty() {
            edges.push([f64::NAN, f64::NAN]);
        }
        for &row in facet {
            edges.push([points[[row, 0]], points[[row, 1]]]);
        }
    }
    let series = [
        Series2d {
            label: "inside (facet method)".into(),
            points: queries(true),
            color: GOOD_COLOR,
            style: SeriesStyle::Scatter,
            dashed: false,
        },
        Series2d {
            label: "outside (facet method)".into(),
            points: queries(false),
            color: BAD_COLOR,
            style: SeriesStyle::Scatter,
            dashed: false,
        },
        Series2d {
            label: "convex hull".into(),
            points: edges,
            color: item_color(0),
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        },
    ];
    diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: "Facet-normal membership of four queries".into(),
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "x1".into(),
            y_label: "x2".into(),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        },
    )
}
