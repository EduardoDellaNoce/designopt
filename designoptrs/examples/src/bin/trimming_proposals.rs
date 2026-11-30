//! Show how a trimming proposal places a planar cut or a corner cut around one rejected sample.
//! From `designoptrs`: `cargo run -p designopt-examples --bin trimming_proposals`.
//!
//! Problem. A candidate region must lose one rejected sample, the target. A trimming proposal is a candidate cut
//! that tries to remove the target. Each proposal reports its removal mask (the rows that the cut removes) and its
//! defining geometry. The proposal functions `designopt_regions::planar_trimming_candidates` and
//! `designopt_regions::corner_removal_candidates` build these proposals. They classify points only: they evaluate
//! no requirement.
//!
//! Fixture. The design domain is the unit box `[0, 1]^d` with `d = 2` or `d = 3`. Five fixed rows come first.
//! Row 0 is the target. Rows 1 to 4 are preferred keep evidence: rows that the cut should keep if it can. One
//! hundred padding rows follow, a Latin hypercube sample of the unit box from a `ChaCha8Rng` with seed 4. Padding
//! rows have no label. They reveal the geometry of each cut. Every lesson sets `consider_only_keep_in_slack: true`,
//! so a padding row is never keep evidence that stops a cut. A planar cut (its normal, normalization, and anchor)
//! therefore depends on the fixed rows only. A corner cut can still depend on the padding rows, because the sample
//! bounds, which include them, cap its shift (see the slack rule).
//!
//! The two cut rules:
//!
//! - A planar cut keeps the points `x` with `(x - anchor) . direction >= 0`, where
//!   `direction = inward_normal / normalization`. The inward normal points to the retained side. `normalization` is
//!   the span of each coordinate over the preferred keep rows (a zero span uses one). Points on the plane stay inside.
//! - A corner cut removes a point only when every coordinate comparison holds: a true direction entry removes
//!   coordinates strictly above the anchor, a false entry strictly below it. This intersection is an open orthant (a
//!   corner region that extends from the anchor in one direction on every axis). Points on an anchor face stay inside.
//!
//! The slack rule. Each anchor starts at the target and moves toward the retained side by `1 - trimming_slack` times
//! the allowed gap. For a planar cut, the gap is the distance along the normal, in normalized coordinates, to the
//! nearest eligible keep row. With slack 0.5 the anchor moves halfway: a horizontal unit normal, a target at
//! `x = 0.3`, and a nearest keep row at `x = 0.5` give the anchor `x = 0.4`. For a corner cut, the gap on each face is
//! the distance to the nearest allowed keep evidence whose limiting face is that coordinate, capped by the sample
//! bounds. The sample bounds include the padding rows, so the padding can cap a corner shift: with slack below 1, a
//! capped anchor coordinate depends on the padding draw. Slack 1 leaves the anchor at the target. A corner anchor on
//! the target leaves the target on the corner boundary, so the strict comparisons retain it. Preferred keep evidence
//! guides where a cut sits, but it does not guarantee survival: a planar proposal can remove several preferred keep
//! rows.
//!
//! The three lessons (`kind`):
//!
//! - `"planar"`: planar trimming in two coordinates, `normalize_variables: true`, `trimming_slack: 0.5`; five
//!   proposals, one for each keep row and one for their centroid.
//! - `"corner-2d"`: corner removal in two coordinates, `normalize_variables: false`, `trimming_slack: 1.0`; four
//!   proposals, one for each corner orientation.
//! - `"corner-3d"`: corner removal in three coordinates, `normalize_variables: false`, `trimming_slack: 0.5`; eight
//!   proposals. The proposals come in the DesignOptPy order: proposal `k` sets the direction of coordinate `j` to bit
//!   `d - 1 - j` of `k`, so the last coordinate changes fastest.
//!
//! A plain run prints one block for each lesson: the settings, then one line for each proposal with its geometry and
//! the rows that it removes. It saves `Console Output.txt` and three figures, `planar_proposals.svg`,
//! `corner_proposals_2d.svg`, and `corner_proposals_3d.svg`, with one panel for each proposal, in a new run folder
//! `RESULTS/trimming_proposals/YYYY-MM-DD_HH-MM-SS` below the current folder. Then it opens the figure index.
//! Options: `--no-cut-geometry` draws the classified rows without the cut geometry; `--no-show` saves without opening
//! the index; `--no-save` writes no file; `--output DIRECTORY` replaces `RESULTS`; `--help` lists the options.
//!
//! Interactive path. Change the slack or the normalization switch of a lesson in `default_settings` and run again.
//! Slack 0 moves the anchors to the keep evidence; slack 1 leaves them on the target. Compare the printed removal
//! counts, and compare the panels with and without `--no-cut-geometry`.
//!
//! Figures. Each panel shows the rows that the proposal retains (blue dots) and removes (red crosses), the preferred
//! keep rows (green), the target (purple), and the anchor (grey plus). With the cut geometry, a planar panel also
//! shows the cut line inside the domain and a dashed segment of length 0.12 from the anchor to the retained side, and
//! a corner panel shows the removed corner interior (red fill). The DesignOptPy figures use the same colors and
//! labels. The glyphs differ in two-coordinate panels: the marker set has no star, so the preferred keep rows are
//! filled diamonds, and it has no open glyph, so the target is a filled disc drawn below the rows, so that the dot or
//! cross of the target row stays visible on top of it. The inside direction is a dashed segment without an arrowhead.
//! Each panel has its own legend. In the three-coordinate panels, the removed rows are red crosses, and the other
//! categories are filled circles that differ by color only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DesignBox, DesignOptError, LatinHypercubeOptions, Result, sample_latin_hypercube_with_options,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{BAD_COLOR, BLUE, GOOD_COLOR, MarkerShape, NEUTRAL_COLOR, PURPLE};
use designopt_plotting::{
    BoxSceneStyle, Camera3d, LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions,
    PlotOptions, Point3d, Scene3d, SceneLegendEntry, SceneSymbol, SvgPlot, box_scene, overlay_svg,
    scene3d_svg, svg_grid,
};
use designopt_regions::{
    CornerCut, CornerTrimmingOptions, PlanarCut, PlanarTrimmingOptions, RegionCut, RegionError,
    corner_removal_candidates, planar_trimming_candidates,
};
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The three lessons, in run order.
const PROPOSAL_KINDS: [&str; 3] = ["planar", "corner-2d", "corner-3d"];

/// File stem of the figure of each lesson, in the order of [`PROPOSAL_KINDS`].
const FIGURE_STEMS: [&str; 3] = [
    "planar_proposals",
    "corner_proposals_2d",
    "corner_proposals_3d",
];

/// The five fixed rows of the two-coordinate lessons. Row 0 is the target.
const FIXED_ROWS_2D: [[f64; 2]; 5] = [
    [0.31, 0.61],
    [0.47, 0.35],
    [0.18, 0.75],
    [0.66, 0.33],
    [0.62, 0.64],
];

/// The five fixed rows of the three-coordinate lesson. Row 0 is the target.
const FIXED_ROWS_3D: [[f64; 3]; 5] = [
    [0.31, 0.61, 0.51],
    [0.47, 0.35, 0.45],
    [0.18, 0.75, 0.65],
    [0.66, 0.33, 0.33],
    [0.62, 0.64, 0.64],
];

/// Number of unlabeled Latin hypercube padding rows after the fixed rows.
const PADDING_ROWS: usize = 100;

/// Zero-based row of the target, the rejected sample that each proposal tries to remove.
const TARGET_ROW: usize = 0;

/// Seed of the padding stream. Each lesson starts a new generator with this seed, so all three draw from the same
/// initial state, as the DesignOptPy lesson copies one generator for each lesson.
const SEED: u64 = 4;

/// Length of the drawn inside-direction segment: 12 percent of the unit domain width.
const ARROW_LENGTH: f64 = 0.12;

/// The fixture and the trimming proposals of one lesson. The field names equal those of the DesignOptPy record
/// `ProposalLesson`.
struct ProposalLesson {
    /// Lesson name: `"planar"`, `"corner-2d"`, or `"corner-3d"`.
    kind: &'static str,
    /// Rows of shape `(105, d)` in `[0, 1]^d`: the five fixed rows (rows 0 to 4), then the 100 padding rows.
    samples: Array2<f64>,
    /// Zero-based row of the target, always 0.
    target: usize,
    /// Preferred keep labels of length 105: true for rows 1 to 4 only.
    is_keep: Array1<bool>,
    /// Removal masks of shape `(105, n_proposals)`. Column `i` is true for each row that `cuts[i]` removes.
    removal: Array2<bool>,
    /// One planar or corner cut for each proposal, in the order of the proposal function.
    cuts: Vec<RegionCut>,
    /// Executed slack in `[0, 1]`.
    trimming_slack: f64,
    /// Executed normalization switch.
    normalize_variables: bool,
}

/// Return the settings `(normalize_variables, trimming_slack)` of a lesson.
///
/// Input: a name of [`PROPOSAL_KINDS`]. Output: `(true, 0.5)` for `"planar"`, `(false, 1.0)` for `"corner-2d"`, and
/// `(false, 0.5)` for `"corner-3d"`, the values of the DesignOptPy lesson. The slack must lie in `[0, 1]`; the
/// proposal functions return an input error otherwise. Change these values to explore the slack rule.
fn default_settings(kind: &str) -> (bool, f64) {
    match kind {
        "planar" => (true, 0.5),
        "corner-2d" => (false, 1.0),
        _ => (false, 0.5),
    }
}

/// Convert a region error into the error type of this lesson.
///
/// Input: an error of a `designopt-regions` function. Output: `InvalidInput` for an input error, and `Numerical`
/// with the error text for every other variant (unavailable geometry, a sampling limit, a callback failure).
fn region_error(error: RegionError) -> DesignOptError {
    match error {
        RegionError::InvalidInput(message) => DesignOptError::InvalidInput(message),
        other => DesignOptError::Numerical(other.to_string()),
    }
}

/// Return the error of a dynamic cut, which no proposal of this lesson can produce.
fn dynamic_cut_error() -> DesignOptError {
    DesignOptError::Numerical(
        "a trimming proposal of the lesson returned a dynamic cut; planar and corner proposals return none".into(),
    )
}

/// Build the fixture of one lesson and return every trimming proposal for its target.
///
/// Input: a name of [`PROPOSAL_KINDS`]. The function stacks the five fixed rows of the lesson's dimension and 100
/// Latin hypercube padding rows of the unit box, drawn from a new `ChaCha8Rng` with [`SEED`]. It then calls the
/// proposal function of the lesson with target row 0, preferred keep rows 1 to 4, `consider_only_keep_in_slack: true`,
/// and the settings of [`default_settings`]: `planar_trimming_candidates` (reference designs `Keep`, the default) for
/// `"planar"`, and `corner_removal_candidates` (all orientations, the default) for the corner lessons.
///
/// Output: the lesson record. The fixture of this binary gives 5, 4, and 8 proposals.
/// Errors: the errors of the Latin hypercube sampler and of the proposal functions (an input error for a slack
/// outside `[0, 1]`), and a `Numerical` error for a dynamic cut, which these proposal functions never return.
fn proposal_lesson(kind: &'static str) -> Result<ProposalLesson> {
    let (normalize_variables, trimming_slack) = default_settings(kind);
    let fixed: Vec<&[f64]> = if kind == "corner-3d" {
        FIXED_ROWS_3D.iter().map(|row| &row[..]).collect()
    } else {
        FIXED_ROWS_2D.iter().map(|row| &row[..]).collect()
    };
    let dimension = fixed[0].len();
    let unit_box = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension))?;
    let padding = sample_latin_hypercube_with_options(
        &unit_box,
        PADDING_ROWS,
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &LatinHypercubeOptions::default(),
    )?
    .samples;
    let samples =
        Array2::from_shape_fn((fixed.len() + PADDING_ROWS, dimension), |(row, column)| {
            if row < fixed.len() {
                fixed[row][column]
            } else {
                padding[(row - fixed.len(), column)]
            }
        });
    let is_keep = Array1::from_shape_fn(samples.nrows(), |row| (1..fixed.len()).contains(&row));
    let proposals = if kind == "planar" {
        planar_trimming_candidates(
            samples.view(),
            TARGET_ROW,
            is_keep.view(),
            &PlanarTrimmingOptions {
                trimming_slack,
                consider_only_keep_in_slack: true,
                normalize_variables,
                ..Default::default()
            },
        )
    } else {
        corner_removal_candidates(
            samples.view(),
            TARGET_ROW,
            is_keep.view(),
            &CornerTrimmingOptions {
                trimming_slack,
                consider_only_keep_in_slack: true,
                normalize_variables,
                ..Default::default()
            },
        )
    }
    .map_err(region_error)?;
    if proposals
        .iter()
        .any(|proposal| matches!(proposal.cut, RegionCut::Dynamic(_)))
    {
        return Err(dynamic_cut_error());
    }
    let removal = Array2::from_shape_fn((samples.nrows(), proposals.len()), |(row, column)| {
        proposals[column].removal[row]
    });
    Ok(ProposalLesson {
        kind,
        samples,
        target: TARGET_ROW,
        is_keep,
        removal,
        cuts: proposals.into_iter().map(|proposal| proposal.cut).collect(),
        trimming_slack,
        normalize_variables,
    })
}

/// Return a vector as plain text with three decimals, for example `[0.474, -0.880]`.
fn vector_text(values: ArrayView1<'_, f64>) -> String {
    let items: Vec<String> = values.iter().map(|value| format!("{value:.3}")).collect();
    format!("[{}]", items.join(", "))
}

/// Return the per-coordinate orientation of a corner, for example `x1 above, x2 below`.
///
/// Input: the corner direction; true removes above the anchor, false below it. Output: one `x<j> above` or
/// `x<j> below` item for each coordinate, in order, with one-based variable numbers.
fn corner_text(direction: &Array1<bool>) -> String {
    let items: Vec<String> = direction
        .iter()
        .enumerate()
        .map(|(index, &above)| format!("x{} {}", index + 1, if above { "above" } else { "below" }))
        .collect();
    items.join(", ")
}

/// Print the settings of one lesson and one line for each of its proposals.
///
/// Inputs: the run output and the lesson. Output: the lines of the DesignOptPy lesson, with the same wording and
/// number formats: coordinates with three decimals, the switch as `True` or `False`, and the slack as `0.5` or
/// `1.0`. A removal count counts every removed row: the target, the removed preferred keep rows, and the removed
/// padding rows. Errors: a `Numerical` error for a dynamic cut.
fn print_lesson(out: &RunOutput, lesson: &ProposalLesson) -> Result<()> {
    let keep_rows = lesson.is_keep.iter().filter(|&&keep| keep).count();
    let fixed_rows = keep_rows + 1;
    let title = if lesson.kind == "planar" {
        "Planar proposals".to_owned()
    } else {
        format!("Corner proposals in {} coordinates", lesson.samples.ncols())
    };
    // The DesignOptPy lesson prints the Python Boolean and float texts, for example `True` and `1.0`.
    let normalize = if lesson.normalize_variables {
        "True"
    } else {
        "False"
    };
    say!(
        out,
        "{title} (normalize_variables={normalize}, trimming_slack={:?}): target row {} at {}, {keep_rows} \
         preferred keep rows, {} padding rows, {} proposals",
        lesson.trimming_slack,
        lesson.target,
        vector_text(lesson.samples.row(lesson.target)),
        lesson.samples.nrows() - fixed_rows,
        lesson.cuts.len()
    );
    for (index, cut) in lesson.cuts.iter().enumerate() {
        let removed = lesson.removal.column(index);
        let removed_keep = removed
            .iter()
            .zip(&lesson.is_keep)
            .filter(|&(&row, &keep)| row && keep)
            .count();
        let counts = format!(
            "removes {} rows: target {}, preferred keep rows {removed_keep}, padding rows {}",
            removed.iter().filter(|&&row| row).count(),
            if removed[lesson.target] { "yes" } else { "no" },
            removed.iter().skip(fixed_rows).filter(|&&row| row).count()
        );
        match cut {
            RegionCut::Planar(cut) => say!(
                out,
                "  plane {}: inward normal {}, anchor {}; {counts}",
                index + 1,
                vector_text(cut.inward_normal().view()),
                vector_text(cut.anchor().view())
            ),
            RegionCut::Corner(cut) => say!(
                out,
                "  corner {} ({}): anchor {}; {counts}",
                index + 1,
                corner_text(cut.direction()),
                vector_text(cut.anchor().view())
            ),
            RegionCut::Dynamic(_) => return Err(dynamic_cut_error()),
        }
    }
    Ok(())
}

/// Check the invariants of one lesson and return a `Numerical` error that names the first failed one.
///
/// The checks: the planar lesson has 5 proposals and the corner lessons have `2^d` (4 and 8); every removal mask
/// equals the membership of its own cut at every row (a planar row is removed when `PlanarCut::deficit(row, None)`
/// is positive, a corner row when `CornerCut::deficit(row)` is positive); and, for a corner lesson with slack 1,
/// every anchor equals the target row and no proposal removes the target, because slack 1 gives no displacement
/// and the strict corner comparisons retain a point on the anchor.
fn check_lesson(lesson: &ProposalLesson) -> Result<()> {
    let expected = if lesson.kind == "planar" {
        5
    } else {
        1 << lesson.samples.ncols()
    };
    if lesson.cuts.len() != expected {
        return Err(DesignOptError::Numerical(format!(
            "the {} lesson has {} proposals instead of {expected}",
            lesson.kind,
            lesson.cuts.len()
        )));
    }
    let target = lesson.samples.row(lesson.target);
    for (index, cut) in lesson.cuts.iter().enumerate() {
        for (row, point) in lesson.samples.rows().into_iter().enumerate() {
            let removed = match cut {
                RegionCut::Planar(cut) => cut.deficit(point, None).map_err(region_error)? > 0.0,
                RegionCut::Corner(cut) => cut.deficit(point).map_err(region_error)? > 0.0,
                RegionCut::Dynamic(_) => return Err(dynamic_cut_error()),
            };
            if removed != lesson.removal[(row, index)] {
                return Err(DesignOptError::Numerical(format!(
                    "the removal mask of {} proposal {} differs from the membership of its cut at row {row}",
                    lesson.kind,
                    index + 1
                )));
            }
        }
        if let RegionCut::Corner(cut) = cut
            && lesson.trimming_slack == 1.0
            && (cut.anchor().view() != target || lesson.removal[(lesson.target, index)])
        {
            return Err(DesignOptError::Numerical(format!(
                "{} proposal {} with slack 1 moved its anchor off the target or removed the target",
                lesson.kind,
                index + 1
            )));
        }
    }
    Ok(())
}

/// Return the end points of the part of a two-coordinate cut line that lies inside a box, or `None` when the line
/// misses the box.
///
/// Inputs: a planar cut in two coordinates and finite ordered box bounds. Output: two points, one per array.
///
/// Theory: the line is `{x : (x - anchor) . direction = 0}`. It runs along `v = (-direction[1], direction[0])`, so
/// `x(t) = anchor + t v`. Each coordinate `j` with `v[j] != 0` stays inside its bounds for `t` between
/// `(lower[j] - anchor[j]) / v[j]` and `(upper[j] - anchor[j]) / v[j]`. A coordinate with `v[j] == 0` is constant:
/// the whole line is inside its bounds or outside them. The segment runs between the ends of the intersection of
/// these parameter intervals. This method is line clipping by parameter intervals (the Liang-Barsky method).
fn boundary_segment(cut: &PlanarCut, lower: [f64; 2], upper: [f64; 2]) -> Option<[[f64; 2]; 2]> {
    let anchor = cut.anchor();
    let direction = cut.direction();
    let along = [-direction[1], direction[0]];
    let (mut start, mut stop) = (f64::NEG_INFINITY, f64::INFINITY);
    for index in 0..2 {
        if along[index] == 0.0 {
            if !(lower[index] <= anchor[index] && anchor[index] <= upper[index]) {
                return None;
            }
            continue;
        }
        let first = (lower[index] - anchor[index]) / along[index];
        let second = (upper[index] - anchor[index]) / along[index];
        start = start.max(first.min(second));
        stop = stop.min(first.max(second));
    }
    if start > stop {
        return None;
    }
    let point = |t: f64| [anchor[0] + t * along[0], anchor[1] + t * along[1]];
    Some([point(start), point(stop)])
}

/// Return the removed corner of a corner cut clipped to the unit domain, as `(lower, upper)` bounds.
///
/// The anchor is first clipped to the domain. The lower bound is the domain lower bound with `lower[j] = anchor[j]`
/// where the direction is true; the upper bound is the domain upper bound with `upper[j] = anchor[j]` where it is
/// false. A zero-width corner (an anchor on a domain face) is valid.
fn corner_box(cut: &CornerCut) -> (Vec<f64>, Vec<f64>) {
    let anchor: Vec<f64> = cut
        .anchor()
        .iter()
        .map(|value| value.clamp(0.0, 1.0))
        .collect();
    let lower = anchor
        .iter()
        .zip(cut.direction())
        .map(|(&value, &above)| if above { value } else { 0.0 })
        .collect();
    let upper = anchor
        .iter()
        .zip(cut.direction())
        .map(|(&value, &above)| if above { 1.0 } else { value })
        .collect();
    (lower, upper)
}

/// Return the title of one panel: `Plane k: inward normal [n1, n2]` or `Corner k: x1 above, x2 below`.
fn panel_title(cut: &RegionCut, index: usize) -> Result<String> {
    match cut {
        RegionCut::Planar(cut) => Ok(format!(
            "Plane {}: inward normal {}",
            index + 1,
            vector_text(cut.inward_normal().view())
        )),
        RegionCut::Corner(cut) => Ok(format!(
            "Corner {}: {}",
            index + 1,
            corner_text(cut.direction())
        )),
        RegionCut::Dynamic(_) => Err(dynamic_cut_error()),
    }
}

/// Return the rows of `samples` whose index satisfies `keep`, as points of the first two coordinates.
fn points_2d(samples: &Array2<f64>, keep: impl Fn(usize) -> bool) -> Vec<[f64; 2]> {
    samples
        .rows()
        .into_iter()
        .enumerate()
        .filter(|&(row, _)| keep(row))
        .map(|(_, point)| [point[0], point[1]])
        .collect()
}

/// Return a marker layer. An empty category gets an empty label, so it draws nothing and has no legend entry.
fn marker_layer(
    label: &str,
    color: [u8; 3],
    shape: MarkerShape,
    size: f64,
    points: Vec<[f64; 2]>,
) -> OverlayLayer {
    OverlayLayer {
        label: if points.is_empty() {
            String::new()
        } else {
            label.to_owned()
        },
        color,
        geometry: OverlayGeometry::Markers {
            points,
            shape,
            size,
        },
    }
}

/// Draw one two-coordinate panel: the classified rows of one proposal and, on request, its cut geometry.
///
/// Inputs: the lesson, the zero-based proposal index, and whether to draw the cut geometry. Output: an overlay figure
/// on the unit square with one screen scale on both axes and its own legend. The layers, later layers on top, are:
/// the cut geometry (the planar boundary segment and the dashed inside direction, or the removed corner as a red
/// polygon), the target (a purple disc), the retained rows (blue dots), the removed rows (red crosses), the preferred
/// keep rows (green diamonds), and the anchor (a grey plus). This is the DesignOptPy z-order except for the target:
/// DesignOptPy draws it as an open circle above the preferred keep rows, and this panel draws a filled disc below the
/// rows, so that the dot or cross of the target row stays visible.
/// Errors: the errors of `overlay_svg` and a `Numerical` error for a dynamic cut.
fn panel_2d(lesson: &ProposalLesson, index: usize, show_cut_geometry: bool) -> Result<SvgPlot> {
    let cut = &lesson.cuts[index];
    let removed = lesson.removal.column(index);
    let mut layers = Vec::new();
    if show_cut_geometry {
        match cut {
            RegionCut::Planar(planar) => {
                if let Some(segment) = boundary_segment(planar, [0.0, 0.0], [1.0, 1.0]) {
                    layers.push(OverlayLayer {
                        label: "cut boundary".into(),
                        color: NEUTRAL_COLOR,
                        geometry: OverlayGeometry::Polyline {
                            points: segment.to_vec(),
                            pattern: LinePattern::Solid,
                            line_width: 1.5,
                        },
                    });
                }
                let direction = planar.direction();
                let length = direction.dot(&direction).sqrt();
                let anchor = planar.anchor();
                let tip = [
                    anchor[0] + ARROW_LENGTH * direction[0] / length,
                    anchor[1] + ARROW_LENGTH * direction[1] / length,
                ];
                layers.push(OverlayLayer {
                    label: "inside direction".into(),
                    color: NEUTRAL_COLOR,
                    geometry: OverlayGeometry::Polyline {
                        points: vec![[anchor[0], anchor[1]], tip],
                        pattern: LinePattern::Dashed,
                        line_width: 1.5,
                    },
                });
            }
            RegionCut::Corner(corner) => {
                let (lower, upper) = corner_box(corner);
                layers.push(OverlayLayer {
                    label: "removed corner interior".into(),
                    color: BAD_COLOR,
                    geometry: OverlayGeometry::Polygon {
                        vertices: vec![
                            [lower[0], lower[1]],
                            [upper[0], lower[1]],
                            [upper[0], upper[1]],
                            [lower[0], upper[1]],
                        ],
                        fill_opacity: 0.2,
                        outline: Some(LinePattern::Solid),
                        line_width: 1.5,
                    },
                });
            }
            RegionCut::Dynamic(_) => return Err(dynamic_cut_error()),
        }
    }
    let anchor = match cut {
        RegionCut::Planar(planar) => planar.anchor(),
        RegionCut::Corner(corner) => corner.anchor(),
        RegionCut::Dynamic(_) => return Err(dynamic_cut_error()),
    };
    // The target disc lies below the rows, so the dot or cross of the target row stays visible on top of it.
    layers.push(marker_layer(
        "removal target",
        PURPLE,
        MarkerShape::Circle,
        14.0,
        points_2d(&lesson.samples, |row| row == lesson.target),
    ));
    layers.push(marker_layer(
        "retained by the proposal",
        BLUE,
        MarkerShape::Dot,
        7.0,
        points_2d(&lesson.samples, |row| !removed[row]),
    ));
    layers.push(marker_layer(
        "removed by the proposal",
        BAD_COLOR,
        MarkerShape::Cross,
        7.0,
        points_2d(&lesson.samples, |row| removed[row]),
    ));
    layers.push(marker_layer(
        "preferred keep evidence",
        GOOD_COLOR,
        MarkerShape::Diamond,
        10.0,
        points_2d(&lesson.samples, |row| lesson.is_keep[row]),
    ));
    layers.push(marker_layer(
        "anchor",
        NEUTRAL_COLOR,
        MarkerShape::Plus,
        12.0,
        vec![[anchor[0], anchor[1]]],
    ));
    overlay_svg(
        &layers,
        &OverlayOptions::default(),
        &PlotOptions {
            title: panel_title(cut, index)?,
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((0.0, 1.0)),
            y_limits: Some((0.0, 1.0)),
            equal_aspect: Some(true),
            width: 420,
            height: 520,
            ..Default::default()
        },
    )
}

/// Draw one three-coordinate panel: the classified rows of one proposal and, on request, its removed corner.
///
/// Inputs: the lesson, the zero-based proposal index, and whether to draw the corner. Output: a scene of the unit cube
/// (`axis_limits` `[0, 1]` on every axis) from the default camera (azimuth 35 degrees, elevation 25 degrees), with
/// the axis names `x1`, `x2`, `x3` and a legend that names each drawn category once. The removed corner is a red box
/// with face opacity 0.06 and edge width 1.2. The scene draws red points as crosses and every other point as a filled
/// circle, so the retained rows (blue), the preferred keep rows (green), the target (purple), and the anchor (grey)
/// differ by color. Errors: the errors of `box_scene` and `scene3d_svg`, and a `Numerical` error for a dynamic cut.
fn panel_3d(lesson: &ProposalLesson, index: usize, show_cut_geometry: bool) -> Result<SvgPlot> {
    let cut = &lesson.cuts[index];
    let RegionCut::Corner(corner) = cut else {
        return Err(DesignOptError::Numerical(
            "a three-coordinate lesson panel needs a corner cut".into(),
        ));
    };
    let removed = lesson.removal.column(index);
    let mut scene = Scene3d {
        axis_limits: Some([[0.0, 1.0]; 3]),
        ..Default::default()
    };
    if show_cut_geometry {
        let (lower, upper) = corner_box(corner);
        let corner_scene = box_scene(
            &lower,
            &upper,
            None,
            &BoxSceneStyle {
                color: BAD_COLOR,
                alpha: 0.06,
                line_width: 1.2,
            },
        )?;
        scene.lines.extend(corner_scene.lines);
        scene.triangles.extend(corner_scene.triangles);
        scene.legend.push(SceneLegendEntry {
            label: "removed corner interior".into(),
            color: BAD_COLOR,
            symbol: SceneSymbol::Surface,
        });
    }
    let anchor = corner.anchor();
    let anchor_row = [anchor[0], anchor[1], anchor[2]];
    let rows = |keep: &dyn Fn(usize) -> bool| -> Vec<[f64; 3]> {
        lesson
            .samples
            .rows()
            .into_iter()
            .enumerate()
            .filter(|&(row, _)| keep(row))
            .map(|(_, point)| [point[0], point[1], point[2]])
            .collect()
    };
    // Each category: legend label, color, marker radius in pixels, and positions.
    let categories = [
        (
            "retained by the proposal",
            BLUE,
            3.0,
            rows(&|row| !removed[row]),
        ),
        (
            "removed by the proposal",
            BAD_COLOR,
            4.0,
            rows(&|row| removed[row]),
        ),
        (
            "preferred keep evidence",
            GOOD_COLOR,
            4.0,
            rows(&|row| lesson.is_keep[row]),
        ),
        (
            "removal target",
            PURPLE,
            5.0,
            rows(&|row| row == lesson.target),
        ),
        ("anchor", NEUTRAL_COLOR, 4.0, vec![anchor_row]),
    ];
    for (label, color, radius, positions) in categories {
        // An empty category draws nothing and gets no legend entry.
        if positions.is_empty() {
            continue;
        }
        scene.legend.push(SceneLegendEntry {
            label: label.into(),
            color,
            symbol: SceneSymbol::Point,
        });
        scene
            .points
            .extend(positions.into_iter().map(|position| Point3d {
                position,
                color,
                radius,
            }));
    }
    scene3d_svg(
        &scene,
        &Camera3d {
            axis_labels: ["x1".into(), "x2".into(), "x3".into()],
            ..Default::default()
        },
        &PlotOptions {
            title: panel_title(cut, index)?,
            width: 400,
            height: 560,
            ..Default::default()
        },
    )
}

/// Draw one panel for each proposal of a lesson and combine them into one figure.
///
/// Inputs: the lesson and whether to draw the cut geometry. Output: a grid of the panels of [`panel_2d`] (three
/// columns for `"planar"`, two for `"corner-2d"`) or of [`panel_3d`] (four columns for `"corner-3d"`), in proposal
/// order. Errors: the errors of the panels and of `svg_grid`.
fn draw_proposals(lesson: &ProposalLesson, show_cut_geometry: bool) -> Result<SvgPlot> {
    let three = lesson.samples.ncols() == 3;
    let panels = (0..lesson.cuts.len())
        .map(|index| {
            if three {
                panel_3d(lesson, index, show_cut_geometry)
            } else {
                panel_2d(lesson, index, show_cut_geometry)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let columns = match lesson.kind {
        "planar" => 3,
        "corner-2d" => 2,
        _ => 4,
    };
    svg_grid(&panels, columns.min(panels.len()))
}

/// Read the command line: the common options, `--no-cut-geometry`, and `--help`.
///
/// Output: the run options and the cut-geometry choice (true unless `--no-cut-geometry`), or `None` after `--help`,
/// which prints the options. Errors: an input error for an unknown option, and the errors of `RunOptions::accept`.
/// Reading creates no file.
fn arguments() -> Result<Option<(RunOptions, bool)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut show_cut_geometry = true;
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Trimming proposals: planar and corner cuts around one rejected sample\n\n\
                     --no-cut-geometry    Draw the classified rows without the cut line, direction, or corner\n\
                     --no-show            Save the run folder, but do not open the figure index\n\
                     --no-save            Write no file\n\
                     --output DIRECTORY   Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--no-cut-geometry" => show_cut_geometry = false,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((run, show_cut_geometry)))
}

/// Build the three proposal lessons, print their proposals, check them, and save one figure for each lesson.
///
/// Reference results: the planar lesson has 5 proposals, the corner lessons 4 and 8. With slack 1, every corner
/// anchor of the two-coordinate lesson lies on the target, so no corner proposal removes the target. The DesignOptPy
/// lesson prints, for example, `plane 1: inward normal [0.474, -0.880], anchor [0.338, 0.565]; removes 41 rows: ...`.
/// The planar normals and anchors, and the corner anchors of the slack-1 lesson, depend on the fixed rows only, so
/// both languages print the same values. The `designopt-regions` test `trimming_lesson_proposals.rs` compares the
/// proposals of the fixed rows, with the unit domain as the sample bounds, with DesignOptPy values. The padding rows
/// differ, because the `ChaCha8Rng` and NumPy streams differ. So the removal counts can differ, and so can a corner
/// anchor coordinate of the slack-0.5 lesson that the sample bounds cap: this binary prints corner 2 of the
/// three-coordinate lesson at `[0.390, 0.680, 0.256]`, and the DesignOptPy lesson prints `[0.390, 0.680, 0.259]`.
///
/// Limits: a proposal classifies points only. It evaluates no requirement and does not certify that the target or a
/// keep row survives. Errors: an input error for an unknown option; a `Numerical` error when a self-check of
/// `check_lesson` fails.
fn main() -> Result<()> {
    let Some((mut run, show_cut_geometry)) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records. No library call of this lesson writes one today.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut lessons = Vec::new();
    for kind in PROPOSAL_KINDS {
        // Each lesson builds its fixture and calls one proposal function for target row 0.
        let lesson = proposal_lesson(kind)?;
        print_lesson(&out, &lesson)?;
        check_lesson(&lesson)?;
        lessons.push(lesson);
    }
    if out.folder().is_some() {
        for (lesson, stem) in lessons.iter().zip(FIGURE_STEMS) {
            out.write_svg(
                &format!("{stem}.svg"),
                &draw_proposals(lesson, show_cut_geometry)?,
            )?;
        }
    }
    out.finish()
}
