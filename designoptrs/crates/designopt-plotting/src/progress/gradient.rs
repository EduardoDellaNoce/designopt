//! Gradient and search-direction progress view of a gradient-based optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ARROW_HEAD, DENSE_POINTS, LANDMARK_COUNT, Placed, arrow_lines_3d, arrow_svg, at_end,
    box_edges_3d, check_contour, check_records, compose, coordinate_limits, draw_bounds_outline,
    draw_contour_background, entry, group, pair_panel_limits, panel_options, shown_frame,
    variable_names,
};
use crate::diagnostic::{halo_text, label_check};
use crate::field::ContourData;
use crate::frame::{Handle, OpenShape, Shape, count_note, marker_svg, number, open_shape_svg};
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, darker_color, hex, item_color};
use crate::{
    Axis, Camera3d, Canvas, Decor, Label3d, Line3d, LinePattern, PlotOptions, Point3d, Result,
    Scene3d, SvgPlot, invalid,
};
use ndarray::ArrayView1;
use std::fmt::Write;

/// One retained gradient step, borrowed from a solver record.
#[derive(Clone, Debug)]
pub struct GradientStep<'a> {
    /// One-based iteration number of the record, used in titles.
    pub iteration: usize,
    /// Design before the step (the arrow origin).
    pub starting_point: ArrayView1<'a, f64>,
    /// Retained design after the step.
    pub point: ArrayView1<'a, f64>,
    /// Gradient at `starting_point`. A nonfinite entry omits the gradient arrow of this step.
    pub gradient: ArrayView1<'a, f64>,
    /// Search direction of the step. A nonfinite entry omits the search-direction arrow.
    pub search_direction: ArrayView1<'a, f64>,
}

/// Retained gradient evidence of one run: the start, the steps, the bounds, and an optional
/// background.
#[derive(Clone, Debug)]
pub struct GradientProgressData<'a> {
    /// Start design, path row 0.
    pub initial_point: ArrayView1<'a, f64>,
    /// Steps in history order; at least one.
    pub steps: &'a [GradientStep<'a>],
    /// Lower bounds, one per variable; `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per variable; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Background contours of the objective over the first two variables (two-variable runs only).
    pub contour: Option<&'a ContourData>,
}

impl GradientProgressData<'_> {
    /// Return the number of animation frames: one per step.
    pub fn frame_count(&self) -> usize {
        self.steps.len()
    }
}

/// Labels and arrow scaling of [`gradient_progress_svg`].
#[derive(Clone, Debug)]
pub struct GradientProgressOptions {
    /// Method name of the title. Default "Conjugate gradient". It labels the figure and runs no
    /// solver.
    pub optimization_method: String,
    /// One name per variable, or `None` for "x1", "x2", "x3".
    pub design_variable_names: Option<Vec<String>>,
    /// Finite multiplier of both vectors, or `None` (default) to draw each vector as long as the
    /// step.
    pub arrow_scale: Option<f64>,
    /// Use the design limits (true, default) or the path range ± 0.05 for the axes.
    pub use_design_space_as_axis_limits: bool,
}

impl Default for GradientProgressOptions {
    /// Return the DesignOptPy defaults: "Conjugate gradient", default names, automatic arrow
    /// lengths, and design-space axes.
    fn default() -> Self {
        Self {
            optimization_method: "Conjugate gradient".into(),
            design_variable_names: None,
            arrow_scale: None,
            use_design_space_as_axis_limits: true,
        }
    }
}

impl GradientProgressOptions {
    /// Validate the method label (bounded valid XML text), a finite `arrow_scale`, and the names.
    pub fn validate(&self) -> Result<()> {
        label_check(&self.optimization_method)?;
        if self.arrow_scale.is_some_and(|scale| !scale.is_finite()) {
            return Err(invalid("arrow_scale must be finite"));
        }
        for name in self.design_variable_names.iter().flatten() {
            label_check(name)?;
        }
        Ok(())
    }
}

/// Return the Euclidean norm of a vector.
fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

/// Return the drawing multipliers of the gradient and search-direction arrows of one step
/// (DesignOptPy `_frame_arrow_scales`).
///
/// Inputs: the caller multiplier (`None` for automatic multipliers), the step displacement (end
/// minus start), the two vectors, and the bound span of each variable (infinite spans allowed).
/// Output: a given multiplier applies to both arrows. Otherwise each multiplier draws its vector as
/// long as the step; for a zero or nonfinite step length, as long as one tenth of the smallest
/// finite positive bound span (1 when no span is finite). A zero or nonfinite vector gets 1.
pub(crate) fn frame_arrow_scales(
    requested: Option<f64>,
    step: &[f64],
    vectors: [&[f64]; 2],
    bound_spans: &[f64],
) -> (f64, f64) {
    if let Some(scale) = requested {
        return (scale, scale);
    }
    let mut target = norm(step.iter().copied());
    if !target.is_finite() || target == 0.0 {
        let smallest = bound_spans
            .iter()
            .copied()
            .filter(|span| span.is_finite() && *span > 0.0)
            .fold(f64::INFINITY, f64::min);
        target = if smallest.is_finite() {
            0.1 * smallest
        } else {
            1.0
        };
    }
    let scale = |vector: &[f64]| {
        let length = norm(vector.iter().copied());
        if length.is_finite() && length > 0.0 {
            target / length
        } else {
            1.0
        }
    };
    (scale(vectors[0]), scale(vectors[1]))
}

/// Geometry of one frame of the gradient view.
#[derive(Clone, Debug)]
pub(crate) struct FrameGeometry {
    /// Arrow tips of the gradient and the search direction, or `None` for an omitted arrow
    /// (a nonfinite vector entry).
    pub(crate) tips: [Option<Vec<f64>>; 2],
    /// Center of the local window, one value per variable.
    pub(crate) center: Vec<f64>,
    /// Half-width of the local window, the same for every variable (equal scaling).
    pub(crate) half: f64,
    /// The window passes a bound.
    pub(crate) beyond: bool,
}

/// Return the axis limits of every coordinate before any frame: the design limits without margin
/// with `use_design_space_as_axis_limits`, else the path range ± 0.05.
pub(crate) fn full_limits(
    data: &GradientProgressData<'_>,
    use_design_space_as_axis_limits: bool,
) -> Result<Vec<(f64, f64)>> {
    (0..data.initial_point.len())
        .map(|c| {
            let column = path_column(data, c);
            if use_design_space_as_axis_limits {
                coordinate_limits(Some(c), data.lower[c], data.upper[c], &column, true)
            } else {
                let low = column.iter().copied().fold(f64::INFINITY, f64::min);
                let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                Ok((low - 0.05, high + 0.05))
            }
        })
        .collect()
}

/// Return coordinate `c` of every path row: the start, then the end of each step.
fn path_column(data: &GradientProgressData<'_>, c: usize) -> Vec<f64> {
    std::iter::once(data.initial_point[c])
        .chain(data.steps.iter().map(|step| step.point[c]))
        .collect()
}

/// Return the arrow multipliers, the arrow tips, and the local window of step `k`.
///
/// The window covers the corners start, end, and the tips of the drawn arrows: per coordinate
/// `half = max(0.7 (high - low), 1e-6 * span)`, then every coordinate takes the largest half, so
/// the window has equal spans. `spans` are the spans of [`full_limits`].
pub(crate) fn frame_geometry(
    data: &GradientProgressData<'_>,
    arrow_scale: Option<f64>,
    spans: &[f64],
    k: usize,
) -> FrameGeometry {
    let step = &data.steps[k];
    let n = data.initial_point.len();
    let previous: Vec<f64> = step.starting_point.to_vec();
    let current: Vec<f64> = step.point.to_vec();
    let displacement: Vec<f64> = (0..n).map(|c| current[c] - previous[c]).collect();
    let bound_spans: Vec<f64> = (0..n).map(|c| data.upper[c] - data.lower[c]).collect();
    let gradient = step.gradient.to_vec();
    let direction = step.search_direction.to_vec();
    let scales = frame_arrow_scales(
        arrow_scale,
        &displacement,
        [&gradient, &direction],
        &bound_spans,
    );
    let tip = |vector: &[f64], scale: f64| -> Option<Vec<f64>> {
        let tip: Vec<f64> = (0..n).map(|c| previous[c] + scale * vector[c]).collect();
        (vector.iter().all(|v| v.is_finite()) && tip.iter().all(|v| v.is_finite())).then_some(tip)
    };
    let tips = [tip(&gradient, scales.0), tip(&direction, scales.1)];
    let mut half = 0.0f64;
    let mut center = vec![0.0; n];
    for c in 0..n {
        let corners = [Some(previous[c]), Some(current[c])]
            .into_iter()
            .chain(tips.iter().map(|tip| tip.as_ref().map(|t| t[c])))
            .flatten();
        let (low, high) = corners.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
        half = half.max((0.7 * (high - low)).max(1e-6 * spans[c]));
        center[c] = 0.5 * (low + high);
    }
    let beyond =
        (0..n).any(|c| center[c] - half < data.lower[c] || center[c] + half > data.upper[c]);
    FrameGeometry {
        tips,
        center,
        half,
        beyond,
    }
}

/// Draw the gradient and search-direction progress of a two- or three-variable gradient run.
///
/// Inputs: `data` holds the start design, at least one step, the bounds, and an optional contour
/// background (two variables only). Every design coordinate is finite. `frame: None` draws the
/// static view, which is the last frame; `frame: Some(k)` draws animation frame `k < steps.len()`.
/// `options` sets the method label, the names, the arrow scale, and the axis rule. `plot.width` and
/// `plot.height` are the size of each panel, `plot.max_points` bounds the records of the figure,
/// and a nonempty `plot.title` replaces the generated title. `plot.x_label`, `plot.y_label`,
/// `plot.x_limits`, `plot.y_limits`, `plot.color_label`, and `plot.equal_aspect` are not used,
/// because each panel names, limits, and scales itself.
///
/// Output: one figure of two panels and the title "{optimization_method}, iteration {i}" of the
/// shown step. Frame `k` shows step `k`:
/// - The left panel is a local view of the step, with equal scaling: the open circle "step start",
///   the dark circle "step end", the dashed step line (a legend entry only with a given
///   `arrow_scale`), the gradient arrow (purple, named ∇f at its tip, "gradient (ascent)"), the
///   search-direction arrow (blue, named d), and the open diamond "final design" on the last frame.
///   Its legend title gives the iteration, the norms of both vectors and of the step, the arrow
///   rule, and "grey: outside the bounds" when the window passes a bound and a contour is shown
///   (every frame then reserves that line). The space outside the bounds is grey with a contour.
/// - The right panel shows the whole design space: the contour, the accepted path through path
///   rows `0..=k+1` (the start, then the end of each step), landmark accepted designs ("accepted
///   design", or "1 of every {stride}" above 40 path rows), the open circle "start", the open
///   diamond "final design" on the last frame, and the dashed outline of the local window (at
///   least 3 % of the span wide).
/// - Three variables: both panels are 3D scenes; the local scene draws its cubic window and the
///   whole-space scene the box of its axis limits as dashed grey edges in every frame, so their
///   scale does not change with the frame. Scene markers are filled: the step start is light
///   grey, and a dark disk marks the final design.
///
/// Arrows: a given `arrow_scale` multiplies both stored vectors. `None` draws each vector as long
/// as the step (one tenth of the smallest finite bound span for a zero step), so both directions
/// stay visible; the legend title states the norms. The local window covers the step and the drawn
/// arrows, 40 % wider on each side, with one half-width for all coordinates.
///
/// Counts: `plotted` counts the step start, the step end, and the drawn arrows of the left panel,
/// and the revealed path designs of the right panel; the final-design diamonds add no count. A
/// nonfinite gradient or search-direction entry omits that arrow and counts it in `skipped`; the
/// window then uses the drawn arrows only. A zero vector draws no arrow and adds no count.
///
/// Errors (`InvalidInput`): no step; vectors of a length other than the variable count; a
/// variable count other than two or three; a nonfinite `arrow_scale`; bounds that do not match
/// the variables or break `lower <= upper`; a nonfinite design coordinate; a contour with three
/// variables; a names list of the wrong length; a frame outside the steps; more records than
/// `plot.max_points`; and the errors of `plot.validate()`.
///
/// Theory: a gradient measures the local increase of the objective; the method builds a direction
/// to seek decrease. Curvature, conjugacy, and bound projection make the two differ. Display
/// scaling changes arrow lengths, not the stored vectors or the step. A nonzero raw gradient can
/// remain at a bound-constrained optimum when the bounds block descent.
pub fn gradient_progress_svg(
    data: &GradientProgressData<'_>,
    frame: Option<usize>,
    options: &GradientProgressOptions,
    plot: &PlotOptions,
) -> Result<SvgPlot> {
    plot.validate()?;
    options.validate()?;
    if data.steps.is_empty() {
        return Err(invalid("gradient progress needs at least one step"));
    }
    let n = data.initial_point.len();
    for (k, step) in data.steps.iter().enumerate() {
        if [
            step.starting_point.len(),
            step.point.len(),
            step.gradient.len(),
            step.search_direction.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(invalid(&format!(
                "gradient step {k} has vectors of the wrong length"
            )));
        }
    }
    if !(2..=3).contains(&n) {
        return Err(invalid("gradient progress requires two or three variables"));
    }
    if data.lower.len() != n
        || data.upper.len() != n
        || data
            .lower
            .iter()
            .zip(data.upper.iter())
            .any(|(l, u)| l.is_nan() || u.is_nan() || l > u)
    {
        return Err(invalid(
            "lower and upper bounds must match the variables and satisfy lower <= upper",
        ));
    }
    let designs_finite = data.initial_point.iter().all(|v| v.is_finite())
        && data.steps.iter().all(|step| {
            step.starting_point.iter().all(|v| v.is_finite())
                && step.point.iter().all(|v| v.is_finite())
        });
    if !designs_finite {
        return Err(invalid("design coordinates must be finite"));
    }
    if data.contour.is_some() && n != 2 {
        return Err(invalid("a contour background needs two variables"));
    }
    if let Some(contour) = data.contour {
        check_contour(contour)?;
    }
    let names = variable_names(
        n,
        options.design_variable_names.as_deref(),
        "design_variable_names",
    )?;
    check_records(4 + data.steps.len() + 1, plot.max_points)?;
    let k = shown_frame(frame, data.frame_count())?;
    let animated = frame.is_some();
    let full = full_limits(data, options.use_design_space_as_axis_limits)?;
    let spans: Vec<f64> = full.iter().map(|(low, high)| high - low).collect();
    let geometries: Vec<FrameGeometry> = (0..data.steps.len())
        .map(|j| frame_geometry(data, options.arrow_scale, &spans, j))
        .collect();
    // Every frame reserves the fourth legend-title line when any frame needs it.
    let shaded = data.contour.is_some();
    let reserve_grey = shaded && geometries.iter().any(|g| g.beyond);
    let geometry = &geometries[k];
    let step = &data.steps[k];
    let title = if plot.title.is_empty() {
        format!(
            "{}, iteration {}",
            options.optimization_method, step.iteration
        )
    } else {
        plot.title.clone()
    };
    let note = legend_title(step, options.arrow_scale, geometry, reserve_grey, shaded);
    let size = (plot.width, plot.height);
    let (left, right) = if n == 2 {
        (
            local_panel(
                data, options, &names, geometry, k, &note, animated, plot, size,
            )?,
            whole_panel(
                data, options, &names, geometry, &spans, k, animated, plot, size,
            )?,
        )
    } else {
        (
            local_scene(
                data, options, &names, geometry, k, &note, animated, plot, size,
            )?,
            whole_scene(data, &names, &full, k, animated, plot, size)?,
        )
    };
    compose(
        &title,
        plot.text(),
        size,
        1,
        2,
        vec![
            Placed {
                plot: left,
                row: 0,
                column: 0,
            },
            Placed {
                plot: right,
                row: 0,
                column: 1,
            },
        ],
    )
}

/// Return the legend title of the local panel: the iteration, the norms, the arrow rule, and the
/// grey-area line (a blank line when another frame needs it), joined by line breaks.
fn legend_title(
    step: &GradientStep<'_>,
    arrow_scale: Option<f64>,
    geometry: &FrameGeometry,
    reserve_grey: bool,
    shaded: bool,
) -> String {
    let displacement = norm(
        step.point
            .iter()
            .zip(step.starting_point.iter())
            .map(|(a, b)| a - b),
    );
    let mut lines = vec![
        format!("local view of iteration {}:", step.iteration),
        format!(
            "‖∇f‖₂ = {}, ‖d‖₂ = {}, step length {}",
            number(norm(step.gradient.iter().copied())),
            number(norm(step.search_direction.iter().copied())),
            number(displacement)
        ),
        match arrow_scale {
            None => "arrows: directions only, drawn as long as the step".to_string(),
            Some(scale) => format!("arrows drawn at {} × their vectors", number(scale)),
        },
    ];
    if reserve_grey {
        lines.push(if geometry.beyond && shaded {
            "grey: outside the bounds".into()
        } else {
            String::new()
        });
    }
    lines.join("\n")
}

/// Return the legend text "final design", marked "(at end)" in an animation frame.
fn final_label(animated: bool) -> String {
    if animated {
        at_end("final design")
    } else {
        "final design".into()
    }
}

/// Draw the left panel of a two-variable run: the local view of step `k`.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, frame, legend title, frame kind, plot options, and size are distinct panel inputs."
)]
fn local_panel(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    k: usize,
    note: &str,
    animated: bool,
    plot: &PlotOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let step = &data.steps[k];
    let limits = |c: usize| {
        (
            geometry.center[c] - geometry.half,
            geometry.center[c] + geometry.half,
        )
    };
    let panel = panel_options(
        plot,
        size,
        (&names[0], &names[1]),
        (Some(limits(0)), Some(limits(1))),
    );
    let mut legend = vec![entry(
        "step start",
        Handle::OpenShapeMarker {
            edge: NEUTRAL_COLOR,
            shape: OpenShape::Circle,
        },
    )];
    if options.arrow_scale.is_some() {
        legend.push(entry(
            "step",
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.0,
                dash: Some("5 3"),
                marker: None,
            },
        ));
    }
    legend.extend([
        entry(
            "step end",
            Handle::Marker {
                color: NEUTRAL_COLOR,
                shape: Shape::Circle,
            },
        ),
        entry(
            "gradient (ascent)",
            Handle::VectorArrow {
                color: item_color(3),
            },
        ),
        entry(
            "search direction",
            Handle::VectorArrow {
                color: item_color(0),
            },
        ),
        entry(
            &final_label(animated),
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
            },
        ),
    ]);
    let decor = Decor {
        legend,
        equal_aspect: true,
        note: note.into(),
        items: "records",
        ..Decor::default()
    };
    let x = Axis {
        low: limits(0).0,
        high: limits(0).1,
    };
    let y = Axis {
        low: limits(1).0,
        high: limits(1).1,
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
    if let Some(contour) = data.contour {
        // Grey marks the space outside the bounds, where the objective field ends.
        let (x0, y0) = (canvas.left, canvas.top);
        write!(
            canvas.svg,
            "<rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\" fill-opacity=\"0.45\"/>",
            canvas.width,
            canvas.height,
            hex(PHASE_COLOR)
        )
        .unwrap();
        let clamp = |v: f64, axis: Axis| v.clamp(axis.low, axis.high);
        let (a, b) = (
            canvas.point(clamp(data.lower[0], x), clamp(data.upper[1], y)),
            canvas.point(clamp(data.upper[0], x), clamp(data.lower[1], y)),
        );
        write!(
            canvas.svg,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#ffffff\"/>",
            a.0,
            a.1,
            (b.0 - a.0).max(0.0),
            (b.1 - a.1).max(0.0)
        )
        .unwrap();
        draw_contour_background(&mut canvas, contour);
    }
    let start = canvas.point(step.starting_point[0], step.starting_point[1]);
    let end = canvas.point(step.point[0], step.point[1]);
    let mut line = String::new();
    write!(
        line,
        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"5 3\" fill=\"none\"/>",
        start.0,
        start.1,
        end.0,
        end.1,
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    group(&mut canvas.svg, "step-line", &line);
    let (mut plotted, mut skipped) = (2usize, 0usize);
    for (index, (class, name, color)) in [
        ("gradient-arrow", "∇f", item_color(3)),
        ("search-direction-arrow", "d", item_color(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let Some(tip) = &geometry.tips[index] else {
            skipped += 1;
            continue;
        };
        let tip_screen = canvas.point(tip[0], tip[1]);
        let mut arrow = String::new();
        if arrow_svg(&mut arrow, start, tip_screen, color, 1.5, ARROW_HEAD) {
            plotted += 1;
            // The name sits past the tip along the arrow, so it covers neither shaft nor head.
            let (dx, dy) = (tip_screen.0 - start.0, tip_screen.1 - start.1);
            let length = dx.hypot(dy);
            let (ux, uy) = (dx / length, dy / length);
            let anchor = if ux > 0.3 {
                "start"
            } else if ux < -0.3 {
                "end"
            } else {
                "middle"
            };
            // The baseline offsets are 10 and 4 pixels for 12-pixel text; they follow the size.
            let size = canvas.text.text;
            let baseline = if uy < -0.3 {
                0.0
            } else if uy > 0.3 {
                size * 10.0 / 12.0
            } else {
                size * 4.0 / 12.0
            };
            halo_text(
                &mut arrow,
                tip_screen.0 + 9.0 * ux,
                tip_screen.1 + 9.0 * uy + baseline,
                anchor,
                name,
                color,
                size,
            );
        }
        group(&mut canvas.svg, class, &arrow);
    }
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        start.0,
        start.1,
        5.0,
        NEUTRAL_COLOR,
        1.4,
    );
    group(&mut canvas.svg, "step-start", &marks);
    let mut marks = String::new();
    marker_svg(
        &mut marks,
        Shape::Circle,
        end.0,
        end.1,
        4.2,
        NEUTRAL_COLOR,
        1.0,
    );
    group(&mut canvas.svg, "step-end", &marks);
    if k + 1 == data.steps.len() {
        let mut marks = String::new();
        open_shape_svg(
            &mut marks,
            OpenShape::Diamond,
            end.0,
            end.1,
            6.0,
            NEUTRAL_COLOR,
            1.4,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    Ok(canvas.finish(plotted, skipped))
}

/// Return the landmark stride of a path with `rows` rows: 1 up to 40 rows, else
/// `ceil((rows - 1) / 10)`.
pub(crate) fn landmark_stride(rows: usize) -> usize {
    if rows > DENSE_POINTS {
        (rows - 1).div_ceil(LANDMARK_COUNT)
    } else {
        1
    }
}

/// Return the legend text of the landmark designs.
fn landmark_label(stride: usize) -> String {
    if stride > 1 {
        format!("accepted design, 1 of every {stride}")
    } else {
        "accepted design".into()
    }
}

/// Draw the right panel of a two-variable run: the whole design space through frame `k`.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, spans, frame, frame kind, plot options, and size are distinct panel inputs."
)]
fn whole_panel(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    spans: &[f64],
    k: usize,
    animated: bool,
    plot: &PlotOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let rows = data.steps.len() + 1;
    let columns = [path_column(data, 0), path_column(data, 1)];
    let (x_limits, y_limits, outline, equal) = if options.use_design_space_as_axis_limits {
        let limits = pair_panel_limits(
            [0, 1],
            [data.lower[0], data.lower[1]],
            [data.upper[0], data.upper[1]],
            [&columns[0], &columns[1]],
        )?;
        (limits.x, limits.y, limits.outline, limits.equal)
    } else {
        let range = |column: &[f64]| {
            let low = column.iter().copied().fold(f64::INFINITY, f64::min);
            let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (low - 0.05, high + 0.05)
        };
        (range(&columns[0]), range(&columns[1]), None, false)
    };
    let panel = panel_options(
        plot,
        size,
        (&names[0], &names[1]),
        (Some(x_limits), Some(y_limits)),
    );
    let stride = landmark_stride(rows);
    let dense = rows > DENSE_POINTS;
    let legend = vec![
        entry(
            "accepted path",
            Handle::Line {
                color: BLUE,
                width: if dense { 1.0 } else { 1.4 },
                dash: None,
                marker: None,
            },
        ),
        entry(
            "start",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
            },
        ),
        entry(
            &landmark_label(stride),
            Handle::Marker {
                color: BLUE,
                shape: Shape::Circle,
            },
        ),
        entry(
            &final_label(animated),
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
            },
        ),
        entry(
            "local view (left panel), at least 3 % wide",
            Handle::Outline {
                color: NEUTRAL_COLOR,
                dashed: true,
            },
        ),
    ];
    // The background of this panel defines the hatch of its unavailable values.
    let mut legend = legend;
    if data.contour.is_some_and(|c| !c.omitted_cells.is_empty()) {
        legend.push(super::unavailable_entry());
    }
    let decor = Decor {
        legend,
        equal_aspect: equal,
        note: if data.contour.is_some() {
            "whole design space".into()
        } else {
            String::new()
        },
        items: "records",
        ..Decor::default()
    };
    let axis = |(low, high): (f64, f64)| Axis { low, high };
    let mut canvas = Canvas::new(&panel, axis(x_limits), axis(y_limits), &decor)?;
    if let Some(contour) = data.contour {
        draw_contour_background(&mut canvas, contour);
    }
    if let Some(outline) = outline {
        draw_bounds_outline(&mut canvas, outline);
    }
    let revealed = k + 2;
    let points: Vec<(f64, f64)> = (0..revealed)
        .map(|row| canvas.point(columns[0][row], columns[1][row]))
        .collect();
    let mut path = String::new();
    for (index, (px, py)) in points.iter().enumerate() {
        write!(
            path,
            "{}{px:.2},{py:.2}",
            if index == 0 { "M" } else { "L" }
        )
        .unwrap();
    }
    let mut line = String::new();
    write!(
        line,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\" stroke-linejoin=\"round\"/>",
        hex(BLUE),
        if dense { 1.0 } else { 1.4 }
    )
    .unwrap();
    group(&mut canvas.svg, "accepted-path", &line);
    let mut marks = String::new();
    for row in (stride..revealed).step_by(stride) {
        let (px, py) = points[row];
        crate::frame::marker_with_edge(
            &mut marks,
            Shape::Circle,
            px,
            py,
            3.0,
            BLUE,
            1.0,
            Some([255, 255, 255]),
        );
    }
    group(&mut canvas.svg, "accepted-design", &marks);
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        points[0].0,
        points[0].1,
        5.0,
        NEUTRAL_COLOR,
        1.4,
    );
    group(&mut canvas.svg, "start", &marks);
    if k + 1 == data.steps.len() {
        let mut marks = String::new();
        let (px, py) = points[revealed - 1];
        open_shape_svg(
            &mut marks,
            OpenShape::Diamond,
            px,
            py,
            6.0,
            NEUTRAL_COLOR,
            1.4,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    // A window narrower than 3 % of the whole-space span is drawn at that width around its center.
    let shown = |c: usize| geometry.half.max(0.015 * spans[c]);
    let (a, b) = (
        canvas.point(geometry.center[0] - shown(0), geometry.center[1] + shown(1)),
        canvas.point(geometry.center[0] + shown(0), geometry.center[1] - shown(1)),
    );
    let mut window = String::new();
    write!(
        window,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"#ffffff\" stroke-width=\"2.5\"/><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"3 2\"/>",
        a.0,
        a.1,
        (b.0 - a.0).max(0.0),
        (b.1 - a.1).max(0.0),
        a.0,
        a.1,
        (b.0 - a.0).max(0.0),
        (b.1 - a.1).max(0.0),
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    group(&mut canvas.svg, "local-window", &window);
    Ok(canvas.finish(revealed, 0))
}

/// Return the legend entries of a gradient scene: scene markers are filled, so the step start is
/// a light grey marker and the final design a dark ring.
fn scene_marker_entries(start: &str, final_text: &str) -> Vec<crate::frame::LegendEntry> {
    vec![
        entry(
            start,
            Handle::Marker {
                color: PHASE_COLOR,
                shape: Shape::Circle,
            },
        ),
        entry(final_text, Handle::Ring),
    ]
}

/// Return the dark disk of a final design in a scene, drawn under the step-end marker.
fn final_point(position: [f64; 3]) -> Point3d {
    Point3d {
        position,
        color: darker_color(NEUTRAL_COLOR, 0.5),
        radius: 7.0,
    }
}

/// Return the first three coordinates of a design as a scene position.
fn position(values: ArrayView1<'_, f64>) -> [f64; 3] {
    [values[0], values[1], values[2]]
}

/// Draw the left panel of a three-variable run: the local view of step `k` in its cubic window.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, frame, legend title, frame kind, plot options, and size are distinct panel inputs."
)]
fn local_scene(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    k: usize,
    note: &str,
    animated: bool,
    plot: &PlotOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let step = &data.steps[k];
    let start = position(step.starting_point);
    let end = position(step.point);
    let low: [f64; 3] = std::array::from_fn(|c| geometry.center[c] - geometry.half);
    let high: [f64; 3] = std::array::from_fn(|c| geometry.center[c] + geometry.half);
    let mut scene = Scene3d {
        lines: box_edges_3d(low, high),
        ..Scene3d::default()
    };
    scene.lines.push(Line3d {
        points: [start, end],
        color: NEUTRAL_COLOR,
        width: 1.0,
        pattern: LinePattern::Dashed,
    });
    let (mut plotted, mut skipped) = (2usize, 0usize);
    for (index, (name, color)) in [("∇f", item_color(3)), ("d", item_color(0))]
        .into_iter()
        .enumerate()
    {
        let Some(tip) = &geometry.tips[index] else {
            skipped += 1;
            continue;
        };
        let delta: [f64; 3] = std::array::from_fn(|c| tip[c] - start[c]);
        let lines = arrow_lines_3d(start, delta, color);
        if lines.is_empty() {
            continue;
        }
        plotted += 1;
        scene.lines.extend(lines);
        // The name sits past the tip along the arrow, moved inside the cube.
        let label: [f64; 3] =
            std::array::from_fn(|c| (tip[c] + 0.3 * delta[c]).clamp(low[c], high[c]));
        scene.labels.push(Label3d {
            position: label,
            text: name.into(),
        });
    }
    if k + 1 == data.steps.len() {
        scene.points.push(final_point(end));
    }
    scene.points.push(Point3d {
        position: start,
        color: PHASE_COLOR,
        radius: 5.0,
    });
    scene.points.push(Point3d {
        position: end,
        color: NEUTRAL_COLOR,
        radius: 4.0,
    });
    let mut legend = scene_marker_entries("step start", &final_label(animated));
    if options.arrow_scale.is_some() {
        legend.push(entry(
            "step",
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.0,
                dash: LinePattern::Dashed.dash_array(),
                marker: None,
            },
        ));
    }
    legend.extend([
        entry(
            "step end",
            Handle::Marker {
                color: NEUTRAL_COLOR,
                shape: Shape::Circle,
            },
        ),
        entry(
            "gradient (ascent)",
            Handle::VectorArrow {
                color: item_color(3),
            },
        ),
        entry(
            "search direction",
            Handle::VectorArrow {
                color: item_color(0),
            },
        ),
    ]);
    render(
        &scene,
        names,
        legend,
        &format!("\n{note}"),
        plot,
        size,
        plotted,
        skipped,
    )
}

/// Draw the right panel of a three-variable run: the path through frame `k` in the box of the axis
/// limits.
fn whole_scene(
    data: &GradientProgressData<'_>,
    names: &[String],
    full: &[(f64, f64)],
    k: usize,
    animated: bool,
    plot: &PlotOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let rows = data.steps.len() + 1;
    let path: Vec<[f64; 3]> = std::iter::once(position(data.initial_point))
        .chain(data.steps.iter().map(|step| position(step.point)))
        .collect();
    let revealed = k + 2;
    let mut scene = Scene3d {
        lines: box_edges_3d(
            std::array::from_fn(|c| full[c].0),
            std::array::from_fn(|c| full[c].1),
        ),
        ..Scene3d::default()
    };
    for pair in path[..revealed].windows(2) {
        scene.lines.push(Line3d {
            points: [pair[0], pair[1]],
            color: BLUE,
            width: if rows > DENSE_POINTS { 1.0 } else { 1.4 },
            pattern: LinePattern::Solid,
        });
    }
    let stride = landmark_stride(rows);
    if k + 1 == data.steps.len() {
        scene.points.push(final_point(path[revealed - 1]));
    }
    for row in (stride..revealed).step_by(stride) {
        scene.points.push(Point3d {
            position: path[row],
            color: BLUE,
            radius: 3.6,
        });
    }
    scene.points.push(Point3d {
        position: path[0],
        color: PHASE_COLOR,
        radius: 5.0,
    });
    let mut legend = vec![entry(
        "accepted path",
        Handle::Line {
            color: BLUE,
            width: 1.4,
            dash: None,
            marker: None,
        },
    )];
    legend.extend(scene_marker_entries("start", &final_label(animated)));
    legend.push(entry(
        &landmark_label(stride),
        Handle::Marker {
            color: BLUE,
            shape: Shape::Circle,
        },
    ));
    render(&scene, names, legend, "", plot, size, revealed, 0)
}

/// Render one gradient scene with the default camera and the given legend, note, and counts.
#[allow(
    clippy::too_many_arguments,
    reason = "Scene, names, legend, note, plot options, size, and both counts are distinct panel inputs."
)]
fn render(
    scene: &Scene3d,
    names: &[String],
    legend: Vec<crate::frame::LegendEntry>,
    note: &str,
    plot: &PlotOptions,
    size: (u32, u32),
    plotted: usize,
    skipped: usize,
) -> Result<SvgPlot> {
    let camera = Camera3d {
        axis_labels: [names[0].clone(), names[1].clone(), names[2].clone()],
        ..Camera3d::default()
    };
    let panel = panel_options(plot, size, ("", ""), (None, None));
    let mut svg = crate::scene::render_scene(
        scene,
        &camera,
        &panel,
        crate::scene::SceneRenderExtras {
            legend,
            extra_note: note.to_string(),
            count_note: Some(count_note("records", plotted, skipped)),
            ..crate::scene::SceneRenderExtras::default()
        },
    )?;
    svg.plotted = plotted;
    svg.skipped = skipped;
    Ok(svg)
}

#[cfg(test)]
#[path = "../../tests/private/gradient_progress_geometry.rs"]
mod gradient_progress_geometry;
