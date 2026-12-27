//! Gradient and search-direction progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ARROW_HEAD, Captions, DENSE_POINTS, GRADIENT_SHAFT_DASH, LANDMARK_COUNT, Placed, arrow_svg,
    at_end, bottom_aligned, box_edges_3d, check_background, check_records, compose,
    coordinate_limits, draw_bounds_outline, entry, fitted_canvas, group, pair_panel_limits,
    panel_options, push_arrow_3d, shaped_cell, shown_frame, variable_names,
};
use crate::diagnostic::{halo_text, label_check, label_chip};
use crate::frame::{Handle, ItemCount, Omission, OpenShape, Shape, marker_svg, open_shape_svg};
use crate::landscape::ObjectiveBackground;
use crate::style::{
    BLUE, FigureShape, NEUTRAL_COLOR, PHASE_COLOR, SPINE_PIXELS, TEXT, fitted_columns, hex,
    item_color,
};
use crate::{
    Axis, Camera3d, Decor, FigureOptions, Label3d, Line3d, LineLayer, LinePattern, Point3d,
    PointRole, Result, Scene3d, SceneMarker, SvgPlot, invalid,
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
    /// Gradient at `starting_point`. A nonfinite entry omits the gradient arrow of this step and
    /// counts it as skipped.
    pub gradient: ArrayView1<'a, f64>,
    /// Search direction of the step. A nonfinite entry omits the search-direction arrow and counts
    /// it as skipped.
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
    /// Objective background: bands and level lines of a grid of coordinates (0, 1). Two variables
    /// only.
    pub contour: Option<&'a ObjectiveBackground>,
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
    /// Method name in the title. Default: `"Conjugate gradient"`.
    pub optimization_method: String,
    /// One name per variable. Default: `None`, which writes "x1", "x2", "x3".
    pub design_variable_names: Option<Vec<String>>,
    /// Finite multiplier of both stored vectors. Default: `None`, which draws each vector as long
    /// as the step (one tenth of the smallest finite bound span for a zero step), so both
    /// directions stay visible. Display scaling changes the arrow lengths only.
    pub arrow_scale: Option<f64>,
    /// Limit the whole-space panel to the design limits of
    /// [`design_limits`](crate::design_limits) (`true`) or to the path range widened by 0.05 on
    /// each side (`false`). Default: `true`.
    pub use_design_space_as_axis_limits: bool,
}

impl Default for GradientProgressOptions {
    /// Return the defaults that the field docs state.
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
    /// Check the options.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when a text is too
    /// long or holds characters that XML forbids, or when `arrow_scale` is not finite.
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

/// Return the drawing multipliers of the gradient and search-direction arrows of one step.
///
/// Inputs: the caller multiplier (`None` for automatic multipliers), the step displacement (end
/// minus start), the two vectors, and the bound span of each variable (infinite spans allowed).
/// A given multiplier applies to both arrows. Otherwise each multiplier draws its vector as long
/// as the step; for a zero or nonfinite step length, as long as one tenth of the smallest finite
/// positive bound span (1 when no span is finite). A zero or nonfinite vector gets 1.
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

/// Smallest width of a drawn local-view window, as a fraction of the larger whole-space span.
const WINDOW_MIN_DRAWN: f64 = 0.02;

/// Radius of the open start circle and its stroke width, in pixels.
const START_RING: (f64, f64) = (5.0, 1.4);
/// Radius-equivalent of the open final diamond and its stroke width, in pixels.
const FINAL_DIAMOND: (f64, f64) = (6.0, 1.4);

/// Draw the gradient and search-direction progress of a two- or three-variable gradient run.
///
/// A gradient points to the local increase of the objective; the method builds a search direction
/// that seeks a decrease. Curvature, conjugacy, and bound projection make the two differ, and a
/// nonzero gradient can remain at a bound-constrained optimum when the bounds block descent.
///
/// `frame: None` draws the static view, which equals the last frame; `frame: Some(k)` draws step
/// `k`. `figure.width` is the width of the whole view. The two panels stand side by side, and the
/// figure is golden landscape (ISO landscape, sqrt 2, for three variables). When a column would be
/// narrower than 300 pixels, the panels stack, local panel first, and the figure is double
/// portrait. The shape sets the panel height.
/// `figure.max_points` bounds the drawn records, and a nonempty `figure.title` replaces the
/// generated title. Each panel names and limits its own axes. The [crate docs](crate) state the
/// rules that all progress views share.
///
/// # Panels
///
/// The title is "{optimization_method}, iteration {i}" of the shown step, over two panels:
/// - Local panel: the step with equal scaling. It shows the open "step start" circle, the dark
///   "step end" circle, the dashed step line (a legend entry only with a given `arrow_scale`),
///   the purple "gradient (ascent)" arrow named ∇f, the blue search-direction arrow named d, and
///   the open "final design" diamond on the last frame. The legend title gives the iteration, the
///   norms of both vectors and of the step, and the arrow rule. With a contour, the space outside
///   the bounds is grey, and the legend title says so when the window passes a bound; every frame
///   then reserves that line.
/// - Whole-space panel: the contour, the design path through path rows `0..=k+1` (the start,
///   then the end of each step), landmark designs ("accepted design", or "1 of every {stride}"
///   above 40 path rows) below the path, the open "start" circle, the dark "step end" disk of the
///   shown step, the "final design" diamond on the last frame, and the dashed outline of the
///   local window at its true size, named "local view (left panel)" ("upper panel" when the
///   panels stack) by a leader. A window
///   narrower than 2 % of the larger whole-space span would hide under the markers at its center,
///   so only a vertical leader then points to it.
///
/// The local window is 1.4 times as wide as the step and the drawn arrows (an omitted arrow takes
/// no part), with one half-width for all coordinates. With three variables, both panels are 3D
/// scenes seen from azimuth -60° and elevation 30° (the Matplotlib default view), with the same
/// open circles, disks, and diamonds as the two-variable view. The arrow heads are filled
/// triangles that face the viewer. The arrow names have the colors of their arrows. An animation frame before the last fades the "final design" entry. The local scene
/// draws its cubic window and the whole-space scene its axis box as dashed grey edges, so the
/// scale does not change between frames.
///
/// # Counts
///
/// `plotted` counts the step start, the step end, and the drawn arrows of the local panel, and the
/// revealed path designs of the whole-space panel; the final-design diamonds add no count. A zero
/// vector draws no arrow and adds no count.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - there is no step, or a step vector does not have one entry per variable;
/// - the variable count is not two or three, or a background is given with three variables;
/// - the background grid has other coordinates than (0, 1);
/// - the bounds do not match the variables or break `lower <= upper`;
/// - a design coordinate is not finite;
/// - `options` fail [`GradientProgressOptions::validate`], or the names list has the wrong length;
/// - `frame` is not below the step count;
/// - the drawn records exceed `figure.max_points`;
/// - `figure` fails [`FigureOptions::validate`].
pub fn gradient_progress_svg(
    data: &GradientProgressData<'_>,
    frame: Option<usize>,
    options: &GradientProgressOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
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
        check_background(contour)?;
    }
    let names = variable_names(
        n,
        options.design_variable_names.as_deref(),
        "design_variable_names",
    )?;
    check_records(4 + data.steps.len() + 1, figure.max_points)?;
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
    let title = if figure.title.is_empty() {
        format!(
            "{}, iteration {}",
            options.optimization_method, step.iteration
        )
    } else {
        figure.title.clone()
    };
    let note = legend_title(step, options.arrow_scale, geometry, reserve_grey, shaded);
    // Each panel holds a square plot below its legend, so the figure is golden landscape, as in
    // DesignOptPy. Three-dimensional boxes need more height for the same width, so three
    // variables take the ISO landscape shape (sqrt 2). Stacked panels keep about the cell shape
    // of the side-by-side panels; the tallest figure shape, double portrait, is the nearest.
    let columns = fitted_columns(figure.width, 2);
    let shape = match (n == 3, columns == 2) {
        (_, false) => FigureShape::DoublePortrait,
        (true, true) => FigureShape::IsoLandscape,
        (false, true) => FigureShape::GoldenLandscape,
    };
    let cell = FigureOptions {
        width: figure.width / columns as u32,
        ..figure.clone()
    };
    let size = shaped_cell(&cell, 0, 3 - columns, columns, shape);
    let (left, right) = if n == 2 {
        // Each legend sits directly above its square plot, and both panels sit at the bottom of
        // their cells, so the two plots share their top and bottom edges.
        (
            bottom_aligned(
                local_panel(
                    data, options, &names, geometry, k, &note, animated, figure, size,
                )?,
                size.1,
            )?,
            bottom_aligned(
                whole_panel(
                    data, options, &names, geometry, &spans, k, animated, figure, size,
                )?,
                size.1,
            )?,
        )
    } else {
        (
            local_scene(
                data, options, &names, geometry, k, &note, animated, figure, size,
            )?,
            whole_scene(data, &names, &full, k, animated, figure, size)?,
        )
    };
    // The local panel omits an arrow of the shown step whose vector or tip is not finite.
    let arrows = |geometry: &FrameGeometry| {
        let reasons: Vec<Option<Omission>> = geometry
            .tips
            .iter()
            .map(|tip| tip.is_none().then_some(Omission::Nonfinite))
            .collect();
        ItemCount::of("step arrows", &reasons, false)
    };
    let counts = [arrows(geometry)];
    let bound = [geometries
        .iter()
        .map(arrows)
        .reduce(ItemCount::max)
        .expect("checked: at least one step")];
    // The whole-space panel stands right of the local panel, or below it in one column.
    compose(
        std::slice::from_ref(&title),
        Captions {
            counts: &counts,
            bound: &bound,
            ..Captions::default()
        },
        figure.text(),
        size,
        3 - columns,
        columns,
        vec![
            Placed {
                plot: left,
                row: 0,
                column: 0,
            },
            Placed {
                plot: right,
                row: 2 - columns,
                column: columns - 1,
            },
        ],
    )
}

/// Return the legend title of the local panel as markup: the iteration, the norms, the arrow rule,
/// and the grey-area line (a blank line when another frame needs it), joined by line breaks.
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
            "‖∇$f$‖$_{{2}}$ = {}, ‖$d$‖$_{{2}}$ = {}",
            crate::field::number_text(norm(step.gradient.iter().copied())),
            crate::field::number_text(norm(step.search_direction.iter().copied())),
        ),
        format!(
            "step length ‖$α$$d$‖$_{{2}}$ = {}",
            crate::field::number_text(displacement)
        ),
        match arrow_scale {
            None => "arrows: directions only, as long as the step".to_string(),
            Some(scale) => format!(
                "arrows drawn at {} × their vectors",
                crate::field::number_text(scale)
            ),
        },
    ];
    if reserve_grey {
        lines.push(if geometry.beyond && shaded {
            "grey: outside the bounds".into()
        } else {
            String::new()
        });
    }
    lines
        .iter()
        .map(|line| crate::label_markup(line, crate::TextInterpreter::Tex))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Return the legend text "final design", marked "(at end)" in an animation frame.
fn final_label(animated: bool) -> String {
    if animated {
        at_end("final design")
    } else {
        "final design".into()
    }
}

/// Draw the local panel of a two-variable run: the local view of step `k`.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, frame, legend title, frame kind, figure options, and size are distinct panel inputs."
)]
fn local_panel(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    k: usize,
    note: &str,
    animated: bool,
    figure: &FigureOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let step = &data.steps[k];
    let limits = |c: usize| {
        (
            geometry.center[c] - geometry.half,
            geometry.center[c] + geometry.half,
        )
    };
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        (&names[0], &names[1]),
        (Some(limits(0)), Some(limits(1))),
    );
    let mut legend = vec![entry(
        "step start",
        Handle::OpenShapeMarker {
            edge: NEUTRAL_COLOR,
            shape: OpenShape::Circle,
            dash: None,
            radius: START_RING.0,
            width: START_RING.1,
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
                open: false,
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
                dash: Some(GRADIENT_SHAFT_DASH),
            },
        ),
        entry(
            "search direction",
            Handle::VectorArrow {
                color: item_color(0),
                dash: None,
            },
        ),
        entry(
            &final_label(animated),
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
                dash: None,
                radius: FINAL_DIAMOND.0,
                width: FINAL_DIAMOND.1,
            },
        ),
    ]);
    let decor = Decor {
        legend,
        equal_aspect: true,
        note: note.into(),
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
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
    let mut canvas = fitted_canvas(&panel, &panel_axes, x, y, decor)?;
    if let Some(contour) = data.contour {
        // Grey marks the space outside the bounds, where the objective field ends: one path of
        // the data area and the bounds rectangle under the even-odd rule leaves the inside
        // unpainted, so the grid stays visible there.
        let clamp = |v: f64, axis: Axis| v.clamp(axis.low, axis.high);
        let (a, b) = (
            canvas.point(clamp(data.lower[0], x), clamp(data.upper[1], y)),
            canvas.point(clamp(data.upper[0], x), clamp(data.lower[1], y)),
        );
        write!(
            canvas.svg,
            "<path d=\"M{:.2},{:.2}h{:.2}v{:.2}h{:.2}ZM{:.2},{:.2}H{:.2}V{:.2}H{:.2}Z\" fill=\"{}\" fill-opacity=\"0.45\" fill-rule=\"evenodd\"/>",
            canvas.left,
            canvas.top,
            canvas.width,
            canvas.height,
            -canvas.width,
            a.0,
            a.1,
            b.0.max(a.0),
            b.1.max(a.1),
            a.0,
            hex(PHASE_COLOR)
        )
        .unwrap();
        contour.draw(&mut canvas, 1.0);
        // The bands fill the whole data area of the local view and would cover the inner half
        // of its axis lines, so the lines are drawn again on top.
        write!(
            canvas.svg,
            "<path d=\"M{:.2},{:.2}V{:.2}H{:.2}\" stroke=\"{TEXT}\" stroke-width=\"{SPINE_PIXELS:.2}\" fill=\"none\"/>",
            canvas.left,
            canvas.top,
            canvas.top + canvas.height,
            canvas.left + canvas.width,
        )
        .unwrap();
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
    // The markers come first: the arrows lie above them, so the head of a search direction
    // that ends at the step end stays visible.
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        start.0,
        start.1,
        START_RING.0,
        NEUTRAL_COLOR,
        START_RING.1,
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
            FINAL_DIAMOND.0,
            NEUTRAL_COLOR,
            FINAL_DIAMOND.1,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    // The gradient shaft is short-dashed, so the two arrows differ also without color.
    for (index, (class, name, color, dash)) in [
        (
            "gradient-arrow",
            "∇$f$",
            item_color(3),
            Some(GRADIENT_SHAFT_DASH),
        ),
        ("search-direction-arrow", "$d$", item_color(0), None),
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
        if arrow_svg(&mut arrow, start, tip_screen, color, 1.5, ARROW_HEAD, dash) {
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
            // The names have the tick-label size, so they read as part of the panel. The baseline
            // offsets are 10/12 and 4/12 of that size.
            let size = canvas.text.axes;
            let baseline = if uy < -0.3 {
                0.0
            } else if uy > 0.3 {
                size * 10.0 / 12.0
            } else {
                size * 4.0 / 12.0
            };
            // The name stays 4 pixels inside the data area, so it never touches an axis line.
            let width = crate::fonts::text_width(&name.replace('$', ""), size);
            let shift = match anchor {
                "start" => 0.0,
                "end" => width,
                _ => width / 2.0,
            };
            let left = (tip_screen.0 + 9.0 * ux - shift)
                .min(canvas.left + canvas.width - 4.0 - width)
                .max(canvas.left + 4.0);
            halo_text(
                &mut arrow,
                left + shift,
                tip_screen.1 + 9.0 * uy + baseline,
                anchor,
                &crate::label_markup(name, crate::TextInterpreter::Tex),
                color,
                size,
            );
        }
        group(&mut canvas.svg, class, &arrow);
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

/// Draw the whole-space panel of a two-variable run: the whole design space through frame `k`.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, spans, frame, frame kind, figure options, and size are distinct panel inputs."
)]
fn whole_panel(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    spans: &[f64],
    k: usize,
    animated: bool,
    figure: &FigureOptions,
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
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        (&names[0], &names[1]),
        (Some(x_limits), Some(y_limits)),
    );
    let stride = landmark_stride(rows);
    let dense = rows > DENSE_POINTS;
    let legend = vec![
        entry(
            "design path",
            Handle::Line {
                color: BLUE,
                width: if dense { 1.0 } else { 1.4 },
                dash: None,
                marker: None,
                open: false,
            },
        ),
        entry(
            "start",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
                dash: None,
                radius: START_RING.0,
                width: START_RING.1,
            },
        ),
        entry(
            &landmark_label(stride),
            Handle::Marker {
                color: BLUE,
                shape: Shape::Circle,
            },
        ),
        step_end_entry(),
        entry(
            &final_label(animated),
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
                dash: None,
                radius: FINAL_DIAMOND.0,
                width: FINAL_DIAMOND.1,
            },
        ),
    ];
    // The background of this panel defines the hatch of its unavailable values.
    let mut legend = legend;
    if data
        .contour
        .is_some_and(|c| !c.lines().omitted_cells.is_empty())
    {
        legend.push(super::unavailable_entry());
    }
    let decor = Decor {
        legend,
        equal_aspect: equal,
        note: if data.contour.is_some() {
            "whole design space; background: objective (lighter = lower)".into()
        } else {
            String::new()
        },
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        // Under equal scaling, seven bins on both design axes, as in DesignOptPy.
        tick_count: equal.then_some(7),
        ..Decor::default()
    };
    let axis = |(low, high): (f64, f64)| Axis { low, high };
    let mut canvas = fitted_canvas(&panel, &panel_axes, axis(x_limits), axis(y_limits), decor)?;
    if let Some(contour) = data.contour {
        contour.draw(&mut canvas, 1.0);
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
        if dense {
            canvas.text.dense_line_width()
        } else {
            canvas.text.line_width()
        }
    )
    .unwrap();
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
    // The path lies above the landmark markers, so a zig-zag finer than a marker stays visible.
    group(&mut canvas.svg, "accepted-path", &line);
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        points[0].0,
        points[0].1,
        START_RING.0,
        NEUTRAL_COLOR,
        START_RING.1,
    );
    group(&mut canvas.svg, "start", &marks);
    // The step end of the local panel, so the current step can be found on the path.
    let mut marks = String::new();
    let (px, py) = points[revealed - 1];
    crate::frame::marker_with_edge(
        &mut marks,
        Shape::Circle,
        px,
        py,
        3.6,
        NEUTRAL_COLOR,
        1.0,
        Some([255, 255, 255]),
    );
    group(&mut canvas.svg, "step-end", &marks);
    if k + 1 == data.steps.len() {
        let mut marks = String::new();
        let (px, py) = points[revealed - 1];
        open_shape_svg(
            &mut marks,
            OpenShape::Diamond,
            px,
            py,
            FINAL_DIAMOND.0,
            NEUTRAL_COLOR,
            FINAL_DIAMOND.1,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    // The window is drawn at its true size. A window narrower than 2 % of the whole-space span
    // would be hidden by the markers at its center, so only the leader then points to it.
    let drawn = 2.0 * geometry.half >= WINDOW_MIN_DRAWN * spans[0].max(spans[1]);
    let shown = if drawn { geometry.half } else { 0.0 };
    let (a, b) = (
        canvas.point(geometry.center[0] - shown, geometry.center[1] + shown),
        canvas.point(geometry.center[0] + shown, geometry.center[1] - shown),
    );
    let mut window = String::new();
    if drawn {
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
    }
    // A short leader names the window off the corner that points to the middle of the panel,
    // clear of the markers inside the window. Without a drawn window, a vertical leader starts
    // just outside the markers at the window center, off the last path segment, which reaches the
    // step end from the side.
    let toward = [
        if !drawn {
            0.0
        } else if geometry.center[0] <= (x_limits.0 + x_limits.1) / 2.0 {
            1.0
        } else {
            -1.0
        },
        if geometry.center[1] <= (y_limits.0 + y_limits.1) / 2.0 {
            1.0
        } else {
            -1.0
        },
    ];
    let mut corner = canvas.point(
        geometry.center[0] + toward[0] * shown,
        geometry.center[1] + toward[1] * shown,
    );
    // Screen y grows downward.
    if !drawn {
        corner = (corner.0 + 7.0 * toward[0], corner.1 - 7.0 * toward[1]);
    }
    let length = if drawn { 16.0 } else { 26.0 };
    let tip = (corner.0 + length * toward[0], corner.1 - length * toward[1]);
    write!(
        window,
        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"0.8\" fill=\"none\"/>",
        corner.0,
        corner.1,
        tip.0,
        tip.1,
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    let size = canvas.text.legend;
    // The local panel stands left of this panel, or above it in one column.
    let label = if fitted_columns(figure.width, 2) == 2 {
        "local view (left panel)"
    } else {
        "local view (upper panel)"
    };
    // The label starts beside the leader tip, on the side that the leader points to. The data
    // area clips it, so it then moves inside that area, with room for its halo; the tip stays.
    let label_width = crate::fonts::text_width(label, size);
    let preferred = if toward[0] > 0.0 {
        tip.0 + 2.0
    } else if toward[0] < 0.0 {
        tip.0 - 2.0 - label_width
    } else {
        tip.0 - label_width / 2.0
    };
    let baseline = if toward[1] > 0.0 {
        tip.1
    } else {
        tip.1 + size * 0.8
    };
    // The ascent of the text is about 0.8 and its descent about 0.25 of the font size. The
    // label stands on an opaque chip (3 pixels wider on each side), so no contour line shows
    // between its words, and the chip keeps 4 pixels from the edges of the data area.
    let pad = 7.0;
    let left = preferred
        .min(canvas.left + canvas.width - pad - label_width)
        .max(canvas.left + pad);
    let baseline = baseline
        .min(canvas.top + canvas.height - pad - 0.25 * size)
        .max(canvas.top + pad + 0.8 * size);
    label_chip(
        &mut window,
        left + label_width / 2.0,
        baseline - 0.35 * size,
        label,
        NEUTRAL_COLOR,
        size,
    );
    group(&mut canvas.svg, "local-window", &window);
    Ok(canvas.finish(revealed, 0))
}

/// Azimuth and elevation in degrees of [`scene_camera`].
const CAMERA: (f64, f64) = (-60.0, 30.0);

/// Return the unit vector of [`scene_camera`] that points out of the screen, toward the viewer.
fn toward_viewer() -> [f64; 3] {
    let (azimuth, elevation) = (CAMERA.0.to_radians(), CAMERA.1.to_radians());
    [
        azimuth.cos() * elevation.cos(),
        azimuth.sin() * elevation.cos(),
        elevation.sin(),
    ]
}

/// Camera of the gradient scenes: azimuth -60° and elevation 30°, the default view of
/// Matplotlib 3-D axes, so both implementations show a run from the same side.
fn scene_camera(names: &[String]) -> Camera3d {
    Camera3d {
        azimuth: CAMERA.0,
        elevation: CAMERA.1,
        axis_labels: [names[0].clone(), names[1].clone(), names[2].clone()],
        ..Camera3d::default()
    }
}

/// Return the legend entry of the end of the shown step: a dark disk, in both panels.
fn step_end_entry() -> crate::frame::LegendEntry {
    entry(
        "step end",
        Handle::Marker {
            color: NEUTRAL_COLOR,
            shape: Shape::Circle,
        },
    )
}

/// Return the legend entry of a start marker: an open circle, as in the two-variable view.
fn start_entry(text: &str) -> crate::frame::LegendEntry {
    entry(
        text,
        Handle::OpenShapeMarker {
            edge: NEUTRAL_COLOR,
            shape: OpenShape::Circle,
            dash: None,
            radius: START_RING.0,
            width: START_RING.1,
        },
    )
}

/// Return the legend entry of the final design: an open diamond, as in the two-variable view.
/// An animation frame before the last draws no final design, so its entry is faded: grey text
/// with the contrast ratio of the faded Python entries (about 4.7:1 on white) and a light
/// outline.
fn final_entry(animated: bool, shown: bool) -> crate::frame::LegendEntry {
    let text = final_label(animated);
    if shown {
        return entry(
            &text,
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
                dash: None,
                radius: FINAL_DIAMOND.0,
                width: FINAL_DIAMOND.1,
            },
        );
    }
    crate::frame::LegendEntry {
        text: format!("<tspan fill=\"#737373\">{}</tspan>", crate::escape(&text)),
        handle: Handle::OpenShapeMarker {
            edge: [196, 196, 196],
            shape: OpenShape::Diamond,
            dash: None,
            radius: FINAL_DIAMOND.0,
            width: FINAL_DIAMOND.1,
        },
    }
}

/// Add an open circle to a scene: a dark disk with a white disk on top. Scene markers are filled,
/// and the stable depth order draws the second disk of one position after the first.
fn push_open_circle(scene: &mut Scene3d, position: [f64; 3]) {
    scene.points.push(Point3d {
        position,
        color: NEUTRAL_COLOR,
        radius: 5.5,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    });
    scene.points.push(Point3d {
        position,
        color: [255, 255, 255],
        radius: 4.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Mark,
    });
}

/// Add an open diamond around `position` to a scene: four segments in the screen plane of
/// [`scene_camera`], with a half diagonal of `size` data units. The scenes keep the relative
/// physical lengths, so the diamond is square on the screen.
fn push_diamond(scene: &mut Scene3d, position: [f64; 3], size: f64) {
    let (azimuth, elevation) = (CAMERA.0.to_radians(), CAMERA.1.to_radians());
    // Screen right and screen up of the camera, in data coordinates.
    let right = [-azimuth.sin(), azimuth.cos(), 0.0];
    let up = [
        -elevation.sin() * azimuth.cos(),
        -elevation.sin() * azimuth.sin(),
        elevation.cos(),
    ];
    let corner = |axis: [f64; 3], sign: f64| -> [f64; 3] {
        std::array::from_fn(|c| position[c] + sign * size * axis[c])
    };
    let corners = [
        corner(right, 1.0),
        corner(up, 1.0),
        corner(right, -1.0),
        corner(up, -1.0),
    ];
    for index in 0..4 {
        scene.lines.push(Line3d {
            points: [corners[index], corners[(index + 1) % 4]],
            color: NEUTRAL_COLOR,
            width: 1.4,
            pattern: LinePattern::Solid,
            opacity: 1.0,
            layer: LineLayer::Data,
        });
    }
}

/// Return the first three coordinates of a design as a scene position.
fn position(values: ArrayView1<'_, f64>) -> [f64; 3] {
    [values[0], values[1], values[2]]
}

/// Draw the local panel of a three-variable run: the local view of step `k` in its cubic window.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, names, frame geometry, frame, legend title, frame kind, figure options, and size are distinct panel inputs."
)]
fn local_scene(
    data: &GradientProgressData<'_>,
    options: &GradientProgressOptions,
    names: &[String],
    geometry: &FrameGeometry,
    k: usize,
    note: &str,
    animated: bool,
    figure: &FigureOptions,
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
        opacity: 1.0,
        layer: LineLayer::Reference,
    });
    let (mut plotted, mut skipped) = (2usize, 0usize);
    // Each arrow name has the color of its arrow and the tick-label size, without a chip.
    let mut label_styles = Vec::new();
    // The gradient shaft is short-dashed, as in the two-variable view. The dash applies on the
    // screen, after projection, so the dashes and gaps keep their length in every view direction.
    let mut line_dashes = Vec::new();
    for (index, (name, color, dashed)) in
        [("∇$f$", item_color(3), true), ("$d$", item_color(0), false)]
            .into_iter()
            .enumerate()
    {
        let Some(tip) = &geometry.tips[index] else {
            skipped += 1;
            continue;
        };
        let delta: [f64; 3] = std::array::from_fn(|c| tip[c] - start[c]);
        // A head of 8 % of the half-width is about as long as the 10-pixel heads of the
        // two-variable view on the default panel.
        let head = 0.08 * geometry.half;
        if !push_arrow_3d(&mut scene, start, delta, color, toward_viewer(), head) {
            continue;
        }
        if dashed {
            line_dashes.resize(scene.lines.len() - 1, None);
            line_dashes.push(Some(GRADIENT_SHAFT_DASH));
        }
        plotted += 1;
        // The name sits past the tip along the arrow, moved inside the cube.
        let label: [f64; 3] =
            std::array::from_fn(|c| (tip[c] + 0.3 * delta[c]).clamp(low[c], high[c]));
        scene.labels.push(Label3d {
            position: label,
            text: name.into(),
        });
        label_styles.push(crate::scene::SceneLabelStyle {
            font_size: figure.text().axes,
            color,
            chip: false,
            node_number: false,
        });
    }
    let last = k + 1 == data.steps.len();
    if last {
        push_diamond(&mut scene, end, 0.12 * geometry.half);
    }
    push_open_circle(&mut scene, start);
    scene.points.push(Point3d {
        position: end,
        color: NEUTRAL_COLOR,
        radius: 4.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    });
    let mut legend = vec![start_entry("step start")];
    if options.arrow_scale.is_some() {
        legend.push(entry(
            "step",
            Handle::PatternLine {
                color: NEUTRAL_COLOR,
                width: 1.0,
                dash: LinePattern::Dashed.dash_array(1.0),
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
                dash: Some(GRADIENT_SHAFT_DASH),
            },
        ),
        entry(
            "search direction",
            Handle::VectorArrow {
                color: item_color(0),
                dash: None,
            },
        ),
        final_entry(animated, last),
    ]);
    render(
        &scene,
        names,
        legend,
        label_styles,
        line_dashes,
        &format!("\n{note}"),
        figure,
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
    figure: &FigureOptions,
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
            opacity: 1.0,
            layer: LineLayer::Data,
        });
    }
    let stride = landmark_stride(rows);
    let last = k + 1 == data.steps.len();
    if last {
        let span = full
            .iter()
            .map(|(low, high)| high - low)
            .fold(0.0, f64::max);
        push_diamond(&mut scene, path[revealed - 1], 0.035 * span);
    }
    for row in (stride..revealed).step_by(stride) {
        scene.points.push(Point3d {
            position: path[row],
            color: BLUE,
            radius: 3.6,
            opacity: 1.0,
            marker: SceneMarker::Disc,
            role: PointRole::Design,
        });
    }
    push_open_circle(&mut scene, path[0]);
    // The step end of the local panel, so the current step can be found on the path.
    scene.points.push(Point3d {
        position: path[revealed - 1],
        color: NEUTRAL_COLOR,
        radius: 4.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    });
    let mut legend = vec![entry(
        "design path",
        Handle::Line {
            color: BLUE,
            width: 1.4,
            dash: None,
            marker: None,
            open: false,
        },
    )];
    legend.push(start_entry("start"));
    legend.push(entry(
        &landmark_label(stride),
        Handle::Marker {
            color: BLUE,
            shape: Shape::Circle,
        },
    ));
    legend.push(step_end_entry());
    legend.push(final_entry(animated, last));
    // The heading names the panel, as in the two-variable view.
    render(
        &scene,
        names,
        legend,
        Vec::new(),
        Vec::new(),
        "
whole design space",
        figure,
        size,
        revealed,
        0,
    )
}

/// Render one gradient scene with [`scene_camera`] and the given legend, label styles, line dashes
/// (see `SceneRenderExtras::line_dashes`), note, and counts.
#[allow(
    clippy::too_many_arguments,
    reason = "Scene, names, legend, label styles, line dashes, note, figure options, size, and both counts are distinct panel inputs."
)]
fn render(
    scene: &Scene3d,
    names: &[String],
    legend: Vec<crate::frame::LegendEntry>,
    label_styles: Vec<crate::scene::SceneLabelStyle>,
    line_dashes: Vec<Option<&'static str>>,
    note: &str,
    figure: &FigureOptions,
    size: (u32, u32),
    plotted: usize,
    skipped: usize,
) -> Result<SvgPlot> {
    let camera = scene_camera(names);
    let (panel, panel_axes) = panel_options(figure, size, ("", ""), (None, None));
    let mut svg = crate::scene::render_scene(
        scene,
        &camera,
        &panel,
        &panel_axes,
        crate::scene::SceneRenderExtras {
            legend,
            extra_note: note.to_string(),
            // The figure writes one count note for all panels.
            count_note: Some(String::new()),
            label_styles,
            line_dashes,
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
