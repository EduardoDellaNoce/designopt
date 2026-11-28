// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sampled curve and surface primitives, supplied convex hull facets, and the product mesh of an
//! xy component region and a z interval, for numerical geometry displays.

use crate::diagnostic::{DiagnosticExtras, diagnostic_layout};
use crate::style::BLUE;
use crate::{
    CoordinateOrder, FieldLimits, Line3d, LinePattern, PlotOptions, Result, Scene3d, Series2d,
    SeriesStyle, SvgPlot, Triangle3d, invalid,
};
use ndarray::{Array2, ArrayView1, ArrayView2};

/// Color, face opacity, and edge width of a three-dimensional box drawn by [`box_scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoxSceneStyle {
    /// Edge and face color.
    pub color: [u8; 3],
    /// Face opacity in `[0, 1]`. Zero draws the twelve edges only.
    pub alpha: f64,
    /// Edge width in pixels, finite within `(0, 32]` (the limit of [`Line3d`]).
    pub line_width: f64,
}

impl Default for BoxSceneStyle {
    /// Blue edges ([`crate::style::BLUE`]) of width 2 and transparent faces, the DesignOptPy
    /// `plot_box` defaults.
    fn default() -> Self {
        Self {
            color: BLUE,
            alpha: 0.0,
            line_width: 2.0,
        }
    }
}

/// The six faces of a box as corner indices. Corner `k` takes the upper bound of the first,
/// second, and third displayed coordinate when bit 2, 1, and 0 of `k` is set (product order
/// `(x, y, z)`), the order of the DesignOptPy `plot_box` faces.
const BOX_FACES: [[usize; 4]; 6] = [
    [0, 1, 3, 2],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
];

/// Build the scene of a three-dimensional box: its twelve edges and, with an opacity above zero,
/// its six faces.
///
/// Inputs: `lower` and `upper` bounds of equal length, at least three, finite, with
/// `lower[i] <= upper[i]`; `dimensions` selects three distinct zero-based coordinates to display
/// (`None` selects `[0, 1, 2]`); `style` gives the color, the face opacity, and the edge width.
/// Equal bounds are allowed: they give zero-length edges and flat faces, which are kept.
///
/// Output: a scene with 12 solid [`Line3d`] edges in `style.color` and width `style.line_width`
/// and, when `style.alpha > 0`, 12 [`Triangle3d`] (two per face) in `style.color` at opacity
/// `style.alpha`. A fully transparent face draws nothing, so no triangle is added for it. The
/// corners are `lower + (upper - lower) * unit corner` in product order of the displayed
/// coordinates. The scene has no labels and no legend; the caller adds a
/// [`crate::SceneLegendEntry`], renders it with [`crate::scene3d_svg`], or appends its primitives to
/// another scene, such as a candidate slice scene.
///
/// One and two coordinates: [`crate::intervals_svg`] draws boxes as interval rows,
/// [`crate::boxes_svg`] as rectangles, and [`crate::BoxOverlay`] adds a box to a scatter.
///
/// Errors (`InvalidInput`): fewer than three coordinates or bounds of unequal length; nonfinite or
/// reversed bounds; repeated or out-of-range `dimensions`; `alpha` outside `[0, 1]`; `line_width`
/// not finite or outside `(0, 32]`.
pub fn box_scene(
    lower: &[f64],
    upper: &[f64],
    dimensions: Option<[usize; 3]>,
    style: &BoxSceneStyle,
) -> Result<Scene3d> {
    if lower.len() != upper.len() || lower.len() < 3 {
        return Err(invalid("box_scene needs at least three coordinates"));
    }
    if lower
        .iter()
        .zip(upper)
        .any(|(low, high)| !low.is_finite() || !high.is_finite() || low > high)
    {
        return Err(invalid(
            "box must contain finite ordered lower and upper bounds",
        ));
    }
    let selected = dimensions.unwrap_or([0, 1, 2]);
    if selected.iter().any(|&index| index >= lower.len())
        || selected[0] == selected[1]
        || selected[0] == selected[2]
        || selected[1] == selected[2]
    {
        return Err(invalid("dimensions must contain unique valid box indices"));
    }
    if !style.alpha.is_finite() || !(0.0..=1.0).contains(&style.alpha) {
        return Err(invalid("alpha must be between zero and one"));
    }
    if !style.line_width.is_finite() || style.line_width <= 0.0 || style.line_width > 32.0 {
        return Err(invalid("line_width must be finite and within (0, 32]"));
    }
    // Corner k takes the upper bound of displayed coordinate j when bit (2 - j) of k is set.
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|k| {
            std::array::from_fn(|j| {
                let index = selected[j];
                if (k >> (2 - j)) & 1 == 1 {
                    upper[index]
                } else {
                    lower[index]
                }
            })
        })
        .collect();
    let mut scene = Scene3d::default();
    // Each edge joins two corners that differ in exactly one coordinate bit.
    for k in 0..8usize {
        for bit in [4usize, 2, 1] {
            if k & bit == 0 {
                scene.lines.push(Line3d {
                    points: [corners[k], corners[k | bit]],
                    color: style.color,
                    width: style.line_width,
                    pattern: LinePattern::Solid,
                });
            }
        }
    }
    if style.alpha > 0.0 {
        for [a, b, c, d] in BOX_FACES {
            for triangle in [[a, b, c], [a, c, d]] {
                scene.triangles.push(Triangle3d {
                    points: triangle.map(|corner| corners[corner]),
                    color: style.color,
                    opacity: style.alpha,
                    closed_surface: false,
                });
            }
        }
    }
    Ok(scene)
}

/// Draw a rotated ellipse, including a circle when both radii are equal.
/// Center and rotation are finite; radii are finite and nonnegative. At least eight segments are required.
/// Polygon chords approximate the curve. Segment count controls display resolution, without a model error guarantee.
/// Both screen axes use one scale, so a circle looks round.
pub fn ellipse_svg(
    center: [f64; 2],
    radii: [f64; 2],
    rotation_degrees: f64,
    segments: usize,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if center.iter().any(|v| !v.is_finite())
        || radii.iter().any(|v| !v.is_finite() || *v < 0.0)
        || !rotation_degrees.is_finite()
        || segments < 8
        || segments >= options.max_points
    {
        return Err(invalid(
            "ellipse needs finite geometry and eight to max_points-1 segments",
        ));
    }
    let angle = rotation_degrees.rem_euclid(360.0).to_radians();
    let (c, s) = (angle.cos(), angle.sin());
    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..segments {
        let t = std::f64::consts::TAU * i as f64 / segments as f64;
        let (x, y) = (radii[0] * t.cos(), radii[1] * t.sin());
        let p = [center[0] + c * x - s * y, center[1] + s * x + c * y];
        if p.iter().any(|v| !v.is_finite()) {
            return Err(invalid("ellipse coordinates overflowed"));
        }
        points.push(p);
    }
    points.push(points[0]);
    diagnostic_layout(
        &[Series2d {
            label: String::new(),
            points,
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        }],
        &[],
        &[],
        options,
        &DiagnosticExtras {
            equal_aspect: true,
            // One closed curve, however many chords: a full-weight line.
            line_width: Some(1.8),
            items: "vertices",
            gap_marks: false,
            ..DiagnosticExtras::default()
        },
    )
}

/// Check the inputs of a hull figure: finite points of `coordinates` columns and nonempty facets of that width
/// whose indices select point rows. Return the facet count. The figure draws supplied geometry only, so this
/// check does not test whether the facets form a hull.
fn hull_facet_count(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
) -> Result<usize> {
    if points.iter().any(|value| !value.is_finite()) {
        return Err(invalid("hull points must be finite"));
    }
    if facet_indices.nrows() == 0 || facet_indices.ncols() != points.ncols() {
        return Err(invalid(
            "hull facets need at least one facet with one point index per coordinate",
        ));
    }
    if facet_indices.iter().any(|&index| index >= points.nrows()) {
        return Err(invalid("a hull facet index lies outside the point rows"));
    }
    Ok(facet_indices.nrows())
}

/// Draw the supplied facets of a convex hull in one or two coordinates.
///
/// Inputs: `points` with one finite point per row and one or two columns; `facet_indices` with one facet per row,
/// one zero-based point row per coordinate, and at least one facet, such as the facets of
/// `designopt_regions::compute_convex_hull`; and the plot options. Output: an SVG whose `plotted` count is the
/// number of facet rows and whose `skipped` count is zero.
/// The figure draws the supplied geometry. It does not compute, check, or repair a hull.
///
/// One coordinate: a horizontal segment at `y = 0` from the smallest to the largest indexed value, with a
/// marker at each end. The vertical axis carries no data, so it spans `[-1, 1]` unless `y_limits` is given, and
/// the two axes keep their own scales. Two coordinates: each facet (an edge) is one separate solid segment, so the
/// facet order cannot create diagonal chords. Both axes use one scale, as for every geometry view, and
/// `PlotOptions::equal_aspect` does not apply. The line is 1.8 pixels wide in `style::BLUE`, the first item
/// color, which carries no good or bad meaning; no legend entry is drawn. The count note names the facets.
/// Errors: invalid options, nonfinite points, no facet, a facet width other than the coordinate count, an index
/// outside the points, more than `max_points / 2` facets, or three or more coordinates (use
/// [`convex_hull_scene`]).
pub fn convex_hull_svg(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if points.ncols() >= 3 {
        return Err(invalid(
            "convex_hull_svg draws one or two coordinates; use convex_hull_scene for three",
        ));
    }
    let facets = hull_facet_count(points, facet_indices)?;
    if facets > options.max_points / 2 {
        return Err(invalid("hull facets exceed the plot point limit"));
    }
    let mut expanded = options.clone();
    let mut extras = DiagnosticExtras {
        line_width: Some(1.8),
        items: "records",
        gap_marks: false,
        ..DiagnosticExtras::default()
    };
    let series = if points.ncols() == 1 {
        let (low, high) = facet_indices
            .iter()
            .map(|&index| points[[index, 0]])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        // The vertical axis carries no data unit, so it keeps a fixed range and its own scale.
        expanded.y_limits = options.y_limits.or(Some((-1.0, 1.0)));
        Series2d {
            label: String::new(),
            points: vec![[low, 0.0], [high, 0.0]],
            color: BLUE,
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
            dashed: false,
        }
    } else {
        // One record per endpoint and one `[NaN, NaN]` separator per facet, so each edge is a separate segment.
        // Separators are rendering control records, so the point limit grows by one record per facet.
        let mut records = Vec::with_capacity(3 * facets);
        for facet in facet_indices.rows() {
            for &index in facet {
                records.push([points[[index, 0]], points[[index, 1]]]);
            }
            records.push([f64::NAN, f64::NAN]);
        }
        expanded.max_points = options
            .max_points
            .checked_add(facets)
            .ok_or_else(|| invalid("hull size overflow"))?;
        extras.equal_aspect = true;
        Series2d {
            label: String::new(),
            points: records,
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        }
    };
    let mut plot = diagnostic_layout(&[series], &[], &[], &expanded, &extras)?;
    // The layout counts endpoint records and separators. The figure reports facets instead.
    plot.svg = plot.svg.replace(
        &crate::frame::count_note("records", plot.plotted, plot.skipped),
        &crate::frame::count_note("facets", facets, 0),
    );
    plot.plotted = facets;
    plot.skipped = 0;
    Ok(plot)
}

/// Convert the supplied triangular facets of a three-dimensional convex hull to a scene.
///
/// Inputs: `points` with one finite point per row and three columns, and `facet_indices` with one facet per row,
/// three zero-based point rows per facet, and at least one facet, such as the facets of
/// `designopt_regions::compute_convex_hull` or the faces of [`component_product_mesh`]. Output: a scene with one [`Triangle3d`] per facet, in
/// `style::BLUE` at opacity 0.15, and no lines. Front and back faces overlap, so the view shows about twice that
/// opacity, and points inside the hull stay visible. Render it with [`crate::scene3d_svg`].
/// The scene holds the supplied geometry. It does not compute, check, or repair a hull.
/// Errors: points that are not finite or not three columns, no facet, a facet width other than three, or an
/// index outside the points.
pub fn convex_hull_scene(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
) -> Result<Scene3d> {
    if points.ncols() != 3 {
        return Err(invalid(
            "convex_hull_scene draws three coordinates; use convex_hull_svg for one or two",
        ));
    }
    hull_facet_count(points, facet_indices)?;
    let mut scene = Scene3d::default();
    for facet in facet_indices.rows() {
        let vertex = |k: usize| std::array::from_fn(|j| points[[facet[k], j]]);
        scene.triangles.push(Triangle3d {
            points: [vertex(0), vertex(1), vertex(2)],
            color: BLUE,
            opacity: 0.15,
            closed_surface: false,
        });
    }
    Ok(scene)
}

/// Display mesh of the product of a two-variable (xy) component region and a one-variable (z)
/// interval, as [`component_product_mesh`] returns it.
///
/// A product exists only when both projections have accepted evidence. Therefore
/// [`ComponentProductMesh::has_definition`] derives from `projection_defined` and cannot disagree
/// with it. DesignOptPy has the same record, `designoptpy.sso.plotting.ComponentProductMesh`.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentProductMesh {
    /// Two rows per accepted xy sample, in input order: row `2k` holds the accepted xy sample `k`
    /// at the smallest accepted z value, and row `2k + 1` holds it at the largest. Duplicate and
    /// interior samples keep their rows. Shape `(2 * n_accepted_xy, 3)`; `(0, 3)` without a
    /// definition.
    pub vertices: Array2<f64>,
    /// Outward-oriented triangles as zero-based rows of `vertices`, shape `(n_faces, 3)`. The shape
    /// is `(0, 3)` unless `product_dimension == Some(3)`.
    pub faces: Array2<usize>,
    /// `[xy has an accepted sample, z has an accepted sample]`. Each flag is independent of the
    /// other.
    pub projection_defined: [bool; 2],
    /// Affine dimension of the sampled product: 0 a point, 1 a line, 2 a plane, 3 a solid. `None`
    /// without a definition, or when the orientation arithmetic leaves the `f64` range
    /// (unavailable). It is never zero for "unavailable".
    pub product_dimension: Option<usize>,
}

impl ComponentProductMesh {
    /// Return true when both projections are defined, so a product exists.
    ///
    /// Input: none. Output: `projection_defined[0] && projection_defined[1]`.
    pub fn has_definition(&self) -> bool {
        self.projection_defined[0] && self.projection_defined[1]
    }
}

/// Build the closed display surface of an xy component region times a z component interval.
///
/// The function keeps the accepted xy samples of a two-variable component (the xy plane) and the
/// accepted z samples of a one-variable component (the z axis). It extrudes every accepted xy
/// sample between the smallest and the largest accepted z value. Then it closes the extruded points
/// with the triangles of a prism over their two-dimensional convex hull. DesignOptPy has the same
/// function, `designoptpy.sso.plotting.component_product_mesh`, and both give the same output.
///
/// Inputs: `xy_samples`, one xy sample per row in exactly two columns; `xy_inside`, one label per
/// xy row, where `true` accepts the row; `z_samples`, one z sample per row in exactly one column;
/// and `z_inside`, one label per z row. Every sample value must be finite, also in a rejected row.
/// Zero rows are allowed. The inputs are the definition samples of the two candidate regions and
/// their labels.
///
/// Output: a [`ComponentProductMesh`]. `vertices` has two rows per accepted xy sample in input
/// order: row `2k` at the smallest and row `2k + 1` at the largest accepted z value. Duplicate and
/// interior samples keep their rows. `faces` holds outward-oriented triangles in this order: the
/// bottom cap (normal `-z`), the top cap (normal `+z`), then two side triangles per hull edge.
/// `projection_defined` holds the two independent flags, [`ComponentProductMesh::has_definition`]
/// is true when both hold, and `product_dimension` names the outcome.
///
/// Errors (`InvalidInput`), checked in this order, with the DesignOptPy texts:
/// - "xy_samples must be a finite matrix with two columns": `xy_samples` does not have exactly two
///   columns, or holds a nonfinite value;
/// - "xy_inside must hold one binary label per xy sample": the length of `xy_inside` is not the xy
///   row count;
/// - "z_samples must be a finite matrix with one column": `z_samples` does not have exactly one
///   column, or holds a nonfinite value;
/// - "z_inside must hold one binary label per z sample": the length of `z_inside` is not the z row
///   count.
///
/// Behavior: the result has one of four outcomes.
/// - No definition: one of the two components has no accepted sample. `vertices` and `faces` are
///   empty `(0, 3)`, and `product_dimension` is `None`. The flag of the other component keeps its
///   value: one missing component does not erase the other projection.
/// - Lower dimension: the accepted xy samples are one point or lie on one line, or all accepted z
///   values are equal. The product is a point (0), a line (1), or a plane (2). `vertices` holds
///   the extruded samples, and `faces` is empty.
/// - Unavailable orientation: an orientation value of the hull computation is not finite.
///   `product_dimension` is `None`, `faces` is empty, and `vertices` is kept.
/// - Closed surface: `product_dimension` is `Some(3)`, and `faces` holds `4h - 4` triangles for
///   `h` hull vertices.
///
/// Algorithm: Andrew's monotone chain finds the convex hull, the smallest convex polygon that
/// holds the accepted xy samples (A. M. Andrew, 1979). It sorts the accepted rows by
/// `(x, y, row index)` and keeps the first row of each run of equal points (`-0.0` equals `0.0`).
/// Then it builds a lower and an upper chain. Each chain drops its last point while the orientation
/// value `cross(o, a, b) = (a_x - o_x) (b_y - o_y) - (a_y - o_y) (b_x - o_x)` of its last two
/// points and the next point is not positive. The hull lists its vertices counterclockwise (seen
/// from `+z`) from the lexicographically smallest point. Points on a hull edge and interior points
/// are not hull vertices. The xy dimension is 0 for one distinct point, 1 for two distinct points
/// or for collinear points, and 2 otherwise. `product_dimension` adds 1 when the largest accepted
/// z value exceeds the smallest.
///
/// Theory: the product of a convex polygon and an interval is a prism. The convex hull of the
/// extruded vertices equals the convex hull of the accepted xy samples times `[z_low, z_high]`, so
/// the prism faces enclose it. Every directed face edge occurs once and its reverse once, so the
/// surface is closed and consistently oriented. By the divergence theorem, the sum of
/// `a . (b x c) / 6` over the outward triangles `(a, b, c)` is the enclosed volume: the hull area
/// times `z_high - z_low`. A point, a line, or a plane spans no volume, so it has no closed
/// surface. Its affine dimension names that case.
///
/// Numeric domain: finite coordinates. The orientation value is one `f64` expression, evaluated in
/// the order written above without fused multiply-add, as in DesignOptPy. Coordinates with absolute
/// values up to `1e153` always give finite orientation values: each difference is at most `2e153`,
/// each product at most `4e306`, and their difference at most `8e306`, below the `f64` maximum of
/// about `1.8e308`. Larger coordinates can give `product_dimension = None`. The function reports
/// that case as unavailable and never guesses a dimension. The orientation test has no tolerance:
/// it is the sign of one `f64` expression. Nearly collinear samples therefore form a polygon when
/// their computed orientation value is positive, and the surface is then a thin prism. The
/// dimension is the dimension of the computed hull, not a rank with a tolerance.
///
/// Limits: the surface is a sample envelope for display. It does not certify that a design inside
/// it is good. For a convex xy region, such as a planar-trimming region, the hull of its accepted
/// samples lies inside the region. The surface then covers no point outside the region, but it can
/// cover less than the region. For a nonconvex region, the hull can cover more than the region, for
/// example the removed corners of a corner-removal region. The two-dimensional view
/// [`crate::candidate_slice_svg`] shows the region shape from its membership test on a grid. The
/// vertices hold every accepted sample, so memory grows with the accepted xy count.
///
/// Rendering: [`convex_hull_scene`] turns the faces into a scene. It draws the supplied triangles
/// and computes no hull. It needs at least one facet, so render only a mesh with faces:
///
/// ```
/// use designopt_plotting::style::item_color;
/// use designopt_plotting::{
///     Camera3d, PlotOptions, component_product_mesh, convex_hull_scene, scene3d_svg,
/// };
/// use ndarray::array;
///
/// // A rectangle of accepted xy samples with one rejected outlier, and the z interval [-3, 3].
/// let xy_samples = array![[-1.0, -2.0], [1.0, -2.0], [1.0, 2.0], [-1.0, 2.0], [100.0, 100.0]];
/// let xy_inside = array![true, true, true, true, false];
/// let z_samples = array![[-3.0], [3.0], [100.0]];
/// let z_inside = array![true, true, false];
/// let mesh = component_product_mesh(
///     xy_samples.view(),
///     xy_inside.view(),
///     z_samples.view(),
///     z_inside.view(),
/// )?;
/// assert!(mesh.has_definition());
/// assert_eq!(mesh.product_dimension, Some(3));
/// if mesh.faces.nrows() > 0 {
///     let mut scene = convex_hull_scene(mesh.vertices.view(), mesh.faces.view())?;
///     // The color of the first method, which carries no good or bad meaning.
///     for triangle in &mut scene.triangles {
///         triangle.color = item_color(0);
///         triangle.opacity = 0.2;
///     }
///     let plot = scene3d_svg(&scene, &Camera3d::default(), &PlotOptions::default())?;
///     assert_eq!(scene.triangles.len(), 12);
///     assert!(plot.svg.starts_with("<svg"));
/// }
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn component_product_mesh(
    xy_samples: ArrayView2<'_, f64>,
    xy_inside: ArrayView1<'_, bool>,
    z_samples: ArrayView2<'_, f64>,
    z_inside: ArrayView1<'_, bool>,
) -> Result<ComponentProductMesh> {
    if xy_samples.ncols() != 2 || xy_samples.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "xy_samples must be a finite matrix with two columns",
        ));
    }
    if xy_inside.len() != xy_samples.nrows() {
        return Err(invalid(
            "xy_inside must hold one binary label per xy sample",
        ));
    }
    if z_samples.ncols() != 1 || z_samples.iter().any(|value| !value.is_finite()) {
        return Err(invalid("z_samples must be a finite matrix with one column"));
    }
    if z_inside.len() != z_samples.nrows() {
        return Err(invalid("z_inside must hold one binary label per z sample"));
    }

    // Step 1: keep the accepted rows in input order.
    let accepted_xy: Vec<[f64; 2]> = xy_samples
        .rows()
        .into_iter()
        .zip(xy_inside)
        .filter(|&(_, &inside)| inside)
        .map(|(row, _)| [row[0], row[1]])
        .collect();
    let accepted_z: Vec<f64> = z_samples
        .column(0)
        .iter()
        .zip(z_inside)
        .filter(|&(_, &inside)| inside)
        .map(|(&z, _)| z)
        .collect();

    // Step 2: each projection is defined by its own accepted evidence.
    let projection_defined = [!accepted_xy.is_empty(), !accepted_z.is_empty()];
    let empty_faces = Array2::<usize>::zeros((0, 3));

    // Step 3: without both projections, no product exists.
    if !(projection_defined[0] && projection_defined[1]) {
        return Ok(ComponentProductMesh {
            vertices: Array2::zeros((0, 3)),
            faces: empty_faces,
            projection_defined,
            product_dimension: None,
        });
    }

    // Step 4: extrude every accepted xy sample to the two ends of the accepted z range.
    let z_low = accepted_z.iter().copied().fold(f64::INFINITY, f64::min);
    let z_high = accepted_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut rows = Vec::with_capacity(2 * accepted_xy.len());
    for &[x, y] in &accepted_xy {
        rows.push([x, y, z_low]);
        rows.push([x, y, z_high]);
    }
    let vertices = Array2::from(rows);

    // Step 5: two-dimensional convex hull of the accepted xy samples by Andrew's monotone chain.
    let Some(hull) = monotone_chain_hull(&accepted_xy) else {
        // Overflowed orientation: the hull and the dimension are unavailable.
        return Ok(ComponentProductMesh {
            vertices,
            faces: empty_faces,
            projection_defined,
            product_dimension: None,
        });
    };
    // One hull index is a point. Two are a segment: two distinct points, or collinear points.
    let xy_dimension = match hull.len() {
        1 => 0,
        2 => 1,
        _ => 2,
    };

    // Step 6: the z range adds one dimension when it has a positive length.
    let product_dimension = xy_dimension + usize::from(z_high > z_low);

    // Step 7: a solid gets the closed prism surface, every triangle oriented outward.
    let mut faces: Vec<[usize; 3]> = Vec::new();
    if product_dimension == 3 {
        let count = hull.len();
        for i in 1..count - 1 {
            faces.push([2 * hull[0], 2 * hull[i + 1], 2 * hull[i]]); // bottom cap, normal -z
        }
        for i in 1..count - 1 {
            faces.push([2 * hull[0] + 1, 2 * hull[i] + 1, 2 * hull[i + 1] + 1]); // top cap, +z
        }
        for i in 0..count {
            let j = (i + 1) % count;
            faces.push([2 * hull[i], 2 * hull[j], 2 * hull[j] + 1]); // side wall
            faces.push([2 * hull[i], 2 * hull[j] + 1, 2 * hull[i] + 1]);
        }
    }
    Ok(ComponentProductMesh {
        vertices,
        // A list of three-index rows; an empty list gives the shape (0, 3).
        faces: Array2::from(faces),
        projection_defined,
        product_dimension: Some(product_dimension),
    })
}

/// Return the convex hull of plane points by Andrew's monotone chain.
///
/// Input: at least one point, every coordinate finite ([`component_product_mesh`] checks this).
/// Output: zero-based indices into `points`, or `None` when an orientation value is not finite
/// (overflow), so the hull is unavailable.
/// - Fewer than three distinct points: the distinct points in sorted order, one index for a point
///   and two for a segment. No orientation value is computed.
/// - Otherwise: the hull vertices counterclockwise from the lexicographically smallest point.
///   Collinear points give the two end points.
///
/// Steps: sort the indices by `(x, y, index)` with `partial_cmp`, so `-0.0` equals `0.0` (unlike
/// `f64::total_cmp`). Remove equal points: the first accepted row of equal points represents them
/// in both chains. Build the lower chain over that list and the upper chain over the same list
/// reversed. Each chain drops its last index while the orientation value of its last two points and
/// the next point is not positive. Stop at the first nonfinite orientation value, before its sign
/// test. The hull is each chain without its last index (which starts the other chain).
fn monotone_chain_hull(points: &[[f64; 2]]) -> Option<Vec<usize>> {
    let mut ordered: Vec<usize> = (0..points.len()).collect();
    ordered.sort_by(|&a, &b| {
        let (p, q) = (points[a], points[b]);
        let order = |u: f64, v: f64| u.partial_cmp(&v).expect("finite coordinates are ordered");
        order(p[0], q[0]).then(order(p[1], q[1])).then(a.cmp(&b))
    });
    let mut distinct: Vec<usize> = Vec::with_capacity(ordered.len());
    for k in ordered {
        // Equal points sort next to each other; the first accepted row of equal points represents
        // them in both chains.
        if distinct
            .last()
            .is_none_or(|&last| points[last] != points[k])
        {
            distinct.push(k);
        }
    }
    if distinct.len() < 3 {
        return Some(distinct);
    }
    // Orientation value: twice the signed area of the triangle (o, a, b). It is positive for a
    // counterclockwise turn, zero for collinear points, and possibly not finite after overflow.
    let cross = |o: usize, a: usize, b: usize| {
        let (o, a, b) = (points[o], points[a], points[b]);
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let reversed: Vec<usize> = distinct.iter().rev().copied().collect();
    let mut hull = Vec::with_capacity(distinct.len());
    for sequence in [&distinct, &reversed] {
        let mut chain: Vec<usize> = Vec::with_capacity(sequence.len());
        for &k in sequence {
            while chain.len() >= 2 {
                let turn = cross(chain[chain.len() - 2], chain[chain.len() - 1], k);
                if !turn.is_finite() {
                    return None;
                }
                if turn > 0.0 {
                    break;
                }
                chain.pop();
            }
            chain.push(k);
        }
        // The last index of one chain is the first index of the other chain.
        chain.pop();
        hull.extend(chain);
    }
    Some(hull)
}

/// Build a triangulated ellipsoid from a center and three supplied semi-axis vectors.
/// A point is `center + axes[0]*u + axes[1]*v + axes[2]*w` for a unit-sphere `[u,v,w]`.
/// Equal orthogonal axes produce a sphere. Arbitrary finite axes allow rotation and degenerate surfaces.
/// Latitude/longitude subdivision counts are at least 2/3. Work and output obey `FieldLimits`.
/// Triangles approximate the surface. No hull, volume, or feasibility calculation is inferred.
pub fn ellipsoid_scene(
    center: [f64; 3],
    axes: [[f64; 3]; 3],
    latitude: usize,
    longitude: usize,
    limits: &FieldLimits,
) -> Result<Scene3d> {
    let nodes = latitude
        .checked_add(1)
        .and_then(|n| n.checked_mul(longitude));
    let triangles = latitude
        .checked_sub(1)
        .and_then(|n| n.checked_mul(longitude))
        .and_then(|n| n.checked_mul(2));
    if center
        .iter()
        .chain(axes.iter().flatten())
        .any(|v| !v.is_finite())
        || latitude < 2
        || longitude < 3
        || limits.max_nodes == 0
        || limits.max_primitives == 0
        || limits.max_cell_levels == 0
        || nodes.is_none_or(|n| n > limits.max_nodes)
        || triangles.is_none_or(|n| n > limits.max_primitives)
        || latitude
            .checked_mul(longitude)
            .is_none_or(|n| n > limits.max_cell_levels)
    {
        return Err(invalid(
            "ellipsoid geometry or subdivision bounds are invalid",
        ));
    }
    let mut points = Vec::with_capacity(nodes.unwrap_or(0));
    for i in 0..=latitude {
        let t = std::f64::consts::PI * i as f64 / latitude as f64;
        for j in 0..longitude {
            let a = std::f64::consts::TAU * j as f64 / longitude as f64;
            let unit = if i == 0 {
                [0.0, 0.0, 1.0]
            } else if i == latitude {
                [0.0, 0.0, -1.0]
            } else {
                [t.sin() * a.cos(), t.sin() * a.sin(), t.cos()]
            };
            let p = std::array::from_fn(|k| {
                center[k] + axes[0][k] * unit[0] + axes[1][k] * unit[1] + axes[2][k] * unit[2]
            });
            if p.iter().any(|v| !v.is_finite()) {
                return Err(invalid("ellipsoid coordinates overflowed"));
            }
            points.push(p);
        }
    }
    let mut scene = Scene3d::default();
    for i in 0..latitude {
        for j in 0..longitude {
            let a = i * longitude + j;
            let b = i * longitude + (j + 1) % longitude;
            let c = (i + 1) * longitude + (j + 1) % longitude;
            let d = (i + 1) * longitude + j;
            if i > 0 {
                scene.triangles.push(Triangle3d {
                    points: [points[a], points[b], points[d]],
                    color: BLUE,
                    opacity: 0.45,
                    closed_surface: false,
                });
            }
            if i + 1 < latitude {
                scene.triangles.push(Triangle3d {
                    points: [points[b], points[c], points[d]],
                    color: BLUE,
                    opacity: 0.45,
                    closed_surface: false,
                });
            }
        }
    }
    Ok(scene)
}
