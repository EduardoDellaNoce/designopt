//! Figures of the quadrotor product-family study (`uav_product_family`): the conversion of the study
//! results into plain plot inputs of `designopt-plotting`, and the assembly of every figure.
//!
//! Behavior: [`write_family_figures`] builds the figures of a completed study in a fixed order and
//! hands each one to a sink at once, as a [`NamedPlot`] whose name is its relative path without
//! extension. For each component, in design-column order, it draws the solution-space figure
//! `component-<k>-<name>/solution-spaces`: one tile with all products, then one tile per product.
//! Each tile shows, per product, the box solution space (dashed outline), the component solution
//! space (solid outline, light fill), and with step 4 the compensation space (dotted outline,
//! darker fill), in the product color, and the catalogue hull (black, wide, no fill). Components of
//! two coordinates use 2D tiles; components of three coordinates use 3D scenes. The cost figure
//! `component-<k>-<name>/cost-vs-number-of-designs` shows the family cost of each assignment of each
//! family search against its number of component designs, a line through the cheapest cost of each
//! number, and the component cost of the independent designs. With
//! [`FigureSelection::assignment_figures`], each assignment of each family search that had a cost
//! search gets a figure `component-<k>-<name>/<kind>/assignment-<n>`: the solution space of each
//! product in the color of its group, the catalogue hull, and per group the group bounds (dashed),
//! the start (cross), and the optimized design (circle, only with a finite cost). With step 6, the
//! run-distribution figure `component-<k>-<name>/metaheuristic-run-distributions` shows histograms of
//! the final costs, the finite-cost assignment counts (unit bins), and the run times of the GA runs,
//! with the best and median costs and the median time. With
//! [`FigureSelection::search_metric_figures`], the convergence figures of every SSO search come
//! first: for each product `p`, the views of `designopt_plotting::sso_metric_views` of its box
//! search (`product-<p>/box/<View>`), of its component search (`product-<p>/component/<View>`), and
//! with step 4 of its A-space search (`product-<p>/compensation/<View>`), and its B-space work
//! counts (`product-<p>/compensation/evaluations-per-iteration`).
//!
//! Theory: a planar region is the intersection of its envelope box and its retained cuts, so it
//! is a convex polytope. Its vertices come from a complete vertex enumeration of its planes with
//! the tolerance `1e-9` of DesignOptPy (every combination of planes, no work cap), and the planes
//! that hold three or more vertices give the drawn facets (3D); the outline (2D) orders the
//! vertices by angle. The catalogue hull is rebuilt from its facet half-spaces by
//! [`catalogue_hull_vertices`] with the same enumeration, which tolerates the coplanar facets of a
//! triangulated hull. Every region and hull is reconstructed once per call and reused by every
//! figure of the call. [`region_geometry`] states why the figures do not use
//! `PlanarRegion::convex_hull`.
//!
//! Limits:
//! - A region that spans no area (2D) or volume (3D), or whose cuts are not representable in the
//!   unit coordinates of its envelope, is not drawn. The call prints the number of regions that it
//!   leaves out.
//! - In 3D, translucent triangles of one color and one opacity render as one surface, drawn whole
//!   at the depth of its nearest point. The facet outlines stay drawn, so every region stays
//!   visible. Dashed segments (box solution spaces) are reference geometry: the renderer draws
//!   them first and those behind the center of the data box at 40 % opacity.
//! - In 3D assignment figures, a point has no marker shape, so the start of a group is a point of
//!   radius 3 pixels and its optimized design a point of radius 6 pixels, in the group color. The
//!   scene legend has no key for them: a scene key has no size, so the two keys would look the
//!   same, and a scene point key states the number of points in its color, so a neutral key would
//!   count only the points of a fifth group. The 2D figures keep the cross and circle keys.
//!
//! Colors follow the color roles of the plotting crate: products take [`PRODUCT_COLORS`] (no
//! green or red, which mean good and bad), the catalogue hull is [`HULL_COLOR`], and the legend
//! keys of the kinds of space are neutral. [`UavFigureOptions`] sets the sizes and the display
//! toggles. By default, 2D tiles are 420 x 360 pixels in three columns, 3D tiles 420 x 460 pixels
//! in two columns, the cost figure 640 x 440, an assignment figure 640 x 500, and a run-distribution
//! panel 400 x 400 pixels. `figure_size` scales every size and every text size in proportion.
//! [`UavFigureOptions::largest_figure_sizes`] computes the composed size of each figure kind without drawing it,
//! with the grid size rule of the plotting crate, so [`UavFigureOptions::validate_formats`] can reject a size that a
//! PNG copy cannot hold before the study runs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_applications::{CatalogueHull, QuadrotorCatalogues, QuadrotorComponent};
use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_plotting::style::{BLUE, CYAN, MarkerShape, NEUTRAL_COLOR, PURPLE, YELLOW};
use designopt_plotting::{
    BoxSceneStyle, Camera3d, CoordinateOrder, FigureFormat, HistogramBins, HistogramMarker, Line3d,
    LinePattern, NamedPlot, OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions, Point3d,
    ReferenceLine, Scene3d, SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle, SsoMetricOptions,
    SvgPlot, Triangle3d, box_scene, diagnostic_svg, histogram_svg, overlay_svg, png_raster_size,
    scene3d_svg, sso_metric_views, svg_grid_size, svg_grid_with_title,
};
use designopt_regions::{CandidateRegion, Region};
use designopt_sso::family::{
    CommonalityValidationResult, FamilyOptimizationCandidate, FamilyOptimizationResult,
};
use ndarray::{Array1, Array2};

use crate::sso_figures::{box_run_history, component_run_history};
use crate::uav_product_family::{
    CompensationStudy, ComponentFamilySearch, ComponentMetaheuristic, EvaluationSeries,
    IndependentDesigns, SolutionSpaceStep, component_columns,
};
use crate::uav_seed_search::UavProblem;

/// One color per product (zero-based) and per group of an assignment: the four item colors and dark grey.
/// Green and red stay reserved for good and bad designs.
pub const PRODUCT_COLORS: [[u8; 3]; 5] = [BLUE, CYAN, YELLOW, PURPLE, NEUTRAL_COLOR];

/// Color of the catalogue hull: black.
pub const HULL_COLOR: [u8; 3] = [0, 0, 0];

/// Vertex tolerance of [`catalogue_hull_vertices`] in unit coordinates of the widened box.
const VERTEX_TOLERANCE: f64 = 1e-9;

/// Smallest absolute determinant of the unit normals of a plane combination that gives a vertex.
const DETERMINANT_TOLERANCE: f64 = 1e-10;

/// Width of the product regions and boxes of the assignment figures in pixels.
const MEMBER_WIDTH: f64 = 1.4;
/// Width of the catalogue hull of the assignment figures in pixels.
const HULL_ASSIGNMENT_WIDTH: f64 = 2.1;
/// Size of the start and optimized-design markers of the 2D assignment figures in pixels.
const DESIGN_MARKER: f64 = 10.0;
/// Radius of the start point of the 3D assignment figures in pixels.
const START_RADIUS: f64 = 3.0;
/// Radius of the optimized-design point of the 3D assignment figures in pixels.
const OPTIMIZED_RADIUS: f64 = 6.0;

/// Width of the cheapest-cost lines of the cost figure in pixels.
const CHEAPEST_WIDTH: f64 = 2.8;
/// Size of the assignment markers of the cost figure in pixels.
const ASSIGNMENT_MARKER: f64 = 10.0;
/// Size of the independent-design cross of the cost figure in pixels.
const INDEPENDENT_MARKER: f64 = 14.0;

/// Each side of the box of [`catalogue_hull_vertices`] lies this many component design widths beyond the design box.
const HULL_BOX_WIDENING: f64 = 10.0;

/// Line widths of the solution-space tiles in pixels (C2 of the figure contract): box, component, compensation, hull.
const BOX_WIDTH: f64 = 2.5;
/// Width of the component solution-space outline.
const COMPONENT_WIDTH: f64 = 1.7;
/// Width of the compensation-space outline.
const COMPENSATION_WIDTH: f64 = 1.1;
/// Width of the catalogue hull in the solution-space tiles.
const HULL_TILE_WIDTH: f64 = 2.8;
/// 3D views draw facet edges at this fraction of the 2D line width.
const FACET_EDGE_SCALE: f64 = 0.3;

/// The three family searches of the study, with the shared names of DesignOptPy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyKind {
    /// The family search inside the box solution spaces (step 3).
    Box,
    /// The family search inside the component solution spaces (step 3).
    Component,
    /// The family search inside the solution-compensation spaces (step 4).
    Compensation,
}

impl FamilyKind {
    /// Every kind, in the drawing order of the figures: box, component, compensation.
    pub const ALL: [Self; 3] = [Self::Box, Self::Component, Self::Compensation];

    /// Return the shared name: `"box"`, `"component"`, or `"compensation"`. It names the figure folders.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Component => "component",
            Self::Compensation => "compensation",
        }
    }

    /// Return the kind of an exact shared name, without case folding or aliases, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "box" => Some(Self::Box),
            "component" => Some(Self::Component),
            "compensation" => Some(Self::Compensation),
            _ => None,
        }
    }

    /// Return the display name of the figures: `"Box-shaped"`, `"Component"`, or `"Component + compensation"`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Box => "Box-shaped",
            Self::Component => "Component",
            Self::Compensation => "Component + compensation",
        }
    }

    /// Return the color, the assignment marker, and the cheapest-line pattern of the kind in the cost figure:
    /// box yellow squares and a dashed line, component blue circles and a solid line, compensation purple
    /// diamonds and a dotted line.
    const fn cost_style(self) -> ([u8; 3], MarkerShape, LinePattern) {
        match self {
            Self::Box => (YELLOW, MarkerShape::Square, LinePattern::Dashed),
            Self::Component => (BLUE, MarkerShape::Circle, LinePattern::Solid),
            Self::Compensation => (PURPLE, MarkerShape::Diamond, LinePattern::Dotted),
        }
    }
}

/// Return the axis labels of one component, in its design-column order, with the units in square brackets.
///
/// motor `Kv [rpm/V]`, `Peak current [A]`, `Mass [g]`; frame `Frame size [inch]`, `Mass [g]`; esc
/// `Peak current [A]`, `Mass [g]`; battery `Capacity [mAh]`, `Discharge current [A]`, `Mass [g]`; propeller
/// `Diameter [inch]`, `Pitch [inch]`, `Mass of four [g]`. DesignOptPy uses the same labels.
pub fn axis_labels(component: QuadrotorComponent) -> &'static [&'static str] {
    match component {
        QuadrotorComponent::Motor => &["Kv [rpm/V]", "Peak current [A]", "Mass [g]"],
        QuadrotorComponent::Frame => &["Frame size [inch]", "Mass [g]"],
        QuadrotorComponent::Esc => &["Peak current [A]", "Mass [g]"],
        QuadrotorComponent::Battery => &["Capacity [mAh]", "Discharge current [A]", "Mass [g]"],
        QuadrotorComponent::Propeller => &["Diameter [inch]", "Pitch [inch]", "Mass of four [g]"],
    }
}

/// Return the lowercase name of a component, as the figure paths and titles use it: `motor`, `frame`, `esc`,
/// `battery`, or `propeller`.
fn component_name(component: QuadrotorComponent) -> String {
    format!("{component:?}").to_lowercase()
}

/// Format a number with four significant digits, as C `%.4g` and Python `f"{x:.4g}"` do.
///
/// Examples: `-0.01` gives `-0.01`, `3500000` gives `3.5e+06`, `166296115.3` gives `1.663e+08`, `12.0` gives `12`.
fn g4(value: f64) -> String {
    format_general(value, 4)
}

/// A convex polytope in the physical coordinates of one component, in the form that the figures draw.
///
/// The geometry is plain data, separate from the plot layers, so a caller can store or redraw it.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawableHull {
    /// Extreme points, one per row, in the physical component coordinates.
    pub vertices: Array2<f64>,
    /// Faces as zero-based rows of `vertices` in boundary order: one closed outline with two coordinates, one
    /// polygon per facet with three coordinates.
    pub faces: Vec<Vec<usize>>,
}

/// Return `members` in angular order around their mean, in the given unit coordinates.
///
/// Two coordinates order by the angle around the mean. Three coordinates order by the angle in the plane of
/// `normal`, from the direction of the first member. Both rules give the boundary order of the extreme points
/// of a convex polygon. Ties keep the index order.
fn angular_order(unit: &Array2<f64>, members: &[usize], normal: Option<&[f64]>) -> Vec<usize> {
    let width = unit.ncols();
    let count = members.len() as f64;
    let center: Vec<f64> = (0..width)
        .map(|j| members.iter().map(|&i| unit[[i, j]]).sum::<f64>() / count)
        .collect();
    let offset = |i: usize| -> Vec<f64> { (0..width).map(|j| unit[[i, j]] - center[j]).collect() };
    let mut angles: Vec<(f64, usize)> = match (width, normal) {
        (3, Some(n)) => {
            let first = offset(members[0]);
            let length = first.iter().map(|v| v * v).sum::<f64>().sqrt();
            let a: Vec<f64> = first
                .iter()
                .map(|v| v / length.max(f64::MIN_POSITIVE))
                .collect();
            let b = [
                n[1] * a[2] - n[2] * a[1],
                n[2] * a[0] - n[0] * a[2],
                n[0] * a[1] - n[1] * a[0],
            ];
            members
                .iter()
                .map(|&i| {
                    let d = offset(i);
                    let (x, y) = (
                        d.iter().zip(&a).map(|(p, q)| p * q).sum::<f64>(),
                        d.iter().zip(&b).map(|(p, q)| p * q).sum::<f64>(),
                    );
                    (y.atan2(x), i)
                })
                .collect()
        }
        _ => members
            .iter()
            .map(|&i| {
                let d = offset(i);
                (d[1].atan2(d[0]), i)
            })
            .collect(),
    };
    angles.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
    angles.into_iter().map(|(_, i)| i).collect()
}

/// The half-spaces of a bounded convex polytope inside a box, in unit coordinates of that box.
///
/// Each half-space row is `(x - p) . n >= 0` with a point `p` and an inward normal `n` in physical coordinates.
/// With `x = L + u W` for the box corner `L` and widths `W`, it becomes `a . u <= b` with the unit normal
/// `a = -(n W) / ||n W||` and the offset `b = n . (L - p) / ||n W||`. The first `2 d` planes are the faces of the
/// unit box (`-u_j <= 0`, `u_j <= 1`), the others the rows in input order.
struct HalfSpaces {
    /// Lower corner `L` of the box.
    lower: Vec<f64>,
    /// Widths `W` of the box.
    width: Vec<f64>,
    /// Unit plane normals `a`.
    normals: Vec<Vec<f64>>,
    /// Plane offsets `b`.
    offsets: Vec<f64>,
}

impl HalfSpaces {
    /// Build the planes of the rows `(p, n)` inside the box with corner `lower` and positive finite `width`.
    fn new<'a>(
        lower: Vec<f64>,
        width: Vec<f64>,
        rows: impl Iterator<Item = (ndarray::ArrayView1<'a, f64>, ndarray::ArrayView1<'a, f64>)>,
    ) -> Result<Self> {
        let d = lower.len();
        if !(2..=3).contains(&d)
            || width.len() != d
            || width.iter().any(|w| !(w.is_finite() && *w > 0.0))
        {
            return Err(DesignOptError::InvalidInput(
                "a drawn polytope needs a box of two or three positive finite widths".into(),
            ));
        }
        let mut normals = Vec::new();
        let mut offsets = Vec::new();
        for j in 0..d {
            let unit_axis = |sign: f64| (0..d).map(|i| if i == j { sign } else { 0.0 }).collect();
            normals.push(unit_axis(-1.0));
            offsets.push(0.0);
            normals.push(unit_axis(1.0));
            offsets.push(1.0);
        }
        for (point, inward) in rows {
            if point.len() != d || inward.len() != d {
                return Err(DesignOptError::InvalidInput(
                    "every half-space of a drawn polytope needs the coordinates of its box".into(),
                ));
            }
            let scaled: Vec<f64> = (0..d).map(|j| inward[j] * width[j]).collect();
            let norm = scaled.iter().map(|v| v * v).sum::<f64>().sqrt();
            let offset = (0..d)
                .map(|j| inward[j] * (lower[j] - point[j]))
                .sum::<f64>()
                / norm;
            if !(norm.is_finite() && norm > 0.0 && offset.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "a half-space normal is not representable in unit coordinates".into(),
                ));
            }
            normals.push(scaled.iter().map(|v| -v / norm).collect());
            offsets.push(offset);
        }
        Ok(Self {
            lower,
            width,
            normals,
            offsets,
        })
    }

    /// Enumerate the vertices of the polytope in unit coordinates, sorted lexicographically.
    ///
    /// For each combination of `d` planes whose unit normals have `|det| > 1e-10`, solve for its point; keep the
    /// point when every plane holds within `1e-9`, and merge it with a kept point within `1e-9` in every coordinate.
    /// The combination loop stops checking a point at its first violated plane.
    fn vertices(&self) -> Vec<Vec<f64>> {
        let d = self.lower.len();
        let planes = self.normals.len();
        let mut kept: Vec<Vec<f64>> = Vec::new();
        let mut consider = |selection: &[usize]| {
            let rows: Vec<&Vec<f64>> = selection.iter().map(|&r| &self.normals[r]).collect();
            let rhs: Vec<f64> = selection.iter().map(|&r| self.offsets[r]).collect();
            let Some(point) = solve(&rows, &rhs) else {
                return;
            };
            let inside = self.normals.iter().zip(&self.offsets).all(|(a, b)| {
                a.iter().zip(&point).map(|(x, y)| x * y).sum::<f64>() <= b + VERTEX_TOLERANCE
            });
            let known = || {
                kept.iter().any(|old| {
                    old.iter()
                        .zip(&point)
                        .all(|(x, y)| (x - y).abs() <= VERTEX_TOLERANCE)
                })
            };
            if inside && !known() {
                kept.push(point);
            }
        };
        for first in 0..planes {
            for second in first + 1..planes {
                if d == 2 {
                    consider(&[first, second]);
                    continue;
                }
                for third in second + 1..planes {
                    consider(&[first, second, third]);
                }
            }
        }
        kept.sort_by(|left, right| {
            left.iter()
                .zip(right)
                .map(|(x, y)| x.total_cmp(y))
                .find(|order| order.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        kept
    }

    /// Return whether a unit point lies within `1e-9` of a face of the unit box.
    fn touches_box(point: &[f64]) -> bool {
        point
            .iter()
            .any(|u| *u <= VERTEX_TOLERANCE || *u >= 1.0 - VERTEX_TOLERANCE)
    }

    /// Return the drawable polytope of the unit vertices `unit`: the physical vertices and the faces.
    ///
    /// With two coordinates the face is the outline of the vertices in angular order around their mean. With three
    /// coordinates, the vertices on a plane (`|a . u - b| <= 1e-9`) form the face of that plane; planes with the same
    /// vertex set form one face, so coplanar planes merge, and fewer than three vertices (an edge or vertex contact)
    /// form no face. Each face is ordered by angle around its mean in its plane.
    fn drawable(&self, unit_rows: &[Vec<f64>]) -> DrawableHull {
        let d = self.lower.len();
        let unit = Array2::from_shape_fn((unit_rows.len(), d), |(i, j)| unit_rows[i][j]);
        let faces = if d == 2 {
            let members: Vec<usize> = (0..unit.nrows()).collect();
            vec![angular_order(&unit, &members, None)]
        } else {
            let mut faces: Vec<Vec<usize>> = Vec::new();
            let mut seen: Vec<Vec<usize>> = Vec::new();
            for (normal, offset) in self.normals.iter().zip(&self.offsets) {
                let members: Vec<usize> = (0..unit.nrows())
                    .filter(|&i| {
                        let value: f64 = (0..d).map(|j| normal[j] * unit[[i, j]]).sum();
                        (value - offset).abs() <= VERTEX_TOLERANCE
                    })
                    .collect();
                if members.len() < 3 || seen.contains(&members) {
                    continue;
                }
                faces.push(angular_order(&unit, &members, Some(normal)));
                seen.push(members);
            }
            faces
        };
        DrawableHull {
            vertices: Array2::from_shape_fn((unit_rows.len(), d), |(i, j)| {
                self.lower[j] + unit_rows[i][j] * self.width[j]
            }),
            faces,
        }
    }
}

/// Solve the two-by-two or three-by-three system `rows * u = rhs` with Cramer's rule.
///
/// Return `None` when `|det| <= 1e-10`: the planes then meet in no single point (parallel or coplanar planes,
/// or planes through one common line), or the point is poorly conditioned.
fn solve(rows: &[&Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let det2 = |a: f64, b: f64, c: f64, d: f64| a * d - b * c;
    let det3 = |m: [[f64; 3]; 3]| {
        m[0][0] * det2(m[1][1], m[1][2], m[2][1], m[2][2])
            - m[0][1] * det2(m[1][0], m[1][2], m[2][0], m[2][2])
            + m[0][2] * det2(m[1][0], m[1][1], m[2][0], m[2][1])
    };
    match rows.len() {
        2 => {
            let det = det2(rows[0][0], rows[0][1], rows[1][0], rows[1][1]);
            (det.abs() > DETERMINANT_TOLERANCE).then(|| {
                vec![
                    det2(rhs[0], rows[0][1], rhs[1], rows[1][1]) / det,
                    det2(rows[0][0], rhs[0], rows[1][0], rhs[1]) / det,
                ]
            })
        }
        3 => {
            let matrix: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j]));
            let det = det3(matrix);
            (det.abs() > DETERMINANT_TOLERANCE).then(|| {
                (0..3)
                    .map(|column| {
                        let mut replaced = matrix;
                        for (row, value) in replaced.iter_mut().zip(rhs) {
                            row[column] = *value;
                        }
                        det3(replaced) / det
                    })
                    .collect()
            })
        }
        _ => None,
    }
}

/// Return the drawable form of one solution-space region, or `None` when it cannot be drawn.
///
/// Input: a region in the coordinates of one component with two or three coordinates. Only a planar region is
/// reconstructed: the polytope of its envelope (`membership_box`) and its retained cuts (`cuts`, each the half-space
/// `(x - anchor) . direction >= 0`). The vertices come from the tolerant vertex enumeration of
/// [`catalogue_hull_vertices`] in the unit coordinates of the envelope (steps 2 and 3 there: combinations with
/// `|det| <= 1e-10` are skipped, a point is kept when every plane holds within `1e-9`, and points within `1e-9`
/// merge), so a vertex may lie on the envelope. The faces follow [`catalogue_hull_geometry`]: the outline in angular
/// order (2D), or the vertices on each plane, coplanar planes merged (3D), so inner triangulation edges are not drawn.
///
/// Output: `None` for another region kind, an envelope without positive widths, a cut that is not representable,
/// or a region without area (2D: fewer than three vertices) or volume (3D: fewer than four faces).
///
/// Theory: DesignOptPy draws a region from `PlanarRegion.convex_hull(1e-9)`, which also accepts a vertex within
/// `1e-9` of each plane. The native `PlanarRegion::convex_hull` checks its enumerated vertices again with the exact
/// membership test of the region; vertices that lie on a cut within rounding fail that test, so it reports
/// `HullConsistency` for the regions of a study (all 25 component regions of a `--fast-first-run`). The figures
/// therefore use this enumeration, which keeps the DesignOptPy tolerance and needs no hull fit.
pub fn region_geometry(region: &Region) -> Option<DrawableHull> {
    let Region::Planar(planar) = region else {
        return None;
    };
    let envelope = planar.membership_box()?;
    let directions: Vec<Array1<f64>> = planar.cuts().iter().map(|cut| cut.direction()).collect();
    let spaces = HalfSpaces::new(
        envelope.lower().to_vec(),
        envelope.lengths().to_vec(),
        planar
            .cuts()
            .iter()
            .zip(&directions)
            .map(|(cut, direction)| (cut.anchor().view(), direction.view())),
    )
    .ok()?;
    let vertices = spaces.vertices();
    let d = envelope.dimension();
    let hull = spaces.drawable(&vertices);
    let solid = match d {
        2 => vertices.len() >= 3,
        _ => hull.faces.len() >= 4,
    };
    solid.then_some(hull)
}

/// Return the half-spaces of a catalogue hull inside the component design box widened by ten design widths.
fn catalogue_spaces(hull: &CatalogueHull, domain: &DesignBox) -> Result<HalfSpaces> {
    let d = hull.dimension();
    if domain.dimension() != d || !(2..=3).contains(&d) {
        return Err(DesignOptError::InvalidInput(
            "catalogue hull vertices need a design domain of the hull's two or three coordinates"
                .into(),
        ));
    }
    let design = domain.lengths();
    if design.iter().any(|w| !(w.is_finite() && *w > 0.0)) {
        return Err(DesignOptError::InvalidInput(
            "catalogue hull vertices need positive finite design widths".into(),
        ));
    }
    let lower: Vec<f64> = (0..d)
        .map(|j| domain.lower()[j] - HULL_BOX_WIDENING * design[j])
        .collect();
    let width: Vec<f64> = (0..d)
        .map(|j| domain.upper()[j] + HULL_BOX_WIDENING * design[j] - lower[j])
        .collect();
    let points = hull.facet_points();
    let normals = hull.inward_normals();
    HalfSpaces::new(lower, width, points.rows().into_iter().zip(normals.rows()))
}

/// Return the unit vertices of a catalogue hull, or the error of a hull that is open within the widened box.
fn catalogue_unit_vertices(spaces: &HalfSpaces) -> Result<Vec<Vec<f64>>> {
    let vertices = spaces.vertices();
    if vertices.iter().any(|point| HalfSpaces::touches_box(point)) {
        return Err(DesignOptError::InvalidInput(
            "the catalogue hull is not bounded within ten design widths".into(),
        ));
    }
    Ok(vertices)
}

/// Return the extreme points of a catalogue hull, rebuilt from its facet half-spaces.
///
/// Inputs: `hull`, a catalogue hull with two or three coordinates; `domain`, the component design box in the same
/// coordinates, with positive finite widths.
/// Output: the distinct vertices of the polytope `{x : (x - p_r) . n_r >= 0 for every facet row r}`, one row each,
/// in physical coordinates, sorted lexicographically.
///
/// Algorithm (a vertex enumeration of a bounded polytope), in the unit coordinates `u = (x - L) / W` of the design
/// box widened by ten design widths `w` on each side (`L = lower - 10 w`, `U = upper + 10 w`, `W = U - L`):
/// 1. Planes: the `2 d` faces of the unit box (`-u_j <= 0`, `u_j <= 1`) and one plane per facet row: with inward
///    normal `n` and point `p`, `a = -(n W) / ||n W||` and `b = n . (L - p) / ||n W||`, so the row holds when
///    `a . u <= b`.
/// 2. For each combination of `d` planes, skip it when the determinant of its unit normals satisfies
///    `|det| <= 1e-10` (the planes meet in no single point: parallel or coplanar planes, or planes through one common
///    line); otherwise solve the `d x d` system with Cramer's rule.
/// 3. Keep the point when every plane holds within `1e-9` (`a . u <= b + 1e-9`), and merge it with a kept point
///    that lies within `1e-9` in every coordinate.
/// 4. A kept point within `1e-9` of a face of the unit box means that the facets leave the hull open: an error.
/// 5. Return the kept points as `x = L + u W`.
///
/// The widening matters: a catalogue hull can reach beyond the design box (the bundled propeller hull reaches a
/// pitch of 12 inch above the design bound 8.5 inch). The tolerant skip in step 2 matters too: the facets of a
/// triangulated hull hold coplanar triangles and planes through one common line, whose plane triples have no
/// single intersection point; an enumeration that reports such triples as poorly conditioned
/// (`PlanarRegion::vertices`) cannot rebuild these hulls. On the bundled catalogue, skipped triples have
/// `|det| <= 1.9e-16`, triples that give vertices `|det| >= 1.7e-6`, distinct vertices lie at least `5.9e-4` apart,
/// and every vertex lies at least `0.45` from the faces of the unit box. Work: at most `C(planes, d)` small solves
/// (15180 for 40 facets in three coordinates).
///
/// Errors: `InvalidInput` for a domain of another coordinate count, a hull without two or three coordinates, a
/// design width that is not positive and finite, or a hull that is not bounded within ten design widths;
/// `Numerical` for a facet normal that is not representable in unit coordinates.
pub fn catalogue_hull_vertices(hull: &CatalogueHull, domain: &DesignBox) -> Result<Array2<f64>> {
    let spaces = catalogue_spaces(hull, domain)?;
    let vertices = catalogue_unit_vertices(&spaces)?;
    Ok(spaces.drawable(&vertices).vertices)
}

/// Return the drawable form of a catalogue hull: its vertices ([`catalogue_hull_vertices`]) and its faces.
///
/// Faces: with two coordinates, the vertices in angular order around their mean. With three coordinates, the
/// vertices that lie on the plane of a catalogue facet row (`|a . u - b| <= 1e-9` in the unit coordinates of
/// [`catalogue_hull_vertices`]) form the face of that row; rows with the same vertex set form one face, so coplanar
/// triangles merge, and a set of fewer than three vertices (an edge contact) is no face. Each face is ordered by
/// angle around its mean in its plane. The construction needs no hull fit.
/// Errors: the errors of [`catalogue_hull_vertices`].
pub fn catalogue_hull_geometry(hull: &CatalogueHull, domain: &DesignBox) -> Result<DrawableHull> {
    let spaces = catalogue_spaces(hull, domain)?;
    let vertices = catalogue_unit_vertices(&spaces)?;
    Ok(spaces.drawable(&vertices))
}

/// Return the cheapest finite cost of each count of component designs, in increasing count order.
///
/// Input: `(count, cost)` pairs, such as the number of groups and the verified cost of each assignment of a family
/// search. Output: one pair per distinct count with a finite cost, with the smallest cost of that count. Nonfinite
/// costs are ignored, so a count without a finite cost has no pair; an empty input gives an empty vector. The pairs
/// are the points of the cheapest-cost line of the cost figure.
pub fn cheapest_per_design_count(points: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut cheapest: Vec<(usize, f64)> = Vec::new();
    for &(count, cost) in points.iter().filter(|(_, cost)| cost.is_finite()) {
        match cheapest.iter_mut().find(|(known, _)| *known == count) {
            Some(entry) => entry.1 = entry.1.min(cost),
            None => cheapest.push((count, cost)),
        }
    }
    cheapest.sort_by_key(|(count, _)| *count);
    cheapest
}

/// Default size of the cost figure in pixels, `[width, height]`: the base size that
/// [`UavFigureOptions::figure_size`] replaces.
const COST_FIGURE: [u32; 2] = [640, 440];
/// Default size of one 2D solution-space tile in pixels.
const TILE_2D: [u32; 2] = [420, 360];
/// Default size of one 3D solution-space tile in pixels.
const TILE_3D: [u32; 2] = [420, 460];
/// Default size of one assignment figure in pixels.
const ASSIGNMENT_FIGURE: [u32; 2] = [640, 500];
/// Default size of one run-distribution panel in pixels.
const RUN_PANEL: [u32; 2] = [400, 400];
/// Default size of the compensation work-count figure in pixels.
const WORK_COUNT_FIGURE: [u32; 2] = [640, 400];
/// Every default figure and panel size, the sizes that [`UavFigureOptions::validate`] checks against the panel limit
/// after scaling.
const DEFAULT_SIZES: [[u32; 2]; 6] = [
    TILE_2D,
    TILE_3D,
    COST_FIGURE,
    ASSIGNMENT_FIGURE,
    RUN_PANEL,
    WORK_COUNT_FIGURE,
];
/// Smallest accepted [`UavFigureOptions::figure_size`], `[width, height]` in pixels: the smallest size at which every
/// figure of a study draws (see the field documentation).
const SMALLEST_FIGURE_SIZE: [u32; 2] = [406, 280];
/// Largest side of a panel in pixels: the panel limit of `svg_grid_with_title`.
const LARGEST_PANEL_SIDE: u32 = 8192;

/// Display settings of the UAV study figures. `Default` gives the study defaults: every element of every figure at
/// the default sizes.
///
/// DesignOptPy has the record `UavFigureOptions` with the same field names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UavFigureOptions {
    /// Size of the cost figure in pixels, `[width, height]`; every other figure keeps its proportion to it.
    ///
    /// `None` (default) keeps the default sizes: 2D solution-space tiles 420 x 360, 3D tiles 420 x 460, the cost
    /// figure 640 x 440, an assignment figure 640 x 500, a run-distribution panel 400 x 400, and the compensation
    /// work-count figure 640 x 400 pixels. `Some([W, H])` scales every default width by `W / 640` and every default
    /// height by `H / 440`, rounded to whole pixels, so the cost figure gets `W x H`.
    ///
    /// The text scales with the figures: every text size (general text, tick labels, axis labels, titles, grid
    /// titles, and legend entries) is its default size times `s = min(W / 640, H / 440)`, so `[1280, 880]` doubles
    /// the text and `None` keeps it. Reason: the layout bands of a figure (title, legend rows, tick labels, axis
    /// labels) grow with their text, so a reduced figure with full-size text keeps a small data area, and its legend
    /// can leave none. With scaled text, a figure at another base size is close to the default figure drawn larger
    /// or smaller. The smaller of the two factors keeps text that fits the default figure inside the scaled figure in
    /// both directions. Tradeoff: marker sizes and line widths keep their pixel values, so they are relatively larger
    /// in a reduced figure. The SSO convergence views keep their own sizes and text sizes.
    ///
    /// [`UavFigureOptions::validate`] rejects a width below 406 or a height below 280 pixels and a size that makes
    /// any figure or panel larger than 8192 pixels per side (the panel limit of a figure grid), so no figure fails in
    /// the middle of a run. 406 x 280 is the smallest size at which every figure of a study draws: below it, the
    /// title, legend rows, and axes of a 2D solution-space tile leave its data area no height (the layout error of
    /// `overlay_svg`), because the layout pads keep their pixel sizes. The size was found by drawing the figures of a
    /// small study with step 4 and every assignment figure at decreasing sizes, and checked on a
    /// `--fast-first-run`. The two limits apply separately, so the rule stays simple; a narrower but much higher
    /// figure can still draw. The panel minimum 240 x 200 of `PlotOptions::validate` alone would allow 384 x 244, where
    /// the 2D tiles fail. At 406 x 280, every panel is at least 254 x 229 pixels. DesignOptPy accepts any positive size and gives it in inches;
    /// 1 inch is 100 pixels here.
    ///
    /// PNG copies (`RunOptions::figure_formats` with `Png`) have a smaller range: [`UavFigureOptions::validate_formats`]
    /// rejects a size whose largest composed figure needs a PNG copy beyond the raster limits (each side at most
    /// 16384 and the area at most 16,777,216 pixels at 1.5 raster pixels per SVG pixel), and names the largest size of
    /// the same proportions that fits. At the default proportions, that is 1609 x 1106 pixels for the five products
    /// of the quadrotor study, where the 3D solution-space figure sets the limit.
    pub figure_size: Option<[u32; 2]>,
    /// Draw the dashed `Median` line in the final-cost and the runtime panels of the run-distribution figure.
    /// Default true.
    pub metaheuristic_median: bool,
    /// Draw the third panel of the run-distribution figure, the histogram of the run times. Default true. False
    /// draws the final-cost and the assignment-count panels only, in two columns.
    pub metaheuristic_runtime: bool,
    /// Write the economies-of-scale exponent `e` and the complexity cost into the title of each cost figure, for
    /// example `motor: e = -0.01, complexity cost 3.5e+06`. Default true. False gives the title
    /// `motor: cost against the number of designs`.
    pub cost_parameters_in_title: bool,
}

impl Default for UavFigureOptions {
    /// Return the default sizes and every display element: no `figure_size`, median lines, the runtime panel, and the
    /// cost parameters in the titles.
    fn default() -> Self {
        Self {
            figure_size: None,
            metaheuristic_median: true,
            metaheuristic_runtime: true,
            cost_parameters_in_title: true,
        }
    }
}

impl UavFigureOptions {
    /// Reject a figure size that a figure cannot draw, before any figure is drawn.
    ///
    /// Input: these settings. Output: `Ok(())` for `figure_size` `None`, or for a size of at least 406 x 280
    /// pixels whose scaled figures and panels (the rule of [`UavFigureOptions::figure_size`], rounded to whole
    /// pixels) are at most 8192 pixels per side.
    /// Errors (`InvalidInput`): `figure_size {w}x{h} is smaller than 406 x 280 pixels, the smallest size at which
    /// every figure draws` for a smaller width or height (a zero entry included); `figure_size {w}x{h} makes a figure
    /// panel larger than 8192 pixels per side` for a panel above the upper limit.
    pub fn validate(&self) -> Result<()> {
        let Some([width, height]) = self.figure_size else {
            return Ok(());
        };
        if width < SMALLEST_FIGURE_SIZE[0] || height < SMALLEST_FIGURE_SIZE[1] {
            return Err(DesignOptError::InvalidInput(format!(
                "figure_size {width}x{height} is smaller than 406 x 280 pixels, the smallest size at which every figure draws"
            )));
        }
        if DEFAULT_SIZES
            .iter()
            .map(|&size| self.scaled_size(size))
            .any(|[w, h]| w > LARGEST_PANEL_SIDE || h > LARGEST_PANEL_SIDE)
        {
            return Err(DesignOptError::InvalidInput(format!(
                "figure_size {width}x{height} makes a figure panel larger than 8192 pixels per side"
            )));
        }
        Ok(())
    }

    /// Reject a figure size whose figures the requested file formats cannot hold, before the study runs.
    ///
    /// A PNG copy has raster limits (each side at most 16384 pixels and the area at most 16,777,216 pixels, at
    /// 1.5 raster pixels per SVG pixel), and a composed figure is larger than its panels: a solution-space figure
    /// holds `products + 1` tiles and a title band. Without this check, a run with PNG copies and a large
    /// `figure_size` would fail at its first solution-space figure, after the whole study.
    ///
    /// Inputs: these settings; `formats`, the saved formats of each figure (`RunOptions::figure_formats`); and
    /// `products`, the number of products of the study (5 for the quadrotor study).
    /// Output: `Ok(())` when [`UavFigureOptions::validate`] accepts the settings and, with [`FigureFormat::Png`] in
    /// `formats`, the PNG copy of the largest size of every figure kind ([`UavFigureOptions::largest_figure_sizes`])
    /// fits the raster limits (`designopt_plotting::png_raster_size`). Without PNG, the size range of
    /// [`UavFigureOptions::validate`] applies unchanged.
    /// Errors (`InvalidInput`): the errors of [`UavFigureOptions::validate`] and of
    /// [`UavFigureOptions::largest_figure_sizes`]; with PNG, `figure_size {W}x{H} is too large for PNG copies: the
    /// {figure} is {w}x{h} pixels, and {raster error}; the largest figure_size of these proportions for PNG copies is
    /// {W'}x{H'} (an SVG-only run accepts {W}x{H})`. `{W}x{H}` is the requested size (640x440 without `figure_size`),
    /// `{figure}` the first figure kind that does not fit, and `{raster error}` the message of `png_raster_size`.
    /// `{W'}x{H'}` is the largest size of at least 406 x 280 pixels whose height is `round(W' H / W)` and whose
    /// figures all fit. When no such size exists, `no figure_size of these proportions allows PNG copies` replaces
    /// the clause of the largest size. For the quadrotor study, `1920x1320` makes the 2D solution-space figure
    /// 3780 x 2230 pixels and the 3D one 2520 x 4210 pixels; their PNG copies of 5670 x 3345 and 3780 x 6315 pixels
    /// hold more than 16,777,216 pixels, and the largest size of these proportions for PNG copies is 1609x1106.
    pub fn validate_formats(&self, formats: &[FigureFormat], products: usize) -> Result<()> {
        self.validate()?;
        if !formats.contains(&FigureFormat::Png) {
            return Ok(());
        }
        let Some((figure, [figure_width, figure_height], raster_error)) =
            self.png_overflow(products)?
        else {
            return Ok(());
        };
        let [width, height] = self.figure_size.unwrap_or(COST_FIGURE);
        let largest = match self.largest_png_figure_size(products)? {
            Some([largest_width, largest_height]) => format!(
                "the largest figure_size of these proportions for PNG copies is {largest_width}x{largest_height}"
            ),
            None => "no figure_size of these proportions allows PNG copies".to_string(),
        };
        Err(DesignOptError::InvalidInput(format!(
            "figure_size {width}x{height} is too large for PNG copies: the {figure} is {figure_width}x{figure_height} \
             pixels, and {raster_error}; {largest} (an SVG-only run accepts {width}x{height})"
        )))
    }

    /// Return the largest size in pixels of each figure kind of a study whose size follows
    /// [`UavFigureOptions::figure_size`], without drawing any figure.
    ///
    /// Input: these settings and `products`, the number of products of the study (5 for the quadrotor study).
    /// Output: one `(figure, [width, height])` pair per kind, in this order: the solution-space figure of a
    /// two-coordinate component and of a three-coordinate component (`products + 1` tiles in the grid of
    /// `solution_space_grid`, below a title band), the cost figure, the assignment figure, the run-distribution
    /// figure (two or three panels in one row, after `metaheuristic_runtime`, below a title band), and the
    /// compensation work-count figure. Each size uses the scaled sizes and text sizes of the figures
    /// (`plot_options`), and each grid size comes from `designopt_plotting::svg_grid_size`, the size rule of
    /// `svg_grid_with_title`. A drawn figure has this size, or is shorter when its panels fit their content. The SSO
    /// convergence views keep their own sizes and are not listed.
    /// Errors (`InvalidInput`): the errors of `svg_grid_size`, for example for one product, whose 2D solution-space
    /// grid would have more columns than tiles.
    pub fn largest_figure_sizes(&self, products: usize) -> Result<Vec<(&'static str, [u32; 2])>> {
        let grid = |panel: [u32; 2], panels: usize, columns: usize| {
            svg_grid_size(
                self.scaled_size(panel),
                panels,
                columns,
                Some(self.plot_options(panel).title_font_size),
            )
        };
        let (tile_2d, columns_2d) = solution_space_grid(false);
        let (tile_3d, columns_3d) = solution_space_grid(true);
        // The run-distribution figure draws the cost and assignment-count panels, and the runtime panel when asked.
        let run_panels = 2 + usize::from(self.metaheuristic_runtime);
        Ok(vec![
            (
                "solution-space figure of a two-coordinate component",
                grid(tile_2d, products + 1, columns_2d)?,
            ),
            (
                "solution-space figure of a three-coordinate component",
                grid(tile_3d, products + 1, columns_3d)?,
            ),
            ("cost figure", self.scaled_size(COST_FIGURE)),
            ("assignment figure", self.scaled_size(ASSIGNMENT_FIGURE)),
            (
                "run-distribution figure",
                grid(RUN_PANEL, run_panels, run_panels)?,
            ),
            ("work-count figure", self.scaled_size(WORK_COUNT_FIGURE)),
        ])
    }

    /// Return the first figure kind of [`UavFigureOptions::largest_figure_sizes`] whose PNG copy at
    /// `crate::PNG_SCALE` exceeds the raster limits: its name, its size in pixels, and the message of
    /// `png_raster_size`; `None` when every kind fits.
    ///
    /// Errors: those of [`UavFigureOptions::largest_figure_sizes`].
    fn png_overflow(&self, products: usize) -> Result<Option<(&'static str, [u32; 2], String)>> {
        Ok(self
            .largest_figure_sizes(products)?
            .into_iter()
            .find_map(|(figure, size)| {
                png_raster_size(size, crate::PNG_SCALE)
                    .err()
                    .map(|error| match error {
                        DesignOptError::InvalidInput(message) => (figure, size, message),
                        other => (figure, size, other.to_string()),
                    })
            }))
    }

    /// Return the largest figure size with the proportions of `figure_size` (640 x 440 without it) whose figures
    /// all fit a PNG copy, or `None` when no such size exists.
    ///
    /// The scan grows the width `W'` from 406 to the requested width `W`, with the height `round(W' H / W)`, and
    /// skips heights below 280 (the smallest size of [`UavFigureOptions::validate`]). Every figure size grows with
    /// `W'`, so the first size that does not fit ends the scan, and the size before it is the largest that fits.
    /// The scan takes at most `W - 405` steps (`validate` keeps `W` below about 12500 pixels), and each step
    /// computes six figure sizes.
    ///
    /// Errors: those of [`UavFigureOptions::largest_figure_sizes`].
    fn largest_png_figure_size(&self, products: usize) -> Result<Option<[u32; 2]>> {
        let [width, height] = self.figure_size.unwrap_or(COST_FIGURE);
        let mut largest = None;
        for candidate_width in SMALLEST_FIGURE_SIZE[0]..=width {
            let candidate_height =
                (f64::from(candidate_width) * f64::from(height) / f64::from(width)).round() as u32;
            if candidate_height < SMALLEST_FIGURE_SIZE[1] {
                continue;
            }
            let candidate = Self {
                figure_size: Some([candidate_width, candidate_height]),
                ..self.clone()
            };
            if candidate.png_overflow(products)?.is_some() {
                break;
            }
            largest = Some([candidate_width, candidate_height]);
        }
        Ok(largest)
    }

    /// Return the size of a figure or panel whose default size is `size`, under the rule of
    /// [`UavFigureOptions::figure_size`].
    ///
    /// `None` keeps `size`. `Some([W, H])` gives `[round(w W / 640), round(h H / 440)]` for `size = [w, h]`, the
    /// rounding that [`UavFigureOptions::validate`] checks; a value beyond `u32::MAX` saturates.
    fn scaled_size(&self, size: [u32; 2]) -> [u32; 2] {
        let Some(base) = self.figure_size else {
            return size;
        };
        std::array::from_fn(|axis| {
            (f64::from(size[axis]) * f64::from(base[axis]) / f64::from(COST_FIGURE[axis])).round()
                as u32
        })
    }

    /// Return the plot options of a figure or panel whose default size is `size`: the size and the text sizes of
    /// [`UavFigureOptions::figure_size`].
    ///
    /// Output: `PlotOptions::default()` with the size of [`UavFigureOptions::scaled_size`] and each of the five text
    /// sizes (12, 14, 16, 18, and 14 pixels by default) multiplied by the text scale `s = min(W / 640, H / 440)`, or
    /// 1 without `figure_size`. Every figure of the module takes its size and text from here, so the size rule and
    /// the text rule exist once. A grid title takes the `title_font_size` of its panels.
    fn plot_options(&self, size: [u32; 2]) -> PlotOptions {
        let scale = self.figure_size.map_or(1.0, |[width, height]| {
            (f64::from(width) / f64::from(COST_FIGURE[0]))
                .min(f64::from(height) / f64::from(COST_FIGURE[1]))
        });
        let [width, height] = self.scaled_size(size);
        let standard = PlotOptions::default();
        PlotOptions {
            width,
            height,
            text_font_size: scale * standard.text_font_size,
            axes_font_size: scale * standard.axes_font_size,
            label_font_size: scale * standard.label_font_size,
            title_font_size: scale * standard.title_font_size,
            legend_font_size: scale * standard.legend_font_size,
            ..standard
        }
    }
}

/// Results of a completed study that the figures read.
#[derive(Debug, Clone, Copy)]
pub struct UavFigureInputs<'a> {
    /// Product definitions: bounds, product names, and cost parameters.
    pub problem: &'a UavProblem,
    /// Component catalogues of the run; the figures draw their hulls.
    pub catalogues: &'a QuadrotorCatalogues,
    /// Box and component solution spaces of step 2.
    pub spaces: &'a SolutionSpaceStep,
    /// Box family search of each component (step 3), in component order.
    pub box_families: &'a [FamilyOptimizationResult],
    /// Component family search of each component (step 3), in component order.
    pub component_families: &'a [ComponentFamilySearch],
    /// Solution-compensation study (step 4), or `None` when step 4 did not run.
    pub compensation: Option<&'a CompensationStudy>,
    /// Metaheuristic study of each component (step 6), or `None` when step 6 did not run.
    pub metaheuristic: Option<&'a [ComponentMetaheuristic]>,
    /// Independent designs of step 7.
    pub independent: &'a IndependentDesigns,
}

/// The case figures that one call of [`write_family_figures`] draws in addition to the summary figures.
///
/// `Default` draws no case figure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FigureSelection {
    /// Draw one figure per assignment that had a cost search, for each component and family search
    /// (`component-<k>-<name>/<kind>/assignment-<n>`). Default false. The binary sets it from
    /// `UavStudyOptions::case_figures` when the run saves.
    pub assignment_figures: bool,
    /// Draw the convergence figures of every SSO search of each product (`product-<p>/box/<View>`,
    /// `product-<p>/component/<View>`, and with step 4 `product-<p>/compensation/<View>`) and, with step 4, its
    /// B-space work counts (`product-<p>/compensation/evaluations-per-iteration`). Default false. The binary sets it
    /// from `UavStudyOptions::case_figures` when the run saves. A search without retained iterations (`--no-history`)
    /// gives no convergence view.
    pub search_metric_figures: bool,
}

/// Number of figures that one call of [`write_family_figures`] handed to its sink.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FigureCount {
    /// Summary figures: the solution-space and cost figures of each component and, with step 6, its
    /// run-distribution figure.
    pub summary: usize,
    /// Case figures: the assignment figures, the convergence figures, and the work-count figures.
    pub case: usize,
}

/// Reconstructed geometry of one call: every region and catalogue hull, built once and reused by every figure.
struct Drawables {
    /// Catalogue hull of each component, or `None` when it cannot be rebuilt.
    catalogue: Vec<Option<DrawableHull>>,
    /// Component solution space of each product and component, `component[product][component]`.
    component: Vec<Vec<Option<DrawableHull>>>,
    /// Compensation space of each product and component when step 4 ran.
    compensation: Option<Vec<Vec<Option<DrawableHull>>>>,
    /// Regions and hulls that could not be reconstructed and are not drawn.
    undrawn: usize,
}

impl Drawables {
    /// Reconstruct the catalogue hulls and the regions of the study.
    fn new(inputs: &UavFigureInputs<'_>) -> Self {
        let components = QuadrotorComponent::all();
        let catalogue: Vec<Option<DrawableHull>> = components
            .iter()
            .map(|&component| {
                let columns = component_columns(component);
                let domain = DesignBox::new(
                    inputs
                        .problem
                        .design_space
                        .lower()
                        .select(ndarray::Axis(0), &columns),
                    inputs
                        .problem
                        .design_space
                        .upper()
                        .select(ndarray::Axis(0), &columns),
                )
                .ok()?;
                catalogue_hull_geometry(inputs.catalogues.hull(component), &domain)
                    .ok()
                    .filter(|hull| hull.vertices.nrows() > hull.vertices.ncols())
            })
            .collect();
        // `regions()` clones every region, so the call reads it once.
        let component: Vec<Vec<Option<DrawableHull>>> = inputs
            .spaces
            .regions()
            .iter()
            .map(|regions| regions.iter().map(region_geometry).collect())
            .collect();
        let compensation = inputs.compensation.map(|study| {
            study
                .shared_spaces
                .iter()
                .zip(&study.propeller_spaces)
                .map(|(shared, propeller)| {
                    shared
                        .candidate_regions
                        .iter()
                        .chain(propeller.candidate_regions.first())
                        .map(region_geometry)
                        .collect()
                })
                .collect()
        });
        let undrawn = catalogue
            .iter()
            .chain(component.iter().flatten())
            .chain(compensation.iter().flatten().flatten())
            .filter(|hull| hull.is_none())
            .count();
        Self {
            catalogue,
            component,
            compensation,
            undrawn,
        }
    }
}

/// Add the 2D layers of a drawable hull: one polygon of its outline.
fn hull_layer_2d(
    layers: &mut Vec<OverlayLayer>,
    hull: &DrawableHull,
    color: [u8; 3],
    fill_opacity: f64,
    pattern: LinePattern,
    line_width: f64,
) {
    let Some(outline) = hull.faces.first() else {
        return;
    };
    layers.push(OverlayLayer {
        label: String::new(),
        color,
        geometry: OverlayGeometry::Polygon {
            vertices: outline
                .iter()
                .map(|&i| [hull.vertices[[i, 0]], hull.vertices[[i, 1]]])
                .collect(),
            fill_opacity,
            outline: Some(pattern),
            line_width,
        },
    });
}

/// Add the 3D primitives of a drawable hull: fan triangles of each face (when `fill_opacity` is positive) and
/// the boundary edges of each face at 0.3 times `line_width`, so the inner triangulation edges stay hidden.
fn hull_scene_3d(
    scene: &mut Scene3d,
    hull: &DrawableHull,
    color: [u8; 3],
    fill_opacity: f64,
    pattern: LinePattern,
    line_width: f64,
) {
    let point = |i: usize| -> [f64; 3] { std::array::from_fn(|j| hull.vertices[[i, j]]) };
    for face in &hull.faces {
        if fill_opacity > 0.0 {
            for pair in face[1..].windows(2) {
                scene.triangles.push(Triangle3d {
                    points: [point(face[0]), point(pair[0]), point(pair[1])],
                    color,
                    opacity: fill_opacity,
                });
            }
        }
        for (index, &vertex) in face.iter().enumerate() {
            scene.lines.push(Line3d {
                points: [point(vertex), point(face[(index + 1) % face.len()])],
                color,
                width: FACET_EDGE_SCALE * line_width,
                pattern,
            });
        }
    }
}

/// Add the 2D outline of a box with the given corners.
fn box_layer_2d(
    layers: &mut Vec<OverlayLayer>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    color: [u8; 3],
    pattern: LinePattern,
    line_width: f64,
) {
    layers.push(OverlayLayer {
        label: String::new(),
        color,
        geometry: OverlayGeometry::Polygon {
            vertices: vec![
                [lower[0], lower[1]],
                [upper[0], lower[1]],
                [upper[0], upper[1]],
                [lower[0], upper[1]],
            ],
            fill_opacity: 0.0,
            outline: Some(pattern),
            line_width,
        },
    });
}

/// Add the twelve edges of a 3D box with the given corners.
fn box_scene_3d(
    scene: &mut Scene3d,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    color: [u8; 3],
    pattern: LinePattern,
    line_width: f64,
) -> Result<()> {
    let edges = box_scene(
        &lower.to_vec(),
        &upper.to_vec(),
        None,
        &BoxSceneStyle {
            color,
            alpha: 0.0,
            line_width,
        },
    )?;
    scene.lines.extend(
        edges
            .lines
            .into_iter()
            .map(|line| Line3d { pattern, ..line }),
    );
    Ok(())
}

/// Return a label-only overlay layer: a legend entry without geometry.
fn legend_layer(label: &str, color: [u8; 3], geometry: OverlayGeometry) -> OverlayLayer {
    OverlayLayer {
        label: label.into(),
        color,
        geometry,
    }
}

/// Return the box solution space of one product projected on the coordinates of one component.
fn product_box(
    spaces: &SolutionSpaceStep,
    product: usize,
    columns: &[usize],
) -> (Array1<f64>, Array1<f64>) {
    let bounds = &spaces.products[product].box_search.candidate_box;
    (
        bounds.lower().select(ndarray::Axis(0), columns),
        bounds.upper().select(ndarray::Axis(0), columns),
    )
}

/// Draw the solution-space figure of one component: a tile of all products, then one tile per product.
fn solution_space_figure(
    inputs: &UavFigureInputs<'_>,
    drawables: &Drawables,
    component: QuadrotorComponent,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let index = component.output_column();
    let columns = component_columns(component);
    let labels = axis_labels(component);
    let names = &inputs.problem.variant_names;
    let products = names.len();
    let three = columns.len() == 3;
    let (tile_size, grid_columns) = solution_space_grid(three);
    let catalogue = drawables.catalogue[index].as_ref();
    let mut tiles = Vec::with_capacity(products + 1);
    for tile in 0..=products {
        let shown: Vec<usize> = if tile == 0 {
            (0..products).collect()
        } else {
            vec![tile - 1]
        };
        let title = if tile == 0 {
            "All products".to_string()
        } else {
            names[tile - 1].to_string()
        };
        if three {
            let mut scene = Scene3d {
                title,
                ..Default::default()
            };
            for &product in &shown {
                let color = PRODUCT_COLORS[product];
                let (lower, upper) = product_box(inputs.spaces, product, &columns);
                box_scene_3d(
                    &mut scene,
                    &lower,
                    &upper,
                    color,
                    LinePattern::Dashed,
                    BOX_WIDTH,
                )?;
                if let Some(hull) = &drawables.component[product][index] {
                    hull_scene_3d(
                        &mut scene,
                        hull,
                        color,
                        0.15,
                        LinePattern::Solid,
                        COMPONENT_WIDTH,
                    );
                }
                if let Some(Some(hull)) =
                    drawables.compensation.as_ref().map(|c| &c[product][index])
                {
                    hull_scene_3d(
                        &mut scene,
                        hull,
                        color,
                        0.3,
                        LinePattern::Dotted,
                        COMPENSATION_WIDTH,
                    );
                }
            }
            if let Some(hull) = catalogue {
                hull_scene_3d(
                    &mut scene,
                    hull,
                    HULL_COLOR,
                    0.0,
                    LinePattern::Solid,
                    HULL_TILE_WIDTH,
                );
            }
            if tile == 0 {
                // A surface key takes the mean opacity of the triangles of its color, and product 5 shares the
                // neutral color, so the kinds of space use line keys with the patterns of their outlines.
                for (product, name) in names.iter().enumerate() {
                    scene.legend.push(SceneLegendEntry {
                        label: (*name).to_string(),
                        color: PRODUCT_COLORS[product],
                        symbol: SceneSymbol::Surface,
                    });
                }
                let mut kinds = vec![
                    ("Box-shaped", SceneSymbol::DashedLine),
                    ("Component", SceneSymbol::Line),
                ];
                if drawables.compensation.is_some() {
                    kinds.push(("Compensation", SceneSymbol::DottedLine));
                }
                for (label, symbol) in kinds {
                    scene.legend.push(SceneLegendEntry {
                        label: label.into(),
                        color: NEUTRAL_COLOR,
                        symbol,
                    });
                }
                scene.legend.push(SceneLegendEntry {
                    label: "Physical feasibility".into(),
                    color: HULL_COLOR,
                    symbol: SceneSymbol::Line,
                });
            }
            let camera = Camera3d {
                normalize_axes: true,
                axis_labels: [labels[0], labels[1], labels[2]].map(String::from),
                ..Default::default()
            };
            tiles.push(scene3d_svg(
                &scene,
                &camera,
                &options.plot_options(tile_size),
            )?);
        } else {
            let mut layers = Vec::new();
            for &product in &shown {
                let color = PRODUCT_COLORS[product];
                let (lower, upper) = product_box(inputs.spaces, product, &columns);
                box_layer_2d(
                    &mut layers,
                    &lower,
                    &upper,
                    color,
                    LinePattern::Dashed,
                    BOX_WIDTH,
                );
                if let Some(hull) = &drawables.component[product][index] {
                    hull_layer_2d(
                        &mut layers,
                        hull,
                        color,
                        0.15,
                        LinePattern::Solid,
                        COMPONENT_WIDTH,
                    );
                }
                if let Some(Some(hull)) =
                    drawables.compensation.as_ref().map(|c| &c[product][index])
                {
                    hull_layer_2d(
                        &mut layers,
                        hull,
                        color,
                        0.3,
                        LinePattern::Dotted,
                        COMPENSATION_WIDTH,
                    );
                }
            }
            if let Some(hull) = catalogue {
                hull_layer_2d(
                    &mut layers,
                    hull,
                    HULL_COLOR,
                    0.0,
                    LinePattern::Solid,
                    HULL_TILE_WIDTH,
                );
            }
            if tile == 0 {
                for (product, name) in names.iter().enumerate() {
                    layers.push(legend_layer(
                        name,
                        PRODUCT_COLORS[product],
                        OverlayGeometry::Polygon {
                            vertices: Vec::new(),
                            fill_opacity: 0.4,
                            outline: Some(LinePattern::Solid),
                            line_width: 1.4,
                        },
                    ));
                }
                layers.push(legend_layer(
                    "Box-shaped",
                    NEUTRAL_COLOR,
                    OverlayGeometry::Polyline {
                        points: Vec::new(),
                        pattern: LinePattern::Dashed,
                        line_width: BOX_WIDTH,
                    },
                ));
                layers.push(legend_layer(
                    "Component",
                    NEUTRAL_COLOR,
                    OverlayGeometry::Polygon {
                        vertices: Vec::new(),
                        fill_opacity: 0.15,
                        outline: Some(LinePattern::Solid),
                        line_width: COMPONENT_WIDTH,
                    },
                ));
                if drawables.compensation.is_some() {
                    layers.push(legend_layer(
                        "Compensation",
                        NEUTRAL_COLOR,
                        OverlayGeometry::Polygon {
                            vertices: Vec::new(),
                            fill_opacity: 0.3,
                            outline: Some(LinePattern::Dotted),
                            line_width: COMPENSATION_WIDTH,
                        },
                    ));
                }
                layers.push(legend_layer(
                    "Physical feasibility",
                    HULL_COLOR,
                    OverlayGeometry::Polyline {
                        points: Vec::new(),
                        pattern: LinePattern::Solid,
                        line_width: HULL_TILE_WIDTH,
                    },
                ));
            }
            tiles.push(overlay_svg(
                &layers,
                &OverlayOptions::default(),
                &PlotOptions {
                    title,
                    x_label: labels[0].into(),
                    y_label: labels[1].into(),
                    ..options.plot_options(tile_size)
                },
            )?);
        }
    }
    svg_grid_with_title(
        &tiles,
        grid_columns,
        &format!(
            "Component {}: {} solution spaces",
            index + 1,
            component_name(component)
        ),
        options.plot_options(tile_size).title_font_size,
    )
}

/// Return the grid of the solution-space figure of a component: the default tile size in pixels and the column
/// count. Two coordinates give 2D tiles of 420 x 360 pixels in three columns; three coordinates give 3D tiles of
/// 420 x 460 pixels in two columns. The figure and the size check of [`UavFigureOptions::largest_figure_sizes`] both
/// take the grid from here.
const fn solution_space_grid(three_coordinates: bool) -> ([u32; 2], usize) {
    if three_coordinates {
        (TILE_3D, 2)
    } else {
        (TILE_2D, 3)
    }
}

/// Return the family result of each kind that ran, for one component: box, component, and with step 4 compensation.
fn family_results<'a>(
    inputs: &UavFigureInputs<'a>,
    index: usize,
) -> Vec<(FamilyKind, &'a FamilyOptimizationResult)> {
    let mut families = vec![
        (FamilyKind::Box, &inputs.box_families[index]),
        (
            FamilyKind::Component,
            &inputs.component_families[index].family,
        ),
    ];
    if let Some(study) = inputs.compensation {
        families.push((FamilyKind::Compensation, study.families()[index]));
    }
    families
}

/// Draw the cost figure of one component: the family cost of each assignment against its number of component
/// designs, with the cheapest cost of each number and the independent designs.
///
/// The title states the economies-of-scale exponent and the complexity cost with four significant digits
/// (`options.cost_parameters_in_title`), or reads `<name>: cost against the number of designs`.
fn cost_figure(
    inputs: &UavFigureInputs<'_>,
    component: QuadrotorComponent,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let index = component.output_column();
    let mut layers = Vec::new();
    for (kind, result) in family_results(inputs, index) {
        let (color, shape, pattern) = kind.cost_style();
        let points: Vec<(usize, f64)> = result
            .candidates
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|candidate| candidate.design.is_some())
            .filter_map(|candidate| {
                candidate
                    .cost
                    .filter(|cost| cost.is_finite())
                    .map(|cost| (candidate.assignment.number_of_groups(), cost))
            })
            .collect();
        if points.is_empty() {
            continue;
        }
        layers.push(OverlayLayer {
            label: format!("{} assignments", kind.label()),
            color,
            geometry: OverlayGeometry::Markers {
                points: points.iter().map(|&(n, cost)| [n as f64, cost]).collect(),
                shape,
                size: ASSIGNMENT_MARKER,
            },
        });
        layers.push(OverlayLayer {
            label: format!("{} cheapest", kind.label()),
            color,
            geometry: OverlayGeometry::Polyline {
                points: cheapest_per_design_count(&points)
                    .into_iter()
                    .map(|(n, cost)| [n as f64, cost])
                    .collect(),
                pattern,
                line_width: CHEAPEST_WIDTH,
            },
        });
    }
    let independent = inputs.independent.component_total_cost[index];
    if independent.is_finite() {
        layers.push(OverlayLayer {
            label: "Independent designs".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Markers {
                points: vec![[inputs.problem.variant_names.len() as f64, independent]],
                shape: MarkerShape::Cross,
                size: INDEPENDENT_MARKER,
            },
        });
    }
    let name = component_name(component);
    let title = if options.cost_parameters_in_title {
        format!(
            "{name}: e = {}, complexity cost {}",
            g4(inputs.problem.economies_of_scale_factor),
            g4(inputs.problem.complexity_cost)
        )
    } else {
        format!("{name}: cost against the number of designs")
    };
    overlay_svg(
        &layers,
        &OverlayOptions {
            integer_x_ticks: true,
        },
        &PlotOptions {
            title,
            x_label: "Number of component designs".into(),
            y_label: "Cost [$]".into(),
            ..options.plot_options(COST_FIGURE)
        },
    )
}

/// The commonality evidence of one family search, which holds the witness of each feasible pattern.
///
/// The box family has none (its starts are the midpoints of the group bounds). The component family reads the
/// component family search of step 3; the compensation family reads the shared family searches of step 4 for the
/// four shared components and the propeller family search for the propeller.
fn commonality<'a>(
    inputs: &UavFigureInputs<'a>,
    kind: FamilyKind,
    index: usize,
) -> Option<&'a CommonalityValidationResult> {
    match kind {
        FamilyKind::Box => None,
        FamilyKind::Component => Some(&inputs.component_families[index].commonality),
        FamilyKind::Compensation => inputs.compensation.map(|study| {
            &study
                .shared_families
                .get(index)
                .unwrap_or(&study.propeller_family)
                .commonality
        }),
    }
}

/// Bounds, start, and optimized design of one group of an assignment.
struct GroupGeometry {
    /// Lower bounds of the group design.
    lower: Array1<f64>,
    /// Upper bounds of the group design.
    upper: Array1<f64>,
    /// Start of the group, or `None` when no start is known.
    start: Option<Array1<f64>>,
    /// Optimized design of the group, only with a finite cost and a complete finite design.
    optimized: Option<Array1<f64>>,
}

/// Return the bounds, the start, and the optimized design of each group of one searched candidate.
///
/// Group `g` occupies the packed coordinates `g * width .. (g + 1) * width` of the candidate bounds and design.
/// The start of a box group is the midpoint of its bounds. The start of a region group is the witness of the
/// feasible commonality pattern whose members are the group members; a group without such a pattern has no start.
fn group_geometry(
    candidate: &FamilyOptimizationCandidate,
    bounds: &DesignBox,
    width: usize,
    kind: FamilyKind,
    commonality: Option<&CommonalityValidationResult>,
) -> Result<Vec<GroupGeometry>> {
    let assignment = &candidate.assignment;
    let groups = assignment.number_of_groups();
    if bounds.dimension() != groups * width {
        return Err(DesignOptError::InvalidInput(
            "assignment bounds must hold one box per group".into(),
        ));
    }
    let block = |values: &Array1<f64>, group: usize| -> Array1<f64> {
        values
            .slice_axis(
                ndarray::Axis(0),
                ndarray::Slice::from(group * width..(group + 1) * width),
            )
            .to_owned()
    };
    let finite_cost = candidate.cost.is_some_and(f64::is_finite);
    let design = candidate.design.as_ref().filter(|design| {
        finite_cost && design.len() == groups * width && design.iter().all(|v| v.is_finite())
    });
    Ok(assignment
        .memberships()
        .iter()
        .enumerate()
        .map(|(group, members)| {
            let lower = block(bounds.lower(), group);
            let upper = block(bounds.upper(), group);
            let start = match kind {
                FamilyKind::Box => Some((&lower + &upper) * 0.5),
                _ => commonality.and_then(|evidence| {
                    evidence
                        .patterns
                        .iter()
                        .position(|pattern| {
                            pattern.len() == assignment.groups().len()
                                && pattern
                                    .iter()
                                    .enumerate()
                                    .all(|(product, &member)| member == members.contains(&product))
                        })
                        .and_then(|row| evidence.designs.get(row))
                        .filter(|witness| witness.len() == width)
                        .cloned()
                }),
            };
            GroupGeometry {
                optimized: design.map(|design| block(design, group)),
                lower,
                upper,
                start,
            }
        })
        .collect())
}

/// Draw the figure of one searched assignment of one component and family search: the solution space of each
/// product in the color of its group, the catalogue hull, and per group the bounds, the start, and the optimized
/// design.
#[allow(
    clippy::too_many_arguments,
    reason = "The study inputs, geometry, component, family kind, candidate, bounds, and display settings are independent inputs."
)]
fn assignment_figure(
    inputs: &UavFigureInputs<'_>,
    drawables: &Drawables,
    component: QuadrotorComponent,
    kind: FamilyKind,
    candidate: &FamilyOptimizationCandidate,
    bounds: &DesignBox,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let index = component.output_column();
    let columns = component_columns(component);
    let width = columns.len();
    let labels = axis_labels(component);
    let names = &inputs.problem.variant_names;
    let assignment = &candidate.assignment;
    let geometry = group_geometry(
        candidate,
        bounds,
        width,
        kind,
        commonality(inputs, kind, index),
    )?;
    let one_based: Vec<String> = assignment
        .groups()
        .iter()
        .map(|group| (group + 1).to_string())
        .collect();
    let title = format!(
        "{}, {}: groups [{}]; cost {}",
        component_name(component),
        kind.label(),
        one_based.join(", "),
        candidate
            .cost
            .filter(|cost| cost.is_finite())
            .map_or_else(|| "unavailable".to_string(), g4)
    );
    let region = |product: usize| -> Option<&DrawableHull> {
        match kind {
            FamilyKind::Box => None,
            FamilyKind::Component => drawables.component[product][index].as_ref(),
            FamilyKind::Compensation => drawables
                .compensation
                .as_ref()
                .and_then(|regions| regions[product][index].as_ref()),
        }
    };
    let catalogue = drawables.catalogue[index].as_ref();
    let any_start = geometry.iter().any(|group| group.start.is_some());
    let any_optimized = geometry.iter().any(|group| group.optimized.is_some());
    let member_names = |group: usize| -> String {
        assignment.memberships()[group]
            .iter()
            .map(|&product| names[product])
            .collect::<Vec<_>>()
            .join(", ")
    };
    let member_fill = if kind == FamilyKind::Box { 0.0 } else { 0.1 };
    if width == 3 {
        let mut scene = Scene3d {
            title,
            ..Default::default()
        };
        for (product, &group) in assignment.groups().iter().enumerate() {
            let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
            if kind == FamilyKind::Box {
                let (lower, upper) = product_box(inputs.spaces, product, &columns);
                box_scene_3d(
                    &mut scene,
                    &lower,
                    &upper,
                    color,
                    LinePattern::Solid,
                    MEMBER_WIDTH,
                )?;
            } else if let Some(hull) = region(product) {
                hull_scene_3d(
                    &mut scene,
                    hull,
                    color,
                    member_fill,
                    LinePattern::Solid,
                    MEMBER_WIDTH,
                );
            }
        }
        if let Some(hull) = catalogue {
            hull_scene_3d(
                &mut scene,
                hull,
                HULL_COLOR,
                0.0,
                LinePattern::Solid,
                HULL_ASSIGNMENT_WIDTH,
            );
        }
        for (group, values) in geometry.iter().enumerate() {
            let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
            box_scene_3d(
                &mut scene,
                &values.lower,
                &values.upper,
                color,
                LinePattern::Dashed,
                BOX_WIDTH,
            )?;
            for (design, radius) in [
                (&values.start, START_RADIUS),
                (&values.optimized, OPTIMIZED_RADIUS),
            ] {
                if let Some(design) = design {
                    scene.points.push(Point3d {
                        position: [design[0], design[1], design[2]],
                        color,
                        radius,
                    });
                }
            }
            scene.legend.push(SceneLegendEntry {
                label: format!("Group {}: {}", group + 1, member_names(group)),
                color,
                // Box members are outlines only, so a surface key would have no triangle to take its opacity from.
                symbol: if kind == FamilyKind::Box {
                    SceneSymbol::Line
                } else {
                    SceneSymbol::Surface
                },
            });
        }
        scene.legend.push(SceneLegendEntry {
            label: "Group bounds".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::DashedLine,
        });
        // No key for the start and optimized points: a scene point key counts the points of its color, and
        // these points take the group colors, so a neutral key would state a wrong count (module doc, Limits).
        if catalogue.is_some() {
            scene.legend.push(SceneLegendEntry {
                label: "Physical feasibility".into(),
                color: HULL_COLOR,
                symbol: SceneSymbol::Line,
            });
        }
        let camera = Camera3d {
            normalize_axes: true,
            axis_labels: [labels[0], labels[1], labels[2]].map(String::from),
            ..Default::default()
        };
        return scene3d_svg(&scene, &camera, &options.plot_options(ASSIGNMENT_FIGURE));
    }
    let mut layers = Vec::new();
    for (product, &group) in assignment.groups().iter().enumerate() {
        let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
        if kind == FamilyKind::Box {
            let (lower, upper) = product_box(inputs.spaces, product, &columns);
            box_layer_2d(
                &mut layers,
                &lower,
                &upper,
                color,
                LinePattern::Solid,
                MEMBER_WIDTH,
            );
        } else if let Some(hull) = region(product) {
            hull_layer_2d(
                &mut layers,
                hull,
                color,
                member_fill,
                LinePattern::Solid,
                MEMBER_WIDTH,
            );
        }
    }
    if let Some(hull) = catalogue {
        hull_layer_2d(
            &mut layers,
            hull,
            HULL_COLOR,
            0.0,
            LinePattern::Solid,
            HULL_ASSIGNMENT_WIDTH,
        );
    }
    for (group, values) in geometry.iter().enumerate() {
        let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
        box_layer_2d(
            &mut layers,
            &values.lower,
            &values.upper,
            color,
            LinePattern::Dashed,
            BOX_WIDTH,
        );
        for (design, shape) in [
            (&values.start, MarkerShape::Cross),
            (&values.optimized, MarkerShape::Circle),
        ] {
            if let Some(design) = design {
                layers.push(OverlayLayer {
                    label: String::new(),
                    color,
                    geometry: OverlayGeometry::Markers {
                        points: vec![[design[0], design[1]]],
                        shape,
                        size: DESIGN_MARKER,
                    },
                });
            }
        }
    }
    for group in 0..geometry.len() {
        layers.push(legend_layer(
            &format!("Group {}: {}", group + 1, member_names(group)),
            PRODUCT_COLORS[group % PRODUCT_COLORS.len()],
            OverlayGeometry::Polygon {
                vertices: Vec::new(),
                fill_opacity: member_fill,
                outline: Some(LinePattern::Solid),
                line_width: MEMBER_WIDTH,
            },
        ));
    }
    layers.push(legend_layer(
        "Group bounds",
        NEUTRAL_COLOR,
        OverlayGeometry::Polyline {
            points: Vec::new(),
            pattern: LinePattern::Dashed,
            line_width: BOX_WIDTH,
        },
    ));
    for (shown, label, shape) in [
        (any_start, "Start", MarkerShape::Cross),
        (any_optimized, "Optimized design", MarkerShape::Circle),
    ] {
        if shown {
            layers.push(legend_layer(
                label,
                NEUTRAL_COLOR,
                OverlayGeometry::Markers {
                    points: Vec::new(),
                    shape,
                    size: DESIGN_MARKER,
                },
            ));
        }
    }
    if catalogue.is_some() {
        layers.push(legend_layer(
            "Physical feasibility",
            HULL_COLOR,
            OverlayGeometry::Polyline {
                points: Vec::new(),
                pattern: LinePattern::Solid,
                line_width: HULL_ASSIGNMENT_WIDTH,
            },
        ));
    }
    overlay_svg(
        &layers,
        &OverlayOptions::default(),
        &PlotOptions {
            title,
            x_label: labels[0].into(),
            y_label: labels[1].into(),
            ..options.plot_options(ASSIGNMENT_FIGURE)
        },
    )
}

/// Draw the run-distribution figure of the metaheuristic study of one component: histograms of the final costs,
/// of the finite-cost assignment counts, and of the run times of the GA runs.
///
/// The cost panel holds the finite run costs (automatic bins), a solid `Best` line at the best cost, and a dashed
/// `Median` line at the median of the finite costs; without a finite cost it shows `No finite results`. The count
/// panel holds the finite-cost assignment count of every run in unit bins centered on the integers. The runtime
/// panel holds the run time of every run (automatic bins) and a dashed `Median` line. The title names the failed
/// runs, because the cost panel leaves them out. Without `options.metaheuristic_median`, no panel draws a `Median`
/// line; without `options.metaheuristic_runtime`, the figure holds the cost and count panels in two columns.
fn run_distribution_figure(
    study: &ComponentMetaheuristic,
    component: QuadrotorComponent,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let statistics = &study.statistics;
    let panel = |x_label: &str| PlotOptions {
        x_label: x_label.into(),
        y_label: "Number of runs".into(),
        ..options.plot_options(RUN_PANEL)
    };
    let median = |summary: Option<f64>| {
        summary
            .filter(|_| options.metaheuristic_median)
            .map(|value| HistogramMarker {
                value,
                label: "Median".into(),
                dashed: true,
            })
    };
    let costs: Vec<f64> = study
        .runs
        .iter()
        .filter_map(|run| run.cost.filter(|cost| cost.is_finite()))
        .collect();
    let best = statistics.best_cost.map(|value| HistogramMarker {
        value,
        label: "Best".into(),
        dashed: false,
    });
    let cost_markers: Vec<HistogramMarker> = best
        .into_iter()
        .chain(median(
            statistics.cost_summary.map(|summary| summary.median),
        ))
        .collect();
    let counts: Vec<f64> = study
        .runs
        .iter()
        .map(|run| run.finite_cost_assignments as f64)
        .collect();
    let times: Vec<f64> = study.runs.iter().map(|run| run.elapsed_seconds).collect();
    let time_markers: Vec<HistogramMarker> =
        median(statistics.runtime_summary.map(|summary| summary.median))
            .into_iter()
            .collect();
    let mut panels = vec![
        histogram_svg(
            &costs,
            HistogramBins::Auto,
            &cost_markers,
            &panel("Final cost [$]"),
        )?,
        histogram_svg(
            &counts,
            HistogramBins::Integers,
            &[],
            &panel("Finite-cost assignments"),
        )?,
    ];
    if options.metaheuristic_runtime {
        panels.push(histogram_svg(
            &times,
            HistogramBins::Auto,
            &time_markers,
            &panel("Runtime [s]"),
        )?);
    }
    let runs = study.runs.len();
    svg_grid_with_title(
        &panels,
        panels.len(),
        &format!(
            "{} metaheuristic runs (N = {runs}, failed = {})",
            component_name(component),
            runs - statistics.finite_runs
        ),
        options.plot_options(RUN_PANEL).title_font_size,
    )
}

/// Draw the B-space work counts of one product of step 4: the base-model rows of each A-space iteration.
///
/// Input: the evaluation series of the product. The counts form a dashed blue line with markers over the one-based
/// iteration numbers; a missing count is a gap (NaN, marked on the axis), never zero. When a consolidation iteration
/// follows the last exploration iteration, a reference line at `exploration_end + 1.5`, the boundary between the two
/// phases on the one-based axis, is labeled `end of exploration`. The title gives the observed subtotal or says
/// `no available counts`. Size: 640 x 400 pixels, scaled by `options`. Errors: those of `diagnostic_svg`.
fn work_count_figure(series: &EvaluationSeries, options: &UavFigureOptions) -> Result<SvgPlot> {
    let count = series.iteration_evaluations.len();
    let points: Vec<[f64; 2]> = series
        .iteration_evaluations
        .iter()
        .enumerate()
        .map(|(index, rows)| {
            [
                (index + 1) as f64,
                rows.map_or(f64::NAN, |rows| rows as f64),
            ]
        })
        .collect();
    let references: Vec<ReferenceLine> = series
        .exploration_end
        .filter(|end| end + 1 < count)
        .map(|end| ReferenceLine::Vertical {
            value: end as f64 + 1.5,
            label: "end of exploration".into(),
            color: NEUTRAL_COLOR,
        })
        .into_iter()
        .collect();
    let subtotal = series
        .observed_subtotal
        .map_or("no available counts".to_string(), |rows| {
            format!("observed subtotal {rows}")
        });
    diagnostic_svg(
        &[Series2d {
            label: String::new(),
            points,
            color: BLUE,
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            dashed: true,
        }],
        &[],
        &references,
        &PlotOptions {
            title: format!("Compensation evaluations per iteration ({subtotal})"),
            x_label: "Iteration".into(),
            y_label: "Base-model evaluations".into(),
            ..options.plot_options(WORK_COUNT_FIGURE)
        },
    )
}

/// Draw the convergence figures of every SSO search of each product and, with step 4, the work counts, and hand
/// each to `sink`.
///
/// For each product `p` (one-based), in product order: the views of `sso_metric_views` with the default options of
/// the box search (`product-<p>/box/<View>`) and of the component search (`product-<p>/component/<View>`), then with
/// step 4 those of the A-space search (`product-<p>/compensation/<View>`) and the work-count figure
/// (`product-<p>/compensation/evaluations-per-iteration`). The convergence views keep their own sizes and text sizes.
/// A search without retained iterations gives no view. Output: the number of figures handed to `sink`.
/// Errors: those of the history conversion, of the plot functions, and of `sink`.
fn search_metric_figures(
    inputs: &UavFigureInputs<'_>,
    options: &UavFigureOptions,
    sink: &mut dyn FnMut(NamedPlot) -> Result<()>,
) -> Result<usize> {
    let metric = SsoMetricOptions::default();
    let mut count = 0;
    for (index, product) in inputs.spaces.products.iter().enumerate() {
        let folder = format!("product-{}", index + 1);
        let mut views = vec![
            (
                FamilyKind::Box,
                sso_metric_views(&box_run_history(&product.box_search)?, &metric)?,
            ),
            (
                FamilyKind::Component,
                sso_metric_views(&component_run_history(&product.component_search)?, &metric)?,
            ),
        ];
        if let Some(study) = inputs.compensation {
            views.push((
                FamilyKind::Compensation,
                sso_metric_views(
                    &component_run_history(&study.shared_spaces[index])?,
                    &metric,
                )?,
            ));
        }
        for (kind, kind_views) in views {
            for view in kind_views {
                sink(NamedPlot {
                    name: format!("{folder}/{}/{}", kind.as_str(), view.name),
                    plot: view.plot,
                })?;
                count += 1;
            }
        }
        if let Some(study) = inputs.compensation {
            sink(NamedPlot {
                name: format!("{folder}/compensation/evaluations-per-iteration"),
                plot: work_count_figure(&study.evaluation_series[index], options)?,
            })?;
            count += 1;
        }
    }
    Ok(count)
}

/// Build every figure of the study in the drawing order of the figure contract and hand each to `sink` at once.
///
/// Inputs: the results of a completed study (`inputs`); the case figures to draw (`selection`); the display settings
/// (`options`: sizes, text sizes, and the median, runtime, and cost-title toggles); `sink` receives each figure as a
/// [`NamedPlot`] whose name is its path below the run folder without extension, such as
/// `component-1-motor/solution-spaces`; `progress` receives the progress lines. The binary saves each figure with
/// `out.write_svg(&format!("{}.svg", name), &plot)`.
///
/// Order and progress lines: with `selection.search_metric_figures`, first `Drawing the convergence figures of every
/// SSO search.`, the convergence and work-count figures of each product (`search_metric_figures`), and
/// `Convergence figures: {t:.1} s.`; these figures need no region geometry. Then the call reconstructs every region
/// and catalogue hull, and when one cannot be reconstructed, it prints
/// `{n} solution-space regions or catalogue hulls cannot be reconstructed and are not drawn.` Then, for
/// each component in design-column order: `Drawing the figures of component {name}.`, the solution-space figure
/// `component-<k>-<name>/solution-spaces`, the cost figure `component-<k>-<name>/cost-vs-number-of-designs`, with
/// `selection.assignment_figures` the assignment figures of each family search that ran (box, component, then
/// compensation) as `component-<k>-<name>/<kind>/assignment-<n>` (`n` the one-based position of the candidate in
/// the family result; a candidate without bounds had no cost search and gets no figure),
/// with step 6 the run-distribution figure `component-<k>-<name>/metaheuristic-run-distributions`, and
/// `Figures of component {name}: {t:.1} s.`
///
/// Output: the number of figures handed to the sink. The function draws only; it saves nothing itself.
/// Errors: `InvalidInput` from [`UavFigureOptions::validate`], before any figure is drawn, and when the result lists
/// do not hold one entry per product and component; the errors of the plot functions; the first error of `sink`,
/// which stops the call.
pub fn write_family_figures(
    inputs: &UavFigureInputs<'_>,
    selection: &FigureSelection,
    options: &UavFigureOptions,
    sink: &mut dyn FnMut(NamedPlot) -> Result<()>,
    progress: &mut dyn FnMut(&str),
) -> Result<FigureCount> {
    options.validate()?;
    let products = inputs.problem.variant_names.len();
    let components = QuadrotorComponent::all().len();
    if inputs.spaces.products.len() != products
        || inputs.box_families.len() != components
        || inputs.component_families.len() != components
        || inputs
            .metaheuristic
            .is_some_and(|study| study.len() != components)
        || inputs.compensation.is_some_and(|study| {
            study.shared_spaces.len() != products
                || study.propeller_spaces.len() != products
                || study.evaluation_series.len() != products
        })
    {
        return Err(DesignOptError::InvalidInput(
            "the figures need one solution space per product and one family result per component"
                .into(),
        ));
    }
    let mut count = FigureCount::default();
    if selection.search_metric_figures {
        let started = Instant::now();
        progress("Drawing the convergence figures of every SSO search.");
        count.case += search_metric_figures(inputs, options, sink)?;
        progress(&format!(
            "Convergence figures: {:.1} s.",
            started.elapsed().as_secs_f64()
        ));
    }
    let drawables = Drawables::new(inputs);
    if drawables.undrawn > 0 {
        progress(&format!(
            "{} solution-space regions or catalogue hulls cannot be reconstructed and are not drawn.",
            drawables.undrawn
        ));
    }
    for component in QuadrotorComponent::all() {
        let started = Instant::now();
        let name = component_name(component);
        progress(&format!("Drawing the figures of component {name}."));
        let folder = format!("component-{}-{name}", component.output_column() + 1);
        sink(NamedPlot {
            name: format!("{folder}/solution-spaces"),
            plot: solution_space_figure(inputs, &drawables, component, options)?,
        })?;
        sink(NamedPlot {
            name: format!("{folder}/cost-vs-number-of-designs"),
            plot: cost_figure(inputs, component, options)?,
        })?;
        count.summary += 2;
        if selection.assignment_figures {
            for (kind, result) in family_results(inputs, component.output_column()) {
                let candidates = result.candidates.as_deref().unwrap_or_default();
                for (position, candidate) in candidates.iter().enumerate() {
                    // A candidate without bounds was rejected before any cost search.
                    let Some(bounds) = &candidate.bounds else {
                        continue;
                    };
                    sink(NamedPlot {
                        name: format!("{folder}/{}/assignment-{}", kind.as_str(), position + 1),
                        plot: assignment_figure(
                            inputs, &drawables, component, kind, candidate, bounds, options,
                        )?,
                    })?;
                    count.case += 1;
                }
            }
        }
        if let Some(study) = inputs.metaheuristic {
            sink(NamedPlot {
                name: format!("{folder}/metaheuristic-run-distributions"),
                plot: run_distribution_figure(
                    &study[component.output_column()],
                    component,
                    options,
                )?,
            })?;
            count.summary += 1;
        }
        progress(&format!(
            "Figures of component {name}: {:.1} s.",
            started.elapsed().as_secs_f64()
        ));
    }
    Ok(count)
}

#[cfg(test)]
#[path = "../tests/private/uav_figure_numbers.rs"]
mod uav_figure_numbers;
