//! Figures of the quadrotor product-family study (`uav_product_family`): the geometry of the study regions and
//! catalogue hulls, and the assembly of every figure from the plain figure record `uav_results::UavFigureData`.
//!
//! Behavior: [`write_family_figures`] builds the figures of a study from its figure data in a fixed order and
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
//! triangulated hull. `UavFigureData::from_study` reconstructs every region and hull once, and every
//! figure reads the polytopes of the record, so a figure computes no hull and a saved record redraws
//! the same figures. [`region_geometry`] states why the figures do not use `PlanarRegion::convex_hull`.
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
//! in two columns, the cost figure 640 x 396 (landscape: width / height is the golden ratio), an
//! assignment figure 480 x 480 (square, for its 3D view), and a run-distribution panel 400 x 247
//! pixels (landscape). `figure_size` scales every size and every text size in proportion.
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
use designopt_sso::family::FamilyOptimizationResult;
use ndarray::{Array1, Array2};

use crate::uav_product_family::{
    CompensationStudy, ComponentFamilySearch, ComponentMetaheuristic, EvaluationSeries,
    IndependentDesigns, SolutionSpaceStep, quartile_summary,
};
use crate::uav_results::{
    AssignmentGeometry, ComponentFigureData, MAXIMUM_PRODUCTS, MetaheuristicSummary, Polytope,
    UavFigureData,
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

    /// Return the kind that a name selects under the choice-name rule of `designopt_core::choice_names` or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["box", "component", "compensation"]) {
            Some("box") => Some(Self::Box),
            Some("component") => Some(Self::Component),
            Some("compensation") => Some(Self::Compensation),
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
    fn drawable(&self, unit_rows: &[Vec<f64>]) -> Polytope {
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
        Polytope {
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
pub fn region_geometry(region: &Region) -> Option<Polytope> {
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
pub fn catalogue_hull_geometry(hull: &CatalogueHull, domain: &DesignBox) -> Result<Polytope> {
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
/// [`UavFigureOptions::figure_size`] replaces. It is the full-width landscape size of
/// `designopt_plotting::style::figure_size` (width / height is the golden ratio).
const COST_FIGURE: [u32; 2] = [640, 396];
/// Default size of one 2D solution-space tile in pixels. The tiles of a grid keep their size, because the tile
/// count sets the frame.
const TILE_2D: [u32; 2] = [420, 360];
/// Default size of one 3D solution-space tile in pixels, kept as [`TILE_2D`].
const TILE_3D: [u32; 2] = [420, 460];
/// Default size of one assignment figure in pixels: the full-width square size of
/// `designopt_plotting::style::figure_size`, because a 3D view fills a square region.
const ASSIGNMENT_FIGURE: [u32; 2] = [480, 480];
/// Default size of one run-distribution panel in pixels: a landscape histogram panel, 400 pixels wide and
/// 400 / 1.618 = 247 pixels high (the golden ratio).
const RUN_PANEL: [u32; 2] = [400, 247];
/// Default size of the compensation work-count figure in pixels: the full-width landscape size, as
/// [`COST_FIGURE`].
const WORK_COUNT_FIGURE: [u32; 2] = [640, 396];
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
const SMALLEST_FIGURE_SIZE: [u32; 2] = [384, 320];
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
    /// figure 640 x 396, an assignment figure 480 x 480, a run-distribution panel 400 x 247, and the compensation
    /// work-count figure 640 x 396 pixels. The cost, work-count, and run-distribution sizes are landscape (width /
    /// height is the golden ratio), the assignment figure is square, and the tiles keep their size, because the tile
    /// count sets the frame of a solution-space figure. `Some([W, H])` scales every default width by `W / 640` and
    /// every default height by `H / 396`, rounded to whole pixels, so the cost figure gets `W x H`.
    ///
    /// The text scales with the figures: every text size (general text, tick labels, axis labels, titles, grid
    /// titles, and legend entries) is its default size times `s = min(W / 640, H / 396)`, so `[1280, 792]` doubles
    /// the text and `None` keeps it. The reference size of the rule is the default cost figure, so the default
    /// figures keep the default text sizes. Reason: the layout bands of a figure (title, legend rows, tick labels, axis
    /// labels) grow with their text, so a reduced figure with full-size text keeps a small data area, and its legend
    /// can leave none. With scaled text, a figure at another base size is close to the default figure drawn larger
    /// or smaller. The smaller of the two factors keeps text that fits the default figure inside the scaled figure in
    /// both directions. Tradeoff: marker sizes and line widths keep their pixel values, so they are relatively larger
    /// in a reduced figure. The SSO convergence views keep their own sizes and text sizes.
    ///
    /// [`UavFigureOptions::validate`] rejects a width below 384 or a height below 320 pixels and a size that makes
    /// any figure or panel larger than 8192 pixels per side (the panel limit of a figure grid), so no figure fails in
    /// the middle of a run. 384 x 320 is the smallest size at which every figure of a study draws: below it, a
    /// run-distribution panel (400 x 247 at the default size) is narrower than 240 or lower than 200 pixels, the
    /// panel minimum of `PlotOptions::validate`. Drawing the figures of a small study with step 4 at decreasing sizes
    /// confirms that every figure, the 2D solution-space tiles included, draws at 384 x 320. The two limits apply
    /// separately, so the rule stays simple; a narrower but much higher figure can still draw. At 384 x 320, every
    /// panel is at least 240 x 200 pixels. DesignOptPy accepts any positive size and gives it in inches; 1 inch is
    /// 100 pixels here.
    ///
    /// PNG copies (`RunOptions::figure_formats` with `Png`) have a smaller range: [`UavFigureOptions::validate_formats`]
    /// rejects a size whose largest composed figure needs a PNG copy beyond the raster limits (each side at most
    /// 16384 and the area at most 16,777,216 pixels at 2 raster pixels per SVG pixel), and names the largest size of
    /// the same proportions that fits. At the default proportions, that is 1206 x 746 pixels for the five products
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
    /// Input: these settings. Output: `Ok(())` for `figure_size` `None`, or for a size of at least 384 x 320
    /// pixels whose scaled figures and panels (the rule of [`UavFigureOptions::figure_size`], rounded to whole
    /// pixels) are at most 8192 pixels per side.
    /// Errors (`InvalidInput`): `figure_size {w}x{h} is smaller than 384 x 320 pixels, the smallest size at which
    /// every figure draws` for a smaller width or height (a zero entry included); `figure_size {w}x{h} makes a figure
    /// panel larger than 8192 pixels per side` for a panel above the upper limit.
    pub fn validate(&self) -> Result<()> {
        let Some([width, height]) = self.figure_size else {
            return Ok(());
        };
        if width < SMALLEST_FIGURE_SIZE[0] || height < SMALLEST_FIGURE_SIZE[1] {
            return Err(DesignOptError::InvalidInput(format!(
                "figure_size {width}x{height} is smaller than 384 x 320 pixels, the smallest size at which every figure draws"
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
    /// 2 raster pixels per SVG pixel), and a composed figure is larger than its panels: a solution-space figure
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
    /// {W'}x{H'} (an SVG-only run accepts {W}x{H})`. `{W}x{H}` is the requested size (640x396 without `figure_size`),
    /// `{figure}` the first figure kind that does not fit, and `{raster error}` the message of `png_raster_size`.
    /// `{W'}x{H'}` is the largest size of at least 384 x 320 pixels whose height is `round(W' H / W)` and whose
    /// figures all fit. When no such size exists, `no figure_size of these proportions allows PNG copies` replaces
    /// the clause of the largest size. For the quadrotor study, `1920x1188` makes the 2D solution-space figure
    /// 3780 x 2230 pixels and the 3D one 2520 x 4210 pixels; their PNG copies of 7560 x 4460 and 5040 x 8420 pixels
    /// hold more than 16,777,216 pixels, and the largest size of these proportions for PNG copies is 1206x746.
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

    /// Return the largest figure size with the proportions of `figure_size` (640 x 396 without it) whose figures
    /// all fit a PNG copy, or `None` when no such size exists.
    ///
    /// The scan grows the width `W'` from 384 to the requested width `W`, with the height `round(W' H / W)`, and
    /// skips heights below 320 (the smallest size of [`UavFigureOptions::validate`]). Every figure size grows with
    /// `W'`, so the first size that does not fit ends the scan, and the size before it is the largest that fits.
    /// The scan takes at most `W - 383` steps (`validate` keeps `W` below about 12500 pixels), and each step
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
    /// `None` keeps `size`. `Some([W, H])` gives `[round(w W / 640), round(h H / 396)]` for `size = [w, h]`, the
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
    /// sizes (12, 14, 16, 18, and 14 pixels by default) multiplied by the text scale `s = min(W / 640, H / 396)`, or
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

/// Results of a completed study, the input of `UavFigureData::from_study`.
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

/// Add the 2D layers of a drawable hull: one polygon of its outline.
fn hull_layer_2d(
    layers: &mut Vec<OverlayLayer>,
    hull: &Polytope,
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
    hull: &Polytope,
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
                    closed_surface: false,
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

/// Return whether step 4 ran for a component: its figure data holds a compensation family search.
fn has_compensation(component: &ComponentFigureData) -> bool {
    component
        .families
        .iter()
        .any(|family| family.kind == FamilyKind::Compensation)
}

/// Draw the solution-space figure of one component: a tile of all products, then one tile per product.
fn solution_space_figure(
    data: &UavFigureData,
    figure: &ComponentFigureData,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let component = figure.name;
    let index = component.output_column();
    let labels = axis_labels(component);
    let names = &data.products;
    let products = names.len();
    let three = figure.columns.len() == 3;
    let (tile_size, grid_columns) = solution_space_grid(three);
    let catalogue = figure.catalogue_hull.as_ref();
    let compensation = has_compensation(figure);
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
            names[tile - 1].clone()
        };
        if three {
            let mut scene = Scene3d {
                title,
                ..Default::default()
            };
            for &product in &shown {
                let color = PRODUCT_COLORS[product];
                let space = &figure.spaces[product];
                box_scene_3d(
                    &mut scene,
                    &space.box_lower,
                    &space.box_upper,
                    color,
                    LinePattern::Dashed,
                    BOX_WIDTH,
                )?;
                if let Some(hull) = &space.component {
                    hull_scene_3d(
                        &mut scene,
                        hull,
                        color,
                        0.15,
                        LinePattern::Solid,
                        COMPONENT_WIDTH,
                    );
                }
                if let Some(hull) = &space.compensation {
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
                        label: name.clone(),
                        color: PRODUCT_COLORS[product],
                        symbol: SceneSymbol::Surface,
                    });
                }
                let mut kinds = vec![
                    ("Box-shaped", SceneSymbol::DashedLine),
                    ("Component", SceneSymbol::Line),
                ];
                if compensation {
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
                let space = &figure.spaces[product];
                box_layer_2d(
                    &mut layers,
                    &space.box_lower,
                    &space.box_upper,
                    color,
                    LinePattern::Dashed,
                    BOX_WIDTH,
                );
                if let Some(hull) = &space.component {
                    hull_layer_2d(
                        &mut layers,
                        hull,
                        color,
                        0.15,
                        LinePattern::Solid,
                        COMPONENT_WIDTH,
                    );
                }
                if let Some(hull) = &space.compensation {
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
                if compensation {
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

/// Draw the cost figure of one component: the family cost of each assignment against its number of component
/// designs, with the cheapest cost of each number and the independent designs.
///
/// An assignment enters with its number of groups when it has a finite cost. A finite cost belongs to a verified
/// design, so the figure needs no design coordinates; the assignment figures check them. The title states the
/// economies-of-scale exponent and the complexity cost with four significant digits
/// (`options.cost_parameters_in_title`), or reads `<name>: cost against the number of designs`.
fn cost_figure(
    data: &UavFigureData,
    figure: &ComponentFigureData,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let mut layers = Vec::new();
    for family in &figure.families {
        let (color, shape, pattern) = family.kind.cost_style();
        let points: Vec<(usize, f64)> = family
            .assignments
            .iter()
            .filter(|assignment| assignment.cost.is_finite())
            .map(|assignment| (assignment.number_of_groups(), assignment.cost))
            .collect();
        if points.is_empty() {
            continue;
        }
        layers.push(OverlayLayer {
            label: format!("{} assignments", family.kind.label()),
            color,
            geometry: OverlayGeometry::Markers {
                points: points.iter().map(|&(n, cost)| [n as f64, cost]).collect(),
                shape,
                size: ASSIGNMENT_MARKER,
            },
        });
        layers.push(OverlayLayer {
            label: format!("{} cheapest", family.kind.label()),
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
    let independent = figure.independent_total_cost;
    if independent.is_finite() {
        layers.push(OverlayLayer {
            label: "Independent designs".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Markers {
                points: vec![[data.products.len() as f64, independent]],
                shape: MarkerShape::Cross,
                size: INDEPENDENT_MARKER,
            },
        });
    }
    let name = component_name(figure.name);
    let title = if options.cost_parameters_in_title {
        format!(
            "{name}: e = {}, complexity cost {}",
            g4(data.economies_of_scale_factor),
            g4(figure.complexity_cost)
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

/// Bounds, start, and optimized design of one group of an assignment.
struct GroupGeometry {
    /// Lower and upper bounds of the group design, or `None` for a group without bounds.
    bounds: Option<(Array1<f64>, Array1<f64>)>,
    /// Start of the group, or `None` when no start is known.
    start: Option<Array1<f64>>,
    /// Optimized design of the group, only with a finite cost and a complete finite design.
    optimized: Option<Array1<f64>>,
}

/// Return the bounds, the start, and the optimized design of each group of one assignment.
///
/// Group `g` occupies the packed coordinates `g * width .. (g + 1) * width` of the design. The bounds and the start
/// come from the group bounds of the figure data (a box group starts at its midpoint, a region group at the witness
/// of its commonality pattern); the optimized design needs a finite cost and a finite design of the packed width.
fn group_geometry(assignment: &AssignmentGeometry, width: usize) -> Vec<GroupGeometry> {
    let groups = assignment.number_of_groups();
    let design = assignment.design.as_ref().filter(|design| {
        assignment.cost.is_finite()
            && design.len() == groups * width
            && design.iter().all(|v| v.is_finite())
    });
    (0..groups)
        .map(|group| {
            let bounds = assignment.group_bounds.get(group).and_then(Option::as_ref);
            GroupGeometry {
                bounds: bounds.map(|bounds| (bounds.lower.clone(), bounds.upper.clone())),
                start: bounds.and_then(|bounds| bounds.start.clone()),
                optimized: design.map(|design| {
                    design
                        .slice_axis(
                            ndarray::Axis(0),
                            ndarray::Slice::from(group * width..(group + 1) * width),
                        )
                        .to_owned()
                }),
            }
        })
        .collect()
}

/// Draw the figure of one searched assignment of one component and family search: the solution space of each
/// product in the color of its group, the catalogue hull, and per group the bounds, the start, and the optimized
/// design.
fn assignment_figure(
    data: &UavFigureData,
    figure: &ComponentFigureData,
    kind: FamilyKind,
    assignment: &AssignmentGeometry,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
    let component = figure.name;
    let width = figure.columns.len();
    let labels = axis_labels(component);
    let names = &data.products;
    let geometry = group_geometry(assignment, width);
    let one_based: Vec<String> = assignment
        .groups
        .iter()
        .map(|group| (group + 1).to_string())
        .collect();
    let title = format!(
        "{}, {}: groups [{}]; cost {}",
        component_name(component),
        kind.label(),
        one_based.join(", "),
        if assignment.cost.is_finite() {
            g4(assignment.cost)
        } else {
            "unavailable".to_string()
        }
    );
    let region = |product: usize| -> Option<&Polytope> {
        let space = &figure.spaces[product];
        match kind {
            FamilyKind::Box => None,
            FamilyKind::Component => space.component.as_ref(),
            FamilyKind::Compensation => space.compensation.as_ref(),
        }
    };
    let catalogue = figure.catalogue_hull.as_ref();
    let any_start = geometry.iter().any(|group| group.start.is_some());
    let any_optimized = geometry.iter().any(|group| group.optimized.is_some());
    let member_names = |group: usize| -> String {
        assignment
            .groups
            .iter()
            .enumerate()
            .filter(|(_, label)| **label == group)
            .map(|(product, _)| names[product].as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let member_fill = if kind == FamilyKind::Box { 0.0 } else { 0.1 };
    if width == 3 {
        let mut scene = Scene3d {
            title,
            ..Default::default()
        };
        for (product, &group) in assignment.groups.iter().enumerate() {
            let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
            if kind == FamilyKind::Box {
                let space = &figure.spaces[product];
                box_scene_3d(
                    &mut scene,
                    &space.box_lower,
                    &space.box_upper,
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
            if let Some((lower, upper)) = &values.bounds {
                box_scene_3d(
                    &mut scene,
                    lower,
                    upper,
                    color,
                    LinePattern::Dashed,
                    BOX_WIDTH,
                )?;
            }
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
    for (product, &group) in assignment.groups.iter().enumerate() {
        let color = PRODUCT_COLORS[group % PRODUCT_COLORS.len()];
        if kind == FamilyKind::Box {
            let space = &figure.spaces[product];
            box_layer_2d(
                &mut layers,
                &space.box_lower,
                &space.box_upper,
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
        if let Some((lower, upper)) = &values.bounds {
            box_layer_2d(
                &mut layers,
                lower,
                upper,
                color,
                LinePattern::Dashed,
                BOX_WIDTH,
            );
        }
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
/// `Median` line at the median of the finite costs (`quartile_summary`, computed here from the costs); without a
/// finite cost it shows `No finite results`. The count panel holds the finite-cost assignment count of every run in
/// unit bins centered on the integers. The runtime panel holds the run time of every run (automatic bins) and a dashed
/// `Median` line at the saved median run time. The title names the failed runs, because the cost panel leaves them
/// out. Without `options.metaheuristic_median`, no panel draws a `Median` line; without
/// `options.metaheuristic_runtime`, the figure holds the cost and count panels in two columns.
fn run_distribution_figure(
    study: &MetaheuristicSummary,
    component: QuadrotorComponent,
    options: &UavFigureOptions,
) -> Result<SvgPlot> {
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
        .costs
        .iter()
        .copied()
        .filter(|cost| cost.is_finite())
        .collect();
    let best = study.best_cost.is_finite().then(|| HistogramMarker {
        value: study.best_cost,
        label: "Best".into(),
        dashed: false,
    });
    let cost_markers: Vec<HistogramMarker> = best
        .into_iter()
        .chain(median(
            quartile_summary(&costs).map(|summary| summary.median),
        ))
        .collect();
    let counts: Vec<f64> = study
        .finite_cost_assignments
        .iter()
        .map(|&count| count as f64)
        .collect();
    let time_markers: Vec<HistogramMarker> = median(study.runtime_median).into_iter().collect();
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
            &study.runtimes,
            HistogramBins::Auto,
            &time_markers,
            &panel("Runtime [s]"),
        )?);
    }
    let runs = study.costs.len();
    svg_grid_with_title(
        &panels,
        panels.len(),
        &format!(
            "{} metaheuristic runs (N = {runs}, failed = {})",
            component_name(component),
            runs.saturating_sub(study.finite_runs)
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
/// `no available counts`. Size: 640 x 396 pixels (landscape), scaled by `options`. Errors: those of `diagnostic_svg`.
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
/// For each product `p` (one-based), in product order: the views of `sso_metric_views` of the box search
/// (`product-<p>/box/<View>`) and of the component search (`product-<p>/component/<View>`), then with step 4 those of
/// the A-space search (`product-<p>/compensation/<View>`) and the work-count figure
/// (`product-<p>/compensation/evaluations-per-iteration`). The views take the saved target of each search
/// (`SsoMetricOptions::target_accepted_fraction`) and keep their own sizes and text sizes. A search without retained
/// iterations gives no view; figure data without run histories gives no figure. Output: the number of figures handed
/// to `sink`. Errors: those of the plot functions and of `sink`.
fn search_metric_figures(
    data: &UavFigureData,
    options: &UavFigureOptions,
    sink: &mut dyn FnMut(NamedPlot) -> Result<()>,
) -> Result<usize> {
    let mut count = 0;
    for (index, product) in data.search_metrics.iter().flatten().enumerate() {
        let folder = format!("product-{}", index + 1);
        let mut runs = vec![
            (FamilyKind::Box, &product.box_search),
            (FamilyKind::Component, &product.component_search),
        ];
        if let Some(run) = &product.compensation_search {
            runs.push((FamilyKind::Compensation, run));
        }
        for (kind, run) in runs {
            let metric = SsoMetricOptions {
                target_accepted_fraction: run.target_accepted_fraction,
                ..SsoMetricOptions::default()
            };
            for view in sso_metric_views(&run.history, &metric)? {
                sink(NamedPlot {
                    name: format!("{folder}/{}/{}", kind.as_str(), view.name),
                    plot: view.plot,
                })?;
                count += 1;
            }
        }
        if let Some(series) = &product.compensation_evaluations {
            sink(NamedPlot {
                name: format!("{folder}/compensation/evaluations-per-iteration"),
                plot: work_count_figure(series, options)?,
            })?;
            count += 1;
        }
    }
    Ok(count)
}

/// Build every figure of the study from its figure data in the drawing order of the figure contract and hand each
/// to `sink` at once.
///
/// Inputs: the figure data of a completed study (`data`, from `UavFigureData::from_study` of a live run or from a
/// saved `Results.json`); the case figures to draw (`selection`); the display settings (`options`: sizes, text sizes,
/// and the median, runtime, and cost-title toggles); `sink` receives each figure as a [`NamedPlot`] whose name is its
/// path below the run folder without extension, such as `component-1-motor/solution-spaces`; `progress` receives the
/// progress lines. The binary saves each figure with `out.write_svg(&format!("{}.svg", name), &plot)`.
///
/// Order and progress lines: with `selection.search_metric_figures`, first `Drawing the convergence figures of every
/// SSO search.`, the convergence and work-count figures of each product (`search_metric_figures`), and
/// `Convergence figures: {t:.1} s.`. When the data hold polytopes that are unavailable (a catalogue hull, a component
/// space, or, with step 4, a compensation space), the call prints
/// `{n} solution-space regions or catalogue hulls cannot be reconstructed and are not drawn.` Then, for each
/// component of the data, in its order: `Drawing the figures of component {name}.`, the solution-space figure
/// `component-<k>-<name>/solution-spaces`, the cost figure `component-<k>-<name>/cost-vs-number-of-designs`, with
/// `selection.assignment_figures` the assignment figures of each family search (box, component, then compensation)
/// as `component-<k>-<name>/<kind>/assignment-<n>` (`n` the one-based position of the assignment in its family;
/// only an assignment with `searched` gets a figure), with step 6 the run-distribution figure
/// `component-<k>-<name>/metaheuristic-run-distributions`, and `Figures of component {name}: {t:.1} s.`
///
/// Output: the number of figures handed to the sink. The function draws only; it saves nothing itself.
/// Errors: `InvalidInput` from [`UavFigureOptions::validate`], before any figure is drawn; `InvalidInput("the figures
/// need 1 to 5 products and one space per product")` for figure data with another product count than 1 to
/// `MAXIMUM_PRODUCTS` or a component without one space per product; the errors of the plot functions; the first error
/// of `sink`, which stops the call.
pub fn write_family_figures(
    data: &UavFigureData,
    selection: &FigureSelection,
    options: &UavFigureOptions,
    sink: &mut dyn FnMut(NamedPlot) -> Result<()>,
    progress: &mut dyn FnMut(&str),
) -> Result<FigureCount> {
    options.validate()?;
    let products = data.products.len();
    if !(1..=MAXIMUM_PRODUCTS).contains(&products)
        || data
            .components
            .iter()
            .any(|component| component.spaces.len() != products)
        || data
            .search_metrics
            .as_ref()
            .is_some_and(|records| records.len() != products)
    {
        return Err(DesignOptError::InvalidInput(
            "the figures need 1 to 5 products and one space per product".into(),
        ));
    }
    let mut count = FigureCount::default();
    if selection.search_metric_figures {
        let started = Instant::now();
        progress("Drawing the convergence figures of every SSO search.");
        count.case += search_metric_figures(data, options, sink)?;
        progress(&format!(
            "Convergence figures: {:.1} s.",
            started.elapsed().as_secs_f64()
        ));
    }
    let undrawn: usize = data
        .components
        .iter()
        .map(|component| {
            let compensation = has_compensation(component);
            usize::from(component.catalogue_hull.is_none())
                + component
                    .spaces
                    .iter()
                    .map(|space| {
                        usize::from(space.component.is_none())
                            + usize::from(compensation && space.compensation.is_none())
                    })
                    .sum::<usize>()
        })
        .sum();
    if undrawn > 0 {
        progress(&format!(
            "{undrawn} solution-space regions or catalogue hulls cannot be reconstructed and are not drawn."
        ));
    }
    for figure in &data.components {
        let component = figure.name;
        let started = Instant::now();
        let name = component_name(component);
        progress(&format!("Drawing the figures of component {name}."));
        let folder = format!("component-{}-{name}", component.output_column() + 1);
        sink(NamedPlot {
            name: format!("{folder}/solution-spaces"),
            plot: solution_space_figure(data, figure, options)?,
        })?;
        sink(NamedPlot {
            name: format!("{folder}/cost-vs-number-of-designs"),
            plot: cost_figure(data, figure, options)?,
        })?;
        count.summary += 2;
        if selection.assignment_figures {
            for family in &figure.families {
                for (position, assignment) in family.assignments.iter().enumerate() {
                    // An assignment without a cost search gets no figure.
                    if !assignment.searched {
                        continue;
                    }
                    sink(NamedPlot {
                        name: format!(
                            "{folder}/{}/assignment-{}",
                            family.kind.as_str(),
                            position + 1
                        ),
                        plot: assignment_figure(data, figure, family.kind, assignment, options)?,
                    })?;
                    count.case += 1;
                }
            }
        }
        if let Some(study) = &figure.metaheuristic {
            sink(NamedPlot {
                name: format!("{folder}/metaheuristic-run-distributions"),
                plot: run_distribution_figure(study, component, options)?,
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
