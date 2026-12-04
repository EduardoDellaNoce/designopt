//! Bounded modified Lloyd relaxation using finite vertices of unbounded Voronoi cells.
//!
//! Planar geometry uses incremental Delaunay triangulation with all-site finite-vertex verification.
//! Higher dimensions use exhaustive empty-circumsphere enumeration, not random integration.
//! The update follows SciPy's vertex-mean, rejection-boundary, decay, and L1 stopping rules.
//!
//! A Voronoi cell holds the positions nearest to its site. A circumcenter of `d + 1` independent sites is a
//! finite cell vertex when no other site lies strictly inside its circumsphere (the empty-sphere test). In two
//! dimensions an incremental Delaunay triangulation finds these triangles; orientation and empty-circle
//! predicates use rounding-error filters with exact-sign floating-expansion fallbacks, and a mesh certificate
//! checks the result. Higher dimensions enumerate every independent `(d + 1)`-site basis, so their work grows
//! with the binomial count; a preflight stops before enumeration when even one test per basis cannot fit the cap.
//!
//! The target of a site is the arithmetic mean of its distinct finite cell vertices (SciPy's modified target,
//! not the centroid of a clipped cell). Cells with only infinite rays keep their site. The proposal
//! `site + c_i (target - site)`, with `c_i = 0.9 + 10^(-i / maximum_iterations)` (first value 1.9), replaces the
//! site only when it is finite and inside `[0, 1]`; an outside proposal is rejected, not projected. The stop test
//! compares successive minimum pairwise L1 distances. It measures one statistic and does not certify a
//! centroidal optimum or equal spacing. `ScipyMeanSite` adds the sample mean as a geometry-only site, the
//! unjoggled limit of SciPy's default Qhull options; Qhull's random joggle is not reproduced, so trajectories
//! can differ from SciPy.
//!
//! Interrupted geometry never updates the sample: the result always holds the last complete committed sample,
//! and work counters include the discarded attempt. There is no approximate fallback.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

#[path = "latin_lloyd_2d.rs"]
mod planar;

/// Choose the sites whose actual Voronoi vertices define the relaxation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LloydVoronoiMode {
    /// Add the sample mean as a geometry-only site, matching the unjoggled limit of
    /// SciPy's default Qhull QJ+Qz construction. Do not return or move the added site.
    #[default]
    ScipyMeanSite,
    /// Use only the supplied sites. This corresponds to non-joggled ordinary Voronoi geometry.
    InputSites,
}

/// Control modified Lloyd iterations, deterministic geometry, work, and diagnostic retention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LloydOptions {
    /// Maximum committed relaxation iterations. Ten matches SciPy. Zero performs no work.
    pub maximum_iterations: usize,
    /// Stop when successive minimum pairwise L1 distances differ by strictly less than this value.
    /// Must be finite and nonnegative. SciPy's default is 1e-5. Zero disables tolerance stopping.
    pub tolerance: f64,
    /// Hard total geometry-work cap, including minimum-distance pairs, simplex tests,
    /// site predicates, vertex comparisons, and planar topology predicates. Defaults to 50 million operations.
    /// One operation costs dimension-dependent arithmetic; this is not a wall-time or FLOP cap.
    pub maximum_geometry_work: usize,
    /// Maximum distinct finite vertices stored in one tessellation. The default is 100000.
    pub maximum_vertices: usize,
    /// Relative tolerance for empty-sphere predicates and coincident-vertex identification.
    /// Must lie in `[0,1e-4]`. The default is 1e-12. This is a numerical geometry allowance.
    pub geometry_tolerance: f64,
    /// Reject nonzero ill-conditioned simplex systems below this reciprocal infinity-norm
    /// condition estimate. Must lie in `[0,1]`. The default is 1e-12. Exact singular bases are skipped.
    pub minimum_reciprocal_condition: f64,
    /// Geometry-site convention, including SciPy's mean-site construction by default.
    pub voronoi_mode: LloydVoronoiMode,
    /// Keep completed-iteration evidence, including actual updated unit samples. Defaults to false.
    pub retain_history: bool,
    /// Keep iteration one, stride multiples, and the latest completed iteration. Must be positive.
    pub history_stride: usize,
    /// Optional positive recent-record cap. None retains the complete requested history.
    pub history_limit: Option<usize>,
    /// Keep actual vertices, cell incidence, vertex means, and proposals. Defaults to false.
    /// Geometry is retained for the last attempted build and retained history records.
    pub retain_geometry: bool,
}

impl Default for LloydOptions {
    fn default() -> Self {
        Self {
            maximum_iterations: 10,
            tolerance: 1e-5,
            maximum_geometry_work: 50_000_000,
            maximum_vertices: 100_000,
            geometry_tolerance: 1e-12,
            minimum_reciprocal_condition: 1e-12,
            voronoi_mode: LloydVoronoiMode::ScipyMeanSite,
            retain_history: false,
            history_stride: 1,
            history_limit: None,
            retain_geometry: false,
        }
    }
}

impl LloydOptions {
    /// Validate finite numerical tolerances and optional history controls before geometry work.
    /// Zero work, vertex, or iteration caps are valid explicit limits and never imply convergence.
    pub fn validate(&self) -> Result<()> {
        if !self.tolerance.is_finite()
            || self.tolerance < 0.0
            || !self.geometry_tolerance.is_finite()
            || !(0.0..=1e-4).contains(&self.geometry_tolerance)
            || !self.minimum_reciprocal_condition.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_reciprocal_condition)
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "Lloyd requires finite nonnegative stopping tolerance, geometry tolerance in [0,1e-4], reciprocal condition in [0,1], and positive history controls".into(),
            ));
        }
        Ok(())
    }
}

/// Distinguish the declared distance-change test from caps and incomplete numerical geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LloydTermination {
    /// A complete iteration passed the strict minimum-L1-distance change test.
    ToleranceSatisfied,
    /// The iteration cap ended. This is not convergence.
    MaximumIterations,
    /// A geometry/distance iteration could not finish within the remaining work cap.
    MaximumGeometryWork,
    /// The next distinct finite Voronoi vertex would exceed the per-build storage cap.
    MaximumVertices,
    /// No rows were supplied. No random or geometry work occurred.
    NoSamples,
    /// The enclosing box has no free coordinates. No geometry work occurred.
    NoFreeCoordinates,
    /// The sites did not define any full-dimensional finite Voronoi vertex.
    DegenerateGeometry,
    /// A required finite vertex or its incidence could not be established reliably.
    NumericalGeometry,
}

impl LloydTermination {
    /// Return the stable hyphenated name of this completion or termination reason.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ToleranceSatisfied => "tolerance-satisfied",
            Self::MaximumIterations => "maximum-iterations",
            Self::MaximumGeometryWork => "maximum-geometry-work",
            Self::MaximumVertices => "maximum-vertices",
            Self::NoSamples => "no-samples",
            Self::NoFreeCoordinates => "no-free-coordinates",
            Self::DegenerateGeometry => "degenerate-geometry",
            Self::NumericalGeometry => "numerical-geometry",
        }
    }
}

/// Actual deterministic geometry work, accumulated across attempted iterations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LloydWork {
    /// Sum of the five charged operation counters below. Never exceeds maximum_geometry_work.
    pub total: usize,
    /// Planar orientation and empty-circle topology predicates, including exact-sign fallbacks.
    pub triangulation_tests: usize,
    /// Tested (d+1)-site bases, including singular bases. One includes its linear-algebra checks.
    pub simplex_tests: usize,
    /// Empty-sphere and incidence predicates against geometry sites.
    pub site_tests: usize,
    /// Comparisons against already retained finite vertices.
    pub vertex_comparisons: usize,
    /// Pairwise L1 distances evaluated for the stopping criterion.
    pub separation_pairs: usize,
    /// Tested bases found exactly singular in the numerical coordinate representation.
    pub singular_simplices: usize,
    /// Distinct vertices retained across all attempted builds, including a discarded partial build.
    pub vertices: usize,
    /// Tessellation attempts, including budget-interrupted attempts.
    pub attempted_builds: usize,
    /// Tessellations whose complete finite-vertex enumeration finished.
    pub completed_builds: usize,
}

impl LloydWork {
    /// Add independent candidate work with checked integer accounting.
    pub(super) fn checked_add(self, other: Self) -> Result<Self> {
        let add = |a: usize, b: usize| {
            a.checked_add(b)
                .ok_or_else(|| DesignOptError::InvalidInput("Lloyd work total overflowed".into()))
        };
        Ok(Self {
            total: add(self.total, other.total)?,
            triangulation_tests: add(self.triangulation_tests, other.triangulation_tests)?,
            simplex_tests: add(self.simplex_tests, other.simplex_tests)?,
            site_tests: add(self.site_tests, other.site_tests)?,
            vertex_comparisons: add(self.vertex_comparisons, other.vertex_comparisons)?,
            separation_pairs: add(self.separation_pairs, other.separation_pairs)?,
            singular_simplices: add(self.singular_simplices, other.singular_simplices)?,
            vertices: add(self.vertices, other.vertices)?,
            attempted_builds: add(self.attempted_builds, other.attempted_builds)?,
            completed_builds: add(self.completed_builds, other.completed_builds)?,
        })
    }
}

/// Actual finite-vertex geometry and candidate moves for one attempted relaxation.
#[derive(Debug, Clone, Serialize)]
pub struct LloydGeometryDiagnostics {
    /// Original unit sites plus the optional geometry-only mean site in the last row.
    pub sites: Array2<f64>,
    /// Actual finite Voronoi vertices. They can lie outside the unit cube and are never clipped.
    pub vertices: Array2<f64>,
    /// Vertex indices of each original site's cell. Infinite rays have no finite vertex index.
    pub cell_vertices: Vec<Vec<usize>>,
    /// Arithmetic mean of each cell's distinct finite vertices. None means no finite vertex exists.
    pub vertex_means: Vec<Option<Array1<f64>>>,
    /// Actual relaxed proposals. Nonfinite/outside proposals are retained as rejected evidence.
    pub proposals: Vec<Option<Array1<f64>>>,
    /// Whether each complete proposal lies in the inclusive unit cube.
    pub accepted: Vec<bool>,
    /// Whether the entire finite-vertex enumeration completed.
    pub complete: bool,
    /// Whether these proposals became a complete committed relaxation iteration.
    pub committed: bool,
}

/// Optional evidence for a complete committed modified Lloyd iteration.
#[derive(Debug, Clone, Serialize)]
pub struct LloydIteration {
    /// One-based committed iteration.
    pub iteration: usize,
    /// Actual relaxation coefficient, 0.9 + 10^(-(iteration-1)/maximum_iterations).
    pub relaxation: f64,
    /// Minimum pairwise L1 separation before the iteration.
    pub minimum_l1_before: f64,
    /// Minimum pairwise L1 separation after the iteration.
    pub minimum_l1_after: f64,
    /// Absolute change used by the strict stopping test.
    pub separation_change: f64,
    /// Largest actual Euclidean displacement among original sites.
    pub maximum_displacement: f64,
    /// Number of sites whose stored position changed.
    pub moved_sites: usize,
    /// Number of outside or nonfinite relaxed proposals left at their old positions.
    pub boundary_rejections: usize,
    /// Original cells without finite vertices. Their sites remain unchanged.
    pub empty_cells: usize,
    /// Actual cumulative work through this iteration.
    pub work: LloydWork,
    /// Actual committed unit samples, one site per row.
    pub samples: Array2<f64>,
    /// Optional actual geometry for this iteration.
    pub geometry: Option<LloydGeometryDiagnostics>,
    /// Elapsed wall-clock seconds since relaxation started.
    pub elapsed_seconds: f64,
}

/// Last complete unit sample, exact stop signal, work, and optional modified Lloyd diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct LloydResult {
    /// Finite unit-cube samples after the last complete iteration, without mutating the input.
    pub samples: Array2<f64>,
    /// Exact numerical or resource termination reason.
    pub termination: LloydTermination,
    /// True only when a complete iteration passed the specified L1-change test.
    /// This is not a certificate of equal spacing, discrepancy improvement, or a centroidal optimum.
    pub converged: bool,
    /// Optional explanation for incomplete or numerically rejected geometry.
    pub detail: Option<String>,
    /// Number of complete committed relaxation iterations.
    pub iterations: usize,
    /// Initial minimum pairwise L1 distance, or None when it was not fully computed.
    pub initial_minimum_l1: Option<f64>,
    /// Minimum L1 distance of samples, or None when none was fully computed.
    pub final_minimum_l1: Option<f64>,
    /// Actual work, including discarded partial geometry or distance passes.
    pub work: LloydWork,
    /// Applied options, including numerical geometry and storage policies.
    pub options: LloydOptions,
    /// Optional retained complete iterations, following the explicit retention controls.
    pub history: Option<Vec<LloydIteration>>,
    /// Optional last attempted geometry. Its complete/committed flags distinguish partial work.
    pub last_geometry: Option<LloydGeometryDiagnostics>,
    /// Total elapsed wall-clock seconds.
    pub elapsed_seconds: f64,
}

/// Relax finite sample-major unit-cube rows using deterministic modified Lloyd/Voronoi steps.
///
/// Inputs are an immutable unit sample and explicit iteration, tolerance, geometry, and retention controls.
/// Positive samples need at least two free dimensions. Empty rows and zero free dimensions are no-work cases.
/// Return the last complete sample, actual bounded work, stop reason, and optional actual geometry/history.
/// Construct planar Delaunay triangles or enumerate higher-dimensional independent (d+1)-site bases.
/// Verify their empty circumspheres to obtain actual finite Voronoi vertices and complete cell incidence.
/// Use each original cell's distinct finite-vertex arithmetic mean, without clipping vertices or cells.
/// Reject relaxed proposals outside the unit cube. The decay and strict L1-change test follow SciPy.
/// Coincident vertices use the declared numerical tolerance; unresolved geometry stops without applying a partial iteration.
/// No Python, Qhull runtime, random integration, or point/regions crate is used. Qhull-joggle trajectories are not promised.
pub fn relax_lloyd_unit(
    sample: ArrayView2<'_, f64>,
    options: &LloydOptions,
) -> Result<LloydResult> {
    options.validate()?;
    validate_size(sample.nrows(), sample.ncols())?;
    if sample
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
    {
        return Err(DesignOptError::InvalidInput(
            "Lloyd samples must be finite and inside the inclusive unit cube".into(),
        ));
    }
    if sample.nrows() > 0 && sample.ncols() == 1 {
        return Err(DesignOptError::InvalidInput(
            "Lloyd requires at least two free dimensions".into(),
        ));
    }
    let started = Instant::now();
    let mut result = LloydResult {
        samples: sample.to_owned(),
        termination: LloydTermination::MaximumIterations,
        converged: false,
        detail: None,
        iterations: 0,
        initial_minimum_l1: None,
        final_minimum_l1: None,
        work: LloydWork::default(),
        options: *options,
        history: options.retain_history.then(Vec::new),
        last_geometry: None,
        elapsed_seconds: 0.0,
    };
    if sample.nrows() == 0 {
        result.termination = LloydTermination::NoSamples;
    } else if sample.ncols() == 0 {
        result.termination = LloydTermination::NoFreeCoordinates;
    } else if options.maximum_iterations == 0 {
    } else if options.maximum_geometry_work == 0 {
        result.termination = LloydTermination::MaximumGeometryWork;
    } else if options.maximum_vertices == 0 {
        result.termination = LloydTermination::MaximumVertices;
    } else if sample.nrows() < 2 {
        result.termination = LloydTermination::DegenerateGeometry;
        result.detail =
            Some("At least two sites are needed for the pairwise L1 stopping statistic".into());
    } else {
        let mut meter = Meter {
            work: LloydWork::default(),
            limit: options.maximum_geometry_work,
        };
        if let Some(mut previous) = minimum_separation(sample, &mut meter) {
            result.initial_minimum_l1 = Some(previous);
            result.final_minimum_l1 = Some(previous);
            for iteration in 0..options.maximum_iterations {
                let relaxation = 0.9
                    + (-std::f64::consts::LN_10 * iteration as f64
                        / options.maximum_iterations as f64)
                        .exp();
                let mut build =
                    voronoi_step(result.samples.view(), relaxation, options, &mut meter)?;
                if let Some(stop) = build.stop {
                    result.termination = stop;
                    result.detail = build.detail;
                    result.last_geometry = build.diagnostics;
                    break;
                }
                let Some(next) = minimum_separation(build.samples.view(), &mut meter) else {
                    result.termination = LloydTermination::MaximumGeometryWork;
                    result.detail=Some("The proposed iteration was discarded because its complete L1-distance pass could not fit the remaining work cap".into());
                    result.last_geometry = build.diagnostics;
                    break;
                };
                if let Some(geometry) = &mut build.diagnostics {
                    geometry.committed = true;
                }
                let change = (next - previous).abs();
                result.samples = build.samples;
                result.iterations = iteration + 1;
                result.final_minimum_l1 = Some(next);
                result.last_geometry = build.diagnostics.clone();
                if let Some(history) = &mut result.history {
                    let record = LloydIteration {
                        iteration: iteration + 1,
                        relaxation,
                        minimum_l1_before: previous,
                        minimum_l1_after: next,
                        separation_change: change,
                        maximum_displacement: build.maximum_displacement,
                        moved_sites: build.moved,
                        boundary_rejections: build.rejected,
                        empty_cells: build.empty,
                        work: meter.work,
                        samples: result.samples.clone(),
                        geometry: build.diagnostics,
                        elapsed_seconds: started.elapsed().as_secs_f64(),
                    };
                    retain_iteration(history, record, options);
                }
                if change < options.tolerance {
                    result.termination = LloydTermination::ToleranceSatisfied;
                    result.converged = true;
                    break;
                }
                previous = next;
            }
        } else {
            result.termination = LloydTermination::MaximumGeometryWork;
        }
        result.work = meter.work;
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Store the requested first/stride/latest committed iterations, subject to a recent-record cap.
fn retain_iteration(
    history: &mut Vec<LloydIteration>,
    record: LloydIteration,
    options: &LloydOptions,
) {
    if history
        .last()
        .is_some_and(|x| x.iteration != 1 && !x.iteration.is_multiple_of(options.history_stride))
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit {
        let excess = history.len().saturating_sub(limit);
        history.drain(..excess);
    }
}

/// Reserve a charged operation before executing its dimension-dependent arithmetic.
struct Meter {
    work: LloydWork,
    limit: usize,
}

/// Numerical work kinds included in the one hard geometry-operation cap.
enum Operation {
    Triangulation,
    Simplex,
    Site,
    Vertex,
    Separation,
}

impl Meter {
    /// Charge exactly one operation, or leave all counters unchanged when no work slot remains.
    fn charge(&mut self, operation: Operation) -> bool {
        if self.work.total >= self.limit {
            return false;
        }
        self.work.total += 1;
        match operation {
            Operation::Triangulation => self.work.triangulation_tests += 1,
            Operation::Simplex => self.work.simplex_tests += 1,
            Operation::Site => self.work.site_tests += 1,
            Operation::Vertex => self.work.vertex_comparisons += 1,
            Operation::Separation => self.work.separation_pairs += 1,
        }
        true
    }
}

/// Compute actual minimum pairwise city-block distance, returning None for an interrupted pass.
fn minimum_separation(sample: ArrayView2<'_, f64>, meter: &mut Meter) -> Option<f64> {
    if sample.nrows() < 2 {
        return None;
    }
    let mut minimum = f64::INFINITY;
    for a in 0..sample.nrows() {
        for b in a + 1..sample.nrows() {
            if !meter.charge(Operation::Separation) {
                return None;
            }
            let distance = sample
                .row(a)
                .iter()
                .zip(sample.row(b))
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>();
            minimum = minimum.min(distance);
        }
    }
    Some(minimum)
}

/// One complete or interrupted geometry attempt. Partial proposals never become returned samples.
struct Step {
    samples: Array2<f64>,
    stop: Option<LloydTermination>,
    detail: Option<String>,
    diagnostics: Option<LloydGeometryDiagnostics>,
    moved: usize,
    rejected: usize,
    empty: usize,
    maximum_displacement: f64,
}

/// Construct finite Voronoi vertices, compute cell vertex means, and form rejection-boundary proposals.
fn voronoi_step(
    sample: ArrayView2<'_, f64>,
    relaxation: f64,
    options: &LloydOptions,
    meter: &mut Meter,
) -> Result<Step> {
    let (n, d) = sample.dim();
    let m = n
        .checked_add(usize::from(
            options.voronoi_mode == LloydVoronoiMode::ScipyMeanSite,
        ))
        .ok_or_else(|| {
            DesignOptError::InvalidInput("Lloyd geometry site count overflowed".into())
        })?;
    validate_size(m, d)?;
    validate_size(d, d)?;
    let mut sites = Array2::zeros((m, d));
    for i in 0..n {
        sites.row_mut(i).assign(&sample.row(i));
    }
    if m > n {
        for j in 0..d {
            sites[(n, j)] = sample.column(j).sum() / n as f64;
        }
    }
    let mut vertices: Vec<Array1<f64>> = Vec::new();
    let mut incidence: Vec<Vec<usize>> = Vec::new();
    let mut cells = vec![Vec::new(); n];
    let mut stop = None;
    let mut detail = None;
    meter.work.attempted_builds += 1;
    if m < d + 1 {
        stop = Some(LloydTermination::DegenerateGeometry);
        detail = Some(
            "Not enough geometry sites exist for a full-dimensional finite Voronoi vertex".into(),
        );
    } else if d == 2 {
        if let Err((reason, message)) = planar::finite_vertices(
            sites.view(),
            options,
            meter,
            &mut vertices,
            &mut incidence,
            &mut cells,
        ) {
            stop = Some(reason);
            detail = Some(message);
        }
    } else if !combinations_fit(m, d + 1, meter.limit - meter.work.total) {
        stop = Some(LloydTermination::MaximumGeometryWork);
        detail =
            Some("Even one simplex test per basis exceeds the remaining geometry-work cap".into());
    } else {
        let mut indices: Vec<usize> = (0..d + 1).collect();
        // Storage reused by every basis: the solve buffers, the center offset, and the incident sites.
        let mut work = CircumcenterWork::new(d);
        let mut relative = Array1::zeros(d);
        let mut incident = Vec::new();
        'bases: loop {
            if !meter.charge(Operation::Simplex) {
                stop = Some(LloydTermination::MaximumGeometryWork);
                break;
            }
            let center = match circumcenter_with(&mut work, sites.view(), &indices, options) {
                Ok(Some(center)) => center,
                Ok(None) => {
                    meter.work.singular_simplices += 1;
                    if next_combination(&mut indices, m) {
                        continue;
                    } else {
                        break;
                    }
                }
                Err(message) => {
                    stop = Some(LloydTermination::NumericalGeometry);
                    detail = Some(message);
                    break;
                }
            };
            relative.assign(&center);
            relative -= &sites.row(indices[0]);
            incident.clear();
            let mut empty = true;
            for i in 0..m {
                if !meter.charge(Operation::Site) {
                    stop = Some(LloydTermination::MaximumGeometryWork);
                    break 'bases;
                }
                if indices.contains(&i) {
                    incident.push(i);
                    continue;
                }
                match sphere_position(
                    sites.row(i),
                    sites.row(indices[0]),
                    relative.view(),
                    options.geometry_tolerance,
                ) {
                    Some(-1) => {
                        empty = false;
                        break;
                    }
                    Some(0) => incident.push(i),
                    Some(_) => {}
                    None => {
                        stop = Some(LloydTermination::NumericalGeometry);
                        detail = Some(
                            "An empty-sphere predicate lost representable relative coordinates"
                                .into(),
                        );
                        break 'bases;
                    }
                }
            }
            if empty {
                let mut existing = None;
                for (i, vertex) in vertices.iter().enumerate() {
                    if !meter.charge(Operation::Vertex) {
                        stop = Some(LloydTermination::MaximumGeometryWork);
                        break 'bases;
                    }
                    if coincident(vertex.view(), center.view(), options.geometry_tolerance) {
                        existing = Some(i);
                        break;
                    }
                }
                if let Some(i) = existing {
                    if incidence[i] != incident {
                        stop = Some(LloydTermination::NumericalGeometry);
                        detail=Some("Near-coincident Voronoi vertices have inconsistent cell incidence at the requested geometry tolerance".into());
                        break;
                    }
                } else {
                    if vertices.len() >= options.maximum_vertices {
                        stop = Some(LloydTermination::MaximumVertices);
                        break;
                    }
                    let index = vertices.len();
                    for &site in &incident {
                        if site < n {
                            cells[site].push(index);
                        }
                    }
                    vertices.push(center);
                    incidence.push(incident.clone());
                    meter.work.vertices += 1;
                }
            }
            if !next_combination(&mut indices, m) {
                break;
            }
        }
    }
    if stop.is_none() && vertices.is_empty() {
        stop = Some(LloydTermination::DegenerateGeometry);
        detail = Some("No full-dimensional finite Voronoi vertex was established".into());
    }
    let complete = stop.is_none();
    if complete {
        meter.work.completed_builds += 1;
    }
    let mut samples = sample.to_owned();
    let mut means = vec![None; n];
    let mut proposals = vec![None; n];
    let mut accepted = vec![false; n];
    let mut moved = 0;
    let mut rejected = 0;
    let mut empty = 0;
    let mut maximum_displacement = 0.0f64;
    if complete {
        for i in 0..n {
            if cells[i].is_empty() {
                empty += 1;
                continue;
            }
            let mean = vertex_mean(&vertices, &cells[i], d);
            let proposal = Array1::from_shape_fn(d, |j| {
                sample[(i, j)] + relaxation * (mean[j] - sample[(i, j)])
            });
            if proposal
                .iter()
                .all(|x| x.is_finite() && (0.0..=1.0).contains(x))
            {
                accepted[i] = true;
                let displacement = proposal
                    .iter()
                    .zip(sample.row(i))
                    .fold(0.0f64, |norm, (a, b)| norm.hypot(a - b));
                maximum_displacement = maximum_displacement.max(displacement);
                if displacement > 0.0 {
                    moved += 1;
                }
                samples.row_mut(i).assign(&proposal);
            } else {
                rejected += 1;
            }
            means[i] = Some(mean);
            proposals[i] = Some(proposal);
        }
    }
    let diagnostics = options.retain_geometry.then(|| LloydGeometryDiagnostics {
        sites,
        vertices: Array2::from_shape_fn((vertices.len(), d), |(i, j)| vertices[i][j]),
        cell_vertices: cells,
        vertex_means: means,
        proposals,
        accepted,
        complete,
        committed: false,
    });
    Ok(Step {
        samples,
        stop,
        detail,
        diagnostics,
        moved,
        rejected,
        empty,
        maximum_displacement,
    })
}

/// Reusable matrices and vectors for repeated circumcenter solves in one dimension.
/// Each solve overwrites every entry it reads, so no value carries over between bases.
struct CircumcenterWork {
    edges: DMatrix<f64>,
    rhs: DVector<f64>,
    relative: DVector<f64>,
    inverse: DMatrix<f64>,
    residual: DVector<f64>,
}

impl CircumcenterWork {
    /// Allocate storage for `dimension`-coordinate sites.
    fn new(dimension: usize) -> Self {
        Self {
            edges: DMatrix::zeros(dimension, dimension),
            rhs: DVector::zeros(dimension),
            relative: DVector::zeros(dimension),
            inverse: DMatrix::zeros(dimension, dimension),
            residual: DVector::zeros(dimension),
        }
    }
}

/// Solve one affine-independent circumsphere, returning None only for an exactly singular basis.
/// Normalize small edges before linear algebra. Reject ill-conditioned or unrepresentable finite geometry.
fn circumcenter(
    sites: ArrayView2<'_, f64>,
    indices: &[usize],
    options: &LloydOptions,
) -> std::result::Result<Option<Array1<f64>>, String> {
    circumcenter_with(
        &mut CircumcenterWork::new(sites.ncols()),
        sites,
        indices,
        options,
    )
}

/// Solve one circumsphere as `circumcenter` does, reusing the storage in `work`.
///
/// Inputs: finite sites, `dimension + 1` distinct site indices, and storage for the site dimension.
/// Output: the finite center, None for an exactly singular basis, or a geometry error message.
/// The edge rows from the first site form a linear system for the center offset.
/// A full-pivoting LU solve gives the offset. The condition and residual checks reject unreliable bases.
/// The arithmetic equals the allocating form: the solve and the inverse use the same factorization calls.
fn circumcenter_with(
    work: &mut CircumcenterWork,
    sites: ArrayView2<'_, f64>,
    indices: &[usize],
    options: &LloydOptions,
) -> std::result::Result<Option<Array1<f64>>, String> {
    let d = sites.ncols();
    let origin = sites.row(indices[0]);
    let a = &mut work.edges;
    for i in 0..d {
        for j in 0..d {
            a[(i, j)] = sites[(indices[i + 1], j)] - origin[j];
        }
    }
    if d == 2 {
        let one = a[(0, 0)] * a[(1, 1)];
        let two = a[(0, 1)] * a[(1, 0)];
        let underflow = (one == 0.0 && a[(0, 0)] != 0.0 && a[(1, 1)] != 0.0)
            || (two == 0.0 && a[(0, 1)] != 0.0 && a[(1, 0)] != 0.0);
        if !underflow
            && one == two
            && a[(0, 0)].mul_add(a[(1, 1)], -one) == a[(0, 1)].mul_add(a[(1, 0)], -two)
        {
            return Ok(None);
        }
    }
    let edge_scale = a.iter().copied().map(f64::abs).fold(0.0, f64::max);
    if edge_scale == 0.0 {
        return Ok(None);
    }
    let scale = if edge_scale < 1e-100 { edge_scale } else { 1.0 };
    *a /= scale;
    for i in 0..d {
        work.rhs[i] = 0.5 * a.row(i).iter().map(|x| x * x).sum::<f64>();
    }
    let lu = a.clone().full_piv_lu();
    work.relative.copy_from(&work.rhs);
    if !lu.solve_mut(&mut work.relative) {
        return Ok(None);
    }
    let relative = &work.relative;
    if relative.iter().any(|x| !x.is_finite()) {
        return Err("A circumcenter solve produced nonfinite coordinates".into());
    }
    work.inverse.fill_with_identity();
    if !lu.solve_mut(&mut work.inverse) {
        return Err(
            "A nonsingular circumcenter basis could not be inverted for its condition check".into(),
        );
    }
    let norm = |matrix: &DMatrix<f64>| {
        (0..matrix.nrows())
            .map(|i| matrix.row(i).iter().map(|x| x.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let reciprocal = 1.0 / (norm(a) * norm(&work.inverse));
    if !reciprocal.is_finite() || reciprocal < options.minimum_reciprocal_condition {
        return Err(format!(
            "A circumcenter basis has reciprocal condition {reciprocal:e}, below the requested geometry threshold"
        ));
    }
    a.mul_to(relative, &mut work.residual);
    work.residual -= &work.rhs;
    let error = work
        .residual
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max);
    let magnitude = norm(a) * relative.iter().copied().map(f64::abs).fold(0.0, f64::max)
        + work.rhs.iter().copied().map(f64::abs).fold(0.0, f64::max);
    if !error.is_finite() || error > 128.0 * f64::EPSILON * d as f64 * magnitude {
        return Err("A circumcenter solve failed its scaled backward-residual check".into());
    }
    let center = Array1::from_shape_fn(d, |j| origin[j] + scale * relative[j]);
    if center.iter().any(|x| !x.is_finite()) {
        return Err("A finite Voronoi vertex is not representable".into());
    }
    Ok(Some(center))
}

/// Classify a site inside (-1), on (0), or outside (1) a candidate empty sphere.
/// Scale each predicate before squaring to avoid large-center overflow or small-sphere underflow.
fn sphere_position(
    point: ArrayView1<'_, f64>,
    origin: ArrayView1<'_, f64>,
    relative: ArrayView1<'_, f64>,
    tolerance: f64,
) -> Option<i8> {
    let scale = point
        .iter()
        .zip(origin)
        .map(|(a, b)| (a - b).abs())
        .chain(relative.iter().copied().map(f64::abs))
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return Some(0);
    }
    let mut squared = 0.0;
    let mut product = 0.0;
    let mut absolute = 0.0;
    for j in 0..point.len() {
        let difference = (point[j] - origin[j]) / scale;
        if point[j] != origin[j] && difference == 0.0 {
            return None;
        }
        let term = difference * (relative[j] / scale);
        squared += 0.5 * difference * difference;
        product += term;
        absolute += term.abs();
    }
    let value = squared - product;
    let allowance = tolerance * (squared + absolute);
    Some(if value < -allowance {
        -1
    } else if value > allowance {
        1
    } else {
        0
    })
}

/// Compare vertex coordinates with an explicit scale-relative tolerance, without overflowing differences.
fn coincident(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, tolerance: f64) -> bool {
    let scale = a
        .iter()
        .chain(b.iter())
        .copied()
        .map(f64::abs)
        .fold(1.0, f64::max);
    a.iter()
        .zip(b)
        .all(|(a, b)| (a / scale - b / scale).abs() <= tolerance)
}

/// Compute an arithmetic vertex mean with coordinate scaling, preserving finite large cancellation.
fn vertex_mean(vertices: &[Array1<f64>], indices: &[usize], dimension: usize) -> Array1<f64> {
    Array1::from_shape_fn(dimension, |j| {
        let scale = indices
            .iter()
            .map(|&i| vertices[i][j].abs())
            .fold(0.0, f64::max);
        if scale == 0.0 {
            0.0
        } else {
            (indices
                .iter()
                .map(|&i| (vertices[i][j] / scale) / indices.len() as f64)
                .sum::<f64>())
                * scale
        }
    })
}

/// Advance a sorted k-subset of n in lexicographic order without constructing all combinations.
fn next_combination(indices: &mut [usize], count: usize) -> bool {
    for i in (0..indices.len()).rev() {
        if indices[i] < count - indices.len() + i {
            indices[i] += 1;
            for j in i + 1..indices.len() {
                indices[j] = indices[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Bound the exact binomial count by the available work before starting an impossible complete build.
fn combinations_fit(count: usize, size: usize, limit: usize) -> bool {
    let size = size.min(count - size);
    let mut value = 1u128;
    for i in 1..=size {
        let Some(product) = value.checked_mul((count - size + i) as u128) else {
            return false;
        };
        value = product / i as u128;
        if value > limit as u128 {
            return false;
        }
    }
    value <= limit as u128
}

/// Check matrix shapes before geometry allocation, independently of repository metadata.
fn validate_size(rows: usize, columns: usize) -> Result<()> {
    if rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "Lloyd geometry dimensions exceed addressable memory".into(),
        ));
    }
    Ok(())
}
