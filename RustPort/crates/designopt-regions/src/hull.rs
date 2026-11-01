//! Full-dimensional convex hulls from an incremental visible-facet algorithm.
//!
//! Fit in unit-domain coordinates. Start with an affine-independent simplex.
//! Insert each remaining point by replacing visible facets with facets on the horizon.
//! The horizon contains ridges shared by one visible and one retained facet.
//! A final closed-boundary and point-containment check rejects inconsistent geometry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    check_work, classify_box, evidence_box, unavailable, validate_domain, validate_points,
    validate_rate,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionError, RegionResult,
};
use designopt_core::DesignBox;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
#[path = "hull_classification.rs"]
mod classification;
pub use classification::HullRegionOptions;
use std::collections::{BTreeMap, BTreeSet};

/// One simplicial hull facet. Its inequality is `normal · unit_point <= offset`.
/// Unit coordinates use the outer domain. A facet has exactly `dimension` vertex indices.
#[derive(Debug, Clone, Serialize)]
pub struct HullFacet {
    /// Indices into the hull's stored vertex matrix.
    pub vertices: Vec<usize>,
    /// Unit-length outward normal in unit-domain coordinates.
    pub normal: Array1<f64>,
    /// Finite supporting-plane offset in unit-domain coordinates.
    pub offset: f64,
}

/// A real convex hull with simplicial boundary facets in any positive dimension.
/// Rank-deficient evidence is unavailable; it never becomes a bounding-box substitute.
#[derive(Debug, Clone, Serialize)]
pub struct ConvexHullRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    vertices: Array2<f64>,
    unit_vertices: Array2<f64>,
    facets: Vec<HullFacet>,
    measure: f64,
    definition: Option<RegionDefinition>,
    fitted: bool,
    initialized: bool,
    options: HullRegionOptions,
    classification_references: Array2<f64>,
    classification_normals: Array2<f64>,
    classification_offsets: Array1<f64>,
}

impl ConvexHullRegion {
    /// Fit the full-dimensional hull of finite rows labeled inside.
    ///
    /// Inputs have one row per sample and one column per domain coordinate.
    /// Require at least `dimension + 1` affine-independent inside rows within the domain.
    /// Normalize by domain widths before the incremental hull calculation.
    /// Return retained evidence, boundary facets, and ambient volume.
    /// Near-degenerate facets and inconsistent boundaries return unavailable geometry.
    /// The policy limits live facets before each complete insertion; it does not approximate the hull.
    pub fn fit(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        Self::fit_native(
            bounds,
            samples,
            inside,
            policy,
            HullRegionOptions::default(),
        )
    }

    /// Fit native geometry with validated classifier units, placing supporting planes only once.
    pub(super) fn fit_native(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
        options: HullRegionOptions,
    ) -> RegionResult<Self> {
        options.validate()?;
        validate_domain(&bounds)?;
        let envelope = evidence_box(&bounds, samples, inside)?;
        let selected: Vec<usize> = inside
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let points = samples.select(Axis(0), &selected);
        let dimension = bounds.dimension();
        if points.nrows() <= dimension {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "a hull needs at least dimension + 1 inside rows",
            ));
        }
        let widths = bounds.lengths();
        let unit = Array2::from_shape_fn(points.dim(), |(i, j)| {
            (points[[i, j]] - bounds.lower()[j]) / widths[j]
        });
        validate_points(unit.view(), dimension)?;
        let tolerance = 128.0 * f64::EPSILON * (dimension as f64).powf(1.5);
        let initial = initial_simplex(unit.view(), tolerance)?;
        let mut interior = Array1::zeros(dimension);
        for &i in &initial {
            interior += &(&unit.row(i) / (dimension + 1) as f64);
        }

        let mut facets = Vec::new();
        check_work(dimension + 1, policy.maximum_facets, "initial hull facets")?;
        for omitted in 0..initial.len() {
            let face: Vec<usize> = initial
                .iter()
                .enumerate()
                .filter_map(|(j, &i)| (j != omitted).then_some(i))
                .collect();
            facets.push(make_facet(unit.view(), face, interior.view(), tolerance)?);
        }
        for point in 0..unit.nrows() {
            if initial.contains(&point) {
                continue;
            }
            let visible: Vec<bool> = facets
                .iter()
                .map(|face| face.normal.dot(&unit.row(point)) - face.offset > tolerance)
                .collect();
            if !visible.iter().any(|v| *v) {
                continue;
            }
            // Internal ridges occur twice among visible facets. Horizon ridges occur once.
            let mut ridges: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
            for (face, &is_visible) in facets.iter().zip(&visible) {
                if !is_visible {
                    continue;
                }
                for omitted in 0..dimension {
                    let mut ridge: Vec<usize> = face
                        .vertices
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &i)| (j != omitted).then_some(i))
                        .collect();
                    ridge.sort_unstable();
                    *ridges.entry(ridge).or_default() += 1;
                }
            }
            if ridges.values().any(|&count| count > 2) {
                return Err(unavailable(
                    GeometryStatus::HullConsistency,
                    "visible hull ridges do not form a manifold",
                ));
            }
            let horizon: Vec<Vec<usize>> = ridges
                .into_iter()
                .filter_map(|(ridge, count)| (count == 1).then_some(ridge))
                .collect();
            let retained = facets.len() - visible.iter().filter(|v| **v).count();
            check_work(
                retained.checked_add(horizon.len()).ok_or_else(|| {
                    unavailable(GeometryStatus::WorkLimit, "hull facet count overflowed")
                })?,
                policy.maximum_facets,
                "hull insertion facets",
            )?;
            let mut updated: Vec<HullFacet> = facets
                .into_iter()
                .zip(visible)
                .filter_map(|(face, remove)| (!remove).then_some(face))
                .collect();
            for mut ridge in horizon {
                ridge.push(point);
                updated.push(make_facet(unit.view(), ridge, interior.view(), tolerance)?);
            }
            facets = updated;
        }
        validate_hull(unit.view(), &facets, tolerance)?;
        // Each boundary simplex and the fixed interior point form a disjoint volume cone.
        let mut unit_measure = 0.0;
        let mut compensation = 0.0;
        let factorial = (1..=dimension)
            .try_fold(1.0_f64, |product, i| {
                let next = product * i as f64;
                next.is_finite().then_some(next)
            })
            .ok_or_else(|| {
                unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "hull dimension factorial overflowed",
                )
            })?;
        for face in &facets {
            let matrix = DMatrix::from_fn(dimension, dimension, |row, col| {
                unit[[face.vertices[col], row]] - interior[row]
            });
            let cone = matrix.determinant().abs() / factorial;
            if !cone.is_finite() || cone == 0.0 {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "hull volume cone is unrepresentable",
                ));
            }
            let adjusted = cone - compensation;
            let next = unit_measure + adjusted;
            compensation = (next - unit_measure) - adjusted;
            unit_measure = next;
        }
        let log_measure = unit_measure.ln() + widths.iter().map(|v| v.ln()).sum::<f64>();
        let measure = log_measure.exp();
        if !measure.is_finite() || measure <= 0.0 {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "physical hull measure is unrepresentable",
            ));
        }
        let indices: Vec<usize> = facets
            .iter()
            .flat_map(|face| face.vertices.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut remap = vec![usize::MAX; unit.nrows()];
        for (new, &old) in indices.iter().enumerate() {
            remap[old] = new;
        }
        for face in &mut facets {
            for i in &mut face.vertices {
                *i = remap[*i];
            }
        }
        let mut shape = Array1::from_elem(samples.nrows(), false);
        for &i in &indices {
            shape[selected[i]] = true;
        }
        let definition =
            RegionDefinition::new(samples.to_owned(), inside.to_owned())?.with_shape_mask(shape)?;
        let mut region = Self {
            bounds,
            envelope,
            vertices: points.select(Axis(0), &indices),
            unit_vertices: unit.select(Axis(0), &indices),
            facets,
            measure,
            definition: Some(definition),
            fitted: true,
            initialized: true,
            options,
            classification_references: Array2::zeros((0, dimension)),
            classification_normals: Array2::zeros((0, dimension)),
            classification_offsets: Array1::zeros(0),
        };
        region.rebuild_classification()?;
        Ok(region)
    }

    /// Store a pending box seed without enumerating corners or fitting facets.
    /// The first real refit preserves positive-width seed corners, subject to a fixed 100000-corner cap.
    pub fn from_box(
        bounds: DesignBox,
        candidate: DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        crate::base::validate_contained(&bounds, &candidate)?;
        policy.validate()?;
        let mut region = Self::new(bounds)?;
        region.envelope = candidate;
        region.initialized = true;
        Ok(region)
    }

    /// Return finite physical boundary vertices, one vertex per row.
    pub fn vertices(&self) -> &Array2<f64> {
        &self.vertices
    }

    /// Return simplicial facets with outward unit-domain equations.
    pub fn facets(&self) -> &[HullFacet] {
        &self.facets
    }

    /// Return the configured absolute facet tolerance. None selects local floating-point allowances.
    pub fn classification_tolerance(&self) -> Option<f64> {
        self.options.classification_tolerance
    }
    /// Return whether simplicial hull geometry has been fitted. Pending boxes expose empty vertex and facet arrays.
    pub fn is_fitted(&self) -> bool {
        self.fitted
    }
    /// Attach finite geometrically labeled evidence while preserving every actual hull vertex as shape evidence.
    /// The hull geometry remains unchanged. Appended vertices ensure the evidence still describes its boundary.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        validate_points(samples, self.bounds.dimension())?;
        if !self.fitted && !self.initialized {
            let labels = self.classify(samples)?.is_inside;
            return Self::fit_with_options(
                self.bounds.clone(),
                samples,
                labels.view(),
                &GeometryWorkPolicy::default(),
                self.options.clone(),
            );
        }
        let mut evidence =
            Array2::zeros((samples.nrows() + self.vertices.nrows(), samples.ncols()));
        for (i, row) in samples.rows().into_iter().enumerate() {
            evidence.row_mut(i).assign(&row);
        }
        for (i, row) in self.vertices.rows().into_iter().enumerate() {
            evidence.row_mut(samples.nrows() + i).assign(&row);
        }
        let labels = self.classify(evidence.view())?.is_inside;
        let shape = Array1::from_shape_fn(evidence.nrows(), |i| i >= samples.nrows());
        self.definition = Some(RegionDefinition::new(evidence, labels)?.with_shape_mask(shape)?);
        Ok(self)
    }
}

impl CandidateRegion for ConvexHullRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(if self.fitted {
            &self.bounds
        } else {
            &self.envelope
        })
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    fn sampling_box(&self) -> &DesignBox {
        &self.envelope
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        if !self.fitted {
            return classify_box(&self.envelope, &self.bounds, samples);
        }
        let deficits = self.facet_deficits(samples, None)?;
        let (inside, score) = self.options.scoring.score(deficits.view())?;
        let mut result = classify_box(&self.bounds, &self.bounds, samples)?;
        for i in 0..samples.nrows() {
            result.is_inside[i] &= inside[i];
            result.score[i] = result.score[i].max(score[i]);
        }
        Ok(result)
    }
    fn measure_is_defined(&self) -> bool {
        self.fitted || self.initialized || self.definition.is_some()
    }
    fn exact_measure(&self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if self.fitted {
            Ok(Some(self.measure))
        } else if self.initialized {
            Ok(Some(self.envelope.measure()?))
        } else {
            Ok(None)
        }
    }
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 {
            return Ok(self.clone());
        }
        if !self.fitted {
            if !self.initialized {
                return Ok(self.clone());
            }
            let mut grown = self.clone();
            grown.envelope = self.envelope.grow(&self.bounds, rate)?;
            return Ok(grown);
        }
        let center = self
            .unit_vertices
            .mean_axis(Axis(0))
            .ok_or_else(|| RegionError::InvalidInput("hull vertices are empty".into()))?;
        let mut expanded = Array2::zeros((2 * self.vertices.nrows(), self.bounds.dimension()));
        let widths = self.bounds.lengths();
        for (i, row) in self.unit_vertices.rows().into_iter().enumerate() {
            let mut direction = if self.options.normalize_growth_direction {
                &row - &center
            } else {
                let physical_center = self
                    .bounds
                    .interpolate(center.clone().insert_axis(Axis(0)).view())?
                    .row(0)
                    .to_owned();
                &self.vertices.row(i) - &physical_center
            };
            let norm = direction.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            if norm == 0.0 {
                return Err(unavailable(
                    GeometryStatus::HullConsistency,
                    "hull vertex equals its centroid",
                ));
            }
            direction /= norm;
            let mut step = rate;
            for j in 0..direction.len() {
                if direction[j] > 0.0 {
                    step = step.min((1.0 - row[j]) / direction[j]);
                }
                if direction[j] < 0.0 {
                    step = step.min(-row[j] / direction[j]);
                }
                expanded[[i, j]] = self.vertices[[i, j]];
            }
            for j in 0..direction.len() {
                expanded[[i + self.vertices.nrows(), j]] = self.bounds.lower()[j]
                    + (row[j] + step * direction[j]).clamp(0.0, 1.0) * widths[j];
            }
        }
        Self::fit(
            self.bounds.clone(),
            expanded.view(),
            Array1::from_elem(expanded.nrows(), true).view(),
            policy,
        )?
        .with_options(self.options.clone())
    }
}

/// Select a full-dimensional initial simplex with pivoted, twice-orthogonalized residuals.
/// Return `dimension + 1` indices, or unavailable geometry if affine rank is insufficient.
fn initial_simplex(points: ArrayView2<'_, f64>, tolerance: f64) -> RegionResult<Vec<usize>> {
    let mut chosen = vec![0usize];
    let origin = points.row(0);
    let mut basis: Vec<Array1<f64>> = Vec::new();
    for _ in 0..points.ncols() {
        let mut best = None;
        let mut best_norm = 0.0;
        for (i, row) in points.rows().into_iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            let mut residual = &row - &origin;
            for _ in 0..2 {
                for vector in &basis {
                    let projection = residual.dot(vector);
                    residual -= &(vector * projection);
                }
            }
            let norm = residual.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            if norm > best_norm {
                best_norm = norm;
                best = Some((i, residual));
            }
        }
        if best_norm <= tolerance {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "inside hull evidence lacks reliable full affine rank",
            ));
        }
        let (index, mut vector) = best.ok_or_else(|| {
            unavailable(
                GeometryStatus::Degenerate,
                "initial hull simplex is unavailable",
            )
        })?;
        vector /= best_norm;
        chosen.push(index);
        basis.push(vector);
    }
    Ok(chosen)
}

/// Build an outward supporting plane through `dimension` independent points.
/// Use a singular-value decomposition to obtain its null direction and orient it away from `interior`.
fn make_facet(
    points: ArrayView2<'_, f64>,
    mut vertices: Vec<usize>,
    interior: ArrayView1<'_, f64>,
    tolerance: f64,
) -> RegionResult<HullFacet> {
    vertices.sort_unstable();
    let dimension = points.ncols();
    let origin = points.row(vertices[0]);
    let mut normal = if dimension == 1 {
        Array1::ones(1)
    } else {
        let mut matrix = DMatrix::from_fn(dimension, dimension, |i, j| {
            if i < dimension - 1 {
                points[[vertices[i + 1], j]] - origin[j]
            } else {
                0.0
            }
        });
        // Unit edge rows make the rank decision depend on angles, not unequal edge lengths.
        for row in 0..dimension - 1 {
            let scale = (0..dimension).fold(0.0_f64, |largest, column| {
                largest.max(matrix[(row, column)].abs())
            });
            if !scale.is_finite() || scale == 0.0 {
                return Err(unavailable(
                    GeometryStatus::Degenerate,
                    "a hull facet edge is zero or not finite",
                ));
            }
            let norm = (0..dimension).fold(0.0_f64, |norm, column| {
                norm.hypot(matrix[(row, column)] / scale)
            });
            for column in 0..dimension {
                matrix[(row, column)] = matrix[(row, column)] / scale / norm;
            }
        }
        let decomposition = matrix.svd(false, true);
        if decomposition.singular_values[dimension - 2] <= tolerance {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "a hull horizon facet lacks reliable affine rank",
            ));
        }
        let vt = decomposition.v_t.ok_or_else(|| {
            unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "facet singular vectors are unavailable",
            )
        })?;
        Array1::from_iter((0..dimension).map(|j| vt[(dimension - 1, j)]))
    };
    let mut offset = normal.dot(&origin);
    let projection = normal.dot(&interior) - offset;
    if !projection.is_finite() || projection.abs() <= tolerance {
        return Err(unavailable(
            GeometryStatus::Degenerate,
            "hull interior is not separated reliably from a facet",
        ));
    }
    if projection > 0.0 {
        normal *= -1.0;
        offset = -offset;
    }
    Ok(HullFacet {
        vertices,
        normal,
        offset,
    })
}

/// Check closed simplicial topology and containment of all input points within the fit allowance.
/// Return no replacement geometry when either consistency check fails.
fn validate_hull(
    points: ArrayView2<'_, f64>,
    facets: &[HullFacet],
    tolerance: f64,
) -> RegionResult<()> {
    let dimension = points.ncols();
    let mut ridges: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    for face in facets {
        for omitted in 0..dimension {
            let ridge = face
                .vertices
                .iter()
                .enumerate()
                .filter_map(|(j, &i)| (j != omitted).then_some(i))
                .collect::<Vec<_>>();
            *ridges.entry(ridge).or_default() += 1;
        }
        if points
            .rows()
            .into_iter()
            .any(|row| face.normal.dot(&row) - face.offset > tolerance)
        {
            return Err(unavailable(
                GeometryStatus::HullConsistency,
                "hull facets disagree with the inside evidence",
            ));
        }
    }
    if ridges.values().any(|&count| count != 2) {
        return Err(unavailable(
            GeometryStatus::HullConsistency,
            "hull facets do not form a closed boundary",
        ));
    }
    Ok(())
}
