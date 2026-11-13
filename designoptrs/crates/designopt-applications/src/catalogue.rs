//! Caller-supplied inward half-spaces and optional native point-cloud hull fitting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0
// Facet scores use the same sign convention as the DesignOptPy geometry interfaces.

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_regions::{
    CandidateRegion, ConvexHullRegion, GeometryWorkPolicy, RegionClassification,
};
use ndarray::{Array1, Array2, ArrayView2};
use serde::Serialize;

/// The five component interfaces in physical feasibility and fleet-cost column order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum QuadrotorComponent {
    /// Motor speed constant `[rpm/V]`, maximum current `[A]`, and mass `[g]`.
    Motor,
    /// Frame size `[inch]` and mass `[g]`.
    Frame,
    /// Electronic speed controller current rating `[A]` and mass `[g]`.
    Esc,
    /// Battery capacity `[mAh]`, maximum discharge current `[A]`, and mass `[g]`.
    Battery,
    /// Propeller diameter `[inch]`, pitch `[inch]`, and four-propeller set mass `[g]`.
    Propeller,
}

impl QuadrotorComponent {
    /// Return all five components in the documented model output order.
    pub const fn all() -> [Self; 5] {
        [
            Self::Motor,
            Self::Frame,
            Self::Esc,
            Self::Battery,
            Self::Propeller,
        ]
    }

    /// Return the number of required positive finite component design columns.
    pub const fn dimension(self) -> usize {
        match self {
            Self::Frame | Self::Esc => 2,
            _ => 3,
        }
    }

    /// Return the first component column in the complete 13-variable design row.
    pub const fn first_column(self) -> usize {
        match self {
            Self::Motor => 0,
            Self::Frame => 3,
            Self::Esc => 5,
            Self::Battery => 7,
            Self::Propeller => 10,
        }
    }

    /// Return the matching column in physical feasibility and component-cost outputs.
    pub const fn output_column(self) -> usize {
        match self {
            Self::Motor => 0,
            Self::Frame => 1,
            Self::Esc => 2,
            Self::Battery => 3,
            Self::Propeller => 4,
        }
    }

    /// Return the facet file name of this component in a catalogue folder.
    ///
    /// The optional `catalogue-io` loader reads this name. No file is shipped or opened implicitly.
    pub const fn catalogue_filename(self) -> &'static str {
        match self {
            Self::Motor => "motor_facets.csv",
            Self::Frame => "frame_facets.csv",
            Self::Esc => "esc_facets.csv",
            Self::Battery => "battery_facets.csv",
            Self::Propeller => "propeller_facets.csv",
        }
    }

    /// Return the component property names in design-column order.
    ///
    /// A catalogue file has one `point_<name>` column per property, then one `normal_<name>` column per property.
    /// The suffix of each name states its unit: `kv` is rpm/V, `_a` is amperes, `_g` is grams,
    /// `_in` is inches, and `_mah` is milliampere-hours.
    pub const fn property_names(self) -> &'static [&'static str] {
        match self {
            Self::Motor => &["kv", "peak_current_a", "mass_g"],
            Self::Frame => &["size_in", "mass_g"],
            Self::Esc => &["current_rating_a", "mass_g"],
            Self::Battery => &["capacity_mah", "maximum_discharge_current_a", "mass_g"],
            Self::Propeller => &["diameter_in", "pitch_in", "mass_g"],
        }
    }
}

/// Projection allowance for caller-supplied facet inequalities.
#[derive(Debug, Clone, Copy, Default)]
pub enum CatalogueTolerance {
    /// Subtract `K = max(10, d + 2)` floating-point spacings at the local projection scale, for `d`
    /// facet coordinates. The factor is ten up to eight coordinates and grows with `d` above, as the
    /// forward rounding bound `gamma_(d+1)` of a `d`-term projection sum does.
    #[default]
    LocalRoundoff,
    /// Subtract one finite nonnegative allowance from every outward facet projection.
    Absolute(f64),
}

impl CatalogueTolerance {
    /// Reject a negative or nonfinite absolute projection allowance.
    pub fn validate(self) -> Result<()> {
        if let Self::Absolute(value) = self
            && (!value.is_finite() || value < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "catalogue tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

/// Provenance of a catalogue boundary, distinct from product availability evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogueBoundarySource {
    /// The caller supplied precomputed facet reference points and inward normals.
    SuppliedFacets,
    /// Native `designopt-regions` fitted a full-dimensional hull from caller-supplied points.
    FittedPoints,
}

/// Immutable inward facet inequalities in the source component units.
///
/// A facet reference point lies on a flat boundary face. Its normal points toward allowed designs.
/// Membership requires `(query-reference) dot inward_normal >= -tolerance` for every facet.
/// This is a caller-supplied boundary model. It does not prove that a component is sold or manufacturable.
#[derive(Debug, Clone)]
pub struct CatalogueHull {
    facet_points: Array2<f64>,
    inward_normals: Array2<f64>,
    extent: Array1<f64>,
    source: CatalogueBoundarySource,
}

impl CatalogueHull {
    /// Validate and retain equally shaped finite facet arrays with one nonzero inward normal per row.
    ///
    /// Require at least one facet and one coordinate. Do not normalize normals or move their reference planes.
    /// Nonunit normals intentionally scale scores and explicit tolerances, so stored facet files keep their meaning.
    /// The caller owns normal orientation, boundary completeness, and catalogue provenance.
    pub fn from_facets(facet_points: Array2<f64>, inward_normals: Array2<f64>) -> Result<Self> {
        if facet_points.is_empty()
            || facet_points.dim() != inward_normals.dim()
            || facet_points
                .iter()
                .chain(inward_normals.iter())
                .any(|value| !value.is_finite())
            || inward_normals
                .rows()
                .into_iter()
                .any(|row| row.iter().all(|value| *value == 0.0))
        {
            return Err(DesignOptError::InvalidInput(
                "catalogue facets require equal nonempty finite shapes and nonzero inward normals"
                    .into(),
            ));
        }
        let extent = Array1::from_shape_fn(facet_points.ncols(), |column| {
            let lower = facet_points
                .column(column)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let upper = facet_points
                .column(column)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            upper - lower
        });
        if extent.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "catalogue facet extent is not finite".into(),
            ));
        }
        Ok(Self {
            facet_points,
            inward_normals,
            extent,
            source: CatalogueBoundarySource::SuppliedFacets,
        })
    }

    /// Fit a native full-dimensional convex hull of finite caller-provided catalogue points.
    ///
    /// Require positive width in every coordinate and at least `dimension+1` affine-independent points.
    /// `policy` bounds complete hull work; failure never becomes a box approximation or a successful empty hull.
    /// Return physical-unit reference points and inward unit normals. Near-degenerate fitting can be unavailable.
    pub fn from_points(points: ArrayView2<'_, f64>, policy: &GeometryWorkPolicy) -> Result<Self> {
        if points.is_empty() || points.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "catalogue points must be nonempty and finite".into(),
            ));
        }
        let lower = Array1::from_shape_fn(points.ncols(), |column| {
            points
                .column(column)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        });
        let upper = Array1::from_shape_fn(points.ncols(), |column| {
            points
                .column(column)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let bounds = DesignBox::new(lower, upper)?;
        let hull = ConvexHullRegion::fit(
            bounds,
            points,
            Array1::from_elem(points.nrows(), true).view(),
            policy,
        )
        .map_err(|error| {
            DesignOptError::Evaluation(format!("catalogue hull fitting failed: {error}"))
        })?;
        let widths = hull.bounds().lengths();
        let mut references = Array2::zeros((hull.facets().len(), points.ncols()));
        let mut normals = Array2::zeros(references.dim());
        for (facet_index, facet) in hull.facets().iter().enumerate() {
            references
                .row_mut(facet_index)
                .assign(&hull.vertices().row(facet.vertices[0]));
            let mut norm = 0.0_f64;
            for column in 0..points.ncols() {
                normals[[facet_index, column]] = -facet.normal[column] / widths[column];
                norm = norm.hypot(normals[[facet_index, column]]);
            }
            if !norm.is_finite() || norm <= 0.0 {
                return Err(DesignOptError::Numerical(
                    "physical catalogue normal is not representable".into(),
                ));
            }
            normals
                .row_mut(facet_index)
                .mapv_inplace(|value| value / norm);
        }
        let mut output = Self::from_facets(references, normals)?;
        output.source = CatalogueBoundarySource::FittedPoints;
        Ok(output)
    }

    /// Return the component coordinate count used by all facet rows.
    pub fn dimension(&self) -> usize {
        self.facet_points.ncols()
    }

    /// Return the number of supplied or fitted boundary faces.
    pub fn facet_count(&self) -> usize {
        self.facet_points.nrows()
    }

    /// Return source-unit facet reference points without copying them.
    pub fn facet_points(&self) -> &Array2<f64> {
        &self.facet_points
    }

    /// Return inward normals with their retained scaling.
    pub fn inward_normals(&self) -> &Array2<f64> {
        &self.inward_normals
    }

    /// Return whether the caller supplied facets or native point fitting produced them.
    pub fn source(&self) -> CatalogueBoundarySource {
        self.source
    }

    /// Classify finite sample rows and return authoritative labels and tolerance-adjusted signed scores.
    ///
    /// The score is the maximum of `-(query-reference) dot inward_normal - allowance` over all facets.
    /// Nonpositive scores satisfy every supplied inequality. Scores need not be Euclidean distances.
    /// Local allowances use facet-reference extents and query differences, independent of common translation.
    pub fn classify(
        &self,
        samples: ArrayView2<'_, f64>,
        tolerance: CatalogueTolerance,
    ) -> Result<RegionClassification> {
        tolerance.validate()?;
        if samples.ncols() != self.dimension() || samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "catalogue query rows must be finite and match the facet dimension".into(),
            ));
        }
        let mut score = Array1::from_elem(samples.nrows(), f64::NEG_INFINITY);
        for sample in 0..samples.nrows() {
            for facet in 0..self.facet_count() {
                let mut projection = 0.0;
                let mut query_magnitude = 0.0;
                let mut facet_magnitude = 0.0;
                for column in 0..self.dimension() {
                    let difference = samples[[sample, column]] - self.facet_points[[facet, column]];
                    let normal = self.inward_normals[[facet, column]];
                    projection += difference * normal;
                    query_magnitude += difference.abs() * normal.abs();
                    facet_magnitude += normal.abs() * self.extent[column];
                }
                if !projection.is_finite()
                    || !query_magnitude.is_finite()
                    || !facet_magnitude.is_finite()
                {
                    return Err(DesignOptError::Numerical(
                        "catalogue projection or its local scale is not finite".into(),
                    ));
                }
                let allowance = match tolerance {
                    CatalogueTolerance::Absolute(value) => value,
                    CatalogueTolerance::LocalRoundoff => {
                        let scale = query_magnitude.max(facet_magnitude).max(f64::MIN_POSITIVE);
                        let factor = self.dimension().saturating_add(2).max(10) as f64;
                        factor * (scale.next_up() - scale).abs()
                    }
                };
                let deficit = -projection - allowance;
                if !deficit.is_finite() {
                    return Err(DesignOptError::Numerical(
                        "catalogue facet deficit is not finite".into(),
                    ));
                }
                score[sample] = score[sample].max(deficit);
            }
        }
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
}

/// Five explicitly supplied catalogue boundaries in fixed component order.
#[derive(Debug, Clone)]
pub struct QuadrotorCatalogues {
    hulls: [CatalogueHull; 5],
}

impl QuadrotorCatalogues {
    /// Validate motor/frame/controller/battery/propeller dimensions as `3,2,2,3,3`.
    /// No default boundaries or product data are invented when a catalogue is missing.
    pub fn new(
        motor: CatalogueHull,
        frame: CatalogueHull,
        esc: CatalogueHull,
        battery: CatalogueHull,
        propeller: CatalogueHull,
    ) -> Result<Self> {
        let hulls = [motor, frame, esc, battery, propeller];
        for component in QuadrotorComponent::all() {
            if hulls[component.output_column()].dimension() != component.dimension() {
                return Err(DesignOptError::InvalidInput(format!(
                    "{component:?} catalogue requires {} coordinates",
                    component.dimension()
                )));
            }
        }
        Ok(Self { hulls })
    }

    /// Return the explicitly supplied boundary for one named component.
    pub fn hull(&self, component: QuadrotorComponent) -> &CatalogueHull {
        &self.hulls[component.output_column()]
    }
}

/// Classify positive finite component rows against the selected caller-provided catalogue boundary.
/// Return signed scores in source units; nonpositive scores lie inside the supplied facet model.
pub fn component_physical_feasibility(
    component: QuadrotorComponent,
    designs: ArrayView2<'_, f64>,
    catalogues: &QuadrotorCatalogues,
    tolerance: CatalogueTolerance,
) -> Result<Array1<f64>> {
    super::quadrotor::validate_samples(designs, component.dimension(), "component designs")?;
    Ok(catalogues
        .hull(component)
        .classify(designs, tolerance)?
        .score)
}
