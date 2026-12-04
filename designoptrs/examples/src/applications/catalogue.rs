//! Catalogue boundaries as inward half-spaces, the bundled quadrotor catalogue, and its facet records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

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
    /// Return all five components in [`QUADROTOR_COMPONENT_NAMES`](super::QUADROTOR_COMPONENT_NAMES) order.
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

    /// Return the column of the one property that sets the unit cost, counted within the component row.
    ///
    /// Each empirical cost fit, such as [`motor_cost`](super::motor_cost), reads only this property:
    /// the motor speed constant, frame size, controller current rating, battery capacity, or propeller diameter.
    pub const fn cost_column(self) -> usize {
        match self {
            Self::Motor | Self::Frame | Self::Esc | Self::Battery | Self::Propeller => 0,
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
    /// [`load_quadrotor_catalogues`](super::load_quadrotor_catalogues) reads this name in a caller folder, and
    /// [`bundled_quadrotor_catalogues`] embeds a file of this name from `data/quadrotor_catalogues` at compile time.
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

/// Projection allowance for caller-supplied facet inequalities. Default: [`CatalogueTolerance::LocalRoundoff`].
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
    /// Check the allowance.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a negative or nonfinite [`CatalogueTolerance::Absolute`] allowance.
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

/// Origin of a catalogue boundary. It says nothing about product availability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogueBoundarySource {
    /// The caller supplied precomputed facet reference points and inward normals.
    SuppliedFacets,
    /// Native `designopt-regions` fitted a full-dimensional hull from caller-supplied points.
    FittedPoints,
}

/// Immutable inward facet inequalities in the component units of [`QuadrotorComponent::property_names`].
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
    /// Build a hull from facet reference points and inward normals, one facet per row.
    ///
    /// The normals are not normalized, and the reference planes do not move. Nonunit normals scale scores and
    /// absolute tolerances, so stored facet files keep their meaning. The caller owns normal orientation,
    /// boundary completeness, and catalogue provenance.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for empty arrays, arrays of different shapes, a nonfinite value, or a zero normal.
    /// `Numerical` when the coordinate extent of the reference points is not finite.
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

    /// Fit a full-dimensional convex hull of finite catalogue points.
    ///
    /// The points need positive width in every coordinate and at least `dimension+1` affine-independent points.
    /// `policy` bounds the hull work. The hull has reference points in the component units and inward unit
    /// normals. A fitted hull can differ from a stored hull of the same points in its facets, normal scale, and
    /// boundary scores. Use [`CatalogueHull::from_facets`] when the stored planes and normal scaling must stay.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for empty or nonfinite points, and the errors of `DesignBox::new` for the point bounds.
    /// `Evaluation` when hull fitting fails, for example for near-degenerate points or exhausted work; a failure
    /// never becomes a box approximation or an empty hull. `Numerical` when a normal is not representable.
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

    /// Return the facet reference points, one facet per row, without copying them.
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

    /// Classify finite sample rows and return membership labels and signed scores after the allowance.
    ///
    /// The score is the maximum of `-(query-reference) dot inward_normal - allowance` over all facets.
    /// A nonpositive score satisfies every facet inequality and gives the label `true`. Scores need not be
    /// Euclidean distances. Local allowances use facet-reference extents and query differences, so a common
    /// translation of the facets and the query does not change them.
    ///
    /// # Errors
    ///
    /// The errors of [`CatalogueTolerance::validate`]. `InvalidInput` for a nonfinite value or a column count
    /// other than [`CatalogueHull::dimension`]. `Numerical` when a projection, its local scale, or a score is
    /// not finite.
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
    /// Collect the five component boundaries.
    ///
    /// Every boundary is required, so no boundary or product data is invented for a missing catalogue.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the motor, frame, controller, battery, and propeller hulls do not have
    /// 3, 2, 2, 3, and 3 coordinates.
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

    /// Return the boundary of one component.
    pub fn hull(&self, component: QuadrotorComponent) -> &CatalogueHull {
        &self.hulls[component.output_column()]
    }
}

/// Return the exact header of one component facet file.
///
/// The header holds `point_<name>` for each property of [`QuadrotorComponent::property_names`],
/// then `normal_<name>` for each property, in that order.
pub fn catalogue_csv_header(component: QuadrotorComponent) -> Vec<String> {
    let names = component.property_names();
    names
        .iter()
        .map(|name| format!("point_{name}"))
        .chain(names.iter().map(|name| format!("normal_{name}")))
        .collect()
}

/// Build one component boundary from CSV records that the caller has already read.
///
/// `records[0]` must equal [`catalogue_csv_header`] exactly: same names, same order, and same case.
/// Every later record is one facet. Its first half holds the facet reference point, and its second half holds
/// the inward normal, both in the component units. Each value must be a finite decimal number. The parser is
/// correctly rounded, so the shortest round-trip decimal text of a binary64 value gives that value exactly.
/// Normals are not rescaled.
///
/// # Errors
///
/// `InvalidInput` for a missing or different header, no facet record, a record with another field count, and
/// a field that is not a finite number (blank cells, NaN, infinity, and spaces around a value). The message
/// names the file of the component, the record number (the header is record 1), and the column.
/// The errors of [`CatalogueHull::from_facets`], such as a zero normal.
pub fn catalogue_hull_from_csv_records(
    component: QuadrotorComponent,
    records: &[Vec<String>],
) -> Result<CatalogueHull> {
    let header = catalogue_csv_header(component);
    let Some((first, facets)) = records.split_first() else {
        return Err(DesignOptError::InvalidInput(format!(
            "{} has no header row",
            component.catalogue_filename()
        )));
    };
    if *first != header {
        return Err(DesignOptError::InvalidInput(format!(
            "{} header must be {:?}, found {first:?}",
            component.catalogue_filename(),
            header.join(",")
        )));
    }
    if facets.is_empty() {
        return Err(DesignOptError::InvalidInput(format!(
            "{} has a header but no facet rows",
            component.catalogue_filename()
        )));
    }
    let dimension = component.dimension();
    let mut points = Array2::zeros((facets.len(), dimension));
    let mut normals = Array2::zeros((facets.len(), dimension));
    for (row, record) in facets.iter().enumerate() {
        if record.len() != header.len() {
            return Err(DesignOptError::InvalidInput(format!(
                "{} record {} has {} fields, expected {}",
                component.catalogue_filename(),
                row + 2,
                record.len(),
                header.len()
            )));
        }
        for (column, field) in record.iter().enumerate() {
            let value = field
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "{} record {} column {} must be a finite number, found {field:?}",
                        component.catalogue_filename(),
                        row + 2,
                        header[column]
                    ))
                })?;
            if column < dimension {
                points[[row, column]] = value;
            } else {
                normals[[row, column - dimension]] = value;
            }
        }
    }
    CatalogueHull::from_facets(points, normals)
}

/// Text of the five bundled facet files, in [`QuadrotorComponent::all`] order.
const BUNDLED_FACET_FILES: [&str; 5] = [
    include_str!("../../data/quadrotor_catalogues/motor_facets.csv"),
    include_str!("../../data/quadrotor_catalogues/frame_facets.csv"),
    include_str!("../../data/quadrotor_catalogues/esc_facets.csv"),
    include_str!("../../data/quadrotor_catalogues/battery_facets.csv"),
    include_str!("../../data/quadrotor_catalogues/propeller_facets.csv"),
];

/// Return the bundled quadrotor catalogue: the five component facet tables of `data/quadrotor_catalogues`.
///
/// The data holds one convex hull per component (motor, frame, electronic speed controller, battery,
/// propeller), with 40, 6, 10, 26, and 32 facets and 3, 2, 2, 3, and 3 coordinates in the units of
/// [`QuadrotorComponent::property_names`]. Each facet row holds a point on the boundary plane and its inward
/// unit normal. The author compiled the catalogue in October and November 2025 from product specifications
/// listed on getfpv.com and rotorriot.com; the values are listed values, not measurements. The data uses the
/// MIT OR Apache-2.0 license (see `data/quadrotor_catalogues/README.md`).
/// Hull membership marks the interpolation range of the tabulated components. It does not prove that a sold
/// component has those properties.
///
/// The five files are embedded at compile time, so the call reads no file at run time and gives the same
/// result on every call. The bundled text holds no quoted field, so a split at line ends and commas reads it
/// exactly; [`catalogue_hull_from_csv_records`] then builds each hull. The result equals
/// [`load_quadrotor_catalogues`](super::load_quadrotor_catalogues) on a folder that holds the same five files.
///
/// # Errors
///
/// `InvalidInput` for an empty line, which names the file and the record (the header is record 1), and the
/// errors of [`catalogue_hull_from_csv_records`]. The shipped files give no error.
pub fn bundled_quadrotor_catalogues() -> Result<QuadrotorCatalogues> {
    let mut hulls = Vec::with_capacity(5);
    for (component, text) in QuadrotorComponent::all()
        .into_iter()
        .zip(BUNDLED_FACET_FILES)
    {
        let mut records = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.is_empty() {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} record {} is an empty line",
                    component.catalogue_filename(),
                    index + 1
                )));
            }
            records.push(line.split(',').map(str::to_string).collect());
        }
        hulls.push(catalogue_hull_from_csv_records(component, &records)?);
    }
    let [motor, frame, esc, battery, propeller]: [CatalogueHull; 5] =
        hulls.try_into().map_err(|_| {
            DesignOptError::Evaluation(
                "internal catalogue sequence did not contain five components".into(),
            )
        })?;
    QuadrotorCatalogues::new(motor, frame, esc, battery, propeller)
}

/// Classify positive finite component rows against the catalogue boundary of `component`.
///
/// Return one signed score per row ([`CatalogueHull::classify`]); a nonpositive score lies inside.
///
/// # Errors
///
/// `InvalidInput` for a row that does not hold [`QuadrotorComponent::dimension`] positive finite values,
/// and the errors of [`CatalogueHull::classify`].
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
