//! Parametric tube and movable-node truss models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::time::Instant;

use designopt_core::parallel::{WorkerCount, try_map_ordered};
use ndarray::{
    Array, Array1, Array2, Array3, ArrayView, ArrayView1, ArrayView2, Axis, Dimension, Ix2, Slice,
    Zip, array,
};
use serde::Serialize;

use crate::analysis::{SupportLoads, solve_prepared, validate_boundary_data, validate_source};
use crate::{
    ConditionMethod, ElementValues, TrussAnalysisOptions, TrussAnalysisResult, TrussError,
    TrussGeometry, TrussModel, TrussResult, prepare_truss_geometry,
};

/// Geometry, supports, and loads that every design row of a parametric evaluation shares.
///
/// Coordinates are finite, or NaN at a movable coordinate that a design row fills
/// ([`movable_node_positions`]). Loads are finite. A finite support entry prescribes that
/// displacement; NaN leaves the coordinate free. Connectivity holds zero-based endpoint pairs.
#[derive(Debug, Clone)]
pub struct TrussApplicationDefinition {
    node_positions: Array2<f64>,
    prescribed_displacements: Array2<f64>,
    node_forces: Array2<f64>,
    connectivity: Array2<usize>,
}

impl TrussApplicationDefinition {
    /// Validate the shared data and take ownership of its arrays.
    ///
    /// # Errors
    ///
    /// [`TrussError::InvalidInput`] for empty coordinates or an infinite coordinate; a connectivity
    /// without elements, without two columns, or with an out-of-range or self-connected pair; forces or
    /// supports of another shape; a nonfinite force; or an infinite support.
    pub fn new(
        node_positions: Array2<f64>,
        prescribed_displacements: Array2<f64>,
        node_forces: Array2<f64>,
        connectivity: Array2<usize>,
    ) -> TrussAnalysisResult<Self> {
        validate_source(&node_positions, &connectivity, true)?;
        validate_boundary_data(&node_positions, &node_forces, &prescribed_displacements)?;
        if connectivity.nrows() == 0 {
            return Err(TrussError::InvalidInput(
                "application connectivity must contain at least one element".into(),
            ));
        }
        Ok(Self {
            node_positions,
            prescribed_displacements,
            node_forces,
            connectivity,
        })
    }

    /// Return the coordinates; NaN marks a movable coordinate.
    pub fn node_positions(&self) -> &Array2<f64> {
        &self.node_positions
    }

    /// Return finite prescribed displacements and NaN free-coordinate markers.
    pub fn prescribed_displacements(&self) -> &Array2<f64> {
        &self.prescribed_displacements
    }

    /// Return the finite nodal loads.
    pub fn node_forces(&self) -> &Array2<f64> {
        &self.node_forces
    }

    /// Return zero-based element endpoint pairs.
    pub fn connectivity(&self) -> &Array2<usize> {
        &self.connectivity
    }

    /// Combine finite coordinates with positive element properties and shared boundary data.
    fn model(&self, areas: Array1<f64>, moduli: Array1<f64>) -> TrussAnalysisResult<TrussModel> {
        TrussModel::new(
            self.node_positions.clone(),
            self.connectivity.clone(),
            areas,
            moduli,
            self.node_forces.clone(),
            self.prescribed_displacements.clone(),
        )
    }

    /// Return the support classification and flattened loads that every design row shares.
    fn support_loads(&self) -> SupportLoads {
        SupportLoads::new(&self.prescribed_displacements, &self.node_forces)
    }

    /// Return the `(node, coordinate)` index of every NaN coordinate in node-row order.
    /// This is the order in which movable-node design columns fill the coordinates.
    fn movable_coordinates(&self) -> Vec<(usize, usize)> {
        self.node_positions
            .indexed_iter()
            .filter_map(|(index, value)| value.is_nan().then_some(index))
            .collect()
    }

    /// Return the base node coordinates with the movable coordinates filled by one design row.
    ///
    /// Inputs: `movable`, the indices of [`Self::movable_coordinates`] in their order, and
    /// `design`, one value per movable coordinate in that order. Output: a new node matrix in
    /// which entry `movable[k]` holds `design[k]`; every fixed coordinate is copied unchanged.
    /// This is the one fill rule of the crate, so a figure shows the geometry that a model
    /// evaluates. A call per design row means that a batch never holds every filled geometry.
    fn filled_node_positions(
        &self,
        movable: &[(usize, usize)],
        design: ArrayView1<'_, f64>,
    ) -> Array2<f64> {
        let mut positions = self.node_positions.clone();
        for (column, index) in movable.iter().copied().enumerate() {
            positions[index] = design[column];
        }
        positions
    }
}

/// Fill the movable coordinates of a truss definition with the values of each design row.
///
/// A movable coordinate is a node coordinate that a design chooses; the base geometry
/// `definition.node_positions()` holds NaN there. The movable-node evaluators use the same fill
/// rule, so a figure of these geometries shows the geometry that a model evaluates.
///
/// Inputs: `designs`, finite, shape `(n_samples, n_movable)`, where `n_movable` is the number of
/// NaN entries of the base geometry; both counts can be zero.
///
/// Output: a new array of shape `(n_samples, n_nodes, n_dimensions)`. Entry `i` is the base
/// geometry with its NaN entries replaced by `designs[i]` in row-major order: node rows first,
/// then coordinate columns within a row. All movable coordinates of one node therefore come before
/// those of the next node. The topology catalogues, the design spaces, and the evaluator columns use
/// this order. A node can have movable and fixed coordinates at the same time.
///
/// # Errors
///
/// [`TrussError::InvalidInput`] for another column count, a nonfinite design value, or an output
/// size that is not addressable.
///
/// # Examples
///
/// For the base `[[0, NaN], [NaN, 2], [NaN, NaN]]`, the design row `[1, 3, 4, 5]` gives
/// `[[0, 1], [3, 2], [4, 5]]`. The first value fills the second coordinate of node 0, the second
/// value the first coordinate of node 1, and the last two values node 2 in column order.
///
/// ```
/// use designopt_truss::{TrussApplicationDefinition, movable_node_positions};
/// use ndarray::array;
///
/// let definition = TrussApplicationDefinition::new(
///     array![[0.0, f64::NAN], [f64::NAN, 2.0], [f64::NAN, f64::NAN]],
///     array![[0.0, 0.0], [f64::NAN, f64::NAN], [f64::NAN, f64::NAN]],
///     ndarray::Array2::zeros((3, 2)),
///     array![[0, 1], [1, 2]],
/// )?;
/// let positions = movable_node_positions(array![[1.0, 3.0, 4.0, 5.0]].view(), &definition)?;
/// assert_eq!(positions.dim(), (1, 3, 2));
/// assert_eq!(positions.into_raw_vec_and_offset().0, [0.0, 1.0, 3.0, 2.0, 4.0, 5.0]);
/// # Ok::<(), designopt_truss::TrussError>(())
/// ```
pub fn movable_node_positions(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
) -> TrussAnalysisResult<Array3<f64>> {
    let movable = definition.movable_coordinates();
    validate_designs(designs, movable.len())?;
    let (nodes, dimensions) = definition.node_positions.dim();
    let fits = designs
        .nrows()
        .checked_mul(nodes)
        .and_then(|count| count.checked_mul(dimensions))
        .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
        .is_some_and(|bytes| bytes <= isize::MAX as usize);
    if !fits {
        return Err(TrussError::InvalidInput(
            "movable node positions exceed the addressable size".into(),
        ));
    }
    let mut positions = Array3::zeros((designs.nrows(), nodes, dimensions));
    for (mut geometry, design) in positions.outer_iter_mut().zip(designs.rows()) {
        geometry.assign(&definition.filled_node_positions(&movable, design));
    }
    Ok(positions)
}

/// Fixed property values with scalar, element-vector, or sample-by-element layout.
///
/// The layout states how the values repeat over the samples and elements of a batch.
/// The function that takes the values states their domain.
#[derive(Debug, Clone)]
pub enum SampleElementValues {
    /// Repeat one value over all samples and elements.
    Scalar(f64),
    /// Repeat one value per element over all samples.
    PerElement(Array1<f64>),
    /// Use a matrix with one sample per row and one element per column.
    PerDesign(Array2<f64>),
}

impl From<f64> for SampleElementValues {
    /// Wrap a scalar as [`SampleElementValues::Scalar`].
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}

impl From<Array1<f64>> for SampleElementValues {
    /// Wrap an element vector as [`SampleElementValues::PerElement`].
    fn from(value: Array1<f64>) -> Self {
        Self::PerElement(value)
    }
}

impl From<Array2<f64>> for SampleElementValues {
    /// Wrap a sample-by-element matrix as [`SampleElementValues::PerDesign`].
    fn from(value: Array2<f64>) -> Self {
        Self::PerDesign(value)
    }
}

impl SampleElementValues {
    /// Expand positive finite data to `(samples, elements)`; validate scalar/vector data for empty batches too.
    fn expand(
        &self,
        samples: usize,
        elements: usize,
        name: &str,
    ) -> TrussAnalysisResult<Array2<f64>> {
        match self {
            Self::Scalar(value) => {
                let values = ElementValues::Scalar(*value).expand(elements, name)?;
                Ok(Array2::from_shape_fn(
                    (samples, elements),
                    |(_, element)| values[element],
                ))
            }
            Self::PerElement(values) => {
                let values = ElementValues::PerElement(values.clone()).expand(elements, name)?;
                Ok(Array2::from_shape_fn(
                    (samples, elements),
                    |(_, element)| values[element],
                ))
            }
            Self::PerDesign(values) => {
                if values.dim() != (samples, elements)
                    || values
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0)
                {
                    return Err(TrussError::InvalidInput(format!(
                        "{name} requires a positive finite sample-by-element matrix"
                    )));
                }
                Ok(values.clone())
            }
        }
    }

    /// Expand fixed Poisson ratios to `(samples, elements)`; validate them for empty batches too.
    ///
    /// Every value must be finite with magnitude below one, because the local buckling critical
    /// stress needs a positive `1 - nu*nu`. The domain is checked first, so an invalid value is an
    /// error whatever the layout. Errors: `InvalidInput` for a value outside the domain, or for a
    /// vector or matrix of another shape.
    fn expand_poisson_ratio(
        &self,
        samples: usize,
        elements: usize,
    ) -> TrussAnalysisResult<Array2<f64>> {
        let in_domain = |value: &f64| value.is_finite() && value.abs() < 1.0;
        let valid = match self {
            Self::Scalar(value) => in_domain(value),
            Self::PerElement(values) => values.iter().all(in_domain),
            Self::PerDesign(values) => values.iter().all(in_domain),
        };
        if !valid {
            return Err(TrussError::InvalidInput(POISSON_RATIO_MESSAGE.into()));
        }
        match self {
            Self::Scalar(value) => Ok(Array2::from_elem((samples, elements), *value)),
            Self::PerElement(values) if values.len() == elements => Ok(Array2::from_shape_fn(
                (samples, elements),
                |(_, element)| values[element],
            )),
            Self::PerDesign(values) if values.dim() == (samples, elements) => Ok(values.clone()),
            _ => Err(TrussError::InvalidInput(
                "poisson_ratio must be scalar, element-sized, or sample-by-element".into(),
            )),
        }
    }
}

/// Error message of a Poisson ratio outside the open interval (-1, 1).
const POISSON_RATIO_MESSAGE: &str = "poisson_ratio must be finite with magnitude below one";

/// A material relation: one property value per sample and element, as a function of Young's modulus.
///
/// [`evaluate_truss_bar_properties_movable_nodes_with_options`] calls it once per nonempty batch, on
/// the calling thread, before the row solves. The relation must be elementwise: each row must get the
/// values that it would get alone. A relation that normalizes over the batch changes the result. A
/// closure `|modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>>` implements this trait.
pub trait ModulusFunction {
    /// Return the property values for the `(samples, elements)` modulus matrix.
    ///
    /// The matrix holds every row, also rows that nonpositive values or thick walls reject. Its values
    /// are finite. The output must have the same shape.
    ///
    /// # Errors
    ///
    /// Any [`TrussError`]; it aborts the evaluation.
    fn evaluate(&mut self, modulus: ArrayView2<'_, f64>) -> TrussAnalysisResult<Array2<f64>>;
}

impl<F> ModulusFunction for F
where
    F: for<'m> FnMut(ArrayView2<'m, f64>) -> TrussAnalysisResult<Array2<f64>>,
{
    /// Call the closure with the modulus matrix.
    fn evaluate(&mut self, modulus: ArrayView2<'_, f64>) -> TrussAnalysisResult<Array2<f64>> {
        self(modulus)
    }
}

/// A tube material property: fixed values or a function of Young's modulus.
pub enum MaterialProperty<'a> {
    /// Scalar, per-element, or per-design values. [`TubeMaterial`] states the domain of each property.
    Values(SampleElementValues),
    /// A material relation ([`ModulusFunction`]).
    OfModulus(&'a mut dyn ModulusFunction),
}

impl From<f64> for MaterialProperty<'_> {
    /// Store one fixed value for every sample and element.
    fn from(value: f64) -> Self {
        Self::Values(SampleElementValues::Scalar(value))
    }
}

impl From<Array1<f64>> for MaterialProperty<'_> {
    /// Store one fixed value per element for every sample.
    fn from(value: Array1<f64>) -> Self {
        Self::Values(SampleElementValues::PerElement(value))
    }
}

impl From<Array2<f64>> for MaterialProperty<'_> {
    /// Store one fixed value per sample and element.
    fn from(value: Array2<f64>) -> Self {
        Self::Values(SampleElementValues::PerDesign(value))
    }
}

impl From<SampleElementValues> for MaterialProperty<'_> {
    /// Wrap fixed values of any layout.
    fn from(value: SampleElementValues) -> Self {
        Self::Values(value)
    }
}

impl std::fmt::Debug for MaterialProperty<'_> {
    /// Show fixed values in full and a material function as `OfModulus(..)`.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Values(values) => formatter.debug_tuple("Values").field(values).finish(),
            Self::OfModulus(_) => formatter.write_str("OfModulus(..)"),
        }
    }
}

/// Density, yield strength, and optional Poisson ratio of
/// [`evaluate_truss_bar_properties_movable_nodes_with_options`].
#[derive(Debug)]
pub struct TubeMaterial<'a> {
    /// Mass per volume. Fixed values must be positive and finite.
    pub density: MaterialProperty<'a>,
    /// Yield strength in force per area. Fixed values must be positive and finite.
    pub yield_strength: MaterialProperty<'a>,
    /// Dimensionless Poisson ratio of the local buckling check. Fixed values must be finite with
    /// magnitude below one. `None` omits the local buckling columns.
    pub poisson_ratio: Option<MaterialProperty<'a>>,
}

impl<'a> TubeMaterial<'a> {
    /// Store density and yield strength without a Poisson ratio, so without local buckling columns.
    ///
    /// The evaluator validates fixed values against the batch shape.
    pub fn new(
        density: impl Into<MaterialProperty<'a>>,
        yield_strength: impl Into<MaterialProperty<'a>>,
    ) -> Self {
        Self {
            density: density.into(),
            yield_strength: yield_strength.into(),
            poisson_ratio: None,
        }
    }
}

/// A material model that returns one physical feasibility deficit per element.
///
/// A deficit at or below zero satisfies the material condition. The tube evaluators make one
/// `estimate_batch` call per nonempty batch, on the calling thread, after the structural solves, so
/// the model needs no thread safety. The default `estimate_batch` calls `estimate` once per design
/// row, in row order. Override `estimate_batch` to evaluate all rows in one call, for example in a
/// vectorized model. The evaluators apply [`TrussEvaluationOptions::nonfinite_material_policy`] to
/// the batch result, so the model does not need to know it.
pub trait MaterialFeasibilityEstimator {
    /// Return one deficit per element for the modulus and density vectors of one design.
    ///
    /// Both vectors have one entry per element. The modulus values are finite design values. The
    /// density values are finite design or fixed values, except with a density function of
    /// [`evaluate_truss_bar_properties_movable_nodes_with_options`]: there they can be nonfinite or
    /// nonpositive in rows that the evaluator rejects anyway. Nonpositive values reject their design
    /// row but still reach this method.
    ///
    /// # Errors
    ///
    /// Any [`TrussError`]; it aborts the evaluation.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>>;

    /// Return a sample-by-element matrix of deficits for modulus and density matrices of equal shape.
    ///
    /// Each row is one design, including rows that nonpositive values or thick walls reject.
    /// The value domains are those of [`Self::estimate`]. The default calls `estimate` for each row
    /// in order. It does not check finiteness, because the policy belongs to the evaluator options.
    ///
    /// # Errors
    ///
    /// The first error of `estimate`, or, in the default, [`TrussError::InvalidInput`] for a row of
    /// the wrong length; the rows after it are not evaluated.
    fn estimate_batch(
        &mut self,
        modulus: ArrayView2<'_, f64>,
        density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        let mut deficits = Array2::zeros(modulus.dim());
        for (sample, mut deficit_row) in deficits.rows_mut().into_iter().enumerate() {
            let scores = self.estimate(modulus.row(sample), density.row(sample))?;
            if scores.len() != modulus.ncols() {
                return Err(TrussError::InvalidInput(
                    "material estimator must return one deficit per element".into(),
                ));
            }
            deficit_row.assign(&scores);
        }
        Ok(deficits)
    }
}

impl<F> MaterialFeasibilityEstimator for F
where
    F: for<'m, 'd> FnMut(
        ArrayView1<'m, f64>,
        ArrayView1<'d, f64>,
    ) -> TrussAnalysisResult<Array1<f64>>,
{
    /// Call the closure with the modulus and density vectors.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        self(modulus, density)
    }
}

/// How the tube evaluators treat a nonfinite value from a material callback.
///
/// The policy covers the deficits of a [`MaterialFeasibilityEstimator`] and the density and
/// yield-strength values of a [`ModulusFunction`]. It never applies to design rows or to fixed
/// material values; a nonfinite value there is always an input error.
///
/// A deficit must not be NaN, because NaN compares false with every limit, so neither a satisfied
/// nor a violated condition can be read from it. A NaN from a callback usually means a broken model,
/// so the default raises to find it. Use `Reject` when the callback marks an undefined material with
/// NaN or positive infinity, for example a lookup outside its table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NonfiniteMaterialPolicy {
    /// Return [`TrussError::InvalidInput`] for a nonfinite value. The default.
    #[default]
    Raise,
    /// Read NaN and positive infinity as a violated material condition: the deficit becomes positive
    /// infinity, so only that design is physically infeasible, and the batch continues. Negative
    /// infinity stays a satisfied condition.
    Reject,
}

impl NonfiniteMaterialPolicy {
    /// Return the stable name: `raise` or `reject`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Raise => "raise",
            Self::Reject => "reject",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Raise, Self::Reject];

    /// Read a stable name (see [`Self::name`]) under the choice-name rule of
    /// [`designopt_core::choice_names`].
    ///
    /// # Errors
    ///
    /// [`TrussError::InvalidInput`] for any other text.
    pub fn from_name(name: &str) -> TrussAnalysisResult<Self> {
        Self::ALL
            .into_iter()
            .find(|policy| designopt_core::choice_names::choice_name_matches(name, policy.name()))
            .ok_or_else(|| {
                TrussError::InvalidInput(format!(
                    "unknown nonfinite material policy {name:?}; use raise or reject"
                ))
            })
    }
}
designopt_core::assert_choice_names!(NonfiniteMaterialPolicy, name);

/// Options of the `_with_options` evaluators.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrussEvaluationOptions {
    /// Keep [`TrussEvaluationDiagnostics`]: elapsed time, accepted responses, and rejection reasons.
    /// Default: `false`.
    pub keep_diagnostics: bool,
    /// Number of threads that solve the design rows. Default: `WorkerCount::ONE`, the serial loop.
    ///
    /// Every value, rejection, and error is the same for any worker count. The batch returns the
    /// first error in row order; rows after it can already be solved, and their results are dropped.
    /// Batches with fewer than 1024 element rows (design rows times elements) stay serial, because
    /// thread starts cost more than they save there. Material callbacks always run on the calling
    /// thread. Elapsed times change with the schedule.
    pub workers: WorkerCount,
    /// Method of the condition numbers of every row solve. Default: [`ConditionMethod::Exact`].
    /// Tradeoff: the estimate saves solves per row, but it is a lower bound, so a row near the rank
    /// threshold can be accepted where the exact method rejects it.
    pub condition_method: ConditionMethod,
    /// Treatment of a nonfinite material-callback value in the tube evaluators. Default:
    /// [`NonfiniteMaterialPolicy::Raise`]. [`evaluate_movable_node_truss_with_options`] has no
    /// material callback and ignores this field.
    pub nonfinite_material_policy: NonfiniteMaterialPolicy,
}

/// Smallest batch size, in design rows times elements, that splits the row solves over threads.
///
/// One row costs some microseconds plus about two microseconds per element. Below this size the
/// thread starts, some tenths of a millisecond on a busy computer, cost more than the parallel
/// solves save. The value changes only the run time, never a result.
const PARALLEL_MINIMUM_ELEMENT_ROWS: usize = 1024;

/// Return the worker count for `rows` design rows of `elements` elements: one worker below the
/// minimum batch size, otherwise `options.workers`.
fn row_workers(options: &TrussEvaluationOptions, rows: usize, elements: usize) -> WorkerCount {
    if rows.saturating_mul(elements) < PARALLEL_MINIMUM_ELEMENT_ROWS {
        WorkerCount::ONE
    } else {
        options.workers
    }
}

/// One evaluated design row, kept until the batch stores the rows in row order.
enum RowResponse {
    /// Finite measures, and the complete mechanical response when diagnostics are kept.
    /// The response is boxed, so a row without diagnostics stays small.
    Accepted {
        measures: Vec<f64>,
        response: Option<Box<TrussResult>>,
    },
    /// A physical rejection and its explanation.
    Rejected(String),
}

impl RowResponse {
    /// Classify the result of one row solve.
    ///
    /// Input: the solve result and whether diagnostics are kept. Output: an accepted or rejected
    /// row. A physical rejection is a row result. Any other error is returned and aborts the batch.
    fn from_solve(
        solve: TrussAnalysisResult<(TrussResult, Vec<f64>)>,
        keep_diagnostics: bool,
    ) -> TrussAnalysisResult<Self> {
        match solve {
            Ok((response, measures)) => Ok(Self::Accepted {
                measures,
                response: keep_diagnostics.then(|| Box::new(response)),
            }),
            Err(TrussError::DesignRejected(reason)) => Ok(Self::Rejected(reason)),
            Err(error) => Err(error),
        }
    }
}

/// Optional evidence of a batch evaluation.
#[derive(Debug, Clone)]
pub struct TrussEvaluationDiagnostics {
    /// Elapsed batch time in seconds, including the shared geometry preparation.
    pub elapsed_seconds: f64,
    /// One accepted response per design; rejected rows contain `None`.
    pub responses: Vec<Option<TrussResult>>,
    /// One explanation per rejected row; accepted rows contain `None`.
    pub rejection_reasons: Vec<Option<String>>,
}

/// Performance measures and physical feasibility deficits of a batch, one design per row.
///
/// The last physical feasibility column is the structural-rejection column. A rejected row has no
/// accepted structure ([`TrussError::DesignRejected`], or, in a tube evaluator, a tube or material
/// value that is not positive or a wall thicker than its radius): it holds positive infinity in every performance column and in the structural-rejection column. An
/// accepted row holds negative infinity there, a satisfied deficit without margin. A numerical range
/// failure is an error of the whole call, never a rejected row.
#[derive(Debug, Clone)]
pub struct TrussMappingResult {
    /// Performance measures, shape `(samples, performance_names.len())`.
    pub performance: Array2<f64>,
    /// Physical feasibility deficits; a value at or below zero is satisfied. Each evaluator states
    /// its columns.
    pub physical_feasibility: Array2<f64>,
    /// Name of each performance column, with zero-based element indices.
    pub performance_names: Vec<String>,
    /// Evidence with [`TrussEvaluationOptions::keep_diagnostics`]; otherwise `None`.
    pub diagnostics: Option<TrussEvaluationDiagnostics>,
}

impl TrussMappingResult {
    /// Convert to a [`designopt_core::MappingResponse`]; the names and diagnostics are dropped.
    ///
    /// # Errors
    ///
    /// [`designopt_core::DesignOptError::InvalidInput`] when the two arrays have different row counts
    /// or hold NaN, which only a hand-built record can do.
    pub fn into_mapping_response(self) -> designopt_core::Result<designopt_core::MappingResponse> {
        designopt_core::MappingResponse::new(self.performance, self.physical_feasibility)
    }
}

/// Fixed element properties of [`evaluate_movable_node_truss`].
///
/// A density adds the mass column. Second moments of area add the Euler buckling ratio columns.
#[derive(Debug, Clone)]
pub struct MovableNodeProperties {
    /// Positive finite areas, scalar or one per element.
    pub cross_section_areas: ElementValues,
    /// Positive finite Young's moduli, scalar or one per element.
    pub young_moduli: ElementValues,
    /// Optional positive finite mass densities, scalar or one per element.
    pub density: Option<ElementValues>,
    /// Optional positive finite second moments of area, scalar or one per element.
    pub moments_of_inertia: Option<ElementValues>,
}

impl MovableNodeProperties {
    /// Store area and modulus without density and second moments of area.
    ///
    /// The evaluator validates the values against the element count.
    pub fn new(
        cross_section_areas: impl Into<ElementValues>,
        young_moduli: impl Into<ElementValues>,
    ) -> Self {
        Self {
            cross_section_areas: cross_section_areas.into(),
            young_moduli: young_moduli.into(),
            density: None,
            moments_of_inertia: None,
        }
    }
}

/// Return the performance names of the tube evaluators for the element count of `definition`.
///
/// The names are `displacement_in_load_direction`, `mass`, then `stress[i]` per element (or
/// `stress_to_yield_ratio[i]` with `normalized_stress`), then `buckling_ratio[i]` per element.
pub fn truss_performance_names(
    definition: &TrussApplicationDefinition,
    normalized_stress: bool,
) -> Vec<String> {
    let mut names = vec!["displacement_in_load_direction".into(), "mass".into()];
    let stress = if normalized_stress {
        "stress_to_yield_ratio"
    } else {
        "stress"
    };
    names
        .extend((0..definition.connectivity.nrows()).map(|element| format!("{stress}[{element}]")));
    names.extend(
        (0..definition.connectivity.nrows()).map(|element| format!("buckling_ratio[{element}]")),
    );
    names
}

/// Return the names of [`truss_performance_names`] followed by `local_buckling_ratio[i]` per element.
pub fn truss_performance_names_with_local_buckling(
    definition: &TrussApplicationDefinition,
    normalized_stress: bool,
) -> Vec<String> {
    let mut names = truss_performance_names(definition, normalized_stress);
    names.extend(
        (0..definition.connectivity.nrows())
            .map(|element| format!("local_buckling_ratio[{element}]")),
    );
    names
}

/// Return the planar two-bar teaching structure under a vertical nodal load.
///
/// Fixed nodes at `(0, 0)` and `(0, 1)` connect to the free node at `(1, 0.5)`, which carries `load`.
/// A negative load acts downward.
///
/// # Errors
///
/// [`TrussError::InvalidInput`] for a nonfinite load.
pub fn two_bar_definition(load: f64) -> TrussAnalysisResult<TrussApplicationDefinition> {
    TrussApplicationDefinition::new(
        array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
        array![[0.0, 0.0], [0.0, 0.0], [f64::NAN, f64::NAN]],
        array![[0.0, 0.0], [0.0, 0.0], [0.0, load]],
        array![[0, 2], [1, 2]],
    )
}

/// Area, second moment of area, and wall deficit of hollow circular sections (tubes).
///
/// [`tube_section_properties`] returns this record. Every array has the shape of the radius and
/// thickness inputs. Entry `k` of each array describes the section of entry `k` of the inputs.
#[derive(Debug, Clone)]
pub struct TubeSectionProperties<D: Dimension> {
    /// Section area `pi*t*(2*r-t)` in length squared.
    /// NaN (unavailable) where `geometry_deficit` is positive.
    pub area: Array<f64, D>,
    /// Second moment of area about a diameter, `area*(r*r+(r-t)*(r-t))/4`, in length to the fourth power.
    /// NaN (unavailable) where `geometry_deficit` is positive.
    pub moment_of_inertia: Array<f64, D>,
    /// Wall deficit `t-r`. A value at or below zero is a valid section.
    /// Positive infinity marks an invalid primitive dimension: a radius or thickness that is not positive and finite.
    pub geometry_deficit: Array<f64, D>,
}

/// Return the area, second moment of area, and wall deficit of hollow circular sections.
///
/// A hollow circular section, or tube, has an outer radius `r` and a wall thickness `t`.
/// The function evaluates each pair of corresponding entries separately.
/// The tube evaluators of this crate use the same formulas.
///
/// Inputs: `radius` and `thickness`, real arrays of equal shape in one length unit. Any dimension is
/// accepted, including zero-dimensional and empty arrays. NaN, infinity, zero, and negative values are
/// accepted. They mark an invalid primitive dimension, not an error.
///
/// Output: three arrays with the input shape. `geometry_deficit` is `t-r`, or positive infinity where
/// `r` or `t` is not positive and finite. An entry is a valid section when this deficit is at or below
/// zero. `area` and `moment_of_inertia` hold the section values of the valid entries and NaN
/// (unavailable) for every other entry. A wall equal to the radius (`t == r`) is a solid circular bar
/// and is a valid section.
///
/// The area is the outer circle minus the concentric inner circle of radius `r-t`:
/// `pi*(r*r-(r-t)*(r-t)) = pi*t*(2*r-t)`. The factored form avoids the cancellation of two nearly
/// equal squared radii for a thin wall. The second moment of area is the integral of the squared
/// distance from a bending axis through the section center (a diameter). For the tube it is
/// `pi*(r^4-(r-t)^4)/4`, written as `area*(r*r+(r-t)*(r-t))/4`. Bending and buckling checks use it.
/// A wall thicker than the radius gives a negative inner radius, so the formulas would describe a
/// fictitious annulus. The positive deficit reports this condition, and the properties are unavailable.
///
/// Numeric domain: ordinary engineering magnitudes in double precision. The formulas use their plain
/// form. A valid section whose area or second moment of area overflows or underflows is an error. The
/// function never returns an infinite or zero property, because an infinite second moment of area
/// would give a compressed bar zero buckling demand. For example, `r = 1e155` and `t = 1e-155` give
/// the finite area `2*pi` but an infinite second moment of area, so the call returns an error.
///
/// # Errors
///
/// - [`TrussError::InvalidInput`] when the two shapes differ (the function does not broadcast).
/// - [`TrussError::Numerical`] when the area or the second moment of area of a valid section is not
///   positive and finite. The function checks the area of every valid entry before any second
///   moment, so an input with both failures reports the area.
pub fn tube_section_properties<D: Dimension>(
    radius: ArrayView<'_, f64, D>,
    thickness: ArrayView<'_, f64, D>,
) -> TrussAnalysisResult<TubeSectionProperties<D>> {
    if radius.shape() != thickness.shape() {
        return Err(TrussError::InvalidInput(
            "radius and thickness must have the same shape".into(),
        ));
    }
    // Wall deficit, or positive infinity for a radius or thickness that is not positive and finite.
    let geometry_deficit = Zip::from(&radius)
        .and(&thickness)
        .map_collect(|&radius, &thickness| {
            if is_positive_finite(radius) && is_positive_finite(thickness) {
                thickness - radius
            } else {
                f64::INFINITY
            }
        });
    // Check the area of every valid section first, then every second moment of area.
    let area = Zip::from(&radius)
        .and(&thickness)
        .and(&geometry_deficit)
        .map_collect(|&radius, &thickness, &deficit| {
            if deficit <= 0.0 {
                PI * thickness * (2.0 * radius - thickness)
            } else {
                f64::NAN
            }
        });
    for (value, deficit) in area.iter().zip(&geometry_deficit) {
        if *deficit <= 0.0 {
            require_positive_response(*value, "tube section area")?;
        }
    }
    let moment_of_inertia = Zip::from(&area)
        .and(&radius)
        .and(&thickness)
        .and(&geometry_deficit)
        .map_collect(|&area, &radius, &thickness, &deficit| {
            if deficit <= 0.0 {
                let inner_radius = radius - thickness;
                area * (radius * radius + inner_radius * inner_radius) / 4.0
            } else {
                f64::NAN
            }
        });
    for (value, deficit) in moment_of_inertia.iter().zip(&geometry_deficit) {
        if *deficit <= 0.0 {
            require_positive_response(*value, "tube second moment of area")?;
        }
    }
    Ok(TubeSectionProperties {
        area,
        moment_of_inertia,
        geometry_deficit,
    })
}

/// Evaluate tube bars whose rows hold `radius, thickness, modulus, density, yield_strength` per element.
///
/// `designs` has shape `(samples, 5*elements)` with finite values; the definition has no movable
/// coordinate. A nonpositive design value or a wall thicker than its radius rejects only its row.
/// The default [`TrussEvaluationOptions`] apply.
///
/// Output: `performance` has the columns of [`truss_performance_names`] with `normalized_stress`:
/// the load-direction displacement, the mass `sum(density*A*L)`, `|stress|/yield_strength` per
/// element, and the Euler ratio `max(-N, 0)/(pi^2*E*I/L^2)` per element. `physical_feasibility`
/// holds one geometry deficit per element (`thickness - radius`, or positive infinity for a
/// nonpositive value), then one material deficit per element when an estimator is given, then the
/// structural-rejection column. A positive material deficit does not stop the structural solve.
///
/// # Errors
///
/// - [`TrussError::InvalidInput`] for another design width, a nonfinite design value, a definition
///   with a movable coordinate, an estimator result of another shape, or a nonfinite deficit.
/// - [`TrussError::Numerical`] when a valid section has an area or second moment of area outside the
///   positive range (also in a row that another value rejects), or for a row solve, an Euler load, or
///   a performance value outside the finite range.
/// - [`TrussError::DesignRejected`] when the shared geometry has an unresolved bar length or a
///   mechanism.
/// - Any error of the estimator.
pub fn evaluate_truss_bar_properties(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
) -> TrussAnalysisResult<TrussMappingResult> {
    evaluate_truss_bar_properties_with_options(
        designs,
        definition,
        material_feasibility_estimator,
        &TrussEvaluationOptions::default(),
    )
}

/// Evaluate five-property tube rows with [`TrussEvaluationOptions`].
///
/// The inputs, outputs, and errors are those of [`evaluate_truss_bar_properties`]. Under
/// [`NonfiniteMaterialPolicy::Reject`], a nonfinite deficit is not an error.
pub fn evaluate_truss_bar_properties_with_options(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let elements = definition.connectivity.nrows();
    validate_designs(designs, 5 * elements)?;
    let property = |offset| {
        Array2::from_shape_fn((designs.nrows(), elements), |(sample, element)| {
            designs[[sample, 5 * element + offset]]
        })
    };
    evaluate_tubes(
        definition,
        TubeProperties::new(
            property(0),
            property(1),
            property(2),
            property(3),
            property(4),
        ),
        material_feasibility_estimator,
        options,
    )
}

/// Evaluate tube bars whose rows hold `radius, thickness, modulus` per element, with fixed materials.
///
/// `designs` has shape `(samples, 3*elements)` with finite values. Density and yield strength are
/// positive and finite, in any [`SampleElementValues`] layout; they are validated even for an empty
/// batch. A nonpositive design value rejects only its row. The outputs are those of
/// [`evaluate_truss_bar_properties`].
///
/// # Errors
///
/// The errors of [`evaluate_truss_bar_properties`], and [`TrussError::InvalidInput`] for a density or
/// yield strength that is not positive and finite or has another shape.
pub fn evaluate_truss_bar_properties_fixed_material(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    density: impl Into<SampleElementValues>,
    yield_strength: impl Into<SampleElementValues>,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
) -> TrussAnalysisResult<TrussMappingResult> {
    evaluate_truss_bar_properties_fixed_material_with_options(
        designs,
        definition,
        density,
        yield_strength,
        material_feasibility_estimator,
        &TrussEvaluationOptions::default(),
    )
}

/// Evaluate three-property tube rows with fixed materials and [`TrussEvaluationOptions`].
///
/// The inputs, outputs, and errors are those of [`evaluate_truss_bar_properties_fixed_material`].
/// Under [`NonfiniteMaterialPolicy::Reject`], a nonfinite deficit is not an error.
pub fn evaluate_truss_bar_properties_fixed_material_with_options(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    density: impl Into<SampleElementValues>,
    yield_strength: impl Into<SampleElementValues>,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let elements = definition.connectivity.nrows();
    validate_designs(designs, 3 * elements)?;
    let property = |offset| {
        Array2::from_shape_fn((designs.nrows(), elements), |(sample, element)| {
            designs[[sample, 3 * element + offset]]
        })
    };
    evaluate_tubes(
        definition,
        TubeProperties::new(
            property(0),
            property(1),
            property(2),
            density
                .into()
                .expand(designs.nrows(), elements, "density")?,
            yield_strength
                .into()
                .expand(designs.nrows(), elements, "yield_strength")?,
        ),
        material_feasibility_estimator,
        options,
    )
}

/// Evaluate tube bars with variable materials together with movable node coordinates.
///
/// Each design row holds the outer radius, the wall thickness, and Young's modulus of every element
/// in connectivity order, followed by the movable node coordinates. For two bars and one movable
/// node in a plane, a row is `[r0, t0, E0, r1, t1, E1, x, y]`. Density, yield strength, and the
/// optional Poisson ratio are fixed values or functions of the modulus (material relations,
/// [`ModulusFunction`]). With a Poisson ratio, the performance gains one local buckling ratio per
/// element. [`evaluate_truss_bar_properties_movable_nodes_with_options`] documents the inputs,
/// outputs, steps, and theory.
///
/// # Errors
///
/// The errors of [`evaluate_truss_bar_properties_movable_nodes_with_options`] with the default
/// options.
pub fn evaluate_truss_bar_properties_movable_nodes(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    material: &mut TubeMaterial<'_>,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
) -> TrussAnalysisResult<TrussMappingResult> {
    evaluate_truss_bar_properties_movable_nodes_with_options(
        designs,
        definition,
        material,
        material_feasibility_estimator,
        &TrussEvaluationOptions::default(),
    )
}

/// Evaluate tube bars with variable materials and movable node coordinates, with options.
///
/// Inputs:
///
/// - `designs`: shape `(samples, 3*elements + movable_coordinates)`, finite values. Columns `3e`,
///   `3e+1`, and `3e+2` hold the radius, thickness, and modulus of element `e`. The last columns fill
///   the NaN coordinates of the definition in the order of [`movable_node_positions`] (node rows
///   first, then coordinate columns). The count of movable coordinates can be zero. A nonpositive
///   radius, thickness, or modulus is a physically impossible design: only its row is rejected.
/// - `definition`: base geometry, connectivity, loads, and supports, with NaN at the movable coordinates.
/// - `material`: density (mass per volume) and yield strength (force per area), each a positive finite
///   fixed value (scalar, per element, or per design) or a [`ModulusFunction`]; and an optional Poisson
///   ratio, fixed with every value finite and of magnitude below one, or a function. A fixed value is a
///   model parameter, so an invalid fixed value is an error, also for an empty batch. A function is called
///   once per nonempty batch with the `(samples, elements)` modulus matrix of all rows, in the order
///   density, yield strength, Poisson ratio. A function error aborts the call.
/// - `material_feasibility_estimator`: as in [`evaluate_truss_bar_properties`]. It receives the modulus
///   matrix and the resolved density matrix. With a density function, that matrix can hold nonfinite or
///   nonpositive values: under `Reject` in any row, and under `Raise` in rows that their design values
///   reject. Such rows are rejected whatever the estimator returns.
/// - `options`: `keep_diagnostics` retains the accepted responses, the rejection reasons, and the
///   elapsed time, which includes the material function calls. `workers` splits the row solves; the
///   result does not depend on it. Material functions run before the row solves and the estimator after
///   them, both on the calling thread. `condition_method` applies to every row solve.
///   [`nonfinite_material_policy`](TrussEvaluationOptions::nonfinite_material_policy) governs the
///   estimator scores and the density and yield-strength function values.
///
/// Output: `performance` has shape `(samples, 2 + 2*elements)` without a Poisson ratio and
/// `(samples, 2 + 3*elements)` with one: the load-direction displacement, the total mass,
/// `|stress|/yield_strength` per element, the Euler buckling ratio per element, and, with a Poisson
/// ratio, the local buckling ratio per element. `performance_names` are
/// [`truss_performance_names`]`(definition, true)` or, with a Poisson ratio,
/// [`truss_performance_names_with_local_buckling`]`(definition, true)`. `physical_feasibility` holds one
/// geometry deficit per element, then one material deficit per element when an estimator is given,
/// then the structural-rejection column ([`TrussMappingResult`]). The geometry deficit is
/// `thickness - radius`, or positive infinity where the radius, thickness, modulus, density, or yield
/// strength of that element is not positive and finite. An empty batch returns arrays with zero rows
/// and the widths above, and calls no material function and no estimator.
/// With `keep_diagnostics`, a row that only a material-function value rejects has the reason
/// "a material function value is not positive and finite".
///
/// Steps:
///
/// 1. Validate the designs and the fixed material values.
/// 2. Split the rows into the radius, thickness, and modulus matrices and the movable block.
/// 3. Resolve density, yield strength, and Poisson ratio, in this order: use the fixed values, or call
///    each function once. Under `Raise`, a nonfinite density or yield strength is an error unless the
///    design values of its row already reject the row.
/// 4. Store the geometry deficits of [`tube_section_properties`], with positive infinity for every
///    element whose radius, thickness, modulus, density, or yield strength is not positive and finite.
/// 5. Check the section area and then the second moment of area of every valid section, also in a row
///    that another value rejects.
/// 6. Keep the rows whose geometry deficits are all at or below zero. The other rows keep positive
///    infinity and are not solved.
/// 7. With a Poisson ratio, check the Poisson ratios of every kept row, then compute their local
///    critical stresses, before any solve.
/// 8. Solve the equilibrium of each kept row. With movable coordinates, each row fills its coordinates
///    and prepares its own geometry, as in [`evaluate_movable_node_truss`]; a collapsed node, a
///    mechanism, or a failed equilibrium check rejects only that row. Without movable coordinates, all
///    rows share one prepared geometry, as in [`evaluate_truss_bar_properties_fixed_material`].
/// 9. Compute the measures of each evaluated row with its own bar lengths `L`: the mass
///    `sum(density*A*L)`, the stress ratios, the Euler ratios `max(-N, 0)/(pi^2*E*I/L^2)`, and the local
///    buckling ratios. Every measure must be finite.
/// 10. Score the materials with the estimator, if one is given, under the nonfinite material policy.
///
/// Without movable coordinates, with fixed density and yield strength, and without a Poisson ratio,
/// the result equals that of [`evaluate_truss_bar_properties_fixed_material_with_options`]: values,
/// rejections, reasons, responses, and errors.
///
/// Local buckling: a thin cylindrical shell under axial compression can buckle locally, as short
/// wrinkles of the wall, before the whole bar bends (Euler buckling). Linear shell theory gives the
/// classical critical stress of a perfect thin cylinder, `E*t/(R*sqrt(3*(1-nu*nu)))`, with the
/// mid-surface radius `R` and the Poisson ratio `nu`. The local buckling ratio is
/// `max(-sigma, 0)/sigma_local` with `sigma_local = E/sqrt(3*(1-nu*nu))*(t/r)`. Here `sigma = N/A` is
/// the tension-positive stress, so tension gives zero demand. The formula uses the outer radius `r`
/// instead of `R = r - t/2`. This lowers the critical stress by the factor `(r - t/2)/r`, so the ratio
/// is slightly conservative. Real tubes buckle at a fraction of the classical stress because of
/// imperfections (knock-down factors, often 0.2 to 0.6). The ratio does not include such a factor, so
/// for imperfect tubes it is optimistic. The formula assumes a thin wall (`t` much smaller than `r`);
/// for a thick wall or a solid bar it is an extrapolation, and either computed ratio can govern.
/// `1 - nu*nu` must be positive, so the Poisson ratio must lie in (-1, 1); isotropic materials have
/// values in (-1, 0.5]. The critical stress has the units of the modulus.
///
/// Material values: an undefined material value, such as a modulus outside the table of a material
/// relation, gives no physical tube, like a nonpositive design value. Its row is therefore rejected,
/// so a design space with such a bound cannot abort its batch. The default policy still raises when
/// the design values of the row are valid, because a nonfinite value there more often means a broken
/// relation. A fixed material value is a model parameter, not a design value, so an invalid fixed
/// value is an error for the whole call. A material function must be elementwise
/// ([`ModulusFunction`]).
///
/// Supported domain: ordinary engineering magnitudes in double precision, as for the other tube evaluators.
///
/// # Errors
///
/// - [`TrussError::InvalidInput`] for an invalid design width, a NaN or infinite design value, a
///   fixed material value outside its domain, or a function result of another shape. Under `Raise`,
///   also for a nonfinite density or yield-strength function value in a row that its design values do
///   not reject (positive finite radius, thickness, and modulus, and no wall thicker than its radius).
///   Also for a Poisson ratio of a kept row (step 6) that is not finite with magnitude below one,
///   under both policies, and for the invalid estimator results of [`evaluate_truss_bar_properties`].
/// - [`TrussError::Numerical`] for a section area, second moment of area, local buckling critical
///   stress, or Euler buckling load outside the positive floating-point range, or for a row solve or
///   a performance value of an evaluated design outside the finite range.
/// - [`TrussError::DesignRejected`], without movable coordinates, when the shared geometry has an
///   unresolved bar length or its supports leave a mechanism. With movable coordinates, such a
///   geometry rejects only its own row.
/// - Any error of a material function or of the estimator.
///
/// # Examples
///
/// ```
/// use designopt_truss::{
///     MaterialProperty, NonfiniteMaterialPolicy, TrussAnalysisResult, TrussApplicationDefinition,
///     TrussEvaluationOptions, TubeMaterial, evaluate_truss_bar_properties_movable_nodes_with_options,
///     two_bar_definition,
/// };
/// use ndarray::{Array2, ArrayView2, array};
///
/// // Linear interpolation of a property table over the modulus; NaN outside the table.
/// fn relation(values: [f64; 4]) -> impl for<'m> FnMut(ArrayView2<'m, f64>) -> TrussAnalysisResult<Array2<f64>> {
///     let moduli = [45e9, 70e9, 116e9, 200e9];
///     move |modulus| {
///         Ok(modulus.mapv(|e| {
///             (0..3)
///                 .find(|&k| moduli[k] <= e && e <= moduli[k + 1])
///                 .map_or(f64::NAN, |k| {
///                     values[k] + (e - moduli[k]) * (values[k + 1] - values[k]) / (moduli[k + 1] - moduli[k])
///                 })
///         }))
///     }
/// }
/// // The two-bar truss with its free node movable.
/// let base = two_bar_definition(-60_000.0)?;
/// let definition = TrussApplicationDefinition::new(
///     array![[0.0, 0.0], [0.0, 1.0], [f64::NAN, f64::NAN]],
///     base.prescribed_displacements().clone(),
///     base.node_forces().clone(),
///     base.connectivity().clone(),
/// )?;
/// let (mut density, mut yield_strength, mut poisson_ratio) = (
///     relation([1740.0, 2700.0, 4500.0, 7850.0]),
///     relation([200e6, 110e6, 1200e6, 250e6]),
///     relation([0.35, 0.33, 0.32, 0.30]),
/// );
/// let mut material = TubeMaterial {
///     density: MaterialProperty::OfModulus(&mut density),
///     yield_strength: MaterialProperty::OfModulus(&mut yield_strength),
///     poisson_ratio: Some(MaterialProperty::OfModulus(&mut poisson_ratio)),
/// };
/// let designs = array![
///     [0.03, 0.003, 116e9, 0.03, 0.003, 116e9, 1.0, 0.5],
///     [0.03, 0.003, 30e9, 0.03, 0.003, 116e9, 1.0, 0.5], // 30e9 lies outside the table.
/// ];
/// let options = TrussEvaluationOptions {
///     nonfinite_material_policy: NonfiniteMaterialPolicy::Reject,
///     ..Default::default()
/// };
/// let result = evaluate_truss_bar_properties_movable_nodes_with_options(
///     designs.view(), &definition, &mut material, None, &options,
/// )?;
/// assert_eq!(result.performance_names[7], "local_buckling_ratio[1]");
/// assert!((result.performance[[0, 1]] - 5.4056).abs() < 1e-4); // Mass in kg.
/// assert_eq!(result.physical_feasibility.row(1).to_vec(), [f64::INFINITY, -0.027, f64::INFINITY]);
/// # Ok::<(), designopt_truss::TrussError>(())
/// ```
pub fn evaluate_truss_bar_properties_movable_nodes_with_options(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    material: &mut TubeMaterial<'_>,
    material_feasibility_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let started = Instant::now();
    // Step 1: designs and fixed material values. Fixed values are model parameters, so they are
    // checked before any function call, also for an empty batch.
    let elements = definition.connectivity.nrows();
    let movable = definition.movable_coordinates();
    validate_designs(designs, 3 * elements + movable.len())?;
    let samples = designs.nrows();
    let density = MaterialSource::new(&mut material.density, samples, elements, "density")?;
    let yield_strength = MaterialSource::new(
        &mut material.yield_strength,
        samples,
        elements,
        "yield_strength",
    )?;
    let poisson_ratio = material
        .poisson_ratio
        .as_mut()
        .map(|property| MaterialSource::poisson_ratio(property, samples, elements))
        .transpose()?;
    // Step 2: radius, thickness, and modulus matrices, and the movable coordinates.
    let column = |offset| {
        Array2::from_shape_fn((samples, elements), |(sample, element)| {
            designs[[sample, 3 * element + offset]]
        })
    };
    let (radius, thickness, modulus) = (column(0), column(1), column(2));
    let coordinates = designs.slice_axis(Axis(1), Slice::from(3 * elements..));
    // Step 3: material values. A row whose design values alone reject it (a radius, thickness, or
    // modulus that is not positive and finite, or a wall thicker than its radius) never needs its
    // material values. Under `Raise`, every other row must get finite function values.
    let rejected_by_design: Vec<bool> = (0..samples)
        .map(|sample| {
            (0..elements).any(|element| {
                let (radius, thickness) = (radius[[sample, element]], thickness[[sample, element]]);
                !(is_positive_finite(radius)
                    && is_positive_finite(thickness)
                    && is_positive_finite(modulus[[sample, element]])
                    && thickness <= radius)
            })
        })
        .collect();
    let finite_rows: Option<Vec<bool>> =
        (options.nonfinite_material_policy == NonfiniteMaterialPolicy::Raise).then(|| {
            rejected_by_design
                .iter()
                .map(|rejected| !rejected)
                .collect()
        });
    let density = density.resolve(modulus.view(), "density", finite_rows.as_deref())?;
    let yield_strength =
        yield_strength.resolve(modulus.view(), "yield_strength", finite_rows.as_deref())?;
    // Step 7 checks the Poisson ratios of the evaluated rows, whatever the policy.
    let poisson_ratio = poisson_ratio
        .map(|source| source.resolve(modulus.view(), "poisson_ratio", None))
        .transpose()?;
    let material_function_rejected = (0..samples)
        .map(|sample| {
            !rejected_by_design[sample]
                && (0..elements).any(|element| {
                    !is_positive_finite(density[[sample, element]])
                        || !is_positive_finite(yield_strength[[sample, element]])
                })
        })
        .collect();
    let properties = TubeProperties {
        radius,
        thickness,
        modulus,
        density,
        yield_strength,
        poisson_ratio,
        material_function_rejected,
    };
    // Steps 4 to 10. Rows without movable coordinates share one geometry, so the fixed-geometry tube
    // evaluation applies unchanged.
    let mut result = if movable.is_empty() {
        evaluate_tubes(
            definition,
            properties,
            material_feasibility_estimator,
            options,
        )?
    } else {
        evaluate_tubes_with_movable_nodes(
            definition,
            properties,
            &movable,
            coordinates,
            material_feasibility_estimator,
            options,
        )?
    };
    if let Some(diagnostics) = &mut result.diagnostics {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    }
    Ok(result)
}

/// A material property after step 1 of the combined evaluator: checked fixed values or a function to call.
enum MaterialSource<'p> {
    /// Checked fixed values of shape `(samples, elements)`.
    Fixed(Array2<f64>),
    /// A material function of Young's modulus, not yet called.
    Function(&'p mut dyn ModulusFunction),
}

impl<'p> MaterialSource<'p> {
    /// Check and expand a fixed density or yield strength (positive and finite), or keep its function.
    /// Errors: the input errors of `SampleElementValues::expand`, named by `name`.
    fn new(
        property: &'p mut MaterialProperty<'_>,
        samples: usize,
        elements: usize,
        name: &str,
    ) -> TrussAnalysisResult<Self> {
        match property {
            MaterialProperty::Values(values) => {
                values.expand(samples, elements, name).map(Self::Fixed)
            }
            MaterialProperty::OfModulus(function) => Ok(Self::Function(&mut **function)),
        }
    }

    /// Check and expand a fixed Poisson ratio (finite with magnitude below one), or keep its function.
    /// Errors: the input errors of `SampleElementValues::expand_poisson_ratio`.
    fn poisson_ratio(
        property: &'p mut MaterialProperty<'_>,
        samples: usize,
        elements: usize,
    ) -> TrussAnalysisResult<Self> {
        match property {
            MaterialProperty::Values(values) => values
                .expand_poisson_ratio(samples, elements)
                .map(Self::Fixed),
            MaterialProperty::OfModulus(function) => Ok(Self::Function(&mut **function)),
        }
    }

    /// Return the fixed values, or the values of one function call (see `modulus_function_values`).
    fn resolve(
        self,
        modulus: ArrayView2<'_, f64>,
        name: &str,
        finite_rows: Option<&[bool]>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        match self {
            Self::Fixed(values) => Ok(values),
            Self::Function(function) => {
                modulus_function_values(function, modulus, name, finite_rows)
            }
        }
    }
}

/// Call a material function of Young's modulus once and check its values.
///
/// Inputs: the function, the `(samples, elements)` modulus matrix of every row, the property name of
/// the error messages, and the rows whose values must be finite (`None` checks no row).
/// Output: real property values of the modulus shape. They can be nonfinite or nonpositive outside
/// `finite_rows`. An empty batch gives an empty matrix without a call.
/// Errors: the function error; `TrussError::InvalidInput` for a result of another shape, or for a
/// nonfinite value in a row of `finite_rows`.
fn modulus_function_values(
    function: &mut dyn ModulusFunction,
    modulus: ArrayView2<'_, f64>,
    name: &str,
    finite_rows: Option<&[bool]>,
) -> TrussAnalysisResult<Array2<f64>> {
    if modulus.nrows() == 0 {
        return Ok(Array2::zeros(modulus.dim()));
    }
    let values = function.evaluate(modulus)?;
    if values.dim() != modulus.dim() {
        return Err(TrussError::InvalidInput(format!(
            "{name} function must return one value per sample and element"
        )));
    }
    if let Some(rows) = finite_rows
        && values
            .outer_iter()
            .zip(rows)
            .any(|(row, &checked)| checked && row.iter().any(|value| !value.is_finite()))
    {
        return Err(TrussError::InvalidInput(format!(
            "{name} function must return finite values"
        )));
    }
    Ok(values)
}

/// Evaluate trusses whose design rows choose the movable node coordinates.
///
/// `designs` has one finite column per NaN coordinate of the definition; each row fills the
/// coordinates with the rule of [`movable_node_positions`]. The properties are positive and finite,
/// scalar or one per element. The default [`TrussEvaluationOptions`] apply.
///
/// Output: `performance` holds the load-direction displacement, the mass `sum(density*A*L)` with a
/// density, `|stress|` per element, and the Euler ratio `max(-N, 0)/(pi^2*E*I/L^2)` per element with
/// second moments of area; `performance_names` are those of [`truss_performance_names`]`(definition,
/// false)` without the absent columns. The Euler load
/// assumes straight elastic bars with pinned ends; it does not model post-buckling behavior.
/// `physical_feasibility` has only the structural-rejection column ([`TrussMappingResult`]). A
/// collapsed node, a mechanism, or a failed equilibrium check rejects only its row.
///
/// # Errors
///
/// - [`TrussError::InvalidInput`] for another design width, a nonfinite design value, or a property
///   that is not positive and finite or has the wrong length.
/// - [`TrussError::Numerical`] for a row solve, an Euler load, or a performance value outside the
///   finite range.
pub fn evaluate_movable_node_truss(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    properties: &MovableNodeProperties,
) -> TrussAnalysisResult<TrussMappingResult> {
    evaluate_movable_node_truss_with_options(
        designs,
        definition,
        properties,
        &TrussEvaluationOptions::default(),
    )
}

/// Evaluate movable-node designs with [`TrussEvaluationOptions`].
///
/// The inputs, outputs, and errors are those of [`evaluate_movable_node_truss`].
pub fn evaluate_movable_node_truss_with_options(
    designs: ArrayView2<'_, f64>,
    definition: &TrussApplicationDefinition,
    properties: &MovableNodeProperties,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let started = Instant::now();
    let movable = definition.movable_coordinates();
    validate_designs(designs, movable.len())?;
    let elements = definition.connectivity.nrows();
    let areas = properties
        .cross_section_areas
        .expand(elements, "cross_section_areas")?;
    let moduli = properties.young_moduli.expand(elements, "young_moduli")?;
    let density = properties
        .density
        .as_ref()
        .map(|values| values.expand(elements, "density"))
        .transpose()?;
    let moments = properties
        .moments_of_inertia
        .as_ref()
        .map(|values| values.expand(elements, "moments_of_inertia"))
        .transpose()?;
    // Materials are fixed across this batch. Each accepted geometry supplies only its lengths.
    let euler_numerator = moments.as_ref().map(|moments| {
        Array1::from_shape_fn(elements, |element| {
            PI * PI * moduli[element] * moments[element]
        })
    });
    let all_names = truss_performance_names(definition, false);
    let names: Vec<String> = all_names
        .into_iter()
        .enumerate()
        .filter_map(|(index, name)| {
            ((index != 1 || density.is_some()) && (index < 2 + elements || moments.is_some()))
                .then_some(name)
        })
        .collect();
    let mut result = empty_mapping(designs.nrows(), names, 1, options.keep_diagnostics);
    // Supports, loads, and properties are shared. Each row supplies only its node coordinates.
    let supports = definition.support_loads();
    let analysis_options = TrussAnalysisOptions {
        keep_diagnostics: options.keep_diagnostics,
        condition_method: options.condition_method,
    };
    let performance_names = &result.performance_names;
    // Solve one design row: its geometry, rigidity check, sparse solve, and measures.
    let movable_row =
        |_: usize, design: &ArrayView1<'_, f64>| -> TrussAnalysisResult<RowResponse> {
            // Finite design values replace every NaN placeholder, so the coordinates are finite.
            let positions = definition.filled_node_positions(&movable, design.view());
            let response = (|| {
                let geometry = TrussGeometry::new(
                    positions,
                    definition.connectivity.clone(),
                    Some(supports.fixed().clone()),
                )?;
                let analysis_started = Instant::now();
                let response = solve_prepared(
                    &geometry,
                    &supports,
                    areas.view(),
                    moduli.view(),
                    true,
                    analysis_started,
                    &analysis_options,
                )?;
                let mut measures = vec![load_direction_displacement(
                    &response.displacements,
                    &definition.node_forces,
                )?];
                if let Some(density) = &density {
                    measures.push(
                        (0..elements)
                            .map(|element| {
                                density[element] * geometry.lengths()[element] * areas[element]
                            })
                            .sum(),
                    );
                }
                measures.extend(response.stress.iter().map(|value| value.abs()));
                if let Some(numerator) = &euler_numerator {
                    for element in 0..elements {
                        let length = geometry.lengths()[element];
                        let euler_load = numerator[element] / (length * length);
                        require_positive_response(euler_load, "Euler buckling load")?;
                        measures.push((-response.axial_force[element]).max(0.0) / euler_load);
                    }
                }
                require_finite_measures(&measures, performance_names)?;
                Ok((response, measures))
            })();
            RowResponse::from_solve(response, options.keep_diagnostics)
        };
    // Each row builds its own geometry and reads only shared read-only data, so the rows are
    // independent. The outputs return in row order, with the first error in row order.
    let design_rows: Vec<ArrayView1<'_, f64>> = designs.rows().into_iter().collect();
    let workers = row_workers(options, design_rows.len(), elements);
    let responses = try_map_ordered(workers, &design_rows, movable_row)?;
    for (sample, response) in responses.into_iter().enumerate() {
        store_row_response(&mut result, sample, response);
    }
    if let Some(diagnostics) = &mut result.diagnostics {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    }
    Ok(result)
}

/// Validated sample-by-element tube properties used by the shared tube evaluation loops.
struct TubeProperties {
    /// Outer radius of every element; finite design values.
    radius: Array2<f64>,
    /// Wall thickness of every element; finite design values.
    thickness: Array2<f64>,
    /// Young's modulus of every element; finite design values.
    modulus: Array2<f64>,
    /// Density of every element: design values, fixed values, or values of a material function.
    /// Only a material function can give a nonfinite value here.
    density: Array2<f64>,
    /// Yield strength of every element, with the sources and domain of `density`.
    yield_strength: Array2<f64>,
    /// Poisson ratio of every element, or `None` without the local buckling columns.
    /// Values in rows that the tube checks reject are not used and not checked.
    poisson_ratio: Option<Array2<f64>>,
    /// Rows that a material-function value rejects although their design values alone are valid.
    /// These rows get their own rejection reason. All false without material functions.
    material_function_rejected: Vec<bool>,
}

impl TubeProperties {
    /// Store the five tube properties of evaluators without material functions or Poisson ratios.
    fn new(
        radius: Array2<f64>,
        thickness: Array2<f64>,
        modulus: Array2<f64>,
        density: Array2<f64>,
        yield_strength: Array2<f64>,
    ) -> Self {
        let samples = radius.nrows();
        Self {
            radius,
            thickness,
            modulus,
            density,
            yield_strength,
            poisson_ratio: None,
            material_function_rejected: vec![false; samples],
        }
    }

    /// Return the performance names: the tube layout, with local buckling names when a Poisson ratio is given.
    fn performance_names(&self, definition: &TrussApplicationDefinition) -> Vec<String> {
        if self.poisson_ratio.is_some() {
            truss_performance_names_with_local_buckling(definition, true)
        } else {
            truss_performance_names(definition, true)
        }
    }

    /// Return the rejection reason of a row that the tube checks reject before any solve.
    fn rejection_reason(&self, sample: usize) -> String {
        if self.material_function_rejected[sample] {
            "a material function value is not positive and finite".into()
        } else {
            "a tube property is nonpositive or its wall exceeds its outer radius".into()
        }
    }
}

/// Section values, kept rows, and local critical stresses of a tube batch.
struct TubeSections {
    /// Area and second moment of area of every element; NaN for an invalid section.
    sections: TubeSectionProperties<Ix2>,
    /// Rows whose geometry deficits are all at or below zero. Only these rows are solved.
    kept: Vec<bool>,
    /// Local buckling critical stress of every element of the kept rows (NaN in the other rows),
    /// or `None` without a Poisson ratio.
    critical_stress: Option<Array2<f64>>,
}

/// Store the geometry deficits of a tube batch and return its sections, kept rows, and critical stresses.
///
/// Inputs: the tube properties and the physical feasibility matrix of the batch, whose first
/// `elements` columns receive the geometry deficits. The deficit is `thickness - radius`, or positive
/// infinity for an element whose radius, thickness, modulus, density, or yield strength is not
/// positive and finite (an invalid primitive value). A row is kept when every deficit is at or below
/// zero. With a Poisson ratio, the function then checks the Poisson ratios of every kept row and
/// computes their local critical stresses, all before any solve.
///
/// Errors: `TrussError::Numerical` when the area or second moment of area of a valid section is not
/// positive and finite, also in a row that another value rejects; a sibling failure cannot hide an
/// unrepresentable section that would otherwise report false buckling safety. The errors of
/// `local_buckling_critical_stress` for the kept rows.
fn tube_sections(
    properties: &TubeProperties,
    physical_feasibility: &mut Array2<f64>,
) -> TrussAnalysisResult<TubeSections> {
    let (samples, elements) = properties.radius.dim();
    let sections = tube_section_properties(properties.radius.view(), properties.thickness.view())?;
    let mut kept = vec![true; samples];
    for (sample, kept) in kept.iter_mut().enumerate() {
        for element in 0..elements {
            // A modulus, density, or yield strength that is not positive and finite is an invalid
            // primitive value too. The section deficit already covers the radius and thickness.
            // Design rows and fixed values are finite, so for them this test gives the same
            // rejections as the test `value <= 0.0`. Only a material function can give NaN or
            // infinity here.
            let invalid_material = !is_positive_finite(properties.modulus[[sample, element]])
                || !is_positive_finite(properties.density[[sample, element]])
                || !is_positive_finite(properties.yield_strength[[sample, element]]);
            let deficit = if invalid_material {
                f64::INFINITY
            } else {
                sections.geometry_deficit[[sample, element]]
            };
            physical_feasibility[[sample, element]] = deficit;
            *kept &= deficit <= 0.0;
        }
    }
    let critical_stress = properties
        .poisson_ratio
        .as_ref()
        .map(|poisson_ratio| local_buckling_critical_stress(properties, poisson_ratio, &kept))
        .transpose()?;
    Ok(TubeSections {
        sections,
        kept,
        critical_stress,
    })
}

/// Check the Poisson ratios of the kept rows and return their local (thin-shell) buckling critical stress.
///
/// Inputs: the tube properties, the Poisson ratio of every element, and the kept rows. Their radius,
/// thickness, and modulus are positive and finite. Output: `E/sqrt(3*(1-nu*nu))*(t/r)` for every
/// element of a kept row, in the units of the modulus, and NaN in the other rows.
///
/// Errors: `TrussError::InvalidInput` when a Poisson ratio of a kept row is not finite with magnitude
/// below one, whatever the nonfinite material policy. Every Poisson ratio is checked before any
/// critical stress. `TrussError::Numerical` when a critical stress is not positive and finite (an
/// overflow or underflow). Values in rows that are not kept are not checked.
///
/// Theory: `1 - nu*nu` must be positive for the square root, so the Poisson ratio must lie in the
/// open interval (-1, 1). `evaluate_truss_bar_properties_movable_nodes_with_options` explains the
/// formula and its limits.
fn local_buckling_critical_stress(
    properties: &TubeProperties,
    poisson_ratio: &Array2<f64>,
    kept: &[bool],
) -> TrussAnalysisResult<Array2<f64>> {
    let kept_rows = || {
        kept.iter()
            .enumerate()
            .filter_map(|(sample, kept)| kept.then_some(sample))
    };
    for sample in kept_rows() {
        if poisson_ratio
            .row(sample)
            .iter()
            .any(|value| !(value.is_finite() && value.abs() < 1.0))
        {
            return Err(TrussError::InvalidInput(POISSON_RATIO_MESSAGE.into()));
        }
    }
    let mut critical_stress = Array2::from_elem(poisson_ratio.dim(), f64::NAN);
    for sample in kept_rows() {
        for element in 0..poisson_ratio.ncols() {
            let nu = poisson_ratio[[sample, element]];
            let critical = properties.modulus[[sample, element]] / (3.0 * (1.0 - nu * nu)).sqrt()
                * (properties.thickness[[sample, element]] / properties.radius[[sample, element]]);
            require_positive_response(critical, "local buckling critical stress")?;
            critical_stress[[sample, element]] = critical;
        }
    }
    Ok(critical_stress)
}

/// Prepare fixed geometry once, then rebuild each tube design's section properties and sparse stiffness.
/// Area and inertia come from `tube_section_properties`. Euler load is `pi^2*E*I/L^2`.
/// The geometry, its stiffness pattern, and the support and load record are shared by all rows.
/// Each row supplies only its areas and moduli to the sparse solve.
/// With a Poisson ratio, the measures end with the local buckling ratios `max(-stress, 0)/critical`.
/// Return independent accepted/rejected rows; callback and numerical failures abort the call.
/// `options.workers` splits the row solves over threads. The material estimator runs afterwards on the calling thread.
fn evaluate_tubes(
    definition: &TrussApplicationDefinition,
    properties: TubeProperties,
    mut material_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let started = Instant::now();
    let (samples, elements) = properties.radius.dim();
    if !definition.movable_coordinates().is_empty() {
        return Err(TrussError::InvalidInput(
            "fixed-coordinate bar-property evaluation requires every node coordinate to be finite; \
             a definition with NaN movable coordinates needs evaluate_truss_bar_properties_movable_nodes"
                .into(),
        ));
    }
    let unit = Array1::ones(elements);
    let unit_model = definition.model(unit.clone(), unit)?;
    let geometry = prepare_truss_geometry(&unit_model)?;
    let supports = definition.support_loads();
    let analysis_options = TrussAnalysisOptions {
        keep_diagnostics: options.keep_diagnostics,
        condition_method: options.condition_method,
    };
    let material_columns = if material_estimator.is_some() {
        elements
    } else {
        0
    };
    let mut result = empty_mapping(
        samples,
        properties.performance_names(definition),
        elements + material_columns + 1,
        options.keep_diagnostics,
    );
    let TubeSections {
        sections,
        kept,
        critical_stress,
    } = tube_sections(&properties, &mut result.physical_feasibility)?;
    let performance_names = &result.performance_names;
    // Solve one design row: its Euler loads, mass, sparse solve, and measures.
    let tube_row = |sample: usize, kept: &bool| -> TrussAnalysisResult<RowResponse> {
        if !*kept {
            return Ok(RowResponse::Rejected(properties.rejection_reason(sample)));
        }
        let area = sections.area.row(sample);
        let mut euler_load = Array1::zeros(elements);
        let mut mass = 0.0;
        for element in 0..elements {
            let inertia = sections.moment_of_inertia[[sample, element]];
            let length = geometry.lengths()[element];
            euler_load[element] =
                PI * PI * properties.modulus[[sample, element]] * inertia / (length * length);
            require_positive_response(euler_load[element], "Euler buckling load")?;
            mass += properties.density[[sample, element]] * area[element] * length;
        }
        // A kept row has positive finite areas and moduli, the domain that `TrussModel` checks.
        let response = solve_prepared(
            &geometry,
            &supports,
            area,
            properties.modulus.row(sample),
            true,
            Instant::now(),
            &analysis_options,
        );
        let response = response.and_then(|response| {
            let mut measures = vec![
                load_direction_displacement(&response.displacements, &definition.node_forces)?,
                mass,
            ];
            measures.extend((0..elements).map(|element| {
                response.stress[element].abs() / properties.yield_strength[[sample, element]]
            }));
            measures
                .extend((0..elements).map(|element| {
                    (-response.axial_force[element]).max(0.0) / euler_load[element]
                }));
            if let Some(critical_stress) = &critical_stress {
                measures.extend((0..elements).map(|element| {
                    (-response.stress[element]).max(0.0) / critical_stress[[sample, element]]
                }));
            }
            require_finite_measures(&measures, performance_names)?;
            Ok((response, measures))
        });
        RowResponse::from_solve(response, options.keep_diagnostics)
    };
    // Each row reads only shared read-only data (geometry, supports, section properties), so the
    // rows are independent. The outputs return in row order, with the first error in row order.
    let workers = row_workers(options, samples, elements);
    let responses = try_map_ordered(workers, &kept, tube_row)?;
    for (sample, response) in responses.into_iter().enumerate() {
        store_row_response(&mut result, sample, response);
    }
    // Material conditions apply even to rejected tube walls or equilibrium responses.
    // One batch call receives every row. An empty batch makes no call.
    if let Some(estimator) = &mut material_estimator
        && samples > 0
    {
        let deficits = material_scores(
            &mut **estimator,
            properties.modulus.view(),
            properties.density.view(),
            options.nonfinite_material_policy,
        )?;
        result
            .physical_feasibility
            .slice_axis_mut(Axis(1), Slice::from(elements..2 * elements))
            .assign(&deficits);
    }
    if let Some(diagnostics) = &mut result.diagnostics {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    }
    Ok(result)
}

/// Evaluate tube designs whose rows also choose the movable node coordinates.
///
/// Inputs: the base definition with NaN at the movable coordinates, the tube properties, the
/// `(node, coordinate)` index of each movable coordinate in fill order, the finite coordinate block
/// `(samples, movable coordinates)`, the optional material estimator, and the options.
/// Output: the record of `evaluate_truss_bar_properties_movable_nodes`.
///
/// The steps follow `evaluate_tubes`, except that each kept row prepares its own geometry, as in
/// `evaluate_movable_node_truss`. The supports and loads are shared; the definition validated them
/// at construction. A `TrussError::DesignRejected` of a row (a collapsed node, a mechanism, or a
/// failed equilibrium or rank test) rejects only that row. The Euler load depends on the bar lengths
/// of each row, so its range check follows the solve of that row. An empty batch calls no estimator.
fn evaluate_tubes_with_movable_nodes(
    definition: &TrussApplicationDefinition,
    properties: TubeProperties,
    movable: &[(usize, usize)],
    coordinates: ArrayView2<'_, f64>,
    mut material_estimator: Option<&mut dyn MaterialFeasibilityEstimator>,
    options: &TrussEvaluationOptions,
) -> TrussAnalysisResult<TrussMappingResult> {
    let started = Instant::now();
    let (samples, elements) = properties.radius.dim();
    let supports = definition.support_loads();
    let analysis_options = TrussAnalysisOptions {
        keep_diagnostics: options.keep_diagnostics,
        condition_method: options.condition_method,
    };
    let material_columns = if material_estimator.is_some() {
        elements
    } else {
        0
    };
    let mut result = empty_mapping(
        samples,
        properties.performance_names(definition),
        elements + material_columns + 1,
        options.keep_diagnostics,
    );
    let TubeSections {
        sections,
        kept,
        critical_stress,
    } = tube_sections(&properties, &mut result.physical_feasibility)?;
    let performance_names = &result.performance_names;
    // Solve one design row: its geometry, rigidity check, sparse solve, Euler loads, and measures.
    let movable_row = |sample: usize, kept: &bool| -> TrussAnalysisResult<RowResponse> {
        if !*kept {
            return Ok(RowResponse::Rejected(properties.rejection_reason(sample)));
        }
        // Finite design values replace every NaN placeholder, so the coordinates are finite.
        let positions = definition.filled_node_positions(movable, coordinates.row(sample));
        let response = (|| {
            let geometry = TrussGeometry::new(
                positions,
                definition.connectivity.clone(),
                Some(supports.fixed().clone()),
            )?;
            let area = sections.area.row(sample);
            // A kept row has positive finite areas and moduli, the domain that `TrussModel` checks.
            let analysis_started = Instant::now();
            let response = solve_prepared(
                &geometry,
                &supports,
                area,
                properties.modulus.row(sample),
                true,
                analysis_started,
                &analysis_options,
            )?;
            let mut euler_load = Array1::zeros(elements);
            let mut mass = 0.0;
            for element in 0..elements {
                let inertia = sections.moment_of_inertia[[sample, element]];
                let length = geometry.lengths()[element];
                euler_load[element] =
                    PI * PI * properties.modulus[[sample, element]] * inertia / (length * length);
                require_positive_response(euler_load[element], "Euler buckling load")?;
                mass += properties.density[[sample, element]] * area[element] * length;
            }
            let mut measures = vec![
                load_direction_displacement(&response.displacements, &definition.node_forces)?,
                mass,
            ];
            measures.extend((0..elements).map(|element| {
                response.stress[element].abs() / properties.yield_strength[[sample, element]]
            }));
            measures
                .extend((0..elements).map(|element| {
                    (-response.axial_force[element]).max(0.0) / euler_load[element]
                }));
            if let Some(critical_stress) = &critical_stress {
                measures.extend((0..elements).map(|element| {
                    (-response.stress[element]).max(0.0) / critical_stress[[sample, element]]
                }));
            }
            require_finite_measures(&measures, performance_names)?;
            Ok((response, measures))
        })();
        RowResponse::from_solve(response, options.keep_diagnostics)
    };
    // Each row builds its own geometry and reads only shared read-only data, so the rows are
    // independent. The outputs return in row order, with the first error in row order.
    let workers = row_workers(options, samples, elements);
    let responses = try_map_ordered(workers, &kept, movable_row)?;
    for (sample, response) in responses.into_iter().enumerate() {
        store_row_response(&mut result, sample, response);
    }
    // Material conditions apply even to rejected rows. One batch call receives every row.
    // An empty batch makes no call.
    if let Some(estimator) = &mut material_estimator
        && samples > 0
    {
        let deficits = material_scores(
            &mut **estimator,
            properties.modulus.view(),
            properties.density.view(),
            options.nonfinite_material_policy,
        )?;
        result
            .physical_feasibility
            .slice_axis_mut(Axis(1), Slice::from(elements..2 * elements))
            .assign(&deficits);
    }
    if let Some(diagnostics) = &mut result.diagnostics {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    }
    Ok(result)
}

/// Call the material estimator once for a nonempty batch and apply the nonfinite material policy.
///
/// Inputs: the estimator, the sample-by-element modulus and density matrices, and the policy.
/// Output: one deficit per sample and element; a value at or below zero satisfies the material
/// condition. Under `Raise` every deficit is finite. Under `Reject` NaN becomes positive infinity
/// (violated), both infinities stay, and no deficit is NaN.
/// Errors: an estimator error; `TrussError::InvalidInput` for a result of another shape, and under
/// `Raise` also for a nonfinite deficit.
/// The scores depend only on the materials, so the caller never uses them to gate a structural solve.
fn material_scores(
    estimator: &mut dyn MaterialFeasibilityEstimator,
    modulus: ArrayView2<'_, f64>,
    density: ArrayView2<'_, f64>,
    policy: NonfiniteMaterialPolicy,
) -> TrussAnalysisResult<Array2<f64>> {
    let deficits = estimator.estimate_batch(modulus, density)?;
    let shaped = deficits.dim() == modulus.dim();
    match policy {
        NonfiniteMaterialPolicy::Raise => {
            if !shaped || deficits.iter().any(|value| !value.is_finite()) {
                return Err(TrussError::InvalidInput(
                    "material estimator batch must return one finite deficit per sample and element"
                        .into(),
                ));
            }
            Ok(deficits)
        }
        NonfiniteMaterialPolicy::Reject => {
            if !shaped {
                return Err(TrussError::InvalidInput(
                    "material estimator batch must return one deficit per sample and element"
                        .into(),
                ));
            }
            // An undefined material condition counts as violated.
            Ok(deficits.mapv_into(|value| if value.is_nan() { f64::INFINITY } else { value }))
        }
    }
}

/// Create sample-major rejection-initialized measures and optional empty diagnostic slots.
fn empty_mapping(
    samples: usize,
    names: Vec<String>,
    physical_columns: usize,
    keep_diagnostics: bool,
) -> TrussMappingResult {
    TrussMappingResult {
        performance: Array2::from_elem((samples, names.len()), f64::INFINITY),
        physical_feasibility: Array2::from_elem((samples, physical_columns), f64::INFINITY),
        performance_names: names,
        diagnostics: keep_diagnostics.then(|| TrussEvaluationDiagnostics {
            elapsed_seconds: 0.0,
            responses: vec![None; samples],
            rejection_reasons: vec![None; samples],
        }),
    }
}

/// Store the finite measures of an accepted row or the explanation of a rejected row.
///
/// Inputs: the batch result, the row index, and the row response. An accepted row gets its
/// measures and a satisfied structural-rejection deficit. A rejected row keeps its positive-infinity
/// entries. Responses and explanations are stored only when the batch keeps diagnostics.
fn store_row_response(result: &mut TrussMappingResult, sample: usize, response: RowResponse) {
    match response {
        RowResponse::Accepted { measures, response } => {
            for (column, value) in measures.into_iter().enumerate() {
                result.performance[[sample, column]] = value;
            }
            let last = result.physical_feasibility.ncols() - 1;
            result.physical_feasibility[[sample, last]] = f64::NEG_INFINITY;
            if let Some(diagnostics) = &mut result.diagnostics {
                diagnostics.responses[sample] = response.map(|response| *response);
            }
        }
        RowResponse::Rejected(reason) => {
            if let Some(diagnostics) = &mut result.diagnostics {
                diagnostics.rejection_reasons[sample] = Some(reason);
            }
        }
    }
}

/// Validate one finite design per row and its expected width. Physical rejection belongs to the model.
fn validate_designs(designs: ArrayView2<'_, f64>, columns: usize) -> TrussAnalysisResult<()> {
    if designs.ncols() != columns || designs.iter().any(|value| !value.is_finite()) {
        return Err(TrussError::InvalidInput(format!(
            "designs require {columns} columns of finite values"
        )));
    }
    Ok(())
}

/// Return work divided by load magnitude, or zero for zero load; require finite matching nodal arrays.
/// Scale forces by their largest component before normalizing. This also handles an unrepresentable full load norm.
fn load_direction_displacement(
    displacements: &Array2<f64>,
    forces: &Array2<f64>,
) -> TrussAnalysisResult<f64> {
    let scale = forces
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let magnitude = forces
        .iter()
        .fold(0.0_f64, |norm, value| norm.hypot(*value / scale));
    if !magnitude.is_finite() {
        return Err(TrussError::Numerical("load magnitude is not finite".into()));
    }
    let displacement: f64 = displacements
        .iter()
        .zip(forces)
        .map(|(displacement, force)| displacement * ((force / scale) / magnitude))
        .sum();
    if !displacement.is_finite() {
        return Err(TrussError::Numerical(
            "load-direction displacement is not finite".into(),
        ));
    }
    Ok(displacement)
}

/// Check finite accepted performance values and name the first failed column.
fn require_finite_measures(values: &[f64], names: &[String]) -> TrussAnalysisResult<()> {
    for (value, name) in values.iter().zip(names) {
        if !value.is_finite() {
            return Err(TrussError::Numerical(format!(
                "truss performance {name} is not finite"
            )));
        }
    }
    Ok(())
}

/// Return whether a value is positive and finite. NaN, infinity, zero, and negative values give false.
fn is_positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Require a positive finite derived mechanical property; report range failure rather than physical rejection.
fn require_positive_response(value: f64, name: &str) -> TrussAnalysisResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(TrussError::Numerical(format!(
            "{name} is outside the positive floating-point range"
        )));
    }
    Ok(())
}
