//! Sparse direct-stiffness analysis and material-independent rigidity checks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::qr::{QrSymbolicParams, factorize_symbolic_qr};
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::linalg::{LltError, SupernodalThreshold};
use faer::sparse::{
    Argsort, CreationError, Pair, SparseColMat, SparseColMatRef, SymbolicSparseColMat, Triplet,
};
use faer::{Mat, Par, Side};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

/// Distinguish malformed input, numerical range failure, and rejected structures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum TrussError {
    /// An input shape or mechanical domain is invalid.
    #[error("invalid truss input: {0}")]
    InvalidInput(String),
    /// Arithmetic or a backend resource failed; this is not a physical rejection.
    #[error("truss numerical failure: {0}")]
    Numerical(String),
    /// Geometry, rigidity, or equilibrium has no accepted mechanical response.
    #[error("truss design rejected: {0}")]
    DesignRejected(String),
}

/// A truss value or a typed failure. Only `DesignRejected` permits batch row rejection.
pub type TrussAnalysisResult<T> = std::result::Result<T, TrussError>;

impl From<TrussError> for designopt_core::DesignOptError {
    /// Convert native failures to the shared error contract without hiding numerical failures.
    fn from(value: TrussError) -> Self {
        match value {
            TrussError::InvalidInput(message) => Self::InvalidInput(message),
            TrussError::Numerical(message) => Self::Numerical(message),
            TrussError::DesignRejected(message) => Self::Evaluation(message),
        }
    }
}

/// A positive finite scalar or one positive finite value per element.
#[derive(Debug, Clone)]
pub enum ElementValues {
    /// Repeat this value for every element. Validate it even for an empty element set.
    Scalar(f64),
    /// Use one value per element in connectivity order.
    PerElement(Array1<f64>),
}

impl From<f64> for ElementValues {
    /// Store a scalar for later validation and broadcasting to the element count.
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}

impl From<Array1<f64>> for ElementValues {
    /// Store an element vector for later shape and positive-domain validation.
    fn from(value: Array1<f64>) -> Self {
        Self::PerElement(value)
    }
}

impl ElementValues {
    /// Expand positive finite values to `count` elements or return a named input error.
    pub(crate) fn expand(&self, count: usize, name: &str) -> TrussAnalysisResult<Array1<f64>> {
        let values = match self {
            Self::Scalar(value) if value.is_finite() && *value > 0.0 => {
                return Ok(Array1::from_elem(count, *value));
            }
            Self::Scalar(_) => {
                return Err(TrussError::InvalidInput(format!(
                    "{name} must be positive and finite"
                )));
            }
            Self::PerElement(values) => values,
        };
        if values.len() != count
            || values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(TrussError::InvalidInput(format!(
                "{name} requires one positive finite value per element"
            )));
        }
        Ok(values.clone())
    }
}

/// Validated geometry, properties, nodal loads, and prescribed displacements.
///
/// Arrays have shape `(nodes, dimension)`. Connectivity has shape `(elements, 2)`.
/// Coordinates and forces are finite. Areas and moduli are positive and finite.
/// A finite displacement prescribes a coordinate, including a nonzero settlement. NaN leaves that coordinate free.
/// An infinite support entry is invalid. The model assumes pin joints, axial elasticity, and small displacements.
#[derive(Debug, Clone)]
pub struct TrussModel {
    node_positions: Array2<f64>,
    connectivity: Array2<usize>,
    cross_section_areas: Array1<f64>,
    young_moduli: Array1<f64>,
    node_forces: Array2<f64>,
    prescribed_displacements: Array2<f64>,
}

impl TrussModel {
    /// Validate a truss in any positive spatial dimension and return its owned data.
    ///
    /// Use zero-based endpoint indices. Self-connected elements are invalid.
    /// Scalar areas and moduli repeat per element. Numeric NaN supports mark free coordinates.
    /// Geometry failures such as coincident endpoints are checked during preparation.
    pub fn new(
        node_positions: Array2<f64>,
        connectivity: Array2<usize>,
        cross_section_areas: impl Into<ElementValues>,
        young_moduli: impl Into<ElementValues>,
        node_forces: Array2<f64>,
        prescribed_displacements: Array2<f64>,
    ) -> TrussAnalysisResult<Self> {
        validate_source(&node_positions, &connectivity, false)?;
        validate_boundary_data(&node_positions, &node_forces, &prescribed_displacements)?;
        let count = connectivity.nrows();
        Ok(Self {
            node_positions,
            connectivity,
            cross_section_areas: cross_section_areas
                .into()
                .expand(count, "cross_section_areas")?,
            young_moduli: young_moduli.into().expand(count, "young_moduli")?,
            node_forces,
            prescribed_displacements,
        })
    }

    /// Return finite Cartesian coordinates with shape `(nodes, dimension)`.
    pub fn node_positions(&self) -> &Array2<f64> {
        &self.node_positions
    }

    /// Return zero-based endpoint pairs with shape `(elements, 2)`.
    pub fn connectivity(&self) -> &Array2<usize> {
        &self.connectivity
    }

    /// Return the positive finite undeformed area of every element.
    pub fn cross_section_areas(&self) -> &Array1<f64> {
        &self.cross_section_areas
    }

    /// Return the positive finite Young's modulus of every element.
    pub fn young_moduli(&self) -> &Array1<f64> {
        &self.young_moduli
    }

    /// Return finite applied nodal forces with the coordinate array's shape.
    pub fn node_forces(&self) -> &Array2<f64> {
        &self.node_forces
    }

    /// Return finite prescribed displacements and NaN free-coordinate markers.
    pub fn prescribed_displacements(&self) -> &Array2<f64> {
        &self.prescribed_displacements
    }

    /// Replace areas, moduli, and forces while retaining geometry and prescribed supports.
    ///
    /// Positive finite properties and finite forces are validated again.
    /// The returned model can reuse the original `TrussGeometry`; stiffness is rebuilt per solve.
    pub fn with_properties_and_loads(
        &self,
        cross_section_areas: impl Into<ElementValues>,
        young_moduli: impl Into<ElementValues>,
        node_forces: Array2<f64>,
    ) -> TrussAnalysisResult<Self> {
        Self::new(
            self.node_positions.clone(),
            self.connectivity.clone(),
            cross_section_areas,
            young_moduli,
            node_forces,
            self.prescribed_displacements.clone(),
        )
    }
}

/// Convert a Boolean support mask to numeric supports with the same shape.
/// `true` prescribes zero displacement. `false` marks a free coordinate with NaN.
pub fn prescribed_displacements_from_mask(mask: ArrayView2<'_, bool>) -> Array2<f64> {
    mask.mapv(|fixed| if fixed { 0.0 } else { f64::NAN })
}

/// Material-independent evidence from column-scaled sparse QR factorization.
///
/// The compatibility matrix maps displacement to first-order bar extension.
/// An accepted matrix has no unresolved free motion with zero extension.
/// QR writes this matrix as an orthogonal factor Q times an upper triangular factor R.
/// Small R diagonals indicate dependent displacement columns.
#[derive(Debug, Clone, Serialize)]
pub struct RigidityEvidence {
    /// Number of free displacement coordinates checked.
    pub free_coordinates: usize,
    /// Smallest absolute QR diagonal after compatibility-column normalization.
    /// No value is needed when every coordinate is prescribed.
    pub minimum_scaled_qr_diagonal: Option<f64>,
    /// Largest `epsilon * max(component bars, component free coordinates)` threshold.
    pub largest_rank_tolerance: f64,
    /// Stored nonzeros in the free-coordinate compatibility matrix.
    pub compatibility_nonzeros: usize,
}

/// Prepared lengths, unit projections, and optional cached support rigidity and stiffness pattern.
///
/// This record owns immutable source geometry. Areas, moduli, and loads remain per-design data.
/// Every analysis rebuilds the numerical stiffness values and their numerical Cholesky factor.
#[derive(Debug, Clone)]
pub struct TrussGeometry {
    node_positions: Array2<f64>,
    connectivity: Array2<usize>,
    lengths: Array1<f64>,
    directions: Array2<f64>,
    element_dofs: Array2<usize>,
    projections: Array2<f64>,
    fixed_dofs: Option<Array1<bool>>,
    rigidity: Option<RigidityEvidence>,
    stiffness_pattern: Option<StiffnessPattern>,
}

/// Material-independent sparsity of the free stiffness for the support mask of one geometry.
///
/// The free stiffness has an entry where two free coordinates share a bar with nonzero projections.
/// This entry pattern depends only on connectivity, zero projections, and supports.
/// Areas and moduli change only the entry values, so all designs of one geometry share the pattern.
/// `argsort` maps the assembly entry order to compressed columns and fixes the summation order of repeats.
/// `cholesky` is the symbolic analysis: fill-reducing ordering, elimination tree, and factor storage.
/// `entries` counts the assembly entries, including repeats, before they are summed.
/// Faer builds a matrix from triplets with the same two steps, so reuse keeps every value bit-identical.
#[derive(Debug, Clone)]
struct StiffnessPattern {
    symbolic: SymbolicSparseColMat<usize>,
    argsort: Argsort<usize>,
    cholesky: SymbolicLlt<usize>,
    entries: usize,
}

impl TrussGeometry {
    /// Prepare finite coordinates and endpoint pairs, optionally checking a flattened support mask.
    ///
    /// Reject element lengths unresolved at endpoint precision and supported structural mechanisms.
    /// A supplied mask has one Boolean per coordinate in node-row order.
    /// For a supplied mask, also cache the free stiffness pattern and its symbolic Cholesky analysis.
    /// Analyses with the same mask then repeat only the numerical assembly and factorization.
    /// The Euclidean norm uses `hypot` to avoid premature square overflow.
    pub fn new(
        node_positions: Array2<f64>,
        connectivity: Array2<usize>,
        fixed_dofs: Option<Array1<bool>>,
    ) -> TrussAnalysisResult<Self> {
        validate_source(&node_positions, &connectivity, false)?;
        if fixed_dofs
            .as_ref()
            .is_some_and(|fixed| fixed.len() != node_positions.len())
        {
            return Err(TrussError::InvalidInput(
                "fixed_dofs requires one Boolean per nodal coordinate".into(),
            ));
        }
        let dimension = node_positions.ncols();
        let elements = connectivity.nrows();
        let mut lengths = Array1::zeros(elements);
        let mut directions = Array2::zeros((elements, dimension));
        let mut element_dofs = Array2::zeros((elements, 2 * dimension));
        let mut projections = Array2::zeros((elements, 2 * dimension));
        for element in 0..elements {
            let first = connectivity[[element, 0]];
            let second = connectivity[[element, 1]];
            let mut length = 0.0_f64;
            let mut resolution = 0.0_f64;
            for axis in 0..dimension {
                let start = node_positions[[first, axis]];
                let end = node_positions[[second, axis]];
                let difference = end - start;
                if !difference.is_finite() {
                    return Err(TrussError::Numerical(
                        "element coordinate difference is not finite".into(),
                    ));
                }
                directions[[element, axis]] = difference;
                length = length.hypot(difference);
                if difference != 0.0 {
                    let scale = start.abs().max(end.abs());
                    let spacing = scale.next_up() - scale;
                    resolution = resolution.hypot(spacing);
                }
                element_dofs[[element, axis]] = first * dimension + axis;
                element_dofs[[element, dimension + axis]] = second * dimension + axis;
            }
            if !length.is_finite() {
                return Err(TrussError::Numerical("element length is not finite".into()));
            }
            if length <= resolution {
                return Err(TrussError::DesignRejected(
                    "every element must exceed the numerical length tolerance".into(),
                ));
            }
            lengths[element] = length;
            for axis in 0..dimension {
                let direction = directions[[element, axis]] / length;
                directions[[element, axis]] = direction;
                projections[[element, axis]] = -direction;
                projections[[element, dimension + axis]] = direction;
            }
        }
        let mut prepared = Self {
            node_positions,
            connectivity,
            lengths,
            directions,
            element_dofs,
            projections,
            fixed_dofs,
            rigidity: None,
            stiffness_pattern: None,
        };
        if let Some(fixed) = &prepared.fixed_dofs {
            prepared.rigidity = Some(require_rigidity(&prepared, fixed)?);
            prepared.stiffness_pattern = stiffness_pattern(&prepared, fixed);
        }
        Ok(prepared)
    }

    /// Return undeformed positive finite element lengths in connectivity order.
    pub fn lengths(&self) -> &Array1<f64> {
        &self.lengths
    }

    /// Return unit element directions from the first endpoint to the second endpoint.
    pub fn directions(&self) -> &Array2<f64> {
        &self.directions
    }

    /// Return source coordinates used to validate geometry reuse.
    pub fn node_positions(&self) -> &Array2<f64> {
        &self.node_positions
    }

    /// Return source endpoint pairs used to validate geometry reuse.
    pub fn connectivity(&self) -> &Array2<usize> {
        &self.connectivity
    }

    /// Return a cached support-rigidity certificate, or `None` when supports were not supplied.
    pub fn rigidity_evidence(&self) -> Option<&RigidityEvidence> {
        self.rigidity.as_ref()
    }
}

/// Prepare a validated model's geometry and material-independent support-rigidity certificate.
/// Reuse the returned geometry for exactly matching coordinates and connectivity; a mismatch is an input error.
/// The rigidity certificate and the cached stiffness pattern apply only to models with the same fixed/free
/// support pattern; other models get a new rigidity check. Areas, moduli, loads, and support values stay per model.
pub fn prepare_truss_geometry(model: &TrussModel) -> TrussAnalysisResult<TrussGeometry> {
    TrussGeometry::new(
        model.node_positions.clone(),
        model.connectivity.clone(),
        Some(Array1::from_iter(
            model
                .prescribed_displacements
                .iter()
                .map(|value| !value.is_nan()),
        )),
    )
}

/// Method that computes the one-norm condition numbers of one analysis.
///
/// Behavior: the condition number `norm(K) * norm(inverse(K))` needs the one-norm of the inverse
/// stiffness. `Exact` forms every inverse column, so it needs one factor solve per free coordinate.
/// `HagerHighamEstimate` estimates the inverse norm from at most 10 factor solves per condition
/// number, whatever the number of free coordinates. The analysis computes two condition numbers:
/// the scaled one for the rank test and the unscaled one for `conditioning_estimate`.
///
/// Theory: an estimate is the one-norm of `inverse(K) x` for a few vectors `x` of unit one-norm, so
/// it is a lower bound of the exact inverse norm, up to rounding. The estimate is often exact. When it
/// is low, the rank rejection at `1/f64::EPSILON` and the warning at `1e12` can accept or not warn
/// where the exact method rejects or warns. Use the estimate for large batches where the solves of the
/// exact method dominate the run time, and the exact method where a status near a threshold matters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConditionMethod {
    /// Form every inverse column: exact up to rounding. Default.
    #[default]
    Exact,
    /// Hager's one-norm estimator with Higham's refinements, as in LAPACK `xLACN2`: a lower bound.
    HagerHighamEstimate,
}

impl ConditionMethod {
    /// Return the stable name: `exact` or `hager-higham-estimate`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::HagerHighamEstimate => "hager-higham-estimate",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Exact, Self::HagerHighamEstimate];

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error for any other text.
    pub fn from_name(name: &str) -> TrussAnalysisResult<Self> {
        Self::ALL
            .into_iter()
            .find(|method| designopt_core::choice_names::choice_name_matches(name, method.name()))
            .ok_or_else(|| {
                TrussError::InvalidInput(format!(
                    "unknown condition method {name:?}; use exact or hager-higham-estimate"
                ))
            })
    }
}
designopt_core::assert_choice_names!(ConditionMethod, name);

/// Controls optional analysis evidence. Sparse solving and equilibrium checks always remain active.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrussAnalysisOptions {
    /// Retain timing, sparse storage counts, individual residuals, and rigidity evidence.
    pub keep_diagnostics: bool,
    /// Method of the condition numbers. Default `ConditionMethod::Exact`.
    /// The estimate saves solves but is a lower bound, so it can change the rank rejection and the warning.
    pub condition_method: ConditionMethod,
}

/// Optional evidence from one native sparse analysis.
#[derive(Debug, Clone, Serialize)]
pub struct TrussDiagnostics {
    /// Elapsed analysis time, including preparation when no geometry was supplied.
    pub elapsed_seconds: f64,
    /// Number of explicitly stored entries in the free-coordinate stiffness matrix.
    pub stiffness_nonzeros: usize,
    /// Scaled stiffness-equation componentwise backward error.
    pub stiffness_backward_error: f64,
    /// Componentwise backward error from recovered axial-force equilibrium.
    pub recovered_force_backward_error: f64,
    /// Material-independent support-rigidity evidence, reused only for matching supports.
    pub rigidity: RigidityEvidence,
    /// Whether this solve reused a support-rigidity certificate from caller-supplied geometry.
    pub rigidity_reused: bool,
}

/// Finite mechanical response with tension-positive axial forces, strains, and stresses.
///
/// Reactions equal internal minus applied force at prescribed coordinates and zero elsewhere.
/// Constitutive strain satisfies `stress = modulus * strain` and `stress = force / area`.
/// `truss_strain` separately computes geometric length-change strain.
#[derive(Debug, Clone, Serialize)]
pub struct TrussResult {
    /// Nodal displacements, shape `(nodes, dimension)`.
    pub displacements: Array2<f64>,
    /// Nodal support reactions, shape `(nodes, dimension)`.
    pub reactions: Array2<f64>,
    /// Axial element forces. Positive means tension; negative means compression.
    pub axial_force: Array1<f64>,
    /// Linear constitutive element strain.
    pub strain: Array1<f64>,
    /// Tensile-positive element stress in force-per-area units.
    pub stress: Array1<f64>,
    /// Unscaled stiffness one-norm condition number; one for no free coordinates.
    /// It is exact up to rounding with `ConditionMethod::Exact` and a lower bound with the estimate.
    /// It is infinite when the unscaled inverse overflows. The design is then accepted
    /// if the scaled stiffness passes its rank test, and `conditioning_warning` is true.
    pub conditioning_estimate: f64,
    /// True when the condition estimate exceeds `1e12`; accepted equilibrium can remain sensitive.
    pub conditioning_warning: bool,
    /// Method that computed `conditioning_estimate` and the scaled condition of the rank test.
    pub condition_method: ConditionMethod,
    /// Maximum of stiffness and recovered-force componentwise backward errors, at most `1e-8`.
    pub equilibrium_backward_error: f64,
    /// Optional timing and numerical evidence.
    pub diagnostics: Option<TrussDiagnostics>,
}

/// Solve one validated pin-jointed truss using native sparse Cholesky and default evidence settings.
///
/// `geometry` optionally reuses exactly matching coordinates, connectivity, and matching support checks.
/// Each call rebuilds stiffness from current areas and moduli and applies current loads and supports.
/// Return finite nodal and element responses or a typed geometry, rigidity, or numerical failure.
pub fn analyze_truss(
    model: &TrussModel,
    geometry: Option<&TrussGeometry>,
) -> TrussAnalysisResult<TrussResult> {
    analyze_truss_with_options(model, geometry, &TrussAnalysisOptions::default())
}

/// Solve supported linear equilibrium and optionally retain detailed evidence.
///
/// Each bar contributes `k = E*A/L` and `k c^T c`, with projection `c = [-d, d]`.
/// Partition prescribed and free coordinates to solve `K_ff u_f = f_f - K_fp u_p`.
/// Diagonal scaling balances the free equations. Sparse Cholesky factors the positive-definite system.
/// `options.condition_method` selects the one-norm conditions before and after scaling: every inverse
/// column gives them exactly, up to rounding (the default), or a Hager-Higham estimate gives lower bounds.
/// A scaled condition above `1/f64::EPSILON` rejects a response that rounding can decide.
/// One iterative-refinement correction reduces the residual using the same factors.
/// Both stiffness equations and recovered bar forces must satisfy a componentwise error of `1e-8`.
/// A supplied geometry with the model's support mask also supplies its cached stiffness pattern.
/// No dense fallback, diagonal regularization, Python, or external numerical solver is used.
pub fn analyze_truss_with_options(
    model: &TrussModel,
    geometry: Option<&TrussGeometry>,
    options: &TrussAnalysisOptions,
) -> TrussAnalysisResult<TrussResult> {
    let started = Instant::now();
    let owned_geometry;
    let prepared = if let Some(prepared) = geometry {
        if prepared.node_positions != model.node_positions
            || prepared.connectivity != model.connectivity
        {
            return Err(TrussError::InvalidInput(
                "geometry must match model positions and connectivity".into(),
            ));
        }
        prepared
    } else {
        owned_geometry = prepare_truss_geometry(model)?;
        &owned_geometry
    };
    let supports = SupportLoads::new(&model.prescribed_displacements, &model.node_forces);
    solve_prepared(
        prepared,
        &supports,
        model.cross_section_areas.view(),
        model.young_moduli.view(),
        geometry.is_some(),
        started,
        options,
    )
}

/// Support classification, free-coordinate maps, and flattened loads of one boundary state.
///
/// Designs that share supports and loads, such as the rows of a tube batch, share one record.
/// `fixed` marks prescribed coordinates in node-row order. `free` lists the free coordinates.
/// `free_index` maps a global coordinate to its free position, or to `usize::MAX` when it is prescribed.
/// `prescribed` holds the prescribed displacement values, with zero at free coordinates.
pub(crate) struct SupportLoads {
    shape: (usize, usize),
    fixed: Array1<bool>,
    free: Vec<usize>,
    free_index: Vec<usize>,
    force: Vec<f64>,
    prescribed: Vec<f64>,
}

impl SupportLoads {
    /// Flatten validated supports and loads of equal `(nodes, dimension)` shape in node-row order.
    /// A NaN support marks a free coordinate. A finite support prescribes that displacement.
    /// Return the record. The caller has validated finite loads and finite-or-NaN supports.
    pub(crate) fn new(prescribed_displacements: &Array2<f64>, node_forces: &Array2<f64>) -> Self {
        let fixed = Array1::from_iter(prescribed_displacements.iter().map(|value| !value.is_nan()));
        let (free, free_index) = free_coordinates(&fixed);
        Self {
            shape: prescribed_displacements.dim(),
            fixed,
            free,
            free_index,
            force: node_forces.iter().copied().collect(),
            prescribed: prescribed_displacements
                .iter()
                .map(|value| if value.is_nan() { 0.0 } else { *value })
                .collect(),
        }
    }

    /// Return the Boolean prescribed-coordinate mask, one entry per coordinate in node-row order.
    pub(crate) fn fixed(&self) -> &Array1<bool> {
        &self.fixed
    }
}

/// Solve one design from prepared geometry, its support record, and element properties.
///
/// `areas` and `moduli` hold one positive finite value per element in connectivity order.
/// `supports` has the shape of the geometry coordinates. A validated `TrussModel` guarantees both.
/// `geometry_supplied` states whether the caller reused prepared geometry. `started` starts the timing.
/// The steps, result signals, and evidence are those of `analyze_truss_with_options`.
/// Batch models call this function directly. They skip the per-design model copy and its repeated checks.
pub(crate) fn solve_prepared(
    prepared: &TrussGeometry,
    supports: &SupportLoads,
    areas: ArrayView1<'_, f64>,
    moduli: ArrayView1<'_, f64>,
    geometry_supplied: bool,
    started: Instant,
    options: &TrussAnalysisOptions,
) -> TrussAnalysisResult<TrussResult> {
    let fixed = &supports.fixed;
    let free = &supports.free;
    // The cached rigidity certificate and stiffness pattern are valid only for the mask they used.
    let same_mask = prepared.fixed_dofs.as_ref() == Some(fixed);
    let cached_rigidity = prepared.rigidity.as_ref().filter(|_| same_mask);
    let rigidity_cached = cached_rigidity.is_some();
    let rigidity = match cached_rigidity {
        Some(certificate) => certificate.clone(),
        None => require_rigidity(prepared, fixed)?,
    };
    let pattern = prepared.stiffness_pattern.as_ref().filter(|_| same_mask);
    let mut element_stiffness = Array1::zeros(prepared.lengths.len());
    for element in 0..element_stiffness.len() {
        let stiffness = moduli[element] * areas[element] / prepared.lengths[element];
        if !stiffness.is_finite() || stiffness <= 0.0 {
            return Err(TrussError::Numerical(
                "element stiffness E*A/L is outside the floating-point range".into(),
            ));
        }
        element_stiffness[element] = stiffness;
    }
    let force = &supports.force;
    let mut displacement = supports.prescribed.clone();
    let mut conditioning_estimate = 1.0;
    let mut stiffness_error = 0.0;
    let mut stiffness_nonzeros = 0;
    if !free.is_empty() {
        let (stiffness, rhs) = assemble_free_stiffness(
            prepared,
            pattern,
            &element_stiffness,
            free,
            &supports.free_index,
            force,
            &displacement,
        )?;
        stiffness_nonzeros = stiffness.val().len();
        let mut scale = vec![0.0_f64; free.len()];
        for (column, value) in scale.iter_mut().enumerate() {
            for index in stiffness.col_ptr()[column]..stiffness.col_ptr()[column + 1] {
                if stiffness.row_idx()[index] == column {
                    *value = stiffness.val()[index].sqrt();
                }
            }
            if !value.is_finite() || *value <= 0.0 {
                return Err(TrussError::Numerical(
                    "free diagonal stiffness is outside the positive floating-point range".into(),
                ));
            }
        }
        // Diagonal scaling changes values only. The scaled matrix keeps the pattern of `stiffness`.
        let mut scaled_values = Vec::with_capacity(stiffness.val().len());
        for column in 0..free.len() {
            for index in stiffness.col_ptr()[column]..stiffness.col_ptr()[column + 1] {
                let row = stiffness.row_idx()[index];
                let value = (stiffness.val()[index] / scale[row]) / scale[column];
                if !value.is_finite() {
                    return Err(TrussError::Numerical(
                        "scaled stiffness is not finite".into(),
                    ));
                }
                scaled_values.push(value);
            }
        }
        let scaled = SparseColMatRef::new(stiffness.symbolic(), &scaled_values);
        let scaled_rhs: Vec<f64> = rhs
            .iter()
            .zip(&scale)
            .map(|(value, scale)| value / scale)
            .collect();
        require_finite(&scaled_rhs, "scaled equilibrium load")?;
        // The symbolic analysis depends only on the pattern. A cached analysis skips its repetition.
        let backend = |error| TrussError::Numerical(format!("sparse Cholesky backend: {error:?}"));
        let symbolic = match pattern {
            Some(pattern) => pattern.cholesky.clone(),
            None => SymbolicLlt::try_new(scaled.symbolic(), Side::Lower).map_err(backend)?,
        };
        let factor = Llt::try_new_with_symbolic(symbolic, scaled, Side::Lower).map_err(|error| match error {
            LltError::Numeric(_) => TrussError::DesignRejected("free stiffness is not numerically positive definite; check supports and mechanisms".into()),
            LltError::Generic(error) => backend(error),
        })?;
        let (scaled_condition, unscaled_condition) = condition_numbers(
            stiffness.as_ref(),
            scaled,
            &scale,
            &factor,
            options.condition_method,
        );
        if !scaled_condition.is_finite() || scaled_condition > 1.0 / f64::EPSILON {
            return Err(TrussError::DesignRejected(
                "scaled free stiffness is numerically singular; rounding decides the response"
                    .into(),
            ));
        }
        conditioning_estimate = unscaled_condition;
        let mut scaled_solution = factor_solve(&factor, &scaled_rhs)?;
        let image = sparse_action(scaled, &scaled_solution, false);
        let residual: Vec<f64> = scaled_rhs
            .iter()
            .zip(&image)
            .map(|(load, value)| load - value)
            .collect();
        let correction = factor_solve(&factor, &residual)?;
        for (value, correction) in scaled_solution.iter_mut().zip(correction) {
            *value += correction;
        }
        require_finite(&scaled_solution, "refined scaled displacement")?;
        stiffness_error = stiffness_backward_error(scaled, &scaled_solution, &scaled_rhs)?;
        if stiffness_error > 1e-8 {
            return Err(TrussError::DesignRejected(
                "stiffness solve did not satisfy equilibrium".into(),
            ));
        }
        for (index, global) in free.iter().copied().enumerate() {
            displacement[global] = scaled_solution[index] / scale[index];
        }
        require_finite(&displacement, "nodal displacement")?;
    }
    let dimension = prepared.directions.ncols();
    let mut axial_force = Array1::zeros(element_stiffness.len());
    let mut stress = Array1::zeros(element_stiffness.len());
    let mut strain = Array1::zeros(element_stiffness.len());
    let mut internal = vec![0.0; displacement.len()];
    let mut recovery_scale = vec![0.0; displacement.len()];
    for element in 0..element_stiffness.len() {
        let mut extension = 0.0;
        let mut magnitude = 0.0;
        // Compute relative endpoint motion first. This preserves translation cancellation.
        for axis in 0..dimension {
            let first = prepared.element_dofs[[element, axis]];
            let second = prepared.element_dofs[[element, axis + dimension]];
            let direction = prepared.directions[[element, axis]];
            extension += direction * (displacement[second] - displacement[first]);
            magnitude += direction.abs() * (displacement[first].abs() + displacement[second].abs());
        }
        axial_force[element] = element_stiffness[element] * extension;
        stress[element] = axial_force[element] / areas[element];
        strain[element] = stress[element] / moduli[element];
        let element_scale = element_stiffness[element] * magnitude;
        for local in 0..prepared.element_dofs.ncols() {
            let global = prepared.element_dofs[[element, local]];
            let projection = prepared.projections[[element, local]];
            internal[global] += projection * axial_force[element];
            recovery_scale[global] += projection.abs() * element_scale;
        }
    }
    for (values, name) in [
        (&axial_force, "axial force"),
        (&stress, "stress"),
        (&strain, "constitutive strain"),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TrussError::Numerical(format!("{name} is not finite")));
        }
    }
    require_finite(&internal, "internal nodal force")?;
    let mut recovered_error = 0.0_f64;
    for global in free {
        let denominator = recovery_scale[*global] + force[*global].abs();
        if !denominator.is_finite() {
            return Err(TrussError::Numerical(
                "recovered equilibrium force scale is not finite".into(),
            ));
        }
        recovered_error = recovered_error.max(relative_residual(
            internal[*global] - force[*global],
            denominator,
        ));
    }
    if recovered_error > 1e-8 {
        return Err(TrussError::DesignRejected(
            "recovered axial forces did not satisfy equilibrium".into(),
        ));
    }
    let reactions: Vec<f64> = fixed
        .iter()
        .enumerate()
        .map(|(index, fixed)| {
            if *fixed {
                internal[index] - force[index]
            } else {
                0.0
            }
        })
        .collect();
    require_finite(&reactions, "support reaction")?;
    let shape = supports.shape;
    let displacements = Array2::from_shape_vec(shape, displacement)
        .map_err(|error| TrussError::Numerical(error.to_string()))?;
    let reactions = Array2::from_shape_vec(shape, reactions)
        .map_err(|error| TrussError::Numerical(error.to_string()))?;
    Ok(TrussResult {
        displacements,
        reactions,
        axial_force,
        stress,
        strain,
        conditioning_estimate,
        conditioning_warning: conditioning_estimate > 1e12,
        condition_method: options.condition_method,
        equilibrium_backward_error: stiffness_error.max(recovered_error),
        diagnostics: options.keep_diagnostics.then(|| TrussDiagnostics {
            elapsed_seconds: started.elapsed().as_secs_f64(),
            stiffness_nonzeros,
            stiffness_backward_error: stiffness_error,
            recovered_force_backward_error: recovered_error,
            rigidity,
            rigidity_reused: geometry_supplied && rigidity_cached,
        }),
    })
}

/// Compute geometric engineering strain `(deformed_length - original_length) / original_length`.
///
/// Coordinates and displacements must be finite and equally shaped. Endpoint pairs are zero-based.
/// Return one finite strain per nonzero-length element. Positive strain denotes extension.
/// This geometric measure includes transverse displacement effects omitted by the linear constitutive strain.
pub fn truss_strain(
    node_positions: ArrayView2<'_, f64>,
    node_displacements: ArrayView2<'_, f64>,
    connectivity: ArrayView2<'_, usize>,
) -> TrussAnalysisResult<Array1<f64>> {
    validate_source(&node_positions.to_owned(), &connectivity.to_owned(), false)?;
    if node_positions.dim() != node_displacements.dim()
        || node_displacements.iter().any(|value| !value.is_finite())
    {
        return Err(TrussError::InvalidInput(
            "displacements must be finite and match node_positions".into(),
        ));
    }
    let mut result = Array1::zeros(connectivity.nrows());
    for element in 0..connectivity.nrows() {
        let first = connectivity[[element, 0]];
        let second = connectivity[[element, 1]];
        let mut original = 0.0_f64;
        let mut deformed = 0.0_f64;
        for axis in 0..node_positions.ncols() {
            let difference = node_positions[[second, axis]] - node_positions[[first, axis]];
            original = original.hypot(difference);
            deformed = deformed.hypot(
                difference + node_displacements[[second, axis]] - node_displacements[[first, axis]],
            );
        }
        if original == 0.0 {
            return Err(TrussError::InvalidInput(
                "geometric strain requires nonzero original element lengths".into(),
            ));
        }
        let value = (deformed - original) / original;
        if !value.is_finite() {
            return Err(TrussError::Numerical(
                "geometric strain is not finite".into(),
            ));
        }
        result[element] = value;
    }
    Ok(result)
}

/// Divide finite tensile-positive axial forces by positive finite undeformed areas.
/// Scalar areas repeat per element. Return finite engineering stress, or a typed input/range failure.
pub fn truss_stress(
    axial_force: ArrayView1<'_, f64>,
    cross_section_areas: impl Into<ElementValues>,
) -> TrussAnalysisResult<Array1<f64>> {
    if axial_force.iter().any(|value| !value.is_finite()) {
        return Err(TrussError::InvalidInput(
            "axial_force must be finite".into(),
        ));
    }
    let areas = cross_section_areas
        .into()
        .expand(axial_force.len(), "cross_section_areas")?;
    let stress = &axial_force / &areas;
    if stress.iter().any(|value| !value.is_finite()) {
        return Err(TrussError::Numerical("stress is not finite".into()));
    }
    Ok(stress)
}

/// Validate nonempty coordinate dimensions and endpoint domains, optionally allowing movable NaN coordinates.
pub(crate) fn validate_source(
    positions: &Array2<f64>,
    connectivity: &Array2<usize>,
    movable: bool,
) -> TrussAnalysisResult<()> {
    if positions.is_empty()
        || positions
            .iter()
            .any(|value| value.is_infinite() || (!movable && value.is_nan()))
    {
        return Err(TrussError::InvalidInput(
            "node_positions must be nonempty and finite, except movable NaN placeholders".into(),
        ));
    }
    if connectivity.ncols() != 2
        || connectivity.rows().into_iter().any(|pair| {
            pair[0] >= positions.nrows() || pair[1] >= positions.nrows() || pair[0] == pair[1]
        })
    {
        return Err(TrussError::InvalidInput(
            "connectivity requires two distinct in-range zero-based node indices per element"
                .into(),
        ));
    }
    Ok(())
}

/// Check matching nodal arrays, finite loads, and finite-or-free-NaN prescribed displacements.
pub(crate) fn validate_boundary_data(
    positions: &Array2<f64>,
    forces: &Array2<f64>,
    prescribed: &Array2<f64>,
) -> TrussAnalysisResult<()> {
    if forces.dim() != positions.dim()
        || prescribed.dim() != positions.dim()
        || forces.iter().any(|value| !value.is_finite())
        || prescribed.iter().any(|value| value.is_infinite())
    {
        return Err(TrussError::InvalidInput("forces and supports must match positions; loads are finite and supports are finite or free NaN".into()));
    }
    Ok(())
}

/// Return global free indices and their inverse map; fixed coordinates map to `usize::MAX`.
fn free_coordinates(fixed: &Array1<bool>) -> (Vec<usize>, Vec<usize>) {
    let free: Vec<usize> = fixed
        .iter()
        .enumerate()
        .filter_map(|(index, fixed)| (!fixed).then_some(index))
        .collect();
    let mut inverse = vec![usize::MAX; fixed.len()];
    for (local, global) in free.iter().copied().enumerate() {
        inverse[global] = local;
    }
    (free, inverse)
}

/// Build a compressed sparse column matrix and sum repeated triplets; report backend resource failures.
fn sparse_matrix(
    rows: usize,
    columns: usize,
    entries: &[Triplet<usize, usize, f64>],
) -> TrussAnalysisResult<SparseColMat<usize, f64>> {
    SparseColMat::try_new_from_triplets(rows, columns, entries)
        .map_err(|error| TrussError::Numerical(format!("sparse assembly: {error:?}")))
}

/// Reject unresolved free motions using sparse QR of column-normalized compatibility.
///
/// Per-component rank tolerances prevent unrelated added bars from changing a local rank decision.
/// Faer uses a fill-reducing column permutation, not numerical column pivoting.
/// Rank decisions close to the roundoff threshold can therefore differ from pivoted dense QR.
fn require_rigidity(
    geometry: &TrussGeometry,
    fixed: &Array1<bool>,
) -> TrussAnalysisResult<RigidityEvidence> {
    let (free, inverse) = free_coordinates(fixed);
    if free.is_empty() {
        return Ok(RigidityEvidence {
            free_coordinates: 0,
            minimum_scaled_qr_diagonal: None,
            largest_rank_tolerance: 0.0,
            compatibility_nonzeros: 0,
        });
    }
    let reject = || {
        TrussError::DesignRejected(
            "free-coordinate compatibility is rank deficient; truss has a mechanism".into(),
        )
    };
    if geometry.lengths.len() < free.len() {
        return Err(reject());
    }
    let mut entries = Vec::new();
    let mut column_norm = vec![0.0_f64; free.len()];
    let mut parent: Vec<usize> = (0..free.len()).collect();
    for element in 0..geometry.lengths.len() {
        let mut first = None;
        for local in 0..geometry.element_dofs.ncols() {
            let column = inverse[geometry.element_dofs[[element, local]]];
            let value = geometry.projections[[element, local]];
            if column == usize::MAX || value == 0.0 {
                continue;
            }
            column_norm[column] = column_norm[column].hypot(value);
            entries.push(Triplet::new(element, column, value));
            if let Some(first) = first {
                let a = find_root(&mut parent, first);
                let b = find_root(&mut parent, column);
                parent[b] = a;
            } else {
                first = Some(column);
            }
        }
    }
    if column_norm.contains(&0.0) {
        return Err(reject());
    }
    let mut component_columns = vec![0usize; free.len()];
    let mut component_rows = vec![0usize; free.len()];
    let mut roots = vec![0; free.len()];
    for (column, root) in roots.iter_mut().enumerate() {
        *root = find_root(&mut parent, column);
        component_columns[*root] += 1;
    }
    let mut previous_row = usize::MAX;
    for entry in &mut entries {
        if entry.row != previous_row {
            component_rows[roots[entry.col]] += 1;
            previous_row = entry.row;
        }
        entry.val /= column_norm[entry.col];
    }
    if (0..free.len()).any(|root| component_rows[root] < component_columns[root]) {
        return Err(reject());
    }
    let compatibility = sparse_matrix(geometry.lengths.len(), free.len(), &entries)?;
    let symbolic = factorize_symbolic_qr(
        compatibility.symbolic(),
        QrSymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
            ..Default::default()
        },
    )
    .map_err(|error| TrussError::Numerical(format!("sparse rigidity symbolic QR: {error:?}")))?;
    let mut indices = vec![0usize; symbolic.len_idx()];
    let mut values = vec![0.0_f64; symbolic.len_val()];
    let scratch = symbolic.factorize_numeric_qr_scratch::<f64>(Par::Seq, Default::default());
    let mut memory = MemBuffer::try_new(scratch)
        .map_err(|error| TrussError::Numerical(format!("sparse QR workspace: {error:?}")))?;
    symbolic.factorize_numeric_qr(
        &mut indices,
        &mut values,
        compatibility.as_ref(),
        Par::Seq,
        MemStack::new(&mut memory),
        Default::default(),
    );
    // Faer 0.24.4's forced-simplicial layout starts with R column pointers, row indices,
    // and R values. Reading our owned buffers avoids unsafe access to private factors.
    // The exact version is pinned because this low-level storage contract can change.
    let r_count = indices[free.len()];
    let r_rows = &indices[free.len() + 1..free.len() + 1 + r_count];
    let permutation = symbolic.col_perm();
    let (forward, _) = permutation.arrays();
    let mut smallest = f64::INFINITY;
    let mut largest_tolerance = 0.0_f64;
    for column in 0..free.len() {
        let root = roots[forward[column]];
        let tolerance = f64::EPSILON * component_rows[root].max(component_columns[root]) as f64;
        largest_tolerance = largest_tolerance.max(tolerance);
        let diagonal = (indices[column]..indices[column + 1])
            .find(|index| r_rows[*index] == column)
            .map_or(0.0, |index| values[index].abs());
        if !diagonal.is_finite() {
            return Err(TrussError::Numerical(
                "normalized rigidity QR diagonal is not finite".into(),
            ));
        }
        if diagonal <= tolerance {
            return Err(reject());
        }
        smallest = smallest.min(diagonal);
    }
    Ok(RigidityEvidence {
        free_coordinates: free.len(),
        minimum_scaled_qr_diagonal: Some(smallest),
        largest_rank_tolerance: largest_tolerance,
        compatibility_nonzeros: entries.len(),
    })
}

/// Return a disjoint-set root and compress the visited path; indices stay inside the parent array.
fn find_root(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

/// Visit every free stiffness contribution `k * c_row * c_column` in one fixed assembly order.
///
/// The visitor receives the element, the free row and column, and the row and column projections.
/// Prescribed coordinates and exactly zero projections add no entry, so the free pattern stays minimal.
/// The visited `(row, column)` sequence depends only on geometry and supports, not on stiffness values.
/// The cached `StiffnessPattern` relies on this property to place values without a new sort.
fn visit_free_stiffness_entries(
    geometry: &TrussGeometry,
    inverse: &[usize],
    mut visit: impl FnMut(usize, usize, usize, f64, f64),
) {
    for element in 0..geometry.lengths.len() {
        for local_row in 0..geometry.element_dofs.ncols() {
            let row = inverse[geometry.element_dofs[[element, local_row]]];
            let row_projection = geometry.projections[[element, local_row]];
            if row == usize::MAX || row_projection == 0.0 {
                continue;
            }
            for local_column in 0..geometry.element_dofs.ncols() {
                let column = inverse[geometry.element_dofs[[element, local_column]]];
                let column_projection = geometry.projections[[element, local_column]];
                if column != usize::MAX && column_projection != 0.0 {
                    visit(element, row, column, row_projection, column_projection);
                }
            }
        }
    }
}

/// Build the cached free stiffness pattern and its symbolic Cholesky analysis for one support mask.
///
/// `fixed` has one Boolean per coordinate and passed the rigidity check of `geometry`.
/// Return `None` when no coordinate is free or when the sparse backend fails.
/// Each analysis then builds its own pattern and reports a backend failure at the same step as before.
fn stiffness_pattern(geometry: &TrussGeometry, fixed: &Array1<bool>) -> Option<StiffnessPattern> {
    let (free, inverse) = free_coordinates(fixed);
    if free.is_empty() {
        return None;
    }
    let mut indices = Vec::new();
    visit_free_stiffness_entries(geometry, &inverse, |_, row, column, _, _| {
        indices.push(Pair { row, col: column });
    });
    let (symbolic, argsort) =
        SymbolicSparseColMat::try_new_from_indices(free.len(), free.len(), &indices).ok()?;
    let cholesky = SymbolicLlt::try_new(symbolic.as_ref(), Side::Lower).ok()?;
    Some(StiffnessPattern {
        symbolic,
        argsort,
        cholesky,
        entries: indices.len(),
    })
}

/// Assemble only free stiffness and prescribed-displacement load terms from positive finite bar stiffness.
///
/// `pattern` is the cached pattern of the same support mask, or `None` to sort the entries again.
/// Both paths sum repeated entries in the same order, so they return bit-identical matrices.
/// No full nodal dense matrix is allocated. Return finite sparse coefficients and a finite load vector.
fn assemble_free_stiffness(
    geometry: &TrussGeometry,
    pattern: Option<&StiffnessPattern>,
    element_stiffness: &Array1<f64>,
    free: &[usize],
    inverse: &[usize],
    force: &[f64],
    prescribed: &[f64],
) -> TrussAnalysisResult<(SparseColMat<usize, f64>, Vec<f64>)> {
    let mut rhs: Vec<f64> = free.iter().map(|index| force[*index]).collect();
    for element in 0..element_stiffness.len() {
        let stiffness = element_stiffness[element];
        let mut prescribed_extension = 0.0;
        for local in 0..geometry.element_dofs.ncols() {
            let global = geometry.element_dofs[[element, local]];
            if inverse[global] == usize::MAX {
                prescribed_extension += geometry.projections[[element, local]] * prescribed[global];
            }
        }
        for local_row in 0..geometry.element_dofs.ncols() {
            let row = inverse[geometry.element_dofs[[element, local_row]]];
            let row_projection = geometry.projections[[element, local_row]];
            if row == usize::MAX || row_projection == 0.0 {
                continue;
            }
            rhs[row] -= stiffness * row_projection * prescribed_extension;
        }
    }
    let matrix = match pattern {
        Some(pattern) => {
            let mut values = Vec::with_capacity(pattern.entries);
            visit_free_stiffness_entries(geometry, inverse, |element, _, _, row, column| {
                values.push(element_stiffness[element] * row * column);
            });
            SparseColMat::new_from_argsort(pattern.symbolic.clone(), &pattern.argsort, &values)
                .map_err(|error| {
                    TrussError::Numerical(format!(
                        "sparse assembly: {:?}",
                        CreationError::Generic(error)
                    ))
                })?
        }
        None => {
            let mut entries = Vec::new();
            visit_free_stiffness_entries(geometry, inverse, |element, row, column, a, b| {
                entries.push(Triplet::new(
                    row,
                    column,
                    element_stiffness[element] * a * b,
                ));
            });
            sparse_matrix(free.len(), free.len(), &entries)?
        }
    };
    require_finite(matrix.val(), "assembled stiffness")?;
    require_finite(&rhs, "free equilibrium load")?;
    Ok((matrix, rhs))
}

/// Multiply a sparse matrix by a matching vector, optionally using absolute values of both factors.
fn sparse_action(
    matrix: SparseColMatRef<'_, usize, f64>,
    vector: &[f64],
    absolute: bool,
) -> Vec<f64> {
    let mut output = vec![0.0; matrix.nrows()];
    for (column, component) in vector.iter().copied().enumerate() {
        for index in matrix.col_ptr()[column]..matrix.col_ptr()[column + 1] {
            let value = matrix.val()[index];
            output[matrix.row_idx()[index]] += if absolute {
                value.abs() * component.abs()
            } else {
                value * component
            };
        }
    }
    output
}

/// Solve with an existing sparse Cholesky factor and return a finite vector of matching length.
/// A value outside the finite range is a numerical failure.
fn factor_solve(factor: &Llt<usize, f64>, rhs: &[f64]) -> TrussAnalysisResult<Vec<f64>> {
    solve_finite(factor, rhs)
        .ok_or_else(|| TrussError::Numerical("sparse solve displacement is not finite".into()))
}

/// Return maximum `|A x-b| / (|A| |x|+|b|)` for finite matching inputs and a finite denominator.
fn stiffness_backward_error(
    matrix: SparseColMatRef<'_, usize, f64>,
    solution: &[f64],
    rhs: &[f64],
) -> TrussAnalysisResult<f64> {
    let image = sparse_action(matrix, solution, false);
    let magnitude = sparse_action(matrix, solution, true);
    let mut error = 0.0_f64;
    for index in 0..rhs.len() {
        let denominator = magnitude[index] + rhs[index].abs();
        if !denominator.is_finite() || !image[index].is_finite() {
            return Err(TrussError::Numerical(
                "stiffness equilibrium evidence is not finite".into(),
            ));
        }
        error = error.max(relative_residual(image[index] - rhs[index], denominator));
    }
    Ok(error)
}

/// Divide a residual magnitude by a nonnegative scale; zero over zero means exact equilibrium.
fn relative_residual(residual: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        if residual == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        residual.abs() / denominator
    }
}

/// Return scaled and unscaled stiffness one-norm conditions using the existing Cholesky factor.
///
/// `matrix` is finite positive-definite free stiffness. `scaled` is its diagonal equilibration.
/// `scale` holds the positive square-root diagonal of `matrix`. The factor solves `scaled` systems.
/// `method` selects exact inverse norms or Hager-Higham lower bounds.
/// Return the two conditions, at least one, or infinity when an inverse value leaves the finite range.
/// Uniform normalization of unscaled stiffness prevents engineering-unit changes from overflowing an otherwise usable inverse.
fn condition_numbers(
    matrix: SparseColMatRef<'_, usize, f64>,
    scaled: SparseColMatRef<'_, usize, f64>,
    scale: &[f64],
    factor: &Llt<usize, f64>,
    method: ConditionMethod,
) -> (f64, f64) {
    let normalization = matrix
        .val()
        .iter()
        .fold(0.0_f64, |value, entry| value.max(entry.abs()));
    let diagnostic_scale: Vec<f64> = scale
        .iter()
        .map(|value| value / normalization.sqrt())
        .collect();
    let dimension = matrix.ncols();
    let matrix_norm = (0..dimension)
        .map(|column| {
            (matrix.col_ptr()[column]..matrix.col_ptr()[column + 1])
                .map(|index| matrix.val()[index].abs() / normalization)
                .sum::<f64>()
        })
        .fold(0.0_f64, f64::max);
    let scaled_norm = (0..dimension)
        .map(|column| {
            (scaled.col_ptr()[column]..scaled.col_ptr()[column + 1])
                .map(|index| scaled.val()[index].abs())
                .sum::<f64>()
        })
        .fold(0.0_f64, f64::max);
    let (scaled_inverse_norm, inverse_norm) = match method {
        ConditionMethod::Exact => exact_inverse_norms(factor, &diagnostic_scale),
        ConditionMethod::HagerHighamEstimate => estimated_inverse_norms(factor, &diagnostic_scale),
    };
    (
        (scaled_norm * scaled_inverse_norm).max(1.0),
        (matrix_norm * inverse_norm).max(1.0),
    )
}

/// Return the exact one-norms of the scaled inverse and of the normalized unscaled inverse.
///
/// The factor solves systems of the scaled stiffness `S`. The unscaled inverse is
/// `inverse(D) * inverse(S) * inverse(D)`, with `D` the diagonal of `diagnostic_scale`.
/// Return both norms, or infinity for both when an inverse column leaves the finite range.
/// Each block of at most 64 unit columns needs one multi-column solve; the blocks bound storage
/// without omitting any inverse column. The largest absolute column sum is the one-norm, so all
/// columns give its exact value up to rounding. The cost is one solve per free coordinate.
fn exact_inverse_norms(factor: &Llt<usize, f64>, diagnostic_scale: &[f64]) -> (f64, f64) {
    let dimension = diagnostic_scale.len();
    let mut scaled_inverse_norm = 0.0_f64;
    let mut inverse_norm = 0.0_f64;
    for first in (0..dimension).step_by(64) {
        let columns = (dimension - first).min(64);
        let mut inverse_columns = Mat::<f64>::from_fn(dimension, columns, |row, column| {
            if row == first + column { 1.0 } else { 0.0 }
        });
        factor.solve_in_place(&mut inverse_columns);
        for column in 0..columns {
            let mut scaled_sum = 0.0;
            let mut unscaled_sum = 0.0;
            for row in 0..dimension {
                let value = inverse_columns[(row, column)];
                if !value.is_finite() {
                    return (f64::INFINITY, f64::INFINITY);
                }
                scaled_sum += value.abs();
                unscaled_sum +=
                    ((value / diagnostic_scale[row]) / diagnostic_scale[first + column]).abs();
            }
            scaled_inverse_norm = scaled_inverse_norm.max(scaled_sum);
            inverse_norm = inverse_norm.max(unscaled_sum);
        }
    }
    (scaled_inverse_norm, inverse_norm)
}

/// Return Hager-Higham lower bounds of the one-norms of the scaled inverse and of the normalized
/// unscaled inverse, with the operators and the infinity rule of `exact_inverse_norms`.
///
/// Each estimate needs at most 10 factor solves, so the cost does not grow with the free
/// coordinate count. Both inverse operators are symmetric, which `estimate_one_norm` requires.
fn estimated_inverse_norms(factor: &Llt<usize, f64>, diagnostic_scale: &[f64]) -> (f64, f64) {
    let dimension = diagnostic_scale.len();
    let scaled_inverse_norm =
        estimate_one_norm(dimension, &mut |vector| solve_finite(factor, vector));
    // inverse(D) * inverse(S) * inverse(D) applied to one vector: divide, solve, and divide again.
    let inverse_norm = estimate_one_norm(dimension, &mut |vector| {
        let divided: Vec<f64> = vector
            .iter()
            .zip(diagnostic_scale)
            .map(|(value, scale)| value / scale)
            .collect();
        let solved = solve_finite(factor, &divided)?;
        let image: Vec<f64> = solved
            .iter()
            .zip(diagnostic_scale)
            .map(|(value, scale)| value / scale)
            .collect();
        image.iter().all(|value| value.is_finite()).then_some(image)
    });
    (scaled_inverse_norm, inverse_norm)
}

/// Largest number of image products of the Hager-Higham iteration, as in LAPACK `xLACN2`.
const ESTIMATE_ITERATIONS: usize = 5;

/// Estimate the one-norm of a symmetric operator `B` from a few products `B x` (Hager-Higham).
///
/// Input: `dimension`, at least one, and `apply`, which returns `B x` or `None` when a value leaves
/// the finite range. Output: a lower bound of `norm_1(B)`, or infinity when a product is not finite.
/// The function calls `apply` at most `2 * ESTIMATE_ITERATIONS` times.
///
/// Behavior: the iteration starts from the uniform vector `x = (1/n, ..., 1/n)`. In each step it
/// computes `y = B x`, keeps the largest `norm_1(y)`, and computes the gradient `z = B^T sign(y)`.
/// When no entry of `z` exceeds `z^T x` in magnitude, the iteration stops. Otherwise `x` becomes the
/// unit vector of the largest `|z_j|`. A repeated sign vector, an estimate that does not grow, or the
/// iteration limit also stop it. A last product with the alternating vector
/// `x_i = (-1)^i (1 + i/(n-1))` gives the candidate `2 norm_1(B x) / (3n)`.
///
/// Theory: `norm_1(B)` is the largest value of the convex function `norm_1(B x)` on the unit ball
/// of the one-norm, and the ball's vertices are the signed unit vectors. The gradient test is the
/// condition of a local maximum, so the iteration climbs from vertex to vertex (Hager's method).
/// Every candidate equals `norm_1(B x) / norm_1(x)` for some `x`, so each is a lower bound.
/// Higham's safeguards (sign test, iteration limit, alternating vector) bound the work and catch
/// matrices on which the climb stops early. The estimate is often exact. It can be low by a large
/// factor only for special matrices. `B` is symmetric, so `B^T sign(y)` needs one product with `B`.
fn estimate_one_norm(dimension: usize, apply: &mut dyn FnMut(&[f64]) -> Option<Vec<f64>>) -> f64 {
    let one_norm = |values: &[f64]| values.iter().map(|value| value.abs()).sum::<f64>();
    let signs = |values: &[f64]| -> Vec<f64> {
        values
            .iter()
            .map(|value| if *value >= 0.0 { 1.0 } else { -1.0 })
            .collect()
    };
    let mut x = vec![1.0 / dimension as f64; dimension];
    let mut estimate = 0.0_f64;
    let mut previous_signs: Option<Vec<f64>> = None;
    for iteration in 0..ESTIMATE_ITERATIONS {
        let Some(image) = apply(&x) else {
            return f64::INFINITY;
        };
        let value = one_norm(&image);
        let sign = signs(&image);
        // A repeated sign vector gives the same gradient again. A value that does not grow means that
        // rounding makes the climb cycle. Both end the iteration.
        let stalled =
            previous_signs.as_ref() == Some(&sign) || (iteration > 0 && value <= estimate);
        estimate = estimate.max(value);
        if stalled || dimension == 1 || iteration + 1 == ESTIMATE_ITERATIONS {
            break;
        }
        let Some(gradient) = apply(&sign) else {
            return f64::INFINITY;
        };
        let mut column = 0;
        for (index, entry) in gradient.iter().enumerate() {
            if entry.abs() > gradient[column].abs() {
                column = index;
            }
        }
        let slope: f64 = gradient.iter().zip(&x).map(|(entry, x)| entry * x).sum();
        // Hager's test: no vertex of the unit ball increases `norm_1(B x)` from here.
        if gradient[column].abs() <= slope {
            break;
        }
        x = vec![0.0; dimension];
        x[column] = 1.0;
        previous_signs = Some(sign);
    }
    if dimension > 1 {
        let alternating: Vec<f64> = (0..dimension)
            .map(|index| {
                let magnitude = 1.0 + index as f64 / (dimension - 1) as f64;
                if index % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        let Some(image) = apply(&alternating) else {
            return f64::INFINITY;
        };
        estimate = estimate.max(2.0 * one_norm(&image) / (3 * dimension) as f64);
    }
    estimate
}

/// Solve one scaled stiffness system with the existing factor. Return `None` when a value is not finite.
fn solve_finite(factor: &Llt<usize, f64>, rhs: &[f64]) -> Option<Vec<f64>> {
    let mut matrix = Mat::<f64>::from_fn(rhs.len(), 1, |row, _| rhs[row]);
    factor.solve_in_place(&mut matrix);
    let solution: Vec<f64> = (0..rhs.len()).map(|row| matrix[(row, 0)]).collect();
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some(solution)
}

/// Accept finite numerical response values or return a named range failure.
fn require_finite(values: &[f64], name: &str) -> TrussAnalysisResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(TrussError::Numerical(format!("{name} is not finite")));
    }
    Ok(())
}
