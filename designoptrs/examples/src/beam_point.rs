//! Reuse beam response evidence across native scalar-objective and inequality callbacks.
//! The recipe keeps fixed response scales, raw channels, model rejection, and physical work visible.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::RefCell, time::Instant};

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, MappingResponse, PreparedDeficitConversion,
    Result,
};
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};
use ndarray::{Array1, ArrayView1, array};

use crate::BeamParameters;

/// Fixed physical inputs, explicit response selection, and batch-independent engineering limits.
#[derive(Debug, Clone)]
pub struct BeamPointStudy {
    /// Constant material and loading values, in SI units.
    pub parameters: BeamParameters,
    /// Positive constant beam width, in metres. Height is the only solver coordinate.
    pub fixed_width: f64,
    /// Explicit zero-based performance response column: mass=0, deflection=1, stress=2.
    pub objective_column: usize,
    /// Positive fixed objective scale. Dividing by it preserves the selected response's minimum.
    pub objective_scale: f64,
    /// Positive maximum tip deflection, in metres. This value also fixes its residual scale.
    pub maximum_deflection: f64,
    /// Positive maximum stress, in pascals. This value also fixes its residual scale.
    pub maximum_stress: f64,
}

impl Default for BeamPointStudy {
    /// Select mass divided by 30 kg for a 0.04 m wide steel beam with 0.005 m and 150 MPa limits.
    fn default() -> Self {
        Self {
            parameters: BeamParameters::default(),
            fixed_width: 0.04,
            objective_column: 0,
            objective_scale: 30.0,
            maximum_deflection: 0.005,
            maximum_stress: 150e6,
        }
    }
}

/// One actual beam response and its separate objective and requirement channels.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamPointEvaluation {
    /// Full physical input `[fixed width, height]`, in metres.
    pub full_design: Array1<f64>,
    /// Original one-row response: performance columns are mass, deflection, and stress. Physical columns are empty.
    pub raw_response: MappingResponse,
    /// Selected response divided by the fixed objective scale. Positive infinity preserves model rejection.
    pub objective: f64,
    /// Normalized inequalities in response order. The unconstrained mass channel is negative infinity for valid responses.
    pub performance_residuals: Array1<f64>,
    /// Separate physical-feasibility inequalities. The beam model supplies no additional physical channels.
    pub physical_residuals: Array1<f64>,
}

impl BeamPointEvaluation {
    /// Concatenate performance then physical inequalities for the native constrained solver, without changing signs.
    /// Equality residuals are empty. Positive infinity rejects; negative infinity remains an inactive inequality.
    pub fn constraints(&self) -> Result<ConstraintResiduals> {
        ConstraintResiduals::new(
            Array1::from_iter(
                self.performance_residuals
                    .iter()
                    .chain(self.physical_residuals.iter())
                    .copied(),
            ),
            Array1::zeros(0),
        )
    }
}

/// Actual mapping work, independent of native solver objective and constraint callback counts.
#[derive(Debug, Clone, Default)]
pub struct BeamPointWork {
    /// Valid one-design requests, including reused objective/constraint queries.
    pub requests: usize,
    /// Actual one-row calls to `BeamParameters::map`, including responses that reject a design.
    pub physical_rows: usize,
    /// Requests served by explicitly enabled reuse: the last design, or a retained observation of the solver recipe.
    pub cache_hits: usize,
    /// Accumulated successful physical mapping and conversion time in seconds. Cache hits do not add physical time.
    pub physical_seconds: f64,
}

/// Beam-specific callback evidence with explicit deterministic response reuse.
/// Configuration remains immutable so cached responses cannot outlive a changed width, load, or requirement.
pub struct BeamPointModel {
    study: BeamPointStudy,
    // Both conversions are checked and expanded once, at construction.
    performance_conversion: PreparedDeficitConversion,
    physical_conversion: PreparedDeficitConversion,
    reuse_last_design: bool,
    last: Option<BeamPointEvaluation>,
    // The solver recipe retains actual physical responses separately from the last-design cache.
    // Standalone models do not retain a response history. Cache hits never add physical observations.
    observations: Option<Vec<BeamPointEvaluation>>,
    work: BeamPointWork,
}

impl BeamPointModel {
    /// Bind finite positive material values, width, scales, and limits; allow a nonnegative finite applied force.
    /// Select one of the three response columns explicitly. Return a configuration error before physical evaluation.
    /// `reuse_last_design` enables exact-coordinate reuse for this deterministic beam model only.
    /// A standalone model reuses only the last design. The solver recipe of `minimize_beam_mass`
    /// also retains every physical response, and reuse then searches those responses too.
    /// Disable reuse when adapting this visible recipe to a stateful or noisy mapping.
    pub fn new(study: BeamPointStudy, reuse_last_design: bool) -> Result<Self> {
        if [
            study.parameters.length,
            study.parameters.young_modulus,
            study.parameters.density,
            study.fixed_width,
            study.objective_scale,
            study.maximum_deflection,
            study.maximum_stress,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
            || !study.parameters.force.is_finite()
            || study.parameters.force < 0.0
            || study.objective_column >= 3
        {
            return Err(DesignOptError::InvalidInput(
                "beam point study needs positive finite physical values, scales and limits, nonnegative force, and objective column 0, 1, or 2".into(),
            ));
        }
        let performance_conversion = PreparedDeficitConversion::new(&DeficitConversionPolicy {
            // Mass has no upper-bound requirement. The mass recipe selects it as the scalar objective.
            upper_limit: Some(array![
                f64::INFINITY,
                study.maximum_deflection,
                study.maximum_stress
            ]),
            normalization_factor: Some(array![
                study.objective_scale,
                study.maximum_deflection,
                study.maximum_stress
            ]),
            ..Default::default()
        })?;
        Ok(Self {
            study,
            performance_conversion,
            physical_conversion: PreparedDeficitConversion::new(
                &DeficitConversionPolicy::default(),
            )?,
            reuse_last_design,
            last: None,
            observations: None,
            work: BeamPointWork::default(),
        })
    }

    /// Evaluate one finite height coordinate, in metres, and return copied objective, raw response, and residual evidence.
    /// Nonpositive heights retain the beam model's positive-infinity rejection. No finite penalty replaces that response.
    /// Finite valid responses must produce a finite scaled objective. Arithmetic failures return typed errors.
    ///
    /// With reuse enabled, an equal height returns a stored response and counts one cache hit.
    /// The last design is checked first. A miss then searches the retained observations, newest first.
    /// The SQP sweeps its objective probes before its constraint probes at the same heights,
    /// so the last-design cache alone misses every constraint probe. The retained responses serve them.
    pub fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<BeamPointEvaluation> {
        if point.len() != 1 || !point[0].is_finite() {
            return Err(DesignOptError::InvalidInput(
                "beam point input requires one finite height coordinate".into(),
            ));
        }
        self.work.requests += 1;
        if self.reuse_last_design {
            let stored = self
                .last
                .iter()
                .chain(self.observations.iter().flatten().rev())
                .find(|stored| stored.full_design[1] == point[0]);
            if let Some(stored) = stored {
                let stored = stored.clone();
                self.work.cache_hits += 1;
                self.last = Some(stored.clone());
                return Ok(stored);
            }
        }
        let started = Instant::now();
        self.work.physical_rows += 1;
        let response = self
            .study
            .parameters
            .map(array![[self.study.fixed_width, point[0]]].view())?;
        let (mut performance, _) = self
            .performance_conversion
            .convert(response.performance_measure().view())?;
        // Conversion normally follows active limits. Explicit positive-infinity model rejection overrides inactive limits too.
        for (deficit, measure) in performance
            .iter_mut()
            .zip(response.performance_measure().iter())
        {
            if *measure == f64::INFINITY {
                *deficit = f64::INFINITY;
            }
        }
        let (physical, _) = self
            .physical_conversion
            .convert(response.physical_feasibility_measure().view())?;
        let raw_objective = response.performance_measure()[(0, self.study.objective_column)];
        let objective = raw_objective / self.study.objective_scale;
        if raw_objective.is_finite() && !objective.is_finite() {
            return Err(DesignOptError::Numerical(
                "finite beam response produced an unrepresentable scaled objective".into(),
            ));
        }
        let evaluation = BeamPointEvaluation {
            full_design: array![self.study.fixed_width, point[0]],
            raw_response: response,
            objective,
            performance_residuals: performance.row(0).to_owned(),
            physical_residuals: physical.row(0).to_owned(),
        };
        self.work.physical_seconds += started.elapsed().as_secs_f64();
        if let Some(observations) = &mut self.observations {
            observations.push(evaluation.clone());
        }
        self.last = Some(evaluation.clone());
        Ok(evaluation)
    }

    /// Return actual physical rows, request/cache counts, and accumulated physical seconds without resetting them.
    pub fn work(&self) -> &BeamPointWork {
        &self.work
    }
}

/// Native constrained evidence and its associated physical response, without an extra unbudgeted final model call.
pub struct BeamPointResult {
    /// Original native sequential quadratic programming result, including callback counts and optional iteration history.
    pub optimization: ConstrainedOptimizationResult,
    /// Retained physical response matching the accepted point, objective, and full residual witness when final_checked.
    /// None means evidence was unavailable, mismatched, or conflicting. Later probes never replace the accepted response.
    pub final_evaluation: Option<BeamPointEvaluation>,
    /// Actual mapping work, which can be smaller than the sum of solver callback counts when reuse is enabled.
    pub work: BeamPointWork,
}

/// Select an actual response matching the checked accepted scalar and full residual witness without model calls.
/// Require exact coordinate and value agreement. Conflicting observations at that height leave identity unavailable.
/// Immutable deterministic beam parameters permit repeated identical responses to represent the same physical evidence.
fn accepted_beam_evaluation(
    observations: &[BeamPointEvaluation],
    optimization: &ConstrainedOptimizationResult,
) -> Result<Option<BeamPointEvaluation>> {
    if !optimization.final_checked {
        return Ok(None);
    }
    let (Some(witness), Some(residuals)) = (
        optimization.observation_witness.as_ref(),
        optimization.final_constraints.as_ref(),
    ) else {
        return Ok(None);
    };
    if !witness.matches(optimization.point.view(), optimization.objective_value) {
        return Ok(None);
    }
    let mut selected = None;
    for observed in observations
        .iter()
        .filter(|observed| observed.full_design[1] == optimization.point[0])
    {
        if selected.is_some_and(|previous| observed != previous) {
            // Equal coordinates alone cannot identify one response if actual observations disagree.
            return Ok(None);
        }
        selected = Some(observed);
    }
    let Some(selected) = selected else {
        return Ok(None);
    };
    if Some(selected.objective) != optimization.objective_value
        || selected.constraints()? != *residuals
        || witness.constraint_violation != Some(residuals.violation())
    {
        return Ok(None);
    }
    Ok(Some(selected.clone()))
}

/// Minimize beam mass with one bounded height coordinate and fixed-width deflection/stress requirements.
/// Require explicit mass column 0, a positive objective scale, and a one-dimensional positive-height box, in metres.
/// The initial height must lie inside that box. Return native solver signals, physical response channels, and separate work counts.
///
/// Positive fixed response scales preserve inclusive residual signs. The residual tolerance is 1e-8 in normalized units.
/// Sequential quadratic programming uses local derivatives and constrained quadratic subproblems; inspect its termination and final checks.
/// The native constrained callback contract preserves positive-infinite model rejection. No finite objective surrogate is introduced.
/// Optional exact reuse (`reuse_last_design`) shares deterministic physical evidence across the objective and residual callbacks.
/// It checks the last design, then every retained response, so a constraint probe reuses the objective probe at the same height.
/// Retain one response per completed physical call so later derivative probes cannot replace the accepted response.
/// Storage grows with actual physical calls. A finite total evaluation budget bounds this storage; unlimited runs have no fixed bound.
/// `final_checked` identifies available final residual evidence. It does not require a second independent physical experiment.
/// Disable reuse for stateful or noisy models. This function adds no model calls after the solver's budgets stop.
pub fn minimize_beam_mass(
    study: BeamPointStudy,
    bounds: &DesignBox,
    initial_height: f64,
    options: &SequentialOptions,
    reuse_last_design: bool,
) -> Result<BeamPointResult> {
    if study.objective_column != 0 || bounds.dimension() != 1 || bounds.lower()[0] <= 0.0 {
        return Err(DesignOptError::InvalidInput(
            "beam mass recipe requires explicit mass column 0 and a positive one-height design box"
                .into(),
        ));
    }
    let mut model = BeamPointModel::new(study, reuse_last_design)?;
    model.observations = Some(Vec::new());
    let shared = RefCell::new(model);
    let optimization = {
        let mut objective =
            |point: ArrayView1<'_, f64>| Ok(shared.borrow_mut().evaluate(point)?.objective);
        let mut residuals =
            |point: ArrayView1<'_, f64>| shared.borrow_mut().evaluate(point)?.constraints();
        // The three performance channels include inactive mass. The separate physical family is empty.
        // The model marks a failed evaluation with positive infinity, so this adapter selects rejection.
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(3, 0, 1e-8)?)?
                .with_rejection();
        sequential_quadratic_programming(
            &mut objective,
            array![initial_height].view(),
            &designopt_point::PointBounds::from(bounds),
            &mut constraints,
            options,
            None,
        )?
    };
    let model = shared.into_inner();
    let final_evaluation = accepted_beam_evaluation(
        model.observations.as_deref().unwrap_or_default(),
        &optimization,
    )?;
    Ok(BeamPointResult {
        optimization,
        final_evaluation,
        work: model.work,
    })
}
