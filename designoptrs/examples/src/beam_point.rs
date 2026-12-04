//! Constrained point optimization of a cantilever beam height, with one model response shared by the
//! objective and the constraint callbacks.
//!
//! A constrained solver calls the objective and the constraints separately, often at the same design.
//! The beam model returns mass, deflection, and stress in one call, so [`BeamPointModel`] can reuse one
//! response for both callbacks. Reuse is exact: it needs bit-equal coordinates, and it is correct only
//! for a deterministic model whose configuration does not change. [`BeamPointWork`] counts the actual
//! model calls apart from the solver callback counts, so the saving stays visible.
//!
//! Fixed response scales turn each requirement into a normalized inequality `response/limit - 1 <= 0`
//! with the inclusive sign of the requirement. The model rejects a nonpositive height with positive
//! infinity, and the constraints keep that rejection: no finite penalty replaces it.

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

/// Fixed physical inputs, the objective response, and the requirement limits of the beam study.
#[derive(Debug, Clone)]
pub struct BeamPointStudy {
    /// Constant material and loading values, in SI units. Default: [`BeamParameters::default`].
    pub parameters: BeamParameters,
    /// Positive constant beam width, in metres. Height is the only solver coordinate. Default: 0.04.
    pub fixed_width: f64,
    /// Zero-based performance response column of the objective: mass=0, deflection=1, stress=2.
    /// Default: 0.
    pub objective_column: usize,
    /// Positive fixed objective scale, in the unit of the selected response. Dividing by it preserves
    /// the minimum of that response. Default: 30 (kilograms).
    pub objective_scale: f64,
    /// Positive maximum tip deflection, in metres. This value also fixes its residual scale.
    /// Default: 0.005.
    pub maximum_deflection: f64,
    /// Positive maximum stress, in pascals. This value also fixes its residual scale. Default: `150e6`.
    pub maximum_stress: f64,
}

impl Default for BeamPointStudy {
    /// Return mass divided by 30 kg as the objective of a 0.04 m wide steel beam with 0.005 m and
    /// 150 MPa limits.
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

/// One beam response with its objective and its requirement inequalities.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamPointEvaluation {
    /// Full physical input `[fixed width, height]`, in metres.
    pub full_design: Array1<f64>,
    /// One-row model response: performance columns are mass, deflection, and stress; no physical columns.
    pub raw_response: MappingResponse,
    /// Selected response divided by the fixed objective scale. Positive infinity is a model rejection.
    pub objective: f64,
    /// Normalized inequalities in response order. Mass has no requirement, so its entry is negative
    /// infinity for a finite response.
    pub performance_residuals: Array1<f64>,
    /// Physical feasibility inequalities. The beam model has none, so this is empty.
    pub physical_residuals: Array1<f64>,
}

impl BeamPointEvaluation {
    /// Return the performance then the physical inequalities, unchanged, as constraint residuals.
    ///
    /// Equality residuals are empty. Positive infinity rejects; negative infinity is an inactive inequality.
    ///
    /// # Errors
    ///
    /// The errors of `ConstraintResiduals::new`.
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

/// Actual model work, counted apart from the solver callback counts.
#[derive(Debug, Clone, Default)]
pub struct BeamPointWork {
    /// Valid one-design requests, including requests served by reuse.
    pub requests: usize,
    /// Actual one-row calls to [`BeamParameters::map`], including responses that reject a design.
    pub physical_rows: usize,
    /// Requests served by reuse: the last design, or a retained response of [`minimize_beam_mass`].
    pub cache_hits: usize,
    /// Accumulated time of successful model calls and conversions, in seconds. Reuse adds no time.
    pub physical_seconds: f64,
}

/// Beam model for the solver callbacks, with optional exact response reuse.
///
/// The configuration cannot change after construction, so a stored response cannot outlive a changed
/// width, load, or requirement.
pub struct BeamPointModel {
    study: BeamPointStudy,
    // Both conversions are checked and expanded once, at construction.
    performance_conversion: PreparedDeficitConversion,
    physical_conversion: PreparedDeficitConversion,
    reuse_last_design: bool,
    last: Option<BeamPointEvaluation>,
    // `minimize_beam_mass` retains actual responses apart from the last-design cache. A standalone
    // model retains no response history. Cache hits never add observations.
    observations: Option<Vec<BeamPointEvaluation>>,
    work: BeamPointWork,
}

impl BeamPointModel {
    /// Bind a study configuration and choose whether to reuse responses.
    ///
    /// `reuse_last_design` enables exact-coordinate reuse. A standalone model reuses only the last
    /// design; inside [`minimize_beam_mass`], reuse also searches every retained response. Disable reuse
    /// when you adapt this recipe to a stateful or noisy model.
    ///
    /// # Errors
    ///
    /// `InvalidInput`, before any model call, for a nonpositive or nonfinite length, modulus, density,
    /// width, scale, or limit, a negative or nonfinite force, and an objective column other than 0, 1,
    /// or 2. The errors of `PreparedDeficitConversion::new`.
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

    /// Evaluate one height, in metres, and return a copy of its objective, model response, and residuals.
    ///
    /// A nonpositive height keeps the positive-infinity rejection of the beam model.
    /// With reuse enabled, an equal height returns a stored response and counts one cache hit.
    /// The last design is checked first; a miss then searches the retained responses, newest first.
    /// Sequential quadratic programming (SQP) sweeps its objective probes before its constraint probes at
    /// the same heights, so the last design alone misses every constraint probe; the retained responses
    /// serve them.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a point that is not one finite coordinate. The errors of
    /// [`BeamParameters::map`] and of the conversions. `Numerical` when a finite response gives a
    /// nonfinite scaled objective.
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
        // A positive-infinity rejection of the model also overrides an inactive limit, such as mass.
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

    /// Return the work counts and time so far, without resetting them.
    pub fn work(&self) -> &BeamPointWork {
        &self.work
    }
}

/// Result of [`minimize_beam_mass`]: the solver result, the matching beam response, and the model work.
pub struct BeamPointResult {
    /// SQP result, with the callback counts and the optional iteration history.
    pub optimization: ConstrainedOptimizationResult,
    /// Retained beam response that matches the accepted point, objective, and residuals, when
    /// `optimization.final_checked` is true. `None` when no retained response matches, or when two
    /// different responses share the accepted height. No extra model call produces it.
    pub final_evaluation: Option<BeamPointEvaluation>,
    /// Actual model work. With reuse, it can be smaller than the sum of the solver callback counts.
    pub work: BeamPointWork,
}

/// Select the retained response that matches the checked accepted point, objective, and residuals, without
/// model calls.
///
/// The match needs exact coordinate and value agreement. Different responses at that height leave the
/// match unavailable. The beam model is deterministic, so repeated identical responses count as one.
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

/// Minimize beam mass over one bounded height with fixed-width deflection and stress requirements.
///
/// `study` must select the mass column 0. `bounds` is a one-dimensional box of positive heights, in
/// metres, and `initial_height` lies inside it. The residual tolerance is `1e-8` in normalized units.
/// SQP uses local derivatives and constrained quadratic subproblems; inspect its termination and final
/// checks. `reuse_last_design` shares responses between the objective and constraint callbacks
/// ([`BeamPointModel::evaluate`]). The function keeps one response per actual model call, so a later
/// derivative probe cannot replace the accepted response. This storage grows with the model calls; a
/// finite evaluation budget bounds it. The function adds no model call after the solver stops.
///
/// # Errors
///
/// `InvalidInput` for an objective column other than 0, a box that is not one-dimensional, or a
/// nonpositive lower bound. The errors of [`BeamPointModel::new`], of the model calls, and of the solver.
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
        // The three performance inequalities include the inactive mass entry; there are no physical ones.
        // The model marks a rejected design with positive infinity, so the constraints keep rejection.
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
