//! Concurrent subspace optimization (CSSO) with fitted discipline responses.
//!
//! Each sweep samples the coupled model near the current design. The local
//! searches share one frozen set of fits. Each search keeps its own discipline
//! exact and replaces its peers by fits. The local optima supply new training
//! points. The system then optimizes all designs with refitted models.
//!
//! Exact analyses check the system proposal. Small steps and accurate responses
//! do not certify stationarity. Poor extrapolation can prevent even the fitted
//! feedback equations from converging. See Martins and Lambe, *Multidisciplinary
//! Design Optimization: A Survey of Architectures*, Algorithm 2.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::analysis::analyze_with_models;
use crate::coordination::{Session, Vector};
use crate::fitting::{Fitter, Predictor, SurrogateOptions};
use crate::{Differentiation, HistoryOptions, Work, scaled_difference};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array2, Axis, Slice};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Choose the sampling and movement controls for concurrent subspace optimization.
///
/// The method requires deterministic responses. It fits each discipline in
/// physical input coordinates. Fitted feedback uses serial evaluations and
/// requires numerical derivatives when using Newton's method.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Csso {
    /// Primary discipline fitter. Defaults to a full quadratic.
    pub fitter: Fitter,
    /// Positive finite spacing in design scale units. Defaults to 0.25.
    pub step: f64,
    /// Sampling, validation and prediction controls.
    pub surrogate: SurrogateOptions,
    /// Bound each design displacement by the spacing. Defaults to false.
    /// This reduces extrapolation but can exclude feasible designs.
    pub limit_search: bool,
}

impl Default for Csso {
    fn default() -> Self {
        Self {
            fitter: Fitter::Quadratic,
            step: 0.25,
            surrogate: SurrogateOptions::default(),
            limit_search: false,
        }
    }
}

fn fit(
    session: &mut Session<'_>,
    method: &Csso,
    samples: &[Vector],
    validation: &[Vector],
    version: usize,
) -> Result<Vec<Predictor>> {
    let count = samples.len();
    let mut rows = Array2::zeros((count + validation.len(), samples[0].len()));
    for (mut dest, row) in rows
        .rows_mut()
        .into_iter()
        .zip(samples.iter().chain(validation))
    {
        dest.assign(row);
    }
    session.note(
        "CSSO fit version, training count, validation count",
        &[version as f64, count as f64, validation.len() as f64],
    );
    session.note("CSSO coupled samples", rows.as_slice().unwrap());
    let mut models = Vec::new();
    let mut selected = Vec::new();
    for (d, discipline) in session.p.disciplines.iter().enumerate() {
        let inputs = rows.select(Axis(1), &discipline.inputs);
        let responses = rows.select(Axis(1), &discipline.outputs);
        let (predictor, index) = method.surrogate.select(
            session,
            d,
            version,
            &method.fitter,
            &inputs,
            &responses,
            count,
        )?;
        models.push(predictor);
        selected.push(index as f64);
    }
    session.note("CSSO selected fitters", &selected);
    Ok(models)
}

/// Evaluate one proposed design in a local or system approximation.
fn approximate(
    session: &mut Session<'_>,
    models: &[Predictor],
    seed: &Vector,
    exact: Option<usize>,
    x: &Vector,
    predictions: &mut usize,
) -> Result<Vector> {
    let problem = session.p;
    let nx = x.len();
    // Only the exact discipline consumes rows in the shared work ledger.
    let mut options = session.options.analysis;
    options.workers = 1;
    let mut evaluate = |d: usize, values: &Array2<f64>| -> Result<Array2<f64>> {
        let discipline = &problem.disciplines[d];
        if exact == Some(d) {
            let mut local = Vector::zeros(values.nrows());
            let output =
                problem.evaluate_discipline(d, values.view(), &mut session.work, &mut local)?;
            if discipline.residual_only {
                session.note("CSSO local residual", local.as_slice().unwrap());
            }
            return Ok(output);
        }
        let mut output = Array2::zeros((values.nrows(), discipline.outputs.len()));
        for (row, mut response) in values.rows().into_iter().zip(output.rows_mut()) {
            *predictions += 1;
            let u = row.select(Axis(0), &discipline.inputs);
            response.assign(&models[d].predict(&u)?);
        }
        Ok(output)
    };
    let result = analyze_with_models(
        problem,
        x.view().insert_axis(Axis(0)),
        seed.view(),
        &options,
        &HistoryOptions {
            retain_sweeps: false,
            ..Default::default()
        },
        &mut Work::new(problem, None),
        Some(&mut evaluate),
    )?;
    if !result.converged[0] {
        session.note("CSSO failed approximation", x.as_slice().unwrap());
        session.note("CSSO feedback error", &[result.scaled_error[0]]);
        return Err(session.fail("analysis_failed"));
    }
    Ok(result
        .values
        .row(0)
        .slice_axis(Axis(0), Slice::from(nx..))
        .to_owned())
}

/// Use the same design origin for each independent optimization.
fn search(
    session: &mut Session<'_>,
    models: &[Predictor],
    seed: &Vector,
    exact: Option<usize>,
    radius: Option<f64>,
) -> Result<Vector> {
    let p = session.p;
    let free: Vec<_> = (0..session.x.len())
        .filter(|&i| {
            p.lower[i] < p.upper[i]
                && (exact.is_none()
                    || session.owners.designs[i].is_none()
                    || session.owners.designs[i] == exact)
        })
        .collect();
    let start = session.x.select(Axis(0), &free);
    let mut lower = p.lower.select(Axis(0), &free);
    let mut upper = p.upper.select(Axis(0), &free);
    let scales = p.design_scales.select(Axis(0), &free);
    if let Some(step) = radius {
        for j in 0..free.len() {
            lower[j] = lower[j].max(start[j] - step * scales[j]);
            upper[j] = upper[j].min(start[j] + step * scales[j]);
        }
    }
    let origin = session.x.clone();
    let expand = |v: &Vector| {
        let mut x = origin.clone();
        for (&i, &value) in free.iter().zip(v) {
            x[i] = value;
        }
        x
    };
    let mut predictions = 0;
    let optimum = session.optimize(exact, &start, &lower, &upper, &scales, |s, v| {
        let x = expand(v);
        let y = approximate(s, models, seed, exact, &x, &mut predictions)?;
        s.all_terms(&x, &y)
    });
    let prediction = optimum.and_then(|point| {
        let x = expand(&point);
        let y = approximate(session, models, seed, exact, &x, &mut predictions)?;
        Ok(concatenate(&x, &y))
    });
    let source = exact.map_or_else(
        || "system".to_string(),
        |d| format!("local {}", p.disciplines[d].name),
    );
    session.note(
        &format!("CSSO {source} predicted rows"),
        &[predictions as f64],
    );
    let row = prediction?;
    session.note(
        &format!("CSSO {source} prediction"),
        row.as_slice().unwrap(),
    );
    Ok(row)
}

fn concatenate(x: &Vector, y: &Vector) -> Vector {
    ndarray::concatenate![Axis(0), x.view(), y.view()]
}

pub(crate) fn run(session: &mut Session<'_>, method: &Csso) -> Result<()> {
    method.fitter.validate()?;
    method.surrogate.validate()?;
    if !method.step.is_finite() || method.step <= 0. {
        return Err(DesignOptError::InvalidInput(
            "CSSO step must be positive and finite.".into(),
        ));
    }
    let p = session.p;
    if session.options.analysis.differentiation == Differentiation::Analytical {
        return Err(DesignOptError::InvalidInput(
            "CSSO fitted feedback requires numerical Newton derivatives.".into(),
        ));
    }
    let nx = session.x.len();
    let free: Vec<_> = (0..nx).filter(|&i| p.lower[i] < p.upper[i]).collect();
    let scales = p.design_scales.select(Axis(0), &free);
    let lower = p.lower.select(Axis(0), &free) / &scales;
    let upper = p.upper.select(Axis(0), &free) / &scales;
    let mut spacing = method.step;
    let tolerance = method
        .surrogate
        .prediction_tolerance
        .unwrap_or(session.tolerance);

    for sweep in 1..=session.options.max_iterations {
        let center = session.x.select(Axis(0), &free) / &scales;
        let (stencil, count) = method.surrogate.samples(&center, &lower, &upper, spacing)?;
        let mut samples = Vec::with_capacity(stencil.nrows());
        let mut seen = HashSet::new();
        let initial = session.y.clone();
        for (index, row) in stencil.rows().into_iter().enumerate() {
            let mut x = session.x.clone();
            if index > 0 {
                for (j, &i) in free.iter().enumerate() {
                    x[i] = (row[j] * scales[j]).clamp(p.lower[i], p.upper[i]);
                }
            }
            let key: Vec<_> = x
                .iter()
                .map(|&v| if v == 0. { 0 } else { v.to_bits() })
                .collect();
            if !seen.insert(key) {
                return Err(DesignOptError::InvalidInput(
                    "CSSO samples coincide at this numerical scale.".into(),
                ));
            }
            let y = session.analyze(&x, &initial)?;
            samples.push(concatenate(&x, &y));
        }
        let mut validation = samples.split_off(count);
        let seed = samples[0].slice_axis(Axis(0), Slice::from(nx..)).to_owned();
        let models = fit(session, method, &samples, &validation, 2 * sweep - 1)?;

        // Freeze the first fit until every local optimization has finished.
        let radius = method.limit_search.then_some(spacing);
        let mut proposals = Vec::new();
        for d in 0..p.disciplines.len() {
            proposals.push(search(session, &models, &seed, Some(d), radius)?);
        }
        for proposal in proposals {
            let x = proposal.slice_axis(Axis(0), Slice::from(..nx)).to_owned();
            let y = session.analyze(&x, &seed)?;
            samples.push(concatenate(&x, &y));
            validation.retain(|v| v.slice_axis(Axis(0), Slice::from(..nx)) != x);
        }

        let models = fit(session, method, &samples, &validation, 2 * sweep)?;
        let proposal = search(session, &models, &seed, None, radius)?;
        let x = proposal.slice_axis(Axis(0), Slice::from(..nx)).to_owned();
        let predicted = proposal.slice_axis(Axis(0), Slice::from(nx..)).to_owned();
        let estimate = session.all_terms(&x, &predicted)?;
        let verified = session.analyze(&x, &seed)?;
        let error = predicted
            .iter()
            .enumerate()
            .map(|(i, &y)| scaled_difference(y, verified[i], p.output_scales[i]).abs())
            .fold(0., f64::max);
        let change = x
            .iter()
            .enumerate()
            .map(|(i, &v)| scaled_difference(v, session.x[i], p.design_scales[i]).abs())
            .fold(0., f64::max);
        let next = if error > tolerance {
            spacing * method.surrogate.contraction
        } else {
            spacing
        };
        session.note("CSSO predicted cost", &[estimate.cost]);
        session.note("CSSO prediction error, tolerance", &[error, tolerance]);
        session.note("CSSO spacing, next spacing", &[spacing, next]);
        let feasible = session.check(&x, &verified, change, 0.)?;
        if feasible && error <= tolerance && change <= session.options.step_tolerance {
            return session.stop("converged");
        }
        spacing = next;
    }
    session.stop("max_iterations")
}
