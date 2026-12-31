//! Bilevel integrated system synthesis 2000 (BLISS-2000).
//!
//! A discipline minimizes a weighted sum of its responses under its local
//! constraints. The system chooses these weights, shared designs and targets
//! for incoming responses. It imposes target agreement on models of the
//! optimized responses. A change of local optimum can break a smooth fit.
//! A weighted sum can also miss some Pareto optima.
//!
//! Each round repeats the local solves at the selected point. A prediction
//! miss contracts the move limits. A small step requires both an accurate
//! prediction and a feasible original model to end in success. This check
//! cannot certify stationarity of the original problem.
//!
//! See [Sobieszczanski-Sobieski et al., BLISS 2000](https://ntrs.nasa.gov/citations/20030015489),
//! equations 2 and 5. Sampling and move limits are implementation choices.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::{Session, Values, Vector};
use crate::fitting::{Fitter, Predictor, SurrogateOptions, key};
use crate::scaled_difference;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array2, Axis, Slice, concatenate};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Fit optimized discipline responses for a system search with BLISS-2000.
///
/// All objectives belong to the system. System terms read shared designs
/// and outputs. A discipline reads shared or own designs and incoming targets.
/// Its constraints read shared or own designs and its own outputs.
///
/// Each sample requires a local solve. The default stencil uses
/// `(k + 1)(k + 2)/2` samples for `k` free parameters of each discipline.
/// Leave enough room for a feasible first linearized system step when using
/// sequential quadratic programming. Tight initial limits can prevent that step.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Bliss2000 {
    /// One finite initial weight for all responses or one per output component.
    /// Each discipline requires a nonzero weight. Default `[1]`.
    pub weights: Vec<f64>,
    /// Fraction in [0,1) by which each weight can vary. Default 0.5.
    pub weight_variation: f64,
    /// Positive initial move radius. Targets use output scales. Designs and
    /// weights also account for their initial magnitude. Default 1.
    pub radius: f64,
    /// Primary fitter for normalized parameters. Default quadratic.
    pub fitter: Fitter,
    /// Sampling, validation and proposal accuracy controls.
    pub surrogate: SurrogateOptions,
}

impl Default for Bliss2000 {
    fn default() -> Self {
        Self {
            weights: vec![1.],
            weight_variation: 0.5,
            radius: 1.,
            fitter: Fitter::Quadratic,
            surrogate: SurrogateOptions::default(),
        }
    }
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

fn validate(s: &Session<'_>, method: &Bliss2000) -> Result<Vector> {
    method.fitter.validate()?;
    method.surrogate.validate()?;
    if !method.radius.is_finite()
        || method.radius <= 0.
        || !(0.0..1.0).contains(&method.weight_variation)
    {
        return Err(invalid(
            "Expected a finite positive move radius and a weight variation in [0,1).",
        ));
    }
    let weights = match method.weights.as_slice() {
        [weight] => Vector::from_elem(s.y.len(), *weight),
        values if values.len() == s.y.len() => Vector::from_vec(values.to_vec()),
        _ => {
            return Err(invalid(
                "Provide a single weight or one weight per output component.",
            ));
        }
    };
    if !weights.iter().all(|w| w.is_finite()) {
        return Err(invalid("BLISS-2000 requires finite weights."));
    }
    if s.owners.objectives.iter().any(Option::is_some) {
        return Err(invalid("BLISS-2000 requires system objectives."));
    }
    let allowed = |i: usize, owner: Option<usize>| {
        if i < s.x.len() {
            s.owners.designs[i].is_none() || s.owners.designs[i] == owner
        } else {
            owner.is_none_or(|d| s.p.disciplines[d].outputs.contains(&i))
        }
    };
    for (terms, owners) in [
        (&s.p.objectives, &s.owners.objectives),
        (&s.p.inequalities, &s.owners.inequalities),
        (&s.p.equalities, &s.owners.equalities),
    ] {
        for (t, &owner) in terms.iter().zip(owners) {
            if t.inputs.iter().any(|&i| !allowed(i, owner)) {
                return Err(invalid(
                    "BLISS-2000 term reads a design or output unavailable to its owner.",
                ));
            }
        }
    }
    for (d, discipline) in s.p.disciplines.iter().enumerate() {
        if discipline
            .inputs
            .iter()
            .any(|&i| i < s.x.len() && !allowed(i, Some(d)))
        {
            return Err(invalid(
                "A discipline cannot read a design local to another discipline.",
            ));
        }
        if !s.outputs(d).iter().any(|&j| weights[j] != 0.) {
            return Err(invalid(
                "Each discipline requires a nonzero response weight.",
            ));
        }
    }
    Ok(weights)
}

fn assign(row: &mut Vector, columns: &[usize], values: &Vector) {
    for (&i, &v) in columns.iter().zip(values) {
        row[i] = v;
    }
}

fn local_optimum(s: &mut Session<'_>, d: usize, point: &Vector) -> Result<(Vector, Vector)> {
    let local = s.local(d);
    let outputs = s.outputs(d);
    let shared = s.shared.len();
    let offset = shared + s.coupled.len();
    let mut x = s.x.clone();
    let mut incoming = s.y.clone();
    for (i, &j) in s.shared.iter().enumerate() {
        x[j] = point[i];
    }
    for (i, &j) in s.coupled.iter().enumerate() {
        incoming[j] = point[shared + i];
    }
    let weights = point
        .slice_axis(Axis(0), Slice::from(offset..))
        .select(Axis(0), &outputs);
    let optimum = s.optimize(
        Some(d),
        &x.select(Axis(0), &local),
        &s.p.lower.select(Axis(0), &local),
        &s.p.upper.select(Axis(0), &local),
        &s.p.design_scales.select(Axis(0), &local),
        |s, design| {
            assign(&mut x, &local, design);
            let response = s.response(d, &x, &incoming)?;
            let mut y = incoming.clone();
            assign(&mut y, &outputs, &response);
            let mut values = s.terms(&x, &y, Some(d))?;
            values.cost = weights.dot(&response);
            Ok(values)
        },
    )?;
    assign(&mut x, &local, &optimum);
    Ok((optimum, s.response(d, &x, &incoming)?))
}

struct Model {
    columns: Vec<usize>,
    outputs: Vec<usize>,
    predictor: Predictor,
}

struct Region<'a> {
    center: &'a Vector,
    lower: Vector,
    upper: Vector,
    delta: Vector,
}

impl Region<'_> {
    fn fit(
        &self,
        s: &mut Session<'_>,
        method: &Bliss2000,
        d: usize,
        version: usize,
    ) -> Result<Model> {
        let disc = &s.p.disciplines[d];
        let name = disc.name().to_owned();
        let outputs = s.outputs(d);
        let mut columns: Vec<_> = (0..s.shared.len()).collect();
        for (i, &j) in s.coupled.iter().enumerate() {
            if disc.inputs.contains(&(s.x.len() + j)) {
                columns.push(s.shared.len() + i);
            }
        }
        columns.extend(outputs.iter().map(|j| s.shared.len() + s.coupled.len() + j));
        columns.retain(|&i| self.lower[i] < self.upper[i]);
        let normalize = |b: &Vector| {
            Vector::from_iter(
                columns
                    .iter()
                    .map(|&i| (b[i] - self.center[i]) / self.delta[i]),
            )
        };
        let (samples, count) = method.surrogate.samples(
            &Vector::zeros(columns.len()),
            &normalize(&self.lower),
            &normalize(&self.upper),
            1.,
        )?;
        let mut responses = Array2::zeros((samples.nrows(), outputs.len()));
        let mut seen = HashSet::new();
        s.note(
            &format!("fit:{name}:columns"),
            &columns.iter().map(|&j| j as f64).collect::<Vec<_>>(),
        );
        for (k, row) in samples.rows().into_iter().enumerate() {
            let mut point = self.center.clone();
            for (j, &i) in columns.iter().enumerate() {
                point[i] = (point[i] + self.delta[i] * row[j]).clamp(self.lower[i], self.upper[i]);
            }
            if !seen.insert(key(point.view())) {
                return Err(invalid(
                    "BLISS-2000 sample points coincide at the requested scale.",
                ));
            }
            let (design, response) = local_optimum(s, d, &point)?;
            responses.row_mut(k).assign(&response);
            if k < count {
                s.note(
                    &format!("fit:{name}:physical parameters"),
                    &point.select(Axis(0), &columns).to_vec(),
                );
                s.note(&format!("fit:{name}:normalized parameters"), &row.to_vec());
                s.note(&format!("fit:{name}:local designs"), &design.to_vec());
                s.note(&format!("fit:{name}:responses"), &response.to_vec());
            }
        }
        let (predictor, index) =
            method
                .surrogate
                .select(s, d, version, &method.fitter, &samples, &responses, count)?;
        s.note(
            &format!("fit:{name}:round, training count, validation count, selected fitter"),
            &[
                version as f64,
                count as f64,
                (samples.nrows() - count) as f64,
                index as f64,
            ],
        );
        Ok(Model {
            columns,
            outputs,
            predictor,
        })
    }

    fn system(
        &self,
        s: &mut Session<'_>,
        models: &[Model],
        scales: &Vector,
    ) -> Result<(Vector, Vector, f64)> {
        let mut x = s.x.clone();
        let mut prediction = Vector::zeros(s.y.len());
        let mut evaluate = |s: &mut Session<'_>, point: &Vector| -> Result<Values> {
            for (i, &j) in s.shared.iter().enumerate() {
                x[j] = point[i];
            }
            let parameters = (point - self.center) / &self.delta;
            for m in models {
                let outputs = m
                    .predictor
                    .predict(&parameters.select(Axis(0), &m.columns))?;
                assign(&mut prediction, &m.outputs, &outputs);
            }
            let mut system = s.terms(&x, &prediction, None)?;
            let agreement = Vector::from_iter(s.coupled.iter().enumerate().map(|(i, &j)| {
                scaled_difference(
                    point[s.shared.len() + i],
                    prediction[j],
                    s.p.output_scales[j],
                )
            }));
            system.equalities = concatenate![Axis(0), system.equalities, agreement];
            Ok(system)
        };
        let point = s.optimize(
            None,
            self.center,
            &self.lower,
            &self.upper,
            scales,
            &mut evaluate,
        )?;
        let cost = evaluate(s, &point)?.cost;
        Ok((point, prediction, cost))
    }
}

pub(crate) fn run(s: &mut Session<'_>, method: &Bliss2000) -> Result<()> {
    let weights = validate(s, method)?;
    let pack = |x: &Vector, y: &Vector, w: &Vector| {
        concatenate![
            Axis(0),
            x.select(Axis(0), &s.shared),
            y.select(Axis(0), &s.coupled),
            w.view()
        ]
    };
    let mut center = pack(&s.x, &s.y, &weights);
    let span = weights.mapv(|w| method.weight_variation * w.abs());
    let lower = pack(&s.p.lower, &s.p.output_lower, &(&weights - &span));
    let upper = pack(&s.p.upper, &s.p.output_upper, &(&weights + &span));
    if center
        .iter()
        .enumerate()
        .any(|(i, x)| !(lower[i]..=upper[i]).contains(x))
    {
        return Err(invalid(
            "The starting targets must satisfy the output bounds.",
        ));
    }
    let mut scales = center.mapv(|v| v.abs().max(1.));
    for (i, &j) in s.shared.iter().enumerate() {
        scales[i] = s.p.design_scales[j].max(s.x[j].abs());
    }
    let shared = s.shared.len();
    let offset = shared + s.coupled.len();
    for (i, &j) in s.coupled.iter().enumerate() {
        scales[shared + i] = s.p.output_scales[j];
    }
    let mut radius = method.radius;
    let tolerance = method.surrogate.prediction_tolerance.unwrap_or(s.tolerance);
    for version in 1..=s.options.max_iterations {
        let delta = &scales * radius;
        let lo = Vector::from_shape_fn(center.len(), |i| lower[i].max(center[i] - delta[i]));
        let hi = Vector::from_shape_fn(center.len(), |i| upper[i].min(center[i] + delta[i]));
        if delta.iter().enumerate().any(|(i, &r)| {
            !r.is_finite()
                || r <= 0.
                || !lo[i].is_finite()
                || !hi[i].is_finite()
                || (lo[i] == hi[i] && lower[i] != upper[i])
        }) {
            return Err(invalid("Move limits exceed floating-point resolution."));
        }
        let region = Region {
            center: &center,
            lower: lo,
            upper: hi,
            delta,
        };
        let models = (0..s.p.disciplines.len())
            .map(|d| region.fit(s, method, d, version))
            .collect::<Result<Vec<_>>>()?;
        let (point, prediction, cost) = region.system(s, &models, &scales)?;

        // Repeat the local solves at the selected system parameters.
        let mut x = s.x.clone();
        let mut y = s.y.clone();
        for (i, &j) in s.shared.iter().enumerate() {
            x[j] = point[i];
        }
        for (d, model) in models.iter().enumerate() {
            let (design, response) = local_optimum(s, d, &point)?;
            assign(&mut x, &s.local(d), &design);
            assign(&mut y, &model.outputs, &response);
        }
        let error = prediction
            .iter()
            .enumerate()
            .map(|(i, &v)| scaled_difference(v, y[i], s.p.output_scales[i]).abs())
            .fold(0., f64::max);
        let system_step = point
            .iter()
            .enumerate()
            .map(|(i, &v)| scaled_difference(v, center[i], scales[i]).abs());
        let design_step = x.iter().enumerate().map(|(i, &v)| {
            scaled_difference(v, s.x[i], s.p.design_scales[i].max(s.x[i].abs())).abs()
        });
        let step = system_step.chain(design_step).fold(0., f64::max);
        let next = if error > tolerance {
            radius * method.surrogate.contraction
        } else {
            radius
        };
        s.note("BLISS-2000 predicted cost", &[cost]);
        s.note("BLISS-2000 predictions", &prediction.to_vec());
        s.note("BLISS-2000 verified responses", &y.to_vec());
        s.note(
            "BLISS-2000 weights",
            &point.slice_axis(Axis(0), Slice::from(offset..)).to_vec(),
        );
        s.note(
            "BLISS-2000 targets",
            &point
                .slice_axis(Axis(0), Slice::from(shared..offset))
                .to_vec(),
        );
        s.note(
            "BLISS-2000 error, tolerance, radius, next radius",
            &[error, tolerance, radius, next],
        );

        // Preserve the optimizer's targets. The session checks them against
        // the original responses before computing the cost and constraints.
        for (i, &j) in s.coupled.iter().enumerate() {
            y[j] = point[shared + i];
        }
        let feasible = s.check(&x, &y, step, 0.)?;
        if feasible && error <= tolerance && step <= s.options.step_tolerance {
            return s.stop("converged");
        }
        center = point;
        radius = next;
    }
    s.stop("max_iterations")
}
