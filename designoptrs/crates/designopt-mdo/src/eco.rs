//! Enhanced collaborative optimization (ECO).
//!
//! A discipline first minimizes the sum of nonnegative slacks that make its
//! requirements feasible. Differentiating the optimized residuals gives
//! a linear model for other disciplines. Each discipline then minimizes a
//! quadratic model of the system cost subject to its own requirements and
//! elastic peer models. Averaging the proposals solves the separable system
//! least-squares problem. All proposals use the same incoming targets.
//!
//! The default follows Martins and Lambe (2013), Algorithm 4. The response
//! copy option follows Roth and Kroo (2008), doi:10.2514/6.2008-5841.
//! Finite penalties may leave incompatible copies. A fixed point that passes
//! verification need not be a minimum of the original coupled system.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::*;
use crate::{optimal_sensitivity, scaled_difference};
use designopt_core::{DesignOptError, Result};
use designopt_point::{
    CoordinateControl, PointBounds, differentiation::finite_difference_jacobian,
    finite_difference_gradient_and_hessian,
};
use ndarray::{Array2, ArrayView1, Axis, Slice};
use serde::{Deserialize, Serialize};

/// Derivative of the optimized local feasibility problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EcoSensitivity {
    /// Resolve at each probe. A nonunique optimum can change branches.
    #[default]
    Reoptimize,
    /// Differentiate the Karush-Kuhn-Tucker equations at a regular optimum.
    /// This requires two-sided parameter probes. Bound multipliers refer to scaled coordinates.
    Kkt,
}

/// Enhanced collaborative optimization for system cost and local inequalities.
///
/// Supply at least two disciplines and one shared design. A discipline may
/// only read shared designs and its own local designs. Pass a local design
/// to the system cost through a response. Start all responses inside bounds.
///
/// The history stores the quadratic cost model in shared design and output order.
/// Each discipline's feasibility record lists local designs, inequality slacks,
/// then positive and negative response slacks. Optimized slopes use row-major
/// order, with local design rows before residual rows. The columns follow the
/// shared designs, then the responses when [Self::model_couplings] is enabled.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Eco {
    /// Positive finite weight on squared changes in scaled copy coordinates. Default 0.1.
    pub consistency_weight: f64,
    /// Positive finite cost per unit of peer violation. Default 10.
    pub elastic_weight: f64,
    /// Optimized constraint slope calculation. Default reoptimization.
    pub sensitivity: EcoSensitivity,
    /// Positive finite relative step for the cost and constraint models. Default 1e-4.
    pub difference_step: f64,
    /// Optimize local copies of all responses and include their equations
    /// in peer models. This requires local solvers that support equality
    /// constraints. It can improve agreement at higher cost. Default false.
    pub model_couplings: bool,
}

impl Default for Eco {
    fn default() -> Self {
        Self {
            consistency_weight: 0.1,
            elastic_weight: 10.,
            sensitivity: EcoSensitivity::Reoptimize,
            difference_step: 1e-4,
            model_couplings: false,
        }
    }
}

fn validate(s: &Session<'_>, method: &Eco) -> Result<()> {
    let bad = |message: &str| DesignOptError::InvalidInput(message.into());
    if [
        method.consistency_weight,
        method.elastic_weight,
        method.difference_step,
    ]
    .iter()
    .any(|w| !w.is_finite() || *w <= 0.)
    {
        return Err(bad(
            "ECO weights and difference step must be positive and finite.",
        ));
    }
    let p = s.p;
    if p.disciplines.len() < 2 || s.shared.is_empty() {
        return Err(bad(
            "ECO needs two or more disciplines and a shared design.",
        ));
    }
    if p.objectives.is_empty()
        || s.owners.objectives.iter().any(Option::is_some)
        || !p.equalities.is_empty()
        || s.owners.inequalities.iter().any(Option::is_none)
    {
        return Err(bad(
            "ECO requires system objectives and only local inequalities.",
        ));
    }
    let check = |columns: &[usize], owner: Option<usize>| -> Result<()> {
        for &c in columns {
            if let Some(Some(i)) = s.owners.designs.get(c)
                && Some(*i) != owner
            {
                return Err(bad("An ECO local design can only be read by its owner."));
            }
        }
        Ok(())
    };
    for (i, d) in p.disciplines.iter().enumerate() {
        check(&d.inputs, Some(i))?;
    }
    for t in &p.objectives {
        check(&t.inputs, None)?;
    }
    for (t, &owner) in p.inequalities.iter().zip(&s.owners.inequalities) {
        check(&t.inputs, owner)?;
    }
    if s.y
        .iter()
        .enumerate()
        .any(|(i, x)| !(p.output_lower[i]..=p.output_upper[i]).contains(x))
    {
        return Err(bad("ECO needs initial targets within output bounds."));
    }
    Ok(())
}

fn join(a: &Vector, b: &Vector) -> Vector {
    Vector::from_iter(a.iter().chain(b).copied())
}

fn part(v: &Vector, from: usize, to: usize) -> Vector {
    v.slice_axis(Axis(0), Slice::from(from..to)).to_owned()
}

fn put(dest: &mut Vector, indices: &[usize], v: &Vector) {
    for (&i, &a) in indices.iter().zip(v) {
        dest[i] = a;
    }
}

/// Parameters are the shared designs followed by optional response copies.
struct Parameters {
    center: Vector,
    lower: Vector,
    upper: Vector,
    units: Vector,
}

impl Parameters {
    fn new(s: &Session<'_>, responses: bool) -> Self {
        let collect = |x: &Vector, y: &Vector| {
            let shared = x.select(Axis(0), &s.shared);
            if responses { join(&shared, y) } else { shared }
        };
        Self {
            center: collect(&s.x, &s.y),
            lower: collect(&s.p.lower, &s.p.output_lower),
            upper: collect(&s.p.upper, &s.p.output_upper),
            units: collect(&s.p.design_scales, &s.p.output_scales),
        }
    }
}

/// A nonnegative elastic variable relaxes each inequality independently.
struct Feasibility {
    discipline: usize,
    local: Vec<usize>,
    outputs: Vec<usize>,
    equations: usize,
    lower: Vector,
    upper: Vector,
    units: Vector,
}

impl Feasibility {
    fn new(s: &Session<'_>, d: usize, copies: bool) -> Self {
        let local = s.local(d);
        let outputs = s.outputs(d);
        let inequalities =
            s.p.inequalities
                .iter()
                .zip(&s.owners.inequalities)
                .filter_map(|(t, &owner)| (owner == Some(d)).then_some(t.width))
                .sum::<usize>();
        let equations = if copies { outputs.len() } else { 0 };
        let count = inequalities + 2 * equations;
        let lower = join(&s.p.lower.select(Axis(0), &local), &Vector::zeros(count));
        let upper = join(
            &s.p.upper.select(Axis(0), &local),
            &Vector::from_elem(count, f64::INFINITY),
        );
        let units = join(
            &s.p.design_scales.select(Axis(0), &local),
            &Vector::ones(count),
        );
        Self {
            discipline: d,
            local,
            outputs,
            equations,
            lower,
            upper,
            units,
        }
    }

    fn constraints(&self, s: &mut Session<'_>, u: &Vector, p: &Vector) -> Result<Vector> {
        let mut x = s.x.clone();
        put(&mut x, &s.shared, p);
        put(&mut x, &self.local, u);
        let copies = p.len() > s.shared.len();
        let mut y = if copies {
            part(p, s.shared.len(), p.len())
        } else {
            s.y.clone()
        };
        let response = s.response(self.discipline, &x, &y)?;
        put(&mut y, &self.outputs, &response);
        let own = s.terms(&x, &y, Some(self.discipline))?.inequalities;
        if !copies {
            return Ok(own);
        }
        let error = Vector::from_iter(
            self.outputs
                .iter()
                .map(|&i| scaled_difference(y[i], p[s.shared.len() + i], s.p.output_scales[i])),
        );
        Ok(join(&own, &join(&error, &(-&error))))
    }

    fn evaluate(&self, s: &mut Session<'_>, z: &Vector, p: &Vector) -> Result<Values> {
        let slack = part(z, self.local.len(), z.len());
        let residual = self.constraints(s, z, p)?;
        let mut values = Values::cost(slack.sum());
        relax(&mut values, &residual, &slack, self.equations);
        Ok(values)
    }

    fn solve(&self, s: &mut Session<'_>, u: &Vector, p: &Vector) -> Result<Vector> {
        let required = self.constraints(s, u, p)?.mapv(|v| v.max(0.));
        let start = join(u, &required);
        if self.local.is_empty() {
            return Ok(start);
        }
        s.optimize(
            Some(self.discipline),
            &start,
            &self.lower,
            &self.upper,
            &self.units,
            |s, z| self.evaluate(s, z, p),
        )
    }
}

/// Split a response gap into positive and negative parts. Two inequalities
/// with separate slacks would give redundant active constraints at zero gap.
fn relax(values: &mut Values, residual: &Vector, slack: &Vector, equations: usize) {
    let n = slack.len() - 2 * equations;
    let k = n + equations;
    values.inequalities = join(
        &values.inequalities,
        &(part(residual, 0, n) - part(slack, 0, n)),
    );
    if equations != 0 {
        let gap = part(residual, n, k) - part(slack, n, k) + part(slack, k, slack.len());
        values.equalities = join(&values.equalities, &gap);
    }
}

struct Model {
    equations: usize,
    local: Vector,
    slack: Vector,
    residual: Vector,
    slope: Array2<f64>,
}

fn peer_model(s: &mut Session<'_>, d: usize, params: &Parameters, method: &Eco) -> Result<Model> {
    let f = Feasibility::new(s, d, method.model_couplings);
    let initial = s.x.select(Axis(0), &f.local);
    let p = &params.center;
    let n = initial.len();
    if f.lower.len() == n {
        return Ok(Model {
            equations: 0,
            local: initial,
            slack: Vector::zeros(0),
            residual: Vector::zeros(0),
            slope: Array2::zeros((0, p.len())),
        });
    }
    let optimum = f.solve(s, &initial, p)?;
    let local = part(&optimum, 0, n);
    let slack = part(&optimum, n, optimum.len());
    let residual = f.constraints(s, &local, p)?;
    s.note(&format!("feasibility:{d}"), &optimum.to_vec());
    s.note(&format!("residual:{d}"), &residual.to_vec());
    let kkt = if n > 0 && method.sensitivity == EcoSensitivity::Kkt {
        let mut callback_failed = false;
        let tolerance = s.tolerance;
        let result = optimal_sensitivity(
            |z, q| {
                let value = f.evaluate(s, &(z * &f.units), &(q * &params.units));
                callback_failed = value.is_err();
                value
            },
            &(&optimum / &f.units),
            &(p / &params.units),
            (&(&f.lower / &f.units), &(&f.upper / &f.units)),
            tolerance,
            method.difference_step,
        );
        let derivative = match result {
            Ok(data) => data,
            Err(error) if callback_failed => return Err(error),
            Err(_) => return Err(s.fail("sensitivity_unavailable")),
        };
        s.note(
            &format!("kkt_condition:{d}"),
            &[derivative.condition_number],
        );
        s.note(
            &format!("kkt_multipliers:{d}"),
            &derivative.multipliers.to_vec(),
        );
        Some(
            derivative
                .dx_dp
                .slice_axis(Axis(0), Slice::from(..n))
                .to_owned(),
        )
    } else {
        None
    };

    let bounds = PointBounds::new(params.lower.clone(), params.upper.clone())?;
    let center = join(&local, &residual);
    let slopes = finite_difference_jacobian(
        &mut |q: ArrayView1<'_, f64>| {
            let u = if n == 0 {
                local.clone()
            } else if let Some(dx) = &kkt {
                &local
                    + dx.dot(&((&q - p) / &params.units))
                        * f.units.slice_axis(Axis(0), Slice::from(..n))
            } else {
                part(&f.solve(s, &local, &q.to_owned())?, 0, n)
            };
            let r = f.constraints(s, &u, &q.to_owned())?;
            Ok(join(&u, &r))
        },
        p.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(method.difference_step),
        &CoordinateControl::PerCoordinate(params.units.clone()),
        Some(center.view()),
    )?;
    s.note(
        &format!("optimized_slopes:{d}"),
        &slopes.iter().copied().collect::<Vec<_>>(),
    );
    Ok(Model {
        equations: f.equations,
        local,
        slack,
        residual,
        slope: slopes.slice_axis(Axis(0), Slice::from(n..)).to_owned(),
    })
}

struct Cost {
    value: f64,
    gradient: Vector,
    hessian: Array2<f64>,
    units: Vector,
}

fn quadratic(s: &mut Session<'_>, method: &Eco) -> Result<Cost> {
    let p = Parameters::new(s, true);
    let bounds = PointBounds::new(p.lower, p.upper)?;
    let value = s.terms(&s.x, &s.y, None)?.cost;
    let (gradient, hessian) = finite_difference_gradient_and_hessian(
        &mut |z: ArrayView1<'_, f64>| {
            let mut x = s.x.clone();
            let z = z.to_owned();
            put(&mut x, &s.shared, &z);
            Ok(s.terms(&x, &part(&z, s.shared.len(), z.len()), None)?.cost)
        },
        p.center.view(),
        Some(&bounds),
        &CoordinateControl::Scalar(method.difference_step),
        &CoordinateControl::PerCoordinate(p.units.clone()),
        Some(value),
    )?;
    s.note("reference", &p.center.to_vec());
    s.note("reference_cost", &[value]);
    s.note("cost_gradient", &gradient.to_vec());
    s.note("cost_hessian", &hessian.iter().copied().collect::<Vec<_>>());
    Ok(Cost {
        value,
        gradient,
        hessian,
        units: p.units,
    })
}

struct Proposal {
    design: Vector,
    response: Vector,
    slack: Vector,
}

/// Each discipline obeys its own requirements and pays for predicted peer violations.
fn propose(
    s: &mut Session<'_>,
    d: usize,
    models: &[Model],
    cost: &Cost,
    method: &Eco,
) -> Result<Proposal> {
    let local = s.local(d);
    let shared = s.shared.len();
    let outputs = s.outputs(d);
    let designs = [s.shared.as_slice(), &local].concat();
    // Start near the exact output equations. Each peer model must be
    // evaluated at these copies to recover feasible initial slacks.
    let mut y0 = s.y.clone();
    if method.model_couplings {
        let mut x = s.x.clone();
        put(&mut x, &local, &models[d].local);
        let response = s.response(d, &x, &y0)?;
        for (&i, &v) in outputs.iter().zip(&response) {
            y0[i] = v.clamp(s.p.output_lower[i], s.p.output_upper[i]);
        }
    }
    let mut peer_slack = Vec::new();
    for (peer, m) in models.iter().enumerate() {
        if peer == d {
            continue;
        }
        if method.model_couplings {
            let step = join(&Vector::zeros(shared), &(&y0 - &s.y));
            let linear = &m.residual + m.slope.dot(&step);
            peer_slack.extend(linear.iter().map(|r| r.max(0.)));
        } else {
            peer_slack.extend(m.slack.iter().copied());
        }
    }
    let peer_slack = Vector::from(peer_slack);
    let copy_values = |v: &Vector, y: &Vector| {
        if method.model_couplings {
            join(v, y)
        } else {
            v.clone()
        }
    };
    let initial = copy_values(
        &join(&s.x.select(Axis(0), &s.shared), &models[d].local),
        &y0,
    );
    let offset = initial.len();
    let start = join(&initial, &peer_slack);
    let lower = join(
        &copy_values(&s.p.lower.select(Axis(0), &designs), &s.p.output_lower),
        &Vector::zeros(peer_slack.len()),
    );
    let upper = join(
        &copy_values(&s.p.upper.select(Axis(0), &designs), &s.p.output_upper),
        &Vector::from_elem(peer_slack.len(), f64::INFINITY),
    );
    let units = join(
        &copy_values(
            &s.p.design_scales.select(Axis(0), &designs),
            &s.p.output_scales,
        ),
        &Vector::ones(peer_slack.len()),
    );

    let best = s.optimize(Some(d), &start, &lower, &upper, &units, |s, z| {
        let mut x = s.x.clone();
        put(&mut x, &designs, z);
        let mut y = if method.model_couplings {
            part(z, designs.len(), offset)
        } else {
            s.y.clone()
        };
        let response = s.response(d, &x, &y)?;
        let mut evaluated = y.clone();
        put(&mut evaluated, &outputs, &response);
        let own = s.terms(&x, &evaluated, Some(d))?;
        let equations = if method.model_couplings {
            Vector::from_iter(
                outputs
                    .iter()
                    .map(|&i| scaled_difference(evaluated[i], y[i], s.p.output_scales[i])),
            )
        } else {
            y = evaluated;
            Vector::zeros(0)
        };

        let delta = part(z, 0, shared) - s.x.select(Axis(0), &s.shared);
        let step = join(&delta, &(&y - &s.y));
        let scaled = &step / &cost.units;
        let predicted =
            cost.value + cost.gradient.dot(&step) + 0.5 * step.dot(&cost.hessian.dot(&step));
        let slack = part(z, offset, z.len());
        let penalty =
            method.consistency_weight * scaled.dot(&scaled) + method.elastic_weight * slack.sum();
        let movement = if method.model_couplings {
            &step
        } else {
            &delta
        };
        let mut values = Values {
            cost: predicted + penalty,
            inequalities: own.inequalities,
            equalities: equations,
        };
        let mut i = 0;
        for (peer, m) in models.iter().enumerate() {
            if peer != d {
                let linear = &m.residual + m.slope.dot(movement);
                relax(
                    &mut values,
                    &linear,
                    &part(&slack, i, i + m.slack.len()),
                    m.equations,
                );
                i += m.slack.len();
            }
        }
        Ok(values)
    })?;
    let mut design = s.x.clone();
    put(&mut design, &designs, &best);
    let response = if method.model_couplings {
        part(&best, designs.len(), offset)
    } else {
        s.response(d, &design, &s.y.clone())?
    };
    let slack = part(&best, offset, best.len());
    s.note(&format!("copy:{d}"), &design.to_vec());
    s.note(&format!("response:{d}"), &response.to_vec());
    s.note(&format!("peer_slack:{d}"), &slack.to_vec());
    Ok(Proposal {
        design,
        response,
        slack,
    })
}

/// The bounded least-squares consensus is the projection of the mean.
fn project(values: impl Iterator<Item = f64>, count: usize, lo: f64, hi: f64) -> f64 {
    values.map(|v| v / count as f64).sum::<f64>().clamp(lo, hi)
}

pub(crate) fn run(s: &mut Session<'_>, method: &Eco) -> Result<()> {
    validate(s, method)?;
    let count = s.p.disciplines.len();
    for _ in 0..s.options.max_iterations {
        let parameters = Parameters::new(s, method.model_couplings);
        let models = (0..count)
            .map(|d| peer_model(s, d, &parameters, method))
            .collect::<Result<Vec<_>>>()?;
        let cost = quadratic(s, method)?;
        let proposals = (0..count)
            .map(|d| propose(s, d, &models, &cost, method))
            .collect::<Result<Vec<_>>>()?;

        let mut x = s.x.clone();
        let mut y = s.y.clone();
        for &i in &s.shared {
            x[i] = project(
                proposals.iter().map(|z| z.design[i]),
                count,
                s.p.lower[i],
                s.p.upper[i],
            );
        }
        if method.model_couplings {
            for i in 0..y.len() {
                y[i] = project(
                    proposals.iter().map(|z| z.response[i]),
                    count,
                    s.p.output_lower[i],
                    s.p.output_upper[i],
                );
            }
        }

        let mut mismatch = Vec::new();
        let mut peer_elastic = 0.;
        for (d, z) in proposals.iter().enumerate() {
            for i in s.local(d) {
                x[i] = z.design[i];
            }
            for &i in &s.shared {
                mismatch.push(scaled_difference(z.design[i], x[i], s.p.design_scales[i]));
            }
            if method.model_couplings {
                for i in 0..y.len() {
                    mismatch.push(scaled_difference(y[i], z.response[i], s.p.output_scales[i]));
                }
            } else {
                // In the survey formulation only the producer proposes each response.
                for (j, i) in s.outputs(d).into_iter().enumerate() {
                    y[i] = z.response[j].clamp(s.p.output_lower[i], s.p.output_upper[i]);
                    mismatch.push(scaled_difference(y[i], z.response[j], s.p.output_scales[i]));
                }
            }
            peer_elastic += z.slack.sum();
        }
        let step = (0..x.len())
            .map(|i| scaled_difference(x[i], s.x[i], s.p.design_scales[i]).abs())
            .chain(
                (0..y.len()).map(|i| scaled_difference(y[i], s.y[i], s.p.output_scales[i]).abs()),
            )
            .fold(0., f64::max);
        let norm = mismatch.iter().copied().fold(0., f64::hypot);
        let elastic = models.iter().map(|m| m.slack.sum()).sum();
        s.note("mismatch", &mismatch);
        s.note("consistency_norm", &[norm]);
        s.note("elastic", &[elastic]);
        s.note("peer_elastic", &[peer_elastic]);
        if s.check(&x, &y, step, norm)?
            && step <= s.options.step_tolerance
            && peer_elastic <= s.tolerance
        {
            return s.stop("converged");
        }
    }
    s.stop("max_iterations")
}
