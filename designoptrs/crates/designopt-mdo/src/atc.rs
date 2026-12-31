//! Analytical target cascading (ATC) on a tree of subsystems.
//!
//! A leaf optimizes its local designs and copies of the inputs it needs.
//! Each child sends copies or computed responses to its parent. A quantity
//! crosses a subsystem boundary only when the outside also uses it.
//! Local constraints stay explicit. System constraints and copy agreements
//! enter the augmented Lagrangian. For scaled difference r, multiplier v and
//! penalty p, the cost increases by v r + p r² / 2.
//!
//! The alternating direction method of multipliers updates prices after
//! one bottom-up sweep. Each intermediate subsystem minimizes its quadratic
//! penalties with the new child copies and previous parent targets. The
//! system then chooses targets subject to bounds. Agreement and small steps
//! do not establish global optimality on nonconvex problems.
//!
//! See [Tosserams et al.](https://research.tue.nl/en/publications/an-augmented-lagrangian-relaxation-for-analytical-target-cascadin-2/)
//! and [Martins and Lambe, Algorithm 7](https://websites.umich.edu/~mdolaboratory/pdf/Martins2013.pdf#page=32).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use designopt_core::{DesignOptError, Result};
use ndarray::{Axis, concatenate};
use serde::{Deserialize, Serialize};

use crate::coordination::{Decomposition, Session, Values, Vector};
use crate::{Problem, scaled_difference};

/// Controls for analytical target cascading (ATC).
///
/// An edge carries the child's input copies and then its published responses.
/// Each block uses physical column order. In each `edge:<child>` record a
/// group of five numbers gives the column index, proposal, parent target,
/// scaled difference and updated multiplier. The `multipliers` record lists
/// discipline links, then subsystem links from the bottom up, then system
/// equalities and inequalities.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Atc {
    /// Positive finite initial quadratic penalty. Defaults to one.
    pub penalty: f64,
    /// Finite factor of at least one. Defaults to 1.5. One fixes the penalty.
    /// A tenfold residual imbalance increases the penalty for excess primal
    /// error or reduces it toward its initial value for excess dual error.
    pub growth: f64,
    /// Child to parent names, excluding the root `system`. The leaves must
    /// be exactly the disciplines. None connects each discipline to the root.
    pub parents: Option<BTreeMap<String, String>>,
}

impl Default for Atc {
    fn default() -> Self {
        Self {
            penalty: 1.,
            growth: 1.5,
            parents: None,
        }
    }
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

fn order(p: &Problem, method: &Atc) -> Result<Vec<String>> {
    if !method.penalty.is_finite()
        || method.penalty <= 0.
        || !method.growth.is_finite()
        || method.growth < 1.
    {
        return Err(invalid(
            "ATC requires a positive finite penalty and finite growth of at least one.",
        ));
    }
    let Some(parents) = &method.parents else {
        return Ok(vec![]);
    };
    let leaves: BTreeSet<_> = p.disciplines.iter().map(|d| d.name()).collect();
    if leaves.contains("system")
        || parents.contains_key("system")
        || parents
            .iter()
            .any(|(n, parent)| n.trim().is_empty() || parent.trim().is_empty())
    {
        return Err(invalid(
            "ATC needs nonempty names and reserves system for the root.",
        ));
    }
    let nodes: BTreeSet<_> = parents.keys().map(String::as_str).collect();
    let mut groups: BTreeSet<_> = parents
        .values()
        .map(String::as_str)
        .filter(|&n| n != "system")
        .collect();
    if !groups.is_subset(&nodes) || !nodes.difference(&groups).copied().eq(leaves) {
        return Err(invalid(
            "ATC requires exactly the discipline leaves and one parent per nonroot node.",
        ));
    }
    let mut order = Vec::new();
    while !groups.is_empty() {
        let above: BTreeSet<_> = groups.iter().map(|&g| parents[g].as_str()).collect();
        let ready: Vec<_> = groups.difference(&above).copied().collect();
        if ready.is_empty() {
            return Err(invalid("ATC parent links contain a cycle."));
        }
        for g in ready {
            groups.remove(g);
            order.push(g.to_string());
        }
    }
    Ok(order)
}

struct Branch {
    variables: Vec<usize>,
    inputs: Vec<usize>,
    published: Vec<usize>,
}

/// Positions identify the same edge entries in all multiplier and target vectors.
struct Tree {
    branches: Vec<Branch>,
    columns: Vec<usize>,
    edges: Vec<std::ops::Range<usize>>,
    names: Vec<String>,
    incoming: Vec<Vec<usize>>,
    root: Vec<usize>,
}

fn layout(p: &Problem, owners: &Decomposition, method: &Atc) -> Result<Tree> {
    let order = order(p, method)?;
    let count = p.disciplines.len();
    let mut root = BTreeSet::new();
    let mut variables: Vec<BTreeSet<usize>> = p
        .disciplines
        .iter()
        .map(|d| d.inputs.iter().copied().collect())
        .collect();
    if owners.designs.len() != p.initial_design.len() {
        return Err(invalid("Expected one owner per scalar design."));
    }
    for (i, &owner) in owners.designs.iter().enumerate() {
        if let Some(d) = owner {
            variables
                .get_mut(d)
                .ok_or_else(|| invalid("Invalid design owner."))?
                .insert(i);
        } else {
            root.insert(i);
        }
    }
    for (terms, assignment) in [
        (&p.objectives, &owners.objectives),
        (&p.inequalities, &owners.inequalities),
        (&p.equalities, &owners.equalities),
    ] {
        if terms.len() != assignment.len() {
            return Err(invalid("Expected one owner per term."));
        }
        for (t, &owner) in terms.iter().zip(assignment) {
            if let Some(d) = owner {
                let v = variables
                    .get_mut(d)
                    .ok_or_else(|| invalid("Invalid term owner."))?;
                v.extend(
                    t.inputs
                        .iter()
                        .filter(|i| !p.disciplines[d].outputs.contains(i)),
                );
            } else {
                root.extend(&t.inputs);
            }
        }
    }

    let mut exchanged = root.clone();
    for (d, v) in variables.iter().enumerate() {
        exchanged.extend(
            v.iter()
                .filter(|&&c| owners.designs.get(c) != Some(&Some(d))),
        );
    }
    let mut columns: Vec<usize> = Vec::new();
    let mut edges = Vec::new();
    let mut branches = Vec::new();
    let mut names = Vec::new();
    for (d, v) in p.disciplines.iter().zip(variables) {
        let inputs: Vec<_> = v.intersection(&exchanged).copied().collect();
        let published: Vec<_> = d
            .outputs
            .iter()
            .copied()
            .filter(|c| exchanged.contains(c))
            .collect();
        // Self feedback uses two edge entries for the same column.
        let start = columns.len();
        columns.extend(&inputs);
        columns.extend(&published);
        edges.push(start..columns.len());
        branches.push(Branch {
            variables: v.into_iter().collect(),
            inputs,
            published,
        });
        names.push(d.name.clone());
    }

    if columns.is_empty() {
        return Err(invalid(
            "ATC needs a quantity exchanged between subproblems.",
        ));
    }
    names.extend(order);
    let mut incoming: Vec<Vec<usize>> = vec![vec![]; names.len() + 1];
    let mut users = vec![0usize; p.initial_design.len() + p.output_scales.len()];
    for &c in columns.iter().chain(&root) {
        users[c] += 1;
    }
    for (i, name) in names.iter().enumerate() {
        if i >= count {
            let mut inside = BTreeMap::new();
            for &j in &incoming[i] {
                *inside.entry(columns[j]).or_insert(0usize) += 1;
            }
            let start = columns.len();
            for (c, n) in inside {
                // Only quantities shared outside the subtree travel higher.
                if n < users[c] {
                    columns.push(c);
                    users[c] -= n - 1;
                }
            }
            edges.push(start..columns.len());
        }
        let parent = method
            .parents
            .as_ref()
            .map_or("system", |m| m[name].as_str());
        let index = if parent == "system" {
            names.len()
        } else {
            names
                .iter()
                .position(|n| n == parent)
                .ok_or_else(|| invalid("Unknown ATC subsystem."))?
        };
        incoming[index].extend(edges[i].clone());
    }
    root.extend(incoming[names.len()].iter().map(|&j| columns[j]));
    Ok(Tree {
        branches,
        columns,
        edges,
        names,
        incoming,
        root: root.into_iter().collect(),
    })
}

/// Validate a target hierarchy and its ownership without model calls.
///
/// # Errors
/// Returns an input error for invalid controls, owners, parent links or absent exchanges.
pub fn check_hierarchy(problem: &Problem, owners: &Decomposition, options: &Atc) -> Result<()> {
    layout(problem, owners, options).map(|_| ())
}

struct Bounds {
    lower: Vector,
    upper: Vector,
    scales: Vector,
}

fn assign(to: &mut Vector, columns: &[usize], from: &Vector) {
    for (&i, &v) in columns.iter().zip(from) {
        to[i] = v;
    }
}

fn split(packed: &Vector, n: usize) -> (Vector, Vector) {
    let (x, y) = packed.view().split_at(Axis(0), n);
    (x.to_owned(), y.to_owned())
}

fn cost(error: f64, price: f64, penalty: f64) -> f64 {
    error * (price + penalty * error * 0.5)
}

struct Exchange {
    targets: Vector,
    copies: Vector,
    prices: Vector,
    penalty: f64,
}
impl Exchange {
    fn solve_leaf(
        &mut self,
        s: &mut Session<'_>,
        d: usize,
        tree: &Tree,
        bounds: &Bounds,
        current: &Vector,
        proposed: &mut Vector,
    ) -> Result<()> {
        let n = s.x.len();
        let branch = &tree.branches[d];
        let edge = tree.edges[d].clone();
        let mut target = current.clone();
        for j in edge.clone() {
            target[tree.columns[j]] = self.targets[j];
        }
        let outputs = &s.p.disciplines[d].outputs;
        let evaluate = |session: &mut Session<'_>,
                        point: &Vector|
         -> Result<(Values, Vector, Vector)> {
            let mut packed = target.clone();
            assign(&mut packed, &branch.variables, point);
            let inputs = packed.select(Axis(0), &branch.inputs);
            let (x, y) = split(&packed, n);
            let response = session.response(d, &x, &y)?;
            assign(&mut packed, outputs, &response);
            let copies = concatenate![Axis(0), inputs, packed.select(Axis(0), &branch.published)];
            let (_, actual) = split(&packed, n);
            let mut terms = session.terms(&x, &actual, Some(d))?;
            for (&copy, j) in copies.iter().zip(edge.clone()) {
                let r = scaled_difference(copy, self.targets[j], bounds.scales[tree.columns[j]]);
                terms.cost += cost(r, self.prices[j], self.penalty);
            }
            Ok((terms, copies, packed))
        };
        let idx = &branch.variables;
        let optimum = s.optimize(
            Some(d),
            &target.select(Axis(0), idx),
            &bounds.lower.select(Axis(0), idx),
            &bounds.upper.select(Axis(0), idx),
            &bounds.scales.select(Axis(0), idx),
            |s, point| Ok(evaluate(s, point)?.0),
        )?;
        let (_, local, packed) = evaluate(s, &optimum)?;
        for (j, &v) in edge.zip(&local) {
            self.copies[j] = v;
        }
        for i in s.local(d).iter().chain(outputs) {
            proposed[*i] = packed[*i];
        }
        Ok(())
    }

    fn reconcile(
        &mut self,
        group: usize,
        tree: &Tree,
        bounds: &Bounds,
        proposed: &mut Vector,
    ) -> Result<()> {
        let below = &tree.incoming[group];
        let above = tree.edges[group].clone();
        let mut counts = BTreeMap::new();
        for j in below.iter().copied().chain(above.clone()) {
            *counts.entry(tree.columns[j]).or_insert(0usize) += 1;
        }
        for &c in counts.keys() {
            proposed[c] = 0.;
        }
        // As a parent, add the price shift. As a child, subtract it.
        for &j in below {
            let c = tree.columns[j];
            proposed[c] += (self.copies[j] + self.prices[j] / self.penalty * bounds.scales[c])
                / counts[&c] as f64;
        }
        for j in above.clone() {
            let c = tree.columns[j];
            proposed[c] += (self.targets[j] - self.prices[j] / self.penalty * bounds.scales[c])
                / counts[&c] as f64;
        }
        for &c in counts.keys() {
            if !proposed[c].is_finite() {
                return Err(DesignOptError::Numerical(
                    "Nonfinite ATC subsystem proposal.".into(),
                ));
            }
            proposed[c] = proposed[c].clamp(bounds.lower[c], bounds.upper[c]);
        }
        for &j in below {
            self.targets[j] = proposed[tree.columns[j]];
        }
        for j in above {
            self.copies[j] = proposed[tree.columns[j]];
        }
        Ok(())
    }
}

fn system_width(terms: &[crate::Term], owners: &[Option<usize>]) -> usize {
    terms
        .iter()
        .zip(owners)
        .filter(|(_, owner)| owner.is_none())
        .map(|(t, _)| t.width)
        .sum()
}

fn maximum(values: &Vector) -> f64 {
    values.iter().map(|v| v.abs()).fold(0., f64::max)
}

pub(crate) fn run(s: &mut Session<'_>, method: &Atc) -> Result<()> {
    let p = s.p;
    let n = p.initial_design.len();
    let tree = layout(p, s.owners, method)?;
    let bounds = Bounds {
        lower: concatenate![Axis(0), p.lower, p.output_lower],
        upper: concatenate![Axis(0), p.upper, p.output_upper],
        scales: concatenate![Axis(0), p.design_scales, p.output_scales],
    };
    let mut current = concatenate![Axis(0), s.x, s.y];
    if tree
        .columns
        .iter()
        .chain(&tree.root)
        .any(|&i| !(bounds.lower[i]..=bounds.upper[i]).contains(&current[i]))
    {
        return Err(invalid("ATC targets must start inside their bounds."));
    }
    let mut exchange = Exchange {
        targets: current.select(Axis(0), &tree.columns),
        prices: Vector::zeros(tree.columns.len()),
        copies: Vector::zeros(tree.columns.len()),
        penalty: method.penalty,
    };
    let root = &tree.root;
    let direct = &tree.incoming[tree.names.len()];
    let mut equality = Vector::zeros(system_width(&p.equalities, &s.owners.equalities));
    let mut inequality = Vector::zeros(system_width(&p.inequalities, &s.owners.inequalities));
    for _ in 0..s.options.max_iterations {
        let mut proposed = current.clone();
        let previous = exchange.targets.clone();
        let penalty = exchange.penalty;
        // Freeze all target edges until every leaf has solved.
        for d in 0..tree.branches.len() {
            exchange.solve_leaf(s, d, &tree, &bounds, &current, &mut proposed)?;
        }
        for i in tree.branches.len()..tree.names.len() {
            exchange.reconcile(i, &tree, &bounds, &mut proposed)?;
        }

        if !root.is_empty() {
            let system = s.optimize(
                None,
                &current.select(Axis(0), root),
                &bounds.lower.select(Axis(0), root),
                &bounds.upper.select(Axis(0), root),
                &bounds.scales.select(Axis(0), root),
                |session, point| {
                    let mut trial = current.clone();
                    assign(&mut trial, root, point);
                    let (x, y) = split(&trial, n);
                    let terms = session.terms(&x, &y, None)?;
                    let mut total = terms.cost;
                    for &j in direct {
                        let c = tree.columns[j];
                        let r = scaled_difference(exchange.copies[j], trial[c], bounds.scales[c]);
                        total += cost(r, exchange.prices[j], penalty);
                    }
                    for (&h, &v) in terms.equalities.iter().zip(&equality) {
                        total += cost(h, v, penalty);
                    }
                    // Eliminate each inequality slack at its minimizing value.
                    for (&g, &v) in terms.inequalities.iter().zip(&inequality) {
                        total += cost(g.max(-v / penalty), v, penalty);
                    }
                    Ok(Values::cost(total))
                },
            )?;
            assign(&mut proposed, root, &system);
        }
        for &j in direct {
            exchange.targets[j] = proposed[tree.columns[j]];
        }
        let (x, y) = split(&proposed, n);
        let system = s.terms(&x, &y, None)?;
        let mut differences = Vector::zeros(tree.columns.len());
        let mut target_step: f64 = 0.;
        let mut mismatch: f64 = 0.;
        for (j, &c) in tree.columns.iter().enumerate() {
            let scale = bounds.scales[c];
            let diff = scaled_difference(exchange.copies[j], exchange.targets[j], scale);
            differences[j] = diff;
            exchange.prices[j] += penalty * diff;
            target_step =
                target_step.max(scaled_difference(exchange.targets[j], previous[j], scale).abs());
            // A sequence of small edge errors can add up along a deep path.
            mismatch = mismatch
                .max(diff.abs())
                .max(scaled_difference(exchange.copies[j], proposed[c], scale).abs());
        }
        let mut primal = maximum(&differences).max(maximum(&system.equalities));
        equality.scaled_add(penalty, &system.equalities);
        for (&g, v) in system.inequalities.iter().zip(&mut inequality) {
            primal = primal.max(g.max(-*v / penalty).abs());
            *v = (*v + penalty * g).max(0.);
        }
        let dual = penalty * target_step;
        let step = (0..current.len())
            .map(|i| scaled_difference(proposed[i], current[i], bounds.scales[i]).abs())
            .fold(target_step, f64::max);
        if !primal.is_finite()
            || !dual.is_finite()
            || !step.is_finite()
            || !mismatch.is_finite()
            || exchange
                .prices
                .iter()
                .chain(&equality)
                .chain(&inequality)
                .any(|v| !v.is_finite())
        {
            return s.stop("penalty_overflow");
        }
        let mut next = penalty;
        if primal > s.tolerance.max(10. * dual) {
            next *= method.growth;
        } else if dual > s.options.step_tolerance.max(10. * primal) {
            next = method.penalty.max(penalty / method.growth);
        }

        for (name, range) in tree.names.iter().zip(&tree.edges) {
            let mut entries = Vec::new();
            for j in range.clone() {
                entries.extend([
                    tree.columns[j] as f64,
                    exchange.copies[j],
                    exchange.targets[j],
                    differences[j],
                    exchange.prices[j],
                ]);
            }
            s.note(&format!("edge:{name}"), &entries);
        }
        s.note("penalty", &[penalty]);
        if next.is_finite() {
            s.note("next_penalty", &[next]);
        }
        s.note("primal_error", &[primal]);
        s.note("dual_error", &[dual]);
        let multipliers = concatenate![Axis(0), exchange.prices, equality, inequality];
        s.note("multipliers", &multipliers.to_vec());
        let feasible = s.check(&x, &y, step, mismatch)?;
        if feasible && primal <= s.tolerance && step.max(dual) <= s.options.step_tolerance {
            return s.stop("converged");
        }
        if !next.is_finite() {
            return s.stop("penalty_overflow");
        }
        current = proposed;
        exchange.penalty = next;
    }
    s.stop("max_iterations")
}
