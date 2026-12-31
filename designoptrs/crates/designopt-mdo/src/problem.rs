//! Multidisciplinary models and the order of coupled analyses.
//!
//! A packed row holds every design, then every response, in declaration order.
//! Response and term callbacks receive only their declared inputs, with one
//! design per row. Equation callbacks also receive private states and proposed outputs.
//! Repeated inputs preserve repeated columns. Only discipline inputs define
//! graph edges. Terms read the results after analysis.
//!
//! Each strongly connected component forms one analysis group. Within a group,
//! a response needs a feedback check if another member or its producer reads it.
//! Collapsing the components leaves an acyclic graph. Each ready layer follows
//! the declaration order of the first discipline in each group.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use crate::LocalSolveOptions;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

#[derive(Clone, Debug)]
struct Quantity {
    name: String,
    width: usize,
    lower: Array1<f64>,
    upper: Array1<f64>,
    scale: Array1<f64>,
}

impl Quantity {
    fn new(name: &str, width: usize) -> Self {
        Self {
            name: name.into(),
            width,
            lower: Array1::from_elem(1, f64::NEG_INFINITY),
            upper: Array1::from_elem(1, f64::INFINITY),
            scale: Array1::ones(1),
        }
    }
}

/// A scalar or vector of physical design variables.
///
/// [`Problem::new`] checks the declarations together. For bounds and scales,
/// supply one value for all components or one value per component.
#[derive(Clone, Debug)]
pub struct Design {
    quantity: Quantity,
    initial: Array1<f64>,
}

impl Design {
    /// Declare a nonempty name and a nonempty vector of finite starting values.
    pub fn new(name: &str, initial: Array1<f64>) -> Self {
        Self {
            quantity: Quantity::new(name, initial.len()),
            initial,
        }
    }

    /// Set closed limits containing the initial design. Limits default to unbounded.
    pub fn bounds(mut self, lower: Array1<f64>, upper: Array1<f64>) -> Self {
        self.quantity.lower = lower;
        self.quantity.upper = upper;
        self
    }

    /// Set positive finite component scales. Each scale defaults to one.
    pub fn scale(mut self, scale: Array1<f64>) -> Self {
        self.quantity.scale = scale;
        self
    }
}

/// A scalar or vector unknown internal to one discipline.
///
/// State components have physical bounds. They are private to the governing
/// equations, so other disciplines must use outputs for communication.
#[derive(Clone, Debug)]
pub struct State(Design);

impl State {
    /// Supply a unique name and a nonempty vector of finite starting values.
    pub fn new(name: &str, initial: Array1<f64>) -> Self {
        Self(Design::new(name, initial))
    }

    /// Set closed bounds containing the initial state. Default unbounded.
    pub fn bounds(self, lower: Array1<f64>, upper: Array1<f64>) -> Self {
        Self(self.0.bounds(lower, upper))
    }
}

/// A scalar or vector response with a single discipline as its producer.
///
/// Supply one bound or scale per component or a single value for all components.
#[derive(Clone, Debug)]
pub struct Output(Quantity);

impl Output {
    /// Declare a nonempty quantity name and a positive column count.
    pub fn new(name: &str, width: usize) -> Self {
        Self(Quantity::new(name, width))
    }

    /// Set closed limits for optimization targets. Computed responses remain unconstrained.
    pub fn bounds(mut self, lower: Array1<f64>, upper: Array1<f64>) -> Self {
        self.0.lower = lower;
        self.0.upper = upper;
        self
    }

    /// Set positive finite divisors for response errors. Each scale defaults to one.
    pub fn scale(mut self, scale: Array1<f64>) -> Self {
        self.0.scale = scale;
        self
    }
}

/// A named design or response. `Input::from("x")` selects all components in order.
#[derive(Clone, Debug)]
pub struct Input {
    name: String,
    column: Option<usize>,
}

impl From<&str> for Input {
    fn from(name: &str) -> Self {
        Self {
            name: name.into(),
            column: None,
        }
    }
}

impl Input {
    /// Select a single component by its zero-based index in the named quantity.
    pub fn column(name: &str, index: usize) -> Self {
        Self {
            name: name.into(),
            column: Some(index),
        }
    }
}

type Batch = dyn Fn(ArrayView2<f64>) -> Result<Array2<f64>> + Send + Sync;
type Jacobian = dyn Fn(ArrayView1<f64>) -> Result<Array2<f64>> + Send + Sync;

#[derive(Clone)]
struct Callback {
    references: Vec<Input>,
    function: Arc<Batch>,
    jacobian: Option<Arc<Jacobian>>,
}

#[derive(Clone, Default)]
struct Equations {
    residual: Option<Arc<Batch>>,
    jacobian: Option<Arc<Jacobian>>,
}

impl fmt::Debug for Equations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Equations")
            .field("has_residual", &self.residual.is_some())
            .field("has_jacobian", &self.jacobian.is_some())
            .finish()
    }
}

impl fmt::Debug for Callback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Callback")
            .field("references", &self.references)
            .field("has_jacobian", &self.jacobian.is_some())
            .finish_non_exhaustive()
    }
}

impl Callback {
    fn resolve(&self, positions: &BTreeMap<String, Range<usize>>) -> Result<Vec<usize>> {
        let mut columns = Vec::new();
        for input in &self.references {
            let name = &input.name;
            let range = positions.get(name).ok_or_else(|| {
                DesignOptError::InvalidInput(format!("Unknown quantity {name:?}."))
            })?;
            match input.column {
                None => columns.extend(range.clone()),
                Some(i) if i < range.len() => columns.push(range.start + i),
                Some(i) => {
                    return Err(DesignOptError::InvalidInput(format!(
                        "Quantity {name:?} has no column {i}."
                    )));
                }
            }
        }
        Ok(columns)
    }

    fn evaluate(
        &self,
        name: &str,
        values: ArrayView2<f64>,
        columns: &[usize],
        width: usize,
    ) -> Result<Array2<f64>> {
        let inputs = values.select(Axis(1), columns);
        let result = (self.function)(inputs.view())?;
        check_result(name, result, (values.nrows(), width))
    }

    fn derivative(
        &self,
        name: &str,
        values: ArrayView1<f64>,
        columns: &[usize],
        width: usize,
    ) -> Result<Array2<f64>> {
        let jacobian = self.jacobian.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput(format!("{name} needs a declared Jacobian."))
        })?;
        let inputs = values.select(Axis(0), columns);
        let result = jacobian(inputs.view())?;
        check_result(&format!("{name} Jacobian"), result, (width, columns.len()))
    }
}

fn check_result(name: &str, result: Array2<f64>, expected: (usize, usize)) -> Result<Array2<f64>> {
    if result.dim() != expected || result.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Evaluation(format!(
            "{name} must return finite values with shape {expected:?}, received shape {:?}.",
            result.dim()
        )));
    }
    Ok(result)
}

/// An analysis producing one or more named responses.
///
/// An explicit function computes outputs directly. An implicit discipline supplies
/// equations in its inputs, private states and outputs. A local solve eliminates
/// the unknowns in a reduced formulation. A full formulation exposes them to Point.
#[derive(Clone, Debug)]
pub struct Discipline {
    pub(crate) name: String,
    callback: Callback,
    declarations: Vec<Output>,
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: Vec<usize>,
    pub(crate) algebraic: bool,
    pub(crate) residual_only: bool,
    equations: Equations,
    states: Vec<State>,
    pub(crate) state_range: Range<usize>,
    pub(crate) residual_scales: Array1<f64>,
    requested_scales: Option<Array1<f64>>,
    pub(crate) local: Option<LocalSolveOptions>,
}

impl Discipline {
    /// Bind a named batch function to its ordered inputs and outputs.
    ///
    /// The function returns a finite matrix with one row per input row and
    /// one column per output component. Callback errors propagate to the caller.
    pub fn new(
        name: &str,
        inputs: Vec<Input>,
        outputs: Vec<Output>,
        function: impl Fn(ArrayView2<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            callback: Callback {
                references: inputs,
                function: Arc::new(function),
                jacobian: None,
            },
            declarations: outputs,
            inputs: Vec::new(),
            outputs: Vec::new(),
            algebraic: false,
            residual_only: false,
            equations: Equations::default(),
            states: Vec::new(),
            state_range: 0..0,
            residual_scales: Array1::zeros(0),
            requested_scales: None,
            local: None,
        }
    }

    /// Declare equations without a direct response function.
    ///
    /// Each row contains local inputs, states and proposed outputs in that order.
    /// Return one finite equation per state and output component, states first.
    /// Add [local controls](Self::local_solve) for reduced formulations or analysis.
    ///
    /// ```
    /// use designopt_mdo::{Discipline, LocalSolveOptions, Output, State};
    /// use ndarray::{Array2, array};
    ///
    /// // The nonnegative state selects the positive branch of s² = x.
    /// let root = Discipline::implicit(
    ///     "root", vec!["x".into()], vec![Output::new("y", 1)],
    ///     vec![State::new("s", array![1.]).bounds(array![0.], array![f64::INFINITY])],
    ///     |row| {
    ///         let mut equations = Array2::zeros((row.nrows(), 2));
    ///         for (i, r) in row.outer_iter().enumerate() {
    ///             equations[[i, 0]] = r[1] * r[1] - r[0];
    ///             equations[[i, 1]] = r[2] - 2. * r[1];
    ///         }
    ///         Ok(equations)
    ///     },
    /// ).local_solve(LocalSolveOptions::new(array![2.]));
    /// ```
    pub fn implicit(
        name: &str,
        inputs: Vec<Input>,
        outputs: Vec<Output>,
        states: Vec<State>,
        residual: impl Fn(ArrayView2<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        let mut d = Self::new(name, inputs, outputs, residual);
        d.residual_only = true;
        d.states = states;
        d.equations.residual = Some(Arc::clone(&d.callback.function));
        d
    }

    /// Supply governing equations alongside an explicit solution of those equations.
    ///
    /// The residual uses the column order of [implicit](Self::implicit).
    /// The explicit function must solve the same branch at every reduced trial.
    /// It returns only outputs, so bounded states require a full formulation.
    /// For reduced solves with state bounds, use [implicit](Self::implicit)
    /// with [local controls](Self::local_solve).
    pub fn residual(
        mut self,
        states: Vec<State>,
        residual: impl Fn(ArrayView2<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        self.states = states;
        self.equations.residual = Some(Arc::new(residual));
        self
    }

    /// Set a positive finite scale for each governing equation, or one for all.
    /// The default uses one for state equations and the declared scales for output equations.
    pub fn residual_scale(mut self, scales: Array1<f64>) -> Self {
        self.requested_scales = Some(scales);
        self
    }

    /// Choose starting outputs and stopping controls for a residual-only analysis.
    pub fn local_solve(mut self, options: LocalSolveOptions) -> Self {
        self.local = Some(options);
        self
    }

    /// Supply the derivative of each raw equation with respect to the full local row.
    ///
    /// Row and column order match the residual callback. This is separate from
    /// the derivative of the solved outputs supplied through [jacobian](Self::jacobian).
    pub fn residual_jacobian(
        mut self,
        jacobian: impl Fn(ArrayView1<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        self.equations.jacobian = Some(Arc::new(jacobian));
        self
    }

    /// Whether this analysis declares governing equations other than output minus prediction.
    pub fn has_residual(&self) -> bool {
        self.equations.residual.is_some()
    }

    pub(crate) fn has_residual_jacobian(&self) -> bool {
        self.equations.jacobian.is_some()
    }

    pub(crate) fn raw_residual(&self, packed: ArrayView2<f64>) -> Result<Array2<f64>> {
        let equations = self.equations.residual.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput(format!("{} needs governing equations.", self.name))
        })?;
        check_result(
            &self.name,
            equations(packed)?,
            (packed.nrows(), self.residual_scales.len()),
        )
    }

    pub(crate) fn raw_residual_jacobian(&self, packed: ArrayView1<f64>) -> Result<Array2<f64>> {
        let jac = self.equations.jacobian.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput(format!("{} needs a residual Jacobian.", self.name))
        })?;
        check_result(
            &self.name,
            (jac)(packed)?,
            (self.residual_scales.len(), packed.len()),
        )
    }

    /// Declare the response equations as output minus function value equals zero.
    pub fn algebraic(mut self) -> Self {
        self.algebraic = true;
        self
    }

    /// Supply finite partial derivatives at one local input row.
    ///
    /// Rows follow output components. Columns follow input components, including repeats.
    /// For an implicit model, include the effect of solving for the internal states.
    pub fn jacobian(
        mut self,
        function: impl Fn(ArrayView1<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        self.callback.jacobian = Some(Arc::new(function));
        self
    }

    pub(crate) fn equation_inputs(
        &self,
        inputs: ArrayView1<f64>,
        packed: ArrayView1<f64>,
        start: usize,
    ) -> Array1<f64> {
        Array1::from_iter(
            self.inputs
                .iter()
                .map(|&i| inputs[i])
                .chain(self.state_range.clone().map(|j| packed[start + j]))
                .chain(self.outputs.iter().map(|&i| packed[i])),
        )
    }

    /// Whether this analysis supplies partial derivatives.
    pub fn has_jacobian(&self) -> bool {
        self.callback.jacobian.is_some()
    }

    /// Unique discipline name within a problem.
    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn evaluate(&self, values: ArrayView2<f64>) -> Result<Array2<f64>> {
        if self.residual_only {
            return Err(DesignOptError::InvalidInput(format!(
                "{} needs a local solve.",
                self.name
            )));
        }
        self.callback
            .evaluate(&self.name, values, &self.inputs, self.outputs.len())
    }

    pub(crate) fn derivative(&self, values: ArrayView1<f64>) -> Result<Array2<f64>> {
        self.callback
            .derivative(&self.name, values, &self.inputs, self.outputs.len())
    }
}

/// An objective contribution or a group of constraint residuals.
#[derive(Clone, Debug)]
pub struct Term {
    callback: Callback,
    pub(crate) inputs: Vec<usize>,
    pub(crate) width: usize,
}

impl Term {
    /// Bind a batch function to ordered inputs and a positive result width.
    ///
    /// Return a finite matrix of shape `(input rows, width)`. Objective terms
    /// have width one. Inequality residuals must be nonpositive at a solution.
    pub fn new(
        inputs: Vec<Input>,
        width: usize,
        function: impl Fn(ArrayView2<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            callback: Callback {
                references: inputs,
                function: Arc::new(function),
                jacobian: None,
            },
            inputs: Vec::new(),
            width,
        }
    }

    /// Supply one finite derivative row per term component, in local input order.
    pub fn jacobian(
        mut self,
        function: impl Fn(ArrayView1<f64>) -> Result<Array2<f64>> + Send + Sync + 'static,
    ) -> Self {
        self.callback.jacobian = Some(Arc::new(function));
        self
    }

    /// Whether this term supplies partial derivatives.
    pub fn has_jacobian(&self) -> bool {
        self.callback.jacobian.is_some()
    }

    pub(crate) fn evaluate(&self, values: ArrayView2<f64>) -> Result<Array2<f64>> {
        self.callback
            .evaluate("Term", values, &self.inputs, self.width)
    }

    pub(crate) fn derivative(&self, values: ArrayView1<f64>) -> Result<Array2<f64>> {
        self.callback
            .derivative("Term", values, &self.inputs, self.width)
    }
}

/// A strongly connected group of disciplines in the analysis schedule.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Group {
    /// Zero-based discipline indices in declaration order.
    pub disciplines: Vec<usize>,
    /// Absolute packed columns read and produced in this group, in column order.
    pub feedback: Vec<usize>,
}

impl Group {
    /// Whether this group has feedback, including a self-loop.
    pub fn cyclic(&self) -> bool {
        !self.feedback.is_empty()
    }
}

// Kosaraju's two passes use explicit stacks so long chains need no recursion.
fn components(edges: &[Vec<usize>], predecessors: &[Vec<usize>]) -> Vec<usize> {
    let n = edges.len();
    let mut seen = vec![false; n];
    let mut finished = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for start in 0..n {
        stack.push((start, false));
        while let Some((i, leaving)) = stack.pop() {
            if leaving {
                finished.push(i);
            } else if !seen[i] {
                seen[i] = true;
                stack.push((i, true));
                stack.extend(edges[i].iter().map(|&j| (j, false)));
            }
        }
    }

    let mut labels = vec![usize::MAX; n];
    let mut pending = Vec::new();
    let mut label = 0;
    for start in finished.into_iter().rev() {
        if labels[start] != usize::MAX {
            continue;
        }
        pending.push(start);
        while let Some(i) = pending.pop() {
            if labels[i] == usize::MAX {
                labels[i] = label;
                pending.extend(predecessors[i].iter().copied());
            }
        }
        label += 1;
    }
    labels
}

fn schedule(disciplines: &[Discipline], design_width: usize) -> (Vec<usize>, Vec<Group>) {
    let wiring: Vec<_> = disciplines
        .iter()
        .map(|d| (d.inputs.as_slice(), d.outputs.len()))
        .collect();
    schedule_columns(&wiring, design_width)
}

pub(crate) fn schedule_columns(
    disciplines: &[(&[usize], usize)],
    design_width: usize,
) -> (Vec<usize>, Vec<Group>) {
    // All response columns belong to a producer, in discipline order.
    let producer: Vec<_> = disciplines
        .iter()
        .enumerate()
        .flat_map(|(i, d)| std::iter::repeat_n(i, d.1))
        .collect();
    let mut readers = vec![Vec::new(); producer.len()];
    let mut edges = vec![Vec::new(); disciplines.len()];
    let mut predecessors = vec![Vec::new(); disciplines.len()];
    for (i, d) in disciplines.iter().enumerate() {
        for &column in d.0 {
            if let Some(output) = column.checked_sub(design_width) {
                let source = producer[output];
                readers[output].push(i);
                edges[source].push(i);
                predecessors[i].push(source);
            }
        }
    }

    let labels = components(&edges, &predecessors);
    let count = labels.iter().max().unwrap() + 1;
    let mut groups = vec![
        Group {
            disciplines: Vec::new(),
            feedback: Vec::new()
        };
        count
    ];
    for (i, &label) in labels.iter().enumerate() {
        groups[label].disciplines.push(i);
    }

    let mut coupling_columns = Vec::new();
    let mut successors = vec![BTreeSet::new(); count];
    let mut incoming = vec![0_usize; count];
    for (output, consumers) in readers.iter().enumerate() {
        if consumers.is_empty() {
            continue;
        }
        let column = design_width + output;
        coupling_columns.push(column);
        let source = labels[producer[output]];
        if consumers.iter().any(|&i| labels[i] == source) {
            groups[source].feedback.push(column);
        }
        for &i in consumers {
            let target = labels[i];
            if source != target && successors[source].insert(target) {
                incoming[target] += 1;
            }
        }
    }

    // Finish each layer before admitting its newly ready successors.
    let mut ready: Vec<_> = (0..count).filter(|&i| incoming[i] == 0).collect();
    let mut ordered = Vec::with_capacity(count);
    while !ready.is_empty() {
        ready.sort_unstable_by_key(|&i| groups[i].disciplines[0]);
        for i in std::mem::take(&mut ready) {
            ordered.push(groups[i].clone());
            for &j in &successors[i] {
                incoming[j] -= 1;
                if incoming[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
    (coupling_columns, ordered)
}

#[derive(Default)]
struct Layout {
    positions: BTreeMap<String, Range<usize>>,
    labels: BTreeSet<String>,
    next: usize,
}

#[derive(Default)]
struct Columns {
    names: Vec<String>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    scales: Vec<f64>,
}

impl Layout {
    fn append(&mut self, q: &Quantity, columns: &mut Columns) -> Result<()> {
        let name = &q.name;
        if name.trim().is_empty() || q.width == 0 {
            return Err(DesignOptError::InvalidInput(format!(
                "Invalid quantity name or width for {name:?}."
            )));
        }
        if !self.labels.insert(name.clone()) {
            return Err(DesignOptError::InvalidInput(format!(
                "Duplicate quantity name or producer for {name:?}."
            )));
        }
        for values in [&q.lower, &q.upper, &q.scale] {
            if values.len() != 1 && values.len() != q.width {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} needs one bound or scale per component or a single value."
                )));
            }
        }
        columns.names.try_reserve(q.width).map_err(|_| {
            DesignOptError::InvalidInput(format!(
                "Component labels for {name} exceed the available space."
            ))
        })?;
        for i in 0..q.width {
            let label = if q.width == 1 {
                name.clone()
            } else {
                format!("{name}[{i}]")
            };
            if q.width > 1 && !self.labels.insert(label.clone()) {
                return Err(DesignOptError::InvalidInput(format!(
                    "Duplicate component name {label:?}."
                )));
            }
            let at = |v: &Array1<f64>| v[if v.len() == 1 { 0 } else { i }];
            let (lo, hi, scale) = (at(&q.lower), at(&q.upper), at(&q.scale));
            if lo.is_nan()
                || hi.is_nan()
                || lo > hi
                || lo == f64::INFINITY
                || hi == f64::NEG_INFINITY
            {
                return Err(DesignOptError::InvalidInput(format!(
                    "Invalid bounds for {label}."
                )));
            }
            if !scale.is_finite() || scale <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{label} needs a positive finite scale."
                )));
            }
            columns.names.push(label);
            columns.lower.push(lo);
            columns.upper.push(hi);
            columns.scales.push(scale);
        }
        self.positions
            .insert(name.clone(), self.next..self.next + q.width);
        self.next += q.width;
        Ok(())
    }
}

/// A validated, immutable model and its analysis schedule.
///
/// A packed row holds design columns first and response columns second.
/// Within each part, quantities and their components follow declaration order.
#[derive(Clone, Debug)]
pub struct Problem {
    pub(crate) initial_design: Array1<f64>,
    pub(crate) lower: Array1<f64>,
    pub(crate) upper: Array1<f64>,
    pub(crate) design_scales: Array1<f64>,
    pub(crate) output_lower: Array1<f64>,
    pub(crate) output_upper: Array1<f64>,
    pub(crate) output_scales: Array1<f64>,
    pub(crate) initial_states: Array1<f64>,
    pub(crate) state_lower: Array1<f64>,
    pub(crate) state_upper: Array1<f64>,
    state_names: Vec<String>,
    pub(crate) disciplines: Vec<Discipline>,
    pub(crate) objectives: Vec<Term>,
    pub(crate) inequalities: Vec<Term>,
    pub(crate) equalities: Vec<Term>,
    pub(crate) groups: Vec<Group>,
    pub(crate) coupling_columns: Vec<usize>,
    design_names: Vec<String>,
    output_names: Vec<String>,
}

impl Problem {
    /// Resolve connections and schedule analyses without calling a model.
    ///
    /// Declare at least one design and one discipline. Each discipline produces
    /// at least one output. Objective terms are scalar contributions to a sum.
    /// For analysis alone, all three term lists can be empty.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for invalid names, dimensions,
    /// bounds, starting values or scales. Every input must resolve to one quantity.
    /// Discipline names must be unique. Quantity names and component labels must
    /// be unique across designs, responses and private states.
    pub fn new(
        designs: Vec<Design>,
        mut disciplines: Vec<Discipline>,
        mut objectives: Vec<Term>,
        mut inequalities: Vec<Term>,
        mut equalities: Vec<Term>,
    ) -> Result<Self> {
        if designs.is_empty() || disciplines.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "Declare at least one design and one discipline.".into(),
            ));
        }
        let mut layout = Layout::default();
        let mut x = Columns::default();
        let mut initial = Vec::new();
        for design in designs {
            layout.append(&design.quantity, &mut x)?;
            for &value in &design.initial {
                let i = initial.len();
                if !value.is_finite() || value < x.lower[i] || value > x.upper[i] {
                    return Err(DesignOptError::InvalidInput(format!(
                        "{} needs a finite initial value within its bounds.",
                        x.names[i]
                    )));
                }
                initial.push(value);
            }
        }

        // Register every producer before resolving forward references and cycles.
        let mut names = BTreeSet::new();
        let mut y = Columns::default();
        for discipline in &mut disciplines {
            if discipline.name.trim().is_empty() || !names.insert(discipline.name.clone()) {
                return Err(DesignOptError::InvalidInput(
                    "Discipline names must be nonempty and unique.".into(),
                ));
            }
            if discipline.declarations.is_empty() {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} must declare at least one output.",
                    discipline.name
                )));
            }
            let start = layout.next;
            for output in &discipline.declarations {
                layout.append(&output.0, &mut y)?;
            }
            discipline.outputs = (start..layout.next).collect();
        }
        for discipline in &mut disciplines {
            discipline.inputs = discipline.callback.resolve(&layout.positions)?;
        }
        if objectives.iter().any(|term| term.width != 1) {
            return Err(DesignOptError::InvalidInput(
                "Each objective term must return exactly one column.".into(),
            ));
        }
        for terms in [&mut objectives, &mut inequalities, &mut equalities] {
            let mut remaining = isize::MAX as usize / size_of::<f64>();
            for term in terms {
                if term.width == 0 || term.width > remaining {
                    return Err(DesignOptError::InvalidInput(
                        "Term widths must be positive and fit in a row.".into(),
                    ));
                }
                remaining -= term.width;
                term.inputs = term.callback.resolve(&layout.positions)?;
            }
        }

        // Register state names only after resolving public inputs. A discipline
        // cannot read another discipline's private state.
        let mut state = Columns::default();
        let mut initial_states = Vec::new();
        for d in &mut disciplines {
            if d.algebraic && d.has_residual()
                || d.has_residual_jacobian() && !d.has_residual()
                || d.requested_scales.is_some() && !d.has_residual() && !d.algebraic
                || d.local.is_some() && !d.residual_only
            {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} has incompatible governing declarations.",
                    d.name
                )));
            }
            if d.local.as_ref().is_some_and(|controls| {
                controls.initial_outputs.len() != d.outputs.len()
                    || !controls.initial_outputs.iter().all(|v| v.is_finite())
                    || !controls.tolerance.is_finite()
                    || controls.tolerance < 0.
            }) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} has invalid starting outputs or local tolerance.",
                    d.name
                )));
            }
            let start = initial_states.len();
            for s in &d.states {
                layout.append(&s.0.quantity, &mut state)?;
                for &v in &s.0.initial {
                    let i = initial_states.len();
                    if !v.is_finite() || !(state.lower[i]..=state.upper[i]).contains(&v) {
                        return Err(DesignOptError::InvalidInput(format!(
                            "{} needs a finite initial state within bounds.",
                            state.names[i]
                        )));
                    }
                    initial_states.push(v);
                }
            }
            d.state_range = start..initial_states.len();
            let width = d.state_range.len() + d.outputs.len();
            d.residual_scales = match &d.requested_scales {
                None => Array1::from_iter(
                    std::iter::repeat_n(1., d.state_range.len())
                        .chain(d.outputs.iter().map(|&j| y.scales[j - initial.len()])),
                ),
                Some(scale) if scale.len() == 1 => Array1::from_elem(width, scale[0]),
                Some(scale) if scale.len() == width => scale.clone(),
                _ => {
                    return Err(DesignOptError::InvalidInput(format!(
                        "{} needs one scale per equation or one for all.",
                        d.name
                    )));
                }
            };
            if d.residual_scales.iter().any(|v| !v.is_finite() || *v <= 0.) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} needs positive finite equation scales.",
                    d.name
                )));
            }
        }
        let (coupling_columns, groups) = schedule(&disciplines, initial.len());
        Ok(Self {
            initial_design: initial.into(),
            lower: x.lower.into(),
            upper: x.upper.into(),
            design_scales: x.scales.into(),
            output_lower: y.lower.into(),
            output_upper: y.upper.into(),
            output_scales: y.scales.into(),
            initial_states: initial_states.into(),
            state_lower: state.lower.into(),
            state_upper: state.upper.into(),
            state_names: state.names,
            design_names: x.names,
            output_names: y.names,
            disciplines,
            objectives,
            inequalities,
            equalities,
            groups,
            coupling_columns,
        })
    }

    /// Internal state labels in discipline order.
    pub fn state_names(&self) -> &[String] {
        &self.state_names
    }

    /// Physical starting values in internal state order.
    pub fn initial_states(&self) -> &Array1<f64> {
        &self.initial_states
    }

    /// Physical starting values in design order.
    pub fn initial_design(&self) -> &Array1<f64> {
        &self.initial_design
    }

    /// Positive reference magnitudes in design order.
    pub fn design_scales(&self) -> &Array1<f64> {
        &self.design_scales
    }

    /// Positive divisors for response errors in output order.
    pub fn output_scales(&self) -> &Array1<f64> {
        &self.output_scales
    }

    /// Lower and upper physical design limits.
    pub fn design_bounds(&self) -> (&Array1<f64>, &Array1<f64>) {
        (&self.lower, &self.upper)
    }

    /// Lower and upper target limits in output order.
    pub fn output_bounds(&self) -> (&Array1<f64>, &Array1<f64>) {
        (&self.output_lower, &self.output_upper)
    }

    /// Absolute packed columns of responses read by at least one discipline.
    pub fn coupling_columns(&self) -> &[usize] {
        &self.coupling_columns
    }

    /// Analysis groups in execution order.
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// Analyses in declaration order. Group indices refer to this slice.
    pub fn disciplines(&self) -> &[Discipline] {
        &self.disciplines
    }

    /// Design labels in column order. Vector labels include a zero-based index.
    pub fn design_names(&self) -> &[String] {
        &self.design_names
    }

    /// Response labels in column order. Vector labels include a zero-based index.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }
}
