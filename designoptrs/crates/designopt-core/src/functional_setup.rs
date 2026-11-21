//! Functional-variable setup expands scalar design data over independent interpolation nodes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde::{Deserialize, Serialize};

use crate::{
    ContinuousVariableMapping, DesignBox, DesignOptError, FunctionalVariable, InterpolationMethod,
    Result,
};

/// Node placement, prescribed support data, and component expansion controls for functional design setup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuousMappingOptions {
    /// One shared positive node count or one positive count per functional variable. Defaults to one midpoint node.
    pub number_of_free_interpolation_nodes: Vec<usize>,
    /// Optional explicit free node coordinates, one strictly increasing finite vector per functional variable,
    /// inside its base-variable bounds (bounds included). Default `None`: the grid of the node counts.
    ///
    /// The vectors replace the grid. Fixed points then replace coincident free nodes, and the value bounds,
    /// initial values, and component indices expand over the remaining free nodes, as for the grid. Explicit
    /// nodes place the free values where the design needs resolution, for example denser near a load. A
    /// node count other than one cannot be combined with them; one is the default count, so it cannot be
    /// told apart from an omitted count and passes.
    #[serde(default)]
    pub free_interpolation_nodes: Option<Vec<Array1<f64>>>,
    /// Optional row-by-variable fixed locations. NaN locations mark absent fixed points.
    pub fixed_point_locations: Option<Array2<f64>>,
    /// Fixed values aligned with locations. Values at present locations must be finite.
    pub fixed_point_values: Option<Array2<f64>>,
    /// Zero-based groups of functional variables, expanded into their remaining free-node index ranges.
    pub component_indices: Vec<Vec<usize>>,
    /// Native interpolation method. Defaults to shape-preserving cubic Hermite interpolation.
    pub interpolation_method: InterpolationMethod,
    /// Permit continuation beyond outer support locations. Defaults to true.
    pub extrapolate: bool,
}

impl Default for ContinuousMappingOptions {
    fn default() -> Self {
        Self {
            number_of_free_interpolation_nodes: vec![1],
            free_interpolation_nodes: None,
            fixed_point_locations: None,
            fixed_point_values: None,
            component_indices: Vec::new(),
            interpolation_method: InterpolationMethod::Pchip,
            extrapolate: true,
        }
    }
}

/// A functional-variable mapping with bounds, starting values, and component groups expanded over its free nodes.
pub struct ContinuousMappingSetup<M> {
    /// Constructed model adapter. Its input width equals the expanded free-node count.
    pub mapping: ContinuousVariableMapping<M>,
    /// Lower and upper value bounds in two rows. Infinite nonrestrictive bounds remain present.
    pub functional_bounds: Array2<f64>,
    /// Finite initial values repeated at each remaining free node.
    pub initial_design: Array1<f64>,
    /// Component groups expanded into free-node indices, preserving group order, repetitions, and empty groups.
    pub component_indices: Vec<Vec<usize>>,
}

impl<M> ContinuousVariableMapping<M> {
    /// Build a native functional mapping and expand one value interval and starting value per variable over its free nodes.
    ///
    /// Both bound matrices have shape `(2, n_variables)` with at least one variable.
    /// Location bounds must be finite and ordered. Equal endpoints accept only one requested node.
    /// Value bounds must be ordered and contain no NaN.
    /// Initial values must be finite, have one entry per variable, and lie inside their value intervals.
    /// Node counts accept one shared value or one positive value per variable.
    /// One node uses the interval midpoint. More nodes include both ends of an equally spaced unit-coordinate grid.
    /// On an equal-endpoint domain the midpoint is that endpoint. More nodes would coincide and are invalid.
    ///
    /// `options.free_interpolation_nodes` replaces the grid with explicit node coordinates: one strictly
    /// increasing finite vector per functional variable, inside its location bounds. The checks run in this
    /// order: the node-count format, then the conflict with a node count other than one
    /// (`"free_interpolation_nodes and number_of_free_interpolation_nodes cannot be combined"`), then the
    /// vectors (`"free_interpolation_nodes must contain one node vector per functional variable"` and
    /// `"free_interpolation_nodes must be strictly increasing finite vectors inside the base-variable
    /// bounds"`). The equal-endpoint rule applies to the grid only. Example: nodes `([0, 0.25, 1], [15])`
    /// with a fixed point at 0.25 for the first variable leave the free nodes `([0, 1], [15])`, so the value
    /// bounds and the initial value of the first variable appear twice and those of the second once.
    ///
    /// Prescribed fixed support points replace coincident free nodes before setup data is expanded.
    /// Fixed values need not lie inside free-node value bounds. Their finite values are prescribed independently.
    /// NaN location markers ignore their paired values. Repeated identical fixed constraints are merged; contradictions fail.
    /// Component indices expand to the remaining free nodes of each referenced functional variable.
    /// All-fixed variables contribute no free values or component entries. The returned mapping accepts zero columns when all variables are fixed.
    pub fn from_design_spaces(
        mapping: M,
        base_variable_bounds: ArrayView2<'_, f64>,
        functional_bounds: ArrayView2<'_, f64>,
        initial_design: ArrayView1<'_, f64>,
        options: &ContinuousMappingOptions,
    ) -> Result<ContinuousMappingSetup<M>> {
        let dimension = base_variable_bounds.ncols();
        if dimension == 0
            || base_variable_bounds.nrows() != 2
            || functional_bounds.dim() != base_variable_bounds.dim()
            || initial_design.len() != dimension
            || initial_design.iter().any(|value| !value.is_finite())
            || base_variable_bounds.iter().any(|value| !value.is_finite())
            || functional_bounds.iter().any(|value| value.is_nan())
        {
            return Err(DesignOptError::InvalidInput("functional setup requires two-row aligned bounds and one finite initial value per variable".into()));
        }
        for variable in 0..dimension {
            if base_variable_bounds[(0, variable)] > base_variable_bounds[(1, variable)]
                || functional_bounds[(0, variable)] > functional_bounds[(1, variable)]
                || initial_design[variable] < functional_bounds[(0, variable)]
                || initial_design[variable] > functional_bounds[(1, variable)]
            {
                return Err(DesignOptError::InvalidInput("functional location bounds must be ordered and initial values must lie inside ordered value bounds".into()));
            }
        }
        let counts = &options.number_of_free_interpolation_nodes;
        if (counts.len() != 1 && counts.len() != dimension)
            || counts.contains(&0)
            || options
                .component_indices
                .iter()
                .flatten()
                .any(|index| *index >= dimension)
        {
            return Err(DesignOptError::InvalidInput("functional setup needs positive shared or per-variable node counts and in-range component indices".into()));
        }
        if let Some(nodes) = &options.free_interpolation_nodes {
            // A count other than one asks for a grid, which explicit nodes replace.
            if counts.iter().any(|&count| count != 1) {
                return Err(DesignOptError::InvalidInput(
                    "free_interpolation_nodes and number_of_free_interpolation_nodes cannot be combined"
                        .into(),
                ));
            }
            validate_explicit_nodes(nodes, base_variable_bounds)?;
        }
        let fixed = fixed_support(options, dimension)?;
        let mut variables = Vec::with_capacity(dimension);
        for variable in 0..dimension {
            let locations = match &options.free_interpolation_nodes {
                Some(nodes) => nodes[variable].clone(),
                None => grid_nodes(
                    counts[if counts.len() == 1 { 0 } else { variable }],
                    base_variable_bounds[(0, variable)],
                    base_variable_bounds[(1, variable)],
                )?,
            };
            variables.push(FunctionalVariable::new(
                locations,
                fixed[variable].0.clone(),
                fixed[variable].1.clone(),
            )?);
        }
        let mut offsets = Vec::with_capacity(dimension + 1);
        offsets.push(0usize);
        for variable in &variables {
            offsets.push(
                offsets
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .checked_add(variable.free_locations().len())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "expanded functional dimension overflowed".into(),
                        )
                    })?,
            );
        }
        let expanded = offsets[dimension];
        if expanded
            .checked_mul(2)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(DesignOptError::InvalidInput(
                "expanded functional bounds exceed addressable memory".into(),
            ));
        }
        let mut expanded_bounds = Array2::zeros((2, expanded));
        let mut expanded_initial = Array1::zeros(expanded);
        for variable in 0..dimension {
            for node in offsets[variable]..offsets[variable + 1] {
                expanded_bounds[(0, node)] = functional_bounds[(0, variable)];
                expanded_bounds[(1, node)] = functional_bounds[(1, variable)];
                expanded_initial[node] = initial_design[variable];
            }
        }
        let mut components = Vec::with_capacity(options.component_indices.len());
        for group in &options.component_indices {
            let mut nodes = Vec::new();
            for variable in group {
                nodes.extend(offsets[*variable]..offsets[*variable + 1]);
            }
            components.push(nodes);
        }
        let mut adapter = Self::new(mapping, variables)?;
        adapter.set_method(options.interpolation_method);
        adapter.set_extrapolate(options.extrapolate);
        Ok(ContinuousMappingSetup {
            mapping: adapter,
            functional_bounds: expanded_bounds,
            initial_design: expanded_initial,
            component_indices: components,
        })
    }
}

/// Return the grid of `count` free nodes on the location interval `[lower, upper]`.
///
/// One node lies at the midpoint; more nodes are equally spaced and include both ends. An equal-endpoint
/// interval accepts only one node, because more nodes would coincide. Errors (`InvalidInput`): that rule,
/// and a grid that exceeds addressable memory.
fn grid_nodes(count: usize, lower: f64, upper: f64) -> Result<Array1<f64>> {
    if count > 1 && lower == upper {
        return Err(DesignOptError::InvalidInput(
            "an equal-endpoint base-variable domain accepts only one free interpolation node"
                .into(),
        ));
    }
    if count
        .checked_mul(std::mem::size_of::<f64>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "functional node grid exceeds addressable memory".into(),
        ));
    }
    let unit = Array2::from_shape_fn((count, 1), |(row, _)| {
        if count == 1 {
            0.5
        } else {
            row as f64 / (count - 1) as f64
        }
    });
    let interval = DesignBox::new(array![lower], array![upper])?;
    Ok(interval.interpolate(unit.view())?.column(0).to_owned())
}

/// Require one nonempty, strictly increasing, finite node vector per functional variable, inside its
/// location bounds (bounds included). `base_variable_bounds` holds the validated lower and upper rows.
fn validate_explicit_nodes(
    nodes: &[Array1<f64>],
    base_variable_bounds: ArrayView2<'_, f64>,
) -> Result<()> {
    if nodes.len() != base_variable_bounds.ncols() {
        return Err(DesignOptError::InvalidInput(
            "free_interpolation_nodes must contain one node vector per functional variable".into(),
        ));
    }
    for (variable, vector) in nodes.iter().enumerate() {
        let increasing = vector
            .iter()
            .zip(vector.iter().skip(1))
            .all(|(first, second)| first < second);
        if vector.is_empty()
            || vector.iter().any(|value| !value.is_finite())
            || !increasing
            || vector[0] < base_variable_bounds[(0, variable)]
            || vector[vector.len() - 1] > base_variable_bounds[(1, variable)]
        {
            return Err(DesignOptError::InvalidInput(
                "free_interpolation_nodes must be strictly increasing finite vectors inside the base-variable bounds".into(),
            ));
        }
    }
    Ok(())
}

/// Extract present finite fixed locations and values per variable, treating absent or empty matrices as unavailable.
fn fixed_support(
    options: &ContinuousMappingOptions,
    dimension: usize,
) -> Result<Vec<(Array1<f64>, Array1<f64>)>> {
    let Some(locations) = options
        .fixed_point_locations
        .as_ref()
        .filter(|values| !values.is_empty())
    else {
        if options
            .fixed_point_values
            .as_ref()
            .is_some_and(|values| !values.is_empty())
        {
            return Err(DesignOptError::InvalidInput(
                "fixed functional values require fixed locations".into(),
            ));
        }
        return Ok((0..dimension)
            .map(|_| (Array1::zeros(0), Array1::zeros(0)))
            .collect());
    };
    let values = options.fixed_point_values.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("fixed functional locations require aligned values".into())
    })?;
    if locations.ncols() != dimension || values.dim() != locations.dim() {
        return Err(DesignOptError::InvalidInput(
            "fixed functional locations and values must be aligned row-by-variable matrices".into(),
        ));
    }
    let mut fixed = Vec::with_capacity(dimension);
    for variable in 0..dimension {
        let mut selected_locations = Vec::new();
        let mut selected_values = Vec::new();
        for row in 0..locations.nrows() {
            let location = locations[(row, variable)];
            if location.is_nan() {
                continue;
            }
            let value = values[(row, variable)];
            if !location.is_finite() || !value.is_finite() {
                return Err(DesignOptError::InvalidInput(
                    "present fixed functional supports must have finite locations and values"
                        .into(),
                ));
            }
            selected_locations.push(location);
            selected_values.push(value);
        }
        fixed.push((
            Array1::from_vec(selected_locations),
            Array1::from_vec(selected_values),
        ));
    }
    Ok(fixed)
}
