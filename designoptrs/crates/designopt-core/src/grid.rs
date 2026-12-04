//! Model evaluation on a structured grid of one to three free coordinates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, IxDyn};
use serde::Serialize;

use crate::{DesignBox, DesignOptError, Result};

/// The model output of one grid evaluation: a primary value, an optional secondary value, and optional metadata.
#[derive(Debug, Clone, Serialize)]
pub struct GridResponse<M = ()> {
    primary: Array2<f64>,
    secondary: Option<Array2<f64>>,
    metadata: Option<M>,
}

impl<M> GridResponse<M> {
    /// Combine one finite primary column, an optional finite secondary group, and optional metadata.
    ///
    /// The secondary group has the primary row count and zero or one column. The metadata is kept as given.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Evaluation`] for another shape or a nonfinite value.
    pub fn new(
        primary: Array2<f64>,
        secondary: Option<Array2<f64>>,
        metadata: Option<M>,
    ) -> Result<Self> {
        if primary.ncols() != 1
            || primary.iter().any(|value| !value.is_finite())
            || secondary.as_ref().is_some_and(|values| {
                values.nrows() != primary.nrows()
                    || values.ncols() > 1
                    || values.iter().any(|value| !value.is_finite())
            })
        {
            return Err(DesignOptError::Evaluation(
                "grid responses require finite row-aligned scalar output groups".into(),
            ));
        }
        Ok(Self {
            primary,
            secondary,
            metadata,
        })
    }
}

impl GridResponse {
    /// Wrap one finite primary column without a secondary group or metadata.
    ///
    /// # Errors
    ///
    /// The errors of [`GridResponse::new`].
    pub fn scalar(primary: Array2<f64>) -> Result<Self> {
        Self::new(primary, None, None)
    }
}

/// Result of [`compute_design_space_grid_value`]: the evaluated rows and the same values arranged as grids.
#[derive(Debug, Clone, Serialize)]
pub struct DesignSpaceGridData<M = ()> {
    /// Full design rows passed to the model, one per grid node.
    pub points_evaluated: Array2<f64>,
    /// Primary output, one row per evaluated row.
    pub function_values: Array2<f64>,
    /// Secondary output with zero or one column, when the model returned one.
    pub secondary_function_values: Option<Array2<f64>>,
    /// Caller metadata returned by the model.
    pub function_metadata: Option<M>,
    /// Shape `grid_shape` plus one last axis: the free coordinates in `free_variables` order, then the primary value.
    pub primary_grid: ArrayD<f64>,
    /// Like `primary_grid`, with the secondary value (if it has a column) in place of the primary value.
    pub secondary_grid: Option<ArrayD<f64>>,
    /// Ascending indices of the design coordinates that vary over the grid.
    pub free_variables: Vec<usize>,
    /// Node counts of the grid axes, without the last axis. With two or three free coordinates, axis 0 follows the
    /// second free coordinate and axis 1 the first (xy indexing).
    pub grid_shape: Vec<usize>,
    /// Grid generation and model evaluation time in seconds.
    pub elapsed_seconds: f64,
}

/// Evaluate a scalar model on a structured grid over `design_space`, with one to three free coordinates.
///
/// `number_points` holds one positive node count for all free coordinates or one per free coordinate. Two or more
/// nodes include both bounds; one node is the midpoint. `fixed_variables`, when given, has the design width:
/// NaN marks a free coordinate, and a finite value inside the bounds fixes that coordinate. `None` frees every
/// coordinate. The function checks all inputs, then calls the model once with all grid rows.
///
/// With two or three free coordinates, the grid uses xy indexing, as NumPy `meshgrid` does: axis 0 varies the
/// second free coordinate and axis 1 the first. A plot of `grid[.., .., value]` then has the first free coordinate
/// on its horizontal axis.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for a fixed value that is infinite or outside the bounds, a wrong width,
///   zero or more than three free coordinates, invalid counts, or a grid too large to address.
/// - [`DesignOptError::Evaluation`] when the model returns another row count. Model errors propagate.
pub fn compute_design_space_grid_value<F, M>(
    function: &mut F,
    design_space: &DesignBox,
    number_points: &[usize],
    fixed_variables: Option<ArrayView1<'_, f64>>,
) -> Result<DesignSpaceGridData<M>>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<GridResponse<M>>,
{
    let started = Instant::now();
    if fixed_variables.is_some_and(|values| {
        values.len() != design_space.dimension() || values.iter().any(|value| value.is_infinite())
    }) {
        return Err(DesignOptError::InvalidInput(
            "fixed grid values must have design width and contain finite values or NaN".into(),
        ));
    }
    let mut free = Vec::new();
    for coordinate in 0..design_space.dimension() {
        let fixed = fixed_variables.map_or(f64::NAN, |values| values[coordinate]);
        if fixed.is_nan() {
            free.push(coordinate);
        } else if fixed < design_space.lower()[coordinate]
            || fixed > design_space.upper()[coordinate]
        {
            return Err(DesignOptError::InvalidInput(
                "fixed grid coordinates must lie within design bounds".into(),
            ));
        }
    }
    if free.is_empty()
        || free.len() > 3
        || (number_points.len() != 1 && number_points.len() != free.len())
        || number_points.contains(&0)
    {
        return Err(DesignOptError::InvalidInput("grid requires one to three free coordinates and positive scalar or free-coordinate-width counts".into()));
    }
    let counts: Vec<usize> = (0..free.len())
        .map(|index| number_points[if number_points.len() == 1 { 0 } else { index }])
        .collect();
    let order = match free.len() {
        1 => vec![0],
        2 => vec![1, 0],
        _ => vec![1, 0, 2],
    };
    let grid_shape: Vec<usize> = order.iter().map(|axis| counts[*axis]).collect();
    let total = counts
        .iter()
        .try_fold(1usize, |product, count| product.checked_mul(*count))
        .ok_or_else(|| DesignOptError::InvalidInput("grid sample count overflowed".into()))?;
    if total
        .checked_mul(design_space.dimension())
        .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "grid matrix exceeds addressable memory".into(),
        ));
    }
    let mut unit = Array2::<f64>::zeros((total, design_space.dimension()));
    for row in 0..total {
        let mut index = row;
        for axis in (0..free.len()).rev() {
            let coordinate_index = order[axis];
            let level = index % grid_shape[axis];
            index /= grid_shape[axis];
            let count = counts[coordinate_index];
            unit[(row, free[coordinate_index])] = if count == 1 {
                0.5
            } else {
                level as f64 / (count - 1) as f64
            };
        }
    }
    let mut points = design_space.interpolate(unit.view())?;
    if let Some(fixed) = fixed_variables {
        for (coordinate, &value) in fixed
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_nan())
        {
            points.column_mut(coordinate).fill(value);
        }
    }
    let response = function(points.view())?;
    if response.primary.nrows() != total {
        return Err(DesignOptError::Evaluation(
            "grid model must return one response row per input point".into(),
        ));
    }
    let primary_grid = full_grid(points.view(), &free, &grid_shape, response.primary.view())?;
    let secondary_grid = response
        .secondary
        .as_ref()
        .map(|values| full_grid(points.view(), &free, &grid_shape, values.view()))
        .transpose()?;
    Ok(DesignSpaceGridData {
        points_evaluated: points,
        function_values: response.primary,
        secondary_function_values: response.secondary,
        function_metadata: response.metadata,
        primary_grid,
        secondary_grid,
        free_variables: free,
        grid_shape,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Arrange the free coordinates and zero or one value column of each row into the grid shape.
fn full_grid(
    points: ArrayView2<'_, f64>,
    free: &[usize],
    grid_shape: &[usize],
    values: ArrayView2<'_, f64>,
) -> Result<ArrayD<f64>> {
    let mut flattened = Vec::new();
    for row in 0..points.nrows() {
        flattened.extend(free.iter().map(|coordinate| points[(row, *coordinate)]));
        if values.ncols() == 1 {
            flattened.push(values[(row, 0)]);
        }
    }
    let mut shape = grid_shape.to_vec();
    shape.push(free.len() + values.ncols());
    ArrayD::from_shape_vec(IxDyn(&shape), flattened)
        .map_err(|error| DesignOptError::Numerical(error.to_string()))
}
