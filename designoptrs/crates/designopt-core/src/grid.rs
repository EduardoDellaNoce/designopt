//! Structured grids keep coordinates, model values, and optional metadata paired by sample row.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, IxDyn};
use serde::Serialize;

use crate::{DesignBox, DesignOptError, Result};

/// Finite scalar grid outputs with an optional secondary group and caller-owned metadata.
#[derive(Debug, Clone, Serialize)]
pub struct GridResponse<M = ()> {
    primary: Array2<f64>,
    secondary: Option<Array2<f64>>,
    metadata: Option<M>,
}

impl<M> GridResponse<M> {
    /// Construct one primary column and an optional zero-column or one-column secondary group.
    /// Both groups must be finite and row-aligned. Metadata is retained without interpretation.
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
    /// Construct a scalar-only grid response from one finite output column per sample.
    pub fn scalar(primary: Array2<f64>) -> Result<Self> {
        Self::new(primary, None, None)
    }
}

/// Evaluated full designs and structured scalar grids with optional secondary values and metadata.
#[derive(Debug, Clone, Serialize)]
pub struct DesignSpaceGridData<M = ()> {
    /// Full finite design rows passed to the model.
    pub points_evaluated: Array2<f64>,
    /// Primary scalar output column, paired with evaluated rows.
    pub function_values: Array2<f64>,
    /// Optional secondary scalar or empty output group.
    pub secondary_function_values: Option<Array2<f64>>,
    /// Caller metadata returned by the model.
    pub function_metadata: Option<M>,
    /// Structured grid with free physical coordinates followed by the scalar primary value on its final axis.
    pub primary_grid: ArrayD<f64>,
    /// Optional structured grid with free coordinates and the secondary value, when present.
    pub secondary_grid: Option<ArrayD<f64>>,
    /// Original design coordinate indices that vary over the grid.
    pub free_variables: Vec<usize>,
    /// Grid axes, before appending coordinate and value channels. Two-dimensional and three-dimensional grids use xy indexing.
    pub grid_shape: Vec<usize>,
    /// Grid generation and model evaluation time in seconds.
    pub elapsed_seconds: f64,
}

/// Evaluate a mutable scalar model on a structured box grid with one to three free coordinates.
///
/// Counts must be positive, with one shared count or one count per free coordinate.
/// Optional fixed-variable entries use NaN for a free coordinate and finite in-box values for fixed coordinates.
/// Omitted fixed variables make every coordinate free. Validate all settings before model evaluation.
/// Two or more nodes include bounds. A single node uses the midpoint.
///
/// Call the model once with all finite sample rows. Return row-aligned raw values, structured grids, and optional typed metadata.
/// For two or three free dimensions, the first grid axis varies the second free coordinate and the second axis varies the first.
/// This xy indexing follows Python meshgrid. Final grid channels retain natural free-coordinate order, then the scalar output.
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

/// Append zero or one scalar channel to physical free-coordinate rows, preserving the selected structured grid axes.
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
