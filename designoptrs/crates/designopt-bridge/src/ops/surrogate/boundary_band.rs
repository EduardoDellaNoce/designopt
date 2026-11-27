//! Native boundary-band selection of the training designs near a requirement limit.
//!
//! Behavior: `select_boundary_band` receives the requirement deficits of evaluated training designs, one row per
//! design. It selects every design whose absolute deficit is at most `band` and widens the selection to the
//! `minimum_count` designs nearest to a limit when fewer lie in the band. It returns the selection record.
//!
//! Theory: a refit on the selected designs is a weighted least-squares fit with weight one inside the band and
//! zero outside it (a local fit). It spends the shape of the model on the region that decides the labels. Every
//! rule and every check stays in `designopt_surrogate::select_boundary_band`.

use super::*;
use crate::ops::evidence::to_value;

/// Read the deficits: a real matrix with one row per design, or a real vector as one requirement column.
///
/// Output: the copied deficits, one row per design. A rank-one input of length `n` becomes an `(n, 1)` matrix,
/// as in DesignOptPy. Values are not checked here; the native function checks the columns and finiteness.
/// Errors: `InvalidInput("deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)")`
/// for another rank (the DesignOptPy text), and the kind error of a value that is not a real array.
fn deficit_rows(value: &Value) -> BridgeResult<Array2<f64>> {
    let (shape, data) = value.as_real_array()?;
    let shape = match *shape {
        [rows] => (rows, 1),
        [rows, columns] => (rows, columns),
        _ => {
            return Err(BridgeError::invalid(
                "deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)",
            ));
        }
    };
    Array2::from_shape_vec(shape, data.to_vec()).map_err(|e| BridgeError::invalid(e.to_string()))
}

/// Select the training designs near a requirement limit and return the native selection record.
///
/// Inputs: `deficits`, finite real deficits with one row per design: a matrix with at least one requirement
/// column, or a vector as one column; `band` (default 0.1), the finite positive largest absolute deficit inside
/// the band; `minimum_count` (default 20), the positive smallest number of selected designs. Output: the record
/// `{band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`;
/// `largest_deficit` is None without a selected design. Errors: the native `InvalidInput` texts and the rank
/// error of `deficit_rows`. The registry checks the declared kind of every argument (a real array, a real, and an
/// unsigned integer) before this function runs, so a kind error of any argument comes first. The values of the
/// controls are then checked before the deficits, as in DesignOptPy and in the native function, so a call with
/// arguments of the declared kinds reports the same first error in every interface.
fn select_boundary_band(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let defaults = BoundaryBandOptions::default();
    let options = BoundaryBandOptions {
        band: defaulted(args, "band", defaults.band)?,
        minimum_count: defaulted(args, "minimum_count", defaults.minimum_count)?,
    };
    options.validate()?;
    let deficits = deficit_rows(args.required("deficits")?)?;
    to_value(&designopt_surrogate::select_boundary_band(
        deficits.view(),
        &options,
    )?)
}

/// Register the boundary-band selection of the surrogate family.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "select_boundary_band",
        "Select the training designs whose absolute deficit lies in a band, for a boundary-band (local) refit. deficits: finite requirement deficits, one row per design and at least one column, or a vector as one column (a deficit at or below zero satisfies its requirement). The absolute deficit of a row is |max_j d_ij|; a row is selected when it is at most band (inclusive, finite positive, default 0.1). When fewer than minimum_count (positive, default 20) rows lie in the band, the selection widens to the min(minimum_count, n) rows of smallest absolute deficit (stable order). Return {band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit (None without a selected row), is_widened}. A kind error of any argument comes first (the registry checks the declared kinds); the values are then checked in the order band, minimum_count, deficits. A wide band admits far designs again; a small minimum count can leave the refit underdetermined.",
        const {
            &[
                required("deficits", ParamKind::RealArray),
                keyword("band", ParamKind::Real, "0.1"),
                keyword("minimum_count", ParamKind::UInt, "20"),
            ]
        },
        select_boundary_band,
    );
}
