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

/// Select the training designs near a requirement limit and return the native selection record.
///
/// Inputs: `deficits`, a finite real matrix with one row per design and at least one requirement column;
/// `band` (default 0.1), the finite positive largest absolute deficit inside the band; `minimum_count`
/// (default 20), the positive smallest number of selected designs. Output: the record `{band, minimum_count,
/// absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`; `largest_deficit` is None
/// without a selected design. Errors: the native `InvalidInput` texts, and the kind errors of the arguments.
fn select_boundary_band(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let defaults = BoundaryBandOptions::default();
    let options = BoundaryBandOptions {
        band: defaulted(args, "band", defaults.band)?,
        minimum_count: defaulted(args, "minimum_count", defaults.minimum_count)?,
    };
    let deficits = matrix(args.required("deficits")?)?;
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
        "Select the training designs whose absolute deficit lies in a band, for a boundary-band (local) refit. deficits: finite requirement deficits, one row per design and at least one column (a deficit at or below zero satisfies its requirement). The absolute deficit of a row is |max_j d_ij|; a row is selected when it is at most band (inclusive, finite positive, default 0.1). When fewer than minimum_count (positive, default 20) rows lie in the band, the selection widens to the min(minimum_count, n) rows of smallest absolute deficit (stable order). Return {band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit (None without a selected row), is_widened}. A wide band admits far designs again; a small minimum count can leave the refit underdetermined.",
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
