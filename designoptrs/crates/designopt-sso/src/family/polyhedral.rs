//! Decide the intersection of planar and box regions with one linear program.
//!
//! The test returns an interior point (the Chebyshev center of the intersection) or a checked
//! Farkas certificate of emptiness. It trusts no solver output: the interior point is checked like
//! every other witness, and the certificate is checked in original units with rounding allowances.
//! Every program optimum also keeps its point, the minimax-residual point (`minimax_point`), for every
//! decision. The common-design search checks the point of an undecided test like any witness.
//! Caller equality rows can make the program infeasible; the decision is then undecided.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, ProgramResult, SimplexOptions,
    solve_linear_program,
};
use designopt_regions::MembershipHalfSpace;

/// Caller inequality rows `matrix * x <= rhs` in physical design coordinates.
///
/// The common-design search uses this record in two roles. As `CommonDesignOptions::physical_linear_inequalities`
/// it is an outer linear description of the physical feasibility constraint, for example catalogue hull
/// facets: every physically feasible design satisfies the rows within the feasibility tolerance. Only the
/// linear program uses them; the constraint callback stays authoritative for every witness. As
/// `CommonDesignOptions::linear_inequalities` (and `PreparedFamilyAssignment::linear_inequalities` of a family
/// cost search) the rows are hard requirements of every returned design: every step checks them, the solver
/// receives them, and the linear program holds them before the physical rows.
#[derive(Debug, Clone, Serialize)]
pub struct LinearInequalities {
    /// Finite coefficients, one row per inequality and one column per design coordinate.
    pub matrix: Array2<f64>,
    /// Finite right-hand sides, one per row.
    pub rhs: Array1<f64>,
}

/// Caller equality rows `matrix * x = rhs` in physical design coordinates.
///
/// Every accepted design satisfies each row within the feasibility tolerance:
/// `|matrix_row · x - rhs| <= feasibility_tolerance`. As `CommonDesignOptions::linear_equalities` (and
/// `PreparedFamilyAssignment::linear_equalities`) they are hard requirements that every check applies; the
/// linear program holds them as its caller equality rows.
#[derive(Debug, Clone, Serialize)]
pub struct LinearEqualities {
    /// Finite coefficients, one row per equality and one column per design coordinate.
    pub matrix: Array2<f64>,
    /// Finite right-hand sides, one per row.
    pub rhs: Array1<f64>,
}

/// Decision of the linear-program intersection test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolyhedralOutcome {
    /// The program found a point strictly inside every row and inside the common bounds.
    Interior,
    /// A checked Farkas certificate proves that no accepted point exists.
    Empty,
    /// Neither an interior point nor a checked certificate was found. A program optimum keeps its point in
    /// `PolyhedralEvidence::minimax_point`, for example on the shared plane of two touching regions; the
    /// common-design search checks it like any witness. A program without an optimum, such as one with
    /// inconsistent equality rows, has no point.
    Undecided,
    /// A region has no linear membership description (hull, corner removal, or custom geometry).
    NotApplicable,
}

/// Evidence of one linear-program intersection test.
#[derive(Debug, Clone, Serialize)]
pub struct PolyhedralEvidence {
    /// Decision of the test.
    pub outcome: PolyhedralOutcome,
    /// Chebyshev center in physical coordinates for `Interior`. It must still pass the witness checks.
    /// With caller equality rows, it meets them only up to the simplex feasibility tolerance.
    pub point: Option<Array1<f64>>,
    /// Whether every region has a linear membership description.
    pub is_applicable: bool,
    /// Region and caller inequality rows of the test, after constant rows are removed.
    /// Constraint generation can solve the program with a subset of them (see `active_rows`).
    pub row_count: usize,
    /// Caller equality rows of the test. Every program holds all of them, except a constant row
    /// with an offset of exactly zero, which holds everywhere.
    pub equality_count: usize,
    /// Region and caller rows in the last solved program. It equals `row_count` for one direct solve.
    pub active_rows: usize,
    /// Simplex solves of the test. Zero when no program ran.
    pub program_solves: usize,
    /// Status name of the last linear program (LP) solve, or `None` when no program ran.
    ///
    /// The values are the names of `designopt_point::OptimizationStatus` that the simplex solve gives:
    /// `"optimal"`, `"max_iterations"`, `"infeasible"`, `"unbounded"`, and `"numerical_error"`.
    /// DesignOptPy `PolyhedralIntersection.solver_status` holds the same names.
    pub solver_status: Option<String>,
    /// Optimal value `s` of the last solved program: the largest normalized residual of its rows at its point.
    /// With constraint generation that program holds `active_rows` of the rows. An `Interior` outcome also
    /// requires every left-out row to have a negative residual at the point. Negative is interior.
    pub largest_normalized_residual: Option<f64>,
    /// `R - M + rounding` of the certificate check. Negative proves emptiness.
    pub certificate_residual: Option<f64>,
    /// For `Empty`: sorted positions, in the input region list, of the regions whose rows carry the
    /// passing certificate (a multiplier above `1e-9` of the largest one). Caller rows belong to no region.
    /// The certificate uses the common bounds of all input regions, so this smaller list is a
    /// candidate empty core, not a proof by itself.
    pub core: Option<Vec<usize>>,
    /// Point of the last solved program in physical coordinates, mapped and clamped to the common bounds
    /// as the interior point, for every decision: the design of smallest largest normalized residual `s`
    /// (the minimax-residual point). It equals `point` for `Interior`.
    ///
    /// `None` when no program ran, when the last program has no optimum (as `largest_normalized_residual`),
    /// or when the mapped point is not finite. With constraint generation (`active_rows < row_count`) it
    /// is the minimax point of the active rows. When the loop ends because no left-out row is violated, it
    /// also meets every left-out row within the generation tolerance. With one direct solve it is the
    /// minimax point of all rows. The test does not verify it; the common-design search checks it as the
    /// witness candidate of an `Undecided` test.
    pub minimax_point: Option<Array1<f64>>,
}

/// Return the evidence of a test that could not use a program, with the given outcome.
fn evidence_without_program(
    outcome: PolyhedralOutcome,
    is_applicable: bool,
    row_count: usize,
    equality_count: usize,
) -> PolyhedralEvidence {
    PolyhedralEvidence {
        outcome,
        point: None,
        is_applicable,
        row_count,
        equality_count,
        active_rows: 0,
        program_solves: 0,
        solver_status: None,
        largest_normalized_residual: None,
        certificate_residual: None,
        core: None,
        minimax_point: None,
    }
}

/// One inequality `a · x <= b` in physical units, accepted points satisfying it within `delta`.
struct UnitRow {
    a: Array1<f64>,
    b: f64,
    delta: f64,
    /// `b - a · lower`, computed in the most accurate available form.
    offset: f64,
    /// Position of the region that gave this row in the input list, or `None` for a caller row.
    region: Option<usize>,
}

/// One row normalized over the free unit coordinates: `coefficients · u <= rhs`.
struct NormalizedRow {
    /// Unit-norm coefficients over all `d` unit coordinates. Fixed coordinates hold zero.
    coefficients: Array1<f64>,
    /// Normalized right-hand side.
    rhs: f64,
    /// Factor that divides the physical row to give this row.
    norm: f64,
    /// Index of the physical row in the unit-row list.
    unit_row: usize,
}

/// One caller equality `e · x = rhs` in physical units, accepted points satisfying it within `delta`,
/// and its normalized form `coefficients · u = normalized_rhs` over the free unit coordinates.
struct EqualityRow {
    /// Physical coefficients.
    e: Array1<f64>,
    /// Physical right-hand side.
    rhs: f64,
    /// `feasibility_tolerance` plus the rounding of the residual `e · x - rhs` over the box.
    delta: f64,
    /// Unit-norm coefficients over all `d` unit coordinates. Fixed coordinates hold zero.
    coefficients: Array1<f64>,
    /// Normalized right-hand side.
    normalized_rhs: f64,
    /// Factor that divides the physical row to give the normalized row.
    norm: f64,
}

/// Solve the Chebyshev program on the selected normalized rows, over the free unit coordinates only.
///
/// Inputs: all normalized rows, the indices of the rows in this program, the normalized equality rows,
/// the free coordinate indices, and the finite bound `s_upper` above every row residual of the unit box.
/// Output: the simplex result. The variables are `(v, t)`: `v` holds the free unit coordinates and
/// `t = -s`. The rows are `c · v + t <= r` for each selected row, then `-v_k + t <= 0` and
/// `v_k + t <= 1` for each free coordinate, then the equality rows `e · v = r_e` without a `t` term.
/// The bounds are `v in [0, 1]` and `t in [-s_upper, 1]`, and the objective is `-t`.
///
/// Theory: this is `minimize s` with `s` written as `-t`. A fixed coordinate has zero coefficients in
/// every row, so it needs no variable. Without equality rows, the lower bounds `v = 0` and
/// `t = -s_upper` meet every row, because `s_upper` exceeds every row residual of the box. No row then
/// needs an artificial variable, so the simplex skips its feasibility phase (Phase I). An equality row
/// needs an artificial variable, so with equality rows the simplex runs Phase I, and the program can be
/// infeasible, for example `x = 3` in the box `[0, 1]`. The rows keep their meaning, so the row
/// multipliers are the multipliers of `minimize s`.
fn solve_chebyshev_program(
    normalized: &[NormalizedRow],
    selected: &[usize],
    equalities: &[EqualityRow],
    free_columns: &[usize],
    s_upper: f64,
) -> Result<ProgramResult> {
    let f = free_columns.len();
    let total_rows = selected.len() + 2 * f;
    let mut equality_matrix = Array2::zeros((equalities.len(), f + 1));
    let mut equality_rhs = Array1::zeros(equalities.len());
    for (row, equality) in equalities.iter().enumerate() {
        for (k, &j) in free_columns.iter().enumerate() {
            equality_matrix[[row, k]] = equality.coefficients[j];
        }
        equality_rhs[row] = equality.normalized_rhs;
    }
    let mut matrix = Array2::zeros((total_rows, f + 1));
    let mut rhs = Array1::zeros(total_rows);
    for (row, &index) in selected.iter().enumerate() {
        for (k, &j) in free_columns.iter().enumerate() {
            matrix[[row, k]] = normalized[index].coefficients[j];
        }
        matrix[[row, f]] = 1.0;
        rhs[row] = normalized[index].rhs;
    }
    for k in 0..f {
        let row = selected.len() + 2 * k;
        matrix[[row, k]] = -1.0;
        matrix[[row, f]] = 1.0;
        matrix[[row + 1, k]] = 1.0;
        matrix[[row + 1, f]] = 1.0;
        rhs[row + 1] = 1.0;
    }
    let mut program_lower = Array1::zeros(f + 1);
    let mut program_upper = Array1::ones(f + 1);
    program_lower[f] = -s_upper;
    program_upper[f] = 1.0;
    let mut objective = Array1::zeros(f + 1);
    objective[f] = -1.0;
    let model = LinearProgram {
        linear: objective,
        constant: 0.0,
        bounds: ProgramBounds::new(program_lower, program_upper)?,
        constraints: LinearConstraints::new(matrix, rhs, equality_matrix, equality_rhs)?,
    };
    solve_linear_program(
        &model,
        &SimplexOptions {
            max_iterations: (total_rows + equalities.len() + f + 1)
                .saturating_mul(10)
                .max(1000),
            retain_history: false,
            ..Default::default()
        },
    )
}

/// Return the multipliers of the selected rows and of the equality rows of one program solve.
///
/// Every certificate reads the multipliers through this function. The selected rows come first in the
/// inequality multipliers of the program, before the box-face rows. The signs are those of the simplex
/// stationarity convention `gradient + Aᵀλ + Eᵀν = 0`, so `λ >= 0` and `ν` has any sign.
/// Output: `None`, which means no certificate and keeps the test undecided, when a family is shorter than
/// its rows or holds a nonfinite value.
fn program_multipliers(
    result: &ProgramResult,
    rows: usize,
    equalities: usize,
) -> Option<(ArrayView1<'_, f64>, ArrayView1<'_, f64>)> {
    if result.inequality_multipliers.len() < rows || result.equality_multipliers.len() != equalities
    {
        return None;
    }
    let inequality = result
        .inequality_multipliers
        .slice_axis(Axis(0), Slice::from(0..rows));
    let equality = result.equality_multipliers.view();
    inequality
        .iter()
        .chain(equality.iter())
        .all(|value| value.is_finite())
        .then_some((inequality, equality))
}

/// Return the normalized form of one row over the free unit coordinates, or `None` for a nonfinite value.
///
/// Inputs: the unit-box coefficients `scaled` (zero at fixed coordinates), their largest magnitude
/// `largest` (positive and finite), and the offset of the row, its right-hand side minus the row at the
/// lower bounds. Output: the unit-norm coefficients, the normalized right-hand side, and the divisor of the
/// physical row. The first scale by `largest` keeps every coefficient in `[-1, 1]`, so the norm cannot
/// overflow or underflow; a tiny coefficient can still make the right-hand side overflow.
fn normalized_form(
    scaled: Array1<f64>,
    largest: f64,
    offset: f64,
) -> Option<(Array1<f64>, f64, f64)> {
    let unit = scaled.mapv(|value| value / largest);
    let length = unit.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
    let coefficients = unit / length;
    let rhs = offset / largest / length;
    let norm = largest * length;
    (rhs.is_finite() && norm.is_finite() && coefficients.iter().all(|value| value.is_finite()))
        .then_some((coefficients, rhs, norm))
}

/// Share of the largest row multiplier below which a multiplier counts as rounding residue of zero
/// when the empty core is selected. The certificate itself uses every positive multiplier.
const CORE_MULTIPLIER_SHARE: f64 = 1e-9;

/// Check the multipliers of the selected rows and the equality rows as a Farkas certificate in original units.
///
/// Inputs: the physical and normalized rows, the indices of the rows in the solved program, their
/// multipliers in program row order, the equality rows and their multipliers, the common bounds, and the
/// coordinate reach `max(|lower|, |upper|)`. Output: the residual `R - M + rounding` and the sorted
/// regions of the rows that carry the proof, or `None` for a nonfinite residual. A negative residual
/// proves that no accepted point exists.
///
/// With inequality multipliers `y >= 0` and equality multipliers `z` (any sign), both divided by the norm
/// of their row, the combination is `g = y'A + z'E` and `R = y'(b + delta) + z'e + |z|'delta_e`. Every
/// accepted point satisfies `A x <= b + delta` and `|E x - e| <= delta_e`, so `z'E x <= z'e + |z|'delta_e`,
/// and `g · x <= R`. Any nonnegative `y` and any `z` of any row subset give a valid proof, so a subset
/// program suffices and a wrong multiplier sign can only fail the check. The rounding bound adds the
/// equality terms `|z|'(|E| reach + |e| + delta_e)` to the magnitude and counts the equality rows.
/// A row carries the proof when its multiplier exceeds `CORE_MULTIPLIER_SHARE` of the largest one. A
/// zero multiplier of a degenerate optimum can come back as a tiny positive value; leaving it out keeps
/// the core small. Equality rows own no region. The core is tested again before it is stored, so this
/// choice proves nothing by itself.
#[allow(
    clippy::too_many_arguments,
    reason = "The two row families, their multipliers, the bounds, and the reach are distinct inputs of the check."
)]
fn farkas_residual(
    unit_rows: &[UnitRow],
    normalized: &[NormalizedRow],
    selected: &[usize],
    multipliers: ArrayView1<'_, f64>,
    equalities: &[EqualityRow],
    equality_multipliers: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    reach: &Array1<f64>,
) -> Option<(f64, Vec<usize>)> {
    let d = bounds.dimension();
    let (lower, upper) = (bounds.lower(), bounds.upper());
    let mut g = Array1::<f64>::zeros(d);
    let mut g_magnitude = Array1::<f64>::zeros(d);
    let mut combined = 0.0;
    let mut combined_magnitude = 0.0;
    let mut regions = Vec::new();
    let largest = (0..selected.len())
        .map(|position| multipliers[position].max(0.0))
        .fold(0.0_f64, f64::max);
    // Face rows lie in the box term, so only the region and caller rows enter the combination.
    for (position, &index) in selected.iter().enumerate() {
        let multiplier = multipliers[position].max(0.0) / normalized[index].norm;
        if multiplier == 0.0 {
            continue;
        }
        let unit_row = &unit_rows[normalized[index].unit_row];
        for j in 0..d {
            g[j] += multiplier * unit_row.a[j];
            g_magnitude[j] += (multiplier * unit_row.a[j]).abs();
        }
        combined += multiplier * (unit_row.b + unit_row.delta);
        combined_magnitude += multiplier * (unit_row.b.abs() + unit_row.delta);
        if multipliers[position] > CORE_MULTIPLIER_SHARE * largest {
            regions.extend(unit_row.region);
        }
    }
    for (equality, &weight) in equalities.iter().zip(equality_multipliers) {
        let multiplier = weight / equality.norm;
        if multiplier == 0.0 {
            continue;
        }
        for j in 0..d {
            g[j] += multiplier * equality.e[j];
            g_magnitude[j] += (multiplier * equality.e[j]).abs();
        }
        combined += multiplier * equality.rhs + multiplier.abs() * equality.delta;
        combined_magnitude += multiplier.abs() * (equality.rhs.abs() + equality.delta);
    }
    let minimum: f64 = (0..d).map(|j| (g[j] * lower[j]).min(g[j] * upper[j])).sum();
    let terms = (selected.len() + equalities.len() + d + 2) as f64;
    let rounding = 2.0
        * terms
        * f64::EPSILON
        * (combined_magnitude
            + (0..d)
                .map(|j| reach[j] * (g[j].abs() + g_magnitude[j]))
                .sum::<f64>());
    let residual = combined - minimum + rounding;
    regions.sort_unstable();
    regions.dedup();
    residual.is_finite().then_some((residual, regions))
}

/// Decide whether the regions, the common bounds, and optional caller inequality rows share a point.
///
/// This is `polyhedral_intersection_with_equalities` without caller equality rows; see there for the
/// inputs, the outputs, the method, and its theory.
pub fn polyhedral_intersection(
    regions: &[&dyn CandidateRegion],
    bounds: &DesignBox,
    rows: Option<&LinearInequalities>,
    feasibility_tolerance: f64,
) -> Result<PolyhedralEvidence> {
    polyhedral_intersection_with_equalities(regions, bounds, rows, None, feasibility_tolerance)
}

/// Decide whether the regions, the common bounds, and optional caller rows share a point.
///
/// Inputs: regions of one coordinate width, their finite common bounds (an intersection of their
/// domains and membership boxes), optional caller inequality rows `A x <= b` and equality rows
/// `E x = e`, and the nonnegative feasibility tolerance that applies to the caller rows: every
/// physically feasible design satisfies `A x - b <= feasibility_tolerance` and
/// `|E x - e| <= feasibility_tolerance`. Output: the outcome, the interior point, the minimax-residual
/// point, and the evidence. Errors: an input error for rows of another width or nonfinite rows.
///
/// Behavior: every planar cut gives one row `-c · x <= -c · a`, and every box adds no row, because
/// the common bounds already hold its membership box. Another region class gives `NotApplicable`.
/// In domain-normalized coordinates `u = (x - lower) / (upper - lower)`, each row is divided by its
/// Euclidean norm (after a scale by its largest coefficient, so no norm overflows). The program
/// minimizes `s` subject to every normalized inequality residual `<= s`, every box-face distance `<= s`,
/// and every normalized equality row exactly (no `s` term): without equality rows its point is the
/// Chebyshev center, the center of the largest inscribed ball; with them, the ball lies in the plane of
/// the equality rows. `s < 0` gives `Interior`. Otherwise the multipliers `y >= 0` of the inequality
/// rows and `z` (any sign) of the equality rows are checked as a Farkas certificate in original units:
/// `g = y'A + z'E`, `R = y'(b + delta) + z'e + |z|'delta_e`, `M = sum(min(g .* lower, g .* upper))`.
/// `R - M + rounding < 0` proves `Empty`. Anything else, including a nonfinite normalized value, is
/// `Undecided`. With equality rows, the program needs its feasibility phase and can be infeasible (for
/// example `x = 3` in the box `[0, 1]`); the decision is then `Undecided` without a point.
/// Every program optimum keeps its point in `minimax_point`, for every decision; it equals `point` for
/// `Interior`. The common-design search checks the point of an `Undecided` test like any witness.
///
/// An equality row without a free coefficient is constant over the box. It is dropped when its offset
/// `e - E_row · lower` is exactly zero. Otherwise the test is `Undecided` without a program, because a
/// design can still meet the row within the feasibility tolerance. An `Interior` point meets the equality
/// rows only up to the simplex feasibility tolerance, so a direct caller checks
/// `|E x - e| <= feasibility_tolerance` before use.
///
/// The program is solved by constraint generation when it has more than `max(2 f, 8)` inequality rows
/// for `f` free coordinates: the first program holds the face rows and the equality rows only. After
/// each solve, every left-out row is tested at the program point. The most violated rows, at most
/// `max(2 f, 8)`, join the program, and it is solved again. Equality rows stay in every program. A solve
/// with `s >= 0` first tries its own multipliers as a certificate. The loop stops at a passing
/// certificate, at a program without an optimum, or when no left-out row is violated. Fewer rows give
/// one direct solve.
///
/// Theory: every accepted point `x` satisfies `A x <= b + delta`, `|E x - e| <= delta_e`, and lies in the
/// box, so `g · x <= R` and `g · x >= M`; `R < M` is a contradiction. The allowance `delta` of a planar row
/// covers its membership allowance and the rounding of its membership test and of `c · a`,
/// `delta = t + 2 K Lmax + K sum(|c .* a|)` with `K = max(10, d + 2) * eps`, `Lmax` the largest
/// `sum(|c .* (a - x)|)` over the box, and `t` the explicit tolerance or `K Lmax`. A caller inequality row
/// adds the feasibility tolerance and the rounding of its own evaluation,
/// `delta = tol + K (|a| · reach + |b|)`, and an equality row the same,
/// `delta_e = tol + K (|e_row| · reach + |e|)`, with `reach = max(|lower|, |upper|)`. So a design that the
/// physical check accepts within the tolerance never contradicts the certificate, and a system that is
/// empty only by a margin below the allowance is `Undecided`. The Chebyshev center lies far from every
/// boundary, so a thin overlap still yields a robust witness. The program uses `f64` only, so the proof
/// needs no precision rule.
///
/// Constraint generation keeps the decision of one program with all rows, in exact arithmetic. A row
/// subset gives a larger feasible set, so its minimum `s` is a lower bound of the full minimum. A point
/// that meets every left-out row is feasible for the full program, so its value is the full minimum.
/// Multipliers of any row subset that pass the check prove emptiness. Only the returned point can differ
/// when the program has several minimizing points. The dense simplex work grows with the cube of the row
/// count, so a few small programs cost far less than one large program, and they fail less often.
pub fn polyhedral_intersection_with_equalities(
    regions: &[&dyn CandidateRegion],
    bounds: &DesignBox,
    rows: Option<&LinearInequalities>,
    equalities: Option<&LinearEqualities>,
    feasibility_tolerance: f64,
) -> Result<PolyhedralEvidence> {
    let d = bounds.dimension();
    validate_feasibility_tolerance(feasibility_tolerance)?;
    if let Some(rows) = rows
        && (rows.matrix.ncols() != d
            || rows.matrix.nrows() != rows.rhs.len()
            || rows
                .matrix
                .iter()
                .chain(rows.rhs.iter())
                .any(|value| !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "linear rows need finite coefficients of the region width and one right-hand side per row"
                .into(),
        ));
    }
    if let Some(rows) = equalities
        && (rows.matrix.ncols() != d
            || rows.matrix.nrows() != rows.rhs.len()
            || rows
                .matrix
                .iter()
                .chain(rows.rhs.iter())
                .any(|value| !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "linear equality rows need finite coefficients of the region width and one right-hand side per row"
                .into(),
        ));
    }
    let equality_count = equalities.map_or(0, |rows| rows.rhs.len());
    let mut planes: Vec<(usize, MembershipHalfSpace)> = Vec::new();
    for (position, region) in regions.iter().enumerate() {
        match region.membership_half_spaces() {
            Some(half_spaces) => planes.extend(half_spaces.into_iter().map(|row| (position, row))),
            None => {
                return Ok(evidence_without_program(
                    PolyhedralOutcome::NotApplicable,
                    false,
                    0,
                    0,
                ));
            }
        }
    }
    let lower = bounds.lower();
    let upper = bounds.upper();
    let widths = bounds.lengths();
    let k = d.saturating_add(2).max(10) as f64 * f64::EPSILON;
    let reach = Array1::from_shape_fn(d, |j| lower[j].abs().max(upper[j].abs()));
    let mut unit_rows: Vec<UnitRow> = Vec::new();
    for (position, plane) in &planes {
        let c = &plane.direction;
        let a_dot_c: f64 = (0..d).map(|j| c[j] * plane.anchor[j]).sum();
        let magnitude: f64 = (0..d).map(|j| (c[j] * plane.anchor[j]).abs()).sum();
        let largest: f64 = (0..d)
            .map(|j| {
                c[j].abs()
                    * (plane.anchor[j] - lower[j])
                        .abs()
                        .max((plane.anchor[j] - upper[j]).abs())
            })
            .sum();
        let allowance = plane.tolerance.unwrap_or(k * largest);
        unit_rows.push(UnitRow {
            a: -c,
            b: -a_dot_c,
            delta: allowance + 2.0 * k * largest + k * magnitude,
            offset: (0..d).map(|j| c[j] * (lower[j] - plane.anchor[j])).sum(),
            region: Some(*position),
        });
    }
    if let Some(rows) = rows {
        for (row, &b) in rows.matrix.rows().into_iter().zip(&rows.rhs) {
            let scale: f64 = (0..d).map(|j| row[j].abs() * reach[j]).sum::<f64>() + b.abs();
            unit_rows.push(UnitRow {
                a: row.to_owned(),
                b,
                delta: feasibility_tolerance + k * scale,
                offset: b - (0..d).map(|j| row[j] * lower[j]).sum::<f64>(),
                region: None,
            });
        }
    }
    if unit_rows
        .iter()
        .any(|row| !row.b.is_finite() || !row.delta.is_finite() || !row.offset.is_finite())
    {
        return Ok(evidence_without_program(
            PolyhedralOutcome::Undecided,
            true,
            unit_rows.len(),
            equality_count,
        ));
    }
    // Normalize each row over the free unit coordinates. A row without free coefficients is constant.
    let free: Vec<bool> = widths.iter().map(|width| *width > 0.0).collect();
    let mut normalized: Vec<NormalizedRow> = Vec::new();
    for (index, row) in unit_rows.iter().enumerate() {
        let scaled = Array1::from_shape_fn(d, |j| if free[j] { row.a[j] * widths[j] } else { 0.0 });
        let largest = scaled.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if !largest.is_finite() {
            return Ok(evidence_without_program(
                PolyhedralOutcome::Undecided,
                true,
                unit_rows.len(),
                equality_count,
            ));
        }
        if largest == 0.0 {
            // A constant row: the box decides it. A certain violation proves emptiness at once.
            let rounding = k
                * (row.b.abs()
                    + row
                        .a
                        .iter()
                        .zip(&reach)
                        .map(|(a, r)| (a * r).abs())
                        .sum::<f64>());
            if row.offset + row.delta + rounding < 0.0 {
                let mut evidence = evidence_without_program(
                    PolyhedralOutcome::Empty,
                    true,
                    unit_rows.len(),
                    equality_count,
                );
                evidence.certificate_residual = Some(row.offset + row.delta + rounding);
                evidence.core = Some(row.region.into_iter().collect());
                return Ok(evidence);
            }
            if row.offset < 0.0 {
                return Ok(evidence_without_program(
                    PolyhedralOutcome::Undecided,
                    true,
                    unit_rows.len(),
                    equality_count,
                ));
            }
            continue;
        }
        let Some((coefficients, rhs, norm)) = normalized_form(scaled, largest, row.offset) else {
            return Ok(evidence_without_program(
                PolyhedralOutcome::Undecided,
                true,
                unit_rows.len(),
                equality_count,
            ));
        };
        normalized.push(NormalizedRow {
            coefficients,
            rhs,
            norm,
            unit_row: index,
        });
    }
    let row_count = normalized.len();
    // Normalize the caller equality rows in the same way. They own no region.
    let mut equality_rows: Vec<EqualityRow> = Vec::new();
    if let Some(rows) = equalities {
        for (row, &rhs) in rows.matrix.rows().into_iter().zip(&rows.rhs) {
            let scale: f64 = (0..d).map(|j| row[j].abs() * reach[j]).sum::<f64>() + rhs.abs();
            let delta = feasibility_tolerance + k * scale;
            let offset = rhs - (0..d).map(|j| row[j] * lower[j]).sum::<f64>();
            let scaled =
                Array1::from_shape_fn(d, |j| if free[j] { row[j] * widths[j] } else { 0.0 });
            let largest = scaled.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let undecided = || {
                evidence_without_program(
                    PolyhedralOutcome::Undecided,
                    true,
                    row_count,
                    equality_count,
                )
            };
            if !delta.is_finite() || !offset.is_finite() || !largest.is_finite() {
                return Ok(undecided());
            }
            if largest == 0.0 {
                // A constant equality row holds everywhere at offset zero and exactly nowhere otherwise.
                // A design can still meet it within the tolerance, so a nonzero offset cannot decide.
                if offset != 0.0 {
                    return Ok(undecided());
                }
                continue;
            }
            let Some((coefficients, normalized_rhs, norm)) =
                normalized_form(scaled, largest, offset)
            else {
                return Ok(undecided());
            };
            equality_rows.push(EqualityRow {
                e: row.to_owned(),
                rhs,
                delta,
                coefficients,
                normalized_rhs,
                norm,
            });
        }
    }
    let free_columns: Vec<usize> = (0..d).filter(|&j| free[j]).collect();
    // Any point of the box meets every inequality row with s at this bound, so each program is bounded.
    // Without equality rows it is also feasible. Equality rows can make it infeasible, which gives `Undecided`.
    let s_upper = 1.0
        + normalized
            .iter()
            .map(|row| row.rhs.abs() + row.coefficients.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
    let batch = (2 * free_columns.len()).max(8);
    let tolerance = SimplexOptions::default().feasibility_tolerance;
    // Few rows give one direct solve. More rows start from the face rows (and equality rows) alone.
    let mut active: Vec<usize> = if row_count <= batch {
        (0..row_count).collect()
    } else {
        Vec::new()
    };
    let mut is_active = vec![row_count <= batch; row_count];
    let mut evidence = evidence_without_program(
        PolyhedralOutcome::Undecided,
        true,
        row_count,
        equality_count,
    );
    loop {
        let result =
            solve_chebyshev_program(&normalized, &active, &equality_rows, &free_columns, s_upper)?;
        evidence.program_solves += 1;
        evidence.active_rows = active.len();
        evidence.solver_status = Some(result.status.as_str().into());
        evidence.largest_normalized_residual = None;
        evidence.certificate_residual = None;
        evidence.minimax_point = None;
        let Some(value) = result.objective_value.filter(|_| {
            result.status == OptimizationStatus::Optimal
                && result.success
                && result.feasible == Some(true)
        }) else {
            return Ok(evidence);
        };
        evidence.largest_normalized_residual = Some(value);
        // Unit coordinate of coordinate `j` at the program point. Fixed coordinates are zero.
        let mut unit_point = Array1::<f64>::zeros(d);
        for (column, &j) in free_columns.iter().enumerate() {
            unit_point[j] = result.point[column];
        }
        // The minimax-residual point of this program in design coordinates, clamped to the bounds.
        let point = Array1::from_shape_fn(d, |j| {
            (lower[j] + widths[j] * unit_point[j].clamp(0.0, 1.0)).clamp(lower[j], upper[j])
        });
        evidence.minimax_point = point.iter().all(|value| value.is_finite()).then_some(point);
        // Left-out rows whose residual exceeds `s` at the program point, most violated first.
        // Equal violations keep the row order, so the rounds are reproducible.
        let mut violated: Vec<(f64, usize)> = (0..row_count)
            .filter(|&index| !is_active[index])
            .filter_map(|index| {
                let row = &normalized[index];
                let gap = row.coefficients.dot(&unit_point) - row.rhs - value;
                (gap > tolerance * row.rhs.abs().max(1.0)).then_some((gap, index))
            })
            .collect();
        if value >= 0.0 {
            // The full minimum is at least this value, so no interior point exists. Try the certificate.
            if let Some((inequality, equality)) =
                program_multipliers(&result, active.len(), equality_rows.len())
                && let Some((residual, core)) = farkas_residual(
                    &unit_rows,
                    &normalized,
                    &active,
                    inequality,
                    &equality_rows,
                    equality,
                    bounds,
                    &reach,
                )
            {
                evidence.certificate_residual = Some(residual);
                if residual < 0.0 {
                    evidence.outcome = PolyhedralOutcome::Empty;
                    evidence.core = Some(core);
                    return Ok(evidence);
                }
            }
            if violated.is_empty() {
                return Ok(evidence);
            }
        } else if violated.is_empty() {
            // The generation tolerance can leave out a row whose residual lies between `s` and zero.
            // An interior answer needs every left-out row strictly satisfied at the point, so such a row
            // joins the program, and the program is solved again. Rows only join, so the loop ends.
            let not_interior: Vec<usize> = (0..row_count)
                .filter(|&index| !is_active[index])
                .filter(|&index| {
                    let row = &normalized[index];
                    let residual = row.coefficients.dot(&unit_point) - row.rhs;
                    residual >= 0.0 || residual.is_nan()
                })
                .collect();
            if !not_interior.is_empty() {
                for index in not_interior {
                    is_active[index] = true;
                    active.push(index);
                }
                continue;
            }
            if let Some(point) = &evidence.minimax_point {
                evidence.outcome = PolyhedralOutcome::Interior;
                evidence.point = Some(point.clone());
            }
            return Ok(evidence);
        }
        violated.sort_by(|first, second| second.0.total_cmp(&first.0).then(first.1.cmp(&second.1)));
        for &(_, index) in violated.iter().take(batch) {
            is_active[index] = true;
            active.push(index);
        }
    }
}
