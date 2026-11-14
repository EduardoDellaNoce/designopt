//! Decide the intersection of planar and box regions with one linear program.
//!
//! The test returns an interior point (the Chebyshev center of the intersection) or a checked
//! Farkas certificate of emptiness. It trusts no solver output: the interior point is checked like
//! every other witness, and the certificate is checked in original units with rounding allowances.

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
/// In the common-design search they are an outer linear description of the physical feasibility
/// constraint, for example catalogue hull facets: every physically feasible design satisfies them
/// within the feasibility tolerance. Only the linear program uses them; the constraint callback stays
/// authoritative for every witness.
#[derive(Debug, Clone, Serialize)]
pub struct LinearInequalities {
    /// Finite coefficients, one row per inequality and one column per design coordinate.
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
    /// Neither an interior point nor a checked certificate was found.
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
    pub point: Option<Array1<f64>>,
    /// Whether every region has a linear membership description.
    pub is_applicable: bool,
    /// Region and caller inequality rows of the test, after constant rows are removed.
    /// Constraint generation can solve the program with a subset of them (see `active_rows`).
    pub number_rows: usize,
    /// Region and caller rows in the last solved program. It equals `number_rows` for one direct solve.
    pub active_rows: usize,
    /// Simplex solves of the test. Zero when no program ran.
    pub program_solves: usize,
    /// Public status name of the last simplex solve, when one ran.
    pub program_status: Option<String>,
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
    pub certificate_regions: Option<Vec<usize>>,
}

/// Return the evidence of a test that could not use a program, with the given outcome.
fn evidence_without_program(
    outcome: PolyhedralOutcome,
    is_applicable: bool,
    number_rows: usize,
) -> PolyhedralEvidence {
    PolyhedralEvidence {
        outcome,
        point: None,
        is_applicable,
        number_rows,
        active_rows: 0,
        program_solves: 0,
        program_status: None,
        largest_normalized_residual: None,
        certificate_residual: None,
        certificate_regions: None,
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

/// Solve the Chebyshev program on the selected normalized rows, over the free unit coordinates only.
///
/// Inputs: all normalized rows, the indices of the rows in this program, the free coordinate indices,
/// and the finite bound `s_upper` above every row residual of the unit box. Output: the simplex result.
/// The variables are `(v, t)`: `v` holds the free unit coordinates and `t = -s`. The rows are
/// `c · v + t <= r` for each selected row, then `-v_k + t <= 0` and `v_k + t <= 1` for each free
/// coordinate. The bounds are `v in [0, 1]` and `t in [-s_upper, 1]`, and the objective is `-t`.
///
/// Theory: this is `minimize s` with `s` written as `-t`. A fixed coordinate has zero coefficients in
/// every row, so it needs no variable. The simplex starts at the lower bounds, `v = 0` and
/// `t = -s_upper`. That point meets every row, because `s_upper` exceeds every row residual of the
/// box. No row needs an artificial variable, so the simplex skips its feasibility phase (Phase I).
/// The rows keep their meaning, so the row multipliers are the multipliers of `minimize s`.
fn solve_chebyshev_program(
    normalized: &[NormalizedRow],
    selected: &[usize],
    free_columns: &[usize],
    s_upper: f64,
) -> Result<ProgramResult> {
    let f = free_columns.len();
    let total_rows = selected.len() + 2 * f;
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
        constraints: LinearConstraints::new(
            matrix,
            rhs,
            Array2::zeros((0, f + 1)),
            Array1::zeros(0),
        )?,
    };
    solve_linear_program(
        &model,
        &SimplexOptions {
            max_iterations: (total_rows + f + 1).saturating_mul(10).max(1000),
            retain_history: false,
            ..Default::default()
        },
    )
}

/// Share of the largest row multiplier below which a multiplier counts as rounding residue of zero
/// when the empty core is selected. The certificate itself uses every positive multiplier.
const CORE_MULTIPLIER_SHARE: f64 = 1e-9;

/// Check the multipliers of the selected rows as a Farkas certificate in original units.
///
/// Inputs: the physical and normalized rows, the indices of the rows in the solved program, their
/// multipliers in program row order, the common bounds, and the coordinate reach `max(|lower|, |upper|)`.
/// Output: the residual `R - M + rounding` and the sorted regions of the rows that carry the proof, or
/// `None` for a nonfinite residual. A negative residual proves that no accepted point exists.
/// Any nonnegative multipliers of any row subset give a valid proof, so a subset program suffices.
/// A row carries the proof when its multiplier exceeds `CORE_MULTIPLIER_SHARE` of the largest one. A
/// zero multiplier of a degenerate optimum can come back as a tiny positive value; leaving it out keeps
/// the core small. The core is tested again before it is stored, so this choice proves nothing by itself.
fn farkas_residual(
    unit_rows: &[UnitRow],
    normalized: &[NormalizedRow],
    selected: &[usize],
    multipliers: &Array1<f64>,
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
    let minimum: f64 = (0..d).map(|j| (g[j] * lower[j]).min(g[j] * upper[j])).sum();
    let terms = (selected.len() + d + 2) as f64;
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

/// Decide whether the regions, the common bounds, and optional caller rows share a point.
///
/// Inputs: regions of one coordinate width, their finite common bounds (an intersection of their
/// domains and membership boxes), optional caller rows, and the nonnegative feasibility tolerance
/// that applies to the caller rows. Output: the outcome, the interior point, and the evidence.
/// Errors: an input error for rows of another width or nonfinite rows.
///
/// Behavior: every planar cut gives one row `-c · x <= -c · a`, and every box adds no row, because
/// the common bounds already hold its membership box. Another region class gives `NotApplicable`.
/// In domain-normalized coordinates `u = (x - lower) / (upper - lower)`, each row is divided by its
/// Euclidean norm (after a scale by its largest coefficient, so no norm overflows). The program
/// minimizes `s` subject to every normalized row residual `<= s` and every box-face distance `<= s`:
/// its point is the Chebyshev center, the center of the largest inscribed ball. `s < 0` gives
/// `Interior`. Otherwise the row multipliers `y >= 0` are checked as a Farkas certificate in original
/// units: `g = y'A`, `R = y'(b + delta)`, `M = sum(min(g .* lower, g .* upper))`. `R - M + rounding < 0`
/// proves `Empty`. Anything else, including a nonfinite normalized value, is `Undecided`.
///
/// The program is solved by constraint generation when it has more than `max(2 f, 8)` rows for `f`
/// free coordinates: the first program holds the face rows only. After each solve, every left-out row
/// is tested at the program point. The most violated rows, at most `max(2 f, 8)`, join the program,
/// and it is solved again. A solve with `s >= 0` first tries its own multipliers as a certificate.
/// The loop stops at a passing certificate, or when no left-out row is violated. Fewer rows give one
/// direct solve.
///
/// Theory: every accepted point `x` satisfies `A x <= b + delta` and lies in the box, so
/// `g · x <= R` and `g · x >= M`; `R < M` is a contradiction. The allowance `delta` of a planar row
/// covers its membership allowance and the rounding of its membership test and of `c · a`,
/// `delta = t + 2 K Lmax + K sum(|c .* a|)` with `K = max(10, d + 2) * eps`, `Lmax` the largest
/// `sum(|c .* (a - x)|)` over the box, and `t` the explicit tolerance or `K Lmax`. A caller row adds
/// the feasibility tolerance and the rounding of its own evaluation. The Chebyshev center lies far
/// from every boundary, so a thin overlap still yields a robust witness. The program uses `f64`
/// only, so the proof needs no precision rule.
///
/// Constraint generation keeps the decision of one program with all rows, in exact arithmetic. A row
/// subset gives a larger feasible set, so its minimum `s` is a lower bound of the full minimum. A point
/// that meets every left-out row is feasible for the full program, so its value is the full minimum.
/// Multipliers of any row subset that pass the check prove emptiness. Only the returned point can differ
/// when the program has several minimizing points. The dense simplex work grows with the cube of the row
/// count, so a few small programs cost far less than one large program, and they fail less often.
pub fn polyhedral_intersection(
    regions: &[&dyn CandidateRegion],
    bounds: &DesignBox,
    rows: Option<&LinearInequalities>,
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
    let mut planes: Vec<(usize, MembershipHalfSpace)> = Vec::new();
    for (position, region) in regions.iter().enumerate() {
        match region.membership_half_spaces() {
            Some(half_spaces) => planes.extend(half_spaces.into_iter().map(|row| (position, row))),
            None => {
                return Ok(evidence_without_program(
                    PolyhedralOutcome::NotApplicable,
                    false,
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
                let mut evidence =
                    evidence_without_program(PolyhedralOutcome::Empty, true, unit_rows.len());
                evidence.certificate_residual = Some(row.offset + row.delta + rounding);
                evidence.certificate_regions = Some(row.region.into_iter().collect());
                return Ok(evidence);
            }
            if row.offset < 0.0 {
                return Ok(evidence_without_program(
                    PolyhedralOutcome::Undecided,
                    true,
                    unit_rows.len(),
                ));
            }
            continue;
        }
        let unit = scaled.mapv(|value| value / largest);
        let length = unit.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
        let coefficients = unit / length;
        let rhs = row.offset / largest / length;
        let norm = largest * length;
        if !rhs.is_finite() || !norm.is_finite() || coefficients.iter().any(|v| !v.is_finite()) {
            return Ok(evidence_without_program(
                PolyhedralOutcome::Undecided,
                true,
                unit_rows.len(),
            ));
        }
        normalized.push(NormalizedRow {
            coefficients,
            rhs,
            norm,
            unit_row: index,
        });
    }
    let number_rows = normalized.len();
    let free_columns: Vec<usize> = (0..d).filter(|&j| free[j]).collect();
    // Any point of the box meets every row with s at this bound, so each program is feasible and bounded.
    let s_upper = 1.0
        + normalized
            .iter()
            .map(|row| row.rhs.abs() + row.coefficients.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
    let batch = (2 * free_columns.len()).max(8);
    let tolerance = SimplexOptions::default().feasibility_tolerance;
    // Few rows give one direct solve. More rows start from the face rows alone.
    let mut active: Vec<usize> = if number_rows <= batch {
        (0..number_rows).collect()
    } else {
        Vec::new()
    };
    let mut is_active = vec![number_rows <= batch; number_rows];
    let mut evidence = evidence_without_program(PolyhedralOutcome::Undecided, true, number_rows);
    loop {
        let result = solve_chebyshev_program(&normalized, &active, &free_columns, s_upper)?;
        evidence.program_solves += 1;
        evidence.active_rows = active.len();
        evidence.program_status = Some(result.status.as_str().into());
        evidence.largest_normalized_residual = None;
        evidence.certificate_residual = None;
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
        // Left-out rows whose residual exceeds `s` at the program point, most violated first.
        // Equal violations keep the row order, so the rounds are reproducible.
        let mut violated: Vec<(f64, usize)> = (0..number_rows)
            .filter(|&index| !is_active[index])
            .filter_map(|index| {
                let row = &normalized[index];
                let gap = row.coefficients.dot(&unit_point) - row.rhs - value;
                (gap > tolerance * row.rhs.abs().max(1.0)).then_some((gap, index))
            })
            .collect();
        if value >= 0.0 {
            // The full minimum is at least this value, so no interior point exists. Try the certificate.
            if let Some((residual, certificate_regions)) = farkas_residual(
                &unit_rows,
                &normalized,
                &active,
                &result.inequality_multipliers,
                bounds,
                &reach,
            ) {
                evidence.certificate_residual = Some(residual);
                if residual < 0.0 {
                    evidence.outcome = PolyhedralOutcome::Empty;
                    evidence.certificate_regions = Some(certificate_regions);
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
            let not_interior: Vec<usize> = (0..number_rows)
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
            let point = Array1::from_shape_fn(d, |j| {
                (lower[j] + widths[j] * unit_point[j].clamp(0.0, 1.0)).clamp(lower[j], upper[j])
            });
            if point.iter().all(|value| value.is_finite()) {
                evidence.outcome = PolyhedralOutcome::Interior;
                evidence.point = Some(point);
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
