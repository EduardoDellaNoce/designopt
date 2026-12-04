//! Convergence certificates of the sequential minimal optimization (SMO) solvers of the support-vector models.

use ndarray::ArrayView2;

/// Unit roundoff `u = 2^-53` of binary64 arithmetic: every rounded operation has relative error at most `u`,
/// unless its result lies below the normal range.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Smallest positive subnormal number `eta = 2^-1074`. A product below the normal range (underflow) rounds with an
/// absolute error of at most `eta / 2`, and the relative bound `u` does not hold for it. Additions are exact there.
const SMALLEST_SUBNORMAL: f64 = f64::from_bits(1);

/// Return the matrix-vector product `K v`, with each row sum taken by compensated summation.
///
/// Inputs: an `n` by `m` matrix and `m` entries `v`, all finite. Output: the `n` entries of `K v`.
/// Each product rounds once. Neumaier's compensated (Kahan-Babuska) summation then keeps the exact rounding error of
/// each addition and adds the errors back at the end. With the error factor `gamma(k) = k u / (1 - k u)` of `k`
/// rounded operations (Higham 2002, Lemma 3.1), the error of row `k` is at most
/// `(2u + gamma(m - 1)^2) sum_l |K_kl v_l|`, to first order (Ogita, Rump, and Oishi 2005, Proposition 4.5, plus the products).
/// Ordinary summation can lose `gamma(m - 1) sum_l |K_kl v_l|`, which is about `m` times more.
/// A product that underflows adds an absolute error of at most `eta / 2` ([`SMALLEST_SUBNORMAL`]), and the
/// error-free additions stay exact with underflow, so row `k` gains at most `m eta / 2`.
/// [`certify`] states the resulting bound on the recomputed dual gradient.
pub(crate) fn compensated_product(matrix: ArrayView2<'_, f64>, vector: &[f64]) -> Vec<f64> {
    matrix
        .rows()
        .into_iter()
        .map(|row| {
            let mut sum = 0.0_f64;
            let mut correction = 0.0_f64;
            for (&entry, &value) in row.iter().zip(vector) {
                let term = entry * value;
                let next = sum + term;
                // The smaller addend loses its low bits. This difference recovers them exactly.
                correction += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
            sum + correction
        })
        .collect()
}

/// Return the correctly rounded sum of finite terms, and a bound on its rounding error.
///
/// Inputs: finite terms whose partial sums stay finite. Output: `(sum, bound)`. `sum` is the exact sum of the terms,
/// rounded once to the nearest binary64 value (ties to even), and `|sum - exact sum| <= bound = u |sum|`.
/// So `sum` is zero exactly when the exact sum is zero, and a nonzero `sum` has the sign of the exact sum.
///
/// Behavior: each addition splits into its rounded value and its exact rounding error, which is an error-free
/// transformation. The nonzero errors stay in a short list of nonoverlapping partials in increasing magnitude.
/// The exact sum of the partials equals the exact sum of the terms. This is Shewchuk's (1997) expansion arithmetic.
/// The final step adds the partials from the largest one down and stops at the first inexact addition.
/// The smaller partials can then change the result only when the error of that addition is exactly half a unit in
/// the last place (a tie). If the next partial has the sign of that error, the exact sum lies past the tie, and the
/// result moves one unit toward it. Python `math.fsum` uses the same final step.
/// An ordinary sum of the partials is not always correctly rounded: for `[1, 2^-53, 2^-106]` it gives 1, while the
/// correctly rounded sum is `1 + 2^-52`.
///
/// Theory: a correctly rounded value has an error of at most `u |sum|` (Higham 2002, eq. 2.5). Below the normal range,
/// the exact sum is a multiple of the smallest subnormal number, so it is representable, and the error is zero.
pub(crate) fn exact_sum(terms: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let mut partials: Vec<f64> = Vec::new();
    for mut term in terms {
        let mut kept = 0;
        for index in 0..partials.len() {
            let mut other = partials[index];
            if term.abs() < other.abs() {
                std::mem::swap(&mut term, &mut other);
            }
            let high = term + other;
            let low = other - (high - term);
            if low != 0.0 {
                partials[kept] = low;
                kept += 1;
            }
            term = high;
        }
        partials.truncate(kept);
        if term != 0.0 {
            partials.push(term);
        }
    }
    // Add from the largest partial down, until an addition is inexact.
    let mut sum = 0.0;
    let mut error = 0.0;
    let mut next = partials.len();
    if let Some(&largest) = partials.last() {
        sum = largest;
        next -= 1;
        while next > 0 {
            next -= 1;
            let previous = sum;
            sum = previous + partials[next];
            error = partials[next] - (sum - previous);
            if error != 0.0 {
                break;
            }
        }
    }
    // A tie that the smaller partials break: move one unit toward them.
    if next > 0 && error != 0.0 && (error < 0.0) == (partials[next - 1] < 0.0) {
        let step = 2.0 * error;
        let moved = sum + step;
        if moved - sum == step {
            sum = moved;
        }
    }
    (sum, UNIT_ROUNDOFF * sum.abs())
}

/// One stored point of a support-vector dual, as [`certify`] reads it.
pub(crate) struct DualPoint<'a> {
    /// Dual variables `a_t`, each in `[0, upper_t]`.
    pub values: &'a [f64],
    /// Upper bounds `U_t`.
    pub upper: &'a [f64],
    /// Equality signs `s_t`, each +1 or -1.
    pub signs: &'a [f64],
    /// Scores `v_t = -s_t df/da_t`, from a gradient recomputed with [`compensated_product`].
    pub scores: &'a [f64],
    /// Terms whose sum is `-c`, so that the equality residual is `sum(s_t a_t) + sum(constant)`. Empty when `c = 0`.
    pub constant: &'a [f64],
    /// Largest `|K_kl|` of the kernel matrix. It bounds every Hessian entry `|d^2 f / da_t da_u|`.
    pub largest_kernel: f64,
}

/// What a solver does after [`certify`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Verdict {
    /// A feasible point near the stored one has a gap within the tolerance. The solve has converged.
    /// `intercept` names a bounded variable that is free at that feasible point but stays at its bound in storage,
    /// because its move rounds back. Without stored free variables, its score is the intercept.
    Certified { intercept: Option<usize> },
    /// The certificate holds only after these `(variable, value)` moves, which take a bounded variable off its
    /// bound. Apply them, recompute the gradient, and certify again. These moves are the feasibility repair.
    Repair { moves: Vec<(usize, f64)> },
    /// The stored gap exceeds `target`, the largest gap that the rounding allowance leaves. More updates can close it.
    Continue { target: f64 },
    /// No certificate is possible from this point: the allowance reaches the tolerance,
    /// or no variable can absorb the equality residual.
    Failed,
}

/// Evidence of one certificate check.
pub(crate) struct Certificate {
    /// What the solver does next.
    pub verdict: Verdict,
    /// Signed equality residual `sum(s_t a_t) - c`, correctly rounded by [`exact_sum`].
    pub residual: f64,
    /// Rounding allowance that widens the stored gap: `2 E_G + 2 K_max r`, defined in [`certify`].
    pub allowance: f64,
}

/// Decide whether a stored dual point certifies convergence, and how the solver continues otherwise.
///
/// Support-vector regression, the two-class classifier, and the one-class classifier minimize a convex quadratic
/// dual `f(a)` subject to box bounds `0 <= a_t <= U_t` and one equality `sum(s_t a_t) = c`, with signs `s_t = +1`
/// or `-1`. Each solver moves two variables at a time, so each update keeps the equality in exact arithmetic.
/// Rounded arithmetic leaves two errors: the recomputed gradient is not exact, and the stored variables do not
/// meet the equality exactly. This function decides whether a stored point still proves that a feasible point
/// near it solves the dual to the tolerance. That proof is the convergence certificate.
///
/// Terms: the score of variable `t` is `v_t = -s_t df/da_t`. `I_up` holds the variables that can move along their
/// sign, and `I_low` holds those that can move against it. The maximal violating pair gap is
/// `max(v over I_up) - min(v over I_low)`. Moving `a_i` in `I_up` along `s_i` and `a_j` in `I_low` against `s_j`
/// by `lambda` keeps the equality and changes `f` by `-lambda (v_i - v_j)` to first order. A gap of zero or less
/// is therefore the Karush-Kuhn-Tucker (KKT) optimality condition, and the gap measures the distance from
/// optimality.
///
/// Inputs: a point inside its box, finite scores from a recomputed gradient, and a positive tolerance.
/// Output: the verdict, the signed equality residual, and the rounding allowance.
///
/// Behavior: the check computes the stored gap `g` and the equality residual. `r` bounds the size of the exact residual.
/// The allowance is `A = 2 E_G + 2 K_max r`, with the gradient bound `E_G = u (max|v| + 4 K_max sum(a)) + (n + 2) eta`
/// for `n` dual variables and the smallest subnormal number `eta`.
/// When `g > tolerance - A`, the verdict is `Continue` if that difference is positive, else `Failed`.
/// When the exact residual is zero, the verdict is `Certified`. Otherwise variables must absorb the residual.
/// The needed direction is along the sign for a negative residual and against it for a positive one.
/// - Free variables (strictly inside their box) whose room in that direction sums to at least `r` give `Certified`.
/// - Otherwise the free variables move to their bounds in that direction, and a bounded variable that can move in
///   that direction takes the rest. Its score must lie within `tolerance - A` of the extreme score of the bounded
///   variables that can move in that direction. Among these candidates, the smallest `a_t` is chosen, because its
///   rounding is finest. The verdict is `Repair` with these moves. When the only move would be that of the bounded
///   variable and it rounds back, the stored point already is the rounded feasible point: `Certified`, with that
///   variable as the intercept variable.
/// - Without a candidate, the verdict is `Failed`.
///
/// Theory: (1) Gradient rounding. Each score comes from products, compensated row sums, at most one coefficient
/// difference, and one final addition. Each rounds with relative error `u`, so each score is within the first term
/// of `E_G` of its exact value for fewer than 10^7 variables. The relative bound fails for a product that underflows.
/// Each score uses at most `n` products, and each one adds at most `eta / 2`. The term `(n + 2) eta` holds these
/// errors and the underflow of the products that compute the allowance. Without it, tiny kernel entries could round
/// every product and the allowance to zero and certify a point whose exact gap exceeds the tolerance.
/// The exact gap is then at most `g + 2 E_G`.
/// (2) Infeasibility. The gap describes a feasible point only if the residual is zero. The moves that remove the residual
/// total its size, so they change every score by at most `K_max r`, and the gap of the feasible point is at most
/// `g + A` if the set memberships do not grow. A free variable that moves within its room stays in both sets, or reaches
/// a bound and leaves one, so the sets only shrink. A bounded variable that leaves its bound joins the other set, and its
/// score can become the extreme there. After the free variables leave the set of the needed direction, the extreme of
/// that set is the extreme of its bounded members. The gap then stays within `tolerance - A` when the score of the
/// moved variable lies within `tolerance - A` of that extreme. (3) Intercept. With enough free room, the moves can stay
/// hypothetical: the stored free variables fix the intercept, and the moves change their scores by at most `K_max r`.
/// Otherwise, the moved bounded variable becomes the free variable that fixes the intercept of the exact optimum.
/// The intercept of the stored point can then differ by half the interval that the bounded variables allow.
/// The solver therefore makes the moves for real, or uses the score of that variable when its move rounds back.
/// Limitation: a real repair rounds, and repeated repairs can cycle. The solvers accept a repair only when it reduces
/// the residual, and they stop unconverged otherwise. Coefficients so large that their rounding exceeds the
/// tolerance, for example with weights near 1e16, therefore report nonconvergence.
pub(crate) fn certify(point: &DualPoint<'_>, tolerance: f64) -> Certificate {
    let count = point.values.len();
    // Room to move along the sign (I_up when positive) and against it (I_low when positive).
    let rise_room = |t: usize| {
        if point.signs[t] > 0.0 {
            point.upper[t] - point.values[t]
        } else {
            point.values[t]
        }
    };
    let fall_room = |t: usize| {
        if point.signs[t] > 0.0 {
            point.values[t]
        } else {
            point.upper[t] - point.values[t]
        }
    };
    let mut highest = f64::NEG_INFINITY;
    let mut lowest = f64::INFINITY;
    let mut largest_score = 0.0_f64;
    let mut total = 0.0;
    for t in 0..count {
        if rise_room(t) > 0.0 {
            highest = highest.max(point.scores[t]);
        }
        if fall_room(t) > 0.0 {
            lowest = lowest.min(point.scores[t]);
        }
        largest_score = largest_score.max(point.scores[t].abs());
        total += point.values[t];
    }
    // With an empty I_up or I_low, no feasible pair exists, and the stored point is optimal.
    let gap = if highest.is_finite() && lowest.is_finite() {
        (highest - lowest).max(0.0)
    } else {
        0.0
    };
    let equality_terms = |values: &[f64]| {
        exact_sum(
            (0..count)
                .map(|t| point.signs[t] * values[t])
                .chain(point.constant.iter().copied()),
        )
    };
    let (residual, residual_bound) = equality_terms(point.values);
    let reach = residual.abs() + residual_bound;
    let gradient_bound = UNIT_ROUNDOFF * (largest_score + 4.0 * point.largest_kernel * total)
        + (count + 2) as f64 * SMALLEST_SUBNORMAL;
    let allowance = 2.0 * gradient_bound + 2.0 * point.largest_kernel * reach;
    let target = tolerance - allowance;
    let verdict = if gap > target {
        if target > 0.0 {
            Verdict::Continue { target }
        } else {
            Verdict::Failed
        }
    } else if reach == 0.0 {
        Verdict::Certified { intercept: None }
    } else {
        // The exact residual has the sign of `residual`. A negative one needs moves along the sign (rises).
        let rise = residual < 0.0;
        let room = |t: usize| if rise { rise_room(t) } else { fall_room(t) };
        let other_room = |t: usize| if rise { fall_room(t) } else { rise_room(t) };
        let free: Vec<usize> = (0..count)
            .filter(|&t| room(t) > 0.0 && other_room(t) > 0.0)
            .collect();
        let free_room: f64 = free.iter().map(|&t| room(t)).sum();
        if free_room >= reach {
            Verdict::Certified { intercept: None }
        } else {
            // The free variables leave the needed set, so its extreme is that of its bounded members.
            let bounded: Vec<usize> = (0..count)
                .filter(|&t| room(t) > 0.0 && other_room(t) <= 0.0)
                .collect();
            let scores = bounded.iter().map(|&t| point.scores[t]);
            let extreme = if rise {
                scores.fold(f64::NEG_INFINITY, f64::max)
            } else {
                scores.fold(f64::INFINITY, f64::min)
            };
            // A moved bounded variable joins the other set, where its score must not widen the gap beyond the target.
            let mut candidates: Vec<usize> = bounded
                .into_iter()
                .filter(|&t| {
                    room(t) >= reach
                        && if rise {
                            point.scores[t] >= extreme - target
                        } else {
                            point.scores[t] <= extreme + target
                        }
                })
                .collect();
            candidates.sort_by(|&a, &b| point.values[a].total_cmp(&point.values[b]));
            match candidates.first() {
                None => Verdict::Failed,
                Some(&first) => {
                    // The free variables move to their bounds in the needed direction.
                    let mut values = point.values.to_vec();
                    let mut moves = Vec::new();
                    for &t in &free {
                        values[t] = if rise == (point.signs[t] > 0.0) {
                            point.upper[t]
                        } else {
                            0.0
                        };
                        moves.push((t, values[t]));
                    }
                    // One bounded variable takes the rest, unless its move rounds back.
                    let (rest, _) = equality_terms(&values);
                    let taken = candidates.iter().find_map(|&t| {
                        let value = (values[t] - point.signs[t] * rest).clamp(0.0, point.upper[t]);
                        (value != values[t]).then_some((t, value))
                    });
                    moves.extend(taken);
                    if moves.is_empty() {
                        Verdict::Certified {
                            intercept: Some(first),
                        }
                    } else {
                        Verdict::Repair { moves }
                    }
                }
            }
        }
    };
    Certificate {
        verdict,
        residual,
        allowance,
    }
}

#[cfg(test)]
#[path = "../tests/private/dual_certificate_sums.rs"]
mod exact_sum_rounding;
