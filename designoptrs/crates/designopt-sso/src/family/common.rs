//! Find and verify a design that several candidate regions share.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::verification::{VerificationModel, linear_check, solve_subproblem, validate_residuals};
use super::*;
use designopt_core::{DeficitScore, DeficitScoringPolicy, score_deficits_with_callbacks};
use std::borrow::Cow;
use std::cell::RefCell;

/// Intersection of the product domains and the membership boxes of several regions.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CertifiedCommonBounds {
    /// The domains or the membership boxes are disjoint, which proves that no common design exists.
    Empty,
    /// The finite admissible bounds. A design inside them still needs the membership check.
    Bounded(DesignBox),
}

/// Intersect the product domain of every region and each membership box that a region declares.
///
/// The declared domain bounds every family design, also for a region whose classifier is unbounded.
///
/// # Errors
///
/// `InvalidInput` for an empty region list or regions of different dimensions.
pub fn certified_common_bounds(regions: &[&dyn CandidateRegion]) -> Result<CertifiedCommonBounds> {
    validate_regions(regions)?;
    let mut boxes = regions
        .iter()
        .map(|region| region.bounds().clone())
        .collect::<Vec<_>>();
    boxes.extend(
        regions
            .iter()
            .filter_map(|region| region.membership_box().cloned()),
    );
    Ok(match intersect_boxes(&boxes)? {
        Some(bounds) => CertifiedCommonBounds::Bounded(bounds),
        None => CertifiedCommonBounds::Empty,
    })
}

/// Return the bounds of [`certified_common_bounds`], or `None` for a certified empty intersection.
///
/// A nonempty box is an outer envelope, not a common-design witness.
///
/// # Errors
///
/// The errors of [`certified_common_bounds`].
pub fn common_bounds(regions: &[&dyn CandidateRegion]) -> Result<Option<DesignBox>> {
    Ok(match certified_common_bounds(regions)? {
        CertifiedCommonBounds::Empty => None,
        CertifiedCommonBounds::Bounded(bounds) => Some(bounds),
    })
}

/// Classify one finite sample-major matrix and retain each region's raw score.
pub(super) fn classify_region_scores(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
) -> Result<(Array1<bool>, Array2<f64>)> {
    let dimension = validate_regions(regions)?;
    if designs.ncols() != dimension || designs.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "designs must be a finite sample-major matrix of the region width".into(),
        ));
    }
    let mut inside = Array1::from_elem(designs.nrows(), true);
    let mut scores = Array2::zeros((designs.nrows(), regions.len()));
    for (column, region) in regions.iter().enumerate() {
        let classified = region
            .classify(designs)
            .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
        if classified.is_inside.len() != designs.nrows()
            || classified.score.len() != designs.nrows()
            || classified.score.iter().any(|score| score.is_nan())
        {
            return Err(DesignOptError::Evaluation(
                "region classification must return one non-NaN score and membership per row".into(),
            ));
        }
        for row in 0..designs.nrows() {
            let accepts = classified.is_inside[row] && classified.score[row] != f64::INFINITY;
            inside[row] &= accepts;
            scores[[row, column]] = if !accepts && classified.score[row] <= 0.0 {
                f64::INFINITY
            } else {
                classified.score[row]
            };
        }
    }
    Ok((inside, scores))
}

/// Optional callbacks of the variant score. Each one replaces a built-in rule of the policy.
///
/// Each callback receives the region-score rows of its kind and the expanded positive weights of the
/// scored regions, once per scored batch. It returns one finite value per row, of either sign. A row
/// with a positive-infinity score never reaches a callback. The value ranks rows only: membership fixes
/// the sign of the membership-signed score, so a callback cannot make a rejected design a witness.
#[derive(Default)]
pub struct VariantScorers<'a> {
    /// Rank satisfying region-score rows. Inactive scores arrive as NaN.
    pub variant_good: Option<&'a mut dyn DeficitScore>,
    /// Rank violating region-score rows. Nonpositive and inactive scores arrive as zero.
    pub variant_bad: Option<&'a mut dyn DeficitScore>,
}

impl VariantScorers<'_> {
    /// Return true when the caller supplied at least one callback.
    pub(super) fn is_supplied(&self) -> bool {
        self.variant_good.is_some() || self.variant_bad.is_some()
    }

    /// Lend both callbacks for a shorter lifetime, for example to one group search.
    pub(super) fn reborrow(&mut self) -> VariantScorers<'_> {
        VariantScorers {
            variant_good: self
                .variant_good
                .as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
            variant_bad: self
                .variant_bad
                .as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
        }
    }
}

/// Rule, weights, and callbacks that aggregate the region scores of one design row.
pub(super) struct VariantScoring<'s, 'a> {
    /// Score the region scores as requirement deficits when true; take the largest one otherwise.
    pub use_variant_score: bool,
    /// Built-in rules for the rows that no callback ranks.
    pub policy: DeficitScoringPolicy,
    /// Weights of the scored regions, in region order: `None` (unit weights), one entry for every
    /// region, or one entry per region. The caller checks them.
    pub weights: Option<ArrayView1<'s, f64>>,
    /// Optional callbacks that replace the built-in rules.
    pub scorers: &'s mut VariantScorers<'a>,
}

/// Return the error of variant-score weights that are not positive finite values of a valid width.
fn variant_weight_error() -> DesignOptError {
    DesignOptError::InvalidInput(
        "variant_score_weights must be positive finite values with scalar or region width".into(),
    )
}

/// Require positive finite variant-score weights and, when `regions` is given, one entry or one entry
/// per region of the call. `None` (unit weights) always passes. An empty vector passes for zero regions.
pub(super) fn check_variant_weights(
    weights: Option<ArrayView1<'_, f64>>,
    regions: Option<usize>,
) -> Result<()> {
    if let Some(weights) = weights
        && (weights
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || regions.is_some_and(|count| weights.len() != 1 && weights.len() != count))
    {
        return Err(variant_weight_error());
    }
    Ok(())
}

/// Return the variant-score weights of the regions `members` of a call with one weight per region.
///
/// A subset search, a finder witness check, and a group coverage column score the regions of their
/// members only, so they take the member entries in member order. A length-1 vector applies unchanged
/// to every subset, and `None` (unit weights) stays `None`.
pub(super) fn member_weights(
    weights: Option<&Array1<f64>>,
    members: &[usize],
) -> Option<Array1<f64>> {
    weights.map(|values| {
        if values.len() == 1 {
            values.clone()
        } else {
            members.iter().map(|&member| values[member]).collect()
        }
    })
}

/// Aggregate raw region scores, then sign their magnitude from actual membership.
///
/// With the variant score, the region scores of a row are requirement deficits, scored by
/// `score_deficits_with_callbacks` with the weights, rules, and callbacks of `scoring`. Without it, the
/// aggregate is the largest region score. A row inside every region, without a positive-infinity score,
/// gets `-|s|`; any other row gets `max(|s|, f64::MIN_POSITIVE)`.
pub(super) fn signed_scores(
    inside: &Array1<bool>,
    raw: &Array2<f64>,
    scoring: &mut VariantScoring<'_, '_>,
) -> Result<Array1<f64>> {
    let aggregate = if scoring.use_variant_score {
        let scorers = &mut *scoring.scorers;
        score_deficits_with_callbacks(
            raw.view(),
            scoring.weights,
            &scoring.policy,
            scorers
                .variant_good
                .as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
            scorers
                .variant_bad
                .as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
        )?
        .1
    } else {
        Array1::from_iter(
            raw.rows()
                .into_iter()
                .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        )
    };
    Ok(Array1::from_iter(aggregate.iter().zip(inside).map(
        |(&score, &member)| {
            if member && score != f64::INFINITY {
                -score.abs()
            } else {
                score.abs().max(f64::MIN_POSITIVE)
            }
        },
    )))
}

/// Return authoritative common membership and a membership-signed aggregate score.
pub(super) fn classify_common_rows(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    scoring: &mut VariantScoring<'_, '_>,
) -> Result<(Array1<bool>, Array1<f64>)> {
    let (inside, raw) = classify_region_scores(designs, regions)?;
    let scores = signed_scores(&inside, &raw, scoring)?;
    Ok((inside, scores))
}

/// Return one membership-signed score per design row, with the default variant score.
///
/// `use_variant_score = true` scores the region scores with the default policy and unit weights;
/// `false` takes the largest region score. [`component_cumulative_score_with_policy`] defines the score
/// and takes other weights and rules.
///
/// # Errors
///
/// `InvalidInput` for an empty region list, regions of different dimensions, or designs that are not
/// finite or not of the region width. `Evaluation` when a region classification fails or returns a NaN
/// score or another row count.
pub fn component_cumulative_score(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    use_variant_score: bool,
) -> Result<Array1<f64>> {
    let mut scorers = VariantScorers::default();
    Ok(classify_common_rows(
        designs,
        regions,
        &mut VariantScoring {
            use_variant_score,
            policy: DeficitScoringPolicy::default(),
            weights: None,
            scorers: &mut scorers,
        },
    )?
    .1)
}

/// Return one membership-signed variant score per design row, with explicit weights, rules, and callbacks.
///
/// The region scores `d_i` of a row are requirement deficits: `-inf` marks an inactive score, and `+inf`
/// rejects the row. [`designopt_core::score_deficits`] defines the rules of `policy` (by default the
/// geometric mean of a satisfying row and the Euclidean norm of a violating row). `weights` holds positive
/// finite values: `None` for unit weights, one entry for every region, or one entry per region. `scorers`
/// replace the built-in rules. Membership then fixes the sign of the aggregate `s`: a row inside every
/// region gets `-|s|`, and any other row `max(|s|, f64::MIN_POSITIVE)`. The score is therefore at most zero
/// exactly when every region accepts the row, whatever the rules.
///
/// With the default rules, region scores `[-1, -4]` inside both regions give `-2`. The scores `[3, -4]`
/// outside the first region give `3`, and `6` with the weights `[2, 2]`.
///
/// # Errors
///
/// - `InvalidInput`, before any classification, for invalid weights, and the input errors of
///   [`component_cumulative_score`].
/// - `Evaluation` for the region errors of [`component_cumulative_score`], and when a callback returns a
///   nonfinite value. Callback errors propagate.
pub fn component_cumulative_score_with_policy(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    policy: &DeficitScoringPolicy,
    weights: Option<ArrayView1<'_, f64>>,
    scorers: &mut VariantScorers<'_>,
) -> Result<Array1<f64>> {
    validate_regions(regions)?;
    check_variant_weights(weights, Some(regions.len()))?;
    Ok(classify_common_rows(
        designs,
        regions,
        &mut VariantScoring {
            use_variant_score: true,
            policy: *policy,
            weights,
            scorers,
        },
    )?
    .1)
}

/// Return the coverage score of each group, then the physical inequalities of each group, per packed row.
///
/// Each row of `designs` is a packed design: one region-width block per group of `assignment`, in group
/// order. One region per product variant. The coverage score of a group is the membership-signed score of
/// its block in the regions of its members ([`component_cumulative_score`]); `use_variant_score` selects
/// the score as there. The physical inequalities are the raw values of `constraint` on each block, with no
/// tolerance applied. [`component_product_family_constraints_with_policy`] takes other weights, rules, and
/// callbacks.
///
/// # Errors
///
/// - `InvalidInput` for invalid regions, an assignment of another width than the region count, packed
///   designs that are not finite or not of the packed width, or zero rows with a `constraint`.
/// - `Evaluation` for a failed classification, a NaN residual, or residual widths that change between
///   calls. Callback errors propagate.
pub fn component_product_family_constraints(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    assignment: &AssignmentScheme,
    use_variant_score: bool,
    constraint: Option<&mut VariantConstraint<'_>>,
) -> Result<Array2<f64>> {
    let mut scorers = VariantScorers::default();
    family_constraint_rows(
        designs,
        regions,
        assignment,
        use_variant_score,
        &DeficitScoringPolicy::default(),
        None,
        &mut scorers,
        constraint,
    )
}

/// Return the rows of [`component_product_family_constraints`] with explicit variant-score weights, rules,
/// and callbacks.
///
/// The variant score is on. `weights` holds one entry for every region, or one entry per region (one per
/// product variant). Each group column uses the weights of its members, in member order; a length-1 vector
/// applies to every group. [`component_cumulative_score_with_policy`] defines the coverage score.
///
/// # Errors
///
/// The errors of [`component_product_family_constraints`], and `InvalidInput` for invalid weights,
/// before any classification.
#[allow(
    clippy::too_many_arguments,
    reason = "Packed designs, regions, assignment, the three variant-score inputs, and the constraint are distinct inputs."
)]
pub fn component_product_family_constraints_with_policy(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    assignment: &AssignmentScheme,
    policy: &DeficitScoringPolicy,
    weights: Option<ArrayView1<'_, f64>>,
    scorers: &mut VariantScorers<'_>,
    constraint: Option<&mut VariantConstraint<'_>>,
) -> Result<Array2<f64>> {
    family_constraint_rows(
        designs, regions, assignment, true, policy, weights, scorers, constraint,
    )
}

/// Build the coverage and physical rows of both family-constraint functions. See
/// `component_product_family_constraints_with_policy` for the inputs and the member-weight rule.
#[allow(
    clippy::too_many_arguments,
    reason = "Packed designs, regions, assignment, the four variant-score inputs, and the constraint are distinct inputs."
)]
fn family_constraint_rows(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    assignment: &AssignmentScheme,
    use_variant_score: bool,
    policy: &DeficitScoringPolicy,
    weights: Option<ArrayView1<'_, f64>>,
    scorers: &mut VariantScorers<'_>,
    mut constraint: Option<&mut VariantConstraint<'_>>,
) -> Result<Array2<f64>> {
    let width = validate_regions(regions)?;
    let groups = assignment.number_of_groups();
    if assignment.groups().len() != regions.len()
        || groups == 0
        || designs.ncols()
            != groups
                .checked_mul(width)
                .ok_or_else(|| DesignOptError::InvalidInput("family width overflow".into()))?
        || designs.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "packed designs must match the region width and assignment groups".into(),
        ));
    }
    check_variant_weights(weights, Some(regions.len()))?;
    if designs.nrows() == 0 && constraint.is_some() {
        return Err(DesignOptError::InvalidInput(
            "one row is required to determine physical constraint width".into(),
        ));
    }
    let memberships = assignment.memberships();
    let weights = weights.map(|values| values.to_owned());
    let group_weights: Vec<Option<Array1<f64>>> = memberships
        .iter()
        .map(|members| member_weights(weights.as_ref(), members))
        .collect();
    let mut rows = Vec::new();
    let mut residual_width = None;
    for design in designs.rows() {
        let mut scores = Vec::new();
        let mut physical = Vec::new();
        for (group, members) in memberships.iter().enumerate() {
            let block = design.slice_axis(
                ndarray::Axis(0),
                ndarray::Slice::from(group * width..(group + 1) * width),
            );
            let selected = members.iter().map(|&i| regions[i]).collect::<Vec<_>>();
            scores.push(
                classify_common_rows(
                    block.insert_axis(ndarray::Axis(0)),
                    &selected,
                    &mut VariantScoring {
                        use_variant_score,
                        policy: *policy,
                        weights: group_weights[group].as_ref().map(|values| values.view()),
                        scorers: &mut *scorers,
                    },
                )?
                .1[0],
            );
            if let Some(callback) = constraint.as_mut() {
                let raw = callback(block)?;
                if raw.iter().any(|value| value.is_nan()) {
                    return Err(DesignOptError::Evaluation(
                        "constraint_function must not contain NaN".into(),
                    ));
                }
                if residual_width.is_some_and(|previous| previous != raw.len()) {
                    return Err(DesignOptError::Evaluation(
                        "constraint_function returned inconsistent residual widths".into(),
                    ));
                }
                residual_width = Some(raw.len());
                physical.extend(raw);
            }
        }
        scores.extend(physical);
        rows.push(scores);
    }
    let columns = rows.first().map_or(groups, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .map_err(|error| DesignOptError::Numerical(error.to_string()))
}

/// Controls of a common-design search ([`find_common_design_with_execution`]).
///
/// The defaults rank the retained samples, refine with one local sequential quadratic programming solve,
/// and run the linear-program test last.
#[derive(Debug, Clone)]
pub struct CommonDesignOptions {
    /// Caller candidate designs, finite and of the region width. They join the retained samples in the
    /// first step; a design outside the common bounds can only become the diagnostic proposal.
    /// Default: empty.
    pub known_designs: Vec<Array1<f64>>,
    /// Add the retained inside samples of each region to the candidates of the first step.
    /// Default: `true`.
    pub check_existing_samples: bool,
    /// Return before the score search when a candidate of the first step passes every check. Faster, but
    /// the witness is not refined. Default: `false`.
    pub stop_when_existing_feasible: bool,
    /// Run the score search after the first step. Default: `true`.
    pub check_score_optimization: bool,
    /// Rank of the candidates of the first step. Default: [`SampleRanking::WorstCase`].
    pub existing_sample_ranking: SampleRanking,
    /// Start of the score search, finite and inside the common bounds. `None` starts from the best
    /// candidate of the first step, or from the midpoint of the common bounds. Default: `None`.
    pub initial_design: Option<Array1<f64>>,
    /// Aggregate the region scores with the variant score; `false` takes the largest region score.
    /// Default: `true`.
    pub use_variant_score: bool,
    /// Built-in rules of the variant score ([`component_cumulative_score_with_policy`]).
    /// Default: [`DeficitScoringPolicy::default`].
    ///
    /// The variant score reaches the solver cost, the membership inequality of the solver, the
    /// [`SampleRanking::Cumulative`] rank, the comparison of the refinement with the retained witness, and
    /// the witness check of a caller finder. It ranks designs only. A rule other than the default needs
    /// `use_variant_score` and no custom [`CommonDesignExecution::score`].
    pub variant_score_policy: DeficitScoringPolicy,
    /// Positive finite variant-score weights. `None` gives unit weights. Default: `None`.
    ///
    /// A direct search takes one entry for every region or one entry per region. The grouping and family
    /// functions take one entry per product variant of the call, and each subset search uses the entries
    /// of its members in member order. A common factor of all weights leaves the score of a satisfying
    /// row unchanged, but scales the violation norm. Weights need `use_variant_score` and no custom
    /// [`CommonDesignExecution::score`].
    pub variant_score_weights: Option<Array1<f64>>,
    /// Absolute allowance, finite and nonnegative, of the physical residuals and of the residuals of
    /// `linear_inequalities` and `linear_equalities`. Bounds and membership stay exact.
    /// Default: [`DEFAULT_FEASIBILITY_TOLERANCE`].
    pub feasibility_tolerance: f64,
    /// Method and controls of the score search.
    /// Default: [`ContinuousSearchMethod::SequentialQuadraticProgramming`] with the other defaults of
    /// [`ContinuousSearchOptions`].
    pub search: ContinuousSearchOptions,
    /// Run the linear-program test when no earlier step kept a witness and every region is planar or a
    /// box. `false` keeps the sampled and numerical search alone. Default: `true`.
    pub check_with_linear_program: bool,
    /// When the linear-program test runs. No effect when `check_with_linear_program` is `false`.
    /// Default: [`LinearProgramPlacement::AfterScoreSearch`].
    pub linear_program_placement: LinearProgramPlacement,
    /// Outer linear description of the physical constraint, used only by the linear-program test. Every
    /// physically feasible design must satisfy these rows within `feasibility_tolerance`; the constraint
    /// callback still decides every witness. Default: `None`.
    pub physical_linear_inequalities: Option<LinearInequalities>,
    /// Hard linear inequality rows `A x <= b` of every witness, one column per design coordinate.
    /// Default: `None`.
    ///
    /// A residual `a x - b` passes at most `feasibility_tolerance`, and a nonfinite residual rejects the
    /// design. The rows filter the candidates of the first step, reach the score search as solver rows,
    /// take part in every check, and enter the linear-program test before the physical rows. The family
    /// searches reject them here and take their rows per assignment ([`PreparedFamilyAssignment`]).
    pub linear_inequalities: Option<LinearInequalities>,
    /// Hard linear equality rows `E x = e` of every witness: `|e_row x - e| <= feasibility_tolerance`.
    /// Otherwise as `linear_inequalities`. Default: `None`.
    pub linear_equalities: Option<LinearEqualities>,
}

/// Position of the linear-program intersection test in the common-design search.
///
/// The test runs only when the first step kept no witness. Its certificate of emptiness is a proof, so
/// an earlier test never changes the outcome of an empty subset; it changes which work runs. The program
/// point of the test ([`PolyhedralEvidence::minimax_point`]) is a witness candidate, and the search checks
/// it like every other witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LinearProgramPlacement {
    /// Run the test as the last step, when the score search kept no witness either. This is the default.
    /// A subset without a common design pays the complete score search before the proof.
    #[default]
    AfterScoreSearch,
    /// Run the test before the score search. A certificate of emptiness then ends the search without
    /// the score search, so its callbacks, evaluations, and random draws do not occur. A checked
    /// program point becomes the witness and the solver start (unless `initial_design` is given);
    /// the score search can still replace it with a better design. Cost: a subset that the score
    /// search alone would resolve pays one linear program more. The test does not run a second time.
    BeforeScoreSearch,
    /// As `BeforeScoreSearch`, and a checked program point ends the search without the score search.
    /// The score search remains the fallback for an inapplicable test, a test without a point, and a
    /// point that fails its check. Tradeoff: the witness is the program point, not the design with the
    /// best aggregate score, so witness designs, scores, reasons, and later solver starts change, and
    /// fewer random numbers are drawn. This reduces search thoroughness.
    WitnessBeforeScoreSearch,
}

impl Default for CommonDesignOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            known_designs: Vec::new(),
            check_existing_samples: true,
            stop_when_existing_feasible: false,
            check_score_optimization: true,
            existing_sample_ranking: SampleRanking::WorstCase,
            initial_design: None,
            use_variant_score: true,
            variant_score_policy: DeficitScoringPolicy::default(),
            variant_score_weights: None,
            feasibility_tolerance: DEFAULT_FEASIBILITY_TOLERANCE,
            search: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                ..Default::default()
            },
            check_with_linear_program: true,
            linear_program_placement: LinearProgramPlacement::AfterScoreSearch,
            physical_linear_inequalities: None,
            linear_inequalities: None,
            linear_equalities: None,
        }
    }
}

impl CommonDesignOptions {
    /// Check the controls that need no region. The search checks the widths against the regions.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid tolerance or search control, linear rows with a nonfinite entry or
    /// another right-hand side count than rows, a nonpositive or nonfinite weight, or a custom rule or
    /// weights with `use_variant_score = false` (the largest region score uses neither).
    pub fn validate(&self) -> Result<()> {
        validate_feasibility_tolerance(self.feasibility_tolerance)?;
        self.search.validate()?;
        let inequalities = self
            .linear_inequalities
            .as_ref()
            .map(|rows| (&rows.matrix, &rows.rhs));
        let equalities = self
            .linear_equalities
            .as_ref()
            .map(|rows| (&rows.matrix, &rows.rhs));
        if inequalities
            .into_iter()
            .chain(equalities)
            .any(|(matrix, rhs)| !linear_rows_are_valid(matrix, rhs))
        {
            return Err(DesignOptError::InvalidInput(
                "linear rows need finite coefficients and one right-hand side per row".into(),
            ));
        }
        check_variant_weights(
            self.variant_score_weights
                .as_ref()
                .map(|weights| weights.view()),
            None,
        )?;
        if !self.use_variant_score && self.custom_variant_score() {
            return Err(variant_score_needs_flag());
        }
        Ok(())
    }

    /// Return true when the variant-score rules or weights differ from the defaults.
    pub(super) fn custom_variant_score(&self) -> bool {
        self.variant_score_policy != DeficitScoringPolicy::default()
            || self.variant_score_weights.is_some()
    }
}

/// Return whether linear rows have finite coefficients and right-hand sides and one right-hand side per row.
pub(super) fn linear_rows_are_valid(matrix: &Array2<f64>, rhs: &Array1<f64>) -> bool {
    matrix.nrows() == rhs.len() && matrix.iter().chain(rhs).all(|value| value.is_finite())
}

/// Require `dimension` columns, the region width, in the hard linear rows of the options.
///
/// Every product `A x` of a witness check needs this width, so the common-design search and the grouping
/// functions run this check before any search or finder call.
pub(super) fn check_linear_row_width(
    options: &CommonDesignOptions,
    dimension: usize,
) -> Result<()> {
    let inequalities = options
        .linear_inequalities
        .as_ref()
        .map(|rows| &rows.matrix);
    let equalities = options.linear_equalities.as_ref().map(|rows| &rows.matrix);
    if inequalities
        .into_iter()
        .chain(equalities)
        .any(|matrix| matrix.ncols() != dimension)
    {
        return Err(DesignOptError::InvalidInput(
            "linear rows need one column per design coordinate".into(),
        ));
    }
    Ok(())
}

/// Return the caller inequality rows of the linear-program test: the hard linear rows, then the physical rows.
///
/// Either part can be absent; the result is `None` without both, and a single part is borrowed. The caller
/// equality rows of the test are `linear_equalities`. The test relaxes every caller row by
/// `feasibility_tolerance`, the allowance of the hard linear check, so a certificate excludes every design
/// that the search could accept. Two parts with different column counts are an input error.
pub(super) fn caller_rows(
    options: &CommonDesignOptions,
) -> Result<Option<Cow<'_, LinearInequalities>>> {
    Ok(
        match (
            options.linear_inequalities.as_ref(),
            options.physical_linear_inequalities.as_ref(),
        ) {
            (None, None) => None,
            (Some(rows), None) | (None, Some(rows)) => Some(Cow::Borrowed(rows)),
            (Some(linear), Some(physical)) => {
                let matrix =
                    ndarray::concatenate(Axis(0), &[linear.matrix.view(), physical.matrix.view()])
                        .map_err(|_| {
                            DesignOptError::InvalidInput(
                                "linear rows need finite coefficients of the region width and one right-hand side per row"
                                    .into(),
                            )
                        })?;
                let rhs = linear.rhs.iter().chain(&physical.rhs).copied().collect();
                Some(Cow::Owned(LinearInequalities { matrix, rhs }))
            }
        },
    )
}

/// Return the error of a variant-score input together with `use_variant_score` false.
fn variant_score_needs_flag() -> DesignOptError {
    DesignOptError::InvalidInput("variant scoring requires use_variant_score".into())
}

/// Reject a variant-score input that the search would not use, before any model work.
///
/// `custom_options` is true when the rules or weights of the options differ from the defaults. A custom
/// rule, weights, or a callback of `execution.variant_scorers` needs `use_variant_score`, because the
/// largest region score uses none of them. They also need the default common-design score, because a
/// custom `execution.score` replaces the variant score.
pub(super) fn validate_variant_scoring(
    use_variant_score: bool,
    custom_options: bool,
    execution: &CommonDesignExecution<'_>,
) -> Result<()> {
    if !(custom_options || execution.variant_scorers.is_supplied()) {
        return Ok(());
    }
    if !use_variant_score {
        return Err(variant_score_needs_flag());
    }
    if execution.score.is_some() {
        return Err(DesignOptError::InvalidInput(
            "variant scoring requires the default common-design score".into(),
        ));
    }
    Ok(())
}

/// Callbacks of one common-design call. The caller keeps ownership of every callback.
#[derive(Default)]
pub struct CommonDesignExecution<'a> {
    /// Physical inequality constraint on one component design. Default: none.
    pub constraint: Option<&'a mut VariantConstraint<'a>>,
    /// Custom score that replaces the variant score. Membership still fixes its sign. Default: none.
    pub score: Option<&'a mut CommonScore<'a>>,
    /// Finite guidance residuals for the solver, after the physical and score residuals. They never
    /// replace the membership check. Default: none.
    pub membership_residual: Option<&'a mut MembershipResidual<'a>>,
    /// Caller solver of the score search. Its observations never select the returned design.
    /// Default: none, the method of [`CommonDesignOptions::search`].
    pub optimizer: Option<&'a mut dyn FamilyContinuousOptimizer>,
    /// Callbacks of the variant score, used with the weights of [`CommonDesignOptions`]. They need
    /// `use_variant_score` and no custom `score`. Default: none, the built-in rules.
    pub variant_scorers: VariantScorers<'a>,
}

/// Result of a common-design search: a verified witness, a proof of emptiness, or a search miss.
#[derive(Debug, Clone, Serialize)]
pub struct CommonDesignResult {
    /// Evidence status of the search.
    pub outcome: SearchOutcome,
    /// The witness for `Feasible`. For `SearchMiss`, the best unverified proposal, when one exists.
    pub design: Option<Array1<f64>>,
    /// Membership-signed score of `design`, or `+inf` without a design.
    pub score: Option<f64>,
    /// Admissible common bounds ([`certified_common_bounds`]), when nonempty.
    pub bounds: Option<DesignBox>,
    /// Why the solver stopped. This does not certify a global optimum.
    pub termination: FamilyTermination,
    /// Work of this search, counted also without history.
    pub diagnostics: FamilyDiagnostics,
    /// Solver trials and counts, when the score search ran.
    pub search: Option<ContinuousSearchResult>,
    /// Output of the caller or built-in local solver, when it ran.
    pub adapter_output: Option<ContinuousOptimizerOutput>,
    /// Checks of the solver start and proposal, when the score search ran.
    pub evidence: Option<SubproblemEvidence>,
    /// Which step decided the outcome.
    pub reason: CommonDesignReason,
    /// Evidence of the linear-program test. `None` when it did not run.
    pub linear_program: Option<PolyhedralEvidence>,
}

/// Which step decided a common-design outcome. A reason explains the search; it certifies nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CommonDesignReason {
    /// No region was supplied.
    NoRegions,
    /// The region bounds have an empty intersection.
    DisjointBounds,
    /// The caller disabled score optimization.
    ScoreSearchDisabled,
    /// The caller cancelled the search.
    Cancelled,
    /// A known or sampled design met the requirements of every region.
    ExistingDesign,
    /// The verified solver proposal met the requirements of every region.
    ScoreSearchProposal,
    /// The verified solver start met the requirements of every region.
    ScoreSearchStart,
    /// The search ended without a verified design. This does not prove infeasibility.
    ScoreSearchMiss,
    /// The evaluation budget ended the search.
    EvaluationBudget,
    /// The subset contains a subset already certified infeasible.
    CertifiedInfeasibleSubset,
    /// The subset contains a finder-infeasible subset and no certified infeasible subset, and
    /// `trust_finder_infeasibility` is set.
    FinderInfeasibleSubset,
    /// A sampled witness met the requirements of every region.
    SampledWitness,
    /// A caller-supplied finder returned this answer.
    ConfiguredFinder,
    /// The verified point of the linear-program test met the requirements of every region: the Chebyshev
    /// center of an interior test or the minimax-residual point of an undecided test.
    LinearProgram,
    /// A checked Farkas certificate of the linear-program test proves that the regions share no design.
    LinearProgramCertificate,
}

/// Construct unavailable common-design evidence without a fabricated witness.
pub(super) fn unavailable_common(
    outcome: SearchOutcome,
    bounds: Option<DesignBox>,
    reason: CommonDesignReason,
) -> CommonDesignResult {
    CommonDesignResult {
        outcome,
        design: None,
        score: Some(f64::INFINITY),
        bounds,
        termination: FamilyTermination::Complete,
        diagnostics: FamilyDiagnostics::default(),
        search: None,
        adapter_output: None,
        evidence: None,
        reason,
        linear_program: None,
    }
}

/// Classifications of retained rows, kept for one grouping or family call.
///
/// Entry `(owner, classifier)` holds the acceptance flags and the scores of the rows of `owner` in the
/// region `classifier`, both given as positions in the call's region list. Owner `None` stands for the
/// known designs. A subset search assembles the classification of its pool from these entries, so each
/// pair of row block and region is classified once per call, instead of once per subset that holds both.
/// This assumes that a region classifies each row independently of the other rows of its batch, which
/// holds for the built-in regions. Searches with a dynamic region do not use the table.
#[derive(Default)]
pub(super) struct PoolClassifications {
    entries: std::collections::HashMap<PoolKey, PoolEntry>,
}

/// Owner block (`None` for the known designs) and classifier region of one stored classification.
type PoolKey = (Option<usize>, usize);
/// Acceptance flags and scores of the rows of one block in one region, as `classify_region_scores` gives them.
type PoolEntry = (Array1<bool>, Array1<f64>);
/// A checked common design and its membership-signed score.
type Witness = (Array1<f64>, f64);

/// Evidence from earlier searches of the same call that a subset search can reuse.
#[derive(Default)]
pub(super) struct SearchReuse<'t> {
    /// Evidence of an earlier linear-program test of the same subset.
    pub linear_program: Option<&'t PolyhedralEvidence>,
    /// Stored pool classifications, and the positions of the searched regions in the call's list.
    pub pool: Option<(&'t mut PoolClassifications, &'t [usize])>,
    /// Variant-score weights of the searched regions, in their order, that a grouping or family call
    /// selected from its per-variant `variant_score_weights` (see `member_weights`). They replace the
    /// option, which then has the width of the call. `None` uses the option with the width check of a
    /// direct search: one entry, or one entry per searched region.
    pub member_weights: Option<Array1<f64>>,
}

/// Classification of one recent solver point. The signed score is computed on first request.
struct PointClassification {
    point: Array1<f64>,
    inside: Array1<bool>,
    raw: Array2<f64>,
    signed: Option<f64>,
}

/// Shared scoring context; each callback invocation contributes its actual work once.
struct CommonCalls<'a, 'b, 'c, 'd> {
    regions: &'a [&'a dyn CandidateRegion],
    options: &'b CommonDesignOptions,
    execution: &'c mut CommonDesignExecution<'d>,
    /// Variant-score weights of the searched regions: the member weights of a subset, or the option.
    weights: Option<Array1<f64>>,
    diagnostics: FamilyDiagnostics,
    /// Classifications of the latest solver points, oldest first, at most `recent_capacity` entries.
    recent: std::collections::VecDeque<PointClassification>,
    /// One derivative stencil: two probes per coordinate and the base point.
    recent_capacity: usize,
}

impl CommonCalls<'_, '_, '_, '_> {
    /// Apply the custom score, when present, and sign it from actual membership.
    /// Without a custom score, aggregate the raw region scores with the variant score of the options,
    /// the weights of the searched regions, and the variant scorers. Return one signed score per row.
    fn signed_rows(
        &mut self,
        designs: ArrayView2<'_, f64>,
        inside: &Array1<bool>,
        raw: &Array2<f64>,
    ) -> Result<Array1<f64>> {
        if let Some(score) = self.execution.score.as_mut() {
            let values = score(designs)?;
            if values.len() != designs.nrows() || values.iter().any(|value| value.is_nan()) {
                return Err(DesignOptError::Evaluation(
                    "score_function must return one non-NaN score per design".into(),
                ));
            }
            Ok(Array1::from_iter(values.iter().zip(inside).map(
                |(&value, &member)| {
                    if member {
                        value
                    } else {
                        value.abs().max(f64::MIN_POSITIVE)
                    }
                },
            )))
        } else {
            signed_scores(
                inside,
                raw,
                &mut VariantScoring {
                    use_variant_score: self.options.use_variant_score,
                    policy: self.options.variant_score_policy,
                    weights: self.weights.as_ref().map(|weights| weights.view()),
                    scorers: &mut self.execution.variant_scorers,
                },
            )
        }
    }

    /// Evaluate actual region classifications and optional custom scores for every row.
    fn scored_rows(&mut self, designs: ArrayView2<'_, f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        let cells = designs
            .nrows()
            .checked_mul(self.regions.len())
            .ok_or_else(|| DesignOptError::Numerical("classification count overflow".into()))?;
        let (inside, raw) = classify_region_scores(designs, self.regions)?;
        add_count(&mut self.diagnostics.classification_cells, cells)?;
        add_count(&mut self.diagnostics.scored_rows, designs.nrows())?;
        let signed = self.signed_rows(designs, &inside, &raw)?;
        Ok((signed, raw))
    }

    /// Score the pool rows like `scored_rows`, with the region classifications taken from `table`.
    ///
    /// `blocks` lists the owner and the row count of each consecutive block of `designs`. A block and
    /// region pair without a stored entry is classified once and stored, and only those cells count.
    /// The custom score, when present, still runs on the complete pool.
    fn stored_pool_rows(
        &mut self,
        designs: ArrayView2<'_, f64>,
        blocks: &[(Option<usize>, usize)],
        table: &mut PoolClassifications,
        members: &[usize],
    ) -> Result<(Array1<f64>, Array2<f64>)> {
        let mut inside = Array1::from_elem(designs.nrows(), true);
        let mut raw = Array2::zeros((designs.nrows(), self.regions.len()));
        let mut start = 0;
        for &(owner, count) in blocks {
            if count > 0 {
                let rows = designs
                    .slice_axis(ndarray::Axis(0), ndarray::Slice::from(start..start + count));
                for (column, region) in self.regions.iter().enumerate() {
                    let (accepts, scores) = match table.entries.entry((owner, members[column])) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let (accepts, scores) = classify_region_scores(rows, &[*region])?;
                            add_count(&mut self.diagnostics.classification_cells, count)?;
                            entry.insert((accepts, scores.column(0).to_owned()))
                        }
                    };
                    for row in 0..count {
                        inside[start + row] &= accepts[row];
                        raw[[start + row, column]] = scores[row];
                    }
                }
            }
            start += count;
        }
        add_count(&mut self.diagnostics.scored_rows, designs.nrows())?;
        let signed = self.signed_rows(designs, &inside, &raw)?;
        Ok((signed, raw))
    }

    /// Return the position of the classification of one point in the recent list, classifying a new point.
    ///
    /// The solver asks for the objective, the residuals, and the membership at the same point, and its
    /// derivative sweeps visit the same probes for the objective and for the residuals. A point with
    /// the same bits reuses its classification, so each point costs one classification. This memo
    /// assumes that a region and the custom score return the same values for the same point during
    /// one search. The values are then bit-identical to a new classification. The start and proposal
    /// checks clear the memo first (`VerificationModel::fresh_check`), so they classify and score again.
    fn recent_point(&mut self, point: ArrayView1<'_, f64>) -> Result<usize> {
        if let Some(position) = self.recent.iter().position(|entry| {
            entry.point.len() == point.len()
                && entry
                    .point
                    .iter()
                    .zip(point)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            return Ok(position);
        }
        let (inside, raw) =
            classify_region_scores(point.insert_axis(ndarray::Axis(0)), self.regions)?;
        add_count(
            &mut self.diagnostics.classification_cells,
            self.regions.len(),
        )?;
        if self.recent.len() >= self.recent_capacity {
            self.recent.pop_front();
        }
        self.recent.push_back(PointClassification {
            point: point.to_owned(),
            inside,
            raw,
            signed: None,
        });
        Ok(self.recent.len() - 1)
    }

    /// Return the actual common membership of one solver point.
    fn point_inside(&mut self, point: ArrayView1<'_, f64>) -> Result<bool> {
        let position = self.recent_point(point)?;
        Ok(self.recent[position].inside[0])
    }

    /// Return the membership-signed score of one solver point, as `scored_rows` gives it for one row.
    fn point_score(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let position = self.recent_point(point)?;
        if let Some(signed) = self.recent[position].signed {
            return Ok(signed);
        }
        let (inside, raw) = {
            let entry = &self.recent[position];
            (entry.inside.clone(), entry.raw.clone())
        };
        add_count(&mut self.diagnostics.scored_rows, 1)?;
        let signed = self.signed_rows(point.insert_axis(ndarray::Axis(0)), &inside, &raw)?[0];
        self.recent[position].signed = Some(signed);
        Ok(signed)
    }

    /// Evaluate physical inequalities before applying the single verification tolerance.
    fn physical(&mut self, point: ArrayView1<'_, f64>) -> Result<Vec<f64>> {
        let raw = if let Some(callback) = self.execution.constraint.as_mut() {
            add_count(&mut self.diagnostics.constraint_evaluations, 1)?;
            callback(point)?
        } else {
            Vec::new()
        };
        validate_residuals(&FamilyConstraints {
            inequalities: raw.clone(),
            equalities: Vec::new(),
        })?;
        Ok(raw)
    }
}

/// Search for a design that every region accepts, with the default score and an optional physical constraint.
///
/// This is [`find_common_design_with_execution`] with only `constraint` among the callbacks.
///
/// # Errors
///
/// The errors of [`find_common_design_with_execution`].
pub fn find_common_design<'a, R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    constraint: Option<&'a mut VariantConstraint<'a>>,
    cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonDesignResult> {
    let mut execution = CommonDesignExecution {
        constraint,
        ..Default::default()
    };
    find_common_design_with_execution(regions, options, rng, &mut execution, cancellation)
}

/// Search for a design that every region accepts, and verify it independently.
///
/// The regions share one finite coordinate width. The search runs the steps of the section
/// [Common-design search](crate::family#common-design-search):
///
/// 1. Rank the known designs and the retained inside rows that lie in the common bounds, that every
///    region accepts, and that pass the hard linear rows. Test the physical constraint in rank order and
///    keep the first row that passes.
/// 2. By [`LinearProgramPlacement`], run the linear-program test before the score search.
/// 3. Run the score search. Its solver receives the hard linear rows as residual columns. The start and
///    the proposal are then checked in the order of [`RejectionReason`].
/// 4. Run the linear-program test last when no step kept a witness. Its caller rows are the hard linear
///    inequality rows, then `physical_linear_inequalities`, and the hard linear equality rows.
///
/// The program point of the test is checked like any witness; a passing point gives
/// [`CommonDesignReason::LinearProgram`]. Every step checks the hard linear rows with the one allowance
/// `feasibility_tolerance`, so every witness meets them within that allowance, and a certificate covers
/// the same rows with the same allowance. The variant score of `options` and of
/// `execution.variant_scorers` ranks the rows, the solver points, and the refinement only. `rng` serves
/// the random search methods, and `cancellation` stops the search with
/// [`CommonDesignReason::Cancelled`].
///
/// After the option checks, a call without regions returns a search miss with
/// [`CommonDesignReason::NoRegions`].
///
/// # Errors
///
/// - `InvalidInput` for invalid options ([`CommonDesignOptions::validate`]), regions of different
///   dimensions, linear rows of another width than the regions or known designs that are not finite or
///   not of the region width (both checked before the common bounds), or an `initial_design` outside
///   the common bounds. Weights need one entry or one entry per region. Variant-score inputs need
///   `use_variant_score` and no custom `execution.score`.
/// - `Evaluation` for invalid region classifications or callback values. Callback errors propagate.
pub fn find_common_design_with_execution<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    execution: &mut CommonDesignExecution<'_>,
    cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonDesignResult> {
    find_common_design_reusing(
        regions,
        options,
        rng,
        execution,
        cancellation,
        SearchReuse::default(),
    )
}

/// Run `find_common_design_with_execution`, with optional evidence of earlier searches of the same call.
///
/// `reuse.linear_program` is the evidence of an earlier test of the same regions, common bounds, caller
/// rows of the options (`caller_rows` and `linear_equalities`), and tolerance. The test reads no callback
/// and draws no random number, so a repeat gives the same evidence. The search then reuses it instead of
/// solving the program again, and counts it in `linear_program_reuses`. The point of a stored test (the
/// interior point or the minimax point of an undecided test) is still checked again, because the
/// callbacks can hold state.
/// `reuse.pool` supplies stored classifications of the known designs and retained rows (see
/// `PoolClassifications`). Only newly classified cells count in `classification_cells`.
pub(super) fn find_common_design_reusing<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    execution: &mut CommonDesignExecution<'_>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    reuse: SearchReuse<'_>,
) -> Result<CommonDesignResult> {
    let SearchReuse {
        linear_program: stored_linear_program,
        pool: mut stored_pool,
        member_weights,
    } = reuse;
    options.validate()?;
    validate_variant_scoring(
        options.use_variant_score,
        options.custom_variant_score(),
        execution,
    )?;
    let started = Instant::now();
    if regions.is_empty() {
        return Ok(unavailable_common(
            SearchOutcome::SearchMiss,
            None,
            CommonDesignReason::NoRegions,
        ));
    }
    let dimension = validate_regions(regions)?;
    // The width and known-design checks run before the common bounds, so they also run for disjoint
    // bounds.
    check_linear_row_width(options, dimension)?;
    if options
        .known_designs
        .iter()
        .any(|point| point.len() != dimension || point.iter().any(|value| !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "known_designs must contain finite vectors of the region width".into(),
        ));
    }
    // Subset weights come checked from their call. Direct weights need one entry or one per region.
    let weights = match member_weights {
        Some(weights) => Some(weights),
        None => {
            check_variant_weights(
                options
                    .variant_score_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                Some(regions.len()),
            )?;
            options.variant_score_weights.clone()
        }
    };
    let Some(bounds) = common_bounds(regions)? else {
        return Ok(unavailable_common(
            SearchOutcome::CertifiedInfeasible,
            None,
            CommonDesignReason::DisjointBounds,
        ));
    };
    let mut pool = options.known_designs.clone();
    // Owner and row count of each consecutive pool block: the known designs, then each region's rows.
    let mut blocks: Vec<(Option<usize>, usize)> = vec![(None, pool.len())];
    if options.check_existing_samples {
        for (position, region) in regions.iter().enumerate() {
            if let Some(definition) = region.definition() {
                if definition.samples().ncols() != dimension
                    || definition.samples().nrows() != definition.is_inside().len()
                {
                    return Err(DesignOptError::Evaluation(
                        "retained region sample dimensions are inconsistent".into(),
                    ));
                }
                let before = pool.len();
                for (row, &inside) in definition
                    .samples()
                    .rows()
                    .into_iter()
                    .zip(definition.is_inside())
                {
                    if inside {
                        pool.push(row.to_owned());
                    }
                }
                let owner = stored_pool
                    .as_ref()
                    .map_or(position, |(_, members)| members[position]);
                blocks.push((Some(owner), pool.len() - before));
            }
        }
    }
    // Stored classifications assume row-independent native regions, so dynamic regions classify anew.
    if regions.iter().any(|region| region.is_dynamic()) {
        stored_pool = None;
    }
    let mut optimizer = execution.optimizer.take();
    let calls = RefCell::new(CommonCalls {
        regions,
        options,
        execution,
        weights,
        diagnostics: FamilyDiagnostics {
            common_design_searches: 1,
            ..Default::default()
        },
        recent: std::collections::VecDeque::new(),
        recent_capacity: dimension.saturating_mul(2).saturating_add(2),
    });
    let mut retained: Option<(Array1<f64>, f64)> = None;
    let mut diagnostic: Option<(Array1<f64>, f64)> = None;
    let mut result = unavailable_common(
        SearchOutcome::SearchMiss,
        Some(bounds.clone()),
        CommonDesignReason::ScoreSearchDisabled,
    );
    let mut certified_empty = false;
    let mut linear_program_done = false;
    // Run or reuse the linear-program test once, then check its point like every other witness: the
    // interior point, or the minimax point of an undecided test. Return the checked witness and its
    // score, and whether the test certified emptiness.
    let linear_program_step = |context: &mut CommonCalls<'_, '_, '_, '_>,
                               result: &mut CommonDesignResult|
     -> Result<(Option<Witness>, bool)> {
        let evidence = if let Some(stored) = stored_linear_program {
            add_count(&mut context.diagnostics.linear_program_reuses, 1)?;
            stored.clone()
        } else {
            let evidence = polyhedral_intersection_with_equalities(
                regions,
                &bounds,
                caller_rows(options)?.as_deref(),
                options.linear_equalities.as_ref(),
                options.feasibility_tolerance,
            )?;
            add_count(&mut context.diagnostics.linear_program_tests, 1)?;
            evidence
        };
        let mut witness = None;
        let empty = evidence.outcome == PolyhedralOutcome::Empty;
        // The witness candidate: the Chebyshev center of an interior test, or the minimax-residual point
        // of an undecided test. An empty test proves emptiness, and the other decisions have no candidate.
        let candidate = match evidence.outcome {
            PolyhedralOutcome::Interior => evidence.point.as_ref(),
            PolyhedralOutcome::Undecided => evidence.minimax_point.as_ref(),
            PolyhedralOutcome::Empty | PolyhedralOutcome::NotApplicable => None,
        };
        if let Some(point) = candidate {
            // The program point is checked like every other witness. The check does not trust the
            // program, so a point of a row subset or of a zero-volume intersection cannot be a false witness.
            // It lies in the common bounds of the program; the score, the linear rows, and the physical
            // constraint decide, in the order of the other steps.
            let signed = context.point_score(point.view())?;
            if signed <= 0.0
                && linear_check(
                    point.view(),
                    options.linear_inequalities.as_ref(),
                    options.linear_equalities.as_ref(),
                    options.feasibility_tolerance,
                )
                .0
                .is_none()
                && context
                    .physical(point.view())?
                    .iter()
                    .all(|&value| value <= options.feasibility_tolerance)
            {
                witness = Some((point.clone(), signed));
            }
        }
        result.linear_program = Some(evidence);
        Ok((witness, empty))
    };
    let operation = (|| -> Result<()> {
        if !pool.is_empty() {
            if cancellation.as_mut().is_some_and(|callback| callback()) {
                result.termination = FamilyTermination::Cancelled;
                result.reason = CommonDesignReason::Cancelled;
                return Ok(());
            }
            let matrix = Array2::from_shape_vec(
                (pool.len(), dimension),
                pool.iter()
                    .flat_map(|point| point.iter().copied())
                    .collect(),
            )
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
            let (signed, raw) = match stored_pool.as_mut() {
                Some((table, members)) => {
                    calls
                        .borrow_mut()
                        .stored_pool_rows(matrix.view(), &blocks, table, members)?
                }
                None => calls.borrow_mut().scored_rows(matrix.view())?,
            };
            add_count(&mut calls.borrow_mut().diagnostics.pooled_rows, pool.len())?;
            // Rank every row inside the bounds with a nonpositive score that passes the linear rows.
            // Then test the physical constraint in ascending (rank, row) order and keep the first row
            // that passes. This is the passing row of lowest rank, the earliest one on a tie, so a
            // callback runs only until the first pass. Ranks are never NaN: raw scores are non-NaN, and
            // the signed score of a qualifying row is nonpositive.
            let mut ranked = pool
                .iter()
                .enumerate()
                .filter(|(row, point)| {
                    signed[*row] <= 0.0
                        && point.iter().enumerate().all(|(i, &value)| {
                            value >= bounds.lower()[i] && value <= bounds.upper()[i]
                        })
                        && linear_check(
                            point.view(),
                            options.linear_inequalities.as_ref(),
                            options.linear_equalities.as_ref(),
                            options.feasibility_tolerance,
                        )
                        .0
                        .is_none()
                })
                .map(|(row, _)| {
                    let rank = match options.existing_sample_ranking {
                        SampleRanking::WorstCase => -raw
                            .row(row)
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max)
                            .abs(),
                        SampleRanking::Cumulative => -signed[row].abs(),
                    };
                    (rank, row)
                })
                .collect::<Vec<_>>();
            ranked.sort_by(|first, second| {
                first
                    .0
                    .partial_cmp(&second.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(first.1.cmp(&second.1))
            });
            // The ranked rows are the candidates of the physical check.
            add_count(
                &mut calls.borrow_mut().diagnostics.pooled_member_rows,
                ranked.len(),
            )?;
            for (_, row) in ranked {
                if calls
                    .borrow_mut()
                    .physical(pool[row].view())?
                    .iter()
                    .all(|&value| value <= options.feasibility_tolerance)
                {
                    retained = Some((pool[row].clone(), signed[row]));
                    break;
                }
            }
            if retained.is_none() {
                diagnostic = Some((pool[0].clone(), signed[0]));
            }
        }
        if retained.is_some() && options.stop_when_existing_feasible {
            result.reason = CommonDesignReason::ExistingDesign;
            return Ok(());
        }
        if let Some(initial) = &options.initial_design
            && (initial.len() != dimension
                || initial.iter().enumerate().any(|(i, &value)| {
                    !value.is_finite() || value < bounds.lower()[i] || value > bounds.upper()[i]
                }))
        {
            return Err(DesignOptError::InvalidInput(
                "initial_design must be a finite vector inside the common bounds".into(),
            ));
        }
        // Optional early step: a proof of emptiness makes the score search unnecessary.
        if retained.is_none()
            && options.check_with_linear_program
            && options.linear_program_placement != LinearProgramPlacement::AfterScoreSearch
        {
            linear_program_done = true;
            let (witness, empty) = linear_program_step(&mut calls.borrow_mut(), &mut result)?;
            if empty {
                certified_empty = true;
                return Ok(());
            }
            if let Some(witness) = witness {
                retained = Some(witness);
                result.reason = CommonDesignReason::LinearProgram;
                if options.linear_program_placement
                    == LinearProgramPlacement::WitnessBeforeScoreSearch
                {
                    return Ok(());
                }
            }
        }
        if !options.check_score_optimization {
            return Ok(());
        }
        let initial = options.initial_design.clone().unwrap_or_else(|| {
            retained.as_ref().or(diagnostic.as_ref()).map_or_else(
                || midpoint(&bounds),
                |(point, _)| {
                    Array1::from_iter(
                        point
                            .iter()
                            .enumerate()
                            .map(|(i, &value)| value.clamp(bounds.lower()[i], bounds.upper()[i])),
                    )
                },
            )
        });
        let mut objective = |point: ArrayView1<'_, f64>| {
            let score = calls.borrow_mut().point_score(point)?;
            Ok(if score == f64::INFINITY {
                1.0
            } else if score == f64::NEG_INFINITY {
                -1.0
            } else {
                score
            })
        };
        let mut residuals = |point: ArrayView1<'_, f64>| {
            let mut context = calls.borrow_mut();
            let mut inequalities = context.physical(point)?;
            inequalities.push(context.point_score(point)?);
            if let Some(guidance) = context.execution.membership_residual.as_mut() {
                let values = guidance(point, regions)?;
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(DesignOptError::Evaluation(
                        "membership_residual_function must return finite residuals".into(),
                    ));
                }
                inequalities.extend(values);
            }
            Ok(FamilyConstraints {
                inequalities,
                equalities: Vec::new(),
            })
        };
        let mut membership = |point: ArrayView1<'_, f64>| calls.borrow_mut().point_inside(point);
        let mut fresh_check = || calls.borrow_mut().recent.clear();
        let refined = solve_subproblem(
            VerificationModel {
                bounds: &bounds,
                tolerance: options.feasibility_tolerance,
                linear_inequalities: options.linear_inequalities.as_ref(),
                linear_equalities: options.linear_equalities.as_ref(),
                objective: &mut objective,
                residuals: &mut residuals,
                membership: &mut membership,
                fresh_check: &mut fresh_check,
                // A check scores its design for the residuals first, and that fresh score also serves
                // its cost through `recent`. A stored solver cost would save no call, so the checks stay
                // fully independent.
                reuse_evaluated_costs: false,
            },
            &initial,
            &options.search,
            rng,
            optimizer
                .as_mut()
                .map(|value| &mut **value as &mut dyn FamilyContinuousOptimizer),
            &mut cancellation,
        )?;
        result.termination = refined.search.termination;
        result.search = Some(refined.search);
        result.adapter_output = refined.output;
        let retained_cost = retained.as_ref().map_or(f64::INFINITY, |(_, value)| {
            if *value == f64::NEG_INFINITY {
                -1.0
            } else {
                *value
            }
        });
        if let (Some(design), Some(cost)) = (refined.design, refined.cost)
            && (retained.is_none() || cost < retained_cost)
        {
            let score = calls.borrow_mut().point_score(design.view())?;
            retained = Some((design, score));
            result.reason = if refined.evidence.source == CheckSource::Candidate {
                CommonDesignReason::ScoreSearchProposal
            } else {
                CommonDesignReason::ScoreSearchStart
            };
        }
        if retained.is_none() {
            if let Some(design) = refined
                .evidence
                .candidate
                .as_ref()
                .and_then(|check| check.design.clone())
                && design.iter().all(|value| value.is_finite())
            {
                let score = calls.borrow_mut().point_score(design.view())?;
                diagnostic = Some((design, score));
            }
            result.reason = CommonDesignReason::ScoreSearchMiss;
        }
        result.evidence = Some(refined.evidence);
        Ok(())
    })();
    let mut context = calls.into_inner();
    context.execution.optimizer = optimizer;
    operation?;
    if result.termination == FamilyTermination::Cancelled {
        result.reason = CommonDesignReason::Cancelled;
    } else if result.termination == FamilyTermination::EvaluationLimit {
        result.reason = CommonDesignReason::EvaluationBudget;
    }
    // Last step: thin overlaps hold no retained sample, and the score search can stall on them.
    if !linear_program_done
        && retained.is_none()
        && options.check_with_linear_program
        && result.termination != FamilyTermination::Cancelled
    {
        let (witness, empty) = linear_program_step(&mut context, &mut result)?;
        certified_empty = empty;
        if let Some(witness) = witness {
            retained = Some(witness);
            result.reason = CommonDesignReason::LinearProgram;
        }
    }
    if certified_empty {
        result.outcome = SearchOutcome::CertifiedInfeasible;
        result.reason = CommonDesignReason::LinearProgramCertificate;
        result.design = None;
        result.score = Some(f64::INFINITY);
    } else if let Some((design, score)) = retained {
        result.outcome = SearchOutcome::Feasible;
        result.design = Some(design);
        result.score = Some(score);
        if result.reason == CommonDesignReason::ScoreSearchDisabled {
            result.reason = CommonDesignReason::ExistingDesign;
        }
    } else if let Some((design, score)) = diagnostic {
        result.design = Some(design);
        result.score = Some(score);
    }
    context.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    // This one search is counted in `common_design_searches`; it is also a miss when it ends without a
    // witness and without a proof.
    context.diagnostics.search_misses = usize::from(result.outcome == SearchOutcome::SearchMiss);
    result.diagnostics = context.diagnostics;
    Ok(result)
}
