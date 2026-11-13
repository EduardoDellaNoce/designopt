//! Find and verify a design shared by candidate regions inside their product domains.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::verification::{VerificationModel, solve_subproblem, validate_residuals};
use super::*;
use std::cell::RefCell;

/// Finite product-domain intersection, with optional membership-box restrictions.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CertifiedCommonBounds {
    /// Product domains or certified membership boxes are disjoint.
    Empty,
    /// Finite admissible bounds. Membership still requires classification.
    Bounded(DesignBox),
}

/// Intersect every product domain and each available containing membership box.
/// Declared domains are family admissibility requirements, even for unbounded classifiers.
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

/// Return admissible intersection bounds, or None for certified empty intersection.
/// A nonempty box is an outer envelope, not a common-design witness.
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

/// Aggregate raw region scores, then sign their magnitude from actual membership.
pub(super) fn signed_scores(
    inside: &Array1<bool>,
    raw: &Array2<f64>,
    use_variant_score: bool,
) -> Result<Array1<f64>> {
    let aggregate = if use_variant_score {
        score_deficits(raw.view(), None)?.1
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
    use_variant_score: bool,
) -> Result<(Array1<bool>, Array1<f64>)> {
    let (inside, raw) = classify_region_scores(designs, regions)?;
    let scores = signed_scores(&inside, &raw, use_variant_score)?;
    Ok((inside, scores))
}

/// Return one membership-signed score per finite sample-major design row.
/// True membership gives a nonpositive score. False membership remains strictly positive.
pub fn component_cumulative_score(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    use_variant_score: bool,
) -> Result<Array1<f64>> {
    Ok(classify_common_rows(designs, regions, use_variant_score)?.1)
}

/// Build component coverage scores followed by per-group physical inequalities.
/// Packed rows contain one region-width design per canonical assignment group.
/// This primitive keeps raw inequalities and never applies feasibility tolerance itself.
pub fn component_product_family_constraints(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    assignment: &AssignmentScheme,
    use_variant_score: bool,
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
    if designs.nrows() == 0 && constraint.is_some() {
        return Err(DesignOptError::InvalidInput(
            "one row is required to determine physical constraint width".into(),
        ));
    }
    let mut rows = Vec::new();
    let mut residual_width = None;
    for design in designs.rows() {
        let mut scores = Vec::new();
        let mut physical = Vec::new();
        for (group, members) in assignment.memberships().iter().enumerate() {
            let block = design.slice_axis(
                ndarray::Axis(0),
                ndarray::Slice::from(group * width..(group + 1) * width),
            );
            let selected = members.iter().map(|&i| regions[i]).collect::<Vec<_>>();
            scores.push(
                component_cumulative_score(
                    block.insert_axis(ndarray::Axis(0)),
                    &selected,
                    use_variant_score,
                )?[0],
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

/// Common-design controls. Defaults use one local constrained score solve.
#[derive(Debug, Clone)]
pub struct CommonDesignOptions {
    /// Finite candidate vectors. Out-of-domain rows remain diagnostic candidates only.
    pub known_designs: Vec<Array1<f64>>,
    /// Include retained region rows whose stored inside label is true.
    pub check_existing_samples: bool,
    /// Return before refinement when a retained witness passes every check.
    pub stop_when_existing_feasible: bool,
    /// Run a score solve after retained-row selection.
    pub check_score_optimization: bool,
    /// Rule selecting among verified retained rows.
    pub existing_sample_ranking: SampleRanking,
    /// Explicit finite in-bound solver start, validated after an early retained stop.
    pub initial_design: Option<Array1<f64>>,
    /// Aggregate deficit scores when true; otherwise use the worst raw region score.
    pub use_variant_score: bool,
    /// One absolute allowance for raw physical residuals. Bounds and membership stay exact.
    pub feasibility_tolerance: f64,
    /// Explicit local or global solver method and optional history controls.
    pub search: ContinuousSearchOptions,
    /// Run the linear-program intersection test as the last step when no witness was found and every
    /// region is planar or a box. Default true. False keeps the sampled and numerical search alone.
    pub check_with_linear_program: bool,
    /// Optional outer linear description of the physical constraint, used only by the linear program.
    /// Every physically feasible design must satisfy these rows within `feasibility_tolerance`.
    pub physical_linear_rows: Option<LinearInequalities>,
}

impl Default for CommonDesignOptions {
    /// Rank retained witnesses by worst-case margin, then refine with native sequential quadratic programming.
    fn default() -> Self {
        Self {
            known_designs: Vec::new(),
            check_existing_samples: true,
            stop_when_existing_feasible: false,
            check_score_optimization: true,
            existing_sample_ranking: SampleRanking::WorstCase,
            initial_design: None,
            use_variant_score: true,
            feasibility_tolerance: DEFAULT_FEASIBILITY_TOLERANCE,
            search: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                ..Default::default()
            },
            check_with_linear_program: true,
            physical_linear_rows: None,
        }
    }
}

impl CommonDesignOptions {
    /// Validate numerical controls. Region-dependent widths and bounds are checked by the operation.
    pub fn validate(&self) -> Result<()> {
        validate_feasibility_tolerance(self.feasibility_tolerance)?;
        self.search.validate()
    }
}

/// Stateful callbacks for one common-design call. Callback settings remain caller-owned.
#[derive(Default)]
pub struct CommonDesignExecution<'a> {
    /// Optional inequality-only physical constraints on one component design.
    pub constraint: Option<&'a mut VariantConstraint<'a>>,
    /// Optional custom scalar score on a sample-major batch.
    pub score: Option<&'a mut CommonScore<'a>>,
    /// Optional finite solver guidance residuals, following physical and score residuals.
    pub membership_residual: Option<&'a mut MembershipResidual<'a>>,
    /// Optional bounded solver. Its observations do not select the final proposal.
    pub optimizer: Option<&'a mut dyn FamilyContinuousOptimizer>,
}

/// Verified witness or explicit unresolved/infeasible common-design result.
#[derive(Debug, Clone, Serialize)]
pub struct CommonDesignResult {
    /// Distinguish witnesses, certified empty intersections, and finite search misses.
    pub outcome: SearchOutcome,
    /// Witness for Feasible; diagnostic final proposal for SearchMiss.
    pub design: Option<Array1<f64>>,
    /// Raw score, retaining inactive negative infinity where applicable.
    pub score: Option<f64>,
    /// Admissible product-domain intersection, when nonempty.
    pub bounds: Option<DesignBox>,
    /// Detailed native solver stop. This does not certify a global optimum.
    pub termination: FamilyTermination,
    /// Actual work, independent of optional solver history.
    pub diagnostics: FamilyDiagnostics,
    /// Optional solver observations and reported iterations.
    pub search: Option<ContinuousSearchResult>,
    /// Caller or native local-solver output.
    pub adapter_output: Option<ContinuousOptimizerOutput>,
    /// Independent start/proposal checks.
    pub evidence: Option<SubproblemEvidence>,
    /// Explicit search or preparation explanation.
    pub reason: CommonDesignReason,
    /// Evidence of the linear-program intersection test. None when it did not run.
    pub linear_program: Option<PolyhedralEvidence>,
}

/// Why a common-design search ended with its outcome. This explains the search and certifies nothing by itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CommonDesignReason {
    /// No region was supplied.
    NoRegions,
    /// The region bounds have an empty intersection.
    EmptyBoundIntersection,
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
    ContainsCertifiedInfeasibleSubset,
    /// A sampled witness met the requirements of every region.
    SampledWitness,
    /// A caller-supplied finder returned this answer.
    ConfiguredFinder,
    /// The Chebyshev center of the linear-program test met the requirements of every region.
    LinearProgramWitness,
    /// A checked Farkas certificate of the linear-program test proves that the regions share no design.
    CertifiedEmptyLinearProgram,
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

/// Shared scoring context; each callback invocation contributes its actual work once.
struct CommonCalls<'a, 'b, 'c, 'd> {
    regions: &'a [&'a dyn CandidateRegion],
    options: &'b CommonDesignOptions,
    execution: &'c mut CommonDesignExecution<'d>,
    diagnostics: FamilyDiagnostics,
}

impl CommonCalls<'_, '_, '_, '_> {
    /// Evaluate actual region classifications and optional custom scores for every row.
    fn scored_rows(&mut self, designs: ArrayView2<'_, f64>) -> Result<(Array1<f64>, Array2<f64>)> {
        let cells = designs
            .nrows()
            .checked_mul(self.regions.len())
            .ok_or_else(|| DesignOptError::Numerical("classification count overflow".into()))?;
        let (inside, raw) = classify_region_scores(designs, self.regions)?;
        add_count(&mut self.diagnostics.classification_cells, cells)?;
        add_count(&mut self.diagnostics.scored_rows, designs.nrows())?;
        let signed = if let Some(score) = self.execution.score.as_mut() {
            let values = score(designs)?;
            if values.len() != designs.nrows() || values.iter().any(|value| value.is_nan()) {
                return Err(DesignOptError::Evaluation(
                    "score_function must return one non-NaN score per design".into(),
                ));
            }
            Array1::from_iter(values.iter().zip(&inside).map(|(&value, &member)| {
                if member {
                    value
                } else {
                    value.abs().max(f64::MIN_POSITIVE)
                }
            }))
        } else {
            signed_scores(&inside, &raw, self.options.use_variant_score)?
        };
        Ok((signed, raw))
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

/// Seek a shared design using the standard scoring rule and optional physical inequalities.
/// Input regions share one finite coordinate width. Output distinguishes exact emptiness from a finite search miss.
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

/// Select retained witnesses, solve once, and independently verify start and final proposal.
/// Custom scores never override actual membership. Guidance supplies finite solver inequalities only.
pub fn find_common_design_with_execution<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    execution: &mut CommonDesignExecution<'_>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonDesignResult> {
    options.validate()?;
    let started = Instant::now();
    if regions.is_empty() {
        return Ok(unavailable_common(
            SearchOutcome::SearchMiss,
            None,
            CommonDesignReason::NoRegions,
        ));
    }
    let dimension = validate_regions(regions)?;
    let Some(bounds) = common_bounds(regions)? else {
        return Ok(unavailable_common(
            SearchOutcome::CertifiedInfeasible,
            None,
            CommonDesignReason::EmptyBoundIntersection,
        ));
    };
    let mut pool = options.known_designs.clone();
    if pool
        .iter()
        .any(|point| point.len() != dimension || point.iter().any(|value| !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "known_designs must contain finite vectors of the region width".into(),
        ));
    }
    if options.check_existing_samples {
        for region in regions {
            if let Some(definition) = region.definition() {
                if definition.samples().ncols() != dimension
                    || definition.samples().nrows() != definition.is_inside().len()
                {
                    return Err(DesignOptError::Evaluation(
                        "retained region sample dimensions are inconsistent".into(),
                    ));
                }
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
            }
        }
    }
    let mut optimizer = execution.optimizer.take();
    let calls = RefCell::new(CommonCalls {
        regions,
        options,
        execution,
        diagnostics: FamilyDiagnostics {
            common_design_searches: 1,
            ..Default::default()
        },
    });
    let mut retained: Option<(Array1<f64>, f64)> = None;
    let mut diagnostic: Option<(Array1<f64>, f64)> = None;
    let mut result = unavailable_common(
        SearchOutcome::SearchMiss,
        Some(bounds.clone()),
        CommonDesignReason::ScoreSearchDisabled,
    );
    let operation =
        (|| -> Result<()> {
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
                let (signed, raw) = calls.borrow_mut().scored_rows(matrix.view())?;
                let mut best_rank = f64::INFINITY;
                for (row, point) in pool.iter().enumerate() {
                    let in_bounds = point.iter().enumerate().all(|(i, &value)| {
                        value >= bounds.lower()[i] && value <= bounds.upper()[i]
                    });
                    if signed[row] <= 0.0
                        && in_bounds
                        && calls
                            .borrow_mut()
                            .physical(point.view())?
                            .iter()
                            .all(|&value| value <= options.feasibility_tolerance)
                    {
                        let rank = match options.existing_sample_ranking {
                            SampleRanking::WorstCase => -raw
                                .row(row)
                                .iter()
                                .copied()
                                .fold(f64::NEG_INFINITY, f64::max)
                                .abs(),
                            SampleRanking::Cumulative => -signed[row].abs(),
                        };
                        if retained.is_none() || rank < best_rank {
                            best_rank = rank;
                            retained = Some((point.clone(), signed[row]));
                        }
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
            if !options.check_score_optimization {
                return Ok(());
            }
            let initial =
                options.initial_design.clone().unwrap_or_else(|| {
                    retained.as_ref().or(diagnostic.as_ref()).map_or_else(
                        || midpoint(&bounds),
                        |(point, _)| {
                            Array1::from_iter(point.iter().enumerate().map(|(i, &value)| {
                                value.clamp(bounds.lower()[i], bounds.upper()[i])
                            }))
                        },
                    )
                });
            let mut objective = |point: ArrayView1<'_, f64>| {
                let score = calls
                    .borrow_mut()
                    .scored_rows(point.insert_axis(ndarray::Axis(0)))?
                    .0[0];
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
                inequalities.push(context.scored_rows(point.insert_axis(ndarray::Axis(0)))?.0[0]);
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
            let mut membership = |point: ArrayView1<'_, f64>| {
                let mut context = calls.borrow_mut();
                let inside =
                    classify_region_scores(point.insert_axis(ndarray::Axis(0)), regions)?.0[0];
                add_count(&mut context.diagnostics.classification_cells, regions.len())?;
                Ok(inside)
            };
            let refined = solve_subproblem(
                VerificationModel {
                    bounds: &bounds,
                    tolerance: options.feasibility_tolerance,
                    objective: &mut objective,
                    residuals: &mut residuals,
                    membership: &mut membership,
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
                let score = calls
                    .borrow_mut()
                    .scored_rows(design.view().insert_axis(ndarray::Axis(0)))?
                    .0[0];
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
                    let score = calls
                        .borrow_mut()
                        .scored_rows(design.view().insert_axis(ndarray::Axis(0)))?
                        .0[0];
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
    let mut certified_empty = false;
    if retained.is_none()
        && options.check_with_linear_program
        && result.termination != FamilyTermination::Cancelled
    {
        let evidence = polyhedral_intersection(
            regions,
            &bounds,
            options.physical_linear_rows.as_ref(),
            options.feasibility_tolerance,
        )?;
        add_count(&mut context.diagnostics.linear_program_tests, 1)?;
        match (evidence.outcome, &evidence.point) {
            (PolyhedralOutcome::Interior, Some(point)) => {
                // The program point is checked like every other witness.
                let signed = context
                    .scored_rows(point.view().insert_axis(ndarray::Axis(0)))?
                    .0[0];
                if signed <= 0.0
                    && context
                        .physical(point.view())?
                        .iter()
                        .all(|&value| value <= options.feasibility_tolerance)
                {
                    retained = Some((point.clone(), signed));
                    result.reason = CommonDesignReason::LinearProgramWitness;
                }
            }
            (PolyhedralOutcome::Empty, _) => certified_empty = true,
            _ => {}
        }
        result.linear_program = Some(evidence);
    }
    if certified_empty {
        result.outcome = SearchOutcome::CertifiedInfeasible;
        result.reason = CommonDesignReason::CertifiedEmptyLinearProgram;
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
    result.diagnostics = context.diagnostics;
    Ok(result)
}
