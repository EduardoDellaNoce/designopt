//! Cut-region options and pure preparation. These operations never call a region provider.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{CornerCut, PlanarCut};
use crate::base::{
    finite_row_key, linear_program_iteration_limit, projection_rounding_factor,
    sorted_unique_last_rows, unavailable, validate_points,
};
use crate::{CandidateRegion, GeometryStatus, RegionDefinition, RegionError, RegionResult};
use designopt_core::DesignBox;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// Evidence rows that component search tries to retain. Geometry membership does not use this policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShapeDefinition {
    /// Mark no evidence rows. This is the planar default.
    #[default]
    None,
    /// Mark coordinate extrema of all evidence and of inside evidence.
    Extremes,
    /// Mark coordinate extrema and every retained cut anchor. This is the corner default.
    ExtremesAndAnchors,
}

impl ShapeDefinition {
    /// Return the public option name used by every binding.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Extremes => "extremes",
            Self::ExtremesAndAnchors => "extremes-and-anchors",
        }
    }

    /// Parse a public option name under the choice-name rule of `designopt_core::choice_names`. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match designopt_core::choice!(name, ["none", "extremes", "extremes-and-anchors"]) {
            Some("none") => Ok(Self::None),
            Some("extremes") => Ok(Self::Extremes),
            Some("extremes-and-anchors") => Ok(Self::ExtremesAndAnchors),
            _ => Err(RegionError::InvalidInput(
                "shape_definition must be none, extremes, or extremes-and-anchors".into(),
            )),
        }
    }
}

/// Rule that decides, in a detailed redundancy pass, the planar cuts without a witness.
///
/// A witness of a cut is a point on its plane that the domain and every other cut accept. A witness
/// shows that the cut bounds the region, so a cut with a witness always stays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanarRedundancyRule {
    /// Remove a cut without a stored witness only when a linear program proves that the domain and
    /// the other cuts imply it by at least the redundancy margin. Removal never changes the region.
    /// This is the default.
    #[default]
    Exact,
    /// Search a witness among the rows that [`PlanarRegionOptions::witness_source`] selects, projected
    /// onto each plane, then remove without proof every cut without a witness that existed before the
    /// current update. It solves no linear program; its effect on run time was not measured.
    /// Tradeoff: a failed witness search does not
    /// prove redundancy, so the rule can remove a cut that still bounds the region. The region then
    /// grows beyond its cuts, it can accept bad designs, and run statuses can change. The cuts of the
    /// current update stay, so the proposal masks of that update stay exact for the current members.
    Witness,
}

impl PlanarRedundancyRule {
    /// Return the public option name used by every binding.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Witness => "witness",
        }
    }

    /// Parse a public option name under the choice-name rule of `designopt_core::choice_names`. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match designopt_core::choice!(name, ["exact", "witness"]) {
            Some("exact") => Ok(Self::Exact),
            Some("witness") => Ok(Self::Witness),
            _ => Err(RegionError::InvalidInput(
                "redundancy_rule must be exact or witness".into(),
            )),
        }
    }
}

/// Rows that the witness rule projects onto each plane to find witnesses.
///
/// The choice has an effect only with [`PlanarRedundancyRule::Witness`]. The exact rule finds its witnesses
/// with linear programs (the minimizers of its redundancy programs) and stored witnesses, so it reads no
/// projected row.
///
/// `Anchors` selects a subset of the `Evidence` rows. For a cut tested against the same other cuts,
/// a subset finds no witness that the full rows miss. `Anchors` therefore costs less work, but it usually
/// removes more older cuts without proof, so the region grows more. This is a tendency, not a guarantee for
/// each cut: a removal makes the tests of later cuts easier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanarWitnessSource {
    /// Every row of the stored evidence before the update, then the samples of the update, then the anchors
    /// of the cuts that remain after the equal-normal rule. No row is removed as a duplicate. This is the default.
    #[default]
    Evidence,
    /// Only the anchors of the cuts that remain after the equal-normal rule, in cut order, including the anchor
    /// of each new cut. An anchor lies on its own plane.
    Anchors,
}

impl PlanarWitnessSource {
    /// Return the public option name used by every binding.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evidence => "evidence",
            Self::Anchors => "anchors",
        }
    }

    /// Parse a public option name under the choice-name rule of `designopt_core::choice_names`. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match designopt_core::choice!(name, ["evidence", "anchors"]) {
            Some("evidence") => Ok(Self::Evidence),
            Some("anchors") => Ok(Self::Anchors),
            _ => Err(RegionError::InvalidInput(
                "witness_source must be evidence or anchors".into(),
            )),
        }
    }
}

/// Plane-anchor direction used during growth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanarGrowthDirection {
    /// Move along the outward normal in domain unit coordinates.
    #[default]
    PlaneDirection,
    /// Move away from the prior inside-evidence centroid.
    AwayFromCenter,
}

/// Corner-anchor axis weights used during growth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CornerGrowthDirection {
    /// Count the limiting coordinate of each prior inside row.
    #[default]
    Proportional,
    /// Move each coordinate that separates some inside row from the anchor.
    Isotropic,
    /// Weight coordinates by distance to the removed domain corner.
    CornerDirection,
    /// Give every coordinate equal weight before Euclidean normalization.
    Diagonal,
}

/// Lifecycle options of a [`PlanarRegion`](crate::PlanarRegion): measure, growth, evidence, and redundancy pruning.
///
/// Pruning removes cuts only; it never changes how a retained cut classifies a point.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarRegionOptions {
    /// Shape rows retained by component search. Default: `ShapeDefinition::None`. More rows can change later
    /// search quality and work.
    pub shape_definition: ShapeDefinition,
    /// Positive proposal count of a measure estimate without an explicit count.
    /// Default: `None`, which uses `measure_estimation_factor` rows per evidence row.
    pub measure_samples: Option<usize>,
    /// Positive proposal rows per evidence row (at least one row counts), without a count clamp. Default: `10`.
    pub measure_estimation_factor: usize,
    /// Nonnegative absolute projection tolerance of the cut tests.
    /// Default: `None`, which uses the automatic rounding allowance (see [`MembershipHalfSpace`](crate::MembershipHalfSpace)).
    pub tolerance: Option<f64>,
    /// Express centroid growth directions in domain-width units. Default: `true`.
    pub normalize_growth_direction: bool,
    /// Anchor movement during growth. Default: `PlaneDirection`.
    pub growth_direction: PlanarGrowthDirection,
    /// Apply exact equal-normal pruning during growth. Default: `false`.
    pub check_redundant_trimming_growth: bool,
    /// Apply pruning after updates with several cuts. Default: `true`.
    pub check_redundant_trimming_update: bool,
    /// Remove duplicate grown evidence rows. Default: `false`.
    pub check_duplicate_points_growth: bool,
    /// Remove duplicate updated evidence rows. Default: `true`.
    pub check_duplicate_points_update: bool,
    /// Positive count of cut-adding updates between detailed proofs. Default: `5`. Growth and refreshes do not count.
    pub check_redundancy_cadence: usize,
    /// Permit the detailed redundancy pass of `redundancy_rule` at a cadence slot of an update that adds cuts.
    /// Default: `true`. Under the `Exact` rule the pass runs linear-program proofs. Under `Witness` it runs the
    /// projected-witness search, which solves no linear program and removes older cuts without proof.
    pub perform_detailed_redundancy_check: bool,
    /// Nonnegative keep-side margin of the detailed pass, in unit-box projection coordinates (fractions of the
    /// domain widths along the unit normal). Default: `1e-6`. Under the default `Exact` rule a cut is removed only
    /// when the other cuts imply it by at least this margin. Under `Witness` a projected row is a witness only
    /// when its projection lies below the threshold of the cut plus this margin.
    pub redundancy_margin: f64,
    /// Rule for the cuts without a witness in a detailed pass. Default: `Exact`, which proves every
    /// removal. `Witness` is an opt-in rule without proofs that can remove cuts that still bound the region.
    pub redundancy_rule: PlanarRedundancyRule,
    /// Rows that the `Witness` rule projects onto each plane. Default: `Evidence`. It has an effect only when
    /// `redundancy_rule` is `Witness`. Tradeoff: `Anchors` projects fewer rows, so the search costs less work,
    /// but it usually removes more older cuts without proof, so the region grows more and can accept more bad
    /// designs.
    pub witness_source: PlanarWitnessSource,
}

impl Default for PlanarRegionOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            shape_definition: ShapeDefinition::None,
            measure_samples: None,
            measure_estimation_factor: 10,
            tolerance: None,
            normalize_growth_direction: true,
            growth_direction: PlanarGrowthDirection::PlaneDirection,
            check_redundant_trimming_growth: false,
            check_redundant_trimming_update: true,
            check_duplicate_points_growth: false,
            check_duplicate_points_update: true,
            check_redundancy_cadence: 5,
            perform_detailed_redundancy_check: true,
            redundancy_margin: 1e-6,
            redundancy_rule: PlanarRedundancyRule::Exact,
            witness_source: PlanarWitnessSource::Evidence,
        }
    }
}

impl PlanarRegionOptions {
    /// Check the options.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for `measure_samples == Some(0)`, a zero `measure_estimation_factor` or
    /// `check_redundancy_cadence`, or a negative or nonfinite `tolerance` or `redundancy_margin`.
    pub fn validate(&self) -> RegionResult<()> {
        if self.measure_samples == Some(0)
            || self.measure_estimation_factor == 0
            || self
                .tolerance
                .is_some_and(|value| !value.is_finite() || value < 0.0)
            || self.check_redundancy_cadence == 0
            || !self.redundancy_margin.is_finite()
            || self.redundancy_margin < 0.0
        {
            return Err(RegionError::InvalidInput("planar tolerance and redundancy margin must be finite and nonnegative; cadence must be positive".into()));
        }
        Ok(())
    }
}

/// Lifecycle options of a [`CornerRemovalRegion`](crate::CornerRemovalRegion): measure, growth, evidence,
/// and redundancy pruning.
///
/// Detailed proofs include the strict boundary pieces of each removed orthant.
#[derive(Debug, Clone, Serialize)]
pub struct CornerRegionOptions {
    /// Positive proposal count of a measure estimate without an explicit count.
    /// Default: `None`, which uses `measure_estimation_factor` rows per evidence row.
    pub measure_samples: Option<usize>,
    /// Positive proposal rows per evidence row (at least one row counts), without a count clamp. Default: `10`.
    pub measure_estimation_factor: usize,
    /// Nonnegative fraction of the prior inside span within which neighboring opposite faces are aligned.
    /// Default: `0` (no alignment). A positive value moves earlier anchors, so proposal masks are then not exact.
    pub detach_tolerance: f64,
    /// Shape rows retained by component search. Default: `ShapeDefinition::ExtremesAndAnchors`.
    pub shape_definition: ShapeDefinition,
    /// Express growth directions in domain-width units. Default: `true`.
    pub normalize_growth_direction: bool,
    /// Anchor axis-weight rule during growth. Default: `Proportional`.
    pub growth_direction: CornerGrowthDirection,
    /// Apply exact dominance during growth, without a partition proof. Default: `false`.
    pub check_redundant_trimming_growth: bool,
    /// Apply exact dominance and cadence-controlled detailed proofs during updates. Default: `true`.
    pub check_redundant_trimming_update: bool,
    /// Remove duplicate grown rows. Default: `false`.
    pub check_duplicate_points_growth: bool,
    /// Remove duplicate updated rows. Default: `true`.
    pub check_duplicate_points_update: bool,
    /// Positive count of cut-adding updates between detailed proofs. Default: `10`.
    /// Growth and evidence-only refreshes do not count.
    pub check_redundancy_cadence: usize,
    /// Positive maximum partition representatives in a detailed proof. Default: `100_000`.
    pub redundancy_maximum_cells: usize,
    /// Maximum neighbors in a capped full-partition fallback. Default: `24`. Zero disables neighbor proofs.
    pub redundancy_neighbor_count: usize,
    /// Positive grid-point cap for one sampling-box face proof. Default: `100_000`.
    /// A capped face keeps its wider, unproved coordinate.
    pub sampling_box_maximum_points: usize,
    /// Permit detailed proofs at updates that add cuts. Default: `true`.
    pub perform_detailed_redundancy_check: bool,
}

impl Default for CornerRegionOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            measure_samples: None,
            measure_estimation_factor: 10,
            detach_tolerance: 0.0,
            shape_definition: ShapeDefinition::ExtremesAndAnchors,
            normalize_growth_direction: true,
            growth_direction: CornerGrowthDirection::Proportional,
            check_redundant_trimming_growth: false,
            check_redundant_trimming_update: true,
            check_duplicate_points_growth: false,
            check_duplicate_points_update: true,
            check_redundancy_cadence: 10,
            redundancy_maximum_cells: 100_000,
            redundancy_neighbor_count: 24,
            sampling_box_maximum_points: 100_000,
            perform_detailed_redundancy_check: true,
        }
    }
}

impl CornerRegionOptions {
    /// Check the options.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for `measure_samples == Some(0)`, a negative or nonfinite `detach_tolerance`, or a zero
    /// `measure_estimation_factor`, `check_redundancy_cadence`, `redundancy_maximum_cells`, or
    /// `sampling_box_maximum_points`.
    pub fn validate(&self) -> RegionResult<()> {
        if self.measure_samples == Some(0)
            || self.measure_estimation_factor == 0
            || !self.detach_tolerance.is_finite()
            || self.detach_tolerance < 0.0
            || self.check_redundancy_cadence == 0
            || self.redundancy_maximum_cells == 0
            || self.sampling_box_maximum_points == 0
        {
            return Err(RegionError::InvalidInput("corner detachment must be finite and nonnegative; cadence and cell cap must be positive".into()));
        }
        Ok(())
    }
}

/// Retained planar cuts and their aligned optional physical witness points.
type PrunedPlanarCuts = (Vec<PlanarCut>, Vec<Option<Array1<f64>>>);

/// A cut, unit normal, threshold, and optional physical witness used during pruning.
type PlanarCutCandidate = (PlanarCut, Array1<f64>, f64, Option<Array1<f64>>);

/// Find weaker cuts among cuts with exactly equal unit normals in domain coordinates.
///
/// Return one removal flag per cut. Each group keeps its strictly strongest cut, and a tie keeps the earliest cut.
/// Equal unit normals give parallel planes, so the larger threshold contains the other half-space.
/// A cut without a finite unit normal joins no group. A group stays intact when a comparison is unavailable.
/// The groups come from one hash map keyed by `finite_row_key`, whose equality is `==` for finite normals.
/// Each group lists its cuts in input order and the groups are processed in the order of their first cut,
/// as a pairwise scan of later cuts gives them, with `O(C * d)` work instead of `O(C^2 * d)`.
fn parallel_dominance(cuts: &[PlanarCut], widths: &Array1<f64>) -> Vec<bool> {
    let normals: Vec<Option<Array1<f64>>> = cuts
        .iter()
        .map(|cut| {
            let coefficients = cut.scaled_direction() * widths;
            unit_direction(coefficients.view())
                .ok()
                .filter(|unit| unit.iter().all(|value| value.is_finite()))
                .filter(|unit| unit.iter().any(|value| *value != 0.0))
        })
        .collect();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<Vec<u64>, usize> = HashMap::new();
    for (index, normal) in normals.iter().enumerate() {
        let Some(unit) = normal else {
            continue;
        };
        let next = groups.len();
        let group = *group_of.entry(finite_row_key(unit.view())).or_insert(next);
        if group == next {
            groups.push(Vec::new());
        }
        groups[group].push(index);
    }
    let mut redundant = vec![false; cuts.len()];
    for group in groups {
        let first = group[0];
        let mut keep = first;
        let mut resolved = true;
        for &current in &group[1..] {
            match cuts[current].deficit(cuts[keep].anchor().view(), Some(0.0)) {
                Ok(difference) if difference > 0.0 => keep = current,
                Ok(_) => (),
                Err(_) => {
                    resolved = false;
                    break;
                }
            }
        }
        for &index in &group {
            redundant[index] = resolved && index != keep;
        }
    }
    redundant
}

/// Remove cuts that are parallel to a stronger cut, and optionally prove further redundancy with linear programs.
///
/// This is the rule [`PlanarRedundancyRule::Exact`]. With `detailed` true, each cut is tested in input
/// order against the cuts that remain and the domain. A cut is redundant when its minimum signed
/// distance over that set is at least `redundancy_margin` (finite, nonnegative) domain widths. The
/// margin lies on the keep side, so near-parallel narrow strips stay. A failed solve keeps its cut. A
/// stored witness on the keep side of the margin proves that a cut is needed, so no program runs for it.
/// `witnesses` is empty or holds one optional physical point per cut.
///
/// Returns the retained cuts and one optional physical witness per retained cut.
///
/// # Errors
///
/// `InvalidInput` for a negative or nonfinite margin, a witness count other than zero or the cut count,
/// or cuts of another dimension. `ArithmeticUnavailable` geometry when a detailed threshold is not finite.
pub fn prune_planar_cuts(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
) -> RegionResult<PrunedPlanarCuts> {
    prune_planar_cuts_exact(cuts, bounds, redundancy_margin, detailed, witnesses, true)
}

/// Run `prune_planar_cuts`, with the parallel-cut grouping only when `check_parallel` is true.
///
/// A caller passes false only for cuts that an earlier pass of the grouping returned: that pass kept one
/// cut of each group of equal normals, or a whole group whose comparison is unavailable, so a second
/// grouping removes nothing. The other inputs and the output are those of `prune_planar_cuts`.
fn prune_planar_cuts_exact(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
    check_parallel: bool,
) -> RegionResult<PrunedPlanarCuts> {
    let (_, mut retained) = pruning_candidates(
        cuts,
        bounds,
        redundancy_margin,
        detailed,
        witnesses,
        check_parallel,
    )?;
    let mut keep = vec![true; retained.len()];
    if detailed && retained.len() > 1 {
        for index in 0..retained.len() {
            let others: Vec<usize> = (0..retained.len())
                .filter(|&other| other != index && keep[other])
                .collect();
            if others.is_empty() {
                continue;
            }
            if let Some(point) = &retained[index].3 {
                let normalized = unit_point(bounds, point)?;
                if witness_holds(
                    &retained,
                    index,
                    &others,
                    normalized.view(),
                    redundancy_margin,
                ) {
                    continue;
                }
            }
            let solution = redundancy_minimum(
                &retained,
                index,
                &others,
                retained[index].2 + redundancy_margin,
            )?;
            retained[index].3 = None;
            if let Some((value, point)) = solution {
                if value >= retained[index].2 + redundancy_margin {
                    keep[index] = false;
                } else {
                    retained[index].3 = Some(
                        bounds
                            .interpolate(point.insert_axis(Axis(0)).view())?
                            .row(0)
                            .to_owned(),
                    );
                }
            }
        }
    }
    Ok(collect_retained(retained, keep))
}

/// Remove parallel weaker cuts, then remove without proof every older cut without a witness.
///
/// This is the rule [`PlanarRedundancyRule::Witness`]. `witnesses` is empty or holds one optional
/// physical point per cut, `evidence` holds finite rows of domain dimension, and `is_new` flags the
/// cuts of the current update. The cuts are tested in input order against the cuts that remain and
/// the domain. A cut keeps a stored witness that is still valid. Otherwise each evidence row is
/// projected orthogonally onto the cut's plane in domain-unit coordinates and clamped to the unit box;
/// the first projected row that the other cuts accept and that lies within the margin of the plane
/// becomes the witness. A cut with a witness stays, and so does a new cut. Every other cut is removed,
/// with no linear program.
///
/// A witness proves that its cut bounds the region. A failed search proves nothing: the evidence rows
/// can miss a facet that still bounds the region, and removing it enlarges the region. A removal never
/// invalidates the witness of another cut, because that witness then faces fewer constraints.
///
/// Returns the retained cuts and witnesses, as [`prune_planar_cuts`] returns them.
///
/// # Errors
///
/// The errors of [`prune_planar_cuts`], and `InvalidInput` for nonfinite evidence, evidence of another
/// dimension, or a flag count other than the cut count.
pub fn prune_planar_cuts_by_witness(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    witnesses: &[Option<Array1<f64>>],
    evidence: ArrayView2<'_, f64>,
    is_new: &[bool],
) -> RegionResult<PrunedPlanarCuts> {
    witness_pruning(
        cuts,
        bounds,
        redundancy_margin,
        witnesses,
        evidence,
        is_new,
        true,
    )
}

/// Run `prune_planar_cuts_by_witness`, with the parallel-cut grouping only when `check_parallel` is true.
/// The rule for `check_parallel` is that of `prune_planar_cuts_exact`.
fn witness_pruning(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    witnesses: &[Option<Array1<f64>>],
    evidence: ArrayView2<'_, f64>,
    is_new: &[bool],
    check_parallel: bool,
) -> RegionResult<PrunedPlanarCuts> {
    if is_new.len() != cuts.len() {
        return Err(RegionError::InvalidInput(
            "witness pruning needs one current-update flag per cut".into(),
        ));
    }
    validate_points(evidence, bounds.dimension())?;
    let (original, mut retained) = pruning_candidates(
        cuts,
        bounds,
        redundancy_margin,
        true,
        witnesses,
        check_parallel,
    )?;
    let unit_evidence = bounds.unit_coordinates(evidence)?;
    let mut projected = Array1::zeros(bounds.dimension());
    let mut keep = vec![true; retained.len()];
    for index in 0..retained.len() {
        let others: Vec<usize> = (0..retained.len())
            .filter(|&other| other != index && keep[other])
            .collect();
        if others.is_empty() {
            continue;
        }
        if let Some(point) = &retained[index].3 {
            let normalized = unit_point(bounds, point)?;
            if witness_holds(
                &retained,
                index,
                &others,
                normalized.view(),
                redundancy_margin,
            ) {
                continue;
            }
        }
        let (unit, threshold) = (&retained[index].1, retained[index].2);
        // The orthogonal projection `row + unit * (threshold - unit · row)`, clamped to the unit box,
        // is written into one reused buffer, coordinate by coordinate with the same arithmetic.
        let found = unit_evidence.rows().into_iter().any(|row| {
            let step = threshold - unit.dot(&row);
            for j in 0..projected.len() {
                projected[j] = (row[j] + unit[j] * step).clamp(0.0, 1.0);
            }
            witness_holds(
                &retained,
                index,
                &others,
                projected.view(),
                redundancy_margin,
            )
        });
        retained[index].3 = match found.then_some(&projected) {
            Some(point) => Some(
                bounds
                    .interpolate(point.view().insert_axis(Axis(0)))?
                    .row(0)
                    .to_owned(),
            ),
            None => {
                keep[index] = is_new[original[index]];
                None
            }
        };
    }
    Ok(collect_retained(retained, keep))
}

/// Return the minimum of the unit normal of cut `index` over the unit box and the `others` cuts,
/// with a minimizing point, or None when a program fails.
///
/// The minimum comes from `generated_minimum`, which stops early when the minimum reaches `stop_at`.
/// The decision of `prune_planar_cuts` compares only this minimum with `stop_at`, so in exact arithmetic
/// it equals the decision of one program with every row. Only the stored witness point can differ when
/// the program has several minimizing points. Where a full program fails numerically, its cut stays without
/// proof; the subset programs can then prove the removal, so later growth and trimming can differ in floating point.
fn redundancy_minimum(
    retained: &[PlanarCutCandidate],
    index: usize,
    others: &[usize],
    stop_at: f64,
) -> RegionResult<Option<(f64, Array1<f64>)>> {
    generated_minimum(
        &retained[index].1,
        |other| (retained[other].1.view(), retained[other].2),
        others,
        retained.len(),
        Some(stop_at),
    )
}

/// Minimize `objective · u` over the unit box and the rows `normal · u >= threshold` of `candidates`,
/// with a minimizing point, or None when a program fails. This is constraint generation.
///
/// Inputs: a finite objective of the program width, a row accessor that returns the finite normal and
/// threshold of a row index, the candidate row indices (each below `row_count`), and an optional early stop.
/// Output: the minimum and a minimizing point in the unit box.
///
/// Behavior: the method solves the program with a subset of the candidate rows, which starts empty.
/// The first subset program has the unit box only. Its minimum has a closed form: `u_j = 1` where the
/// objective coefficient is negative and `u_j = 0` elsewhere, with the sum of the negative coefficients as
/// its value. Later subsets use the simplex method. The method stops when the minimum reaches `stop_at`,
/// or when the minimizing point meets every candidate row within the simplex feasibility tolerance
/// (relative to the row threshold, at least 1). Otherwise it adds the most violated rows, at most
/// `max(2 * dimension, 8)`, and solves again. Each round adds at least one row, so at most
/// `candidates.len()` rounds run after the first.
///
/// Theory: fewer rows give a larger feasible set, so each subset minimum is a lower bound of the full
/// minimum. A subset minimum at or above `stop_at` therefore proves that the full minimum reaches it.
/// A minimizing point that meets every row is feasible for the full program, so its value is the full
/// minimum. The subset programs have few rows, so each one costs far less than the full program, whose
/// dense simplex work grows with the cube of the row count. They also fail less often. The closed form
/// of the first program cannot fail. It can differ from a simplex solution at rounding level, because the
/// simplex treats a cost below its optimality tolerance as zero.
fn generated_minimum<'a>(
    objective: &Array1<f64>,
    row: impl Fn(usize) -> (ArrayView1<'a, f64>, f64),
    candidates: &[usize],
    row_count: usize,
    stop_at: Option<f64>,
) -> RegionResult<Option<(f64, Array1<f64>)>> {
    let dimension = objective.len();
    let tolerance = SimplexOptions::default().feasibility_tolerance;
    let batch = (2 * dimension).max(8);
    let mut active: Vec<usize> = Vec::new();
    let mut is_active = vec![false; row_count];
    loop {
        let (value, point) = if active.is_empty() {
            unit_box_minimum(objective)
        } else {
            let matrix =
                Array2::from_shape_fn((active.len(), dimension), |(i, j)| -row(active[i]).0[j]);
            let rhs = Array1::from_iter(active.iter().map(|&other| -row(other).1));
            let Some(solution) = solve_unit_lp(objective.clone(), matrix, rhs)? else {
                return Ok(None);
            };
            solution
        };
        if stop_at.is_some_and(|limit| value >= limit) {
            return Ok(Some((value, point)));
        }
        let mut violated: Vec<(f64, usize)> = candidates
            .iter()
            .filter(|&&other| !is_active[other])
            .filter_map(|&other| {
                let (normal, threshold) = row(other);
                let gap = threshold - normal.dot(&point);
                (gap > tolerance * threshold.abs().max(1.0)).then_some((gap, other))
            })
            .collect();
        if violated.is_empty() {
            return Ok(Some((value, point)));
        }
        // The most violated rows first; equal gaps keep the input order, so the rounds are reproducible.
        violated.sort_by(|first, second| second.0.total_cmp(&first.0).then(first.1.cmp(&second.1)));
        for &(_, other) in violated.iter().take(batch) {
            is_active[other] = true;
            active.push(other);
        }
    }
}

/// Return the minimum of `objective · u` over the unit box and a minimizing vertex.
/// Each coordinate is chosen on its own: one where the coefficient is negative, zero elsewhere.
/// The value sums the negative coefficients in coordinate order.
fn unit_box_minimum(objective: &Array1<f64>) -> (f64, Array1<f64>) {
    let mut value = 0.0;
    let mut point = Array1::zeros(objective.len());
    for (j, &coefficient) in objective.iter().enumerate() {
        if coefficient < 0.0 {
            value += coefficient;
            point[j] = 1.0;
        }
    }
    (value, point)
}

/// Move a stored physical witness by a displacement in domain-unit coordinates, clamped to the unit box.
///
/// Inputs: the domain, a finite physical witness, and the unit-coordinate displacement of its cut anchor
/// during growth. Output: the moved physical witness. Plane-direction growth without clipping moves the plane
/// along its normal, so the moved witness keeps its distance to its own plane, and its slack to every other
/// plane does not decrease. The caller still checks the witness before it trusts it.
pub(super) fn moved_witness(
    bounds: &DesignBox,
    point: &Array1<f64>,
    displacement: ArrayView1<'_, f64>,
) -> RegionResult<Array1<f64>> {
    let unit = unit_point(bounds, point)?;
    let moved = Array1::from_shape_fn(unit.len(), |j| (unit[j] + displacement[j]).clamp(0.0, 1.0));
    Ok(bounds
        .interpolate(moved.view().insert_axis(Axis(0)))?
        .row(0)
        .to_owned())
}

/// Return a stored physical witness in domain-unit coordinates, clamped to the unit box.
fn unit_point(bounds: &DesignBox, point: &Array1<f64>) -> RegionResult<Array1<f64>> {
    Ok(bounds
        .unit_coordinates(point.clone().insert_axis(Axis(0)).view())?
        .row(0)
        .mapv(|value| value.clamp(0.0, 1.0)))
}

/// Return whether a unit-box point is a witness of cut `index`: every other listed cut accepts it,
/// with the planar rounding allowance, and it lies on the keep side of the plane by less than the margin.
fn witness_holds(
    retained: &[PlanarCutCandidate],
    index: usize,
    others: &[usize],
    normalized: ArrayView1<'_, f64>,
    redundancy_margin: f64,
) -> bool {
    let (_, unit, threshold, _) = &retained[index];
    others.iter().all(|&other| {
        let row = &retained[other].1;
        // K * eps of planar membership, K = max(10, d + 2), on unit-box terms.
        let rounding = projection_rounding_factor(normalized.len())
            * f64::EPSILON
            * (row
                .iter()
                .zip(normalized)
                .map(|(a, b)| (a * b).abs())
                .sum::<f64>()
                + retained[other].2.abs());
        row.dot(&normalized) - retained[other].2 >= -rounding
    }) && unit.dot(&normalized) < *threshold + redundancy_margin
}

/// Return the retained cuts and witnesses of the kept candidates, in input order.
fn collect_retained(retained: Vec<PlanarCutCandidate>, keep: Vec<bool>) -> PrunedPlanarCuts {
    let mut output = Vec::new();
    let mut proofs = Vec::new();
    for ((cut, _, _, witness), retained) in retained.into_iter().zip(keep) {
        if retained {
            output.push(cut);
            proofs.push(witness);
        }
    }
    (output, proofs)
}

/// Validate pruning inputs, drop parallel weaker cuts, and prepare unit normals and thresholds.
/// Return the input index of every candidate and the candidates in input order.
/// With `check_parallel` false the parallel-cut grouping is skipped (see `prune_planar_cuts_exact`).
fn pruning_candidates(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
    check_parallel: bool,
) -> RegionResult<(Vec<usize>, Vec<PlanarCutCandidate>)> {
    if !redundancy_margin.is_finite()
        || redundancy_margin < 0.0
        || (!witnesses.is_empty() && witnesses.len() != cuts.len())
        || cuts
            .iter()
            .any(|cut| cut.anchor().len() != bounds.dimension())
    {
        return Err(RegionError::InvalidInput(
            "pruning needs a finite nonnegative margin and aligned witnesses".into(),
        ));
    }
    let widths = bounds.lengths();
    let redundant = if check_parallel {
        parallel_dominance(cuts, &widths)
    } else {
        vec![false; cuts.len()]
    };
    let mut original = Vec::new();
    let mut retained: Vec<PlanarCutCandidate> = Vec::new();
    for (index, cut) in cuts.iter().enumerate() {
        if redundant[index] {
            continue;
        }
        let direction = cut.scaled_direction();
        let coefficients = direction * &widths;
        let unit = unit_direction(coefficients.view())?;
        let scale = coefficients
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let norm = coefficients
            .iter()
            .fold(0.0_f64, |value, component| value.hypot(component / scale));
        let threshold = direction
            .iter()
            .enumerate()
            .map(|(j, value)| (cut.anchor()[j] - bounds.lower()[j]) * value)
            .sum::<f64>()
            / scale
            / norm;
        if detailed && !threshold.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar redundancy threshold is not finite",
            ));
        }
        let witness = witnesses.get(index).cloned().flatten();
        original.push(index);
        retained.push((cut.clone(), unit, threshold, witness));
    }
    Ok((original, retained))
}

/// Solve a finite linear objective over unit-box inequalities. A failed solve returns None, not a proof.
/// The pivot limit grows with the program, as `GeometryWorkPolicy::maximum_linear_program_iterations` states.
pub(super) fn solve_unit_lp(
    linear: Array1<f64>,
    matrix: Array2<f64>,
    rhs: Array1<f64>,
) -> RegionResult<Option<(f64, Array1<f64>)>> {
    let dimension = linear.len();
    let rows = matrix.nrows();
    let model = LinearProgram {
        linear,
        constant: 0.0,
        bounds: ProgramBounds::new(Array1::zeros(dimension), Array1::ones(dimension))?,
        integer_variables: Vec::new(),
        constraints: LinearConstraints::new(
            matrix,
            rhs,
            Array2::zeros((0, dimension)),
            Array1::zeros(0),
        )?,
    };
    let result = solve_linear_program(
        &model,
        &SimplexOptions {
            max_iterations: linear_program_iteration_limit(rows, dimension),
            retain_history: false,
            ..Default::default()
        },
    )?;
    Ok(
        if result.status == OptimizationStatus::Optimal
            && result.success
            && result.feasible == Some(true)
        {
            result
                .objective_value
                .map(|value| (value, result.point.mapv(|x| x.clamp(0.0, 1.0))))
        } else {
            None
        },
    )
}

/// Remove corner cuts whose removed set the other retained cuts already remove, throughout the domain.
///
/// The proof enumerates a coordinate partition: the anchor knots and the interval interiors, strict
/// boundaries included. A partition larger than `maximum_cells` stops the proof and keeps every cut.
///
/// # Errors
///
/// `InvalidInput` for a zero `maximum_cells` or cuts of another dimension.
pub fn prune_corner_cuts_detailed(
    cuts: &[CornerCut],
    bounds: &DesignBox,
    maximum_cells: usize,
) -> RegionResult<Vec<CornerCut>> {
    if maximum_cells == 0 {
        return Err(RegionError::InvalidInput(
            "redundancy_maximum_cells must be positive".into(),
        ));
    }
    if cuts
        .iter()
        .any(|cut| cut.anchor().len() != bounds.dimension())
    {
        return Err(RegionError::InvalidInput(
            "corner cut dimension differs from bounds".into(),
        ));
    }
    if cuts.len() <= 1 {
        return Ok(cuts.to_vec());
    }
    let Some(axes) = corner_partition_axes(bounds, cuts) else {
        return Ok(cuts.to_vec());
    };
    let Some(count) = axes
        .iter()
        .try_fold(1_usize, |count, axis| count.checked_mul(axis.len()))
    else {
        return Ok(cuts.to_vec());
    };
    if count > maximum_cells {
        return Ok(cuts.to_vec());
    }
    // Partition representatives have constant strict membership on each open piece.
    // Count removals once, then remove redundant cuts in stable input order.
    // The representatives form a product grid: row `i_0 + n_0 * (i_1 + n_1 * ...)` holds `axes[j][i_j]`.
    // Each axis is sorted without duplicates, so the values that a cut removes on axis `j` form one index
    // range: those above the anchor for a cut that removes larger values, and those below it otherwise.
    // The representatives that a cut removes are therefore the product of its ranges, its index box.
    // `removals[row]` counts the kept cuts that remove that representative.
    let lengths: Vec<usize> = axes.iter().map(Vec::len).collect();
    let index_boxes: Vec<Vec<(usize, usize)>> = cuts
        .iter()
        .map(|cut| {
            axes.iter()
                .enumerate()
                .map(|(j, axis)| {
                    let anchor = cut.anchor()[j];
                    if cut.direction()[j] {
                        (axis.partition_point(|value| *value <= anchor), axis.len())
                    } else {
                        (0, axis.partition_point(|value| *value < anchor))
                    }
                })
                .collect()
        })
        .collect();
    let mut removals = vec![0_usize; count];
    for index_box in &index_boxes {
        for_each_in_index_box(&lengths, index_box, |row| {
            removals[row] += 1;
            true
        });
    }
    let mut keep = vec![true; cuts.len()];
    for candidate in 0..cuts.len() {
        // A cut is necessary when it alone removes some representative.
        let necessary =
            !for_each_in_index_box(&lengths, &index_boxes[candidate], |row| removals[row] != 1);
        if !necessary {
            keep[candidate] = false;
            // Every representative of its box still counts this cut, so each count is positive.
            for_each_in_index_box(&lengths, &index_boxes[candidate], |row| {
                removals[row] -= 1;
                true
            });
        }
    }
    Ok(cuts
        .iter()
        .zip(keep)
        .filter_map(|(cut, keep)| keep.then_some(cut.clone()))
        .collect())
}

/// Visit every flat index of a product of per-axis index ranges, until `visit` returns false.
///
/// Inputs: the length of each axis, one half-open range `[start, end)` per axis, and the visitor.
/// The flat index of the axis indices `i_j` is `i_0 + n_0 * (i_1 + n_1 * (...))`, so axis 0 varies fastest
/// and the innermost loop runs over contiguous indices. An empty range visits nothing.
/// Output: false when `visit` returned false, which stops the visit, and true otherwise.
pub(super) fn for_each_in_index_box(
    lengths: &[usize],
    ranges: &[(usize, usize)],
    mut visit: impl FnMut(usize) -> bool,
) -> bool {
    if ranges.is_empty() || ranges.iter().any(|(start, end)| start >= end) {
        return true;
    }
    let mut strides = vec![1_usize; lengths.len()];
    for axis in 1..lengths.len() {
        strides[axis] = strides[axis - 1] * lengths[axis - 1];
    }
    let mut position: Vec<usize> = ranges.iter().map(|(start, _)| *start).collect();
    loop {
        let base: usize = (1..lengths.len())
            .map(|axis| position[axis] * strides[axis])
            .sum();
        for first in ranges[0].0..ranges[0].1 {
            if !visit(base + first) {
                return false;
            }
        }
        let mut axis = 1;
        loop {
            if axis == lengths.len() {
                return true;
            }
            position[axis] += 1;
            if position[axis] < ranges[axis].1 {
                break;
            }
            position[axis] = ranges[axis].0;
            axis += 1;
        }
    }
}

/// Try local complete coverage proofs only when the full corner partition exceeds its cap.
/// All cuts and bounds are finite and dimension-aligned. Zero neighbors preserves the full-proof-only policy.
fn prune_corner_cuts_with_neighbors(
    cuts: &[CornerCut],
    bounds: &DesignBox,
    maximum_cells: usize,
    neighbor_count: usize,
) -> RegionResult<Vec<CornerCut>> {
    let Some(axes) = corner_partition_axes(bounds, cuts) else {
        return Ok(cuts.to_vec());
    };
    let count = axes
        .iter()
        .try_fold(1usize, |count, axis| count.checked_mul(axis.len()));
    if count.is_some_and(|count| count <= maximum_cells) || neighbor_count == 0 {
        return prune_corner_cuts_detailed(cuts, bounds, maximum_cells);
    }
    // Volume overlap only ranks candidate neighbors. A complete strict-boundary partition proves each deletion.
    let mut keep = vec![true; cuts.len()];
    for candidate in 0..cuts.len() {
        let lower = Array1::from_shape_fn(bounds.dimension(), |j| {
            if cuts[candidate].direction()[j] {
                cuts[candidate].anchor()[j].clamp(bounds.lower()[j], bounds.upper()[j])
            } else {
                bounds.lower()[j]
            }
        });
        let upper = Array1::from_shape_fn(bounds.dimension(), |j| {
            if cuts[candidate].direction()[j] {
                bounds.upper()[j]
            } else {
                cuts[candidate].anchor()[j].clamp(bounds.lower()[j], bounds.upper()[j])
            }
        });
        if (0..bounds.dimension()).any(|j| lower[j] == upper[j]) {
            // The strict removed set of this cut holds no point of the positive-width domain.
            keep[candidate] = false;
            continue;
        }
        let mut neighbors: Vec<(usize, f64)> = (0..cuts.len())
            .filter(|&i| i != candidate && keep[i])
            .map(|i| {
                let overlap = (0..bounds.dimension()).fold(1.0, |product, j| {
                    let low = if cuts[i].direction()[j] {
                        cuts[i].anchor()[j].clamp(bounds.lower()[j], bounds.upper()[j])
                    } else {
                        bounds.lower()[j]
                    };
                    let high = if cuts[i].direction()[j] {
                        bounds.upper()[j]
                    } else {
                        cuts[i].anchor()[j].clamp(bounds.lower()[j], bounds.upper()[j])
                    };
                    product * (high.min(upper[j]) - low.max(lower[j])).max(0.0)
                        / (upper[j] - lower[j])
                });
                (i, overlap)
            })
            .collect();
        neighbors.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
        neighbors.truncate(neighbor_count);
        if neighbors.iter().map(|(_, overlap)| overlap).sum::<f64>() < 1.0 - 1e-9 {
            continue;
        }
        let local: Vec<_> = std::iter::once(cuts[candidate].clone())
            .chain(
                neighbors
                    .iter()
                    .filter(|(_, overlap)| *overlap > 0.0)
                    .map(|(i, _)| cuts[*i].clone()),
            )
            .collect();
        let Some(mut axes) = corner_partition_axes(bounds, &local) else {
            continue;
        };
        for (j, axis) in axes.iter_mut().enumerate() {
            axis.retain(|value| {
                if cuts[candidate].direction()[j] {
                    *value > cuts[candidate].anchor()[j]
                } else {
                    *value < cuts[candidate].anchor()[j]
                }
            });
        }
        let Some(count) = axes
            .iter()
            .try_fold(1usize, |count, axis| count.checked_mul(axis.len()))
        else {
            continue;
        };
        if count > maximum_cells {
            continue;
        }
        let mut point = Array1::zeros(bounds.dimension());
        let covered = (0..count).all(|mut row| {
            for (j, axis) in axes.iter().enumerate() {
                point[j] = axis[row % axis.len()];
                row /= axis.len();
            }
            local[1..]
                .iter()
                .any(|cut| corner_removes(cut, point.view()))
        });
        keep[candidate] = !covered;
    }
    let selected: Vec<_> = cuts
        .iter()
        .zip(keep)
        .filter_map(|(cut, keep)| keep.then_some(cut.clone()))
        .collect();
    prune_corner_cuts_detailed(&selected, bounds, maximum_cells)
}

/// Return the exact coordinate partition used to prove strict-orthant membership.
/// Endpoints and interval midpoints cover all boundary strata of a finite box.
/// None means an open stratum has no representable midpoint, so this floating-point proof cannot certify coverage.
fn corner_partition_axes(bounds: &DesignBox, cuts: &[CornerCut]) -> Option<Vec<Vec<f64>>> {
    (0..bounds.dimension())
        .map(|j| {
            let mut knots = vec![bounds.lower()[j], bounds.upper()[j]];
            knots.extend(
                cuts.iter()
                    .map(|cut| cut.anchor()[j])
                    .filter(|value| *value > bounds.lower()[j] && *value < bounds.upper()[j]),
            );
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            let mut axis = knots.clone();
            for pair in knots.windows(2) {
                let midpoint = pair[0] / 2.0 + pair[1] / 2.0;
                if midpoint <= pair[0] || midpoint >= pair[1] {
                    return None;
                }
                axis.push(midpoint);
            }
            axis.sort_by(f64::total_cmp);
            axis.dedup();
            Some(axis)
        })
        .collect()
}

/// Test strict corner inequalities on one finite point. Equality on any face remains retained.
fn corner_removes(cut: &CornerCut, point: ndarray::ArrayView1<'_, f64>) -> bool {
    (0..point.len()).all(|j| {
        if cut.direction()[j] {
            point[j] > cut.anchor()[j]
        } else {
            point[j] < cut.anchor()[j]
        }
    })
}

/// Tighten a box that contains the region by complete corner-slice proofs. Membership keeps the envelope.
/// A capped face stays at its unproved coordinate. An empty region returns the supplied box.
///
/// Output: the box and a completeness flag. The flag is true when no face stopped at `maximum_points`.
/// A complete box is then the smallest box of the region, or the supplied box of a proven empty region,
/// so a new search from that box with the same region returns the same box.
pub(super) fn corner_sampling_box(
    envelope: &DesignBox,
    cuts: &[CornerCut],
    maximum_points: usize,
) -> (DesignBox, bool) {
    if cuts.is_empty() {
        return (envelope.clone(), true);
    }
    let mut capped = false;
    let mut lower = envelope.lower().clone();
    let mut upper = envelope.upper().clone();
    for coordinate in 0..envelope.dimension() {
        for is_lower in [true, false] {
            let mut candidates = vec![if is_lower {
                lower[coordinate]
            } else {
                upper[coordinate]
            }];
            candidates.extend(
                cuts.iter()
                    .filter(|cut| cut.direction()[coordinate] != is_lower)
                    .map(|cut| cut.anchor()[coordinate])
                    .filter(|value| {
                        if is_lower {
                            *value > lower[coordinate] && *value <= upper[coordinate]
                        } else {
                            *value >= lower[coordinate] && *value < upper[coordinate]
                        }
                    }),
            );
            candidates.sort_by(f64::total_cmp);
            candidates.dedup();
            if !is_lower {
                candidates.reverse();
            }
            let Some(face) = first_corner_member_slice(
                &lower,
                &upper,
                coordinate,
                &candidates,
                cuts,
                maximum_points,
                &mut capped,
            ) else {
                return (envelope.clone(), !capped);
            };
            if is_lower {
                lower[coordinate] = face;
            } else {
                upper[coordinate] = face;
            }
        }
    }
    // Every selected face lies in the original ordered coordinate interval.
    match DesignBox::new(lower, upper) {
        Ok(bounds) => (bounds, !capped),
        Err(_) => (envelope.clone(), false),
    }
}

/// Return the first nonempty or capped face; return None only after proving every candidate face empty.
/// The lower grid uses anchors of lower-directed active cuts. Moving down to a grid knot cannot enter a removed corner.
/// A face returned at the point cap, or at a grid size beyond `usize`, sets `capped`.
fn first_corner_member_slice(
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    coordinate: usize,
    candidates: &[f64],
    cuts: &[CornerCut],
    maximum_points: usize,
    capped: &mut bool,
) -> Option<f64> {
    for &face in candidates {
        let active: Vec<_> = cuts
            .iter()
            .filter(|cut| {
                if cut.direction()[coordinate] {
                    face > cut.anchor()[coordinate]
                } else {
                    face < cut.anchor()[coordinate]
                }
            })
            .collect();
        if active.is_empty() {
            return Some(face);
        }
        let dimensions: Vec<_> = (0..lower.len()).filter(|&j| j != coordinate).collect();
        if dimensions.is_empty() {
            continue;
        }
        let axes: Vec<Vec<f64>> = dimensions
            .iter()
            .map(|&j| {
                let mut axis = vec![lower[j]];
                axis.extend(
                    active
                        .iter()
                        .filter(|cut| !cut.direction()[j])
                        .map(|cut| cut.anchor()[j])
                        .filter(|value| *value > lower[j] && *value <= upper[j]),
                );
                axis.sort_by(f64::total_cmp);
                axis.dedup();
                axis
            })
            .collect();
        let Some(count) = axes
            .iter()
            .try_fold(1usize, |count, axis| count.checked_mul(axis.len()))
        else {
            *capped = true;
            return Some(face);
        };
        if count > maximum_points {
            *capped = true;
            return Some(face);
        }
        let mut point = lower.clone();
        point[coordinate] = face;
        for mut row in 0..count {
            for (&j, axis) in dimensions.iter().zip(&axes) {
                point[j] = axis[row % axis.len()];
                row /= axis.len();
            }
            if active.iter().all(|cut| !corner_removes(cut, point.view())) {
                return Some(face);
            }
        }
    }
    None
}

/// Return a stable unit vector for finite entries. An all-zero vector stays zero.
pub(super) fn unit_direction(vector: ndarray::ArrayView1<'_, f64>) -> RegionResult<Array1<f64>> {
    let scale = vector
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if !scale.is_finite() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "growth direction is not finite",
        ));
    }
    if scale == 0.0 {
        return Ok(Array1::zeros(vector.len()));
    }
    let scaled = vector.mapv(|value| value / scale);
    let norm = scaled
        .iter()
        .fold(0.0_f64, |norm, value| norm.hypot(*value));
    Ok(scaled / norm)
}

/// Join finite evidence matrices and anchor rows. Optional deduplication sorts lexicographically.
/// The rows are copied once into one flat row-major buffer: the parts in order, then the anchors.
pub(super) fn evidence_rows(
    parts: &[ArrayView2<'_, f64>],
    anchors: &[Array1<f64>],
    dimension: usize,
    unique: bool,
) -> RegionResult<Array2<f64>> {
    let count = parts.iter().map(|part| part.nrows()).sum::<usize>() + anchors.len();
    let mut values: Vec<f64> = Vec::with_capacity(count.saturating_mul(dimension));
    for part in parts {
        validate_points(*part, dimension)?;
        values.extend(part.iter().copied());
    }
    for anchor in anchors {
        values.extend(anchor.iter().copied());
    }
    let joined = Array2::from_shape_vec((count, dimension), values)
        .map_err(|error| RegionError::InvalidInput(error.to_string()))?;
    Ok(if unique {
        joined.select(Axis(0), &sorted_unique_last_rows(joined.view()))
    } else {
        joined
    })
}

/// Return the prior rows at the coordinate extrema of all rows and of inside rows.
/// Stored shape flags can also mark cut anchors, so the extrema are recomputed. An obsolete anchor does not survive.
/// With `sorted_once` true each row occurs once in input order, as corner regions keep it.
/// Otherwise the rows follow the extrema order and can repeat, as planar regions keep them.
pub(super) fn extreme_evidence(
    definition: Option<&RegionDefinition>,
    dimension: usize,
    sorted_once: bool,
) -> Array2<f64> {
    let Some(definition) = definition else {
        return Array2::zeros((0, dimension));
    };
    let mut rows = definition.coordinate_extreme_rows();
    if sorted_once {
        rows.sort_unstable();
        rows.dedup();
    }
    definition.samples().select(Axis(0), &rows)
}

/// Move finite in-domain rows on bounded rays about a centroid. Outside rows are excluded from the returned copies.
pub(super) fn moved_evidence(
    samples: ArrayView2<'_, f64>,
    bounds: &DesignBox,
    center: &Array1<f64>,
    rate: f64,
    normalize: bool,
    sign: f64,
) -> RegionResult<Array2<f64>> {
    let contained = bounds.contains(samples)?;
    let selected = samples.select(
        Axis(0),
        &contained
            .iter()
            .enumerate()
            .filter_map(|(i, inside)| inside.then_some(i))
            .collect::<Vec<_>>(),
    );
    let start = bounds.unit_coordinates(selected.view())?;
    let center_unit = bounds
        .unit_coordinates(center.clone().insert_axis(Axis(0)).view())?
        .row(0)
        .to_owned();
    let mut moved = start.clone();
    for i in 0..start.nrows() {
        let offset = if normalize {
            &start.row(i) - &center_unit
        } else {
            &selected.row(i) - center
        };
        let direction = unit_direction(offset.view())? * sign;
        let mut step = rate;
        for j in 0..direction.len() {
            if direction[j] > 0.0 {
                step = step.min((1.0 - start[[i, j]]) / direction[j]);
            } else if direction[j] < 0.0 {
                step = step.min(-start[[i, j]] / direction[j]);
            }
        }
        for j in 0..direction.len() {
            moved[[i, j]] = (start[[i, j]] + step * direction[j]).clamp(0.0, 1.0);
        }
    }
    Ok(bounds.interpolate(moved.view())?)
}

/// Derive a tight envelope from in-domain evidence before applying cuts. Empty evidence cannot infer an envelope.
pub(super) fn evidence_envelope(
    samples: ArrayView2<'_, f64>,
    bounds: &DesignBox,
) -> RegionResult<DesignBox> {
    validate_points(samples, bounds.dimension())?;
    let contained = bounds.contains(samples)?;
    let indices: Vec<usize> = contained
        .iter()
        .enumerate()
        .filter_map(|(i, inside)| inside.then_some(i))
        .collect();
    if indices.is_empty() {
        return Err(RegionError::InvalidInput(
            "cut region needs an envelope or inside evidence".into(),
        ));
    }
    let selected = samples.select(Axis(0), &indices);
    Ok(DesignBox::new(
        Array1::from_iter(
            selected
                .columns()
                .into_iter()
                .map(|column| column.iter().copied().fold(f64::INFINITY, f64::min)),
        ),
        Array1::from_iter(
            selected
                .columns()
                .into_iter()
                .map(|column| column.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        ),
    )?)
}

/// Align nearby opposite faces using only prior inside-evidence spans. Positive tolerance can change geometry.
pub(super) fn detach_corners(
    cuts: &mut [CornerCut],
    active: ArrayView2<'_, f64>,
    tolerance: f64,
) -> RegionResult<()> {
    if cuts.len() < 2 || active.nrows() == 0 || tolerance == 0.0 {
        return Ok(());
    }
    let allowed = Array1::from_iter(active.columns().into_iter().map(|column| {
        tolerance
            * (column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - column.iter().copied().fold(f64::INFINITY, f64::min))
    }));
    for i in 0..cuts.len() {
        for other in 0..cuts.len() {
            let distance = Array1::from_shape_fn(allowed.len(), |j| {
                (cuts[other].anchor()[j] - cuts[i].anchor()[j])
                    * if cuts[i].direction()[j] { -1.0 } else { 1.0 }
            });
            let axis = (0..distance.len())
                .max_by(|&a, &b| distance[a].total_cmp(&distance[b]).then(b.cmp(&a)))
                .unwrap();
            if distance[axis].abs() <= allowed[axis] {
                let mut anchor = cuts[other].anchor().clone();
                for j in 0..allowed.len() {
                    if distance[j] >= 0.0
                        && distance[j] <= allowed[j]
                        && cuts[other].direction()[j] != cuts[i].direction()[j]
                    {
                        anchor[j] = cuts[i].anchor()[j];
                    }
                }
                cuts[other] = CornerCut::new(anchor, cuts[other].direction().clone())?;
            }
        }
    }
    Ok(())
}

impl super::PlanarRegion {
    /// Return the validated lifecycle controls without copying them.
    pub fn options(&self) -> &PlanarRegionOptions {
        &self.options
    }
    /// Replace lifecycle controls and discard dependent proposal and measure caches.
    pub fn with_options(mut self, options: PlanarRegionOptions) -> RegionResult<Self> {
        options.validate()?;
        self.options = options;
        self.sampling_cache.take();
        self.sampling_optima.replace(None);
        self.measure_cache.clear();
        if let Some(definition) = self.definition.take() {
            let shape = definition.coordinate_extreme_mask();
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        self.mark_anchors()?;
        Ok(self)
    }
    /// Replace native ranking options. Membership remains deficit-based.
    pub fn with_scoring(mut self, options: crate::RegionScoringOptions) -> Self {
        self.scoring = options;
        self
    }
    /// Return cut-adding updates since the last detailed-check cadence boundary.
    pub fn redundancy_check_count(&self) -> usize {
        self.redundancy_check_count
    }
    /// Return a new region of the same domain and options from finite evidence rows and cuts.
    ///
    /// With `envelope` `None`, the envelope is inferred: first from the in-domain rows, then, after one
    /// classification pass, from the rows labeled inside.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid rows or cuts, or for an inferred envelope without in-domain evidence.
    pub fn generated(
        &self,
        samples: ArrayView2<'_, f64>,
        cuts: Vec<PlanarCut>,
        envelope: Option<DesignBox>,
    ) -> RegionResult<Self> {
        let infer = envelope.is_none();
        let initial = match envelope {
            Some(value) => value,
            None => evidence_envelope(samples, &self.bounds)?,
        };
        let mut region = Self::from_box(self.bounds.clone(), initial, cuts)?;
        region.options = self.options.clone();
        region.scoring = self.scoring.clone();
        region = region.with_evidence(samples)?;
        if infer {
            let active = region.definition.as_ref().unwrap().active_design();
            region.envelope = evidence_envelope(active.view(), &region.bounds)?;
        }
        Ok(region)
    }
    /// Prepare cuts and final evidence without classification.
    pub(crate) fn prepare_update(
        &self,
        samples: ArrayView2<'_, f64>,
        new_cuts: &[PlanarCut],
        trial: bool,
    ) -> RegionResult<(Self, Array2<f64>)> {
        validate_points(samples, self.bounds.dimension())?;
        // `updated` replaces the evidence record, so the copy leaves it out instead of cloning every row.
        // `with_evidence` infers an envelope only for a region without a record that is not initialized.
        // A source record therefore counts as initialization, so that decision stays the same.
        let mut region = Self {
            bounds: self.bounds.clone(),
            envelope: self.envelope.clone(),
            cuts: self.cuts.clone(),
            definition: None,
            scoring: self.scoring.clone(),
            options: self.options.clone(),
            redundancy_witnesses: Vec::new(),
            sampling_cache: std::cell::OnceCell::new(),
            sampling_optima: std::cell::RefCell::new(self.sampling_optima.borrow().clone()),
            initialized: self.initialized || self.definition.is_some(),
            redundancy_check_count: self.redundancy_check_count,
            measure_cache: crate::base::MeasureCountCache::default(),
            vertex_cache: std::cell::RefCell::new(None),
        };
        region.cuts.extend_from_slice(new_cuts);
        if region
            .cuts
            .iter()
            .any(|cut| cut.anchor().len() != self.bounds.dimension())
        {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        if self.definition.is_none() && !self.initialized {
            region.envelope = evidence_envelope(samples, &self.bounds)?;
            region.initialized = true;
            region.sampling_optima.replace(None);
            region.redundancy_witnesses = self.redundancy_witnesses.clone();
            return Ok((region, samples.to_owned()));
        }
        let earlier = extreme_evidence(self.definition.as_ref(), self.bounds.dimension(), false);
        let mut witnesses = if self.redundancy_witnesses.len() == self.cuts.len() {
            self.redundancy_witnesses.clone()
        } else {
            vec![None; self.cuts.len()]
        };
        witnesses.extend((0..new_cuts.len()).map(|_| None));
        let mut witness_rule_removed = false;
        if self.options.check_redundant_trimming_update && region.cuts.len() > 1 {
            (region.cuts, witnesses) = prune_planar_cuts(
                &region.cuts,
                &self.bounds,
                self.options.redundancy_margin,
                false,
                &witnesses,
            )?;
            if !new_cuts.is_empty() {
                region.redundancy_check_count += 1;
                if region.redundancy_check_count >= self.options.check_redundancy_cadence {
                    region.redundancy_check_count = 0;
                    if !trial && self.options.perform_detailed_redundancy_check {
                        // The first pass above kept one cut of every group of equal normals, or the whole group
                        // when a comparison was unavailable. A second grouping would remove nothing, so it is skipped.
                        (region.cuts, witnesses) = match self.options.redundancy_rule {
                            PlanarRedundancyRule::Exact => prune_planar_cuts_exact(
                                &region.cuts,
                                &self.bounds,
                                self.options.redundancy_margin,
                                true,
                                &witnesses,
                                false,
                            )?,
                            PlanarRedundancyRule::Witness => {
                                let is_new: Vec<bool> = region
                                    .cuts
                                    .iter()
                                    .map(|cut| new_cuts.contains(cut))
                                    .collect();
                                let empty = Array2::zeros((0, self.bounds.dimension()));
                                let prior = self
                                    .definition
                                    .as_ref()
                                    .map_or(empty.view(), |definition| definition.samples().view());
                                let anchors: Vec<_> =
                                    region.cuts.iter().map(|cut| cut.anchor().clone()).collect();
                                // `witness_source` selects the projected rows: all stored and new rows before
                                // the anchors, or the anchors alone.
                                let parts: &[ArrayView2<'_, f64>] =
                                    match self.options.witness_source {
                                        PlanarWitnessSource::Evidence => &[prior, samples],
                                        PlanarWitnessSource::Anchors => &[],
                                    };
                                let evidence =
                                    evidence_rows(parts, &anchors, self.bounds.dimension(), false)?;
                                let before = region.cuts.len();
                                let pruned = witness_pruning(
                                    &region.cuts,
                                    &self.bounds,
                                    self.options.redundancy_margin,
                                    &witnesses,
                                    evidence.view(),
                                    &is_new,
                                    false,
                                )?;
                                witness_rule_removed = pruned.0.len() < before;
                                pruned
                            }
                        };
                    }
                }
            }
        }
        region.redundancy_witnesses = witnesses;
        // An exact redundancy removal keeps the nominal region, so the stored optima stay valid.
        // With a positive tolerance the programs bound shifted cuts, and any removal can enlarge that shifted region.
        // The witness rule removes cuts without proof, so its own removals can enlarge the nominal region.
        // The parallel-cut pass before it removes only exactly implied cuts, so with zero tolerance it keeps the optima.
        let tolerance_is_positive = self.options.tolerance.is_some_and(|value| value > 0.0);
        let removed = region.cuts.len() < self.cuts.len() + new_cuts.len();
        if (tolerance_is_positive && removed) || witness_rule_removed {
            region.sampling_optima.replace(None);
        }
        if let Some(optima) = region.sampling_optima.get_mut().as_mut() {
            optima.new_cuts.extend_from_slice(new_cuts);
        }
        let anchors: Vec<_> = region.cuts.iter().map(|cut| cut.anchor().clone()).collect();
        let evidence = evidence_rows(
            &[earlier.view(), samples],
            &anchors,
            self.bounds.dimension(),
            self.options.check_duplicate_points_update,
        )?;
        Ok((region, evidence))
    }
    /// Return the region after adding `cuts` and the evidence rows `samples`, pruned at the configured cadence.
    ///
    /// The prepared evidence is classified once. A `trial` update skips the detailed redundancy pass.
    pub fn updated(
        &self,
        samples: ArrayView2<'_, f64>,
        cuts: &[PlanarCut],
        trial: bool,
    ) -> RegionResult<Self> {
        let (region, evidence) = self.prepare_update(samples, cuts, trial)?;
        let mut region = region.with_evidence(evidence.view())?;
        if self.definition.is_none() && !self.initialized {
            let active = region.definition.as_ref().unwrap().active_design();
            region.envelope = evidence_envelope(active.view(), &region.bounds)?;
        }
        Ok(region)
    }
    /// Apply the shape-evidence policy without further membership classification.
    pub(super) fn mark_anchors(&mut self) -> RegionResult<()> {
        if let Some(definition) = self.definition.take() {
            let mut shape = definition.is_shape().clone();
            if self.options.shape_definition == ShapeDefinition::None {
                shape.fill(false);
            } else if self.options.shape_definition == ShapeDefinition::ExtremesAndAnchors {
                mark_anchor_rows(
                    definition.samples().view(),
                    self.cuts.iter().map(|cut| cut.anchor().view()),
                    &mut shape,
                );
            }
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        Ok(())
    }
    /// Tighten the envelope to the coordinate extremes of the cuts, leaving the hard membership envelope unchanged.
    ///
    /// Axis-aligned cuts move one box face each, without a program. Other cuts use one linear program per
    /// bound and positive-width coordinate, in envelope-normalized coordinates.
    /// Each program runs by constraint generation (`generated_minimum`): it starts with the box rows only and adds
    /// the cut rows that its minimizer violates. A subset minimum is a lower bound of the full minimum, so each
    /// bound still contains the region, and it equals the full bound when the minimizer meets every cut row.
    /// Each program limit widens by ten floating-point spacings of the unit interval, which absorbs solver rounding.
    /// A failed program keeps the envelope, which also contains the region.
    /// A stored optimum that satisfies every cut added since its solve stays optimal for the smaller region,
    /// so its bound stays exactly and its program does not run again.
    /// A positive tolerance shifts each cut outward, so the box holds every row that membership accepts.
    pub(super) fn tightened_box(&self) -> RegionResult<DesignBox> {
        let previous = self.sampling_optima.replace(None);
        if self.cuts.is_empty() {
            return Ok(self.envelope.clone());
        }
        let tolerance = self
            .options
            .tolerance
            .filter(|value| *value > 0.0)
            .unwrap_or(0.0);
        let dimension = self.bounds.dimension();
        let directions: Vec<&Array1<f64>> =
            self.cuts.iter().map(PlanarCut::scaled_direction).collect();
        let is_axis_aligned = directions
            .iter()
            .all(|direction| direction.iter().filter(|value| **value != 0.0).count() == 1);
        if is_axis_aligned {
            let mut lower = self.envelope.lower().clone();
            let mut upper = self.envelope.upper().clone();
            for (cut, direction) in self.cuts.iter().zip(&directions) {
                let Some(axis) = direction.iter().position(|value| *value != 0.0) else {
                    continue;
                };
                let face = cut.anchor()[axis] - tolerance / direction[axis];
                if direction[axis] > 0.0 {
                    lower[axis] = lower[axis].max(face);
                } else {
                    upper[axis] = upper[axis].min(face);
                }
            }
            return Ok(DesignBox::new(lower, upper).unwrap_or_else(|_| self.envelope.clone()));
        }
        // Rows g * u >= h in envelope-normalized coordinates u in [0, 1].
        let widths = self.envelope.lengths();
        let active: Vec<usize> = (0..dimension).filter(|&j| widths[j] > 0.0).collect();
        let mut row_matrix: Vec<Array1<f64>> = Vec::new();
        let mut row_offset: Vec<f64> = Vec::new();
        for (cut, direction) in self.cuts.iter().zip(&directions) {
            let row = Array1::from_iter(active.iter().map(|&j| direction[j] * widths[j]));
            let offset = (0..dimension)
                .map(|j| direction[j] * (cut.anchor()[j] - self.envelope.lower()[j]))
                .sum::<f64>()
                - tolerance;
            if !offset.is_finite() || row.iter().any(|value| !value.is_finite()) {
                return Ok(self.envelope.clone());
            }
            let largest = row
                .iter()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()));
            if largest == 0.0 {
                // A constant cut that excludes the envelope keeps the envelope. Otherwise it restricts nothing.
                if offset > 0.0 {
                    return Ok(self.envelope.clone());
                }
                continue;
            }
            // The larger of the coefficients and the threshold keeps the scaled threshold at or below one.
            let scale = largest.max(offset.abs());
            row_matrix.push(row / scale);
            row_offset.push(offset / scale);
        }
        if active.is_empty() || row_matrix.is_empty() {
            return Ok(self.envelope.clone());
        }
        // Each bound program starts from the unit box and adds only the cut rows that its minimizer violates.
        // A bound program has a unit-vector objective and usually few binding rows, so it needs few rows.
        let rows: Vec<usize> = (0..row_matrix.len()).collect();
        let bound_program = |objective: &Array1<f64>| {
            generated_minimum(
                objective,
                |row| (row_matrix[row].view(), row_offset[row]),
                &rows,
                rows.len(),
                None,
            )
        };
        let has_points = active.len() == dimension;
        let mut reused = vec![false; 2 * dimension];
        let mut optima = Array2::zeros((2 * dimension, dimension));
        if let Some(previous) = &previous
            && has_points
        {
            for (i, point) in previous.points.rows().into_iter().enumerate() {
                // A failed direct arithmetic check selects the ordinary program.
                reused[i] = previous.new_cuts.iter().all(|cut| {
                    cut.deficit(point, Some(tolerance))
                        .is_ok_and(|value| value <= 0.0)
                });
                if reused[i] {
                    optima.row_mut(i).assign(&point);
                }
            }
        }
        let mut low = Array1::zeros(dimension);
        let mut high = Array1::ones(dimension);
        for (position, &axis) in active.iter().enumerate() {
            let mut objective = Array1::zeros(active.len());
            objective[position] = 1.0;
            if !reused[axis] {
                let Some((minimum, point)) = bound_program(&objective)? else {
                    return Ok(self.envelope.clone());
                };
                low[axis] = (minimum - 10.0 * f64::EPSILON).clamp(0.0, 1.0);
                if has_points {
                    let physical = self
                        .envelope
                        .interpolate(point.insert_axis(Axis(0)).view())?;
                    optima.row_mut(axis).assign(&physical.row(0));
                }
            }
            objective[position] = -1.0;
            if !reused[dimension + axis] {
                let Some((negative_maximum, point)) = bound_program(&objective)? else {
                    return Ok(self.envelope.clone());
                };
                high[axis] = (-negative_maximum + 10.0 * f64::EPSILON).clamp(0.0, 1.0);
                if has_points {
                    let physical = self
                        .envelope
                        .interpolate(point.insert_axis(Axis(0)).view())?;
                    optima.row_mut(dimension + axis).assign(&physical.row(0));
                }
            }
        }
        let points = evidence_rows(&[], &[low, high], dimension, false)?;
        let mut physical = self.envelope.interpolate(points.view())?;
        if let Some(previous) = previous {
            for axis in 0..dimension {
                if reused[axis] {
                    physical[[0, axis]] = previous.bounds.lower()[axis];
                }
                if reused[dimension + axis] {
                    physical[[1, axis]] = previous.bounds.upper()[axis];
                }
            }
        }
        if (0..dimension).any(|axis| physical[[0, axis]] > physical[[1, axis]]) {
            return Ok(self.envelope.clone());
        }
        let bounds = DesignBox::new(physical.row(0).to_owned(), physical.row(1).to_owned())?;
        if has_points {
            self.sampling_optima
                .replace(Some(super::PlanarSamplingOptima {
                    bounds: bounds.clone(),
                    points: optima,
                    new_cuts: Vec::new(),
                }));
        }
        Ok(bounds)
    }
}

impl super::CornerRemovalRegion {
    /// Return the validated lifecycle controls without copying them.
    pub fn options(&self) -> &CornerRegionOptions {
        &self.options
    }
    /// Replace lifecycle controls and invalidate measure evidence.
    pub fn with_options(mut self, options: CornerRegionOptions) -> RegionResult<Self> {
        options.validate()?;
        self.options = options;
        self.measure_cache.clear();
        self.sampling_cache.take();
        self.sampling_start = None;
        if let Some(definition) = self.definition.take() {
            let shape = definition.coordinate_extreme_mask();
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        self.mark_anchors()?;
        Ok(self)
    }
    /// Replace native ranking options without changing cut membership.
    pub fn with_scoring(mut self, options: crate::RegionScoringOptions) -> Self {
        self.scoring = options;
        self
    }
    /// Return cut-adding updates since the last detailed-check cadence boundary.
    pub fn redundancy_check_count(&self) -> usize {
        self.redundancy_check_count
    }
    /// Return a new region of the same domain and options from finite evidence rows and cuts.
    ///
    /// With `envelope` `None`, the envelope is inferred: first from the in-domain rows, then, after one
    /// classification pass, from the rows labeled inside.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid rows or cuts, or for an inferred envelope without in-domain evidence.
    pub fn generated(
        &self,
        samples: ArrayView2<'_, f64>,
        cuts: Vec<CornerCut>,
        envelope: Option<DesignBox>,
    ) -> RegionResult<Self> {
        let infer = envelope.is_none();
        let initial = match envelope {
            Some(value) => value,
            None => evidence_envelope(samples, &self.bounds)?,
        };
        let mut region = Self::from_box(self.bounds.clone(), initial, cuts)?;
        region.options = self.options.clone();
        region.scoring = self.scoring.clone();
        region = region.with_evidence(samples)?;
        if infer {
            let active = region.definition.as_ref().unwrap().active_design();
            region.envelope = evidence_envelope(active.view(), &region.bounds)?;
        }
        Ok(region)
    }
    /// Prepare update evidence and retained cuts without any membership or provider calls.
    pub(crate) fn prepare_update(
        &self,
        samples: ArrayView2<'_, f64>,
        cuts: &[CornerCut],
        trial: bool,
    ) -> RegionResult<(Self, Array2<f64>)> {
        validate_points(samples, self.bounds.dimension())?;
        // `updated` replaces the evidence record and the sampling box, so the copy leaves both out.
        // `with_evidence` infers an envelope only for a region without a record that is not initialized.
        // A source record therefore counts as initialization, so that decision stays the same.
        let mut region = Self {
            bounds: self.bounds.clone(),
            envelope: self.envelope.clone(),
            cuts: self.cuts.clone(),
            definition: None,
            scoring: self.scoring.clone(),
            options: self.options.clone(),
            initialized: self.initialized || self.definition.is_some(),
            redundancy_check_count: self.redundancy_check_count,
            sampling_cache: std::cell::OnceCell::new(),
            sampling_start: self.sampling_start.clone(),
            measure_cache: crate::base::MeasureCountCache::default(),
            exact_measure_cache: std::cell::RefCell::new(None),
            face_cache: std::cell::RefCell::new(None),
        };
        region.cuts.extend_from_slice(cuts);
        if region
            .cuts
            .iter()
            .any(|cut| cut.anchor().len() != self.bounds.dimension())
        {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        if self.definition.is_none() && !self.initialized {
            region.envelope = evidence_envelope(samples, &self.bounds)?;
            region.initialized = true;
            region.sampling_start = None;
            return Ok((region, samples.to_owned()));
        }
        // New cuts only remove points, so the previous box still contains the region.
        // Aligned anchors can add points, so that search starts from the envelope.
        region.sampling_start = if !cuts.is_empty() && self.options.detach_tolerance > 0.0 {
            None
        } else {
            Some(self.sampling_box().clone())
        };
        if self.options.check_redundant_trimming_update && region.cuts.len() > 1 {
            region.cuts = super::prune_corner_cuts(&region.cuts);
            if !cuts.is_empty() {
                region.redundancy_check_count += 1;
                if region.redundancy_check_count >= self.options.check_redundancy_cadence {
                    region.redundancy_check_count = 0;
                    if !trial && self.options.perform_detailed_redundancy_check {
                        region.cuts = prune_corner_cuts_with_neighbors(
                            &region.cuts,
                            &self.bounds,
                            self.options.redundancy_maximum_cells,
                            self.options.redundancy_neighbor_count,
                        )?;
                    }
                }
            }
        }
        if !cuts.is_empty() {
            let active = self
                .definition
                .as_ref()
                .map(|value| value.active_design())
                .unwrap_or_else(|| Array2::zeros((0, self.bounds.dimension())));
            detach_corners(
                &mut region.cuts,
                active.view(),
                self.options.detach_tolerance,
            )?;
        }
        let earlier = extreme_evidence(self.definition.as_ref(), self.bounds.dimension(), true);
        let anchors: Vec<_> = region.cuts.iter().map(|cut| cut.anchor().clone()).collect();
        let evidence = evidence_rows(
            &[earlier.view(), samples],
            &anchors,
            self.bounds.dimension(),
            self.options.check_duplicate_points_update,
        )?;
        Ok((region, evidence))
    }
    /// Return the region after adding `cuts` and the evidence rows `samples`, pruned at the configured cadence.
    ///
    /// The prepared evidence is classified once. A `trial` update skips the detailed redundancy pass.
    /// An update without cuts keeps the region set, so it reuses a complete sampling-box search of the
    /// source region instead of searching again.
    pub fn updated(
        &self,
        samples: ArrayView2<'_, f64>,
        cuts: &[CornerCut],
        trial: bool,
    ) -> RegionResult<Self> {
        let (region, evidence) = self.prepare_update(samples, cuts, trial)?;
        let mut region = region.with_evidence(evidence.view())?;
        if self.definition.is_none() && !self.initialized {
            let active = region.definition.as_ref().unwrap().active_design();
            region.envelope = evidence_envelope(active.view(), &region.bounds)?;
        } else if cuts.is_empty()
            && let Some((bounds, true)) = self.sampling_cache.get()
        {
            let _ = region.sampling_cache.set((bounds.clone(), true));
        }
        Ok(region)
    }
    /// Apply the shape-evidence policy without further membership classification.
    pub(super) fn mark_anchors(&mut self) -> RegionResult<()> {
        if let Some(definition) = self.definition.take() {
            let mut shape = definition.is_shape().clone();
            if self.options.shape_definition == ShapeDefinition::None {
                shape.fill(false);
            } else if self.options.shape_definition == ShapeDefinition::ExtremesAndAnchors {
                mark_anchor_rows(
                    definition.samples().view(),
                    self.cuts.iter().map(|cut| cut.anchor().view()),
                    &mut shape,
                );
            }
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        Ok(())
    }
}

/// Mark every finite evidence row that equals a finite cut anchor as a shape row.
///
/// Inputs: evidence rows, anchors of the same width, and one shape flag per row, which is only set.
/// A row is marked when it equals some anchor under `==`, so the two zeros are equal.
/// The anchors go into one hash set of `finite_row_key` keys, whose equality is that `==` for finite
/// values. Each row then needs one lookup instead of one comparison per anchor: `O((E + C) * d)` work
/// in place of `O(E * C * d)` for `E` rows and `C` anchors.
fn mark_anchor_rows<'a>(
    samples: ArrayView2<'_, f64>,
    anchors: impl Iterator<Item = ArrayView1<'a, f64>>,
    shape: &mut Array1<bool>,
) {
    let keys: HashSet<Vec<u64>> = anchors.map(finite_row_key).collect();
    if keys.is_empty() {
        return;
    }
    for (i, row) in samples.rows().into_iter().enumerate() {
        shape[i] |= keys.contains(&finite_row_key(row));
    }
}

/// Return the physical centroid of prior inside evidence, or the stable domain midpoint without active evidence.
pub(super) fn inside_center(
    definition: Option<&RegionDefinition>,
    bounds: &DesignBox,
) -> RegionResult<Array1<f64>> {
    let active = definition
        .map(|value| value.active_design())
        .unwrap_or_else(|| Array2::zeros((0, bounds.dimension())));
    let center = if active.nrows() == 0 {
        Array1::from_elem(bounds.dimension(), 0.5)
    } else {
        bounds
            .unit_coordinates(active.view())?
            .mapv(|value| value / active.nrows() as f64)
            .sum_axis(Axis(0))
    };
    Ok(bounds
        .interpolate(center.insert_axis(Axis(0)).view())?
        .row(0)
        .to_owned())
}
