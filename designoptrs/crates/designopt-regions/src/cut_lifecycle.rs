//! Cut-region options and pure preparation. These operations never call a region provider.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{CornerCut, PlanarCut};
use crate::base::{
    linear_program_iteration_limit, projection_rounding_factor, sorted_unique_last_rows,
    unavailable, validate_points,
};
use crate::{CandidateRegion, GeometryStatus, RegionDefinition, RegionError, RegionResult};
use designopt_core::DesignBox;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;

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

    /// Parse a case-insensitive public option name. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "extremes" => Ok(Self::Extremes),
            "extremes-and-anchors" => Ok(Self::ExtremesAndAnchors),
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
    /// Search a witness among the evidence rows projected onto each plane, then remove without proof
    /// every cut without a witness that existed before the current update. It solves no linear
    /// program; its effect on run time was not measured. Tradeoff: a failed witness search does not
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

    /// Parse a case-insensitive public option name. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "witness" => Ok(Self::Witness),
            _ => Err(RegionError::InvalidInput(
                "redundancy_rule must be exact or witness".into(),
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

/// Planar lifecycle controls. Pruning never changes the fast classification loop.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarRegionOptions {
    /// Shape rows retained by component search. Default none. More rows can change later search quality and work.
    pub shape_definition: ShapeDefinition,
    /// Explicit positive estimate count. None uses the evidence-row factor.
    pub measure_samples: Option<usize>,
    /// Positive proposal rows per evidence row, without a hidden count clamp.
    pub measure_estimation_factor: usize,
    /// Stored nonnegative absolute projection tolerance. None uses local roundoff.
    pub tolerance: Option<f64>,
    /// Express centroid growth directions in domain coordinates when true.
    pub normalize_growth_direction: bool,
    /// Plane-normal or centroid anchor movement.
    pub growth_direction: PlanarGrowthDirection,
    /// Apply exact equal-normal pruning during growth.
    pub check_redundant_trimming_growth: bool,
    /// Apply pruning after updates with multiple cuts.
    pub check_redundant_trimming_update: bool,
    /// Remove duplicate grown evidence rows when true.
    pub check_duplicate_points_growth: bool,
    /// Remove duplicate updated evidence rows when true.
    pub check_duplicate_points_update: bool,
    /// Positive count of cut-adding updates between detailed proofs. Default five. Growth and refreshes do not count.
    pub check_redundancy_cadence: usize,
    /// Permit detailed linear-program proofs when an update adds cuts.
    pub perform_detailed_redundancy_check: bool,
    /// Nonnegative keep-side normalized proof margin. Default 1e-6.
    pub redundancy_margin: f64,
    /// Rule for the cuts without a witness in a detailed pass. Default `Exact`, which proves every
    /// removal. `Witness` is an opt-in rule without proofs that can remove cuts that still bound the region.
    pub redundancy_rule: PlanarRedundancyRule,
}

impl Default for PlanarRegionOptions {
    /// Return plane-direction growth, no shape rows, and a detailed proof every fifth cut-adding update.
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
        }
    }
}

impl PlanarRegionOptions {
    /// Check tolerance, positive cadence, and the nonnegative finite redundancy margin.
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

/// Corner lifecycle controls. Detailed proofs include strict boundary pieces.
#[derive(Debug, Clone, Serialize)]
pub struct CornerRegionOptions {
    /// Explicit positive estimate count. None uses the evidence-row factor.
    pub measure_samples: Option<usize>,
    /// Positive proposal rows per evidence row, without a hidden count clamp.
    pub measure_estimation_factor: usize,
    /// Nonnegative prior-inside-span fraction used to align neighboring opposite faces.
    pub detach_tolerance: f64,
    /// Shape rows retained by component search. Default coordinate extrema and cut anchors.
    pub shape_definition: ShapeDefinition,
    /// Normalize evidence directions by domain widths.
    pub normalize_growth_direction: bool,
    /// Anchor axis-weight rule. Default proportional.
    pub growth_direction: CornerGrowthDirection,
    /// Apply exact dominance during growth, without a partition proof.
    pub check_redundant_trimming_growth: bool,
    /// Apply exact dominance and cadence-controlled detailed proofs during updates.
    pub check_redundant_trimming_update: bool,
    /// Remove duplicate grown rows.
    pub check_duplicate_points_growth: bool,
    /// Remove duplicate updated rows.
    pub check_duplicate_points_update: bool,
    /// Positive cut-adding-update cadence. Default ten. Growth and evidence-only refreshes do not count.
    pub check_redundancy_cadence: usize,
    /// Positive maximum partition representatives in a detailed proof. Default 100000.
    pub redundancy_maximum_cells: usize,
    /// Maximum neighbors in a capped full-partition fallback. Default 24. Zero disables neighbor proofs.
    pub redundancy_neighbor_count: usize,
    /// Positive grid-point cap for one sampling-box face proof. Default 100000. A capped face stays conservative.
    pub sampling_box_maximum_points: usize,
    /// Permit detailed proofs at updates that add cuts.
    pub perform_detailed_redundancy_check: bool,
}

impl Default for CornerRegionOptions {
    /// Return proportional anchor motion and target pruning/evidence defaults.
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
    /// Validate finite detachment, positive cadence, and positive partition work limit.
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
fn parallel_dominance(cuts: &[PlanarCut], widths: &Array1<f64>) -> Vec<bool> {
    let normals: Vec<Option<Array1<f64>>> = cuts
        .iter()
        .map(|cut| {
            let coefficients = &cut.direction() * widths;
            unit_direction(coefficients.view())
                .ok()
                .filter(|unit| unit.iter().all(|value| value.is_finite()))
                .filter(|unit| unit.iter().any(|value| *value != 0.0))
        })
        .collect();
    let mut redundant = vec![false; cuts.len()];
    let mut grouped = vec![false; cuts.len()];
    for first in 0..cuts.len() {
        let Some(unit) = &normals[first] else {
            continue;
        };
        if grouped[first] {
            continue;
        }
        let group: Vec<usize> = (first..cuts.len())
            .filter(|&index| normals[index].as_ref() == Some(unit))
            .collect();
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
            grouped[index] = true;
            redundant[index] = resolved && index != keep;
        }
    }
    redundant
}

/// Remove cuts that are parallel to a stronger cut, and optionally prove further redundancy with linear programs.
///
/// With `detailed` true, each cut is tested in input order against the cuts that remain and the domain.
/// A cut is redundant when its minimum signed distance over that set is at least `redundancy_margin` domain widths.
/// Return retained cuts and aligned physical witness points. A failed solve keeps its cut.
/// A stored witness on the keep side of the margin proves that a cut is needed, so it replaces a repeated solve.
/// The finite nonnegative margin lies on the keep side, so near-parallel narrow strips are preserved.
/// Each minimum comes from `redundancy_minimum`, which solves the program on a growing subset of rows.
/// This is the rule `PlanarRedundancyRule::Exact`.
pub fn prune_planar_cuts(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
) -> RegionResult<PrunedPlanarCuts> {
    let (_, mut retained) =
        pruning_candidates(cuts, bounds, redundancy_margin, detailed, witnesses)?;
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
/// Inputs: the cuts, the domain, the margin, stored witnesses (empty or one per cut), finite evidence
/// rows of domain dimension, and one flag per cut that marks the cuts of the current update.
/// Output: retained cuts and aligned physical witnesses, as `prune_planar_cuts` returns them.
///
/// Behavior: the cuts are tested in input order against the cuts that remain and the domain. A cut
/// keeps a stored witness that is still valid. Otherwise each evidence row is projected orthogonally
/// onto the cut's plane in domain-unit coordinates and clamped to the unit box; the first projected
/// row that the other cuts accept and that lies within the margin of the plane becomes the witness.
/// A cut with a witness stays. A cut of the current update without a witness also stays. Every other
/// cut without a witness is removed, with no linear program. This is the rule
/// `PlanarRedundancyRule::Witness`.
///
/// Theory: a witness on the plane inside the other cuts proves that the cut bounds the region, so a
/// kept cut is always needed. A failed search proves nothing: the evidence rows can miss a facet that
/// still bounds the region. Removing such a cut enlarges the region. Removing cuts never invalidates
/// the witness of another cut, because the witness then faces fewer constraints.
pub fn prune_planar_cuts_by_witness(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    witnesses: &[Option<Array1<f64>>],
    evidence: ArrayView2<'_, f64>,
    is_new: &[bool],
) -> RegionResult<PrunedPlanarCuts> {
    if is_new.len() != cuts.len() {
        return Err(RegionError::InvalidInput(
            "witness pruning needs one current-update flag per cut".into(),
        ));
    }
    validate_points(evidence, bounds.dimension())?;
    let (original, mut retained) =
        pruning_candidates(cuts, bounds, redundancy_margin, true, witnesses)?;
    let unit_evidence = bounds.unit_coordinates(evidence)?;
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
        let found = unit_evidence.rows().into_iter().find_map(|row| {
            let projected =
                (&row + &(unit * (threshold - unit.dot(&row)))).mapv(|value| value.clamp(0.0, 1.0));
            witness_holds(
                &retained,
                index,
                &others,
                projected.view(),
                redundancy_margin,
            )
            .then_some(projected)
        });
        retained[index].3 = match found {
            Some(point) => Some(
                bounds
                    .interpolate(point.insert_axis(Axis(0)).view())?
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
/// Behavior: the method solves the program with a subset of the rows of `others`, which starts empty.
/// It stops when the minimum reaches `stop_at`, or when the minimizing point meets every other row
/// within the simplex feasibility tolerance (relative to the row threshold, at least 1). Otherwise it
/// adds the most violated rows, at most `max(2 * dimension, 8)`, and solves again. Each round adds at
/// least one row, so at most `others.len()` rounds run. This is constraint generation.
///
/// Theory: fewer rows give a larger feasible set, so each subset minimum is a lower bound of the full
/// minimum. A subset minimum at or above `stop_at` therefore proves redundancy at once. A minimizing
/// point that meets every row is feasible for the full program, so its value is the full minimum.
/// The decision of `prune_planar_cuts` compares only this minimum with `stop_at`, so in exact arithmetic
/// it equals the decision of one program with every row. Only the stored witness point can differ when
/// the program has several minimizing points. The subset programs have few rows, so each one costs far
/// less than the full program, whose dense simplex work grows with the cube of the row count. They also
/// fail less often. Where a full program fails numerically, its cut stays without proof; the subset
/// programs can then prove the removal, so later growth and trimming can differ in floating point.
fn redundancy_minimum(
    retained: &[PlanarCutCandidate],
    index: usize,
    others: &[usize],
    stop_at: f64,
) -> RegionResult<Option<(f64, Array1<f64>)>> {
    let dimension = retained[index].1.len();
    let tolerance = SimplexOptions::default().feasibility_tolerance;
    let batch = (2 * dimension).max(8);
    let mut active: Vec<usize> = Vec::new();
    let mut is_active = vec![false; retained.len()];
    loop {
        let matrix = Array2::from_shape_fn((active.len(), dimension), |(i, j)| {
            -retained[active[i]].1[j]
        });
        let rhs = Array1::from_iter(active.iter().map(|&other| -retained[other].2));
        let Some((value, point)) = solve_unit_lp(retained[index].1.clone(), matrix, rhs)? else {
            return Ok(None);
        };
        if value >= stop_at {
            return Ok(Some((value, point)));
        }
        let mut violated: Vec<(f64, usize)> = others
            .iter()
            .filter(|&&other| !is_active[other])
            .filter_map(|&other| {
                let (_, normal, threshold, _) = &retained[other];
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
fn pruning_candidates(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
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
    let redundant = parallel_dominance(cuts, &widths);
    let mut original = Vec::new();
    let mut retained: Vec<PlanarCutCandidate> = Vec::new();
    for (index, cut) in cuts.iter().enumerate() {
        if redundant[index] {
            continue;
        }
        let direction = cut.direction();
        let coefficients = &direction * &widths;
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

/// Remove cuts whose strict removed set is covered by the other retained cuts throughout the bounded domain.
/// Enumerate knots and interval interiors. A cap prevents the proof and keeps every cut.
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
    let point_at = |mut index: usize| {
        Array1::from_iter(axes.iter().map(|axis| {
            let value = axis[index % axis.len()];
            index /= axis.len();
            value
        }))
    };
    let removed = |cut: &CornerCut, point: &Array1<f64>| {
        (0..point.len()).all(|j| {
            if cut.direction()[j] {
                point[j] > cut.anchor()[j]
            } else {
                point[j] < cut.anchor()[j]
            }
        })
    };
    let mut removals = vec![0_usize; count];
    for (row, removal_count) in removals.iter_mut().enumerate() {
        let point = point_at(row);
        *removal_count = cuts.iter().filter(|cut| removed(cut, &point)).count();
    }
    let mut keep = vec![true; cuts.len()];
    for candidate in 0..cuts.len() {
        let necessary =
            (0..count).any(|row| removals[row] == 1 && removed(&cuts[candidate], &point_at(row)));
        if !necessary {
            keep[candidate] = false;
            for (row, removal_count) in removals.iter_mut().enumerate() {
                if *removal_count > 0 && removed(&cuts[candidate], &point_at(row)) {
                    *removal_count -= 1;
                }
            }
        }
    }
    Ok(cuts
        .iter()
        .zip(keep)
        .filter_map(|(cut, keep)| keep.then_some(cut.clone()))
        .collect())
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
pub(super) fn corner_sampling_box(
    envelope: &DesignBox,
    cuts: &[CornerCut],
    maximum_points: usize,
) -> DesignBox {
    if cuts.is_empty() {
        return envelope.clone();
    }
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
            ) else {
                return envelope.clone();
            };
            if is_lower {
                lower[coordinate] = face;
            } else {
                upper[coordinate] = face;
            }
        }
    }
    // Every selected face lies in the original ordered coordinate interval.
    DesignBox::new(lower, upper).unwrap_or_else(|_| envelope.clone())
}

/// Return the first nonempty or capped face; return None only after proving every candidate face empty.
/// The lower grid uses anchors of lower-directed active cuts. Moving down to a grid knot cannot enter a removed corner.
fn first_corner_member_slice(
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    coordinate: usize,
    candidates: &[f64],
    cuts: &[CornerCut],
    maximum_points: usize,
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
            return Some(face);
        };
        if count > maximum_points {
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
pub(super) fn evidence_rows(
    parts: &[ArrayView2<'_, f64>],
    anchors: &[Array1<f64>],
    dimension: usize,
    unique: bool,
) -> RegionResult<Array2<f64>> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for part in parts {
        validate_points(*part, dimension)?;
        rows.extend(part.rows().into_iter().map(|row| row.to_vec()));
    }
    rows.extend(anchors.iter().map(|anchor| anchor.to_vec()));
    let joined = Array2::from_shape_vec(
        (rows.len(), dimension),
        rows.into_iter().flatten().collect(),
    )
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
    /// Generate geometry from finite evidence and cuts. Without an explicit envelope, require retained in-domain evidence.
    /// Classify every evidence row exactly once. The inferred returned envelope contains those retained rows.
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
        let mut region = self.clone();
        region.sampling_cache.take();
        region.measure_cache.clear();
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
            return Ok((region, samples.to_owned()));
        }
        let earlier = extreme_evidence(self.definition.as_ref(), self.bounds.dimension(), false);
        let mut witnesses = if self.redundancy_witnesses.len() == self.cuts.len() {
            self.redundancy_witnesses.clone()
        } else {
            vec![None; self.cuts.len()]
        };
        witnesses.extend((0..new_cuts.len()).map(|_| None));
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
                        (region.cuts, witnesses) = match self.options.redundancy_rule {
                            PlanarRedundancyRule::Exact => prune_planar_cuts(
                                &region.cuts,
                                &self.bounds,
                                self.options.redundancy_margin,
                                true,
                                &witnesses,
                            )?,
                            PlanarRedundancyRule::Witness => {
                                let is_new: Vec<bool> = region
                                    .cuts
                                    .iter()
                                    .map(|cut| new_cuts.contains(cut))
                                    .collect();
                                let prior = self.definition.as_ref().map_or_else(
                                    || Array2::zeros((0, self.bounds.dimension())),
                                    |definition| definition.samples().clone(),
                                );
                                let anchors: Vec<_> =
                                    region.cuts.iter().map(|cut| cut.anchor().clone()).collect();
                                let evidence = evidence_rows(
                                    &[prior.view(), samples],
                                    &anchors,
                                    self.bounds.dimension(),
                                    false,
                                )?;
                                prune_planar_cuts_by_witness(
                                    &region.cuts,
                                    &self.bounds,
                                    self.options.redundancy_margin,
                                    &witnesses,
                                    evidence.view(),
                                    &is_new,
                                )?
                            }
                        };
                    }
                }
            }
        }
        region.redundancy_witnesses = witnesses;
        // An exact redundancy removal keeps the nominal region, so the stored optima stay valid.
        // With a positive tolerance the programs bound shifted cuts, and a removal can enlarge that shifted region.
        // The witness rule removes cuts without proof, so a removal can enlarge the nominal region.
        let can_enlarge = self.options.tolerance.is_some_and(|value| value > 0.0)
            || self.options.redundancy_rule == PlanarRedundancyRule::Witness;
        if can_enlarge && region.cuts.len() < self.cuts.len() + new_cuts.len() {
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
    /// Add cuts and evidence under the target pruning cadence. Relabel the prepared evidence exactly once.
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
                for (i, row) in definition.samples().rows().into_iter().enumerate() {
                    shape[i] |= self.cuts.iter().any(|cut| row == cut.anchor().view());
                }
            }
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        Ok(())
    }
    /// Tighten the envelope to the coordinate extremes of the cuts, leaving the hard membership envelope unchanged.
    ///
    /// Axis-aligned cuts move one box face each, without a program. Other cuts use one linear program per
    /// bound and positive-width coordinate, in envelope-normalized coordinates.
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
        let directions: Vec<Array1<f64>> = self.cuts.iter().map(|cut| cut.direction()).collect();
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
        let matrix =
            Array2::from_shape_fn((row_matrix.len(), active.len()), |(i, a)| -row_matrix[i][a]);
        let rhs = Array1::from_iter(row_offset.iter().map(|value| -value));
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
                let Some((minimum, point)) =
                    solve_unit_lp(objective.clone(), matrix.clone(), rhs.clone())?
                else {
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
                let Some((negative_maximum, point)) =
                    solve_unit_lp(objective, matrix.clone(), rhs.clone())?
                else {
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
    /// Generate finite cut geometry from evidence and an optional envelope, using one membership pass.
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
        let mut region = self.clone();
        region.measure_cache.clear();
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
    /// Add cuts under the configured cadence, then classify each final evidence row exactly once.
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
                for (i, row) in definition.samples().rows().into_iter().enumerate() {
                    shape[i] |= self.cuts.iter().any(|cut| row == cut.anchor().view());
                }
            }
            self.definition = Some(definition.with_shape_mask(shape)?);
        }
        Ok(())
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
