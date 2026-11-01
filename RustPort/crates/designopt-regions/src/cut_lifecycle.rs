//! Cut-region options and pure preparation. These operations never call a region provider.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{CornerCut, PlanarCut};
use crate::base::{unavailable, validate_points};
use crate::{GeometryStatus, RegionDefinition, RegionError, RegionResult};
use designopt_core::DesignBox;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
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

/// Plane-anchor direction used during growth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum PlanarGrowthDirection {
    /// Move along the outward normal in domain unit coordinates.
    #[default]
    PlaneDirection,
    /// Move away from the prior inside-evidence centroid.
    AwayFromCenter,
}

/// Corner-anchor axis weights used during growth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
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

/// Keep cuts with distinct exact unit normals, and prove additional redundancy with bounded linear programs.
/// Return retained cuts and aligned physical witness points. Failed solves retain their cut.
/// The finite nonnegative margin lies on the keep side, so near-parallel narrow strips are preserved.
pub fn prune_planar_cuts(
    cuts: &[PlanarCut],
    bounds: &DesignBox,
    redundancy_margin: f64,
    detailed: bool,
    witnesses: &[Option<Array1<f64>>],
) -> RegionResult<PrunedPlanarCuts> {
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
    let mut retained: Vec<PlanarCutCandidate> = Vec::new();
    for (index, cut) in cuts.iter().enumerate() {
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
        if !threshold.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar redundancy threshold is not finite",
            ));
        }
        let minimum: f64 = unit.iter().map(|value| value.min(0.0)).sum();
        let maximum: f64 = unit.iter().map(|value| value.max(0.0)).sum();
        if minimum >= threshold {
            continue;
        }
        if maximum < threshold {
            return Ok((vec![cut.clone()], vec![None]));
        }
        let witness = witnesses.get(index).cloned().flatten();
        if let Some(position) = retained.iter().position(|(_, other, _, _)| *other == unit) {
            if threshold > retained[position].2 {
                retained[position] = (cut.clone(), unit, threshold, witness);
            }
        } else {
            retained.push((cut.clone(), unit, threshold, witness));
        }
    }
    let mut keep = vec![true; retained.len()];
    if detailed && retained.len() > 1 {
        for index in 0..retained.len() {
            let others: Vec<usize> = (0..retained.len())
                .filter(|&other| other != index && keep[other])
                .collect();
            if others.is_empty() {
                continue;
            }
            let (_, unit, threshold, witness) = &retained[index];
            if let Some(point) = witness {
                let normalized = bounds
                    .unit_coordinates(point.clone().insert_axis(Axis(0)).view())?
                    .row(0)
                    .mapv(|value| value.clamp(0.0, 1.0));
                if others.iter().all(|&other| {
                    let row = &retained[other].1;
                    let rounding = 10.0
                        * f64::EPSILON
                        * (row
                            .iter()
                            .zip(&normalized)
                            .map(|(a, b)| (a * b).abs())
                            .sum::<f64>()
                            + retained[other].2.abs());
                    row.dot(&normalized) - retained[other].2 >= -rounding
                }) && unit.dot(&normalized) < *threshold + redundancy_margin
                {
                    continue;
                }
            }
            let matrix = Array2::from_shape_fn((others.len(), bounds.dimension()), |(i, j)| {
                -retained[others[i]].1[j]
            });
            let rhs = Array1::from_iter(others.iter().map(|&other| -retained[other].2));
            let solution = solve_unit_lp(unit.clone(), matrix, rhs)?;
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
    let mut output = Vec::new();
    let mut proofs = Vec::new();
    for ((cut, _, _, witness), retained) in retained.into_iter().zip(keep) {
        if retained {
            output.push(cut);
            proofs.push(witness);
        }
    }
    Ok((output, proofs))
}

/// Solve a finite linear objective over unit-box inequalities. A failed solve returns None, not a proof.
pub(super) fn solve_unit_lp(
    linear: Array1<f64>,
    matrix: Array2<f64>,
    rhs: Array1<f64>,
) -> RegionResult<Option<(f64, Array1<f64>)>> {
    let dimension = linear.len();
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
/// Fixed internal batches bound temporary storage without changing proof decisions.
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
    for start in (0..count).step_by(16_384) {
        for (row, removal_count) in removals
            .iter_mut()
            .enumerate()
            .take(count.min(start + 16_384))
            .skip(start)
        {
            let point = point_at(row);
            *removal_count = cuts.iter().filter(|cut| removed(cut, &point)).count();
        }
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
    if bounds.lengths().iter().any(|width| *width == 0.0) {
        return prune_corner_cuts_detailed(cuts, bounds, maximum_cells);
    }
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
            // A cut whose strict removed set has no domain interior is empty only on nonflat domains.
            if bounds.lengths().iter().all(|width| *width > 0.0) {
                keep[candidate] = false;
            }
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

/// Tighten a finite envelope by complete corner-slice proofs. Membership keeps the original envelope.
/// A capped face stays at its unproved coordinate. An empty region returns its original containing envelope.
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
    if unique {
        rows.sort_by(|a, b| {
            a.iter()
                .zip(b)
                .map(|(a, b)| a.total_cmp(b))
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows.dedup();
    }
    Array2::from_shape_vec(
        (rows.len(), dimension),
        rows.into_iter().flatten().collect(),
    )
    .map_err(|error| RegionError::InvalidInput(error.to_string()))
}

/// Keep the coordinate extrema of all prior rows and of prior inside rows, in original order.
pub(super) fn extreme_evidence(
    definition: Option<&RegionDefinition>,
    dimension: usize,
) -> Array2<f64> {
    match definition {
        Some(value) => {
            // Stored shape flags can also mark cut anchors. Recompute extrema so an
            // obsolete anchor does not survive merely because it was once a cut.
            let mut extrema = vec![false; value.samples().nrows()];
            for inside_only in [false, true] {
                for axis in 0..dimension {
                    let mut selected = (0..value.samples().nrows())
                        .filter(|&row| !inside_only || value.is_inside()[row]);
                    if let Some(first) = selected.next() {
                        let (mut low, mut high) = (first, first);
                        for row in selected {
                            if value.samples()[[row, axis]] < value.samples()[[low, axis]] {
                                low = row;
                            }
                            if value.samples()[[row, axis]] > value.samples()[[high, axis]] {
                                high = row;
                            }
                        }
                        extrema[low] = true;
                        extrema[high] = true;
                    }
                }
            }
            value.samples().select(
                Axis(0),
                &extrema
                    .iter()
                    .enumerate()
                    .filter_map(|(i, shape)| shape.then_some(i))
                    .collect::<Vec<_>>(),
            )
        }
        None => Array2::zeros((0, dimension)),
    }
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
    /// Prepare cuts and final evidence without classification. This is also the source of admission row counts.
    pub(crate) fn prepare_update(
        &self,
        samples: ArrayView2<'_, f64>,
        new_cuts: &[PlanarCut],
        trial: bool,
        _policy: &crate::GeometryWorkPolicy,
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
        let earlier = extreme_evidence(self.definition.as_ref(), self.bounds.dimension());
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
                        (region.cuts, witnesses) = prune_planar_cuts(
                            &region.cuts,
                            &self.bounds,
                            self.options.redundancy_margin,
                            true,
                            &witnesses,
                        )?;
                    }
                }
            }
        }
        region.redundancy_witnesses = witnesses;
        // Retaining every old cut proves this is a narrowing update. A removed old cut discards the certificate.
        if self.cuts.iter().any(|old| {
            !region.cuts.iter().any(|cut| {
                cut.anchor() == old.anchor()
                    && cut.inward_normal() == old.inward_normal()
                    && cut.normalization() == old.normalization()
            })
        }) {
            region.sampling_optima.replace(None);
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
        policy: &crate::GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        let (region, evidence) = self.prepare_update(samples, cuts, trial, policy)?;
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
    /// Tighten proposals with bounded linear programs while leaving the hard membership envelope unchanged.
    pub(super) fn tightened_box(&self) -> RegionResult<DesignBox> {
        let previous = self.sampling_optima.replace(None);
        if self.cuts.is_empty() {
            return Ok(self.envelope.clone());
        }
        let widths = self.envelope.lengths();
        let matrix = Array2::from_shape_fn((self.cuts.len(), self.bounds.dimension()), |(i, j)| {
            -self.cuts[i].direction()[j] * widths[j]
        });
        let rhs = Array1::from_iter(self.cuts.iter().map(|cut| {
            cut.direction()
                .iter()
                .enumerate()
                .map(|(j, w)| (self.envelope.lower()[j] - cut.anchor()[j]) * w)
                .sum::<f64>()
                + self.options.tolerance.unwrap_or(0.0)
        }));
        if matrix
            .iter()
            .chain(rhs.iter())
            .any(|value| !value.is_finite())
        {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar proposal coefficients are not finite",
            ));
        }
        let mut low = Array1::zeros(self.bounds.dimension());
        let mut high = Array1::ones(self.bounds.dimension());
        let dimension = self.bounds.dimension();
        let mut optima = Array2::zeros((2 * dimension, dimension));
        let mut reused = vec![false; 2 * dimension];
        if let Some(previous) = &previous
            && previous.points.dim() == optima.dim()
            && widths.iter().all(|width| *width > 0.0)
        {
            for (i, point) in previous.points.rows().into_iter().enumerate() {
                // Reuse only a finite physical optimum that still satisfies every retained half-space.
                // A failed direct arithmetic check triggers the ordinary normalized program path.
                reused[i] = (0..dimension).all(|j| {
                    point[j] >= self.envelope.lower()[j] && point[j] <= self.envelope.upper()[j]
                }) && self.cuts.iter().all(|cut| {
                    cut.deficit(point, Some(self.options.tolerance.unwrap_or(0.0)))
                        .is_ok_and(|value| value <= 0.0)
                });
                if reused[i] {
                    optima.row_mut(i).assign(&point);
                }
            }
        }
        for axis in 0..self.bounds.dimension() {
            let mut objective = Array1::zeros(self.bounds.dimension());
            objective[axis] = 1.0;
            if !reused[axis] {
                let Some((minimum, point)) =
                    solve_unit_lp(objective.clone(), matrix.clone(), rhs.clone())?
                else {
                    return Ok(self.envelope.clone());
                };
                low[axis] = (minimum - 10.0 * f64::EPSILON).clamp(0.0, 1.0);
                let physical = self
                    .envelope
                    .interpolate(point.insert_axis(Axis(0)).view())?;
                optima.row_mut(axis).assign(&physical.row(0));
            }
            objective[axis] = -1.0;
            if !reused[dimension + axis] {
                let Some((negative_maximum, point)) =
                    solve_unit_lp(objective, matrix.clone(), rhs.clone())?
                else {
                    return Ok(self.envelope.clone());
                };
                high[axis] = (-negative_maximum + 10.0 * f64::EPSILON).clamp(0.0, 1.0);
                let physical = self
                    .envelope
                    .interpolate(point.insert_axis(Axis(0)).view())?;
                optima.row_mut(dimension + axis).assign(&physical.row(0));
            }
            if low[axis] > high[axis] {
                return Ok(self.envelope.clone());
            }
        }
        let points = evidence_rows(&[], &[low, high], self.bounds.dimension(), false)?;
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
        let bounds = DesignBox::new(physical.row(0).to_owned(), physical.row(1).to_owned())?;
        if widths.iter().all(|width| *width > 0.0) {
            self.sampling_optima
                .replace(Some(super::PlanarSamplingOptima {
                    bounds: bounds.clone(),
                    points: optima,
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
        _policy: &crate::GeometryWorkPolicy,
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
            return Ok((region, samples.to_owned()));
        }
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
        let earlier = extreme_evidence(self.definition.as_ref(), self.bounds.dimension());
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
        policy: &crate::GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        let (region, evidence) = self.prepare_update(samples, cuts, trial, policy)?;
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
