//! Constructed families and helpers of the product-family lessons (`product_family_*` binaries).
//!
//! Behavior: the lessons build small families whose results a reader can check by hand. This module holds the
//! parts that the lessons or their tests share:
//!
//! - the site families of the clique-policy comparison, with its loop, record type, and evidence file;
//! - the circular component solution spaces and the sharing cost of the component-sharing lesson;
//! - the intervals, boxes, box cost, and analytic minimum of the shared-interval and box-family lessons;
//! - the interval regions and the midpoint rule (`MidpointOptimizer`) of the commonality-frontier lesson;
//! - the DesignOptPy names of the printed family statuses, and small text and figure helpers.
//!
//! Each lesson keeps its defining algorithm calls (grouping, validation, optimization) in its own binary, except for
//! the clique-policy loop and the interval frontier, which the tests also call.
//!
//! Theory: a product family covers its products (variants) with groups that share one component design. A group is
//! valid only with a verified common design, a witness. Constructed data with a finite witness pool, exact box
//! intersections, or analytic costs gives an exact reference for every count and cost. The lessons compare the
//! library results with these references, so a reader sees what each method proves and what it only estimates.
//!
//! Printed product numbers are one-based ("product 1"). Arrays, pattern masks, and assignment group labels stay
//! zero-based, as the library returns them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::LinePattern;
use designopt_plotting::style::MarkerShape;
use designopt_regions::{
    AnalyticalScoreProvider, CandidateRegion, DynamicRegion, RegionDescriptor, RegionError,
    RegionResult, analytical_region,
};
use designopt_sso::family::{
    AssignmentScheme, BinaryVectorIter, CheckSource, CliqueSelectionMethod, CommonDesignExecution,
    CommonDesignOptions, CommonalityValidationResult, ContinuousOptimizerOutput,
    ContinuousOptimizerRequest, FamilyContinuousOptimizer, FamilyStopReason, FamilyTrial,
    GroupingExecution, GroupingOptions, GroupingResult, RejectionReason, SubproblemStopReason,
    clique_compatible_groups, validate_component_commonality,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a region construction error as an input error, because the inputs of this module define the regions.
fn region_error(error: RegionError) -> DesignOptError {
    DesignOptError::InvalidInput(error.to_string())
}

// Clique-policy comparison of the lesson product_family_clique_policies.

/// Policy names in the comparison order. `Auto` selects one of the other three by the number of products.
pub const CLIQUE_POLICY_METHODS: [CliqueSelectionMethod; 4] = [
    CliqueSelectionMethod::Auto,
    CliqueSelectionMethod::RepeatSearch,
    CliqueSelectionMethod::DepthLevel,
    CliqueSelectionMethod::PureBacktracking,
];

/// Header of `clique-policy-evidence.csv`: the fields of [`CliquePolicyRecord`] in field order.
/// DesignOptPy writes the same header.
pub const CLIQUE_POLICY_CSV_HEADER: &str = "case,variants,requested_method,selected_method,groups,exact_minimum_groups,feasible,subset_results,common_design_searches,cache_hits,search_misses,complete,assigned_products,elapsed_seconds";

/// Message of the input rule of [`site_regions`] and [`exact_minimum_groups`], shared with DesignOptPy.
const SITE_MESSAGE: &str = "every product must accept at least one site";

/// One constructed family of the clique-policy comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliquePolicyCase {
    /// Family name, for example `"separated-medium"`.
    pub name: &'static str,
    /// One row per product and one column per site: `allowed[v][j]` is true when product `v` accepts site `j`.
    pub allowed: Vec<Vec<bool>>,
}

/// Return the five families of the comparison, in the comparison order. DesignOptPy uses the same names and rows.
///
/// - `"shared-small"`: 4 products share one site.
/// - `"separated-medium"`: 9 products; product `v` accepts site `v mod 3` only.
/// - `"overlap-medium"`: 9 products, each accepts two or three of 4 sites (bit masks `3, 5, 6, 9, 10, 12, 7, 11, 13`;
///   bit `j`, of value `2^j`, selects site `j`).
/// - `"pairwise-without-joint"`: 6 products; every pair of the first three shares a site, but no site is shared by
///   all three. The last three repeat the first three.
/// - `"shared-large"`: 31 products share one site.
pub fn clique_policy_cases() -> Vec<CliquePolicyCase> {
    let masks = |values: &[u32], sites: u32| -> Vec<Vec<bool>> {
        values
            .iter()
            .map(|mask| (0..sites).map(|site| (mask >> site) & 1 == 1).collect())
            .collect()
    };
    let pairwise = [
        [true, true, false],
        [true, false, true],
        [false, true, true],
    ];
    vec![
        CliquePolicyCase {
            name: "shared-small",
            allowed: vec![vec![true]; 4],
        },
        CliquePolicyCase {
            name: "separated-medium",
            allowed: (0..9)
                .map(|variant| (0..3).map(|site| variant % 3 == site).collect())
                .collect(),
        },
        CliquePolicyCase {
            name: "overlap-medium",
            allowed: masks(&[3, 5, 6, 9, 10, 12, 7, 11, 13], 4),
        },
        CliquePolicyCase {
            name: "pairwise-without-joint",
            allowed: pairwise
                .iter()
                .chain(&pairwise)
                .map(|row| row.to_vec())
                .collect(),
        },
        CliquePolicyCase {
            name: "shared-large",
            allowed: vec![vec![true]; 31],
        },
    ]
}

/// Return the number of sites after the input rule of the site families.
///
/// Rule: `allowed` has at least one row and one column, all rows have one length (a matrix), and every row selects
/// at least one site. Errors (`InvalidInput`): `"every product must accept at least one site"` for every broken
/// rule, the message of DesignOptPy, so both helpers and both implementations report one text.
fn checked_sites(allowed: &[Vec<bool>]) -> Result<usize> {
    let sites = allowed.first().map_or(0, Vec::len);
    if sites == 0
        || allowed
            .iter()
            .any(|row| row.len() != sites || !row.contains(&true))
    {
        return Err(DesignOptError::InvalidInput(SITE_MESSAGE.into()));
    }
    Ok(sites)
}

/// Return the site coordinates of a family with `count` sites: `0.1 + j * (0.9 - 0.1) / (count - 1)`, with the last
/// site at exactly 0.9, and one site at 0.1. This is the arithmetic of `numpy.linspace(0.1, 0.9, count)`, so the
/// sites equal the DesignOptPy sites bit for bit. Input: any count; zero gives no site.
pub fn site_coordinates(count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![0.1; count];
    }
    let step = (0.9 - 0.1) / (count - 1) as f64;
    let mut sites: Vec<f64> = (0..count).map(|j| j as f64 * step + 0.1).collect();
    sites[count - 1] = 0.9;
    sites
}

/// Score of a site region: the distance of a design to its nearest accepted site, less `1e-8`.
#[derive(Debug, Clone)]
struct SiteScore {
    /// Accepted site coordinates of one product, at least one.
    centers: Vec<f64>,
}

impl AnalyticalScoreProvider for SiteScore {
    /// Copy the owned site coordinates into independent callback state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return one score per finite one-column row. A score at or below zero is inside, so a design is inside
    /// exactly within `1e-8` of an accepted site.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_shape_fn(samples.nrows(), |row| {
            self.centers
                .iter()
                .map(|center| (samples[[row, 0]] - center).abs())
                .fold(f64::INFINITY, f64::min)
                - 1e-8
        }))
    }
}

/// Return one site region per product of a family.
///
/// With `m` sites at [`site_coordinates`]`(m)`, product `v` gets declared and sampling bounds `[0, 1]`, the score
/// "distance to the nearest accepted site less `1e-8`", and all `m` sites as retained samples. The retained labels
/// come from the region's own classification (`DynamicRegion::with_evidence`). Two different sites lie at least
/// `0.8 / (m - 1)` apart, so site `j` is inside region `v` exactly when `allowed[v][j]`, as the explicit labels of
/// DesignOptPy say.
///
/// Input: `allowed`, one row per product and one column per site, at least one row and one column, rows of one
/// length, and at least one true entry per row. Output: one region per row, in row order.
/// Errors (`InvalidInput`): `"every product must accept at least one site"` for every broken rule, checked before
/// any region exists.
pub fn site_regions(allowed: &[Vec<bool>]) -> Result<Vec<DynamicRegion>> {
    let sites = site_coordinates(checked_sites(allowed)?);
    let samples = Array2::from_shape_vec((sites.len(), 1), sites.clone())
        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    allowed
        .iter()
        .map(|row| {
            let centers = row
                .iter()
                .zip(&sites)
                .filter_map(|(&accepted, &site)| accepted.then_some(site))
                .collect();
            analytical_region(
                RegionDescriptor::new("product-family-sites", 1, Default::default())
                    .map_err(region_error)?,
                DesignBox::new(array![0.0], array![1.0])?,
                None,
                true,
                Some(Box::new(SiteScore { centers })),
            )
            .and_then(|region| region.with_evidence(samples.view()))
            .map_err(region_error)
        })
        .collect()
}

/// Return the smallest number of sites whose selected rows cover every product.
///
/// The function tests the site subsets by increasing size and returns the size of the first subset `S` with
/// `allowed[v][j]` for some `j` in `S`, for every product `v`. It enumerates the subsets of one size with
/// [`BinaryVectorIter`], so no machine-word limit applies; the work grows as `2^m` for `m` sites (the lesson
/// families have at most 4).
///
/// Theory: this is the minimum set cover of the products by sites. The witnesses of a site family are sites, so
/// every group shares one site, and the products of one site form a valid group. The set-cover minimum is
/// therefore the exact minimum group count of these families.
///
/// Input: `allowed` with the rule of [`site_regions`]. Output: the exact minimum group count, in `[1, m]`.
/// Errors (`InvalidInput`): `"every product must accept at least one site"` for every broken rule.
pub fn exact_minimum_groups(allowed: &[Vec<bool>]) -> Result<usize> {
    let sites = checked_sites(allowed)?;
    for size in 1..=sites {
        for chosen in BinaryVectorIter::new(sites, size) {
            if allowed.iter().all(|row| {
                row.iter()
                    .zip(&chosen)
                    .any(|(&accepted, &used)| accepted && used)
            }) {
                return Ok(size);
            }
        }
    }
    // Not reached: every row selects a site, so the subset of all sites covers every product.
    Ok(sites)
}

/// Result of one clique policy on one constructed family: one row of `clique-policy-evidence.csv`.
///
/// DesignOptPy `CliquePolicyRecord` has the same fields in the same order.
#[derive(Debug, Clone, PartialEq)]
pub struct CliquePolicyRecord {
    /// Family name.
    pub case: String,
    /// Number of products.
    pub variants: usize,
    /// Requested policy.
    pub requested_method: CliqueSelectionMethod,
    /// Policy that ran: `Auto` selects repeat search through 8 products, depth level through 30, and pure
    /// backtracking above.
    pub selected_method: CliqueSelectionMethod,
    /// Number of verified groups (`number_component_variants`).
    pub groups: usize,
    /// Smallest possible group count of the family ([`exact_minimum_groups`]).
    pub exact_minimum_groups: usize,
    /// Whether every assigned product contains the witness of its group. True when no product is assigned.
    pub feasible: bool,
    /// Conclusive subset answers stored in the call (`cache_entries`).
    pub subset_results: usize,
    /// Actual common-design searches of the call.
    pub common_design_searches: usize,
    /// Answers reused within the call.
    pub cache_hits: usize,
    /// Actual searches that ended with neither a witness nor a proof of infeasibility.
    pub search_misses: usize,
    /// Whether every product has a verified group.
    pub complete: bool,
    /// Number of products with a verified group.
    pub assigned_products: usize,
    /// Wall-clock seconds of the grouping call, nonnegative.
    pub elapsed_seconds: f64,
}

/// Run one grouping call of the comparison: the clique search with `method` on `regions`, with retained samples
/// only.
///
/// The common-design search checks only the retained samples (`check_score_optimization = false`) and stops at the
/// first verified retained witness (`stop_when_existing_feasible = true`); every other option keeps its default.
/// The search therefore draws no random number; the fixed generator only satisfies the signature.
/// `evaluation_budget` limits the new common-design searches of the call (`None`: no limit). A budget stop happens
/// only before a new search, and a partial result makes no claim about its unassigned products.
///
/// Output: the grouping result. Errors: the input errors of `clique_compatible_groups`.
pub fn clique_policy_grouping(
    regions: &[&dyn CandidateRegion],
    method: CliqueSelectionMethod,
    evaluation_budget: Option<usize>,
) -> Result<GroupingResult> {
    let common = CommonDesignOptions {
        check_score_optimization: false,
        stop_when_existing_feasible: true,
        ..Default::default()
    };
    clique_compatible_groups(
        regions,
        method,
        &common,
        &GroupingOptions {
            evaluation_budget,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut GroupingExecution::default(),
        None,
    )
}

/// Run each clique policy on each site family and return one checked record per run.
///
/// For each case and each method, in the given orders, the function builds the site regions ([`site_regions`]),
/// runs [`clique_policy_grouping`], measures its wall-clock time with `std::time::Instant`, and checks the result:
/// each assigned product must contain the witness of its group, and the result must report the requested method.
///
/// Inputs: the families (rule of [`site_regions`]), the methods, and the evaluation budget of each grouping call
/// (`None`: no limit). Output: `cases.len() * methods.len()` records, case-major.
///
/// Errors: `InvalidInput` for a family that breaks the input rule; `Evaluation` when a region classification fails;
/// `Numerical` with `"every assigned group must keep a verified common design"`,
/// `"the requested clique method must be reported unchanged"`, or
/// `"a grouping of a nonempty family must report its method"` when a reference check fails. A correct library never
/// fails these checks.
///
/// Theory: a pair of products without a common site is a search miss, not a certified infeasibility: their common
/// bounds are `[0, 1]`, and the linear-program test does not apply to analytical regions.
pub fn compare_clique_policies(
    cases: &[CliquePolicyCase],
    methods: &[CliqueSelectionMethod],
    evaluation_budget: Option<usize>,
) -> Result<Vec<CliquePolicyRecord>> {
    let mut records = Vec::with_capacity(cases.len() * methods.len());
    for case in cases {
        let regions = site_regions(&case.allowed)?;
        let minimum = exact_minimum_groups(&case.allowed)?;
        let refs: Vec<&dyn CandidateRegion> = regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect();
        for &method in methods {
            let started = Instant::now();
            let result = clique_policy_grouping(&refs, method, evaluation_budget)?;
            let elapsed_seconds = started.elapsed().as_secs_f64();
            let mut feasible = true;
            for (entry, &variant) in result.variant_indices.iter().enumerate() {
                let design = &result.designs[result.assignment.groups()[entry]];
                let classification = regions[variant]
                    .classify(design.view().insert_axis(Axis(0)))
                    .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
                feasible &= classification.is_inside[0];
            }
            if !feasible {
                return Err(DesignOptError::Numerical(
                    "every assigned group must keep a verified common design".into(),
                ));
            }
            let diagnostics = &result.diagnostics;
            if diagnostics.requested_method != Some(method) {
                return Err(DesignOptError::Numerical(
                    "the requested clique method must be reported unchanged".into(),
                ));
            }
            let (Some(selected_method), Some(groups)) = (
                diagnostics.selected_method,
                diagnostics.number_component_variants,
            ) else {
                return Err(DesignOptError::Numerical(
                    "a grouping of a nonempty family must report its method".into(),
                ));
            };
            records.push(CliquePolicyRecord {
                case: case.name.to_owned(),
                variants: regions.len(),
                requested_method: method,
                selected_method,
                groups,
                exact_minimum_groups: minimum,
                feasible,
                subset_results: diagnostics.cache_entries,
                common_design_searches: diagnostics.common_design_searches,
                cache_hits: diagnostics.cache_hits,
                search_misses: diagnostics.search_misses,
                complete: result.complete(),
                assigned_products: result.variant_indices.len(),
                elapsed_seconds,
            });
        }
    }
    Ok(records)
}

/// Return the text of the shared clique-policy evidence file `clique-policy-evidence.csv`.
///
/// The text has the header [`CLIQUE_POLICY_CSV_HEADER`] and one row per record, in record order. Integers are
/// decimal, Booleans `true` or `false`, method names those of `CliqueSelectionMethod::as_str`, `elapsed_seconds` has
/// exactly six decimals, and names are unquoted (they contain no comma). Every line ends with `\n`. DesignOptPy
/// `write_clique_policy_csv` writes the same text, so a file of either implementation reads the same way. The
/// caller writes the string as UTF-8 without a byte-order mark.
///
/// Input: the records; an empty slice gives the header line only. Output: the file text.
pub fn clique_policy_csv(records: &[CliquePolicyRecord]) -> String {
    let mut text = format!("{CLIQUE_POLICY_CSV_HEADER}\n");
    for record in records {
        text.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6}\n",
            record.case,
            record.variants,
            record.requested_method.as_str(),
            record.selected_method.as_str(),
            record.groups,
            record.exact_minimum_groups,
            record.feasible,
            record.subset_results,
            record.common_design_searches,
            record.cache_hits,
            record.search_misses,
            record.complete,
            record.assigned_products,
            record.elapsed_seconds,
        ));
    }
    text
}

// Printed result names and text helpers of the lessons.

/// Return the DesignOptPy name of a family stop reason: `"completed"`, `"evaluation-budget"`, or `"cancelled"`.
/// They equal the serialized names, so printed results keep the one spelling of both implementations.
pub fn stop_reason_name(reason: FamilyStopReason) -> &'static str {
    match reason {
        FamilyStopReason::Completed => "completed",
        FamilyStopReason::EvaluationBudget => "evaluation-budget",
        FamilyStopReason::Cancelled => "cancelled",
    }
}

/// Return the DesignOptPy name of the checked source of a subproblem: `"candidate"`, `"incumbent"`, or `"none"`.
pub fn check_source_name(source: CheckSource) -> &'static str {
    match source {
        CheckSource::Candidate => "candidate",
        CheckSource::Incumbent => "incumbent",
        CheckSource::None => "none",
    }
}

/// Return the DesignOptPy name of a verification rejection, such as `"membership"` or `"invalid-cost"`.
pub fn rejection_reason_name(reason: RejectionReason) -> &'static str {
    match reason {
        RejectionReason::InvalidDesign => "invalid-design",
        RejectionReason::Bounds => "bounds",
        RejectionReason::NonfiniteLinearResidual => "nonfinite-linear-residual",
        RejectionReason::LinearInequality => "linear-inequality",
        RejectionReason::LinearEquality => "linear-equality",
        RejectionReason::Membership => "membership",
        RejectionReason::InvalidNonlinearResidual => "invalid-nonlinear-residual",
        RejectionReason::NonlinearInequality => "nonlinear-inequality",
        RejectionReason::NonlinearEquality => "nonlinear-equality",
        RejectionReason::InvalidCost => "invalid-cost",
    }
}

/// Return the DesignOptPy name of why a family subproblem has no complete pair of checks, such as
/// `"search-miss-group"` or `"evaluation-budget"`.
pub fn subproblem_stop_reason_name(reason: SubproblemStopReason) -> &'static str {
    match reason {
        SubproblemStopReason::Cancelled => "cancelled",
        SubproblemStopReason::EvaluationBudget => "evaluation-budget",
        SubproblemStopReason::CertifiedInfeasibleGroup => "certified-infeasible-group",
        SubproblemStopReason::SearchMissGroup => "search-miss-group",
    }
}

/// Return assignment group labels as a tuple text, as DesignOptPy prints them: `"(0, 1, 0)"`, and `"(0,)"` for one
/// product.
pub fn group_labels(groups: &[usize]) -> String {
    match groups {
        [single] => format!("({single},)"),
        _ => format!(
            "({})",
            groups
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Return a pattern row as a text mask, such as `"101"` for products 1 and 3.
pub fn pattern_mask(pattern: &[bool]) -> String {
    pattern
        .iter()
        .map(|&selected| if selected { '1' } else { '0' })
        .collect()
}

/// Return a nonnegative finite value with four significant digits, trailing zeros kept, such as `"2.110"`.
///
/// This is the `{value:#.4g}` text of the DesignOptPy legends for values in `[1e-4, 1e4)`; other values use the
/// shortest round-trip text. Rounding that reaches the next power of ten (9.9996) keeps four significant digits
/// (`"10.00"`).
pub fn four_significant_digits(value: f64) -> String {
    if !value.is_finite() || !(1e-4..1e4).contains(&value.abs()) {
        return value.to_string();
    }
    let exponent = value.abs().log10().floor() as i32;
    let mut decimals = (3 - exponent).max(0);
    let mut text = format!("{value:.*}", decimals as usize);
    if text
        .parse::<f64>()
        .is_ok_and(|rounded| rounded.abs() >= 10f64.powi(exponent + 1) && decimals > 0)
    {
        decimals -= 1;
        text = format!("{value:.*}", decimals as usize);
    }
    text
}

/// Return a lesson count read from the command line, or an input error with `message`.
///
/// Inputs: the text of the value, the accepted range, and the domain message of the lesson input (the DesignOptPy
/// message, such as `"number_variants must be an integer from 1 through 5"`). A value that is not a nonnegative
/// integer, or that lies outside `accepted`, gives `InvalidInput(message)`, so the domain message is the only message.
pub fn checked_count(
    value: &str,
    accepted: std::ops::RangeInclusive<usize>,
    message: &str,
) -> Result<usize> {
    value
        .parse::<usize>()
        .ok()
        .filter(|count| accepted.contains(count))
        .ok_or_else(|| DesignOptError::InvalidInput(message.into()))
}

/// Return `value` in exponent notation with `decimals` mantissa decimals, an exponent sign, and at least two exponent
/// digits, such as `"3.1e-13"` or `"0.00e+00"`: the `{value:.Ne}` text of DesignOptPy. Rust writes `3.1e-13` as
/// `3.1e-13` but `1.0e0` without a sign and padding, so this helper keeps the printed numbers of both
/// implementations alike. Nonfinite values give the Rust text (`NaN`, `inf`).
pub fn scientific(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$e}");
    let Some((mantissa, exponent)) = text.split_once('e') else {
        return text;
    };
    let (sign, digits) = exponent
        .strip_prefix('-')
        .map_or(("+", exponent), |digits| ("-", digits));
    format!("{mantissa}e{sign}{digits:0>2}")
}

// Figure helpers of the geometry lessons.

/// Marker shapes of the marker layers, in turn: circle, square, diamond, triangle-up (Matplotlib `o`, `s`, `D`,
/// `^`), so marker layer `k` gets shape `k mod 4` in both implementations.
pub const MARKER_SHAPES: [MarkerShape; 4] = [
    MarkerShape::Circle,
    MarkerShape::Square,
    MarkerShape::Diamond,
    MarkerShape::TriangleUp,
];

/// Return the line pattern of item `index`: solid for items 0 to 3 and dashed from item 4 on. Item colors repeat
/// after four items, so the dash is the second cue of a fifth or later item.
pub fn item_pattern(index: usize) -> LinePattern {
    if index < 4 {
        LinePattern::Solid
    } else {
        LinePattern::Dashed
    }
}

/// Return the figure height that leaves the default data area for `labeled` legend entries.
///
/// Inputs: `base`, the figure height of the default run in pixels (the height of its figure shape, such as 480 for
/// a square figure); `labeled`, the labeled legend entries of this run; `default_labeled`, the entry count of the
/// default run. Output: `base` for at most `default_labeled` entries, and 21 more pixels for every two entries
/// above it. The legend sits above the axes, its rows are 1.5 times the 14-pixel legend font high (21 pixels), and
/// two entries of these lessons fit in one row. A legend that leaves less than 60 pixels of data height is a layout
/// error, so without this growth a valid large input could not draw its figure. The lessons draw at most 64
/// labeled entries, the limit of `overlay_svg`; the arithmetic saturates.
pub fn legend_height(base: u32, labeled: usize, default_labeled: usize) -> u32 {
    let extra_rows = labeled.saturating_sub(default_labeled).div_ceil(2);
    base.saturating_add(21u32.saturating_mul(u32::try_from(extra_rows).unwrap_or(u32::MAX)))
}

/// Return the four corners of the axis-aligned rectangle from `lower` to `upper` (two coordinates), in boundary
/// order.
pub fn rectangle(lower: [f64; 2], upper: [f64; 2]) -> Vec<[f64; 2]> {
    vec![
        [lower[0], lower[1]],
        [upper[0], lower[1]],
        [upper[0], upper[1]],
        [lower[0], upper[1]],
    ]
}

// Circular component solution spaces of the lesson product_family_component_sharing.

/// Circle centers `c_i` of the five products, one row per product. DesignOptPy `CIRCLE_CENTERS`.
pub const CIRCLE_CENTERS: [[f64; 2]; 5] =
    [[0.3, 0.3], [0.7, 0.7], [0.4, 0.6], [0.6, 0.8], [0.5, 0.5]];
/// Circle radii `r_i` of the five products. DesignOptPy `CIRCLE_RADII`.
pub const CIRCLE_RADII: [f64; 5] = [0.1, 0.2, 0.3, 0.4, 0.1];

/// Score of a circular component solution space: `||x - c||^2 - r^2`, inside at or below zero.
#[derive(Debug, Clone)]
struct CircleScore {
    /// Circle center `c`.
    center: [f64; 2],
    /// Positive circle radius `r`.
    radius: f64,
}

impl AnalyticalScoreProvider for CircleScore {
    /// Copy the owned center and radius into independent callback state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return the circle score of each finite two-column row.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_shape_fn(samples.nrows(), |row| {
            let dx = samples[[row, 0]] - self.center[0];
            let dy = samples[[row, 1]] - self.center[1];
            (dx * dx + dy * dy) - self.radius * self.radius
        }))
    }
}

/// Return the circular component solution spaces of the first `number_variants` products.
///
/// Product `i` gets declared bounds `[0, 1]^2`, the score `||x - c_i||^2 - r_i^2` of [`CIRCLE_CENTERS`] and
/// [`CIRCLE_RADII`], and sampling bounds `[c_i - r_i, c_i + r_i]`, clipped to the declared bounds. The sampling box
/// also limits membership (it is the membership box of the region). The circle lies inside it, so the box changes no
/// membership decision, but it makes the box intersection of the common bounds a valid proof: two circles whose
/// boxes do not meet cannot share a design. The bounds are computed as `c - r` and `c + r` in floating point
/// (`0.3 - 0.1 = 0.19999999999999998`), as in DesignOptPy.
///
/// Input: `number_variants`, an integer from 1 through 5. Output: one region per product, in product order.
/// Errors (`InvalidInput`): `"number_variants must be an integer from 1 through 5"`.
pub fn circle_regions(number_variants: usize) -> Result<Vec<DynamicRegion>> {
    if !(1..=CIRCLE_RADII.len()).contains(&number_variants) {
        return Err(DesignOptError::InvalidInput(
            "number_variants must be an integer from 1 through 5".into(),
        ));
    }
    (0..number_variants)
        .map(|index| {
            let [x, y] = CIRCLE_CENTERS[index];
            let radius = CIRCLE_RADII[index];
            analytical_region(
                RegionDescriptor::new("product-family-circle", 1, Default::default())
                    .map_err(region_error)?,
                DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
                Some(DesignBox::new(
                    array![x - radius, y - radius],
                    array![x + radius, y + radius],
                )?),
                true,
                Some(Box::new(CircleScore {
                    center: [x, y],
                    radius,
                })),
            )
            .map_err(region_error)
        })
        .collect()
}

/// Return the illustrative family cost `k / 5 + (1 / sqrt(2)) * sum_g n_g * ||x_g||` of the component-sharing lesson.
///
/// The design holds one block of two coordinates per group, in group-label order. `k` is the number of groups and
/// `n_g` the number of products in group `g`. The group-count term penalizes distinct component variants; the
/// weighted norm term counts each product that uses a design. On `[0, 1]^2` the largest norm is `sqrt(2)`, so the
/// weights make both terms of the same order. It shows a tradeoff; it is not a calibrated manufacturing cost.
///
/// Inputs: a finite packed design of `2 k` entries and the canonical assignment of the products to `k` groups.
/// Output: the nonnegative cost. Errors (`InvalidInput`): `"design must hold two coordinates per group"`.
pub fn sharing_cost(design: ArrayView1<'_, f64>, assignment: &AssignmentScheme) -> Result<f64> {
    let groups = assignment.number_of_groups();
    if design.len() != 2 * groups {
        return Err(DesignOptError::InvalidInput(
            "design must hold two coordinates per group".into(),
        ));
    }
    Ok(groups as f64 / 5.0 + weighted_norms(design, assignment, 2) / 2f64.sqrt())
}

/// Return `sum_g n_g * ||x_g||` of a packed design with blocks of `width` coordinates, one block per group in label
/// order, with `n_g` the product count of group `g`. The caller checks the design width.
fn weighted_norms(design: ArrayView1<'_, f64>, assignment: &AssignmentScheme, width: usize) -> f64 {
    let mut counts = vec![0usize; assignment.number_of_groups()];
    for &group in assignment.groups() {
        counts[group] += 1;
    }
    counts
        .iter()
        .enumerate()
        .map(|(group, &count)| {
            let block = design.slice_axis(Axis(0), Slice::from(group * width..(group + 1) * width));
            count as f64 * block.dot(&block).sqrt()
        })
        .sum()
}

// One-dimensional intervals and box solution spaces of the lessons product_family_shared_intervals and
// product_family_box_optimization.

/// Good intervals `[lower, upper]` of the six products of the shared-interval lesson, one row per product.
/// DesignOptPy `SHARED_INTERVALS` holds the same values as a `(2, 6)` matrix (lower bounds first).
pub const SHARED_INTERVALS: [[f64; 2]; 6] = [
    [1.0, 7.0],
    [2.0, 3.0],
    [1.0, 9.0],
    [5.0, 8.0],
    [4.0, 6.0],
    [8.0, 9.0],
];

/// Lower box corners of the six products of the box-family lesson, one row per product. DesignOptPy `BOX_LOWER`.
pub const BOX_LOWER: [[f64; 3]; 6] = [
    [0.2, 0.2, 0.2],
    [0.2, 0.5, 0.4],
    [0.2, 0.8, 0.1],
    [0.2, 0.2, 0.3],
    [0.7, 0.2, 0.5],
    [0.25, 0.55, 0.1],
];

/// Upper box corners of the six products of the box-family lesson, one row per product. DesignOptPy `BOX_UPPER`.
pub const BOX_UPPER: [[f64; 3]; 6] = [
    [0.8, 0.3, 0.7],
    [0.8, 0.6, 0.5],
    [0.8, 0.9, 0.2],
    [0.3, 0.8, 0.9],
    [0.8, 0.7, 0.7],
    [0.75, 0.85, 0.2],
];

/// Zero-based design coordinates of each component of the box-family lesson: component 1 uses `x1` and `x2`,
/// component 2 uses `x3`. DesignOptPy `BOX_COMPONENTS`.
pub const BOX_COMPONENTS: [&[usize]; 2] = [&[0, 1], &[2]];

/// Return the illustrative component cost `k / 6 + sum_g n_g ||x_g|| / (0.8 sqrt(2))` of the box-family lesson.
///
/// The design holds one block of `w = len(design) / k` coordinates per group, in group-label order. `k` is the
/// number of groups and `n_g` the number of products in group `g`. The group-count term penalizes distinct component
/// variants; the weighted norm term counts each product that uses a design. It is not a calibrated cost.
///
/// Inputs: a finite packed design of `k w` entries and the canonical assignment of the products to `k` groups.
/// Output: the nonnegative cost. Errors (`InvalidInput`): `"design must hold one equal block per group"` when the
/// design length is not a positive multiple of `k`.
pub fn box_family_cost(design: ArrayView1<'_, f64>, assignment: &AssignmentScheme) -> Result<f64> {
    let groups = assignment.number_of_groups();
    if groups == 0 || design.is_empty() || !design.len().is_multiple_of(groups) {
        return Err(DesignOptError::InvalidInput(
            "design must hold one equal block per group".into(),
        ));
    }
    let width = design.len() / groups;
    Ok(groups as f64 / 6.0 + weighted_norms(design, assignment, width) / (0.8 * 2f64.sqrt()))
}

/// Return the exact minimum cost of an assignment of the box-family lesson: [`box_family_cost`] at its packed lower
/// bounds.
///
/// Theory: inside a group box with nonnegative coordinates, every coordinate is at least its lower bound, so the norm
/// `||x_g||` is smallest at the lower corner. The group-count term does not depend on the design. The sum of the group
/// terms is therefore smallest when every block is at its lower corner, and no feasible design of the assignment
/// costs less. The lesson boxes lie in the nonnegative orthant, so the rule holds for them.
///
/// Inputs: the packed lower bounds of the assignment (one block per group in group-label order: the lower corner of
/// each group's box intersection, every entry nonnegative) and the canonical assignment. Output: the minimum cost.
/// Errors: those of [`box_family_cost`].
pub fn analytic_minimum_cost(
    lower: ArrayView1<'_, f64>,
    assignment: &AssignmentScheme,
) -> Result<f64> {
    box_family_cost(lower, assignment)
}

// Interval products of the lesson product_family_commonality_frontier.

/// Explicit pattern checks of the frontier validation. Three products have seven nonempty subsets, so the budget
/// permits every pattern. DesignOptPy `FRONTIER_CHECK_BUDGET`.
pub const FRONTIER_CHECK_BUDGET: usize = 7;

/// Solver replacement for exact intervals: the proposal is the midpoint of the search bounds.
///
/// Behavior: [`FamilyContinuousOptimizer::optimize`] returns `0.5 * (lower + upper)` of `request.bounds`, the common
/// bounds of the searched subset, with `reported_iterations = Some(0)` and a short `detail`. The rule evaluates
/// nothing, so it calls no model, draws no random number, and reads none of the iteration or evaluation limits of
/// `request.options`, none of `request.initial_designs`, and not `request.feasibility_tolerance`: it defines its
/// proposal by the bounds alone. The family workflow then verifies the start of the search and the proposal
/// independently. The native score search starts at the midpoint of the search bounds, so the proposal equals the
/// start, and the verified start is kept on this exact tie (`CheckSource::Incumbent`); each witness therefore has the
/// reason `ScoreSearchStart`. DesignOptPy `midpoint_optimizer` gives the same witnesses with the same source.
///
/// Theory: for one-dimensional intervals, the common bounds of a subset are exactly its intersection. The midpoint of
/// a nonempty intersection lies inside every member interval, so the rule always finds a witness when one exists.
/// This exact case replaces a numerical solver, which would need iterations and tolerances to reach the same point.
/// [`FamilyContinuousOptimizer::is_repeatable`] returns `true`: the output depends on the bounds only.
#[derive(Debug, Clone, Copy, Default)]
pub struct MidpointOptimizer;

impl FamilyContinuousOptimizer for MidpointOptimizer {
    /// Return the midpoint of the search bounds as the one proposal, without a model request.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _rng: &mut dyn RngCore,
        _evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        let bounds = request.bounds;
        Ok(ContinuousOptimizerOutput {
            proposal: Some((bounds.lower() + bounds.upper()) * 0.5),
            reported_iterations: Some(0),
            detail: Some("midpoint of the search bounds".into()),
        })
    }

    /// Return true: the rule draws nothing and keeps no state, so the same request gives the same proposal.
    fn is_repeatable(&self) -> bool {
        true
    }
}

/// Return one product region per closed interval: inside exactly in the interval.
///
/// Each region is an analytical region without a score function whose declared bounds are the interval, and whose
/// membership box is that interval (`consider_sampling_box = true`), so the box decides membership exactly.
///
/// Input: finite ordered intervals `[lower, upper]` of positive width, one per product. Output: one region per
/// interval. Errors (`InvalidInput`): an interval that is not finite, ordered, and of positive width.
pub fn interval_regions(bounds: &[[f64; 2]]) -> Result<Vec<DynamicRegion>> {
    bounds
        .iter()
        .map(|[lower, upper]| {
            analytical_region(
                RegionDescriptor::new("product-family-interval", 1, Default::default())
                    .map_err(region_error)?,
                DesignBox::new(array![*lower], array![*upper])?,
                None,
                true,
                None,
            )
            .map_err(region_error)
        })
        .collect()
}

/// Validate every commonality pattern of interval products with the midpoint rule.
///
/// The function runs `validate_component_commonality` on [`interval_regions`] with [`FRONTIER_CHECK_BUDGET`]
/// explicit checks. The common-design search skips retained samples (`check_existing_samples = false`) and uses
/// [`MidpointOptimizer`] as its solver; the family workflow verifies each proposal. A subset with an empty
/// intersection is certified infeasible, and every superset of it is pruned without a search. The search draws no
/// random number; the fixed generator only satisfies the signature.
///
/// Input: the intervals of [`interval_regions`]. Output: the validation result with the witnessed patterns, their
/// witnesses and common bounds, the certified-infeasible and unresolved patterns, and the stop status, in level order.
/// Errors: the input errors of [`interval_regions`] and of the validation.
pub fn interval_commonality_frontier(bounds: &[[f64; 2]]) -> Result<CommonalityValidationResult> {
    let regions = interval_regions(bounds)?;
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let mut optimizer = MidpointOptimizer;
    validate_component_commonality(
        &refs,
        None,
        &CommonDesignOptions {
            check_existing_samples: false,
            ..Default::default()
        },
        &GroupingOptions {
            evaluation_budget: Some(FRONTIER_CHECK_BUDGET),
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut GroupingExecution {
            common: CommonDesignExecution {
                optimizer: Some(&mut optimizer),
                ..Default::default()
            },
            finder: None,
        },
        None,
    )
}
