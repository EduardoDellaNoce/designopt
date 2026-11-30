//! Saved results of the quadrotor product-family study (`uav_product_family`): the plain figure record
//! [`UavFigureData`], its JSON form inside `Results.json`, the per-product checkpoints, and the settings record.
//!
//! Behavior: [`UavFigureData`] holds every value that a figure of `uav_figures` draws, as plain data: the product
//! names, the economies-of-scale exponent, and per component the catalogue hull, the box, component, and compensation
//! space of each product (polytopes as vertices and faces), the assignments of each family search with their costs,
//! designs, and group bounds, the independent cost, the metaheuristic runs, and per product the run histories of its
//! SSO searches. [`UavFigureData::from_study`] builds it from a completed study, with the geometry code of
//! `uav_figures`; [`UavFigureData::to_json`] writes it with the value helpers of [`crate::run_results`], and
//! [`UavFigureData::from_json`] reads it back with checks of every length and width that a figure relies on. A live
//! run builds the record, saves it in `Results.json`, and draws from it; the binary option `--redraw FILE` reads it
//! from a saved file ([`read_uav_figure_data`]) and draws the same figures. [`settings_value`], [`preview_results`],
//! [`complete_results`], and [`checkpoint_results`] build the `settings` and `results` values of the study files.
//!
//! Theory: the live objects of a run (regions with caches, evaluators, solver records, random streams) have no file
//! form, so the files keep their numerical outcomes. A region is saved as the polytope that the figures draw, so a
//! saved region draws and can be inspected, but it is no classifier object; no resume path exists. One drawing path
//! reads only this record, so a redraw gives the figures of the run, and a file that DesignOptPy writes
//! (`uav_product_family_results.py`, the same JSON keys) redraws here too. The JSON keys are the shared contract of
//! both implementations; a few Rust field names differ where a key is a Rust keyword (`box`) or where the Rust record
//! already exists (`SearchRunMetrics::history` holds the key `metrics`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_applications::QuadrotorComponent;
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::{GrowthTarget, SsoPhase, SsoRunHistory, SsoRunKind, StageTimeSeries};
use designopt_point::CoordinateControl;
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions, StationarityOptions};
use designopt_point::line_search::{BacktrackingOptions, GoldenSectionOptions, LineSearchOptions};
use designopt_point::programming::{ActiveSetOptions, SimplexOptions};
use designopt_sso::family::{CommonalityValidationResult, FamilyOptimizationResult};
use ndarray::{Array1, Array2, Axis, Slice};
use serde_json::{Map, Value, json};

use crate::run_results::{
    is_unavailable, matrix, number, numbers, optional_count, optional_number, read_number,
    read_run_results, unavailable,
};
use crate::sso_figures::{box_run_history, component_run_history};
use crate::uav_figures::{
    FamilyKind, PRODUCT_COLORS, UavFigureInputs, catalogue_hull_geometry, region_geometry,
};
use crate::uav_product_family::{
    CostSummary, EvaluationSeries, ProductSolutionSpaces, StoredDesignPreview, UavStudyOptions,
    component_columns,
};
use crate::uav_seed_search::{SeedRepairOptions, UavProblem};

/// Largest number of products in the figure data: one per color of [`PRODUCT_COLORS`], because the figures give
/// each product, and each group of an assignment, its own color. The study itself always has five products.
/// DesignOptPy has the same bound (`MAXIMUM_PRODUCTS`).
pub const MAXIMUM_PRODUCTS: usize = PRODUCT_COLORS.len();

/// Message of a results file without figure data.
pub const NO_FIGURE_DATA: &str =
    "the results file holds no figure data; it describes a preview or an unfinished run";

/// A convex polytope in the physical coordinates of one component, in the form that the figures draw.
///
/// With two coordinates it has one face, the vertex indices in boundary order without a repeated vertex (the outline
/// closes implicitly). With three coordinates it has one face per facet, the facet vertices in drawing order
/// (merged coplanar triangles, angular order). The drawing path draws only the faces; it computes no hull.
/// DesignOptPy `Polytope` has the same fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Polytope {
    /// Extreme points, one per row, in the physical component coordinates; they set the limits of 3D axes.
    pub vertices: Array2<f64>,
    /// Faces as zero-based rows of `vertices` in boundary order.
    pub faces: Vec<Vec<usize>>,
}

/// Bounds and start of one group of an assignment, in component coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupBounds {
    /// Lower bounds of the group design.
    pub lower: Array1<f64>,
    /// Upper bounds of the group design.
    pub upper: Array1<f64>,
    /// Start of the group, or `None` when no start is known: a box group starts at the midpoint of its bounds, a
    /// region group at the witness of the feasible commonality pattern of its members.
    pub start: Option<Array1<f64>>,
}

/// One candidate assignment of one family search of one component.
#[derive(Debug, Clone, PartialEq)]
pub struct AssignmentGeometry {
    /// Zero-based group label of each product.
    pub groups: Vec<usize>,
    /// Verified family cost, or `+inf` when the assignment has no verified design.
    pub cost: f64,
    /// Whether the assignment had a cost search (it had group bounds); only these get an assignment figure.
    pub searched: bool,
    /// Packed optimized design, one block of component coordinates per group in group-label order, or `None`.
    pub design: Option<Array1<f64>>,
    /// One entry per group label, `max(groups) + 1` entries; `None` for a group without bounds.
    pub group_bounds: Vec<Option<GroupBounds>>,
}

impl AssignmentGeometry {
    /// Return the number of groups, `max(groups) + 1` (zero without products).
    pub fn number_of_groups(&self) -> usize {
        self.groups.iter().max().map_or(0, |label| label + 1)
    }
}

/// The candidate assignments of one family search of one component, in candidate-list order.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyGeometry {
    /// The family search: box, component, or compensation.
    pub kind: FamilyKind,
    /// The candidate assignments.
    pub assignments: Vec<AssignmentGeometry>,
}

/// The metaheuristic (GA) runs of one component (step 6).
#[derive(Debug, Clone, PartialEq)]
pub struct MetaheuristicSummary {
    /// Name of the component, such as `motor`.
    pub name: String,
    /// Final cost of each run, `+inf` for a run without a finite cost.
    pub costs: Vec<f64>,
    /// Distinct assignments with a verified finite cost of each run.
    pub finite_cost_assignments: Vec<usize>,
    /// Run time of each run, in seconds.
    pub runtimes: Vec<f64>,
    /// Smallest finite run cost, or `+inf` without one.
    pub best_cost: f64,
    /// Median run time, in seconds, or `None`.
    pub runtime_median: Option<f64>,
    /// Runs with a finite cost.
    pub finite_runs: usize,
}

/// The spaces of one product, projected on the coordinates of one component.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductSpaceGeometry {
    /// Lower corner of the box solution space (JSON key `box.lower`).
    pub box_lower: Array1<f64>,
    /// Upper corner of the box solution space (JSON key `box.upper`).
    pub box_upper: Array1<f64>,
    /// Component solution space, or `None` when it spans no area or volume or cannot be reconstructed.
    pub component: Option<Polytope>,
    /// Solution-compensation space (step 4), or `None` without step 4 or for a region that is not drawn.
    pub compensation: Option<Polytope>,
}

/// Every value that the figures of one component draw.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentFigureData {
    /// The component (JSON key `name`, the lowercase component name).
    pub name: QuadrotorComponent,
    /// Zero-based design columns of the component (`component_columns`).
    pub columns: Vec<usize>,
    /// Complexity cost of one more component design, in dollars.
    pub complexity_cost: f64,
    /// Catalogue hull, or `None` when it cannot be rebuilt.
    pub catalogue_hull: Option<Polytope>,
    /// One entry per product, in product order.
    pub spaces: Vec<ProductSpaceGeometry>,
    /// The family searches that ran, in the order box, component, compensation.
    pub families: Vec<FamilyGeometry>,
    /// Component cost of the independent designs (step 7); a nonfinite value draws no cross.
    pub independent_total_cost: f64,
    /// Metaheuristic runs (step 6), or `None` without step 6.
    pub metaheuristic: Option<MetaheuristicSummary>,
}

/// The run history of one SSO search, with its target.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRunMetrics {
    /// Box or component search.
    pub kind: SsoRunKind,
    /// Target purity of a search whose growth rate adapted, else `None`; the redraw passes it to the metric views as
    /// `SsoMetricOptions::target_accepted_fraction`.
    pub target_accepted_fraction: Option<f64>,
    /// The run history (JSON key `metrics`) with `growth_target: Unrecorded` (the target is in
    /// `target_accepted_fraction`) and `box_bounds: None` (the study keeps no per-iteration boxes).
    pub history: SsoRunHistory,
}

/// The run histories of the searches of one product.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductSearchMetrics {
    /// Box search of step 2 (JSON key `box`).
    pub box_search: SearchRunMetrics,
    /// Component search of step 2 (JSON key `component`).
    pub component_search: SearchRunMetrics,
    /// A-space search of step 4 (JSON key `compensation`), or `None` without step 4.
    pub compensation_search: Option<SearchRunMetrics>,
    /// B-space work counts of step 4, or `None` without step 4.
    pub compensation_evaluations: Option<EvaluationSeries>,
}

/// Every value that the figures of the study draw.
#[derive(Debug, Clone, PartialEq)]
pub struct UavFigureData {
    /// Product names, in product order, 1 to [`MAXIMUM_PRODUCTS`].
    pub products: Vec<String>,
    /// Economies-of-scale exponent `e` of the cost model.
    pub economies_of_scale_factor: f64,
    /// One entry per component, in design-column order.
    pub components: Vec<ComponentFigureData>,
    /// Run histories of every product, or `None` (no convergence figure).
    pub search_metrics: Option<Vec<ProductSearchMetrics>>,
}

/// Return the lowercase name of a component: `motor`, `frame`, `esc`, `battery`, or `propeller`.
fn component_name(component: QuadrotorComponent) -> String {
    format!("{component:?}").to_lowercase()
}

/// Return the family result of each kind that ran, for one component: box, component, and with step 4 compensation.
fn family_results<'a>(
    inputs: &UavFigureInputs<'a>,
    index: usize,
) -> Vec<(FamilyKind, &'a FamilyOptimizationResult)> {
    let mut families = vec![
        (FamilyKind::Box, &inputs.box_families[index]),
        (
            FamilyKind::Component,
            &inputs.component_families[index].family,
        ),
    ];
    if let Some(study) = inputs.compensation {
        families.push((FamilyKind::Compensation, study.families()[index]));
    }
    families
}

/// The commonality evidence of one family search, which holds the witness of each feasible pattern.
///
/// The box family has none (its starts are the midpoints of the group bounds). The component family reads the
/// component family search of step 3; the compensation family reads the shared family searches of step 4 for the
/// four shared components and the propeller family search for the propeller.
fn commonality<'a>(
    inputs: &UavFigureInputs<'a>,
    kind: FamilyKind,
    index: usize,
) -> Option<&'a CommonalityValidationResult> {
    match kind {
        FamilyKind::Box => None,
        FamilyKind::Component => Some(&inputs.component_families[index].commonality),
        FamilyKind::Compensation => inputs.compensation.map(|study| {
            &study
                .shared_families
                .get(index)
                .unwrap_or(&study.propeller_family)
                .commonality
        }),
    }
}

/// Return the plain run history of one search: its target moves into `target_accepted_fraction`.
fn search_run(mut history: SsoRunHistory) -> SearchRunMetrics {
    let target_accepted_fraction = match history.growth_target {
        GrowthTarget::Purity(target) => Some(target),
        GrowthTarget::NotAdapted | GrowthTarget::Unrecorded => None,
    };
    history.growth_target = GrowthTarget::Unrecorded;
    history.box_bounds = None;
    SearchRunMetrics {
        kind: history.kind,
        target_accepted_fraction,
        history,
    }
}

impl UavFigureData {
    /// Build the figure data of a completed study.
    ///
    /// Input: the results of a completed study (P43 `UavFigureInputs`). Output: the record. Each region and catalogue
    /// hull is reconstructed once with `region_geometry` and `catalogue_hull_geometry` (the P43 geometry); a region
    /// without area or volume, or a hull that cannot be rebuilt, is `None`. An assignment with group bounds is
    /// `searched`; its group bounds are the blocks of its packed bounds, with the midpoint as the start of a box group
    /// and the commonality witness of the group members as the start of a region group. An assignment without a
    /// verified design has the cost `+inf`. The run histories come from `box_run_history` and
    /// `component_run_history`, with the target moved into `target_accepted_fraction`.
    ///
    /// Errors: `InvalidInput("the figures need one solution space per product and one family result per
    /// component")` when the result lists do not hold one entry per product and component;
    /// `InvalidInput("assignment bounds must hold one box per group")` for bounds of another width; the errors of
    /// the history conversion.
    pub fn from_study(inputs: &UavFigureInputs<'_>) -> Result<Self> {
        let products = inputs.problem.variant_names.len();
        let all = QuadrotorComponent::all();
        if inputs.spaces.products.len() != products
            || inputs.box_families.len() != all.len()
            || inputs.component_families.len() != all.len()
            || inputs
                .metaheuristic
                .is_some_and(|study| study.len() != all.len())
            || inputs.compensation.is_some_and(|study| {
                study.shared_spaces.len() != products
                    || study.propeller_spaces.len() != products
                    || study.evaluation_series.len() != products
            })
        {
            return Err(DesignOptError::InvalidInput(
                "the figures need one solution space per product and one family result per component"
                    .into(),
            ));
        }
        // `regions()` clones every region, so the call reads it once.
        let regions = inputs.spaces.regions();
        let mut components = Vec::with_capacity(all.len());
        for component in all {
            let index = component.output_column();
            let columns = component_columns(component);
            let width = columns.len();
            let space = &inputs.problem.design_space;
            let catalogue_hull = DesignBox::new(
                space.lower().select(Axis(0), &columns),
                space.upper().select(Axis(0), &columns),
            )
            .ok()
            .and_then(|domain| {
                catalogue_hull_geometry(inputs.catalogues.hull(component), &domain).ok()
            })
            .filter(|hull| hull.vertices.nrows() > hull.vertices.ncols());
            let spaces = (0..products)
                .map(|product| {
                    let bounds = &inputs.spaces.products[product].box_search.candidate_box;
                    ProductSpaceGeometry {
                        box_lower: bounds.lower().select(Axis(0), &columns),
                        box_upper: bounds.upper().select(Axis(0), &columns),
                        component: regions[product].get(index).and_then(region_geometry),
                        // The A-space regions hold the four shared components; the propeller region follows them.
                        compensation: inputs.compensation.and_then(|study| {
                            study.shared_spaces[product]
                                .candidate_regions
                                .iter()
                                .chain(study.propeller_spaces[product].candidate_regions.first())
                                .nth(index)
                                .and_then(region_geometry)
                        }),
                    }
                })
                .collect();
            let mut families = Vec::new();
            for (kind, result) in family_results(inputs, index) {
                let evidence = commonality(inputs, kind, index);
                let mut assignments = Vec::new();
                for candidate in result.candidates.as_deref().unwrap_or_default() {
                    let assignment = &candidate.assignment;
                    let groups = assignment.number_of_groups();
                    let group_bounds = match &candidate.bounds {
                        None => vec![None; groups],
                        Some(bounds) => {
                            if bounds.dimension() != groups * width {
                                return Err(DesignOptError::InvalidInput(
                                    "assignment bounds must hold one box per group".into(),
                                ));
                            }
                            let block = |values: &Array1<f64>, group: usize| -> Array1<f64> {
                                values
                                    .slice_axis(
                                        Axis(0),
                                        Slice::from(group * width..(group + 1) * width),
                                    )
                                    .to_owned()
                            };
                            assignment
                                .memberships()
                                .iter()
                                .enumerate()
                                .map(|(group, members)| {
                                    let lower = block(bounds.lower(), group);
                                    let upper = block(bounds.upper(), group);
                                    let start = match kind {
                                        FamilyKind::Box => Some((&lower + &upper) * 0.5),
                                        _ => evidence.and_then(|evidence| {
                                            evidence
                                                .patterns
                                                .iter()
                                                .position(|pattern| {
                                                    pattern.len() == assignment.groups().len()
                                                        && pattern.iter().enumerate().all(
                                                            |(product, &member)| {
                                                                member == members.contains(&product)
                                                            },
                                                        )
                                                })
                                                .and_then(|row| evidence.designs.get(row))
                                                .filter(|witness| witness.len() == width)
                                                .cloned()
                                        }),
                                    };
                                    Some(GroupBounds {
                                        lower,
                                        upper,
                                        start,
                                    })
                                })
                                .collect()
                        }
                    };
                    assignments.push(AssignmentGeometry {
                        groups: assignment.groups().to_vec(),
                        cost: candidate.cost.unwrap_or(f64::INFINITY),
                        // A candidate without bounds was rejected before any cost search.
                        searched: candidate.bounds.is_some(),
                        design: candidate.design.clone(),
                        group_bounds,
                    });
                }
                families.push(FamilyGeometry { kind, assignments });
            }
            let metaheuristic = inputs.metaheuristic.map(|studies| {
                let study = &studies[index];
                MetaheuristicSummary {
                    name: component_name(component),
                    costs: study
                        .runs
                        .iter()
                        .map(|run| run.cost.unwrap_or(f64::INFINITY))
                        .collect(),
                    finite_cost_assignments: study
                        .runs
                        .iter()
                        .map(|run| run.finite_cost_assignments)
                        .collect(),
                    runtimes: study.runs.iter().map(|run| run.elapsed_seconds).collect(),
                    best_cost: study.statistics.best_cost.unwrap_or(f64::INFINITY),
                    runtime_median: study
                        .statistics
                        .runtime_summary
                        .map(|summary| summary.median),
                    finite_runs: study.statistics.finite_runs,
                }
            });
            components.push(ComponentFigureData {
                name: component,
                columns,
                complexity_cost: inputs.problem.complexity_cost,
                catalogue_hull,
                spaces,
                families,
                independent_total_cost: inputs.independent.component_total_cost[index],
                metaheuristic,
            });
        }
        let mut search_metrics = Vec::with_capacity(products);
        for (product, spaces) in inputs.spaces.products.iter().enumerate() {
            search_metrics.push(ProductSearchMetrics {
                box_search: search_run(box_run_history(&spaces.box_search)?),
                component_search: search_run(component_run_history(&spaces.component_search)?),
                compensation_search: inputs
                    .compensation
                    .map(|study| component_run_history(&study.shared_spaces[product]))
                    .transpose()?
                    .map(search_run),
                compensation_evaluations: inputs
                    .compensation
                    .map(|study| study.evaluation_series[product].clone()),
            });
        }
        Ok(Self {
            products: inputs
                .problem
                .variant_names
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            economies_of_scale_factor: inputs.problem.economies_of_scale_factor,
            components,
            search_metrics: Some(search_metrics),
        })
    }

    /// Return the JSON form of the figure data (the value of the key `figure_data` of `Results.json`).
    ///
    /// Output: `{"products", "economies_of_scale_factor", "components", "search_metrics"}` with the keys of the shared
    /// contract. Every float goes through the helpers of [`crate::run_results`], so a NaN or an infinity is a
    /// nonfinite tag and a missing value the unavailable tag; counts and indices are JSON integers. A run history
    /// writes the field list of `METRIC_FIELDS` of DesignOptPy: an empty series or `None` is unavailable, the counts
    /// are integers, `time_elapsed_<stage>` follows the stage table of the kind, and the B-space counts are floats
    /// with the NaN tag for a missing count.
    pub fn to_json(&self) -> Value {
        let components: Vec<Value> = self
            .components
            .iter()
            .map(|component| {
                json!({
                    "name": component_name(component.name),
                    "columns": component.columns,
                    "complexity_cost": number(component.complexity_cost),
                    "catalogue_hull": polytope_value(component.catalogue_hull.as_ref()),
                    "spaces": component.spaces.iter().map(|space| json!({
                        "box": {
                            "lower": numbers(space.box_lower.iter().copied()),
                            "upper": numbers(space.box_upper.iter().copied()),
                        },
                        "component": polytope_value(space.component.as_ref()),
                        "compensation": polytope_value(space.compensation.as_ref()),
                    })).collect::<Vec<_>>(),
                    "families": component.families.iter().map(|family| json!({
                        "kind": family.kind.as_str(),
                        "assignments": family.assignments.iter().map(assignment_value).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                    "independent_total_cost": number(component.independent_total_cost),
                    "metaheuristic": component.metaheuristic.as_ref().map_or_else(unavailable, |study| json!({
                        "name": study.name,
                        "costs": numbers(study.costs.iter().copied()),
                        "finite_cost_assignments": study.finite_cost_assignments,
                        "runtimes": numbers(study.runtimes.iter().copied()),
                        "best_cost": number(study.best_cost),
                        "runtime_median": optional_number(study.runtime_median),
                        "finite_runs": study.finite_runs,
                    })),
                })
            })
            .collect();
        json!({
            "products": self.products,
            "economies_of_scale_factor": number(self.economies_of_scale_factor),
            "components": components,
            "search_metrics": self.search_metrics.as_ref().map_or_else(unavailable, |records| {
                Value::Array(records.iter().map(|record| json!({
                    "box": run_value(&record.box_search),
                    "component": run_value(&record.component_search),
                    "compensation": record.compensation_search.as_ref().map_or_else(unavailable, run_value),
                    "compensation_evaluations": record.compensation_evaluations.as_ref().map_or_else(unavailable, series_value),
                })).collect())
            }),
        })
    }

    /// Read figure data from its JSON form, with tags as [`crate::run_results::read_run_results`] keeps them.
    ///
    /// Input: the value of the key `figure_data` of a results file. Output: the record. Unavailable tags read as
    /// `None` (optional fields) or as empty series (the required series of a run history); nonfinite tags read as NaN
    /// or infinities; numbers accept JSON integers and floats.
    ///
    /// Checks, with `n` products and the width `w` of a component (the number of its design columns), so a malformed
    /// file fails here, before a redraw creates its run folder (the DesignOptPy rules of `figure_data_from_mapping`):
    /// - `products` holds 1 to [`MAXIMUM_PRODUCTS`] names, one per product color;
    /// - `name` is one of the five component names, and `columns` are its design columns (`component_columns`), so
    ///   `w` is 2 or 3;
    /// - `spaces` has `n` entries; every box bound, group bound, and group start has `w` entries; every polytope vertex
    ///   has `w` coordinates; a 2D polytope has exactly one face, a 3D polytope at least one, and every face index
    ///   names a vertex;
    /// - `groups` has `n` labels in `[0, n)`; `group_bounds` has `max(groups) + 1` entries; `design` has
    ///   `(max(groups) + 1) * w` numbers;
    /// - the metaheuristic `finite_cost_assignments` and `runtimes` have one entry per entry of `costs`;
    /// - `search_metrics` has `n` entries; `box` and `component` are available; the kinds are `box`, `component`, and
    ///   `component`; every recorded series has one row per entry of `phase`; a B-space count is a nonnegative whole
    ///   number or the NaN tag.
    ///
    /// Errors: `InvalidInput("the figure data of the results file is malformed at <key path>")`, with the key path of
    /// the first failing value, such as `figure_data.components[1].spaces[0].box.lower`.
    pub fn from_json(value: &Value) -> Result<Self> {
        let root = Reader::new(value, "figure_data".into());
        let products_reader = root.key("products")?;
        let products = products_reader
            .items(None)?
            .iter()
            .map(|item| item.text().map(str::to_string))
            .collect::<Result<Vec<_>>>()?;
        // Each product needs its own figure color.
        if !(1..=MAXIMUM_PRODUCTS).contains(&products.len()) {
            return Err(products_reader.error());
        }
        let count = products.len();
        let mut components = Vec::new();
        for component in root.key("components")?.items(None)? {
            let name_reader = component.key("name")?;
            let name_text = name_reader.text()?;
            let Some(name) = QuadrotorComponent::all()
                .into_iter()
                .find(|candidate| component_name(*candidate) == name_text)
            else {
                return Err(name_reader.error());
            };
            let columns_reader = component.key("columns")?;
            let columns = columns_reader.integers()?;
            if columns != component_columns(name) {
                return Err(columns_reader.error());
            }
            let width = columns.len();
            let mut spaces = Vec::with_capacity(count);
            for space in component.key("spaces")?.items(Some(count))? {
                let corners = space.key("box")?;
                spaces.push(ProductSpaceGeometry {
                    box_lower: corners.key("lower")?.vector(width)?,
                    box_upper: corners.key("upper")?.vector(width)?,
                    component: read_polytope(&space.key("component")?, width)?,
                    compensation: read_polytope(&space.key("compensation")?, width)?,
                });
            }
            let mut families = Vec::new();
            for family in component.key("families")?.items(None)? {
                let kind_reader = family.key("kind")?;
                let Some(kind) = FamilyKind::from_name(kind_reader.text()?) else {
                    return Err(kind_reader.error());
                };
                let mut assignments = Vec::new();
                for assignment in family.key("assignments")?.items(None)? {
                    let groups_reader = assignment.key("groups")?;
                    let groups = groups_reader.integers()?;
                    if groups.len() != count || groups.iter().any(|label| *label >= count) {
                        return Err(groups_reader.error());
                    }
                    let groups_count = groups.iter().max().map_or(0, |label| label + 1);
                    let design = assignment.key("design")?;
                    let mut group_bounds = Vec::with_capacity(groups_count);
                    for bounds in assignment.key("group_bounds")?.items(Some(groups_count))? {
                        if bounds.is_unavailable() {
                            group_bounds.push(None);
                            continue;
                        }
                        let start = bounds.key("start")?;
                        group_bounds.push(Some(GroupBounds {
                            lower: bounds.key("lower")?.vector(width)?,
                            upper: bounds.key("upper")?.vector(width)?,
                            start: if start.is_unavailable() {
                                None
                            } else {
                                Some(start.vector(width)?)
                            },
                        }));
                    }
                    assignments.push(AssignmentGeometry {
                        groups,
                        cost: assignment.key("cost")?.number()?,
                        searched: assignment.key("searched")?.boolean()?,
                        design: if design.is_unavailable() {
                            None
                        } else {
                            Some(design.vector(groups_count * width)?)
                        },
                        group_bounds,
                    });
                }
                families.push(FamilyGeometry { kind, assignments });
            }
            let study = component.key("metaheuristic")?;
            let metaheuristic = if study.is_unavailable() {
                None
            } else {
                let median = study.key("runtime_median")?;
                let costs = study.key("costs")?.floats()?;
                let counts_reader = study.key("finite_cost_assignments")?;
                let finite_cost_assignments = counts_reader.integers()?;
                if finite_cost_assignments.len() != costs.len() {
                    return Err(counts_reader.error());
                }
                Some(MetaheuristicSummary {
                    name: study.key("name")?.text()?.to_string(),
                    runtimes: study.key("runtimes")?.vector(costs.len())?.to_vec(),
                    costs,
                    finite_cost_assignments,
                    best_cost: study.key("best_cost")?.number()?,
                    runtime_median: if median.is_unavailable() {
                        None
                    } else {
                        Some(median.number()?)
                    },
                    finite_runs: study.key("finite_runs")?.integer()?,
                })
            };
            let hull = component.key("catalogue_hull")?;
            components.push(ComponentFigureData {
                name,
                columns,
                complexity_cost: component.key("complexity_cost")?.number()?,
                catalogue_hull: read_polytope(&hull, width)?,
                spaces,
                families,
                independent_total_cost: component.key("independent_total_cost")?.number()?,
                metaheuristic,
            });
        }
        let metrics_reader = root.key("search_metrics")?;
        let search_metrics = if metrics_reader.is_unavailable() {
            None
        } else {
            let mut records = Vec::with_capacity(count);
            for product in metrics_reader.items(Some(count))? {
                let box_search = read_run(&product.key("box")?, SsoRunKind::Box)?;
                let component_search = read_run(&product.key("component")?, SsoRunKind::Component)?;
                let (Some(box_search), Some(component_search)) = (box_search, component_search)
                else {
                    return Err(product.error());
                };
                let series = product.key("compensation_evaluations")?;
                let compensation_evaluations = if series.is_unavailable() {
                    None
                } else {
                    Some(read_series(&series)?)
                };
                records.push(ProductSearchMetrics {
                    box_search,
                    component_search,
                    compensation_search: read_run(
                        &product.key("compensation")?,
                        SsoRunKind::Component,
                    )?,
                    compensation_evaluations,
                });
            }
            Some(records)
        };
        Ok(Self {
            products,
            economies_of_scale_factor: root.key("economies_of_scale_factor")?.number()?,
            components,
            search_metrics,
        })
    }
}

/// Return the JSON form of a polytope, or the unavailable tag for `None`.
fn polytope_value(polytope: Option<&Polytope>) -> Value {
    polytope.map_or_else(unavailable, |polytope| {
        json!({
            "vertices": matrix(polytope.vertices.view()),
            "faces": polytope.faces,
        })
    })
}

/// Return the JSON form of one assignment.
fn assignment_value(assignment: &AssignmentGeometry) -> Value {
    json!({
        "groups": assignment.groups,
        "cost": number(assignment.cost),
        "searched": assignment.searched,
        "design": assignment
            .design
            .as_ref()
            .map_or_else(unavailable, |design| numbers(design.iter().copied())),
        "group_bounds": assignment
            .group_bounds
            .iter()
            .map(|bounds| {
                bounds.as_ref().map_or_else(unavailable, |bounds| {
                    json!({
                        "lower": numbers(bounds.lower.iter().copied()),
                        "upper": numbers(bounds.upper.iter().copied()),
                        "start": bounds
                            .start
                            .as_ref()
                            .map_or_else(unavailable, |start| numbers(start.iter().copied())),
                    })
                })
            })
            .collect::<Vec<_>>(),
    })
}

/// Return the JSON form of the B-space counts of one product.
///
/// The counts are floats, as DesignOptPy writes its float array, and a missing count is the NaN tag; the subtotal
/// and the end of exploration are integers or the unavailable tag.
fn series_value(series: &EvaluationSeries) -> Value {
    json!({
        "iteration_evaluations": numbers(
            series
                .iteration_evaluations
                .iter()
                .map(|count| count.map_or(f64::NAN, |rows| rows as f64)),
        ),
        "observed_subtotal": optional_count(series.observed_subtotal),
        "exploration_end": optional_count(series.exploration_end),
    })
}

/// Return a float series, or the unavailable tag for an empty series.
fn float_series(values: &[f64]) -> Value {
    if values.is_empty() {
        unavailable()
    } else {
        numbers(values.iter().copied())
    }
}

/// Return a count series as JSON integers, or the unavailable tag for an empty series.
fn count_series(values: &[usize]) -> Value {
    if values.is_empty() {
        unavailable()
    } else {
        Value::from(values.to_vec())
    }
}

/// Return a matrix series, or the unavailable tag for `None` or a matrix without entries.
fn matrix_series(values: Option<&Array2<f64>>) -> Value {
    values
        .filter(|values| !values.is_empty())
        .map_or_else(unavailable, |values| matrix(values.view()))
}

/// Return the JSON form of the run history of one search: `{"kind", "target_accepted_fraction", "metrics"}`.
///
/// The metrics hold the field list of the DesignOptPy `METRIC_FIELDS` of the kind: the common fields, then the box
/// interval sizes or the component measures and the padding ratio, then `time_elapsed_<stage>` for every stage of the
/// stage table of the kind and `time_elapsed_iteration`.
fn run_value(run: &SearchRunMetrics) -> Value {
    let history = &run.history;
    let mut metrics = Map::new();
    let mut put = |key: &str, value: Value| {
        metrics.insert(key.into(), value);
    };
    put(
        "phase",
        Value::from(
            history
                .phase
                .iter()
                .map(|phase| phase.as_str())
                .collect::<Vec<_>>(),
        ),
    );
    put("evaluations", count_series(&history.evaluations));
    put(
        "cumulative_evaluations",
        count_series(&history.cumulative_evaluations),
    );
    put("purity", float_series(&history.purity));
    put(
        "measure_before_trim",
        float_series(&history.measure_before_trim),
    );
    put(
        "measure_after_trim",
        float_series(&history.measure_after_trim),
    );
    put(
        "normalized_measure",
        float_series(history.normalized_measure.as_deref().unwrap_or_default()),
    );
    put(
        "normalized_measure_before_trim",
        float_series(
            history
                .normalized_measure_before_trim
                .as_deref()
                .unwrap_or_default(),
        ),
    );
    put("growth_rate", float_series(&history.growth_rate));
    put("cumulative_time", float_series(&history.cumulative_time));
    put("final_measure", optional_number(history.final_measure));
    put(
        "is_using_requirement_spaces",
        Value::Bool(history.is_using_requirement_spaces),
    );
    for (key, values) in [
        ("number_good_designs", &history.number_good_designs),
        (
            "number_acceptable_designs",
            &history.number_acceptable_designs,
        ),
        ("number_useful_designs", &history.number_useful_designs),
        (
            "number_acceptable_and_useful_designs",
            &history.number_acceptable_and_useful_designs,
        ),
    ] {
        put(key, count_series(values.as_deref().unwrap_or_default()));
    }
    match run.kind {
        SsoRunKind::Box => {
            put(
                "normalized_interval_size_before_trim",
                matrix_series(history.normalized_interval_size_before_trim.as_ref()),
            );
            put(
                "normalized_interval_size_after_trim",
                matrix_series(history.normalized_interval_size_after_trim.as_ref()),
            );
        }
        SsoRunKind::Component => {
            for (key, values) in [
                (
                    "component_measure_before_trim",
                    &history.component_measure_before_trim,
                ),
                (
                    "component_measure_after_trim",
                    &history.component_measure_after_trim,
                ),
                (
                    "normalized_component_measure_before_trim",
                    &history.normalized_component_measure_before_trim,
                ),
                (
                    "normalized_component_measure_after_trim",
                    &history.normalized_component_measure_after_trim,
                ),
            ] {
                put(key, matrix_series(values.as_ref()));
            }
            put(
                "padding_ratio",
                float_series(history.padding_ratio.as_deref().unwrap_or_default()),
            );
        }
    }
    for stage in run.kind.time_stages() {
        let seconds = history
            .stage_times
            .iter()
            .find(|series| series.stage == *stage)
            .map(|series| series.seconds.as_slice())
            .unwrap_or_default();
        put(
            &format!("time_elapsed_{}", stage.as_str()),
            float_series(seconds),
        );
    }
    put(
        "time_elapsed_iteration",
        float_series(
            history
                .time_elapsed_iteration
                .as_deref()
                .unwrap_or_default(),
        ),
    );
    json!({
        "kind": run.kind.as_str(),
        "target_accepted_fraction": optional_number(run.target_accepted_fraction),
        "metrics": Value::Object(metrics),
    })
}

/// Read one value of the figure data and name the key path of an error.
struct Reader<'a> {
    /// The value, with tags as the results reader keeps them.
    value: &'a Value,
    /// Key path of the value, such as `figure_data.components[0].name`.
    path: String,
}

impl<'a> Reader<'a> {
    /// Keep a value and its key path.
    fn new(value: &'a Value, path: String) -> Self {
        Self { value, path }
    }

    /// Return the error of a malformed value at this key path.
    fn error(&self) -> DesignOptError {
        DesignOptError::InvalidInput(format!(
            "the figure data of the results file is malformed at {}",
            self.path
        ))
    }

    /// Return the reader of one key of an object value; an error at `<path>.<name>` when the value is not an object
    /// or lacks the key.
    fn key(&self, name: &str) -> Result<Reader<'a>> {
        let path = format!("{}.{name}", self.path);
        match self.value.as_object().and_then(|entries| entries.get(name)) {
            Some(value) => Ok(Reader::new(value, path)),
            None => Err(Reader::new(&Value::Null, path).error()),
        }
    }

    /// Return the readers of the entries of a list value; an error when the value is not a list or has another
    /// number of entries than `length`.
    fn items(&self, length: Option<usize>) -> Result<Vec<Reader<'a>>> {
        match self.value.as_array() {
            Some(items) if length.is_none_or(|length| items.len() == length) => Ok(items
                .iter()
                .enumerate()
                .map(|(index, item)| Reader::new(item, format!("{}[{index}]", self.path)))
                .collect()),
            _ => Err(self.error()),
        }
    }

    /// Return whether the value is the unavailable tag.
    fn is_unavailable(&self) -> bool {
        is_unavailable(self.value)
    }

    /// Return a text value.
    fn text(&self) -> Result<&'a str> {
        self.value.as_str().ok_or_else(|| self.error())
    }

    /// Return a real number: a JSON integer or float, or the value of a nonfinite tag.
    fn number(&self) -> Result<f64> {
        read_number(self.value).ok_or_else(|| self.error())
    }

    /// Return a nonnegative JSON integer.
    fn integer(&self) -> Result<usize> {
        self.value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| self.error())
    }

    /// Return a Boolean value.
    fn boolean(&self) -> Result<bool> {
        self.value.as_bool().ok_or_else(|| self.error())
    }

    /// Return a list of numbers.
    fn floats(&self) -> Result<Vec<f64>> {
        self.value
            .as_array()
            .and_then(|items| items.iter().map(read_number).collect::<Option<Vec<_>>>())
            .ok_or_else(|| self.error())
    }

    /// Return a list of `length` numbers.
    fn vector(&self, length: usize) -> Result<Array1<f64>> {
        let values = self.floats()?;
        if values.len() != length {
            return Err(self.error());
        }
        Ok(Array1::from_vec(values))
    }

    /// Return a list of nonnegative JSON integers.
    fn integers(&self) -> Result<Vec<usize>> {
        self.value
            .as_array()
            .and_then(|items| {
                items
                    .iter()
                    .map(|item| item.as_u64().and_then(|value| usize::try_from(value).ok()))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| self.error())
    }

    /// Return a matrix of numbers: a list of rows of equal length; an empty list gives a `0 x 0` matrix.
    fn matrix(&self) -> Result<Array2<f64>> {
        let rows = self.value.as_array().ok_or_else(|| self.error())?;
        let width = rows.first().and_then(Value::as_array).map_or(0, Vec::len);
        let mut values = Vec::with_capacity(rows.len() * width);
        for row in rows {
            let row = Reader::new(row, self.path.clone()).floats()?;
            if row.len() != width {
                return Err(self.error());
            }
            values.extend(row);
        }
        Array2::from_shape_vec((rows.len(), width), values).map_err(|_| self.error())
    }
}

/// Read a polytope in component coordinates, or `None` for the unavailable tag.
///
/// Errors: a vertex with another number of coordinates than `width` (at `vertices`); a 2D polytope with another
/// number of faces than one, a 3D polytope without a face, or a face index that names no vertex (at `faces`).
fn read_polytope(reader: &Reader<'_>, width: usize) -> Result<Option<Polytope>> {
    if reader.is_unavailable() {
        return Ok(None);
    }
    let vertices_reader = reader.key("vertices")?;
    let vertices = vertices_reader.matrix()?;
    if vertices.ncols() != width {
        return Err(vertices_reader.error());
    }
    let faces_reader = reader.key("faces")?;
    let face_readers = faces_reader.items((width == 2).then_some(1))?;
    if face_readers.is_empty() {
        return Err(faces_reader.error());
    }
    let faces = face_readers
        .iter()
        .map(Reader::integers)
        .collect::<Result<Vec<_>>>()?;
    if faces
        .iter()
        .flatten()
        .any(|&index| index >= vertices.nrows())
    {
        return Err(faces_reader.error());
    }
    Ok(Some(Polytope { vertices, faces }))
}

/// Read the B-space counts of one product.
///
/// A count is a nonnegative whole number (a JSON integer or float) or the NaN tag of a missing count. Errors: another
/// value (at `iteration_evaluations`), or a subtotal or an end that is not a nonnegative integer or unavailable.
fn read_series(reader: &Reader<'_>) -> Result<EvaluationSeries> {
    let counts = reader.key("iteration_evaluations")?;
    let iteration_evaluations = counts
        .floats()?
        .into_iter()
        .map(|value| {
            if value.is_nan() {
                Ok(None)
            } else if value >= 0.0 && value.fract() == 0.0 && value <= usize::MAX as f64 {
                Ok(Some(value as usize))
            } else {
                Err(counts.error())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let optional = |name: &str| -> Result<Option<usize>> {
        let entry = reader.key(name)?;
        if entry.is_unavailable() {
            Ok(None)
        } else {
            entry.integer().map(Some)
        }
    };
    Ok(EvaluationSeries {
        iteration_evaluations,
        observed_subtotal: optional("observed_subtotal")?,
        exploration_end: optional("exploration_end")?,
    })
}

/// Read the run history of one search, or `None` for the unavailable tag.
///
/// The fields outside the field list keep their defaults (`box_bounds: None`, `growth_target: Unrecorded`). An
/// unavailable required series reads as an empty series, an unavailable optional field as `None`.
/// Errors: another kind than `kind` (at `kind`); a phase name other than `exploration` and `consolidation` (at
/// `phase`); a recorded series with another number of rows than `phase` (at the series).
fn read_run(reader: &Reader<'_>, kind: SsoRunKind) -> Result<Option<SearchRunMetrics>> {
    if reader.is_unavailable() {
        return Ok(None);
    }
    let kind_reader = reader.key("kind")?;
    if kind_reader.text()? != kind.as_str() {
        return Err(kind_reader.error());
    }
    let target = reader.key("target_accepted_fraction")?;
    let metrics = reader.key("metrics")?;
    let phase_reader = metrics.key("phase")?;
    let phase = phase_reader
        .items(None)?
        .iter()
        .map(|item| SsoPhase::from_name(item.text()?).ok_or_else(|| phase_reader.error()))
        .collect::<Result<Vec<_>>>()?;
    let n = phase.len();
    // A recorded series has one row per iteration of `phase`; an unrecorded one is empty or `None`.
    let aligned = |entry: &Reader<'_>, rows: usize| -> Result<()> {
        if rows != 0 && rows != n {
            return Err(entry.error());
        }
        Ok(())
    };
    let floats = |name: &str| -> Result<Option<Vec<f64>>> {
        let entry = metrics.key(name)?;
        if entry.is_unavailable() {
            return Ok(None);
        }
        let values = entry.floats()?;
        aligned(&entry, values.len())?;
        Ok(Some(values))
    };
    let counts = |name: &str| -> Result<Option<Vec<usize>>> {
        let entry = metrics.key(name)?;
        if entry.is_unavailable() {
            return Ok(None);
        }
        let values = entry.integers()?;
        aligned(&entry, values.len())?;
        Ok(Some(values))
    };
    let matrices = |name: &str| -> Result<Option<Array2<f64>>> {
        let entry = metrics.key(name)?;
        if entry.is_unavailable() {
            return Ok(None);
        }
        let values = entry.matrix()?;
        aligned(&entry, values.nrows())?;
        Ok(Some(values))
    };
    let final_measure = metrics.key("final_measure")?;
    let mut history = SsoRunHistory {
        kind,
        evaluations: counts("evaluations")?.unwrap_or_default(),
        cumulative_evaluations: counts("cumulative_evaluations")?.unwrap_or_default(),
        purity: floats("purity")?.unwrap_or_default(),
        measure_before_trim: floats("measure_before_trim")?.unwrap_or_default(),
        measure_after_trim: floats("measure_after_trim")?.unwrap_or_default(),
        normalized_measure: floats("normalized_measure")?,
        normalized_measure_before_trim: floats("normalized_measure_before_trim")?,
        growth_rate: floats("growth_rate")?.unwrap_or_default(),
        cumulative_time: floats("cumulative_time")?.unwrap_or_default(),
        final_measure: if final_measure.is_unavailable() {
            None
        } else {
            Some(final_measure.number()?)
        },
        is_using_requirement_spaces: metrics.key("is_using_requirement_spaces")?.boolean()?,
        number_good_designs: counts("number_good_designs")?,
        number_acceptable_designs: counts("number_acceptable_designs")?,
        number_useful_designs: counts("number_useful_designs")?,
        number_acceptable_and_useful_designs: counts("number_acceptable_and_useful_designs")?,
        time_elapsed_iteration: floats("time_elapsed_iteration")?,
        phase,
        ..SsoRunHistory::default()
    };
    match kind {
        SsoRunKind::Box => {
            history.normalized_interval_size_before_trim =
                matrices("normalized_interval_size_before_trim")?;
            history.normalized_interval_size_after_trim =
                matrices("normalized_interval_size_after_trim")?;
        }
        SsoRunKind::Component => {
            history.component_measure_before_trim = matrices("component_measure_before_trim")?;
            history.component_measure_after_trim = matrices("component_measure_after_trim")?;
            history.normalized_component_measure_before_trim =
                matrices("normalized_component_measure_before_trim")?;
            history.normalized_component_measure_after_trim =
                matrices("normalized_component_measure_after_trim")?;
            history.padding_ratio = floats("padding_ratio")?;
        }
    }
    for stage in kind.time_stages() {
        if let Some(seconds) = floats(&format!("time_elapsed_{}", stage.as_str()))? {
            history.stage_times.push(StageTimeSeries {
                stage: *stage,
                seconds,
            });
        }
    }
    Ok(Some(SearchRunMetrics {
        kind,
        target_accepted_fraction: if target.is_unavailable() {
            None
        } else {
            Some(target.number()?)
        },
        history,
    }))
}

/// Read the figure data of a `Results.json` file of the study.
///
/// Input: the path of the file. Output: the figure data of a complete run. The file is read with
/// [`read_run_results`] (size limit, strict JSON, envelope and tag checks).
///
/// Errors: the errors of [`read_run_results`]; `InvalidInput(NO_FIGURE_DATA)` ("the results file holds no figure
/// data; it describes a preview or an unfinished run") when `results.status` is not `complete` or `figure_data` is
/// not an object; the errors of [`UavFigureData::from_json`].
pub fn read_uav_figure_data(path: &Path) -> Result<UavFigureData> {
    let document = read_run_results(path)?;
    let results = &document["results"];
    match results.get("figure_data") {
        Some(data) if results["status"] == "complete" && data.is_object() => {
            UavFigureData::from_json(data)
        }
        _ => Err(DesignOptError::InvalidInput(NO_FIGURE_DATA.into())),
    }
}

/// Return the effective study settings as the `settings` value of the study files.
///
/// Inputs: the study options and whether the run reads a caller catalogue folder. Output: one entry per option field
/// under its Rust name; `seed_repair` and `figures` are nested objects with every field of their records
/// (`seed_repair.solver` holds the native sequential quadratic programming controls with their nested records, and
/// `seed_repair.line_search` the Armijo backtracking controls; a choice without a record is its Rust variant name); a
/// `None` value is the unavailable tag; `shape_definition` is its option name and `workers` its thread count. A catalogue folder is never
/// written as a path: the key `catalogue` holds `"bundled"` or `"custom"`. Readers do not interpret the settings; their
/// field names are those of this implementation.
pub fn settings_value(options: &UavStudyOptions, custom_catalogue: bool) -> Value {
    let figures = &options.figures;
    json!({
        "random_seed": options.random_seed,
        "workers": options.workers.get(),
        "run_optimization": options.run_optimization,
        "use_compensation": options.use_compensation,
        "run_commonality_heuristic": options.run_commonality_heuristic,
        "run_metaheuristic": options.run_metaheuristic,
        "maximum_iterations": options.maximum_iterations,
        "number_samples": options.number_samples,
        "growth_rate": number(options.growth_rate),
        "target_accepted_fraction": number(options.target_accepted_fraction),
        "minimum_padding": options.minimum_padding,
        "maximum_padding": options.maximum_padding,
        "check_redundancy_cadence": options.check_redundancy_cadence,
        "shape_definition": options.shape_definition.as_str(),
        "seed_repair": seed_repair_value(&options.seed_repair),
        "family_maximum_evaluations": optional_count(options.family_maximum_evaluations),
        "commonality_maximum_evaluations": options.commonality_maximum_evaluations,
        "individual_maximum_evaluations": optional_count(options.individual_maximum_evaluations),
        "constraint_tolerance": number(options.constraint_tolerance),
        "constraint_backoff": number(options.constraint_backoff),
        "compensation_seed_maximum_attempts": optional_count(options.compensation_seed_maximum_attempts),
        "compensation_maximum_evaluations": options.compensation_maximum_evaluations,
        "recovery_maximum_evaluations": options.recovery_maximum_evaluations,
        "number_metaheuristic_runs": options.number_metaheuristic_runs,
        "metaheuristic_population_size": options.metaheuristic_population_size,
        "metaheuristic_generations": options.metaheuristic_generations,
        "share_metaheuristic_assignments": options.share_metaheuristic_assignments,
        "retain_history": options.retain_history,
        "create_figures": options.create_figures,
        "case_figures": options.case_figures,
        "figures": {
            "figure_size": figures.figure_size.map_or_else(unavailable, |size| Value::from(size.to_vec())),
            "metaheuristic_median": figures.metaheuristic_median,
            "metaheuristic_runtime": figures.metaheuristic_runtime,
            "cost_parameters_in_title": figures.cost_parameters_in_title,
        },
        "catalogue": if custom_catalogue { "custom" } else { "bundled" },
    })
}

/// Return the `seed_repair` value of [`settings_value`]: every field of the seed-repair options under its Rust name.
///
/// Output: `solver` holds every field of the native sequential quadratic programming (SQP) controls, with the nested
/// records `common`, `common.stationarity`, `common.stationarity.simplex_options`, `simplex_options`, and
/// `quadratic_program_options` as objects; `line_search` holds every field of the Armijo backtracking controls. The
/// encoding follows [`settings_value`]: floats through [`number`], a `None` value as the unavailable tag, and vectors as
/// lists. A choice without a record is its Rust variant name (`difference_scheme`, `curvature_policy`, `pivot_rule`,
/// `tangent_basis`); `typical_x` is its number or its list. `line_search_options` is an object whose one key names the
/// variant (`GoldenSection` or `Armijo`) and holds its controls. `common.inner_solver` is the unavailable tag or the
/// `Debug` text of the choice. The repair reads neither of these two fields: SQP uses no inner optimizer, and the
/// `line_search` record selects the steps. The record keeps them, so it holds every effective control.
///
/// Each encoder destructures its record without a rest pattern, so a new option field is a compile error here until
/// the record holds it.
fn seed_repair_value(repair: &SeedRepairOptions) -> Value {
    let SeedRepairOptions {
        solver,
        line_search,
        reuse_repeated_designs,
        constraint_tolerance,
    } = repair;
    json!({
        "solver": sequential_value(solver),
        "line_search": backtracking_value(line_search),
        "reuse_repeated_designs": reuse_repeated_designs,
        "constraint_tolerance": number(*constraint_tolerance),
    })
}

/// Return an optional float vector as a list of [`number`] values, or the unavailable tag for `None`.
fn optional_numbers(values: Option<&Array1<f64>>) -> Value {
    values.map_or_else(unavailable, |values| numbers(values.iter().copied()))
}

/// Return every field of the SQP controls of the seed repair (see [`seed_repair_value`]).
fn sequential_value(options: &SequentialOptions) -> Value {
    let SequentialOptions {
        common,
        move_limit,
        relative_move_limit,
        move_limit_update,
        minimum_move_limit,
        initial_penalty_weight,
        optimality_tolerance,
        simplex_options,
        use_bfgs,
        hessian_step,
        hessian_relative_points,
        curvature_policy,
        minimum_subproblem_curvature,
        normalize_direction,
        initial_inequality_multipliers,
        initial_equality_multipliers,
        quadratic_program_options,
        line_search_options,
    } = options;
    let line_search_options = match line_search_options {
        LineSearchOptions::GoldenSection(golden) => {
            json!({ "GoldenSection": golden_section_value(golden) })
        }
        LineSearchOptions::Armijo(armijo) => json!({ "Armijo": backtracking_value(armijo) }),
    };
    json!({
        "common": constrained_value(common),
        "move_limit": number(*move_limit),
        "relative_move_limit": relative_move_limit,
        "move_limit_update": number(*move_limit_update),
        "minimum_move_limit": number(*minimum_move_limit),
        "initial_penalty_weight": number(*initial_penalty_weight),
        "optimality_tolerance": number(*optimality_tolerance),
        "simplex_options": simplex_value(simplex_options),
        "use_bfgs": use_bfgs,
        "hessian_step": number(*hessian_step),
        "hessian_relative_points": optional_numbers(hessian_relative_points.as_ref()),
        "curvature_policy": format!("{curvature_policy:?}"),
        "minimum_subproblem_curvature": number(*minimum_subproblem_curvature),
        "normalize_direction": normalize_direction,
        "initial_inequality_multipliers": optional_numbers(initial_inequality_multipliers.as_ref()),
        "initial_equality_multipliers": optional_numbers(initial_equality_multipliers.as_ref()),
        "quadratic_program_options": active_set_value(quadratic_program_options),
        "line_search_options": line_search_options,
    })
}

/// Return every field of the shared constrained-solver controls of the seed repair (see [`seed_repair_value`]).
fn constrained_value(options: &ConstrainedOptions) -> Value {
    let ConstrainedOptions {
        objective_tolerance,
        objective_relative_tolerance,
        stationarity,
        max_iterations,
        max_evaluations,
        gradient_step,
        jacobian_step,
        difference_scheme,
        gradient_relative_points,
        jacobian_relative_points,
        typical_x,
        use_relative_step_size,
        evaluation_batch_size,
        retain_derivative_records,
        stationarity_tolerance,
        complementarity_tolerance,
        inner_solver,
        retain_history,
        history_stride,
        history_limit,
        retain_derivatives,
        retain_inner_results,
    } = options;
    let StationarityOptions {
        verify,
        tolerance,
        active_set_tolerance,
        radius,
        simplex_options,
    } = stationarity;
    let typical_x = match typical_x {
        CoordinateControl::Scalar(value) => number(*value),
        CoordinateControl::PerCoordinate(values) => numbers(values.iter().copied()),
    };
    let inner_solver = inner_solver
        .as_ref()
        .map_or_else(unavailable, |solver| Value::from(format!("{solver:?}")));
    json!({
        "objective_tolerance": number(*objective_tolerance),
        "objective_relative_tolerance": number(*objective_relative_tolerance),
        "stationarity": {
            "verify": verify,
            "tolerance": optional_number(*tolerance),
            "active_set_tolerance": optional_number(*active_set_tolerance),
            "radius": number(*radius),
            "simplex_options": simplex_value(simplex_options),
        },
        "max_iterations": max_iterations,
        "max_evaluations": optional_count(*max_evaluations),
        "gradient_step": number(*gradient_step),
        "jacobian_step": number(*jacobian_step),
        "difference_scheme": format!("{difference_scheme:?}"),
        "gradient_relative_points": optional_numbers(gradient_relative_points.as_ref()),
        "jacobian_relative_points": optional_numbers(jacobian_relative_points.as_ref()),
        "typical_x": typical_x,
        "use_relative_step_size": use_relative_step_size,
        "evaluation_batch_size": optional_count(*evaluation_batch_size),
        "retain_derivative_records": retain_derivative_records,
        "stationarity_tolerance": number(*stationarity_tolerance),
        "complementarity_tolerance": number(*complementarity_tolerance),
        "inner_solver": inner_solver,
        "retain_history": retain_history,
        "history_stride": history_stride,
        "history_limit": optional_count(*history_limit),
        "retain_derivatives": retain_derivatives,
        "retain_inner_results": retain_inner_results,
    })
}

/// Return every field of native simplex controls (see [`seed_repair_value`]).
fn simplex_value(options: &SimplexOptions) -> Value {
    let SimplexOptions {
        max_iterations,
        pivot_rule,
        feasibility_tolerance,
        optimality_tolerance,
        retain_history,
        retain_tableau,
        history_limit,
    } = options;
    json!({
        "max_iterations": max_iterations,
        "pivot_rule": format!("{pivot_rule:?}"),
        "feasibility_tolerance": number(*feasibility_tolerance),
        "optimality_tolerance": number(*optimality_tolerance),
        "retain_history": retain_history,
        "retain_tableau": retain_tableau,
        "history_limit": optional_count(*history_limit),
    })
}

/// Return every field of native active-set quadratic-programming controls (see [`seed_repair_value`]).
fn active_set_value(options: &ActiveSetOptions) -> Value {
    let ActiveSetOptions {
        max_iterations,
        feasibility_max_iterations,
        feasibility_tolerance,
        optimality_tolerance,
        lagrange_tolerance,
        rank_tolerance,
        tangent_basis,
        retain_history,
    } = options;
    json!({
        "max_iterations": max_iterations,
        "feasibility_max_iterations": feasibility_max_iterations,
        "feasibility_tolerance": number(*feasibility_tolerance),
        "optimality_tolerance": number(*optimality_tolerance),
        "lagrange_tolerance": number(*lagrange_tolerance),
        "rank_tolerance": number(*rank_tolerance),
        "tangent_basis": format!("{tangent_basis:?}"),
        "retain_history": retain_history,
    })
}

/// Return every field of Armijo backtracking controls (see [`seed_repair_value`]).
fn backtracking_value(options: &BacktrackingOptions) -> Value {
    let BacktrackingOptions {
        sufficient_decrease_fraction,
        step_contraction_factor,
        max_iterations,
        initial_step,
        line_slope_estimate,
        retain_history,
    } = options;
    json!({
        "sufficient_decrease_fraction": number(*sufficient_decrease_fraction),
        "step_contraction_factor": number(*step_contraction_factor),
        "max_iterations": max_iterations,
        "initial_step": number(*initial_step),
        "line_slope_estimate": line_slope_estimate,
        "retain_history": retain_history,
    })
}

/// Return every field of golden-section line-search controls (see [`seed_repair_value`]).
fn golden_section_value(options: &GoldenSectionOptions) -> Value {
    let GoldenSectionOptions {
        max_iterations,
        sectioning_relative_tolerance,
        initial_step,
        initial_step_relative_factor,
        bracketing_update_factor,
        reuse_bracket_middle,
        retain_history,
    } = options;
    json!({
        "max_iterations": max_iterations,
        "sectioning_relative_tolerance": number(*sectioning_relative_tolerance),
        "initial_step": number(*initial_step),
        "initial_step_relative_factor": number(*initial_step_relative_factor),
        "bracketing_update_factor": number(*bracketing_update_factor),
        "reuse_bracket_middle": reuse_bracket_middle,
        "retain_history": retain_history,
    })
}

/// Return the `results` value of `Results.json` of a preview: `{"status": "model-preview", "products",
/// "stored_design_performance", "stored_design_physical_feasibility"}`, the two `5 x 5` matrices of the stored
/// designs (one row per product).
pub fn preview_results(problem: &UavProblem, preview: &StoredDesignPreview) -> Value {
    json!({
        "status": "model-preview",
        "products": problem.variant_names,
        "stored_design_performance": matrix(preview.performance.view()),
        "stored_design_physical_feasibility": matrix(preview.physical_feasibility.view()),
    })
}

/// Return the `results` value of `Results.json` of a complete run.
///
/// Inputs: the problem, the stored-design preview, the qualified seeds of step 1 (`5 x 13`), the seconds of each step
/// that ran (keys `seeds`, `solution_spaces`, `family`, `compensation`, `commonality_heuristic`, `metaheuristic`,
/// `independent`, and, after the figures, `figures`), the cost summary, and the figure data.
/// Output: the keys of [`preview_results`] with the status `complete`, then `seeds`, `step_seconds`, `cost_summary`, and
/// `figure_data`. `cost_summary` holds `{"individual_total", "searches": [{"kind", "total", "component_minimum",
/// "unavailable_components", "relative_difference"}]}` with the keys of DesignOptPy: `kind` is the search name,
/// `relative_difference` the percent difference, and `unavailable_components` the names of the components without a
/// finite cost. The Rust study also lists the search `metaheuristic` when step 6 ran, because the binary prints it;
/// DesignOptPy lists the box, component, and compensation searches only. Readers do not interpret `cost_summary`.
pub fn complete_results(
    problem: &UavProblem,
    preview: &StoredDesignPreview,
    seeds: &Array2<f64>,
    step_seconds: &[(&str, f64)],
    summary: &CostSummary,
    figure_data: &UavFigureData,
) -> Value {
    let mut results = preview_results(problem, preview);
    let entries = results
        .as_object_mut()
        .expect("the preview results are an object");
    entries.insert("status".into(), Value::from("complete"));
    entries.insert("seeds".into(), matrix(seeds.view()));
    entries.insert(
        "step_seconds".into(),
        Value::Object(
            step_seconds
                .iter()
                .map(|(name, seconds)| ((*name).to_string(), number(*seconds)))
                .collect(),
        ),
    );
    entries.insert(
        "cost_summary".into(),
        json!({
            "individual_total": optional_number(summary.individual_total),
            "searches": summary.searches.iter().map(|search| json!({
                "kind": search.name,
                "total": optional_number(search.total),
                "component_minimum": search.component_minimum.iter().map(|cost| optional_number(*cost)).collect::<Vec<_>>(),
                "unavailable_components": search
                    .component_minimum
                    .iter()
                    .zip(QuadrotorComponent::all())
                    .filter(|(cost, _)| cost.is_none_or(|cost| !cost.is_finite()))
                    .map(|(_, component)| component_name(component))
                    .collect::<Vec<_>>(),
                "relative_difference": optional_number(search.relative_difference_percent),
            })).collect::<Vec<_>>(),
        }),
    );
    entries.insert("figure_data".into(), figure_data.to_json());
    results
}

/// Return the `results` value of the checkpoint `checkpoint-product-<p>.json` of one finished product.
///
/// Inputs: the one-based product number, the product name, the qualified seeds of step 1 (`5 x 13`), and the searches
/// of the product. Output: `{"status": "checkpoint", "product_number", "product_name", "seeds", "box": {"lower",
/// "upper"}, "component_regions", "box_seconds", "component_seconds", "search_metrics": {"box", "component"}}`. The box
/// has the 13 design coordinates; `component_regions` holds the five component regions as polytopes in component
/// coordinates, in component order, or the unavailable tag for a region without area or volume; the run histories have
/// the form of the figure data. Each checkpoint holds its own product only, so no data repeats across files.
/// Errors: the errors of the history conversion.
pub fn checkpoint_results(
    product_number: usize,
    product_name: &str,
    seeds: &Array2<f64>,
    space: &ProductSolutionSpaces,
) -> Result<Value> {
    let bounds = &space.box_search.candidate_box;
    Ok(json!({
        "status": "checkpoint",
        "product_number": product_number,
        "product_name": product_name,
        "seeds": matrix(seeds.view()),
        "box": {
            "lower": numbers(bounds.lower().iter().copied()),
            "upper": numbers(bounds.upper().iter().copied()),
        },
        "component_regions": space
            .component_search
            .candidate_regions
            .iter()
            .map(|region| polytope_value(region_geometry(region).as_ref()))
            .collect::<Vec<_>>(),
        "box_seconds": number(space.box_seconds),
        "component_seconds": number(space.component_seconds),
        "search_metrics": {
            "box": run_value(&search_run(box_run_history(&space.box_search)?)),
            "component": run_value(&search_run(component_run_history(&space.component_search)?)),
        },
    }))
}

/// Return the file name of the checkpoint of a one-based product number: `checkpoint-product-<p>.json`.
pub fn checkpoint_file_name(product_number: usize) -> String {
    format!("checkpoint-product-{product_number}.json")
}
