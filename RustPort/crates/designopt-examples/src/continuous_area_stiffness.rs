//! Parallel-bar stiffness from sampled cross-sectional areas and an independently validated study.
//!
//! Sampled area distributions use shape-preserving interpolation. Compliance is integrated explicitly.
//! Ordinary engineering magnitudes are supported. Numerical range failures never become zero stiffness.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, InterpolationCurve, InterpolationMethod,
    MappedDesignEvaluator, MappingResponse, Result,
};
use designopt_regions::{CandidateRegion, GeometryWorkPolicy};
use designopt_sso::components::{
    ComponentLayout, ComponentOptimizationResult, ComponentRegionKind, ComponentSsoOptions,
    initialize_component_regions, optimize_components_seeded,
};
use designopt_sso::purity::{
    PurityRegion, SolutionSpacePurityEstimate, estimate_solution_space_purity,
};
use designopt_sso::{BoxOptimizationResult, BoxSsoOptions, LeannessPolicy, optimize_box_seeded};
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Validated lengths, Young's moduli, and trapezoidal integration resolution of two parallel bars.
#[derive(Debug, Clone)]
pub struct ContinuousAreaConfig {
    lengths: [f64; 2],
    young_moduli: [f64; 2],
    integration_points: usize,
}

impl ContinuousAreaConfig {
    /// Validate positive finite lengths/moduli and at least two integration points per bar.
    /// Use consistent units: metres and pascals produce stiffness in newtons per metre.
    pub fn new(
        lengths: [f64; 2],
        young_moduli: [f64; 2],
        integration_points: usize,
    ) -> Result<Self> {
        if lengths
            .iter()
            .chain(&young_moduli)
            .any(|value| !value.is_finite() || *value <= 0.0)
            || integration_points < 2
        {
            return Err(DesignOptError::InvalidInput(
                "continuous-area bars require positive finite lengths/moduli and at least two integration points".into(),
            ));
        }
        Ok(Self {
            lengths,
            young_moduli,
            integration_points,
        })
    }

    /// Return the number of equally spaced integration points, including both endpoints of each bar.
    pub fn integration_points(&self) -> usize {
        self.integration_points
    }
}

/// Return one total axial stiffness per positive finite even-width design row, including an empty batch.
/// The first half of each row samples bar one. The second half samples bar two.
/// Samples lie at equally spaced locations along each bar. At least one area value per bar is required.
/// One value defines a constant section. Multiple values use piecewise cubic Hermite interpolation (PCHIP).
/// Return input errors for malformed area layouts and numerical errors for unrepresentable compliance or stiffness.
///
/// Each section extends by `F*dx/(E*A(x))` under axial force F.
/// Integrating `1/(E*A(x))` gives compliance, the extension per unit force.
/// Its reciprocal gives stiffness. Parallel bars share extension, so their stiffnesses add.
/// The trapezoidal compliance has second-order grid error for smooth distributions. Increase resolution to assess convergence.
pub fn two_bar_continuous_area_stiffness(
    designs: ArrayView2<'_, f64>,
    config: &ContinuousAreaConfig,
) -> Result<Array1<f64>> {
    if designs.ncols() < 2
        || !designs.ncols().is_multiple_of(2)
        || designs
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "designs require an even positive number of positive finite area columns".into(),
        ));
    }
    let divisions = designs.ncols() / 2;
    let mut total = Array1::<f64>::zeros(designs.nrows());
    for (sample, design) in designs.rows().into_iter().enumerate() {
        for bar in 0..2 {
            let areas =
                design.slice_axis(Axis(0), Slice::from(bar * divisions..(bar + 1) * divisions));
            let curve = InterpolationCurve::new(
                Array1::linspace(0.0, config.lengths[bar], divisions),
                areas.to_owned(),
                InterpolationMethod::Pchip,
                false,
            )?;
            let locations = Array1::linspace(0.0, config.lengths[bar], config.integration_points);
            let fine_areas = curve.evaluate(locations.view())?;
            let mut compliance = 0.0;
            for segment in 0..config.integration_points - 1 {
                let first = 1.0 / (config.young_moduli[bar] * fine_areas[segment]);
                let second = 1.0 / (config.young_moduli[bar] * fine_areas[segment + 1]);
                compliance +=
                    (locations[segment + 1] - locations[segment]) * (first + second) / 2.0;
            }
            if !compliance.is_finite() || compliance <= 0.0 {
                return Err(DesignOptError::Numerical(
                    "bar compliance is outside the positive finite double range".into(),
                ));
            }
            total[sample] += 1.0 / compliance;
        }
        if !total[sample].is_finite() {
            return Err(DesignOptError::Numerical(
                "total stiffness is outside the finite double range".into(),
            ));
        }
    }
    Ok(total)
}

/// Study controls corresponding to the new Python continuous-area application example.
#[derive(Debug, Clone)]
pub struct ContinuousAreaStudyOptions {
    /// Positive area samples per bar. Full design dimension is twice this value.
    pub divisions: usize,
    /// Positive model samples per iteration and minimum component padding count.
    pub number_samples: usize,
    /// Fixed iterations in each phase, including zero for an initial-region study.
    pub iterations_per_phase: usize,
    /// Native search seed. Equal seeds do not reproduce NumPy random sequences.
    pub seed: u64,
    /// At least two quadrature points per bar.
    pub integration_points: usize,
    /// Independent validation draws per returned region. Zero skips validation.
    pub validation_samples: usize,
    /// Retain search histories and numerical evidence. Counts remain available without this option.
    pub keep_diagnostics: bool,
}

impl Default for ContinuousAreaStudyOptions {
    /// Return one area per bar, 32 samples, two iterations per phase, 50 integration points, and 64 validation draws.
    fn default() -> Self {
        Self {
            divisions: 1,
            number_samples: 32,
            iterations_per_phase: 2,
            seed: 4,
            integration_points: 50,
            validation_samples: 64,
            keep_diagnostics: true,
        }
    }
}

/// Search algorithm and its complete returned evidence.
/// The study constructs three cold records. Direct owned payloads keep complete numerical evidence visible during inspection.
#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Three cold study records retain direct educational evidence and preserve the public enum."
)]
pub enum ContinuousAreaSearchResult {
    /// Box solution-space search.
    Box(BoxOptimizationResult),
    /// Product of component regions from planar trimming or corner removal.
    Components(ComponentOptimizationResult),
}

/// One returned continuous-area region, its normalized measure, and independent quality evidence.
#[derive(Debug, Clone)]
pub struct ContinuousAreaSearch {
    /// Stable method name: `box`, `planar`, or `corner`.
    pub method: &'static str,
    /// Full native result, including termination, actual work, and selected history.
    pub result: ContinuousAreaSearchResult,
    /// Region measure divided by design-space volume. None retains an unavailable measure.
    pub normalized_measure: Option<f64>,
    /// Independent purity estimate. None means validation was disabled.
    pub validation: Option<SolutionSpacePurityEstimate>,
}

/// Search box, planar, and corner regions for two unit-length bars with Young's modulus 45 GPa.
/// Every area lies in `[0.001,1]`. Accept stiffness within ten percent of the midpoint design.
/// Return three complete results, normalized measures, and independent validation records.
/// This study uses growth 0.02, fixed phase counts, and no leanness. It preserves full geometry-search defaults.
/// Validation uses a new generator with `(seed+104729) modulo 2^32` for each method.
/// Finite validation estimates purity. It does not certify every design in a returned region.
pub fn run_continuous_area_study(
    options: &ContinuousAreaStudyOptions,
) -> Result<Vec<ContinuousAreaSearch>> {
    run_continuous_area_study_with_progress(options, None)
}

/// Run the same study with optional live messages before and after each search and validation.
/// Inputs and returned evidence follow `run_continuous_area_study`. The callback changes reporting only.
pub fn run_continuous_area_study_with_progress(
    options: &ContinuousAreaStudyOptions,
    mut progress: Option<&mut dyn FnMut(&str)>,
) -> Result<Vec<ContinuousAreaSearch>> {
    let dimension = options
        .divisions
        .checked_mul(2)
        .filter(|dimension| *dimension > 0)
        .ok_or_else(|| {
            DesignOptError::InvalidInput("divisions must be positive and representable".into())
        })?;
    if options.number_samples == 0 || options.number_samples.checked_mul(2).is_none() {
        return Err(DesignOptError::InvalidInput(
            "study sample count must be positive and representable".into(),
        ));
    }
    let config = ContinuousAreaConfig::new([1.0, 1.0], [45e9, 45e9], options.integration_points)?;
    let domain = DesignBox::new(Array1::from_elem(dimension, 0.001), Array1::ones(dimension))?;
    let center = (domain.lower() + domain.upper()) * 0.5;
    let initial = DesignBox::new(center.clone(), center.clone())?;
    let initial_rows = center.insert_axis(Axis(0));
    let stiffness = two_bar_continuous_area_stiffness(initial_rows.view(), &config)?[0];
    let volume = domain.volume();
    if !volume.is_finite() || volume <= 0.0 {
        return Err(DesignOptError::Numerical(
            "study domain volume is outside the positive finite range".into(),
        ));
    }
    let mapping = |designs: ArrayView2<'_, f64>| {
        MappingResponse::new(
            two_bar_continuous_area_stiffness(designs, &config)?.insert_axis(Axis(1)),
            Array2::zeros((designs.nrows(), 0)),
        )
    };
    let mut evaluator = MappedDesignEvaluator::new(
        mapping,
        DeficitConversionPolicy {
            lower_limit: Some(Array1::from_elem(1, 0.9 * stiffness)),
            upper_limit: Some(Array1::from_elem(1, 1.1 * stiffness)),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )?;
    if let Some(callback) = progress.as_deref_mut() {
        callback("Searching the box region.");
    }
    let box_result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            number_samples: options.number_samples,
            maximum_exploration_iterations: Some(options.iterations_per_phase),
            maximum_consolidation_iterations: Some(options.iterations_per_phase),
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            growth_rate: 0.02,
            apply_leanness: LeannessPolicy::Never,
            retain_history: options.keep_diagnostics,
            ..Default::default()
        },
        options.seed,
    )?;
    let validation_seed = ((options.seed % (1_u64 << 32)) + 104729) % (1_u64 << 32);
    if let Some(callback) = progress.as_deref_mut() {
        callback("Checking the box with independent validation draws.");
    }
    let validation = estimate_solution_space_purity(
        &mut evaluator,
        PurityRegion::Box(&box_result.candidate_box),
        &box_result.candidate_box,
        options.validation_samples,
        &mut ChaCha8Rng::seed_from_u64(validation_seed),
    )?;
    let mut searches = vec![ContinuousAreaSearch {
        method: "box",
        normalized_measure: Some(box_result.final_measure / volume),
        result: ContinuousAreaSearchResult::Box(box_result),
        validation,
    }];
    let layout = ComponentLayout::new(
        vec![
            (0..options.divisions).collect(),
            (options.divisions..dimension).collect(),
        ],
        dimension,
    )?;
    for (method, kind) in [
        ("planar", ComponentRegionKind::Planar),
        ("corner", ComponentRegionKind::CornerRemoval),
    ] {
        if let Some(callback) = progress.as_deref_mut() {
            callback(if method == "planar" {
                "Searching planar component regions."
            } else {
                "Searching corner-removal component regions."
            });
        }
        let initial_regions = initialize_component_regions(
            &initial,
            &domain,
            &layout,
            &[kind, kind],
            &GeometryWorkPolicy::default(),
        )?;
        let result = optimize_components_seeded(
            &mut evaluator,
            &initial_regions,
            &domain,
            &layout,
            &ComponentSsoOptions {
                number_samples: options.number_samples,
                minimum_padding: options.number_samples,
                maximum_padding: Some(2 * options.number_samples),
                maximum_exploration_iterations: Some(options.iterations_per_phase),
                maximum_consolidation_iterations: Some(options.iterations_per_phase),
                fixed_exploration_iterations: true,
                fixed_consolidation_iterations: true,
                growth_rate: 0.02,
                apply_leanness: LeannessPolicy::Never,
                retain_iterations: options.keep_diagnostics,
                ..Default::default()
            },
            options.seed,
        )?;
        let mut lower = Array1::zeros(dimension);
        let mut upper = Array1::zeros(dimension);
        for (region, indices) in result.candidate_regions.iter().zip(layout.indices()) {
            for (local, &global) in indices.iter().enumerate() {
                lower[global] = region.sampling_box().lower()[local];
                upper[global] = region.sampling_box().upper()[local];
            }
        }
        let sampling_box = DesignBox::new(lower, upper)?;
        if let Some(callback) = progress.as_deref_mut() {
            callback(if method == "planar" {
                "Checking planar regions with independent validation draws."
            } else {
                "Checking corner regions with independent validation draws."
            });
        }
        let validation = estimate_solution_space_purity(
            &mut evaluator,
            PurityRegion::Components {
                regions: &result.candidate_regions,
                layout: &layout,
            },
            &sampling_box,
            options.validation_samples,
            &mut ChaCha8Rng::seed_from_u64(validation_seed),
        )?;
        searches.push(ContinuousAreaSearch {
            method,
            normalized_measure: result.final_measure.map(|value| value / volume),
            result: ContinuousAreaSearchResult::Components(result),
            validation,
        });
    }
    Ok(searches)
}
