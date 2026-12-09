//! Grow and trim a box inside a disk and a box inside a sphere of good designs, and compare each with its analytic reference.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_02_box_solution_space -- --diagnostics`.
//! A plain run saves its console lines, `box_validation.svg`, `sphere_box.svg`, `sphere_projection.svg`, the sphere
//! convergence views in `sphere_metrics/`, and `Results.json` in a new run folder below `RESULTS`, then opens the
//! figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! `--help` lists the options.
//!
//! Part 1, the disk: a design `[x1, x2]` is good when `x1^2 + x2^2 <= 1`. The search starts at the origin in
//! `[-1.2, 1.2]^2`. The largest square inside the circle has the half-width `1/sqrt(2)` and the area 2.
//!
//! Part 2, the sphere: a design `[x1, x2, x3]` is good when its distance from the origin is at most 5. The search
//! starts at `[3, 0, 0]` in `[-6, 6]^3` with 100 samples and 20 exploration and 20 consolidation iterations. The
//! search grows a box around a good design in the exploration phase and trims faces until the sampled bad designs
//! are outside. In two variables, the square `[-2, 2]^2` can grow to `[-4, 4]^2` inside the disk of radius 5; its
//! corner `(4, 4)` has the squared distance 32 > 25, and the rectangle `[-3, 3] x [-4, 4]` is one good trim with
//! corners on the circle and area 48. The consolidation phase samples again and trims without growth. A completed
//! search does not establish purity or convergence, because its samples are finite.
//!
//! Analytic cube: a centered cube with the half-width `a` has its farthest corner at the distance `sqrt(3) * a`,
//! so `a = 5/sqrt(3) = 2.8868` and the volume is `(10/sqrt(3))^3 = 192.4501`. No box inside the ball is larger.
//!
//! The comparison table prints the volume, the reference, their ratio, and the sampled purity of 10000 new uniform
//! designs in each box, drawn from separate generators (seeds 912 and 913), so validation never reuses the search
//! evidence. Without physical feasibility requirements the acceptable designs are the good designs, and a box
//! volume is exact, so a ratio above one proves that the box holds bad designs, even when its sampled purity is
//! close to one. Sampled purity is a Monte Carlo estimate with the standard error `sqrt(p * (1 - p) / n)`, at most
//! 0.005 for 10000 designs; a purity of one does not prove that every design in the box is good.
//!
//! Projections (saved runs): each panel varies one coordinate pair over the design space and draws the third
//! coordinate inside the returned box. The designs continue the generator of the sphere search after the search,
//! so the projection count never changes the box. A projection is a view: other completions of the two displayed
//! coordinates can have other labels.
//!
//! Both searches start from the seed 12, so a change of one search's options cannot change the other search. A saved
//! run also retains the history of both searches for `Results.json`; retention never changes a search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result, sample_box};
use designopt_examples::lesson_records::{
    bounds_record, box_reason_text, box_search_record, comparison_record, reference_comparison,
    say_reference_comparisons,
};
use designopt_examples::run_results::{number, unavailable};
use designopt_examples::sso_figures::{box_run_history, variable_name};
use designopt_examples::{Capabilities, RunOptions, say, unit_disk};
use designopt_plotting::style::{
    FigureColumn, FigureShape, GOOD_COLOR, NEUTRAL_COLOR, darker_color, item_color,
    nearest_shape_height,
};
use designopt_plotting::{
    AxesOptions, BoxSceneStyle, Camera3d, FieldLimits, FigureOptions, Line3d, LineLayer,
    LinePattern, Point3d, PointRole, ProjectionData, ProjectionStyle, SceneLegendEntry,
    SceneMarker, SceneSymbol, SsoMetricOptions, box_scene, ellipsoid_scene, scatter_svg,
    scene3d_svg, sso_metric_views,
};
use designopt_sso::{
    BoxSsoOptions, PurityRegion, RequirementSpace, estimate_solution_space_purity,
    label_evaluation, optimize_box, optimize_box_seeded,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Seed of both searches.
const SEED: u64 = 12;
/// Radius of the ball of good designs in the sphere part.
const SPHERE_RADIUS: f64 = 5.0;
/// Uniform validation designs of each box.
const VALIDATION_SAMPLES: usize = 10_000;
/// Designs of each coordinate-pair projection of the sphere box.
const PROJECTION_SAMPLES: usize = 10_000;
/// Zero-based coordinate pairs of the sphere projections: (x1, x2), (x1, x3), and (x2, x3).
const PROJECTION_PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Return the deficit `(distance - 5) / 5` of each finite three-column design row.
///
/// The distance is the Euclidean distance from the origin. A design is good when its deficit is at most zero,
/// so the good designs fill the ball of radius 5. The division by the limit magnitude 5 normalizes the deficit, so
/// `[3, 4, 0]` gives 0 and `[6, 0, 0]` gives 0.2.
/// There is no physical feasibility requirement.
fn sphere_distance(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples.row(row).dot(&samples.row(row)).sqrt() - SPHERE_RADIUS) / SPHERE_RADIUS
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Grow and trim a box inside a disk and a box inside a sphere \
     of good designs, and compare each with its analytic reference.";

/// Search a box in the unit disk and a box in the radius-5 sphere, then compare both with their analytic references.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // Show INFO records, so the SSO iteration records appear live in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    // The search records of `Results.json` need the history of every iteration.
    let retain = out.diagnostics() || out.folder().is_some();

    // Part 1: a box inside the unit disk.
    say!(out, "Part 1: box inside the unit disk");
    let domain = DesignBox::new(array![-1.2, -1.2], array![1.2, 1.2])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0])?;
    let options = BoxSsoOptions {
        number_samples: 200,
        maximum_iterations: Some(30),
        retain_history: retain,
        save_evaluated_samples: out.diagnostics(),
        save_labels: out.diagnostics(),
        ..Default::default()
    };
    // Each iteration grows, samples, evaluates, labels, and trims. Rejected samples constrain the next box faces.
    let result = optimize_box_seeded(&mut unit_disk, &initial, &domain, &options, SEED)?;
    let candidate = &result.candidate_box;
    say!(
        out,
        "Termination: {:?}; iterations: {}; search rows: {}",
        result.termination_reason,
        result.n_iterations,
        result.evaluated_rows
    );
    say!(
        out,
        "Candidate: {} to {}; area: {:.6}",
        candidate.lower(),
        candidate.upper(),
        candidate.volume()
    );
    say!(
        out,
        "Analytic largest inscribed square: half-width 1/sqrt(2), area 2"
    );

    // A separate generator keeps validation independent of search decisions and search work counts.
    let validation = sample_box(
        candidate,
        VALIDATION_SAMPLES,
        &mut ChaCha8Rng::seed_from_u64(912),
    )?;
    let labels = label_evaluation(&unit_disk(validation.view())?, RequirementSpace::Omega1)?;
    let accepted = labels.is_acceptable.iter().filter(|label| **label).count();
    say!(
        out,
        "Independent sampled purity: {accepted}/{VALIDATION_SAMPLES} = {:.5}",
        accepted as f64 / VALIDATION_SAMPLES as f64
    );
    let farthest_squared_radius: f64 = (0..2)
        .map(|axis| {
            candidate.lower()[axis]
                .abs()
                .max(candidate.upper()[axis].abs())
                .powi(2)
        })
        .sum();
    say!(
        out,
        "Farthest corner squared radius: {farthest_squared_radius:.6}; a value above one proves a violation"
    );
    if out.diagnostics() {
        for record in &result.iterations {
            say!(
                out,
                "{:?} {}: purity {:.4}, measure {:.6}, rollback {}",
                record.phase,
                record.iteration,
                record.purity,
                record.measure_after,
                record.rolled_back
            );
        }
    }
    let disk_row = reference_comparison(
        "Disk box (2 variables)",
        Some(candidate.volume()),
        Some(2.0),
        &labels.is_acceptable.to_vec(),
        VALIDATION_SAMPLES,
        None,
    )?;

    // Part 2: a box inside the ball of radius 5 in three variables.
    say!(out);
    say!(out, "Part 2: box inside the sphere of radius 5");
    let sphere_domain = DesignBox::new(Array1::from_elem(3, -6.0), Array1::from_elem(3, 6.0))?;
    let sphere_initial = DesignBox::new(array![3.0, 0.0, 0.0], array![3.0, 0.0, 0.0])?;
    let sphere_options = BoxSsoOptions {
        number_samples: 100,
        maximum_exploration_iterations: Some(20),
        maximum_consolidation_iterations: Some(20),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        retain_history: retain,
        // The boxes before and after trimming feed the `IntervalBounds` convergence view.
        save_candidate_box_before_trim: retain,
        save_candidate_box_after_trim: retain,
        ..Default::default()
    };
    // `optimize_box_seeded(..., 12)` creates this generator and draws the same samples. The lesson keeps the
    // generator, so the projection designs continue from its state after the search.
    let mut sphere_rng = ChaCha8Rng::seed_from_u64(SEED);
    let sphere = optimize_box(
        &mut sphere_distance,
        &sphere_initial,
        &sphere_domain,
        &sphere_options,
        &mut sphere_rng,
    )?;
    let sphere_box = &sphere.candidate_box;
    say!(
        out,
        "Sphere search: {}, {} iterations, {} evaluated designs",
        box_reason_text(sphere.termination_reason),
        sphere.n_iterations,
        sphere.evaluated_rows
    );
    say!(
        out,
        "Returned box: {} to {}",
        sphere_box.lower(),
        sphere_box.upper()
    );
    say!(
        out,
        "A completed search does not establish purity or convergence."
    );
    let cube_half_width = SPHERE_RADIUS / 3.0_f64.sqrt();
    let cube_volume = (2.0 * cube_half_width).powi(3);
    let cube = DesignBox::new(
        Array1::from_elem(3, -cube_half_width),
        Array1::from_elem(3, cube_half_width),
    )?;
    say!(
        out,
        "Largest cube in the sphere: half-width 5/sqrt(3) = {cube_half_width:.4}, volume {cube_volume:.4}"
    );
    // Independent validation: new uniform designs in the box, from their own generator.
    let estimate = estimate_solution_space_purity(
        &mut sphere_distance,
        PurityRegion::Box(sphere_box),
        VALIDATION_SAMPLES,
        &mut ChaCha8Rng::seed_from_u64(913),
    )?
    // A positive sample count always gives an estimate, so `None` signals a library defect.
    .ok_or_else(|| DesignOptError::Numerical("the sphere validation drew no design".into()))?;
    let sphere_row = reference_comparison(
        "Sphere box (3 variables)",
        Some(sphere_box.volume()),
        Some(cube_volume),
        &estimate.labels.to_vec(),
        VALIDATION_SAMPLES,
        None,
    )?;
    say_reference_comparisons(&out, &[disk_row.clone(), sphere_row.clone()])?;

    // The projection counts exist only when the figures are drawn; otherwise the record is unavailable.
    let mut projection = unavailable();
    if out.folder().is_some() {
        let plot = scatter_svg(
            validation.view(),
            Some(&labels.is_acceptable.to_vec()),
            &FigureOptions {
                title: "Independent validation of the sampled solution box".into(),
                ..FigureOptions::default()
            },
            &AxesOptions::default(),
        )?;
        out.write_svg("box_validation.svg", &plot)?;
        out.write_svg(
            "sphere_box.svg",
            &sphere_scene(sphere_box, cube_half_width)?,
        )?;
        let history = box_run_history(&sphere)?;
        let views = sso_metric_views(
            &history,
            &SsoMetricOptions {
                // The measure view draws the volume of the largest cube.
                reference_measure: Some(cube_volume),
                reference_label: "largest all-good box".into(),
                ..Default::default()
            },
        )?;
        for view in &views {
            out.write_svg(&format!("sphere_metrics/{}.svg", view.name), &view.plot)?;
        }
        let (plot, good_counts) = sphere_projections(sphere_box, &sphere_domain, &mut sphere_rng)?;
        out.write_svg("sphere_projection.svg", &plot)?;
        projection = json!({
            "pairs": PROJECTION_PAIRS.map(|(i, j)| [i, j]),
            "sample_count": PROJECTION_SAMPLES,
            "bad_counts": good_counts.map(|good| PROJECTION_SAMPLES - good),
            "good_counts": good_counts,
        });
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if out.folder().is_some() {
        out.write_results(
            json!({
                "seed": SEED,
                "projection_samples": PROJECTION_SAMPLES,
                "validation_samples": VALIDATION_SAMPLES,
            }),
            json!({
                "disk": {
                    "search": box_search_record(&result)?,
                    "reference_half_width": number(std::f64::consts::FRAC_1_SQRT_2),
                    "farthest_corner_squared_radius": number(farthest_squared_radius),
                    "comparison": comparison_record(&disk_row),
                },
                "sphere": {
                    "search": box_search_record(&sphere)?,
                    "reference_box": bounds_record(&cube),
                    "comparison": comparison_record(&sphere_row),
                    "projection": projection,
                },
            }),
        )?;
    }
    out.finish()
}

/// Draw the 3-D view of the sphere part: the sphere of good designs, the returned box, the largest cube, and the
/// initial design.
///
/// Inputs: the returned box and the cube half-width. Output: the static SVG view with one legend above the scene and
/// one scale on the three axes, so the sphere stays round and the cube cubic. The sphere is green, the returned box
/// takes the first item color, and the cube (dashed) and the initial design take the neutral color, the color roles
/// of the figures. Errors: the input errors of the scene builders.
fn sphere_scene(
    sphere_box: &DesignBox,
    cube_half_width: f64,
) -> Result<designopt_plotting::SvgPlot> {
    let radius_axes = [
        [SPHERE_RADIUS, 0.0, 0.0],
        [0.0, SPHERE_RADIUS, 0.0],
        [0.0, 0.0, SPHERE_RADIUS],
    ];
    // 32 by 64 facets keep the outline of the sphere round at the export size.
    let mut scene = ellipsoid_scene([0.0; 3], radius_axes, 32, 64, &FieldLimits::default())?;
    for triangle in &mut scene.triangles {
        triangle.color = GOOD_COLOR;
        // Without the shading of DesignOptPy, a lower opacity leaves the sphere too pale.
        triangle.opacity = 0.25;
    }
    let returned = box_scene(
        &sphere_box.lower().to_vec(),
        &sphere_box.upper().to_vec(),
        None,
        &BoxSceneStyle {
            color: item_color(0),
            alpha: 0.25,
            // 1.8 points, the box edge of DesignOptPy.
            line_width: 2.5,
        },
    )?;
    let mut cube = box_scene(
        &[-cube_half_width; 3],
        &[cube_half_width; 3],
        None,
        &BoxSceneStyle {
            color: NEUTRAL_COLOR,
            alpha: 0.0,
            line_width: 1.2,
        },
    )?;
    // A guide, not data: the cube is drawn below the data and lighter behind the box center.
    for line in &mut cube.lines {
        line.pattern = LinePattern::Dashed;
        line.layer = LineLayer::Reference;
    }
    scene.lines.extend(returned.lines);
    scene.triangles.extend(returned.triangles);
    scene.lines.extend(cube.lines);
    // The outline of the sphere: in the orthographic view of the camera, the circle of radius 5 in the screen plane
    // through the center, in the edge tone of the sphere legend key.
    let camera = Camera3d {
        axis_labels: [variable_name(0), variable_name(1), variable_name(2)],
        ..Default::default()
    };
    let (azimuth, elevation) = (camera.azimuth.to_radians(), camera.elevation.to_radians());
    let horizontal = [-azimuth.sin(), azimuth.cos(), 0.0];
    let vertical = [
        -elevation.sin() * azimuth.cos(),
        -elevation.sin() * azimuth.sin(),
        elevation.cos(),
    ];
    let outline = |step: usize| {
        let angle = std::f64::consts::TAU * step as f64 / 128.0;
        [0, 1, 2].map(|axis| {
            SPHERE_RADIUS * (angle.cos() * horizontal[axis] + angle.sin() * vertical[axis])
        })
    };
    scene.lines.extend((0..128).map(|step| Line3d {
        points: [outline(step), outline(step + 1)],
        color: darker_color(GOOD_COLOR, 0.6),
        width: 1.0,
        pattern: LinePattern::Solid,
        opacity: 1.0,
        layer: LineLayer::Data,
    }));
    // The initial design is a neutral dot; the legend shows no count for this one point.
    scene.points.push(Point3d {
        position: [3.0, 0.0, 0.0],
        color: NEUTRAL_COLOR,
        radius: 4.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    });
    scene.legend = vec![
        SceneLegendEntry {
            label: "sphere of radius 5 (good inside)".into(),
            color: GOOD_COLOR,
            symbol: SceneSymbol::Surface,
            count: false,
        },
        SceneLegendEntry {
            label: "returned box".into(),
            color: item_color(0),
            symbol: SceneSymbol::Surface,
            count: false,
        },
        SceneLegendEntry {
            label: "largest cube in the sphere".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::DashedLine,
            count: false,
        },
        SceneLegendEntry {
            label: "initial design".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Point,
            count: false,
        },
    ];
    scene.axis_limits = Some([[-6.0, 6.0]; 3]);
    scene3d_svg(
        &scene,
        &camera,
        &FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full),
        &AxesOptions::default(),
    )
}

/// Draw the three coordinate-pair projections of the sphere box and count their good designs.
///
/// Inputs: the returned box, the design space, and the generator of the sphere search after the search. For each
/// pair `(i, j)` of [`PROJECTION_PAIRS`], the function draws [`PROJECTION_SAMPLES`] designs uniformly from the mixed
/// box with the design-space bounds on `i` and `j` and the box bounds on the hidden coordinate, and evaluates them.
/// A design is good when its deficit is at most zero; this problem has no physical feasibility requirement, so the
/// other designs are bad (a positive-infinity deficit would be a rejected design).
///
/// Output: one row of three square panels below one legend, and the good count of each pair. Errors: the errors of the sampler, the
/// model, and the renderer.
fn sphere_projections(
    sphere_box: &DesignBox,
    domain: &DesignBox,
    rng: &mut ChaCha8Rng,
) -> Result<(designopt_plotting::SvgPlot, [usize; 3])> {
    let mut points = Vec::new();
    let mut good = Vec::new();
    let mut rejected = Vec::new();
    let mut violated = Vec::new();
    let mut good_counts = [0; 3];
    for (pair, &(i, j)) in PROJECTION_PAIRS.iter().enumerate() {
        // The two drawn variables span the design space; the third is sampled inside the box.
        let mut lower = sphere_box.lower().to_owned();
        let mut upper = sphere_box.upper().to_owned();
        for axis in [i, j] {
            lower[axis] = domain.lower()[axis];
            upper[axis] = domain.upper()[axis];
        }
        let designs = sample_box(&DesignBox::new(lower, upper)?, PROJECTION_SAMPLES, rng)?;
        let deficits = sphere_distance(designs.view())?
            .performance_deficit()
            .column(0)
            .to_vec();
        let is_good: Vec<bool> = deficits.iter().map(|deficit| *deficit <= 0.0).collect();
        let model_rejected: Vec<bool> = deficits
            .iter()
            .map(|deficit| *deficit == f64::INFINITY)
            .collect();
        let violated_requirement: Vec<Option<usize>> = is_good
            .iter()
            .zip(&model_rejected)
            .map(|(good, rejected)| (!good && !rejected).then_some(0))
            .collect();
        good_counts[pair] = is_good.iter().filter(|good| **good).count();
        points.push(designs.select(Axis(1), &[i, j]));
        good.push(is_good);
        rejected.push(model_rejected);
        violated.push(violated_requirement);
    }
    let feasible = vec![true; PROJECTION_SAMPLES];
    let panels: Vec<ProjectionData<'_>> = PROJECTION_PAIRS
        .iter()
        .enumerate()
        .map(|(pair, &(i, j))| ProjectionData {
            points: points[pair].view(),
            is_good: &good[pair],
            is_physically_feasible: &feasible,
            model_rejected: &rejected[pair],
            violated_requirement: &violated[pair],
            design_lower: [domain.lower()[i], domain.lower()[j]],
            design_upper: [domain.upper()[i], domain.upper()[j]],
            box_lower: [sphere_box.lower()[i], sphere_box.lower()[j]],
            box_upper: [sphere_box.upper()[i], sphere_box.upper()[j]],
            physical_feasibility_required: false,
        })
        .collect();
    let labels: Vec<[String; 2]> = PROJECTION_PAIRS
        .iter()
        .map(|&(i, j)| [variable_name(i), variable_name(j)])
        .collect();
    // One row of three square panels below one legend, as the DesignOptPy figure draws them.
    let width = 1020;
    let plot = ProjectionData::grid_svg(
        &panels,
        &labels,
        3,
        &format!(
            "{PROJECTION_SAMPLES} samples per panel; other variables sampled inside the solution box"
        ),
        &ProjectionStyle {
            // The only performance requirement, named by what a bad design does.
            requirement_labels: vec!["bad design: distance from the origin above 5".into()],
            ..ProjectionStyle::default()
        },
        &FigureOptions {
            width,
            height: nearest_shape_height(width, 450.0),
            ..Default::default()
        },
    )?;
    Ok((plot, good_counts))
}
