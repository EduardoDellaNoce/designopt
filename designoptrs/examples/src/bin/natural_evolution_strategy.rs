//! See how one set of rank weights changes two Gaussian sampling distributions.
//!
//! The cost `(x + 0.75*y)^2 + 25*(y - 0.75*x)^2` rises slowly along y = 0.75x
//! and steeply across it. Both natural evolution strategies start at (0, 1)
//! with a standard deviation of one along each axis.
//!
//! Each number in the left panel is a rank weight, also called a utility.
//! The least costly sample gets the largest positive weight. A negative weight
//! pushes the mean away from a sample. The weights sum to zero. Both methods
//! add the same weighted sum of sample offsets to the old mean. This mean is
//! a distribution parameter and can differ from every evaluated point.
//!
//! The right panel shows the distributions that generate the next samples.
//! Exponential natural evolution strategy (xNES) uses weighted products of
//! the two standard normal coordinates to learn a correlation. Separable
//! natural evolution strategy (SNES) uses only the squared coordinates.
//! Its ellipse stays aligned with the axes. Each ellipse shows one standard
//! deviation along the principal axes before reflection at the bounds.
//! See [`mod@designopt_point::population::natural_evolution_strategy`] for the update.
//!
//! Which distribution brings the best observation closer to the origin?
//! Run `cargo run -p designopt-examples --bin natural_evolution_strategy` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::population::{
    FeasiblePopulationIteration, FeasiblePopulationResult, NaturalEvolutionCovariance,
    NaturalEvolutionStrategyIteration, NaturalEvolutionStrategyOptions, PopulationDetails,
    PopulationProblem, natural_evolution_strategy,
};
use ndarray::{Array1, Array2, ArrayView1, Ix1, Ix2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Read the free-coordinate evidence of a complete generation.
fn update(record: &FeasiblePopulationIteration) -> &NaturalEvolutionStrategyIteration {
    let Some(PopulationDetails::NaturalEvolutionStrategy(details)) = &record.details else {
        unreachable!("retained natural evolution strategy evidence")
    };
    details
}

/// Distribution in physical coordinates at the start of one generation.
struct Gaussian {
    mean: Array1<f64>,
    factor: Array2<f64>,
}

/// Allow rounding when converting normalized steps back to design coordinates.
fn agrees(a: &Array1<f64>, b: &Array1<f64>) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12)
}

/// Recover the distribution from the normalized record and check all samples.
fn distribution(bounds: &DesignBox, record: &FeasiblePopulationIteration) -> Result<Gaussian> {
    let details = update(record);
    let widths = bounds.lengths();
    let mean = bounds.lower() + &(&widths * &details.starting_mean);
    let shape = details.starting_shape_factor.view();
    let mut factor = if shape.ndim() == 1 {
        Array2::from_diag(
            &shape
                .into_dimensionality::<Ix1>()
                .expect("separable factor"),
        )
    } else {
        shape
            .into_dimensionality::<Ix2>()
            .expect("full factor")
            .to_owned()
    };
    for (mut row, width) in factor.rows_mut().into_iter().zip(widths) {
        row *= width * details.starting_step_size;
    }
    // The chosen samples lie inside the box without reflection.
    let rows = record.population.as_ref().expect("retained samples");
    for (sample, draw) in rows.iter().zip(details.natural_samples.rows()) {
        let expected = &mean + &factor.dot(&draw);
        if !agrees(&sample.point, &expected) {
            return Err(DesignOptError::Numerical(
                "The sampling factor must reproduce every design.".into(),
            ));
        }
    }
    Ok(Gaussian { mean, factor })
}

/// Compare both distributions after an update from the same weighted samples.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare two natural evolution strategies on a tilted quadratic.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-5., -5.], array![5., 5.])?;
    let generations = |bounds: &DesignBox,
                       covariance: NaturalEvolutionCovariance|
     -> Result<FeasiblePopulationResult> {
        let mut objective = |x: ArrayView1<'_, f64>| {
            Ok((x[0] + 0.75 * x[1]).powi(2) + 25.0 * (x[1] - 0.75 * x[0]).powi(2))
        };
        let options = NaturalEvolutionStrategyOptions {
            covariance,
            population_size: Some(8),
            max_iterations: 50,
            initial_step_size: 0.1,
            ..Default::default()
        };
        natural_evolution_strategy(
            &mut PopulationProblem::new(&mut objective, bounds),
            Some(array![[0., 1.]].view()),
            &mut ChaCha8Rng::seed_from_u64(692),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )
    };
    let result = generations(&bounds, NaturalEvolutionCovariance::Full)?;
    let separable = generations(&bounds, NaturalEvolutionCovariance::Separable)?;
    explain_steps(&out, &bounds, &result, &separable)?;

    show_domain(
        &out,
        "Natural evolution strategy",
        &result,
        |x| (x[0] + 0.75 * x[1]).powi(2) + 25. * (x[1] - 0.75 * x[0]).powi(2),
        0.,
        None,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &DesignBox,
    result: &FeasiblePopulationResult,
    separable: &FeasiblePopulationResult,
) -> Result<()> {
    let [first, full_next, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Missing full covariance generations.".into(),
        ));
    };
    let [comparison, separate_next, ..] = separable.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Missing separable generations.".into(),
        ));
    };
    let start = distribution(bounds, first)?;
    let full = distribution(bounds, full_next)?;
    let separate = distribution(bounds, separate_next)?;
    let weights = &update(first).utilities;
    let rows = first.population.as_ref().expect("retained samples");
    let other = comparison.population.as_ref().expect("retained samples");
    if *weights != update(comparison).utilities
        || rows.iter().zip(other).any(|(a, b)| a.point != b.point)
    {
        return Err(DesignOptError::Numerical(
            "Both runs must share the first samples and rank weights.".into(),
        ));
    }
    let mut mean = start.mean.clone();
    for (sample, &weight) in rows.iter().zip(weights) {
        mean.scaled_add(weight, &(&sample.point - &start.mean));
    }
    if !agrees(&mean, &full.mean) || !agrees(&mean, &separate.mean) {
        return Err(DesignOptError::Numerical(
            "The weighted offsets must reproduce both updated means.".into(),
        ));
    }
    say!(
        out,
        "Both sampling means move from {} to {:.4}.",
        start.mean,
        mean
    );
    for (label, gaussian) in [("Full", &full), ("Separable", &separate)] {
        say!(out, "{label} covariance for generation 2");
        say!(out, "{:.4}", gaussian.factor.dot(&gaussian.factor.t()));
    }
    if out.folder().is_some() {
        out.write_svg(
            "natural_evolution_strategy.svg",
            &draw(first, &start, &full, &separate),
        )?;
    }
    say!(
        out,
        "Final best costs for full and separable covariance are {:.4e} and {:.4e}.",
        result.objective_value.expect("finite objective"),
        separable.objective_value.expect("finite objective")
    );
    Ok(())
}

/// Transform a unit circle by the sampled distribution factor in the second panel.
fn ellipse(svg: &mut String, gaussian: &Gaussian, style: &str) {
    write!(svg, r#"<polygon {style} points=""#).unwrap();
    for i in 0..180 {
        let (sin, cos) = (std::f64::consts::TAU * f64::from(i) / 180.).sin_cos();
        let point = &gaussian.mean + &gaussian.factor.dot(&array![cos, sin]);
        write!(
            svg,
            "{:.2},{:.2} ",
            762. + 90. * point[0],
            386. - 90. * point[1]
        )
        .unwrap();
    }
    svg.push_str("\"/>");
}

/// Plot equal physical scales and show the signed weight of each first-generation sample.
fn draw(
    first: &FeasiblePopulationIteration,
    start: &Gaussian,
    full: &Gaussian,
    separate: &Gaussian,
) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let ink = "#12283d";
    let gray = "#465d75";
    let blue = hex(item_color(0));
    let dark_blue = hex(darker_color(item_color(0), 0.72));
    let purple = hex(item_color(3));
    let title = "How natural evolution strategies adapt Gaussian sampling";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="712" viewBox="0 0 1024 712">
<title>{title}</title>
<desc>Eight weighted samples move two Gaussian means to the same point. Only the full covariance ellipse tilts toward the valley.</desc>
<rect width="1024" height="712" fill="white"/>
<defs><clipPath id="window"><rect x="-211.5" y="-256.5" width="423" height="423"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="512" y="38" font-size="27">{title}</text>
<text x="512" y="71" font-size="19" fill="{gray}">Shared samples and weights shift both means equally here. Only the exponential form (xNES) can tilt the ellipse.</text>"##
    );
    for (origin, heading) in [
        (272, "Rank weights in generation 1"),
        (762, "Sampling ellipses for generation 2"),
    ] {
        write!(
            svg,
            r##"<g transform="translate({origin} 386)">
<text y="-276" font-size="21">{heading}</text>
<rect x="-211.5" y="-256.5" width="423" height="423" fill="none" stroke="#cdd5de"/>
<g clip-path="url(#window)" stroke="#b8c5d1" stroke-width="1.25" fill="none">"##
        )
        .unwrap();
        // The two orthogonal linear forms both have norm 1.25.
        // A contour extends five times farther along the valley than across it.
        for cost in [1.0_f64, 4., 12., 35., 75., 140., 240.] {
            let radius = 90. * cost.sqrt() / 1.25;
            write!(
                svg,
                r#"<ellipse rx="{radius}" ry="{}" transform="rotate({})"/>"#,
                radius / 5.,
                -0.75_f64.atan().to_degrees()
            )
            .unwrap();
        }
        svg.push_str("</g>");
        for tick in -2..=2 {
            let label = tick.to_string().replace('-', "−");
            write!(svg, r#"<text x="{}" y="190">{label}</text>"#, 90 * tick).unwrap();
            if tick >= -1 {
                write!(
                    svg,
                    r#"<text x="-224" y="{}" text-anchor="end">{label}</text>"#,
                    6 - 90 * tick
                )
                .unwrap();
            }
        }
        svg.push_str(r#"<text y="217" font-style="italic">x</text><text x="-251" y="-39" font-style="italic">y</text></g>"#);
    }
    let sx = 272. + 90. * start.mean[0];
    let sy = 386. - 90. * start.mean[1];
    write!(svg,r#"<circle cx="{sx}" cy="{sy}" r="{}" fill="none" stroke="{gray}" stroke-width="2.5" stroke-dasharray="3 5"/>
<path d="M337 234L373 195" stroke="{gray}" stroke-width="1.5"/>
<path d="M272 263V284" stroke="{ink}" stroke-width="1.5"/>
<g stroke="white" stroke-width="4" paint-order="stroke" stroke-linejoin="round">
<text x="401" y="163" fill="{gray}">Initial sampling<tspan x="401" dy="23">circle</tspan></text>
<text x="282" y="255">Initial mean</text></g>"#,90.*start.factor[[0,0]]).unwrap();
    let rows = first.population.as_ref().expect("retained samples");
    let weights = &update(first).utilities;
    let mut ranked: Vec<_> = rows
        .iter()
        .zip(weights)
        .map(|(sample, &weight)| {
            (
                sample.objective_value.expect("finite quadratic cost"),
                weight,
            )
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (best_cost, best_weight) = ranked[0];
    let (next_cost, next_weight) = ranked[1];
    // Keep the labels clear of the starting circle for this fixed sample.
    let offsets = [
        (-44, 6, ""),
        (-76, -6, "M-42 -11L-12 -3"),
        (-42, 6, ""),
        (-54, 35, "M-8 5L-33 18"),
        (52, -12, "M9 -7L16 -13"),
        (-12, -18, ""),
        (38, 6, ""),
        (-76, -6, "M-42 -11L-12 -3"),
    ];
    for ((sample, &weight), (dx, dy, leader)) in rows.iter().zip(weights).zip(offsets) {
        let x = 272. + 90. * sample.point[0];
        let y = 386. - 90. * sample.point[1];
        let color = if weight > 0. { &dark_blue } else { gray };
        write!(svg, r#"<g transform="translate({x} {y})">"#).unwrap();
        if !leader.is_empty() {
            write!(
                svg,
                r#"<path d="{leader}" stroke="{color}" stroke-width="1.5"/>"#
            )
            .unwrap();
        }
        if weight > 0. {
            write!(
                svg,
                r#"<circle r="7" fill="{color}" stroke="white" stroke-width="2"/>"#
            )
            .unwrap();
        } else {
            write!(
                svg,
                r#"<path d="M-7 -6H7L0 7Z" fill="white" stroke="{color}" stroke-width="2.3"/>"#
            )
            .unwrap();
        }
        let signed = format!("{weight:+.3}").replace('-', "−");
        write!(svg,r#"<text x="{dx}" y="{dy}" fill="{color}" stroke="white" stroke-width="10" stroke-linejoin="round" paint-order="stroke">{signed}</text></g>"#).unwrap();
    }
    ellipse(
        &mut svg,
        full,
        &format!(r#"fill="{blue}" fill-opacity="0.09" stroke="{blue}" stroke-width="3.5""#),
    );
    ellipse(
        &mut svg,
        separate,
        &format!(r#"fill="none" stroke="{purple}" stroke-width="3.3" stroke-dasharray="11 6""#),
    );
    let mx = 762. + 90. * full.mean[0];
    let my = 386. - 90. * full.mean[1];
    let dx = mx - (sx + 490.);
    let dy = my - sy;
    let angle = dy.atan2(dx).to_degrees();
    let length = dx.hypot(dy) - 10.;
    for x in [sx, sx + 490.] {
        write!(svg,r#"<path transform="translate({x} {sy})" d="M-7 -7L7 7M7 -7L-7 7" stroke="{ink}" stroke-width="5"/>"#).unwrap();
    }
    let peak = full.factor.row(1);
    let full_tip = &full.mean + &full.factor.dot(&(&peak / peak.dot(&peak).sqrt()));
    let fx = 762. + 90. * full_tip[0];
    let fy = 386. - 90. * full_tip[1];
    let tx = mx + 90. * separate.factor[[0, 0]] * std::f64::consts::FRAC_1_SQRT_2;
    let ty = my + 90. * separate.factor[[1, 1]] * std::f64::consts::FRAC_1_SQRT_2;
    write!(svg,r#"<g transform="translate({} {sy}) rotate({angle})">
<path d="M11 0H{length}" stroke="{ink}" stroke-width="3"/>
<path transform="translate({length} 0)" d="M0 0L-13 6V-6Z"/></g>
<path transform="translate({mx} {my})" d="M0 -10L10 0L0 10L-10 0Z" stroke="white" stroke-width="2"/>
<path d="M{fx} {fy}L888 217" stroke="{dark_blue}" stroke-width="2"/>
<path d="M{tx} {ty}L894 486" stroke="{purple}" stroke-width="2"/>
<path d="M749 294L690 262M{mx} {}V411" stroke="{ink}" stroke-width="1.5"/>
<g stroke="white" stroke-width="4" paint-order="stroke" stroke-linejoin="round">
<text x="660" y="249">Initial mean</text>
<text x="{mx}" y="429">New mean</text>
<text x="862" y="179" fill="{dark_blue}" font-size="20">Exponential (xNES)<tspan x="862" dy="24">Full covariance</tspan></text>
<text x="875" y="512" fill="{purple}" font-size="20">Separable (SNES)<tspan x="875" dy="24">Axis-aligned scales</tspan></text></g>
<g fill="{gray}">
<text x="512" y="640">Only cost rank sets the weights. The two lowest costs, {best_cost:.2} and {next_cost:.2}, earn {best_weight:+.3} and {next_weight:+.3}.</text>
<text x="512" y="666">Ranks 5–8 each get −0.125. Positive weights pull the mean toward a sample. Negative weights push it away.</text>
<text x="512" y="692">Gray contours show equal cost. Ellipse radii show one standard deviation along each principal axis.</text>
</g></g></svg>"#,sx+490.,my+11.).unwrap();
    SvgPlot {
        svg,
        plotted: rows.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
