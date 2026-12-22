//! See how covariance changes the directions sampled by an evolution strategy.
//!
//! The covariance matrix adaptation evolution strategy (CMA-ES) ranks samples by
//! `f(x) = (x1 + x2/2)^2 + 36 (x2 - x1/2)^2`. Both squares vanish at the origin.
//! The objective rises slowly along the line x2 = x1/2 and steeply across it.
//! Full covariance can rotate the sampling ellipse along this valley. Diagonal covariance
//! learns only the coordinate variances. It costs less per sample but cannot rotate.
//!
//! Both runs use the same starting point and random seed. Each panel shows the offspring
//! and the Gaussian that generated them, before reflection at the bounds. Its ellipse
//! extends one standard deviation along each principal axis. Samples can lie outside it.
//! The history stores the starting mean in design coordinates and the covariance C in
//! normalized coordinates. For the diagonal matrix D of box widths, the covariance in
//! design coordinates is `sigma^2 D C D`. The updated distribution would describe the
//! next generation. This snapshot does not establish which run converges faster.
//!
//! Run `cargo run -p designopt-examples --bin cma_covariance` from `designoptrs`.
//! The run saves `cma_covariance.svg` and opens the figure index. Use `--no-show` to
//! suppress the window or `--no-save` to check the distributions without saving.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::population::{
    CovarianceMatrixAdaptationOptions, CovarianceMode, PopulationDetails,
    covariance_matrix_adaptation,
};
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const GENERATION: usize = 12;

/// One Gaussian in design coordinates and its observed offspring.
struct Sample {
    mean: Array1<f64>,
    radii: [f64; 2],
    angle: f64,
    offspring: Array2<f64>,
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare full and diagonal CMA-ES sampling in a tilted valley.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-4., -3.], array![4., 3.])?;
    let valley_angle = 0.5_f64.atan().to_degrees();
    say!(
        out,
        "The valley rises at {valley_angle:.1} degrees from the first coordinate axis."
    );
    let full = sample(&bounds, CovarianceMode::Full, &out)?;
    let diagonal = sample(&bounds, CovarianceMode::Diagonal, &out)?;
    if (full.angle - valley_angle).abs() >= valley_angle || diagonal.angle % 90. != 0. {
        return Err(DesignOptError::Numerical(
            "The full ellipse must align more closely with the valley than either coordinate axis."
                .into(),
        ));
    }
    if out.folder().is_some() {
        out.write_svg(
            "cma_covariance.svg",
            &comparison(&full, &diagonal, valley_angle),
        )?;
    }
    out.finish()
}

/// Recover the distribution that generated the last population of a seeded run.
fn sample(bounds: &DesignBox, mode: CovarianceMode, out: &RunOutput) -> Result<Sample> {
    let quadratic =
        |x: ArrayView1<'_, f64>| (x[0] + x[1] / 2.).powi(2) + 36. * (x[1] - x[0] / 2.).powi(2);
    let options = CovarianceMatrixAdaptationOptions {
        covariance: mode,
        max_iterations: GENERATION,
        population_size: Some(12),
        initial_step_size: 0.16,
        ..Default::default()
    };
    let mut result = covariance_matrix_adaptation(
        &mut |x: ArrayView1<'_, f64>| Ok(quadratic(x)),
        bounds,
        array![1., 0.5].view(),
        &mut ChaCha8Rng::seed_from_u64(91),
        &options,
        None,
    )?;
    let record = result
        .history
        .pop()
        .filter(|row| row.iteration == GENERATION)
        .ok_or_else(|| DesignOptError::Numerical(format!("{} stopped early.", mode.as_str())))?;
    let Some(PopulationDetails::CovarianceMatrixAdaptation {
        starting_mean,
        starting_covariance,
        starting_step_size,
        ..
    }) = record.details
    else {
        return Err(DesignOptError::Numerical(
            "Missing sampling distribution.".into(),
        ));
    };
    let offspring = record
        .population
        .ok_or_else(|| DesignOptError::Numerical("Missing offspring.".into()))?
        .points;
    let Some(point) = result.point else {
        return Err(DesignOptError::Numerical("Missing incumbent.".into()));
    };
    let value = quadratic(point.view());
    if result.objective_value != Some(value) {
        return Err(DesignOptError::Numerical(
            "Inconsistent objective value.".into(),
        ));
    }

    // Diagonal mode stores just the variances, in coordinate order.
    let c = starting_covariance;
    let (a, b, d) = match mode {
        CovarianceMode::Full => (c[[0, 0]], c[[0, 1]], c[[1, 1]]),
        CovarianceMode::Diagonal => (c[0], 0., c[1]),
    };
    let scale = bounds.lengths() * starting_step_size;
    let xx = a * scale[0].powi(2);
    let xy = b * scale[0] * scale[1];
    let yy = d * scale[1].powi(2);
    // The eigenvalues of this symmetric two-by-two matrix are the squared radii.
    let gap = (xx - yy).hypot(2. * xy);
    let radii = [((xx + yy + gap) / 2.).sqrt(), ((xx + yy - gap) / 2.).sqrt()];
    let angle = 0.5 * (2. * xy).atan2(xx - yy).to_degrees();
    if radii.iter().any(|r| !r.is_finite() || *r <= 0.) || !angle.is_finite() {
        return Err(DesignOptError::Numerical(
            "Invalid sampling ellipse.".into(),
        ));
    }
    say!(
        out,
        "{} covariance at the start of generation {GENERATION}",
        mode.as_str()
    );
    say!(
        out,
        "  Mean {starting_mean:.5} and covariance [[{xx:.6}, {xy:.6}], [{xy:.6}, {yy:.6}]] in design coordinates"
    );
    say!(
        out,
        "  Long axis at {angle:.1} degrees. Best value after sampling is {value:.6} ({}).",
        result.status.status().as_str()
    );
    Ok(Sample {
        mean: starting_mean,
        radii,
        angle,
        offspring,
    })
}

/// Place both distributions over identical analytic contours with equal units on both axes.
fn comparison(full: &Sample, diagonal: &Sample, valley_angle: f64) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    // Match the scale of the panels and leave room for every offspring and both ellipses.
    let mut extent = 0_f64;
    for sample in [full, diagonal] {
        for row in sample.offspring.rows() {
            extent = extent.max(row[0].abs()).max(row[1].abs() * 4. / 3.);
        }
        extent = extent
            .max(sample.mean[0].abs() + sample.radii[0])
            .max((sample.mean[1].abs() + sample.radii[0]) * 4. / 3.);
    }
    let step = (extent * 10.).ceil() / 20.;
    let scale = 72. / step;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420">
<title>CMA-ES sampling in a tilted valley</title>
<desc>Full covariance turns the ellipse toward the valley. Diagonal covariance keeps it aligned with the coordinate axes.</desc>
<rect width="800" height="420" fill="white"/>
<defs><clipPath id="frame"><rect x="-160" y="-120" width="320" height="240"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14">
<text x="400" y="25" font-size="19">Full CMA-ES covariance can rotate with the {valley_angle:.1}° valley</text>"##
    );
    for (sample, heading, left) in [
        (full, "Full covariance", 221),
        (diagonal, "Diagonal covariance", 619),
    ] {
        let [rx, ry] = sample.radii.map(|r| r * scale);
        let (cx, cy) = (sample.mean[0] * scale, -sample.mean[1] * scale);
        let angle = sample.angle;
        write!(
            svg,
            r##"<g transform="translate({left} 207)">
<text y="-149" font-size="17">{heading}</text>
<text y="-129" fill="#273240">Generation {GENERATION} long axis at {angle:.1}°</text>
<g clip-path="url(#frame)" stroke="#738296" stroke-width="1" fill="none">"##
        )
        .unwrap();
        // The directions (1, 1/2) and (-1/2, 1) are perpendicular. For a fixed
        // objective value, the two radii have ratio sqrt(36) = 6.
        for radius in [51., 96., 157., 247., 377., 555., 802., 1140.] {
            write!(
                svg,
                r#"<ellipse rx="{radius}" ry="{}" transform="rotate({})"/>"#,
                radius / 6.,
                -valley_angle
            )
            .unwrap();
        }
        write!(svg,r##"</g>
<rect x="-160" y="-120" width="320" height="240" fill="none" stroke="#b9c4d2"/>
<ellipse rx="{rx:.3}" ry="{ry:.3}" transform="translate({cx:.3} {cy:.3}) rotate({})" stroke="{blue}" stroke-width="2.8" fill="{blue}" fill-opacity="0.10"/>
<g fill="{purple}" stroke="white" stroke-width="1.2">"##,-angle).unwrap();
        for row in sample.offspring.rows() {
            write!(
                svg,
                r#"<circle cx="{:.3}" cy="{:.3}" r="4.3"/>"#,
                scale * row[0],
                -scale * row[1]
            )
            .unwrap();
        }
        write!(svg,r##"</g><path transform="translate({cx:.3} {cy:.3})" d="M-5 -5L5 5M-5 5L5 -5" stroke="#182c47" stroke-width="3"/>"##).unwrap();
        for tick in -2..=2 {
            let value = f64::from(tick) * step;
            write!(svg, r#"<text x="{}" y="140">{value:.2}</text>"#, 72 * tick).unwrap();
            if (-1..=1).contains(&tick) {
                write!(
                    svg,
                    r#"<text x="-168" y="{}" text-anchor="end">{value:.2}</text>"#,
                    5 - 72 * tick
                )
                .unwrap();
            }
        }
        svg.push_str(r#"<text y="161" font-size="15">Design variable x<tspan dy="3" font-size="12">1</tspan></text>
<text x="-186" y="-129" font-size="15">x<tspan dy="3" font-size="12">2</tspan></text></g>"#);
    }
    write!(svg,r##"<g text-anchor="start" font-size="15">
<path d="M80 395h26" stroke="{blue}" stroke-width="2.8"/><text x="114" y="400">Sampling ellipse (1σ)</text>
<path d="M286 390l10 10M286 400l10 -10" stroke="#182c47" stroke-width="3"/><text x="305" y="400">Sampling mean</text>
<circle cx="451" cy="395" r="4.3" fill="{purple}"/><text x="464" y="400">Offspring</text>
<path d="M563 395h26" stroke="#738296"/><text x="597" y="400">Objective contours</text>
</g></g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: full.offspring.nrows() + diagonal.offspring.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
