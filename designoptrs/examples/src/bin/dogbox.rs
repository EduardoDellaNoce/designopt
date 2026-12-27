//! See why a dogbox step can turn at a bound and keep going.
//!
//! The residuals are `x1 - 2` and `2 x1 + 4 x2 - 4`. Their half sum of
//! squares is a coupled quadratic. The linear residual model is exact.
//!
//! From the origin the negative gradient points up and right. The upper
//! bound on x2 cuts this ray before its minimum, the Cauchy point.
//! Turning toward the Gauss-Newton point (2, 0) moves back inside the
//! feasible box. The trust radius then limits x1. The bend comes from the
//! model. Only the endpoint needs a new residual evaluation.
//! See [`designopt_point::dogbox`] for the acceptance and radius rules.
//!
//! Which coordinate stops each leg? Compare `decision.svg` with `progress.svg`.
//! Run `cargo run -p designopt-examples --bin dogbox` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::dogbox::{DogboxIteration, DogboxOptions, dogbox};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{Array1, ArrayView1, array};

/// Check the first dogleg against the two faces and the solution against the model minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Follow the first dogbox step between a design bound and a trust limit.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-0.7, -0.85], array![2.4, 0.64])?;
    let matrix = array![[1., 0.], [2., 4.]];
    let result = dogbox(
        &mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) - array![2., 4.]),
        array![0., 0.].view(),
        Some(&bounds),
        &DogboxOptions {
            initial_radius: 1.4,
            ..Default::default()
        },
        Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
        None,
    )?;
    explain_steps(&out, &bounds, &result)?;

    let residual = matrix.dot(&result.point) - array![2., 4.];
    say!(
        out,
        "{} after {} trials and {} residual evaluations. Residuals {residual:.4}",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    let directions: Vec<_> = result
        .history
        .iter()
        .map(|trial| {
            trial
                .search_direction
                .as_ref()
                .expect("retained direction")
                .view()
        })
        .collect();
    if out.diagnostics() {
        for trial in &result.history {
            say!(
                out,
                "Trial {}   radius {:.5}   point {:.6}   cost {:.5e}   accepted {}",
                trial.iteration,
                trial.trust_radius,
                trial.trial_point,
                trial.trial_objective,
                trial.step_accepted
            );
        }
    }
    show_path(
        &out,
        "Dogbox",
        &result.trajectory(),
        &bounds,
        |x| {
            let residual = matrix.dot(&x) - array![2., 4.];
            0.5 * residual.dot(&residual)
        },
        &directions,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    result: &designopt_point::least_squares::LeastSquaresResult<DogboxIteration>,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(format!("No dogbox trial. {}", result.message)))?;
    let jacobian = first.jacobian.as_ref().expect("retained Jacobian");
    let direction = -first.gradient.as_ref().expect("retained gradient");
    // Minimize ||r + t J d||² on the ray. Compare its minimizer with the upper bound on x2.
    let change = jacobian.dot(&direction);
    let minimum = direction.dot(&direction) / change.dot(&change);
    let face = bounds.upper()[1] / direction[1];
    let bend = face * direction;

    // Solve the two triangular equations J p = -r from the origin.
    let x1 = -first.residuals[0] / jacobian[[0, 0]];
    let x2 = (-first.residuals[1] - jacobian[[1, 0]] * x1) / jacobian[[1, 1]];
    let target = array![x1, x2];
    let fraction = (first.trust_radius - bend[0]) / (target[0] - bend[0]);
    let expected = &bend + fraction * (&target - &bend);
    if !(first.step_accepted
        && first.counts.objective == 2
        && face > 0.0
        && face < minimum
        && bend.iter().all(|v| v.abs() < first.trust_radius)
        && bounds.contains(bend.view())
        && fraction > 0.0
        && fraction < 1.0
        && (&first.trial_point - &expected)
            .iter()
            .all(|d| d.abs() < 1e-12)
        && (first.agreement_ratio - 1.0).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "Expected one new evaluation after turning at the x2 bound and reaching the x1 trust limit.".into(),
        ));
    }
    let error = (result.point[0] - x1).hypot(result.point[1] - x2);
    if !result.success || !error.is_finite() || error >= 1e-12 {
        return Err(DesignOptError::Numerical(
            "Dogbox did not reach the quadratic minimum.".into(),
        ));
    }
    say!(
        out,
        "The upper bound on x2 cuts the first leg at {bend:.2}."
    );
    say!(
        out,
        "The next leg covers {:.1}% of the way to {target:.2}.",
        100.0 * fraction
    );
    say!(
        out,
        "Dogbox accepts {:.2}. The cost falls by {:.4}.",
        first.trial_point,
        first.actual_reduction
    );
    say!(
        out,
        "After {} trials the distance to the minimum is {error:.2e}.",
        result.n_iterations
    );
    out.write_svg("decision.svg", &dogbox_svg(first, bounds, &bend, &target))?;
    Ok(())
}

/// Draw the intersection in design coordinates with equal scales on both axes.
fn dogbox_svg(
    first: &DogboxIteration,
    bounds: &PointBounds,
    bend: &Array1<f64>,
    target: &Array1<f64>,
) -> SvgPlot {
    let start = &first.starting_point;
    let end = &first.trial_point;
    let radius = first.trust_radius;
    let scale = 186.0;
    let x = |v: f64| 377.0 + scale * v;
    let y = |v: f64| 400.0 - scale * v;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let (sx, sy) = point(start);
    let (bx, by) = point(bend);
    let (ex, ey) = point(end);
    let (tx, ty) = point(target);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let blue_text = hex(darker_color(item_color(0), 0.8));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let good_text = hex(darker_color(GOOD_COLOR, 0.75));
    let ink = "#12283d";
    let title = "Dogbox can turn at a bound and keep going";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="760" viewBox="0 0 900 760">
<title>{title}</title>
<desc>The shaded intersection contains both legs. The open circle marks the bend at the upper design bound. The green diamond marks the accepted trial at the trust limit.</desc>
<rect width="900" height="760" fill="white"/>
<defs><clipPath id="plot"><rect x="73" y="82" width="801" height="607"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="33" font-size="25">{title}</text>
<text x="450" y="62" fill="#354861">Gray contours show the cost. Dogbox tests only the endpoint of the two legs.</text>"##
    );

    let trust_lower = start - radius;
    let trust_upper = start + radius;
    let rectangle = |lo: &Array1<f64>, hi: &Array1<f64>| {
        format!(
            r#"x="{}" y="{}" width="{}" height="{}""#,
            x(lo[0]),
            y(hi[1]),
            scale * (hi[0] - lo[0]),
            scale * (hi[1] - lo[1])
        )
    };
    let trust = rectangle(&trust_lower, &trust_upper);
    let feasible = rectangle(bounds.lower(), bounds.upper());
    let allowed = rectangle(
        &Array1::from_shape_fn(2, |i| trust_lower[i].max(bounds.lower()[i])),
        &Array1::from_shape_fn(2, |i| trust_upper[i].min(bounds.upper()[i])),
    );
    write!(
        svg,
        r##"<rect {allowed} fill="#dcecf8"/>
<g clip-path="url(#plot)" fill="none" stroke="#abbacd" stroke-width="1.2">"##
    )
    .unwrap();
    // A residual circle at cost c has radius sqrt(2c). Solve J dx = r on that circle.
    let j = first.jacobian.as_ref().expect("retained Jacobian");
    for cost in [0.1_f64, 0.5, 1.5, 4.0, 10.0, 20.0, 35.0, 55.0] {
        let r = (2.0 * cost).sqrt();
        svg.push_str(r#"<polygon points=""#);
        for k in 0..360 {
            let (sin, cos) = f64::from(k).to_radians().sin_cos();
            let dx = r * cos / j[[0, 0]];
            let dy = (r * sin - j[[1, 0]] * dx) / j[[1, 1]];
            write!(svg, "{:.2},{:.2} ", x(target[0] + dx), y(target[1] + dy)).unwrap();
        }
        svg.push_str(r#""/>"#);
    }

    let angle = (ey - by).atan2(ex - bx).to_degrees();
    let length = (ey - by).hypot(ex - bx);
    write!(svg, r##"</g>
<rect {trust} fill="none" stroke="{blue}" stroke-width="3"/>
<rect {feasible} fill="none" stroke="#925613" stroke-width="3" stroke-dasharray="10 6"/>
<path d="M{ex} {ey}L{tx} {ty}" stroke="#526174" stroke-width="2.5" stroke-dasharray="7 5"/>
<path d="M{sx} {sy}L{bx} {by}" stroke="{purple}" stroke-width="4" fill="none"/>
<path transform="translate({ex} {ey}) rotate({angle})" d="M-{length} 0H-17" stroke="{purple}" stroke-width="4"/>
<path transform="translate({ex} {ey}) rotate({angle})" d="M-7 0L-24 -7V7Z" fill="{purple}"/>
<circle cx="{sx}" cy="{sy}" r="7" fill="{ink}" stroke="white" stroke-width="2"/>
<circle cx="{bx}" cy="{by}" r="7" fill="white" stroke="{purple}" stroke-width="3"/>
<path transform="translate({ex} {ey})" d="M0 -10L10 0L0 10L-10 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<path transform="translate({tx} {ty})" d="M-7 -7L7 7M-7 7L7 -7" stroke="{ink}" stroke-width="5"/>
<rect x="281" y="103" width="192" height="26" fill="white"/>
<rect x="333" y="217" width="236" height="48" fill="white"/>
<rect x="646" y="455" width="170" height="53" fill="white"/>
<g stroke="white" stroke-width="5" stroke-linejoin="round" paint-order="stroke">
<text x="377" y="123" fill="{blue_text}">Trust box (radius {radius})</text>
<text x="736" y="590" fill="#854709">Design bounds</text>
<text x="442" y="515">Allowed steps</text>
<text x="336" y="313" fill="{purple}">Negative<tspan x="336" dy="21">gradient</tspan><tspan x="336" dy="21">direction</tspan></text>"##).unwrap();
    for (p, label, color, dx, dy) in [
        (start, "Start", ink, 0., 32.),
        (
            bend,
            r#"Turn at the x<tspan dy="4" font-size="14">2</tspan><tspan dy="-4"> upper bound</tspan>"#,
            &purple,
            0.,
            -46.,
        ),
        (end, "Accepted at trust limit", &good_text, -112., 40.),
        (target, "Gauss-Newton point", ink, -19., 78.),
    ] {
        let residual = &first.residuals + j.dot(&(p - start));
        let cost = 0.5 * residual.dot(&residual);
        let (u, v) = point(p);
        let (a, b) = (u + dx, v + dy);
        write!(svg,r#"<text x="{a}" y="{b}" fill="{color}">{label}<tspan x="{a}" dy="22">Cost {cost:.2}</tspan></text>"#).unwrap();
    }
    svg.push_str(r#"</g><g font-size="16">"#);
    for k in -3..=5 {
        let tick = f64::from(k) / 2.0;
        let label = tick.to_string().replace(
            '-',
            r##"<tspan stroke="#12283d" stroke-width="0.65">−</tspan>"##,
        );
        write!(svg, r#"<text x="{}" y="708">{label}</text>"#, x(tick)).unwrap();
        if k <= 3 {
            write!(
                svg,
                r#"<text x="61" y="{}" text-anchor="end">{label}</text>"#,
                y(tick) + 5.
            )
            .unwrap();
        }
    }
    svg.push_str(
        r#"</g>
<text x="474" y="739" font-size="20">First variable x<tspan dy="4" font-size="15">1</tspan></text>
<text transform="translate(21 391) rotate(-90)" font-size="20">Second variable x<tspan dy="4" font-size="15">2</tspan></text>
</g></svg>"#,
    );
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
