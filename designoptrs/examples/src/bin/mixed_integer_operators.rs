//! Follow two children from Laplace crossover through power mutation and integer truncation.
//!
//! Both coordinates lie in [0, 6]. The design variable x is continuous and n must be an integer.
//! The left panel shows the same random displacement applied to both parents. The children stay
//! inside the box. They keep fractional n values for mutation.
//!
//! The right panel follows only n. Power mutation moves each coordinate a random fraction of
//! the distance to one bound. Truncation then chooses the floor or ceiling of n with equal
//! probability. The seeds illustrate two draws that both select the farther integer. Compare
//! them with the nearest integers printed by the run. Truncation leaves x unchanged.
//!
//! The lesson calls both operators directly. In the genetic algorithm, pair
//! `GeneticCrossover::Laplace` with `GeneticMutation::Power`. The generation record stores
//! the children in `offspring` and the proposals after truncation in `candidates`.
//!
//! Run `cargo run -p designopt-examples --bin mixed_integer_operators` from `designoptrs`.
//! The run saves `mixed_integer_operators.svg` and opens the figure index. Use `--no-show`
//! to keep the viewer closed or `--no-save` to print and check the steps without saving.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::population::{
    LaplaceCrossoverOptions, PowerMutationOptions, laplace_crossover, power_mutation,
};
use ndarray::{Array2, Axis, array, concatenate};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Follow two children through crossover, power mutation and integer truncation.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![0., 0.], array![6., 6.])?;
    let parents = array![[1., 1.], [4., 4.]];
    let (one, two) = laplace_crossover(
        parents.row(0).insert_axis(Axis(0)),
        parents.row(1).insert_axis(Axis(0)),
        &[1],
        false,
        &LaplaceCrossoverOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(289),
    )?;
    let children = concatenate![Axis(0), one, two];
    let shift = &children - &parents;
    if !bounds
        .contains(children.view())?
        .iter()
        .all(|&inside| inside)
        || (&shift.row(0) - &shift.row(1))
            .iter()
            .any(|d| d.abs() > 1e-14)
    {
        return Err(DesignOptError::Numerical(
            "The example needs two children inside the box with the same displacement.".into(),
        ));
    }

    // Equal exponents let a replay with continuous columns expose the values before truncation.
    let powers = PowerMutationOptions {
        exponent: 4.,
        integer_exponent: 4.,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(1186);
    let steps = power_mutation(children.view(), &bounds, &[], &powers, &mut rng.clone())?;
    let proposals = power_mutation(children.view(), &bounds, &[1], &powers, &mut rng)?;
    say!(
        out,
        "Each pair gives the continuous coordinate x and the integer coordinate n."
    );
    for (stage, rows) in [
        ("Parents", &parents),
        ("Crossover", &children),
        ("Power step", &steps),
        ("Proposals", &proposals),
    ] {
        say!(
            out,
            "{stage:12} ({:.4}, {:.4})    ({:.4}, {:.4})",
            rows[(0, 0)],
            rows[(0, 1)],
            rows[(1, 0)],
            rows[(1, 1)]
        );
    }
    for i in 0..2 {
        let n = steps[(i, 1)];
        let chosen = proposals[(i, 1)];
        if children[(i, 1)].fract() == 0.
            || steps[(i, 0)] != proposals[(i, 0)]
            || (chosen != n.floor() && chosen != n.ceil())
            || (chosen - n).abs() <= 0.5
        {
            return Err(DesignOptError::Numerical(
                "Each draw must select the farther neighbor and leave x unchanged.".into(),
            ));
        }
        say!(
            out,
            "Child {} moves to n = {n:.4}. The nearer integer is {}, but the draw selects {chosen}.",
            i + 1,
            n.round()
        );
    }
    if out.folder().is_some() {
        out.write_svg(
            "mixed_integer_operators.svg",
            &variation_svg(&parents, &children, &steps, &proposals),
        )?;
    }
    out.finish()
}

/// Use the same height for each value of n in both panels.
fn height(n: f64) -> f64 {
    398. - 48. * n
}

/// Draw the coordinate plane beside the two branches of each truncation decision.
fn variation_svg(
    parents: &Array2<f64>,
    children: &Array2<f64>,
    steps: &Array2<f64>,
    proposals: &Array2<f64>,
) -> SvgPlot {
    let shift = &children.row(0) - &parents.row(0);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="832" height="486" viewBox="0 0 832 486">
<title>Crossover and power mutation precede integer truncation</title>
<desc>Each child moves toward a bound. Filled triangles mark the integer draws. Open triangles show the other choices.</desc>
<rect width="832" height="486" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14" fill="#12283d">
<text x="416" y="27" font-size="19">Crossover and power mutation precede integer truncation</text>
<text x="208" y="57" font-size="16">Laplace crossover</text>
<text x="624" y="57" font-size="16">Power mutation and truncation (only n shown)</text>
<g fill="#354861">
<text x="208" y="80">Both parents move by ({:+.2}, {:+.2}).</text>
<text x="624" y="80">Each neighboring integer has probability 1/2.</text>
</g>
<g font-size="15">
<text transform="translate(18 254) rotate(-90)">Coordinate n</text>
<text transform="translate(403 254) rotate(-90)">Coordinate n</text>
<text x="208" y="444">Continuous coordinate x</text>
<text x="483" y="433">Crossover</text>
<text x="624" y="433">Power step</text>
<text x="765" y="433">Integer proposal</text>
</g>"##,
        shift[0], shift[1]
    );
    let horizontal = |x: f64| 58. + 50. * x;
    for tick in 0..=6 {
        let x = horizontal(f64::from(tick));
        let y = height(f64::from(tick));
        write!(
            svg,
            r##"<path d="M58 {y}h300 M445 {y}h328" stroke="#dce3eb"/>
<text x="44" y="{label}">{tick}</text><text x="431" y="{label}">{tick}</text>
<text x="{x}" y="419">{tick}</text>"##,
            label = y + 5.
        )
        .unwrap();
    }
    svg.push_str(
        r##"<text x="624" y="235" fill="#354861">Both draws happen to pick the farther integer.</text>"##,
    );
    for (i, [r, g, b]) in [item_color(0), item_color(3)].into_iter().enumerate() {
        let color = format!("#{r:02x}{g:02x}{b:02x}");
        let (x, n) = (parents[(i, 0)], parents[(i, 1)]);
        let (cx, cn) = (children[(i, 0)], children[(i, 1)]);
        let (px, py) = (horizontal(x), height(n));
        let (dx, dy) = (horizontal(cx), height(cn));
        let angle = (dy - py).atan2(dx - px).to_degrees();
        write!(
            svg,
            r#"<g fill="{color}">
<path d="M{px} {py}L{dx} {dy}" stroke="{color}" stroke-width="2.4"/>
<path transform="translate({dx} {dy}) rotate({angle})" d="M-9 0l-10 -5v10Z"/>
<circle cx="{px}" cy="{py}" r="5"/>
<path transform="translate({dx} {dy})" d="M0 -6L6 0 0 6 -6 0Z"/>
<text x="{px}" y="{}">({x}, {n})</text>
<rect x="{}" y="{}" width="82" height="17" fill="white"/>
<text x="{dx}" y="{}">({cx:.2}, {cn:.2})</text>"#,
            py + 20.,
            dx - 41.,
            dy - 26.,
            dy - 13.
        )
        .unwrap();

        let step = steps[(i, 1)];
        let chosen = proposals[(i, 1)];
        let other = step.floor() + step.ceil() - chosen;
        let (sy, ty, oy) = (height(step), height(chosen), height(other));
        let (start_label, step_label) = if cn > step {
            (dy - 13., sy + 21.)
        } else {
            (dy + 21., sy - 13.)
        };
        write!(svg, r#"<g fill="none" stroke="{color}">
<path d="M483 {dy}L624 {sy} 765 {ty}" stroke-width="2.5"/>
<path d="M624 {sy}L765 {oy}" stroke-width="2" stroke-dasharray="6 4"/>
</g>
<path transform="translate(483 {dy})" d="M0 -6L6 0 0 6 -6 0Z"/>
<path transform="translate(624 {sy})" d="M-5 -5h10v10h-10Z"/>
<path transform="translate(765 {ty})" d="M-5 -6L6 0 -5 6Z"/>
<path transform="translate(765 {oy})" d="M-5 -6L6 0 -5 6Z" fill="white" stroke="{color}" stroke-width="2"/>
<rect x="465" y="{}" width="36" height="17" fill="white"/>
<text x="483" y="{start_label}">{cn:.2}</text>
<text x="624" y="{step_label}">{step:.2}</text>
<text x="784" y="{}">{chosen}</text><text x="784" y="{}">{other}</text>
</g>"#, start_label - 13., ty + 5., oy + 5.).unwrap();
    }
    svg.push_str(r##"<g transform="translate(0 467)" text-anchor="start" fill="#354861">
<circle cx="130" r="5"/><text x="142" y="5">Parent</text>
<path transform="translate(227 0)" d="M0 -6L6 0 0 6 -6 0Z"/><text x="239" y="5">Crossover child</text>
<path d="M453 -5h10v10h-10Z"/><text x="470" y="5">Power step</text>
<path transform="translate(571 0)" d="M-5 -6L6 0 -5 6Z"/><text x="583" y="5">Chosen integer</text>
<path transform="translate(708 0)" d="M-5 -6L6 0 -5 6Z" fill="white" stroke="#354861" stroke-width="2"/>
<text x="720" y="5">Other choice</text></g></g></svg>"##);
    SvgPlot {
        svg,
        // Per child, two markers in the plane and four in the truncation trace.
        plotted: 6 * children.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
