//! See how Subplex uses the first cycle to group variables for the next search.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin subplex`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! First, add z² to the elliptical bowl. Three variables fit in one group.
//! A split would leave a single variable, which the partition rule excludes here.
//! The next simplex starts with offsets one quarter as large, pointing along
//! the last movement of each variable. Try z = 0.2. Which variable moves last?
//!
//! A separate check illustrates the partition rule in `subplex.svg`.
//! The sum of six squares has its minimum at the origin. Each variable starts a different
//! distance from zero. Which variables will Subplex search together?
//!
//! A subspace is a group of variables that Nelder-Mead changes while it holds the others
//! fixed. Subplex ranks the variables by absolute change divided by bound width.
//! Each subspace here needs two to five variables. A first group of two, three or four
//! leaves a valid second group. The largest difference between the two mean changes
//! determines the split. See [`designopt_point::subplex`] for the general rule.
//!
//! The figure uses zero-based variable indices. To inspect another cycle, compare
//! `result.history[1].displacement` with `result.history[2].subspaces` in the debugger.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::PointBounds;
use designopt_point::subplex::{SubplexIteration, SubplexOptions, subplex};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{Array1, ArrayView1, array};

/// Compute the difference between group means before rounding any change.
fn mean_gap(ranked: &[f64], size: usize) -> f64 {
    let (first, rest) = ranked.split_at(size);
    first.iter().sum::<f64>() / first.len() as f64 - rest.iter().sum::<f64>() / rest.len() as f64
}

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2) + x[2].powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Predict the next simplex on the bowl and compare possible splits on six squares.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0, -5.0], array![5.0, 5.0, 5.0])?;
    let initial = array![-3.0, 1.0, 1.7];
    let options = SubplexOptions {
        simplex_reduction: 0.25,
        ..Default::default()
    };
    let result = subplex(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        initial.view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    explain_steps(&out, &bounds, &initial, &options, &result)?;

    show_path(&out, "Subplex", &result.trajectory(), &bounds, bowl, &[])?;
    compare_partitions(&out)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    initial: &Array1<f64>,
    options: &SubplexOptions,
    result: &designopt_point::subplex::SubplexResult,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The bowl comparison needs two cycles.".into(),
        ));
    };
    let change = (&first.point - initial) / bounds.lengths();
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| change[b].abs().total_cmp(&change[a].abs()));
    let mut offsets = first.steps.clone();
    for (offset, &movement) in offsets.iter_mut().zip(change.iter()) {
        // A stationary coordinate reverses direction.
        let sign = if movement == 0.0 { -*offset } else { movement };
        *offset = options.simplex_reduction * offset.copysign(sign);
    }
    say!(out, "Bowl cycle 1 relative movement {change:.5}.");
    say!(
        out,
        "Predicted order {order:?}   cycle 2 groups {:?}",
        second.subspaces
    );
    say!(
        out,
        "Predicted offsets {offsets:.5}   recorded {:.5}",
        second.steps
    );
    let target = array![1.0, 2.0, 0.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {:.6}   cost {:.5e}   distance to {target} = {distance:.3e}",
        result.point,
        bowl(result.point.view())
    );
    if !result.success
        || !distance.is_finite()
        || distance > 1e-6
        || second.subspaces != [order]
        || offsets != second.steps
    {
        return Err(DesignOptError::Numerical(
            "Subplex missed the predicted cycle or the bowl minimum.".into(),
        ));
    }
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    Ok(())
}

/// Compare every admissible first split with the next recorded search groups.
fn compare_partitions(out: &designopt_examples::RunOutput) -> Result<()> {
    let initial = array![0.30, -0.74, 0.17, -0.22, 0.84, -0.68];
    let bounds = PointBounds::new(Array1::from_elem(6, -1.0), Array1::ones(6))?;
    let result = subplex(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
        initial.view(),
        &bounds,
        None,
        &SubplexOptions::default(),
        None,
    )?;
    if !result.success || !result.point.iter().all(|v| v.abs() <= 1e-6) {
        return Err(DesignOptError::Numerical(format!(
            "Subplex did not reach the origin. {}",
            result.message
        )));
    }
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The comparison needs two complete cycles.".into(),
        ));
    };

    let movement = first.displacement.mapv(f64::abs);
    let mut order: Vec<_> = (0..movement.len()).collect();
    order.sort_by(|&a, &b| movement[b].total_cmp(&movement[a]));
    let ranked: Vec<_> = order.iter().map(|&i| movement[i]).collect();
    let gaps = [2, 3, 4].map(|size| (size, mean_gap(&ranked, size)));
    say!(out, "Cycle 1 searches {:?}.", first.subspaces);
    say!(
        out,
        "Variable indices in decreasing order of absolute change are {order:?}."
    );
    // Keep the shorter first group when two splits have the same gap.
    let mut best = gaps[0];
    for (size, gap) in gaps {
        say!(
            out,
            "A split after {size} variables gives a gap of {:.1} percentage points.",
            100.0 * gap
        );
        if gap > best.1 {
            best = (size, gap);
        }
    }
    let (leading, remaining) = order.split_at(best.0);
    if second.subspaces != [leading, remaining] {
        return Err(DesignOptError::Numerical(
            "The second cycle's groups disagree with the largest mean gap.".into(),
        ));
    }
    say!(out, "Cycle 2 searches {:?}.", second.subspaces);
    say!(
        out,
        "Subplex reaches a sum of squares of {:.2e} in {} cycles.",
        result.objective_value.expect("successful solve"),
        result.n_iterations
    );
    if out.folder().is_some() {
        out.write_svg("subplex.svg", &groups_svg(&movement, second, &gaps))?;
    }
    Ok(())
}

/// Draw measured changes in the solver's search order. The footer compares all candidate splits.
fn groups_svg(movement: &Array1<f64>, second: &SubplexIteration, gaps: &[(usize, f64)]) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let split = second.subspaces[0].len();
    let title = "Subplex groups variables by how far they moved";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="587" viewBox="0 0 900 587">
<title>{title}</title>
<desc>Bars show absolute changes as percentages of bound width. Brackets show the two subspaces searched in cycle 2. The largest gap between means occurs after {split} variables.</desc>
<rect width="900" height="587" fill="white"/>
<g font-family="{FONT_FAMILY}" fill="#12283d" font-size="18">
<text x="450" y="34" text-anchor="middle" font-size="25">{title}</text>
<g fill="#354861" font-size="19">
<text x="70" y="74">Absolute change in cycle 1 (% of bound width)</text>
<text x="685" y="74">Cycle 2 search order</text>
</g>
<path d="M70 90V410" stroke="#99a9b9" stroke-width="1.5"/>
<path d="M20 {}H878" stroke="#99a9b9" stroke-width="1.5" stroke-dasharray="6 5"/>"##,
        88 + 54 * split,
    );
    let scale = 480.0 / movement.iter().copied().fold(0.0, f64::max);
    let mut row = 0;
    for (indices, (name, color)) in second
        .subspaces
        .iter()
        .zip([("First subspace", &blue), ("Second subspace", &purple)])
    {
        let top = 115 + row * 54 - 18;
        for &i in indices {
            let y = 115 + row * 54;
            let width = scale * movement[i];
            write!(svg, r#"<text x="52" y="{}" text-anchor="end" font-size="23">x<tspan dy="5" font-size="16">{i}</tspan></text>
<rect x="70" y="{}" width="{width:.2}" height="30" fill="{color}"/>
<text x="{:.2}" y="{}">{:.2}%</text>"#,
                y + 5, y - 15, 81.0 + width, y + 6, 100.0 * movement[i]).unwrap();
            row += 1;
        }
        let bottom = 115 + (row - 1) * 54 + 18;
        let middle = (top + bottom) / 2;
        let mean = indices.iter().map(|&i| movement[i]).sum::<f64>() / indices.len() as f64;
        write!(svg, r#"<path d="M642 {top}H661V{bottom}H642" fill="none" stroke="{color}" stroke-width="2.8"/>
<text x="685" y="{}" font-size="21" fill="{color}">{name}</text>
<text x="685" y="{}">Mean change {:.2}%</text>"#,
            middle - 7, middle + 21, 100.0 * mean).unwrap();
    }
    write!(svg, r##"<g text-anchor="middle">
<text x="450" y="560" fill="#354861">Nelder-Mead searches each subspace in turn. Each needs 2 to 5 variables here.</text>
<text x="450" y="447" font-size="21">The largest gap separates the first {split} variables from the rest.</text>
<text x="450" y="480" fill="#354861">Gap in percentage points <tspan stroke="#354861" stroke-width="0.65">=</tspan> first mean <tspan stroke="#354861" stroke-width="0.65">−</tspan> second mean. Both means use unrounded changes.</text>"##).unwrap();
    for &(size, gap) in gaps {
        let x = 450 + (size as i32 - 3) * 255;
        let highlight = if size == split {
            r##"stroke="#12283d" stroke-width="0.65""##
        } else {
            ""
        };
        write!(svg, r#"<text x="{x}" y="522" font-size="20" {highlight}>After {size} variables<tspan dx="16">{:.1}</tspan></text>"#, 100.0 * gap).unwrap();
    }
    svg.push_str("</g></g></svg>");
    SvgPlot {
        svg,
        plotted: movement.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
