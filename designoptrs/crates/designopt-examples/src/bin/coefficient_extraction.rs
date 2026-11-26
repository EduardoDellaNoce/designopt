//! Recover the coefficients of a known affine and a known quadratic polynomial from probes.
//! From `designoptrs`: `cargo run -p designopt-examples --bin coefficient_extraction`.
//! A plain run saves `Console Output.txt` and `coefficients.json` in a new run folder below `RESULTS`.
//! The lesson draws no figure. Add `--no-save` to write no file. `--help` lists the options.
//! The lesson has no options of its own:
//! both extractors use the default probes (center at the origin, unit steps, retained probe evidence).
//!
//! Problem: two callbacks evaluate known polynomials of four variables. The lesson recovers their coefficients
//! from callback values at a few probe designs, checks them against the known values, and compares the quadratic
//! model with the standard quadratic program form. The affine polynomial is `f(x) = -x1 + 2 x2 - 3 x3 + 4 x4 - 5`.
//! The quadratic polynomial is `g(x) = x1^2 + 2 x2^2 + 3 x3^2 + 4 x4^2 + 5 x1 x2 + 6 x1 x3 + 7 x1 x4 + 8 x2 x3 +
//! 9 x2 x4 + 10 x3 x4 + 11 x1 + 12 x2 + 13 x3 + 14 x4 + 15`.
//!
//! The run prints both recovered models, the probe row counts, the probe center and steps, and the Hessian
//! `H = 2 Q` of the quadratic program form. `coefficients.json` holds one JSON object with the keys `affine`
//! (`linear`, `constant`, `probe_rows`), `description`, `quadratic` (`quadratic`, `linear`, `constant`,
//! `probe_rows`), and `symbolic`. Every array is a nested list in the shape of the coefficient field: affine
//! `linear` `(1, 4)` and `constant` `(1,)`; quadratic `quadratic` `(1, 4, 4)`, `linear` `(1, 4)`, and `constant`
//! `(1,)`. `symbolic` is null, because the symbolic extraction exists in DesignOptPy only. The schema is the
//! schema of DesignOptPy; the keys are in sorted order, and JSON key order carries no meaning.
//!
//! Theory: an affine function is fixed by its value at one center and its change along one step per coordinate,
//! so `n + 1` probes recover it. A quadratic function also needs the second differences: one extra probe per
//! coordinate and one per coordinate pair, so `(n + 1) (n + 2) / 2` probes (15 for four variables) recover it.
//! For polynomials of degree at most two, the recovery is exact up to rounding. The quadratic model is
//! `x^T Q x + linear . x + constant` without a one-half factor: `Q` is symmetric, `Q_ii` is the coefficient of
//! `x_i^2`, and `Q_ij = Q_ji` is half the coefficient of `x_i x_j`. The standard quadratic program form
//! `(1/2) x^T H x + F x + e` has the one-half factor, so its Hessian is `H = 2 Q`. Numeric probes only interpolate
//! the callback at finitely many designs, so they cannot prove the degree. Symbolic differentiation, which finds a
//! constant Hessian for every design and so proves the quadratic form, is available in DesignOptPy only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_point::coefficients::{
    CoefficientProbeOptions, CoefficientRecoveryEvidence, FunctionEvaluation,
    extract_affine_coefficients, extract_quadratic_coefficients,
};
use ndarray::{Array2, ArrayView2, array};

/// Number of design variables of both polynomials.
const NUMBER_VARIABLES: usize = 4;

/// Value of the `description` key of `coefficients.json`.
const ARCHIVE_DESCRIPTION: &str =
    "Coefficients recovered from two known four-variable polynomials.";

/// Evaluate `f(x) = -x1 + 2 x2 - 3 x3 + 4 x4 - 5` for each finite design row of four columns.
/// Output: one group with one value per row.
fn affine_example(designs: ArrayView2<'_, f64>) -> Result<FunctionEvaluation> {
    let values = Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        let x = designs.row(row);
        -x[0] + 2.0 * x[1] - 3.0 * x[2] + 4.0 * x[3] - 5.0
    });
    Ok(FunctionEvaluation::single(values))
}

/// Evaluate the known quadratic polynomial `g(x)` for each finite design row of four columns.
/// Output: one group with one value per row.
fn quadratic_example(designs: ArrayView2<'_, f64>) -> Result<FunctionEvaluation> {
    let values = Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        let x = designs.row(row);
        let (x1, x2, x3, x4) = (x[0], x[1], x[2], x[3]);
        let squares = x1 * x1 + 2.0 * x2 * x2 + 3.0 * x3 * x3 + 4.0 * x4 * x4;
        let products = 5.0 * x1 * x2
            + 6.0 * x1 * x3
            + 7.0 * x1 * x4
            + 8.0 * x2 * x3
            + 9.0 * x2 * x4
            + 10.0 * x3 * x4;
        squares + products + 11.0 * x1 + 12.0 * x2 + 13.0 * x3 + 14.0 * x4 + 15.0
    });
    Ok(FunctionEvaluation::single(values))
}

/// Return the rows of a matrix as nested vectors, the list form of `coefficients.json`.
fn nested(matrix: ArrayView2<'_, f64>) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|row| row.to_vec()).collect()
}

/// Print the probe row count and the probe center and steps of one recovery.
fn print_probes(out: &RunOutput, evidence: &CoefficientRecoveryEvidence) {
    say!(out, "  probe rows {}", evidence.counts.rows);
    say!(
        out,
        "  probe center {:?}, steps {:?}",
        evidence.center.to_vec(),
        evidence.scale.to_vec()
    );
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Recover the coefficients of a known affine and a known quadratic polynomial from probes.";

/// Recover both polynomials from probes, print the models, and archive them.
///
/// Reference result (exact up to rounding): affine `linear = [[-1, 2, -3, 4]]`, `constant = [-5]`, 5 probe rows;
/// quadratic `Q = [[1, 2.5, 3, 3.5], [2.5, 2, 4, 4.5], [3, 4, 3, 5], [3.5, 4.5, 5, 4]]`,
/// `linear = [[11, 12, 13, 14]]`, `constant = [15]`, 15 probe rows. The run returns an error when a coefficient
/// differs from its expected value by more than `1e-9`. Limits: the probes interpolate; they do not prove that a
/// callback is a polynomial of degree two.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let options = CoefficientProbeOptions::default();
    let mut affine_function = affine_example;
    let affine =
        extract_affine_coefficients(Some(&mut affine_function), NUMBER_VARIABLES, &options)?;
    // One output group gives one model.
    let affine_model = &affine.models[0];
    say!(out, "Affine model f(x) = linear @ x + constant:");
    say!(out, "  linear   {:?}", nested(affine_model.linear.view()));
    say!(out, "  constant {:?}", affine_model.constant.to_vec());
    print_probes(&out, &affine.evidence);
    let mut quadratic_function = quadratic_example;
    let quadratic =
        extract_quadratic_coefficients(Some(&mut quadratic_function), NUMBER_VARIABLES, &options)?;
    let quadratic_model = &quadratic.models[0];
    let q = quadratic_model
        .quadratic
        .index_axis(ndarray::Axis(0), 0)
        .to_owned();
    say!(
        out,
        "Quadratic model g(x) = x^T Q x + linear @ x + constant:"
    );
    say!(out, "  Q\n{q}");
    say!(
        out,
        "  linear   {:?}",
        nested(quadratic_model.linear.view())
    );
    say!(out, "  constant {:?}", quadratic_model.constant.to_vec());
    print_probes(&out, &quadratic.evidence);
    say!(
        out,
        "Quadratic program form g(x) = (1/2) x^T H x + F x + e:"
    );
    say!(out, "  H = 2 Q\n{}", &q * 2.0);
    say!(
        out,
        "  The program form carries the factor 1/2, so its Hessian H is twice Q. The exact symbolic proof of the constant Hessian is available in DesignOptPy only; the probes only interpolate the callback."
    );

    // Self-check of the known coefficients.
    let expected_q = array![
        [1.0, 2.5, 3.0, 3.5],
        [2.5, 2.0, 4.0, 4.5],
        [3.0, 4.0, 3.0, 5.0],
        [3.5, 4.5, 5.0, 4.0]
    ];
    let close = |values: &[f64], expected: &[f64]| {
        values.len() == expected.len()
            && values
                .iter()
                .zip(expected)
                .all(|(value, wanted)| (value - wanted).abs() <= 1e-9)
    };
    let affine_linear: Vec<f64> = affine_model.linear.iter().copied().collect();
    let quadratic_linear: Vec<f64> = quadratic_model.linear.iter().copied().collect();
    let q_values: Vec<f64> = q.iter().copied().collect();
    let expected_q_values: Vec<f64> = expected_q.iter().copied().collect();
    if !close(&affine_linear, &[-1.0, 2.0, -3.0, 4.0])
        || !close(&affine_model.constant.to_vec(), &[-5.0])
        || !close(&q_values, &expected_q_values)
        || !close(&quadratic_linear, &[11.0, 12.0, 13.0, 14.0])
        || !close(&quadratic_model.constant.to_vec(), &[15.0])
    {
        return Err(DesignOptError::Numerical(
            "a recovered coefficient differs from its known value by more than 1e-9".into(),
        ));
    }

    if let Some(folder) = out.folder() {
        let quadratic_list: Vec<Vec<Vec<f64>>> = quadratic_model
            .quadratic
            .outer_iter()
            .map(|matrix| nested(matrix))
            .collect();
        let content = serde_json::json!({
            "description": ARCHIVE_DESCRIPTION,
            "affine": {
                "linear": nested(affine_model.linear.view()),
                "constant": affine_model.constant.to_vec(),
                "probe_rows": affine.evidence.counts.rows,
            },
            "quadratic": {
                "quadratic": quadratic_list,
                "linear": nested(quadratic_model.linear.view()),
                "constant": quadratic_model.constant.to_vec(),
                "probe_rows": quadratic.evidence.counts.rows,
            },
            "symbolic": null,
        });
        let text = serde_json::to_string_pretty(&content).map_err(|error| {
            DesignOptError::Numerical(format!("write coefficients.json: {error}"))
        })?;
        let path = folder.join("coefficients.json");
        std::fs::write(&path, text + "\n")
            .map_err(|error| DesignOptError::Io(format!("write {}: {error}", path.display())))?;
        say!(out, "Coefficients saved to {}", path.display());
    }
    out.finish()
}
