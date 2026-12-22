//! Multi-objective problems with a known front of tradeoffs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis};
use std::f64::consts::{FRAC_PI_2, PI};

/// Evaluate a Zitzler-Deb-Thiele (ZDT) problem and return two minimized objectives per row.
///
/// Zitzler, Deb and Thiele (2000), *Comparison of Multiobjective Evolutionary Algorithms*,
/// define problems 1 to 6. The continuous problems take at least two coordinates
/// in [0, 1]. ZDT4 allows [-5, 5] after the first. ZDT5 takes 80 bits, a group
/// of 30 and ten groups of five. Front candidates use zeros in the distance
/// coordinates, or all ones in the last ten groups for ZDT5.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid problem numbers, coordinates or dimensions.
pub fn zdt(points: ArrayView2<'_, f64>, number: usize) -> Result<Array2<f64>> {
    if !(1..=6).contains(&number) || points.ncols() < 2 {
        return Err(DesignOptError::InvalidInput(
            "ZDT needs a number in 1 to 6 and at least two coordinates".into(),
        ));
    }
    if number == 5 && (points.ncols() != 80 || points.iter().any(|&v| v != 0.0 && v != 1.0)) {
        return Err(DesignOptError::InvalidInput("ZDT5 requires 80 bits".into()));
    }
    let mut result = Array2::zeros((points.nrows(), 2));
    for (x, mut out) in points.rows().into_iter().zip(result.rows_mut()) {
        if number == 5 {
            let first = 1.0 + x.iter().take(30).sum::<f64>();
            let mut distance = 0.0;
            for begin in (30..80).step_by(5) {
                let ones = (begin..begin + 5).map(|j| x[j]).sum::<f64>();
                distance += if ones == 5.0 { 1.0 } else { 2.0 + ones };
            }
            out[0] = first;
            out[1] = distance / first;
            continue;
        }
        let tail = if number == 4 { -5.0..=5.0 } else { 0.0..=1.0 };
        if !(0.0..=1.0).contains(&x[0]) || x.iter().skip(1).any(|v| !tail.contains(v)) {
            return Err(DesignOptError::InvalidInput(
                "coordinate outside the ZDT domain".into(),
            ));
        }
        let distance = if number == 4 {
            1.0 + x
                .iter()
                .skip(1)
                .map(|v| v * v + 10.0 * (1.0 - (4.0 * PI * v).cos()))
                .sum::<f64>()
        } else {
            let mean = x.iter().skip(1).sum::<f64>() / (x.len() - 1) as f64;
            1.0 + 9.0 * if number == 6 { mean.powf(0.25) } else { mean }
        };
        let (first, second) = zdt_shape(number, x[0], distance);
        out[0] = first;
        out[1] = second;
    }
    Ok(result)
}

fn zdt_shape(number: usize, u: f64, distance: f64) -> (f64, f64) {
    let first = if number == 6 {
        1.0 - (-4.0 * u).exp() * (6.0 * PI * u).sin().powi(6)
    } else {
        u
    };
    let second = match number {
        2 | 6 => distance * (1.0 - (first / distance).powi(2)),
        3 => distance * (1.0 - (first / distance).sqrt()) - first * (10.0 * PI * first).sin(),
        _ => distance * (1.0 - (first / distance).sqrt()),
    };
    (first, second)
}

// The last objective uses the first sine. Each preceding objective adds one cosine
// to the prefix. Exact quarter-turns keep zeros at the coordinate axes.
fn sphere(position: impl Iterator<Item = f64>, mut out: ArrayViewMut1<'_, f64>) {
    let mut prefix = 1.0;
    let m = out.len();
    for (j, u) in position.enumerate() {
        let angle = u * FRAC_PI_2;
        out[m - 1 - j] = prefix * angle.sin();
        prefix *= if u == 1.0 { 0.0 } else { angle.cos() };
    }
    out[0] = prefix;
}

/// Evaluate a Deb-Thiele-Laumanns-Zitzler (DTLZ) problem and return M minimized objectives per row.
///
/// Deb et al. (2002), *Scalable Multi-Objective Optimization Test Problems*,
/// define problems 1 to 7. The first M-1 coordinates set the position. The
/// distance cost reaches its minimum when the remaining coordinates are 0.5
/// for problems 1 to 5 or zero for problems 6 and 7. DTLZ4 uses exponent 100.
///
/// # Errors
///
/// Returns `InvalidInput` unless `number` is 1 to 7, M (`objectives`) is at least two,
/// and each row contains at least M coordinates in [0, 1].
pub fn dtlz(points: ArrayView2<'_, f64>, number: usize, objectives: usize) -> Result<Array2<f64>> {
    if !(1..=7).contains(&number)
        || !(2..=points.ncols()).contains(&objectives)
        || points.iter().any(|v| !(0.0..=1.0).contains(v))
    {
        return Err(DesignOptError::InvalidInput(
            "invalid DTLZ number, objective count or coordinates".into(),
        ));
    }
    let mut result = Array2::zeros((points.nrows(), objectives));
    for (x, out) in points.rows().into_iter().zip(result.rows_mut()) {
        let (position, tail) = x.split_at(Axis(0), objectives - 1);
        let cost = match number {
            1 | 3 => {
                100.0
                    * tail
                        .iter()
                        .map(|v| {
                            let offset = v - 0.5;
                            offset.powi(2) + 2.0 * (10.0 * PI * offset).sin().powi(2)
                        })
                        .sum::<f64>()
            }
            6 => tail.iter().map(|v| v.powf(0.1)).sum(),
            7 => 1.0 + 9.0 * tail.sum() / tail.len() as f64,
            _ => tail.iter().map(|v| (v - 0.5).powi(2)).sum(),
        };
        dtlz_shape(number, position, cost, out);
    }
    Ok(result)
}

fn dtlz_shape(number: usize, p: ArrayView1<'_, f64>, cost: f64, mut out: ArrayViewMut1<'_, f64>) {
    let m = out.len();
    if number == 1 {
        let mut prefix = (1.0 + cost) * 0.5;
        for (j, &u) in p.iter().enumerate() {
            out[m - 1 - j] = prefix * (1.0 - u);
            prefix *= u;
        }
        out[0] = prefix;
    } else if number == 7 {
        let mut reduction = 0.0;
        for (j, &u) in p.iter().enumerate() {
            out[j] = u;
            reduction += u * (1.0 + (3.0 * PI * u).sin());
        }
        out[m - 1] = (1.0 + cost) * m as f64 - reduction;
    } else {
        let angles = p.iter().enumerate().map(|(i, &u)| match number {
            4 => u.powi(100),
            5 | 6 if i > 0 => (0.5 + cost * u) / (1.0 + cost),
            _ => u,
        });
        sphere(angles, out.view_mut());
        out *= 1.0 + cost;
    }
}

/// Evaluate Walking Fish Group (WFG) problem 4 or 5 and return M minimized objectives per row.
///
/// Huband et al. (2006), *A Review of Multiobjective Test Problems and a Scalable
/// Test Problem Toolkit*, define a multimodal shift for WFG4 and a deceptive shift
/// for WFG5. Both reach a scaled sphere at 35% of each distance variable's upper bound.
/// `None` selects M-1 position variables.
///
/// # Errors
///
/// Returns `InvalidInput` unless `number` is 4 or 5, M (`objectives`) is at least two,
/// coordinate i lies in [0, 2i] counting from one, and `position_variables` is
/// a positive multiple of M-1 below the row width.
pub fn wfg(
    points: ArrayView2<'_, f64>,
    number: usize,
    objectives: usize,
    position_variables: Option<usize>,
) -> Result<Array2<f64>> {
    if !matches!(number, 4 | 5) || objectives < 2 {
        return Err(DesignOptError::InvalidInput(
            "WFG needs number 4 or 5 and at least two objectives".into(),
        ));
    }
    let groups = objectives - 1;
    let k = position_variables.unwrap_or(groups);
    if k == 0 || k >= points.ncols() || !k.is_multiple_of(groups) {
        return Err(DesignOptError::InvalidInput(
            "invalid WFG position_variables".into(),
        ));
    }
    let width = k / groups;
    let mut result = Array2::zeros((points.nrows(), objectives));
    let mut position = vec![0.0; groups];
    for (x, out) in points.rows().into_iter().zip(result.rows_mut()) {
        position.fill(0.0);
        let mut distance = 0.0;
        for (j, &v) in x.iter().enumerate() {
            let y = v / (2.0 * (j + 1) as f64);
            if !(0.0..=1.0).contains(&y) {
                return Err(DesignOptError::InvalidInput(
                    "coordinate outside the WFG domain".into(),
                ));
            }
            let deviation = (y - 0.35).abs();
            let span = if y < 0.35 { 0.35 } else { 0.65 };
            let shifted = if number == 4 {
                let relative = deviation / span;
                (2.0 * (30.5 * PI * relative).sin().powi(2) + 10.0 * relative.powi(2)) / 12.0
            } else if deviation <= 0.001 {
                deviation / 0.001
            } else {
                1.0 - 0.95 * (deviation - 0.001) / (span - 0.001)
            };
            if j < k {
                position[j / width] += shifted;
            } else {
                distance += shifted;
            }
        }
        wfg_shape(
            position.iter().map(|v| v / width as f64),
            distance / (x.len() - k) as f64,
            out,
        );
    }
    Ok(result)
}

fn wfg_shape(position: impl Iterator<Item = f64>, distance: f64, mut out: ArrayViewMut1<'_, f64>) {
    sphere(position.map(|v| 1.0 - v), out.view_mut());
    for (j, value) in out.iter_mut().enumerate() {
        *value = distance + 2.0 * (j + 1) as f64 * *value;
    }
}

/// Map one row of M-1 positions to M reference objectives for each input row.
///
/// `name` selects ZDT1 to ZDT6, DTLZ1 to DTLZ7, WFG4 or WFG5. Use coordinates
/// in [0, 1]. ZDT needs one column, with a bit count from 0 to 30 instead for
/// ZDT5. DTLZ4 applies the exponent. WFG uses post-shift group means.
/// DTLZ5 and DTLZ6 give the zero-cost curve. Only the first position changes
/// the tradeoff. Above three objectives there are additional front parts
/// (Ishibuchi et al., 2016, section II).
///
/// # Errors
///
/// Returns `InvalidInput` for invalid names or parameters, including positions in
/// gaps of disconnected fronts. ZDT3 intervals are approximately [0, 0.08300],
/// (0.18223, 0.25776], (0.40931, 0.45388], (0.61840, 0.65251] and (0.82333, 0.85183].
/// Each DTLZ7 position must lie in [0, 0.25141] or (0.63163, 0.85940].
pub fn pareto_reference_front(name: &str, parameters: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    let valid_name = matches!(
        name,
        "ZDT1"
            | "ZDT2"
            | "ZDT3"
            | "ZDT4"
            | "ZDT5"
            | "ZDT6"
            | "DTLZ1"
            | "DTLZ2"
            | "DTLZ3"
            | "DTLZ4"
            | "DTLZ5"
            | "DTLZ6"
            | "DTLZ7"
            | "WFG4"
            | "WFG5"
    );
    if !valid_name
        || parameters.ncols() == 0
        || (name.starts_with("ZDT") && parameters.ncols() != 1)
    {
        return Err(DesignOptError::InvalidInput(
            "invalid front name or parameter width".into(),
        ));
    }
    let number = (name.as_bytes()[name.len() - 1] - b'0') as usize;
    let mut result = Array2::zeros((parameters.nrows(), parameters.ncols() + 1));
    for (p, mut out) in parameters.rows().into_iter().zip(result.rows_mut()) {
        let u = p[0];
        if name == "ZDT5" {
            if !(0.0..=30.0).contains(&u) || u.fract() != 0.0 {
                return Err(DesignOptError::InvalidInput(
                    "ZDT5 needs an integer in [0, 30]".into(),
                ));
            }
            out[0] = 1.0 + u;
            out[1] = 10.0 / (1.0 + u);
            continue;
        }
        if p.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(DesignOptError::InvalidInput(
                "front parameters must lie in [0, 1]".into(),
            ));
        }
        // A position must set a new record for the reduction of the last objective.
        // Each segment ends at a local maximum. The next excludes the intervening tie.
        if name == "ZDT3"
            && !(u <= 0.08300153492691165
                || (u > 0.1822287280293998 && u <= 0.2577623633878302)
                || (u > 0.4093136748086569 && u <= 0.4538821040888302)
                || (u > 0.6183967944392658 && u <= 0.6525117038046626)
                || (u > 0.8233317983266327 && u <= 0.851832865436414))
        {
            return Err(DesignOptError::InvalidInput(
                "a position lies in a gap of the ZDT3 front".into(),
            ));
        }
        if name == "DTLZ7"
            && p.iter().any(|&v| {
                !(v <= 0.2514118360889171 || (v > 0.6316265307000614 && v <= 0.8594008566447239))
            })
        {
            return Err(DesignOptError::InvalidInput(
                "a position lies in a gap of the DTLZ7 front".into(),
            ));
        }
        if name.starts_with("ZDT") {
            let (first, second) = zdt_shape(number, u, 1.0);
            out[0] = first;
            out[1] = second;
        } else if name.starts_with("DTLZ") {
            dtlz_shape(number, p, if number == 7 { 1.0 } else { 0.0 }, out);
        } else {
            wfg_shape(p.iter().copied(), 0.0, out);
        }
    }
    Ok(result)
}
