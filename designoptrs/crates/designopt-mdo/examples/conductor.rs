//! Does the same cooled conductor have the same optimum in different units?
//!
//! Use area ratio a and airflow ratio q. The wire reads the mean temperature
//! rise T in kelvin and dissipates 100(1 + 0.004 T)/a watts. The cooler
//! divides power by 2.4 q to obtain T. A linear temperature profile has
//! peak rise 2 T. The requirement uses only this second cooler output.
//!
//! Substitution gives T = 100/(2.4 a q - 0.4). The peak limit of 100 K
//! therefore requires a q >= 1. The arithmetic mean of a, a and q² is at
//! least their geometric mean. The cost 2a + q² reaches 3 at a = q = 1.
//!
//! The reference design is 2 mm² and 10 L/s. In the International System
//! of Units (SI) it is 2e-6 m² and 0.01 m³/s. Compare the normalized
//! designs and work with numerical and analytical derivatives. Then change
//! the design scales to one and check which runs still verify the minimum.
//!
//! Near the active temperature limit, small feedback errors can affect which
//! steps the optimizer accepts. Multidisciplinary feasible (MDF) optimization
//! solves the feedback to near machine precision in both unit systems.
//! Compare with a tolerance of 1e-10
//! and check both the stop reason and the extra discipline work.
//! Pass `--output NEW_DIRECTORY` to save each run for inspection.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "support/output.rs"]
mod output;
use designopt_core::Result;
use designopt_mdo::{
    Architecture, Design, Discipline, Input, Output, Problem, SolveOptions, Term, solve,
    write_results,
};
use ndarray::{Array2, Axis, array};

fn conductor(area_ref: f64, flow_ref: f64) -> Result<Problem> {
    let area = Design::new("area", array![1.3 * area_ref])
        .bounds(array![0.75 * area_ref], array![2. * area_ref])
        .scale(array![area_ref]);
    let flow = Design::new("flow", array![1.2 * flow_ref])
        .bounds(array![0.75 * flow_ref], array![2. * flow_ref])
        .scale(array![flow_ref]);
    let power = move |area: f64, mean: f64| 100. * (1. + 0.004 * mean) * area_ref / area;
    let wire = Discipline::new(
        "wire",
        vec!["area".into(), Input::column("rise", 0)],
        vec![Output::new("power", 1).scale(array![100.])],
        move |u| {
            Ok(u.map_axis(Axis(1), |r| power(r[0], r[1]))
                .insert_axis(Axis(1)))
        },
    )
    .algebraic()
    .jacobian(move |u| Ok(array![[-power(u[0], u[1]) / u[0], 0.4 * area_ref / u[0]]]));
    let cooler = Discipline::new(
        "cooler",
        vec!["flow".into(), "power".into()],
        vec![Output::new("rise", 2).scale(array![50., 100.])],
        move |u| {
            Ok(Array2::from_shape_fn((u.nrows(), 2), |(i, j)| {
                let mean = u[[i, 1]] / (2.4 * (u[[i, 0]] / flow_ref));
                if j == 0 { mean } else { 2. * mean }
            }))
        },
    )
    .algebraic()
    .jacobian(move |u| {
        let resistance = flow_ref / (2.4 * u[0]);
        let slope = -u[1] * resistance / u[0];
        Ok(array![[slope, resistance], [2. * slope, 2. * resistance]])
    });
    let cost = Term::new(vec!["area".into(), "flow".into()], 1, move |u| {
        Ok(u.map_axis(Axis(1), |r| {
            2. * r[0] / area_ref + (r[1] / flow_ref).powi(2)
        })
        .insert_axis(Axis(1)))
    })
    .jacobian(move |u| Ok(array![[2. / area_ref, 2. * u[1] / flow_ref.powi(2)]]));
    let peak = Term::new(vec![Input::column("rise", 1)], 1, |u| Ok(&u / 100. - 1.))
        .jacobian(|_| Ok(array![[0.01]]));
    Problem::new(
        vec![area, flow],
        vec![wire, cooler],
        vec![cost],
        vec![peak],
        vec![],
    )
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let output = output::directory()?;
    for (unit_name, units, area, flow) in [
        ("engineering", "mm², L/s", 2., 10.),
        ("si", "SI", 2e-6, 0.01),
    ] {
        let problem = conductor(area, flow)?;
        for analytical in [false, true] {
            let source = if analytical {
                "analytical"
            } else {
                "numerical"
            };
            println!("{units}   {source} derivatives");
            for method in Architecture::ALL {
                let mut options = SolveOptions {
                    analytical,
                    ..Default::default()
                };
                if method == Architecture::Mdf {
                    options.analysis.tolerance = 1e-14;
                }
                let run = solve(&problem, method, array![100., 30., 60.].view(), &options)?;
                let name = method.as_str();
                if let Some(dir) = &output {
                    write_results(dir.join(format!("{unit_name}-{source}-{name}.json")), &run)?;
                }
                let feasible = match run.feasible {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "unchecked",
                };
                print!(
                    "{name:4}  {}  success = {}  feasible = {feasible}  rows = {}",
                    run.status,
                    run.success,
                    run.work.total()
                );
                if let Some(t) = &run.final_observation {
                    print!(
                        "  a = {:.7}  q = {:.7}  peak = {:.7} K  cost = {:.8}",
                        t.values[0] / area,
                        t.values[1] / flow,
                        t.values[4],
                        t.objective_value
                    );
                }
                println!();
            }
        }
    }
    Ok(())
}
