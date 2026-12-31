//! Which monolithic and distributed methods recover the Sellar reference solution?
//!
//! The first discipline computes y1 = z1² + z2 + x - 0.2 y2.
//! The second computes y2 = sqrt(abs(y1)) + z1 + z2. The absolute value
//! allows negative trials. The requirement y1 >= 3.16 excludes them at
//! a solution. Minimize x² + z2 + y1 + exp(-y2) with y2 <= 24.
//!
//! At the published solution x and z2 vanish and y1 = 3.16. Substitution
//! gives z1² - 0.2 z1 = 3.16 + 0.2 sqrt(3.16). Take the positive root.
//! See Gray et al., NASA/TM-2012-217652, Table 4 and Appendix A.
//!
//! Each method starts from z = (5, 2), x = 1 and targets (1, 1).
//! Each method can spend 250,000 rows. Distributed methods have separate
//! limits of 500 sweeps and 1,200 system trials. Set `--max-discipline-rows 2500`
//! to see which methods stop before feasibility. Compare the last cost with
//! the best feasible cost, including solver probes.
//! A dash means no such check exists. One row is one discipline sample.
//! One start and one set of options cannot establish a ranking.
//! Use `--output NEW_DIRECTORY` to save the runs and plot the reopened checks.
//! The enhanced collaborative method and both penalty methods initially
//! give the first discipline both requirements. Repeat with `--split` to
//! assign each requirement to the discipline that produces its response.
//! Compare the work and stop reasons for these three methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "support/sellar.rs"]
mod model;
mod support;

use designopt_mdo::{
    Architecture, Aso, Atc, Bliss, Bliss2000, Co1, Co2, CoordinationOptions, Csso, Decomposition,
    Distributed, Eco, Epd, Ipd, Problem, Qsd, SolveOptions, SubproblemSolver, coordinate,
    read_coordination_results, read_results, solve, write_coordination_results, write_results,
};
use ndarray::array;
use std::path::PathBuf;

const ROW_LIMIT: usize = 250_000;

fn cases(p: &Problem, split: bool) -> Vec<(Distributed, Decomposition)> {
    let shared = Decomposition::shared(p);
    // Both disciplines use z. Only the first uses x.
    let mut local = shared.clone();
    local.designs[2] = Some(0);
    // The first discipline sees y2 through the incoming target.
    let mut constraints = shared.clone();
    constraints.inequalities = vec![Some(0), Some(if split { 1 } else { 0 })];
    let mut penalty = constraints.clone();
    penalty.designs[2] = Some(0);
    penalty.objectives[0] = Some(0);

    vec![
        (Distributed::Aso(Aso::new("first")), local.clone()),
        (Distributed::Atc(Atc::default()), local.clone()),
        // The lower bound on x meets the active requirement on y1.
        // Check full stationarity before asking for another local sensitivity.
        (
            Distributed::Bliss(Bliss {
                stationarity_tolerance: Some(1e-7),
                ..Default::default()
            }),
            local.clone(),
        ),
        // A radius of three includes the solution but excludes every
        // feasible point of the first linearization about targets (1, 1).
        // All designs are shared here, so only response fitting is needed.
        (
            Distributed::Bliss2000(Bliss2000 {
                radius: 4.,
                ..Default::default()
            }),
            shared.clone(),
        ),
        (
            Distributed::Co1(Co1 {
                relaxation: 0.,
                relaxation_schedule: vec![0.1, 0.001, 1e-5, 1e-7],
            }),
            local.clone(),
        ),
        (
            Distributed::Co2(Co2 {
                relaxation: 0.,
                relaxation_schedule: vec![0.1_f64.powi(2), 0.001_f64.powi(2)],
            }),
            local.clone(),
        ),
        (
            Distributed::Csso(Csso {
                limit_search: true,
                step: 1.25,
                ..Default::default()
            }),
            local,
        ),
        (
            Distributed::Eco(Eco {
                model_couplings: true,
                elastic_weight: 20.,
                ..Default::default()
            }),
            constraints,
        ),
        (Distributed::Epd(Epd::default()), penalty.clone()),
        (Distributed::Ipd(Ipd::default()), penalty),
        (Distributed::Qsd(Qsd::default()), shared),
    ]
}

fn options(method: &Distributed, row_limit: usize) -> CoordinationOptions {
    let mut options = CoordinationOptions {
        max_iterations: 500,
        max_system_evaluations: 1200,
        max_discipline_rows: Some(row_limit),
        ..Default::default()
    };
    let both = |solver: SubproblemSolver| {
        [("first".into(), solver.clone()), ("second".into(), solver)].into()
    };
    let cobyqa = |max_iterations, final_radius| SubproblemSolver::Cobyqa {
        max_iterations,
        initial_radius: 1.,
        final_radius,
    };
    let retry = |objective_tolerance, final_radius| SubproblemSolver::SqpWithRetry {
        max_iterations: 300,
        objective_tolerance,
        initial_radius: 0.1,
        final_radius,
    };
    match method {
        Distributed::Atc(_) => {
            // Avoid resolving tiny cost changes in every alternating update.
            // The final physical agreement tolerance stays at 1e-6.
            options.system_solver = SubproblemSolver::Sqp {
                max_iterations: 500,
                objective_tolerance: 1e-11,
            };
            options.discipline_solvers = both(options.system_solver.clone());
        }
        Distributed::Co1(_) | Distributed::Co2(_) => {
            // Tighten agreement in stages. A derivative-free system search
            // avoids differentiating nearly flat squared distances.
            options.system_solver = cobyqa(1200, 1e-7);
            options.discipline_solvers = both(retry(1e-11, 1e-7));
        }
        Distributed::Eco(_) => {
            options.discipline_solvers = both(retry(1e-14, 1e-7));
        }
        Distributed::Epd(_) => {
            options.system_solver = retry(1e-14, 1e-8);
            options.discipline_solvers = both(options.system_solver.clone());
        }
        Distributed::Ipd(_) => {
            // Resolve the inner optima more closely than the system trials.
            options.system_solver = cobyqa(600, 1e-6);
            options.discipline_solvers = both(cobyqa(500, 1e-8));
        }
        _ => {}
    }
    options
}

fn report(
    name: &str,
    status: &str,
    feasible: Option<bool>,
    last: Option<f64>,
    best: Option<f64>,
    rows: usize,
) {
    let feasible = match feasible {
        Some(true) => "yes",
        Some(false) => "no",
        None => "-",
    };
    let cost = |value: Option<f64>| value.map_or_else(|| "-".into(), |v| format!("{v:.7}"));
    let last = cost(last);
    let best = cost(best);
    println!("{name:10} {status:30} {feasible:8} {last:13} {best:13} {rows:7}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut split = false;
    let mut limit = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        if flag == "--split" && !split {
            split = true;
        } else if flag == "--max-discipline-rows" && limit.is_none() {
            let value = args.next().ok_or("Missing row limit")?;
            limit = Some(
                value
                    .to_str()
                    .ok_or("Invalid row limit")?
                    .parse::<usize>()?,
            );
        } else if flag == "--output" && output.is_none() {
            output = Some(PathBuf::from(
                args.next().ok_or("Missing output directory")?,
            ));
        } else {
            return Err(
                "Expected --split, --max-discipline-rows N or --output NEW_DIRECTORY".into(),
            );
        }
    }
    if let Some(dir) = &output {
        std::fs::create_dir(dir)?;
    }
    let row_limit = limit.unwrap_or(ROW_LIMIT);
    let p = model::sellar()?;
    let y1 = 3.16_f64;
    let z1 = 0.1 + (0.01 + y1 + 0.2 * y1.sqrt()).sqrt();
    let y2 = z1 + y1.sqrt();
    println!(
        "Reference z1 = {z1:.7}, y2 = {y2:.7}, cost = {:.7}",
        y1 + (-y2).exp()
    );
    println!("Independent subspaces (MDOIS) skipped because both disciplines use z.");
    let owner = if split {
        "each producer"
    } else {
        "first discipline"
    };
    println!("Requirement owners for ECO, EPD and IPD: {owner}");
    println!(
        "Method     Stop                           Feasible Last cost     Best feasible    Rows"
    );
    let start = array![1., 1.];
    let monolithic = SolveOptions {
        max_discipline_rows: Some(row_limit),
        ..Default::default()
    };
    for method in Architecture::ALL {
        let name = method.as_str();
        let mut run = solve(&p, method, start.view(), &monolithic)?;
        if let Some(dir) = &output {
            let path = dir.join(format!("{name}.json"));
            write_results(&path, &run)?;
            run = read_results(path)?;
            support::plot_progress("Sellar", &run)?.write(dir.join(format!("{name}.svg")))?;
        }
        report(
            name,
            &run.status,
            run.feasible,
            run.objective_value(),
            run.best_feasible.as_ref().map(|r| r.objective_value),
            run.work.total(),
        );
    }
    for (method, owners) in cases(&p, split) {
        let name = method.as_str();
        let options = options(&method, row_limit);
        let mut run = coordinate(&p, method, &owners, start.view(), &options)?;
        if let Some(dir) = &output {
            let path = dir.join(format!("{name}.json"));
            write_coordination_results(&path, &run)?;
            run = read_coordination_results(path)?;
            support::plot_coordination_progress("Sellar", &run)?
                .write(dir.join(format!("{name}.svg")))?;
        }
        report(
            name,
            &run.status,
            run.feasible,
            run.objective_value(),
            run.best_feasible.as_ref().map(|r| r.objective_value),
            run.work.total(),
        );
    }
    Ok(())
}
