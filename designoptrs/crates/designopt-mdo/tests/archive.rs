//! Verify numerical evidence after loading a native archive.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;

use designopt_core::Result;
use designopt_mdo::{
    AnalysisOptions, Architecture, Design, Discipline, Output, Problem, SolveOptions, Term,
    read_results, solve, write_results,
};
use ndarray::array;

struct ArchiveFile(PathBuf);

impl ArchiveFile {
    fn new(name: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("mdo-{name}-{}.json", std::process::id()));
        Self(path)
    }
}

impl Drop for ArchiveFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Keep physical trials and Point endpoints distinct. Reject a changed version or verdict.
#[test]
fn checked_solution_survives_reload() -> Result<()> {
    let model = Problem::new(
        vec![
            Design::new("x", array![1.])
                .bounds(array![-2.], array![2.])
                .scale(array![4.]),
        ],
        vec![
            Discipline::new("first", vec!["x".into()], vec![Output::new("y", 1)], |x| {
                Ok(x.to_owned())
            })
            .algebraic(),
        ],
        vec![Term::new(vec!["y".into()], 1, |y| {
            Ok(y.mapv(|v| (v - 0.5).powi(2)))
        })],
        vec![],
        vec![],
    )?;
    for architecture in Architecture::ALL {
        let file = ArchiveFile::new(architecture.as_str());
        let run = solve(
            &model,
            architecture,
            array![1.].view(),
            &SolveOptions::default(),
        )?;
        assert!(run.success, "{architecture:?} {}", run.status);
        write_results(&file.0, &run)?;
        let loaded = read_results(&file.0)?;
        assert_eq!(loaded.design(), run.design());
        assert_eq!(loaded.objective_value(), run.objective_value());
        assert_eq!(loaded.history[0].packed[0], 1.);
        assert_eq!(
            loaded.point.as_ref().unwrap().counts,
            run.point.as_ref().unwrap().counts
        );
        assert_eq!(
            serde_json::to_value(loaded).unwrap(),
            serde_json::to_value(run).unwrap()
        );
        let mut data: serde_json::Value =
            serde_json::from_slice(&fs::read(&file.0).unwrap()).unwrap();
        let original = data.clone();
        data["result"]["point"]["point"]["data"][0] = 100.0.into();
        fs::write(&file.0, data.to_string()).unwrap();
        assert!(read_results(&file.0).is_err());
        data = original;
        data["result"]["feasible"] = false.into();
        fs::write(&file.0, data.to_string()).unwrap();
        assert!(read_results(&file.0).is_err());
        data["result"]["feasible"] = true.into();
        data["format"] = "unknown".into();
        fs::write(&file.0, data.to_string()).unwrap();
        assert!(read_results(&file.0).is_err());
    }
    Ok(())
}

/// Preserve overflow, skipped downstream outputs and a retry interrupted by its row limit.
#[test]
fn interrupted_feedback_keeps_the_failed_attempt() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![1.])],
        vec![
            Discipline::new("cycle", vec!["y".into()], vec![Output::new("y", 1)], |y| {
                Ok(-&y)
            }),
            Discipline::new("next", vec!["y".into()], vec![Output::new("z", 1)], |y| {
                Ok(y.to_owned())
            }),
        ],
        vec![Term::new(vec!["z".into()], 1, |z| Ok(z.to_owned()))],
        vec![],
        vec![],
    )?;
    for cap in [None, Some(3)] {
        let file = ArchiveFile::new("feedback");
        let primary = AnalysisOptions {
            max_sweeps: 1,
            ..Default::default()
        };
        let options = SolveOptions {
            analysis: primary,
            fallback: Some(primary),
            max_discipline_rows: cap,
            ..Default::default()
        };
        let run = solve(
            &model,
            Architecture::Mdf,
            array![f64::MAX, 0.].view(),
            &options,
        )?;
        write_results(&file.0, &run)?;
        let saved = read_results(&file.0)?;
        assert_eq!(saved.feasible, None);
        assert!(saved.attempts[1].fallback);
        let first = saved.attempts[0].analysis.as_ref().unwrap();
        assert!(first.values[[0, 2]].is_nan());
        assert_eq!(first.scaled_error[0], f64::INFINITY);
        assert_eq!(first.history[0].residuals[[0, 0]], f64::NEG_INFINITY);
        if let Some(limit) = cap {
            assert_eq!(saved.status, "max_discipline_rows");
            assert_eq!(saved.work.total(), limit);
            assert!(saved.attempts[1].analysis.is_none());
        } else {
            assert_eq!(saved.status, "analysis_failed");
            assert!(saved.failed_analysis.is_some());
        }
    }
    Ok(())
}
