//! Protect native batch tables, shared literal parsing, and fixed-option inheritance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_sso::batch::*;
use designopt_sso::components::ComponentSsoOptions;
use designopt_sso::{BoxSsoOptions, LeannessPolicy, OptimizationPhase};
use ndarray::array;
use std::path::PathBuf;

/// Isolate table files in a unique temporary directory and remove them after the test.
struct TableDirectory(PathBuf);

impl TableDirectory {
    /// Create an empty fixture directory below the operating system temporary directory.
    fn new() -> std::io::Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "designopt-batch-tables-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for TableDirectory {
    /// Remove only this fixture's directory, including files created by native readers and writers.
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Round-trip CSV and XLSX without executing literals, and preserve fixed defaults under blank case cells.
#[test]
fn native_batch_tables_preserve_literals_references_and_fixed_option_inheritance()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let csv = directory.0.join("cases.csv");
    std::fs::write(
        &csv,
        "\u{feff}ID,ReferenceID,number_samples,growth_rate,exploration_samples,maximum_exploration_iterations,maximum_consolidation_iterations,trimming.slack,apply_leanness\n reference ,,4,,[2 4],0,1,0.25,never\ncomparison,reference,,0.0,,,,,\n",
    )?;
    let limits = BatchTableOptions::default();
    let cases = read_batch_cases(&csv, &limits)?;
    assert_eq!(cases[0].id, "reference");
    assert_eq!(cases[1].reference_id.as_deref(), Some("reference"));
    assert_eq!(
        cases[0].options["exploration_samples"],
        BatchOptionValue::Matrix(array![[2.0, 4.0]])
    );
    let fixed = BoxSsoOptions {
        number_samples: 6,
        growth_rate: 0.125,
        ..BoxSsoOptions::default()
    };
    let prepared = prepare_box_batch_cases(&cases, &fixed)?;
    assert_eq!(prepared[0].options.number_samples, 4);
    assert_eq!(prepared[0].options.growth_rate, 0.125);
    assert_eq!(prepared[0].options.exploration_samples, vec![2, 4]);
    assert_eq!(prepared[0].options.maximum_exploration_iterations, Some(0));
    assert_eq!(
        prepared[0].options.maximum_consolidation_iterations,
        Some(1)
    );
    assert_eq!(prepared[0].options.trimming.slack, 0.25);
    assert_eq!(prepared[0].options.apply_leanness, LeannessPolicy::Never);
    assert_eq!(prepared[1].options.number_samples, 6);
    assert_eq!(prepared[1].options.growth_rate, 0.0);
    assert_eq!(fixed.growth_rate, 0.125);
    for extension in ["csv", "xlsx"] {
        let path = directory.0.join(format!("roundtrip.{extension}"));
        write_batch_cases(&path, &cases, &limits)?;
        let reread = read_batch_cases(&path, &limits)?;
        assert_eq!(reread.len(), cases.len());
        for (original, restored) in cases.iter().zip(&reread) {
            assert_eq!(original.id, restored.id);
            assert_eq!(original.reference_id, restored.reference_id);
            assert_eq!(original.options, restored.options);
        }
    }
    assert_eq!(parse_batch_option("  ", &limits)?, BatchOptionValue::Blank);
    assert_eq!(
        parse_batch_option("''", &limits)?,
        BatchOptionValue::Text(String::new())
    );
    assert_eq!(
        parse_batch_option("{true,[1 2];'a''b',[]}", &limits)?,
        BatchOptionValue::Cells(vec![
            vec![
                BatchOptionValue::Boolean(true),
                BatchOptionValue::Matrix(array![[1.0, 2.0]])
            ],
            vec![
                BatchOptionValue::Text("a'b".into()),
                BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)))
            ],
        ])
    );
    Ok(())
}

/// Prepare repeat-last component schedules and reject invalid options and table structure before model work.
#[test]
fn component_table_configuration_preserves_phase_options_and_rejects_invalid_inputs()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let csv = directory.0.join("components.csv");
    std::fs::write(
        &csv,
        "ID,ReferenceID,exploration_samples,maximum_exploration_iterations,maximum_consolidation_iterations,trimming.measure.maximum_evaluations,trimming.measure.prefer_exact,shape_exploration\ncase,,[2 4],1,0,0,false,none\n",
    )?;
    let limits = BatchTableOptions::default();
    let cases = read_batch_cases(&csv, &limits)?;
    let prepared = prepare_component_batch_cases(&cases, &ComponentSsoOptions::default())?;
    let options = &prepared[0].options;
    assert_eq!(options.maximum_exploration_iterations, Some(1));
    assert_eq!(options.maximum_consolidation_iterations, Some(0));
    assert_eq!(options.sample_count(OptimizationPhase::Exploration, 0)?, 2);
    assert_eq!(options.sample_count(OptimizationPhase::Exploration, 8)?, 4);
    assert_eq!(options.trimming.measure.maximum_evaluations, Some(0));
    assert!(!options.trimming.measure.prefer_exact);
    assert!(options.shape_exploration.is_none());
    let mut invalid = cases.clone();
    invalid[0]
        .options
        .insert("unknown_control".into(), BatchOptionValue::Boolean(true));
    let error = prepare_component_batch_cases(&invalid, &ComponentSsoOptions::default())
        .expect_err("unknown option rejects");
    assert!(error.to_string().contains("case"));
    assert!(error.to_string().contains("unknown_control"));
    let mut bounded = limits.clone();
    bounded.literals.max_elements = 1;
    assert!(parse_batch_option("[1 2]", &bounded).is_err());
    let unavailable_output = directory.0.join("rejected.csv");
    assert!(write_batch_cases(&unavailable_output, &cases, &bounded).is_err());
    assert!(!unavailable_output.exists());
    bounded = limits.clone();
    bounded.csv.max_rows = 1;
    assert!(read_batch_cases(&csv, &bounded).is_err());
    for table in [
        "ID,ReferenceID,ID\ncase,,x\n",
        "ID,ReferenceID\ncase,missing\n",
        "ID,ReferenceID\n ,\n",
    ] {
        std::fs::write(&csv, table)?;
        assert!(read_batch_cases(&csv, &limits).is_err());
    }
    Ok(())
}

/// Keep generic configuration preparation available for caller-owned options and function registries.
#[test]
fn generic_batch_preparation_checks_all_cases_and_can_resolve_caller_options() -> Result<()> {
    let cases = [BatchCase::new(
        "custom",
        None,
        [("count".into(), BatchOptionValue::Number(3.0))]
            .into_iter()
            .collect(),
    )?];
    let prepared = prepare_batch_cases(
        &cases,
        &2_usize,
        |options, name, value| {
            assert_eq!(name, "count");
            assert_eq!(value, &BatchOptionValue::Number(3.0));
            *options = 3;
            Ok(())
        },
        |_| Ok(()),
    )?;
    assert_eq!(prepared[0].options, 3);
    Ok(())
}
