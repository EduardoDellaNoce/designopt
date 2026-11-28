//! Protect native batch tables, shared literal parsing, and fixed-option inheritance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_sso::batch::*;
use designopt_sso::components::{ComponentShapeType, ComponentSsoOptions};
use designopt_sso::{
    BoxSsoOptions, GrowthAdaptation, LeannessPolicy, OptimizationPhase, RequirementSpace,
    TrimmingOrderMode, TrimmingPasses,
};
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
        "\u{feff}id,reference_id,number_samples,growth_rate,exploration_samples,maximum_exploration_iterations,maximum_consolidation_iterations,trimming_slack,apply_leanness\n reference ,,4,,[2 4],0,1,0.25,never\ncomparison,reference,,0.0,,,,,\n",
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
        "id,reference_id,exploration_samples,maximum_exploration_iterations,maximum_consolidation_iterations,maximum_function_evaluations,requirement_space,use_shape_samples_exploration\ncase,,[2 4],1,0,Inf,Omega3,false\n",
    )?;
    let limits = BatchTableOptions::default();
    let cases = read_batch_cases(&csv, &limits)?;
    let prepared = prepare_component_batch_cases(&cases, &ComponentSsoOptions::default())?;
    let options = &prepared[0].options;
    assert_eq!(options.maximum_exploration_iterations, Some(1));
    assert_eq!(options.maximum_consolidation_iterations, Some(0));
    assert_eq!(options.sample_count(OptimizationPhase::Exploration, 0)?, 2);
    assert_eq!(options.sample_count(OptimizationPhase::Exploration, 8)?, 4);
    assert_eq!(options.maximum_function_evaluations, None);
    assert_eq!(options.requirement_space, RequirementSpace::Omega3);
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
        "id,reference_id,id\ncase,,x\n",
        "id,reference_id\ncase,missing\n",
        "id,reference_id\n ,\n",
        "ID,ReferenceID\ncase,\n",
    ] {
        std::fs::write(&csv, table)?;
        assert!(read_batch_cases(&csv, &limits).is_err());
    }
    Ok(())
}

/// Translate one table of option names into both Rust option records. Column names are exact; enumerated values
/// follow the choice-name rule, so `OMEGA1` names `Omega1` and `omega 1` names nothing.
/// Regression: a column name matched in another letter case, an enumerated value near miss accepted, or a cap ignored `Inf`,
/// or `growth_adaptation` `[]` failed instead of selecting the default policy of both readers,
/// or padding `[]` fell back to a fixed scalar padding limit instead of meaning no limit.
#[test]
fn option_name_columns_prepare_both_workflows() -> Result<()> {
    let table = |column: &str, value: BatchOptionValue| {
        BatchCase::new(
            "case",
            None,
            [(column.to_owned(), value)].into_iter().collect(),
        )
    };
    let text = |value: &str| BatchOptionValue::Text(value.to_owned());
    let spaces = [table("requirement_space", text("Omega1"))?];
    let boxes = prepare_box_batch_cases(&spaces, &BoxSsoOptions::default())?;
    let components = prepare_component_batch_cases(&spaces, &ComponentSsoOptions::default())?;
    assert_eq!(boxes[0].options.requirement_space, RequirementSpace::Omega1);
    assert_eq!(
        components[0].options.requirement_space,
        RequirementSpace::Omega1
    );
    let folded = [table("requirement_space", text("OMEGA1"))?];
    assert_eq!(
        prepare_box_batch_cases(&folded, &BoxSsoOptions::default())?[0]
            .options
            .requirement_space,
        RequirementSpace::Omega1
    );
    for rejected in ["omega 1", "Omega-1"] {
        let cases = [table("requirement_space", text(rejected))?];
        assert!(prepare_box_batch_cases(&cases, &BoxSsoOptions::default()).is_err());
    }
    // `Inf` on a cap means no limit. The text `none` does not clear a field, and an earlier column name is unknown.
    let fixed = BoxSsoOptions {
        maximum_function_evaluations: Some(10),
        ..BoxSsoOptions::default()
    };
    let unlimited = [table(
        "maximum_function_evaluations",
        BatchOptionValue::Number(f64::INFINITY),
    )?];
    assert_eq!(
        prepare_box_batch_cases(&unlimited, &fixed)?[0]
            .options
            .maximum_function_evaluations,
        None
    );
    for (column, value) in [
        ("maximum_function_evaluations", text("none")),
        ("MaxEvaluations", BatchOptionValue::Number(3.0)),
        ("Number_Samples", BatchOptionValue::Number(3.0)),
        ("growth_rate", BatchOptionValue::Number(f64::INFINITY)),
    ] {
        assert!(prepare_box_batch_cases(&[table(column, value)?], &fixed).is_err());
    }
    // A shape column belongs to component options, so it is an error on a box table.
    let shape = [table("shape_type", text("simple"))?];
    assert!(prepare_box_batch_cases(&shape, &fixed).is_err());
    let prepared = prepare_component_batch_cases(&shape, &ComponentSsoOptions::default())?;
    assert!(prepared[0].options.shape_exploration.is_some());
    let saved = [table("save_design_score", BatchOptionValue::Boolean(true))?];
    let prepared = prepare_box_batch_cases(&saved, &fixed)?;
    assert!(prepared[0].options.save_labels);
    assert!(!prepared[0].options.save_geometry_change);
    // `growth_adaptation` takes the exact policy text. `[]` selects the default `volume`, as `None` does in DesignOptPy.
    let fixed_linear = BoxSsoOptions {
        growth_adaptation: GrowthAdaptation::Linear,
        ..BoxSsoOptions::default()
    };
    let empty = BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)));
    let reset = [table("growth_adaptation", empty)?];
    assert_eq!(
        prepare_box_batch_cases(&reset, &fixed_linear)?[0]
            .options
            .growth_adaptation,
        GrowthAdaptation::Volume
    );
    let conservative = [table("growth_adaptation", text("volume-conservative"))?];
    assert_eq!(
        prepare_component_batch_cases(&conservative, &ComponentSsoOptions::default())?[0]
            .options
            .growth_adaptation,
        GrowthAdaptation::VolumeConservative
    );
    let error = prepare_box_batch_cases(
        &[table("growth_adaptation", text("volume conservative"))?],
        &fixed,
    )
    .expect_err("a name with a space names no growth adaptation");
    assert!(error.to_string().contains("volume-conservative"), "{error}");
    // Padding `[]` means no limit, also when the fixed options hold scalar padding limits.
    let padded = ComponentSsoOptions {
        minimum_padding: 2,
        maximum_padding: Some(5),
        ..ComponentSsoOptions::default()
    };
    let empty = BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)));
    let cleared = BatchCase::new(
        "case",
        None,
        [
            ("minimum_padding".to_owned(), empty.clone()),
            ("maximum_padding".to_owned(), empty),
        ]
        .into_iter()
        .collect(),
    )?;
    let options = &prepare_component_batch_cases(&[cleared], &padded)?[0].options;
    assert_eq!(options.padding_limits(0)?, (0, None));
    Ok(())
}

/// Protects the `number_samples` schedule meaning of DesignOptPy in both workflows.
/// Regression: a vector failed, a fixed component `sample_schedule` hid a case scalar, or `{}` cleared a box schedule.
#[test]
fn number_samples_vector_is_the_schedule_of_phases_without_their_own() -> Result<()> {
    use designopt_sso::components::ComponentCountSchedule;
    let case = |columns: &[(&str, BatchOptionValue)]| {
        BatchCase::new(
            "case",
            None,
            columns
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
        )
    };
    let row = BatchOptionValue::Matrix(array![[2.0, 4.0]]);
    let column = BatchOptionValue::Matrix(array![[2.0], [4.0]]);
    let exploration = OptimizationPhase::Exploration;
    let consolidation = OptimizationPhase::Consolidation;
    let boxes = prepare_box_batch_cases(
        &[case(&[
            ("number_samples", row.clone()),
            ("exploration_samples", BatchOptionValue::Blank),
        ])?],
        &BoxSsoOptions::default(),
    )?;
    let options = &boxes[0].options;
    assert_eq!(options.sample_count(exploration, 0), 2);
    assert_eq!(options.sample_count(exploration, 3), 4);
    assert_eq!(options.sample_count(consolidation, 0), 2);
    // A phase with its own schedule keeps it. Column order has no effect.
    let boxes = prepare_box_batch_cases(
        &[case(&[
            ("number_samples", row.clone()),
            (
                "exploration_samples",
                BatchOptionValue::Matrix(array![[5.0]]),
            ),
        ])?],
        &BoxSsoOptions::default(),
    )?;
    assert_eq!(boxes[0].options.sample_count(exploration, 0), 5);
    assert_eq!(boxes[0].options.sample_count(consolidation, 0), 2);
    assert_eq!(boxes[0].options.sample_count(consolidation, 3), 4);
    let components = prepare_component_batch_cases(
        &[case(&[("number_samples", column)])?],
        &ComponentSsoOptions::default(),
    )?;
    let options = &components[0].options;
    assert_eq!(options.sample_count(exploration, 0)?, 2);
    assert_eq!(options.sample_count(exploration, 3)?, 4);
    assert_eq!(options.sample_count(consolidation, 0)?, 2);
    // A case scalar replaces a fixed schedule.
    let fixed = ComponentSsoOptions {
        sample_schedule: Some(ComponentCountSchedule::Values(vec![9])),
        ..ComponentSsoOptions::default()
    };
    let components = prepare_component_batch_cases(
        &[case(&[("number_samples", BatchOptionValue::Number(3.0))])?],
        &fixed,
    )?;
    assert_eq!(components[0].options.sample_count(exploration, 0)?, 3);
    for value in [
        BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0))),
        BatchOptionValue::Matrix(array![[2.0, 0.0]]),
    ] {
        let cases = [case(&[("number_samples", value)])?];
        let error = prepare_box_batch_cases(&cases, &BoxSsoOptions::default())
            .expect_err("an empty or zero count fails");
        assert!(error.to_string().contains("number_samples"), "{error}");
        assert!(prepare_component_batch_cases(&cases, &ComponentSsoOptions::default()).is_err());
    }
    // `[]` is the only empty schedule. An empty cell `{}` is no vector in either workflow.
    let cases = [case(&[(
        "exploration_samples",
        BatchOptionValue::Cells(Vec::new()),
    )])?];
    assert!(prepare_box_batch_cases(&cases, &BoxSsoOptions::default()).is_err());
    assert!(prepare_component_batch_cases(&cases, &ComponentSsoOptions::default()).is_err());
    Ok(())
}

/// Protects the shared cap rules of `candidate_sampler_options` and `maximum_sampler_evaluations`.
/// Regression: `Inf` silently removed the batch cap in DesignOptRs only, and a zero cap ran until the first sampler call.
#[test]
fn candidate_sampler_caps_follow_the_shared_rules() -> Result<()> {
    let text = |value: &str| BatchOptionValue::Text(value.to_owned());
    let sampler = |key: &str, value: BatchOptionValue| {
        BatchCase::new(
            "case",
            None,
            [(
                "candidate_sampler_options".to_owned(),
                BatchOptionValue::Cells(vec![vec![text(key), value]]),
            )]
            .into_iter()
            .collect(),
        )
    };
    let fixed = ComponentSsoOptions::default();
    let refill = prepare_component_batch_cases(
        &[sampler(
            "maximum_refill_batch_size",
            BatchOptionValue::Number(f64::INFINITY),
        )?],
        &fixed,
    )?;
    assert_eq!(refill[0].options.sampling.maximum_refill_batch_size, None);
    let empty = BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)));
    for value in [
        BatchOptionValue::Number(f64::INFINITY),
        empty,
        BatchOptionValue::Number(0.0),
    ] {
        let error = prepare_component_batch_cases(&[sampler("maximum_batches", value)?], &fixed)
            .expect_err("maximum_batches must be a finite positive integer");
        assert!(
            error.to_string().contains("candidate_sampler_options"),
            "{error}"
        );
    }
    let zero = BatchCase::new(
        "case",
        None,
        [(
            "maximum_sampler_evaluations".to_owned(),
            BatchOptionValue::Number(0.0),
        )]
        .into_iter()
        .collect(),
    )?;
    let error = prepare_component_batch_cases(&[zero], &fixed)
        .expect_err("a zero proposal cap fails before model work");
    assert!(
        error.to_string().contains("maximum_sampler_evaluations"),
        "{error}"
    );
    Ok(())
}

/// Protects the order-independent table rules: save groups, the `shape_type` override, and name checks on blank cells.
/// Regression: a Rust field shared by several save columns took the value of the last sorted column,
/// a phase shape column overrode `shape_type`, and a misspelled column with only blank cells passed silently.
/// Regression: a type column turned shape rows back on that the fixed options removed.
/// Regression: a true `save_evaluation_metadata` cell failed, although Rust records keep the evaluator metadata.
/// A shape type follows the choice-name rule, so the near miss `simple shape` fails.
#[test]
fn save_groups_shape_override_and_blank_columns_follow_the_table_rules()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let flag = BatchOptionValue::Boolean;
    let text = |value: &str| BatchOptionValue::Text(value.to_owned());
    let case = |columns: &[(&str, BatchOptionValue)]| {
        BatchCase::new(
            "case",
            None,
            columns
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
        )
    };
    let fixed_box = BoxSsoOptions {
        save_labels: true,
        ..BoxSsoOptions::default()
    };
    // `save_labels` is true when any nonblank column of its group is true, whatever the column order.
    let labels = |columns: &[(&str, BatchOptionValue)]| -> Result<bool> {
        Ok(prepare_box_batch_cases(&[case(columns)?], &fixed_box)?[0]
            .options
            .save_labels)
    };
    assert!(labels(&[
        ("save_design_score", flag(false)),
        ("save_is_useful", flag(true))
    ])?);
    assert!(labels(&[
        ("save_is_useful", flag(true)),
        ("save_design_score", flag(false))
    ])?);
    assert!(!labels(&[
        ("save_design_score", flag(false)),
        ("save_is_useful", BatchOptionValue::Blank)
    ])?);
    assert!(labels(&[("save_design_score", BatchOptionValue::Blank)])?);
    // Box and component records keep the evaluator metadata, so a true cell sets the shared option.
    let metadata = [case(&[("save_evaluation_metadata", flag(true))])?];
    assert!(
        prepare_box_batch_cases(&metadata, &fixed_box)?[0]
            .options
            .save_evaluation_metadata
    );
    assert!(
        prepare_component_batch_cases(&metadata, &ComponentSsoOptions::default())?[0]
            .options
            .save_evaluation_metadata
    );
    // Rust component results hold no sampling boxes, so only false or blank is accepted.
    let unsupported = "save_sampling_box_before_trim";
    let fixed = ComponentSsoOptions::default();
    assert!(prepare_component_batch_cases(&[case(&[(unsupported, flag(false))])?], &fixed).is_ok());
    let error = prepare_component_batch_cases(&[case(&[(unsupported, flag(true))])?], &fixed)
        .expect_err("an unsupported save request fails");
    assert!(error.to_string().contains(unsupported));
    let trimming = prepare_box_batch_cases(
        &[case(&[
            ("trimming_passes", text("single")),
            ("trimming_order", text("score-descending")),
            (
                "maximum_trimming_passes",
                BatchOptionValue::Number(f64::INFINITY),
            ),
        ])?],
        &BoxSsoOptions::default(),
    )?;
    assert_eq!(trimming[0].options.trimming.passes, TrimmingPasses::Single);
    assert_eq!(
        trimming[0].options.trimming_order,
        TrimmingOrderMode::ScoreDescending
    );
    assert_eq!(trimming[0].options.trimming.maximum_passes, None);

    let fixed_component = ComponentSsoOptions {
        shape_exploration: None,
        ..ComponentSsoOptions::default()
    };
    let component = |columns: &[(&str, BatchOptionValue)]| -> Result<ComponentSsoOptions> {
        Ok(
            prepare_component_batch_cases(&[case(columns)?], &fixed_component)?[0]
                .options
                .clone(),
        )
    };
    let options = component(&[
        ("save_evaluation", flag(true)),
        (
            "save_candidate_regions_before_trim",
            BatchOptionValue::Blank,
        ),
        ("save_candidate_regions_after_trim", flag(false)),
        ("save_trimming_diagnostics", flag(true)),
        ("shape_type_exploration", text("advanced")),
        ("shape_type", text("simple")),
        ("use_shape_samples_exploration", flag(true)),
        (
            "candidate_sampler_options",
            BatchOptionValue::Cells(vec![
                vec![text("maximum_batches"), BatchOptionValue::Number(5.0)],
                vec![
                    text("maximum_refill_batch_size"),
                    BatchOptionValue::Number(7.0),
                ],
            ]),
        ),
        (
            "maximum_sampler_evaluations",
            BatchOptionValue::Number(f64::INFINITY),
        ),
    ])?;
    assert!(options.retain_evaluations);
    assert!(!options.retain_regions);
    assert!(options.trimming.retain_diagnostics);
    assert_eq!(options.shape_exploration, Some(ComponentShapeType::Simple));
    assert_eq!(
        options.shape_consolidation,
        Some(ComponentShapeType::Simple)
    );
    assert_eq!(options.sampling.maximum_batches, Some(5));
    assert_eq!(options.sampling.maximum_refill_batch_size, Some(7));
    assert_eq!(options.sampling.maximum_evaluations, None);
    let options = component(&[
        ("use_shape_samples_exploration", flag(true)),
        ("use_shape_samples_consolidation", flag(false)),
    ])?;
    assert_eq!(
        options.shape_exploration,
        Some(ComponentShapeType::Advanced)
    );
    assert_eq!(options.shape_consolidation, None);
    let empty = BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)));
    let options = component(&[
        ("shape_type", empty.clone()),
        ("shape_type_consolidation", text("advanced")),
    ])?;
    assert_eq!(options.shape_exploration, None);
    assert_eq!(
        options.shape_consolidation,
        Some(ComponentShapeType::Advanced)
    );
    // The fixed options remove the exploration shape rows. A type column alone does not turn them back on.
    let options = component(&[("shape_type_exploration", text("simple"))])?;
    assert_eq!(options.shape_exploration, None);
    let options = component(&[("shape_type", text("simple"))])?;
    assert_eq!(options.shape_exploration, None);
    assert_eq!(
        options.shape_consolidation,
        Some(ComponentShapeType::Simple)
    );
    for (column, value) in [
        ("save_sampling_box_after_trim", flag(true)),
        ("save_candidate_box_before_trim", flag(false)),
        ("trimming_slack", BatchOptionValue::Number(0.1)),
        ("shape_type", text("simple shape")),
        (
            "candidate_sampler_options",
            BatchOptionValue::Cells(vec![vec![
                text("maximum_proposals"),
                BatchOptionValue::Number(5.0),
            ]]),
        ),
    ] {
        assert!(component(&[(column, value)]).is_err(), "{column} must fail");
    }

    // A column with only blank cells is still checked by name.
    let directory = TableDirectory::new()?;
    let csv = directory.0.join("blank.csv");
    let limits = BatchTableOptions::default();
    for (header, workflow_box) in [
        ("NotAnOption", true),
        ("use_padding", true),
        ("trimming_slack", false),
    ] {
        std::fs::write(
            &csv,
            format!("id,reference_id,number_samples,{header}\ncase,,4,\n"),
        )?;
        let cases = read_batch_cases(&csv, &limits)?;
        let error = if workflow_box {
            prepare_box_batch_cases(&cases, &BoxSsoOptions::default())
                .expect_err("blank unknown box column")
        } else {
            prepare_component_batch_cases(&cases, &ComponentSsoOptions::default())
                .expect_err("blank unknown component column")
        };
        assert!(error.to_string().contains(header));
    }
    let output = directory.0.join("written.csv");
    write_batch_cases(&output, &read_batch_cases(&csv, &limits)?, &limits)?;
    assert!(std::fs::read_to_string(&output)?.starts_with("id,reference_id,"));
    Ok(())
}

/// The `growth_adaptation_options` cell sets the minimum growth exponent of the volume policies in both workflows.
///
/// Regression: the shared column is unknown, an unknown key passes, or the exponent reaches the linear policy.
#[test]
fn growth_adaptation_options_cell_sets_the_minimum_exponent() -> Result<()> {
    let text = |value: &str| BatchOptionValue::Text(value.to_owned());
    let case = |key: &str, policy: Option<&str>| {
        let mut columns: BatchConfiguration = [(
            "growth_adaptation_options".to_owned(),
            BatchOptionValue::Cells(vec![vec![text(key), BatchOptionValue::Number(2.0)]]),
        )]
        .into_iter()
        .collect();
        if let Some(policy) = policy {
            columns.insert("growth_adaptation".to_owned(), text(policy));
        }
        BatchCase::new("case", None, columns)
    };
    let cases = [case("minimum_growth_exponent", Some("volume"))?];
    let boxes = prepare_box_batch_cases(&cases, &BoxSsoOptions::default())?;
    assert_eq!(boxes[0].options.minimum_growth_exponent, 2.0);
    let components = prepare_component_batch_cases(&cases, &ComponentSsoOptions::default())?;
    assert_eq!(components[0].options.minimum_growth_exponent, 2.0);
    let error =
        prepare_box_batch_cases(&[case("other", Some("volume"))?], &BoxSsoOptions::default())
            .expect_err("an unknown key fails");
    assert!(
        error
            .to_string()
            .contains("unknown growth_adaptation option: other"),
        "{error}"
    );
    // The linear policy of the case or of the fixed options has no exponent.
    let linear = BoxSsoOptions {
        growth_adaptation: GrowthAdaptation::Linear,
        ..BoxSsoOptions::default()
    };
    for (cases, fixed) in [
        (
            [case("minimum_growth_exponent", Some("linear"))?],
            BoxSsoOptions::default(),
        ),
        ([case("minimum_growth_exponent", None)?], linear),
    ] {
        let error = prepare_box_batch_cases(&cases, &fixed).expect_err("linear has no exponent");
        assert!(
            error
                .to_string()
                .contains("minimum_growth_exponent needs the volume or volume-conservative policy"),
            "{error}"
        );
    }
    Ok(())
}

/// The component column `defer_leanness_updates` sets the leanness update mode; a blank cell keeps the default.
///
/// Regression: the shared column is unknown in component tables.
#[test]
fn defer_leanness_updates_column_sets_the_component_option() -> Result<()> {
    let case = |value: BatchOptionValue| {
        BatchCase::new(
            "case",
            None,
            [("defer_leanness_updates".to_owned(), value)]
                .into_iter()
                .collect(),
        )
    };
    let fixed = ComponentSsoOptions::default();
    let deferred =
        prepare_component_batch_cases(&[case(BatchOptionValue::Boolean(true))?], &fixed)?;
    assert!(deferred[0].options.trimming.defer_leanness_updates);
    let blank = prepare_component_batch_cases(&[case(BatchOptionValue::Blank)?], &fixed)?;
    assert!(!blank[0].options.trimming.defer_leanness_updates);
    // Box tables have no leanness update mode, so the component column fails there.
    let error = prepare_box_batch_cases(
        &[case(BatchOptionValue::Boolean(true))?],
        &BoxSsoOptions::default(),
    )
    .expect_err("a component column fails in a box table");
    assert!(
        error.to_string().contains("defer_leanness_updates"),
        "{error}"
    );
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

/// Return the parsed reference-vector file `name` of this crate.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("vector file")).expect("vector JSON")
}

/// Convert one vector option value into the native literal: `null` is blank, a number, text, or a Boolean.
fn vector_option(value: &serde_json::Value) -> BatchOptionValue {
    match value {
        serde_json::Value::Null => BatchOptionValue::Blank,
        serde_json::Value::Bool(value) => BatchOptionValue::Boolean(*value),
        serde_json::Value::Number(value) => BatchOptionValue::Number(value.as_f64().unwrap()),
        serde_json::Value::String(value) => BatchOptionValue::Text(value.clone()),
        other => panic!("unsupported vector option {other}"),
    }
}

/// Assert that `cases` equal the expected cases of the G044 layout. A vector `reference_id` of `""` is `None`.
fn assert_vector_cases(
    cases: &[BatchCase<BatchConfiguration>],
    expected: &serde_json::Value,
    name: &str,
) {
    let expected = expected.as_array().unwrap();
    assert_eq!(cases.len(), expected.len(), "{name}");
    for (case, expected) in cases.iter().zip(expected) {
        assert_eq!(case.id, expected["id"].as_str().unwrap(), "{name}");
        let reference = expected["reference_id"].as_str().unwrap();
        assert_eq!(
            case.reference_id.as_deref(),
            (!reference.is_empty()).then_some(reference),
            "{name}"
        );
        let options = expected["options"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), vector_option(value)))
            .collect::<BatchConfiguration>();
        assert_eq!(case.options, options, "{name}");
    }
}

/// Write the OpenDocument archive of one G332 vector case: `mimetype` first and stored, then the other members with
/// deflate. A `null` member text writes no member.
fn write_opendocument_case(path: &std::path::Path, case: &serde_json::Value) {
    use std::io::Write;
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("mimetype", stored).unwrap();
    zip.write_all(case["mimetype"].as_str().unwrap().as_bytes())
        .unwrap();
    for (member, key) in [
        ("META-INF/manifest.xml", "manifest_xml"),
        ("content.xml", "content_xml"),
        ("styles.xml", "styles_xml"),
    ] {
        if let Some(text) = case[key].as_str() {
            zip.start_file(member, deflated).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
    }
    std::fs::write(path, zip.finish().unwrap().into_inner()).unwrap();
}

/// The `batch-table` case of `G332-opendocument-readers.json` read from an `.ods` file gives the cases of
/// DesignOptPy: the first sheet in document order, a blank reference as `None`, `100` as the number `100.0`, and a
/// blank cell as `Blank`; the second sheet is not read. The `batch-error-cell` case, with one error result
/// (`calcext:value-type="error"`) in an option cell, returns `InvalidInput`. Comparison: exact.
/// Regression: an `.ods` batch table is rejected, or an error result reads as option text.
#[test]
fn opendocument_batch_tables_follow_the_python_reference_vector()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let vector = reference_vector("G332-opendocument-readers.json");
    for case in vector["cases"].as_array().unwrap() {
        if case["reader"] != "read_batch_cases" {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let path = directory.0.join(format!("{name}.ods"));
        write_opendocument_case(&path, case);
        let result = read_batch_cases(&path, &BatchTableOptions::default());
        if case.get("error").is_some() {
            assert!(
                matches!(result, Err(designopt_core::DesignOptError::InvalidInput(_))),
                "{name}"
            );
        } else {
            assert_vector_cases(&result?, &case["expected"], name);
        }
    }
    Ok(())
}

/// Return the message of an `InvalidInput` error, and fail the test for any other result.
fn invalid_input_message<T: std::fmt::Debug>(result: Result<T>) -> String {
    match result {
        Err(designopt_core::DesignOptError::InvalidInput(message)) => message,
        other => panic!("expected an input error, got {other:?}"),
    }
}

/// Every case of `G044-delimited-batch-tables.json` reads as DesignOptPy reads it: the comma of `.csv`, the tab of
/// `.tsv`, the detected delimiter of `.txt` and `.dat` (the most frequent of tab, semicolon, comma, and vertical
/// bar outside double quotes, ties in that order, after a byte order mark), and an explicit `delimiter`. An error
/// case returns `InvalidInput`. Fixture: each case text written byte for byte to `table<suffix>`. Comparison:
/// identifiers, references (`""` is `None`), and option values exactly.
/// Regression: the Rust suffix rule or detection differs from DesignOptPy, so a `.tsv`, `.txt`, or `.dat` table is
/// rejected or a semicolon table is split at commas.
#[test]
fn text_batch_tables_follow_the_python_reference_vectors()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let vector = reference_vector("G044-delimited-batch-tables.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let path = directory
            .0
            .join(format!("table{}", case["suffix"].as_str().unwrap()));
        std::fs::write(&path, case["text"].as_str().unwrap())?;
        let options = BatchTableOptions {
            delimiter: case["delimiter"].as_str().map(|text| text.as_bytes()[0]),
            ..BatchTableOptions::default()
        };
        let result = read_batch_cases(&path, &options);
        if case.get("error").is_some() {
            invalid_input_message(result);
        } else {
            assert_vector_cases(&result?, &case["expected"], name);
        }
        std::fs::remove_file(&path)?;
    }
    Ok(())
}

/// An explicit `delimiter` reads a semicolon `.csv` table, and every conflict between the delimiter sources is an
/// input error with its shared text: `delimiter` with an `.xlsx` path, a non-default `csv.delimiter`, an invalid
/// `delimiter` byte, and `delimiter` for `write_batch_cases`, which then creates no file.
/// Regression: two delimiter sources conflict silently, or the writer ignores the field.
#[test]
fn explicit_delimiter_is_checked_and_csv_delimiter_must_stay_comma()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let csv = directory.0.join("cases.csv");
    std::fs::write(&csv, "id;reference_id;number_samples\nA;;100\n")?;
    let semicolon = BatchTableOptions {
        delimiter: Some(b';'),
        ..BatchTableOptions::default()
    };
    let cases = read_batch_cases(&csv, &semicolon)?;
    assert_eq!(cases[0].id, "A");
    assert_eq!(
        cases[0].options["number_samples"],
        BatchOptionValue::Number(100.0)
    );
    // Without the delimiter, the comma rule of `.csv` leaves one header, so the exact headers are missing.
    assert!(read_batch_cases(&csv, &BatchTableOptions::default()).is_err());
    let workbook = directory.0.join("cases.xlsx");
    write_batch_cases(&workbook, &cases, &BatchTableOptions::default())?;
    assert_eq!(
        invalid_input_message(read_batch_cases(&workbook, &semicolon)),
        "delimiter applies only to delimited text tables (.csv, .tsv, .txt, .dat)"
    );
    let mut csv_delimiter = BatchTableOptions::default();
    csv_delimiter.csv.delimiter = b';';
    assert_eq!(
        invalid_input_message(read_batch_cases(&csv, &csv_delimiter)),
        "batch tables take their delimiter from BatchTableOptions::delimiter; \
         leave csv.delimiter at its default comma"
    );
    for byte in [b'"', b'\n', b'\r', 0, 0xE9] {
        let invalid = BatchTableOptions {
            delimiter: Some(byte),
            ..BatchTableOptions::default()
        };
        assert_eq!(
            invalid_input_message(read_batch_cases(&csv, &invalid)),
            "delimiter must be one ASCII character other than a double quote, a line break, or NUL"
        );
    }
    let written = directory.0.join("written.csv");
    assert_eq!(
        invalid_input_message(write_batch_cases(&written, &cases, &semicolon)),
        "delimiter applies only to reading batch tables; \
         write_batch_cases writes comma-separated .csv tables"
    );
    assert!(
        invalid_input_message(write_batch_cases(&written, &cases, &csv_delimiter))
            .contains("csv.delimiter")
    );
    assert!(!written.exists());
    Ok(())
}

/// A legacy `.xls` or binary `.xlsb` path, also with an explicit delimiter, fails with the message of DesignOptPy
/// that names the conversion to `.xlsx`, before any file access.
/// Regression: a legacy workbook fails with an unclear message, or the delimiter message hides the format error.
#[test]
fn unsupported_batch_formats_name_the_conversion() {
    let message = "batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks \
                   (.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx";
    for (path, delimiter) in [
        ("cases.xls", None),
        ("cases.xlsb", None),
        ("cases.XLS", Some(b';')),
    ] {
        let options = BatchTableOptions {
            delimiter,
            ..BatchTableOptions::default()
        };
        assert_eq!(
            invalid_input_message(read_batch_cases(path, &options)),
            message,
            "{path}"
        );
    }
}

/// An `.xlsx` table copied to `.xltx` and `.xltm` names reads as the same cases, because the Excel templates use
/// the archive format of `.xlsx` and `.xlsm`. Fixture: a two-case table written by `write_batch_cases`.
/// Regression: the suffix rule rejects a template workbook.
#[test]
fn workbook_template_suffixes_read_as_workbooks()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let directory = TableDirectory::new()?;
    let cases = vec![
        BatchCase::new(
            "A",
            None,
            [("number_samples".to_owned(), BatchOptionValue::Number(4.0))]
                .into_iter()
                .collect(),
        )?,
        BatchCase::new(
            "B",
            Some("A".into()),
            [("trimming_slack".to_owned(), BatchOptionValue::Number(0.25))]
                .into_iter()
                .collect(),
        )?,
    ];
    let workbook = directory.0.join("cases.xlsx");
    write_batch_cases(&workbook, &cases, &BatchTableOptions::default())?;
    let expected = read_batch_cases(&workbook, &BatchTableOptions::default())?;
    for suffix in ["xltx", "xltm"] {
        let template = directory.0.join(format!("cases.{suffix}"));
        std::fs::copy(&workbook, &template)?;
        let read = read_batch_cases(&template, &BatchTableOptions::default())?;
        assert_eq!(read.len(), expected.len(), "{suffix}");
        for (case, expected) in read.iter().zip(&expected) {
            assert_eq!(case.id, expected.id, "{suffix}");
            assert_eq!(case.reference_id, expected.reference_id, "{suffix}");
            assert_eq!(case.options, expected.options, "{suffix}");
        }
    }
    Ok(())
}
