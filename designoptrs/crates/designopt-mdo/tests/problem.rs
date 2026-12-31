//! Check packed model declarations and analysis dependencies.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_mdo::{Design, Discipline, Group, Input, Output, Problem, Term, analyze};
use ndarray::{Array1, Array2, ArrayView2, array};

fn unused(_: ArrayView2<f64>) -> Result<Array2<f64>> {
    panic!("Compiling a graph must not evaluate callbacks.");
}

/// Term inputs and cross-group dependencies must not enter the feedback equations.
#[test]
fn feedback_contains_only_components_read_within_a_group() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![0., 1.])],
        vec![
            Discipline::new(
                "sink",
                vec![Input::column("pair", 1)],
                vec![Output::new("z", 1)],
                unused,
            ),
            Discipline::new(
                "pair",
                vec!["r".into(), "feed".into()],
                vec![Output::new("pair", 2)],
                unused,
            ),
            Discipline::new(
                "return",
                vec![Input::column("pair", 0), Input::column("pair", 0)],
                vec![Output::new("r", 1)],
                unused,
            ),
            Discipline::new(
                "source",
                vec!["x".into()],
                vec![Output::new("feed", 1)],
                unused,
            ),
            Discipline::new("self", vec!["w".into()], vec![Output::new("w", 1)], unused),
            Discipline::new("constant", vec![], vec![Output::new("c", 1)], unused),
        ],
        vec![Term::new(vec!["z".into(), "c".into()], 1, unused)],
        vec![],
        vec![],
    )?;
    assert_eq!(model.coupling_columns(), &[3, 4, 5, 6, 7]);
    // The pair group becomes ready after the source. It waits for the next layer.
    assert_eq!(
        model.groups(),
        &[
            Group {
                disciplines: vec![3],
                feedback: vec![]
            },
            Group {
                disciplines: vec![4],
                feedback: vec![7]
            },
            Group {
                disciplines: vec![5],
                feedback: vec![]
            },
            Group {
                disciplines: vec![1, 2],
                feedback: vec![3, 5]
            },
            Group {
                disciplines: vec![0],
                feedback: vec![]
            },
        ]
    );
    Ok(())
}

/// A producer declared last must supply the requested columns for every batch row.
#[test]
fn local_columns_keep_vector_order_and_repeated_components() -> Result<()> {
    let model = Problem::new(
        vec![
            Design::new("x", array![2., 3.])
                .bounds(array![0.], array![5.])
                .scale(array![1., 10.]),
        ],
        vec![
            Discipline::new(
                "reader",
                vec![Input::column("y", 1), "x".into(), Input::column("y", 1)],
                vec![Output::new("result", 4)],
                |v| Ok(v.to_owned()),
            ),
            Discipline::new(
                "source",
                vec!["x".into()],
                vec![Output::new("y", 2).scale(array![2.])],
                |v| Ok(v.mapv(|x| x * 2.)),
            ),
        ],
        vec![],
        vec![],
        vec![],
    )?;
    assert_eq!(model.design_names(), &["x[0]", "x[1]"]);
    assert_eq!(
        model.output_names(),
        &[
            "result[0]",
            "result[1]",
            "result[2]",
            "result[3]",
            "y[0]",
            "y[1]"
        ]
    );
    assert_eq!(model.design_scales(), &array![1., 10.]);
    assert_eq!(model.output_scales(), &array![1., 1., 1., 1., 2., 2.]);
    assert_eq!(model.design_bounds().1, &array![5., 5.]);
    let result = analyze(
        &model,
        array![[2., 3.], [1., 4.]].view(),
        Array1::zeros(6).view(),
        &Default::default(),
        &Default::default(),
    )?;
    assert_eq!(
        result.values,
        array![
            [2., 3., 6., 2., 3., 6., 4., 6.],
            [1., 4., 8., 1., 4., 8., 2., 8.]
        ]
    );
    Ok(())
}

/// Invalid components, scales and bounds must fail without evaluating a callback.
#[test]
fn invalid_references_and_component_name_collisions_fail_before_analysis() {
    for (input, output) in [
        ("missing".into(), Output::new("y", 1)),
        (Input::column("x", 2), Output::new("y", 1)),
        ("x".into(), Output::new("x[0]", 1)),
        ("x".into(), Output::new("y", 0)),
        ("x".into(), Output::new("y", 2).scale(array![1., 0.])),
        (
            "x".into(),
            Output::new("y", 1).bounds(array![1.], array![-1.]),
        ),
    ] {
        let model = Problem::new(
            vec![Design::new("x", array![1., 2.])],
            vec![Discipline::new(
                "analysis",
                vec![input],
                vec![output],
                unused,
            )],
            vec![],
            vec![],
            vec![],
        );
        assert!(matches!(model, Err(DesignOptError::InvalidInput(_))));
    }
}

/// A wrong width or a nonfinite response must not enter a coupled solution.
#[test]
fn invalid_batch_results_report_model_evaluation_failure() -> Result<()> {
    for response in [array![[1., 2.]], array![[f64::NAN]]] {
        let model = Problem::new(
            vec![Design::new("x", array![1.])],
            vec![Discipline::new(
                "analysis",
                vec![],
                vec![Output::new("y", 1)],
                move |_| Ok(response.clone()),
            )],
            vec![],
            vec![],
            vec![],
        )?;
        let result = analyze(
            &model,
            array![[1.]].view(),
            array![0.].view(),
            &Default::default(),
            &Default::default(),
        );
        assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
    }
    Ok(())
}
