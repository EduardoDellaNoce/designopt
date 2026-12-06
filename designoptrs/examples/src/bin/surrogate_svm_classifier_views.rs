//! Fit support vector machine classifiers to a circle and a sphere and draw their boundaries.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_svm_classifier_views`.
//!
//! Problem: the lesson draws `--samples` designs (default 150) uniformly in `[-1, 1]^2` and labels a design true when
//! `x_1^2 + x_2^2 <= 0.5`: inside a circle of radius `sqrt(0.5)`, about 0.707. It then draws the same number of designs
//! uniformly in `[-1, 1]^3` from the same generator and labels a design true when `x_1^2 + x_2^2 + x_3^2 <= 0.6`:
//! inside a sphere of radius `sqrt(0.6)`, about 0.775. For each case it fits a two-class support vector machine (SVM)
//! with `train_svm_classifier` and reports its training accuracy, the fraction of training designs whose predicted
//! label equals the true label.
//!
//! Model: the classifier uses a radial basis function (RBF) kernel, also called a Gaussian kernel,
//! `exp(-gamma ||u - v||^2)`, on standardized designs. The lesson fixes the box constraint `C = 1` and the kernel
//! scale 1, that is `gamma = 1 / 1^2 = 1` in standardized units, and runs no hyperparameter search. The trainer weights
//! the two classes equally (`balance_classes`, the default), and it standardizes each design column with the
//! class-weighted mean and standard deviation.
//!
//! Theory: an SVM computes a signed score for each design. The sign of the score selects the class, so the zero-score
//! level set is the decision boundary. The RBF kernel lets the boundary curve around a region such as a circle or a
//! sphere. Support vectors are the training designs with nonzero weight in the score; only they determine the
//! boundary. The figures sample the classifier on a grid over the training range and draw the accepted region with its
//! interpolated boundary: 201 nodes per axis in 2-D, 41 in 3-D. The grid resolution limits how closely the drawn
//! boundary follows the fitted score. Training accuracy measures the fit to the training designs only; it does not
//! validate predictions for new designs. A finite random sample can contain only one class, and a two-class fit then
//! cannot run. The lesson checks for this case before the run starts and returns an input error.
//!
//! A plain run records its console lines and two figures in a new run folder below `RESULTS`, then opens the figure
//! index:
//!
//! - `svm_classifier_2d.svg`: two panels under the title "SVM classifier in 2-D". The left panel shows the accepted
//!   region of the classifier with its boundary over the training range; the right panel shows the training designs
//!   (accepted designs inside the circle as green circles, rejected designs as red crosses) and the support vectors as
//!   dark grey rings. Both panels use the same ranges and equal axis scales.
//! - `svm_classifier_3d.svg`: one view of the 3-D case with the accepted region (opacity 0.2), the queried envelope,
//!   the training designs, and the support vectors, seen from azimuth -55 degrees and elevation 24 degrees.
//!
//! The two figure grids classify 40401 and 68921 designs. In the debug build of `cargo run` they take most of the run
//! time of a saved run, about 15 times the time of `tutorial_02_box_solution_space`. `--no-save` draws no figure.
//!
//! Options: `--samples N` (an integer of at least 20, default 150), `--seed S` (an unsigned integer, default 7),
//! `--help`, and the common `--no-show`, `--no-save`, and `--output DIRECTORY`. The seed feeds one `ChaCha8Rng`. Change
//! `--samples` or `--seed` and watch how the boundary and the support vectors change.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{FigureColumn, FigureShape, nearest_shape_height};
use designopt_plotting::{
    AxesOptions, Camera3d, CandidatePlotOptions, CandidateSliceData, ClassLabels, FigureOptions,
    candidate_slice, candidate_slice_scene, candidate_slice_svg, classifier_training_scene,
    classifier_training_svg, scene3d_svg, svg_grid_with_title,
};
use designopt_surrogate::{
    ClassifierModel, SvmClassifier, SvmClassifierOptions, train_svm_classifier,
};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Squared radius of the circle that holds the positive 2-D designs.
const CIRCLE_SQUARED_RADIUS: f64 = 0.5;

/// Squared radius of the sphere that holds the positive 3-D designs.
const SPHERE_SQUARED_RADIUS: f64 = 0.6;

/// Smallest accepted sample count of each case.
const MINIMUM_SAMPLES: usize = 20;

/// The lesson options and the common run options. Reading them creates no file.
struct Arguments {
    /// Training designs of each case, at least [`MINIMUM_SAMPLES`].
    samples: usize,
    /// Seed of the one generator of both design samples.
    seed: u64,
    /// The common options `--no-show`, `--no-save`, and `--output DIRECTORY`.
    run: RunOptions,
}

/// Read the command words and return `None` after the help text.
///
/// Output: the lesson options. Errors: an input error for a missing or invalid value of `--samples` (an integer of at
/// least 20) or `--seed` (an unsigned integer), for an error of a common option, and for an unknown word.
fn arguments() -> Result<Option<Arguments>> {
    let mut arguments = Arguments {
        samples: 150,
        seed: 7,
        run: RunOptions::new(
            env!("CARGO_BIN_NAME"),
            Capabilities {
                diagnostics: false,
                figures: true,
            },
        ),
    };
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if arguments.run.accept(&flag, &mut inputs)? {
            continue;
        }
        let text = flag.to_string_lossy();
        match text.as_ref() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "SVM classifier views of a circle and a sphere\n\n--samples N         Training designs of each case, an integer of at least 20 (default 150)\n--seed S            Seed of the design generator, an unsigned integer (default 7)\n--no-show           Save the run folder, but do not open the figure index\n--no-save           Write no file\n--output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS\n\nA plain run saves Console Output.txt, svm_classifier_2d.svg, and svm_classifier_3d.svg into\nRESULTS/surrogate_svm_classifier_views/YYYY-MM-DD_HH-MM-SS and opens the figure index."
                );
                return Ok(None);
            }
            "--samples" | "--seed" => {
                let value = inputs.next().ok_or_else(|| {
                    DesignOptError::InvalidInput(format!("{text} requires a value"))
                })?;
                let value = value.to_string_lossy();
                if text == "--samples" {
                    arguments.samples = value
                        .parse::<usize>()
                        .ok()
                        .filter(|&count| count >= MINIMUM_SAMPLES)
                        .ok_or_else(|| {
                            DesignOptError::InvalidInput(format!(
                                "--samples must be an integer of at least {MINIMUM_SAMPLES}, not {value:?}"
                            ))
                        })?;
                } else {
                    arguments.seed = value.parse::<u64>().map_err(|_| {
                        DesignOptError::InvalidInput(format!(
                            "--seed must be an unsigned integer, not {value:?}"
                        ))
                    })?;
                }
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {text:?}; this lesson accepts --samples N, --seed S, --help, {}",
                    arguments.run.accepted_options()
                )));
            }
        }
    }
    Ok(Some(arguments))
}

/// Return the label of each design row: true when its squared norm is at most `squared_radius`.
fn inside(designs: ArrayView2<'_, f64>, squared_radius: f64) -> Vec<bool> {
    designs
        .rows()
        .into_iter()
        .map(|row| row.dot(&row) <= squared_radius)
        .collect()
}

/// Return the box of the column minima and maxima of finite designs: the training range of the figures.
fn training_envelope(designs: ArrayView2<'_, f64>) -> Result<DesignBox> {
    let lower = designs.fold_axis(Axis(0), f64::INFINITY, |low, &value| low.min(value));
    let upper = designs.fold_axis(Axis(0), f64::NEG_INFINITY, |high, &value| high.max(value));
    DesignBox::new(lower, upper)
}

/// Classify the grid nodes of the training envelope with the fitted classifier.
///
/// Inputs: the classifier, the design space, the training designs, and the grid step as a fraction of each envelope
/// side. Output: the accepted region of the classifier on a grid of `1 / step + 1` nodes per axis, with every
/// coordinate displayed. The SVM decision is positive for the true class, and the slice expects scores that are at
/// most zero for accepted nodes, so the score is the negated decision.
fn decision_slice(
    model: &SvmClassifier,
    design_space: &DesignBox,
    designs: ArrayView2<'_, f64>,
    step_size: f64,
) -> Result<CandidateSliceData> {
    let dimension = designs.ncols();
    let dimensions: Vec<usize> = (0..dimension).collect();
    let mut classify = |nodes: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let prediction = model.classify(nodes)?;
        Ok((
            prediction.labels.to_vec(),
            prediction.decision.mapv(|decision| -decision).to_vec(),
        ))
    };
    candidate_slice(
        design_space,
        &training_envelope(designs)?,
        &dimensions,
        &vec![0.0; dimension],
        &mut classify,
        &CandidatePlotOptions {
            step_size: Some(step_size),
            ..Default::default()
        },
    )
}

/// Fit the circle and the sphere classifiers, print their training accuracies, and draw both views.
///
/// Reference result: none is analytic. The training accuracy measures the fit to the training designs, not the
/// accuracy on new designs, so the binary checks only that each sample holds both classes, before the run starts.
/// It returns an input error otherwise, and for a sample count below 20.
fn main() -> Result<()> {
    let Some(Arguments {
        samples,
        seed,
        mut run,
    }) = arguments()?
    else {
        return Ok(());
    };
    // The 2-D designs come first, then the 3-D designs, from one generator.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let square = DesignBox::new(Array1::from_elem(2, -1.0), Array1::from_elem(2, 1.0))?;
    let cube = DesignBox::new(Array1::from_elem(3, -1.0), Array1::from_elem(3, 1.0))?;
    let designs_2d = sample_box(&square, samples, &mut rng)?;
    let labels_2d = inside(designs_2d.view(), CIRCLE_SQUARED_RADIUS);
    let designs_3d = sample_box(&cube, samples, &mut rng)?;
    let labels_3d = inside(designs_3d.view(), SPHERE_SQUARED_RADIUS);
    // Without both classes the trainer cannot fit a two-class model. The check runs before the run folder exists.
    for (case, labels) in [("2-D", &labels_2d), ("3-D", &labels_3d)] {
        if labels.iter().all(|&label| label) || !labels.iter().any(|&label| label) {
            return Err(DesignOptError::InvalidInput(format!(
                "the {case} sample holds only one class; increase --samples or change --seed"
            )));
        }
    }
    // Show library INFO records in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;

    // Kernel scale 1 means gamma = 1 / 1^2 = 1 in standardized units. Fixed values need hyperparameter_trials None,
    // which turns the random search off. Standardization and equal class weights keep their defaults.
    let options = SvmClassifierOptions {
        c: 1.0,
        gamma: Some(1.0),
        hyperparameter_trials: None,
        ..Default::default()
    };
    let model_2d = train_svm_classifier(
        designs_2d.view(),
        ArrayView1::from(&labels_2d),
        options.clone(),
    )?;
    let model_3d = train_svm_classifier(designs_3d.view(), ArrayView1::from(&labels_3d), options)?;
    for (case, model, designs, labels) in [
        ("2-D circle", &model_2d, &designs_2d, &labels_2d),
        ("3-D sphere", &model_3d, &designs_3d, &labels_3d),
    ] {
        let predicted = model.classify(designs.view())?.labels;
        let correct = predicted
            .iter()
            .zip(labels)
            .filter(|(predicted, label)| predicted == label)
            .count();
        let support_vectors = model.support_vectors().map_or_else(
            || "unavailable".to_owned(),
            |vectors| vectors.nrows().to_string(),
        );
        say!(
            out,
            "{case}: {} designs, {} inside, {support_vectors} support vectors, training accuracy {:.3}",
            labels.len(),
            labels.iter().filter(|&&label| label).count(),
            correct as f64 / labels.len() as f64
        );
    }
    say!(
        out,
        "Training accuracy measures the fit to the training designs only; it does not validate predictions for new \
         designs."
    );

    // The figures are drawn only when the run saves them.
    if out.folder().is_some() {
        // 2-D: the accepted region on a 201-by-201 grid (step 0.005) and the training data, side by side with the
        // ranges of the training envelope and one screen scale.
        let envelope_2d = training_envelope(designs_2d.view())?;
        // Two panels side by side below the figure title: the panel height makes the whole figure, title band
        // included, a 2:1 figure.
        let square_panel = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
        let band = (square_panel.title_font_size + 16.0).ceil();
        let natural = band + f64::from(square_panel.height);
        let panel_height = (f64::from(nearest_shape_height(2 * square_panel.width, natural)) - band)
            .round() as u32;
        let panel_figure = |title: &str| FigureOptions {
            title: title.into(),
            height: panel_height,
            ..square_panel.clone()
        };
        let panel_axes = AxesOptions {
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((envelope_2d.lower()[0], envelope_2d.upper()[0])),
            y_limits: Some((envelope_2d.lower()[1], envelope_2d.upper()[1])),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        };
        let slice_2d = decision_slice(&model_2d, &square, designs_2d.view(), 0.005)?;
        let names: Vec<String> = vec!["x1".into(), "x2".into()];
        let boundary = candidate_slice_svg(
            &slice_2d,
            &names,
            &panel_figure("SVM decision region in 2-D"),
            &panel_axes,
        )?;
        let training = classifier_training_svg(
            designs_2d.view(),
            ClassLabels::Boolean {
                labels: &labels_2d,
                positive_class: None,
            },
            model_2d.support_vectors().map(|vectors| vectors.view()),
            &panel_figure("SVM training data in 2-D"),
            &panel_axes,
        )?;
        out.write_svg(
            "svm_classifier_2d.svg",
            &svg_grid_with_title(
                &[boundary, training],
                2,
                "SVM classifier in 2-D",
                FigureOptions::default().title_font_size,
            )?,
        )?;

        // 3-D: the accepted region on a 41-per-axis grid (step 0.025), with the training designs and the support
        // vectors added to the same scene. The title goes into the figure options; the scene title stays empty.
        let slice_3d = decision_slice(&model_3d, &cube, designs_3d.view(), 0.025)?;
        let mut scene = candidate_slice_scene(&slice_3d, 0.2)?;
        let training_scene = classifier_training_scene(
            designs_3d.view(),
            ClassLabels::Boolean {
                labels: &labels_3d,
                positive_class: None,
            },
            model_3d.support_vectors().map(|vectors| vectors.view()),
        )?;
        scene.points.extend(training_scene.points);
        scene.legend.extend(training_scene.legend);
        // Camera3d measures the azimuth from +x toward +y.
        let camera = Camera3d {
            azimuth: -55.0,
            elevation: 24.0,
            axis_labels: ["x1".into(), "x2".into(), "x3".into()],
            ..Default::default()
        };
        out.write_svg(
            "svm_classifier_3d.svg",
            &scene3d_svg(
                &scene,
                &camera,
                // A square wider than the full column (640 pixels): the one-line count note of
                // the scene (points, segments, and surface triangles) needs about 770 pixels.
                &FigureOptions {
                    title: "SVM classifier in 3-D".into(),
                    width: 800,
                    height: 800,
                    ..FigureOptions::default()
                },
                &AxesOptions::default(),
            )?,
        )?;
    }
    out.finish()
}
