//! Modified Lloyd tests protect actual Voronoi means, bounded work, and truthful sample evidence.

use designopt_core::{
    DesignBox, LatinHypercubeCriterion, LatinHypercubeOptions, LatinHypercubeStrength,
    LatinOptimization, LloydOptions, LloydTermination, LloydVoronoiMode, LloydWork,
    relax_lloyd_unit, sample_latin_hypercube_with_options,
};
use ndarray::{Array2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return six nondegenerate unit sites with both accepted and outside-box source proposals.
fn six_sites() -> Array2<f64> {
    array![
        [0.1, 0.1],
        [0.8, 0.15],
        [0.2, 0.75],
        [0.9, 0.9],
        [0.43, 0.4],
        [0.55, 0.8]
    ]
}

/// Compare equally shaped finite sample matrices with a source-reference absolute tolerance.
fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tolerance, "{a:e} differs from {b:e}");
    }
}

/// The source update uses finite vertex means, actual 1.9 decay, and outside-proposal rejection.
#[test]
fn vertex_means_match_source_geometry_and_boundary_behavior() {
    let sample = six_sites();
    let unchanged = sample.clone();
    let options = LloydOptions {
        maximum_iterations: 1,
        tolerance: 0.0,
        retain_history: true,
        retain_geometry: true,
        ..Default::default()
    };
    let result = relax_lloyd_unit(sample.view(), &options).unwrap();
    // SciPy 1.16.0, default Qbb Qc Qz QJ geometry, maxiter=1 and tol=0.
    let expected = array![
        [0.43708385323537313, 0.35905776135823864],
        [0.5429038056208041, 0.4388629039605838],
        [0.2, 0.75],
        [0.9, 0.9],
        [0.3283394315007763, 0.29329935404347185],
        [0.55, 0.8]
    ];
    assert_close(&result.samples, &expected, 1e-8);
    assert_eq!(sample, unchanged);
    assert_eq!(result.termination, LloydTermination::MaximumIterations);
    assert!(!result.converged);
    let iteration = &result.history.as_ref().unwrap()[0];
    assert_eq!(iteration.relaxation, 1.9);
    assert_eq!(iteration.boundary_rejections, 3);
    let geometry = result.last_geometry.as_ref().unwrap();
    assert!(geometry.complete && geometry.committed);
    assert_eq!(geometry.sites.nrows(), sample.nrows() + 1);
    assert!(geometry.vertices.iter().any(|&x| x > 1.0 || x < 0.0));
    for (i, &accepted) in geometry.accepted.iter().enumerate() {
        if !accepted {
            assert_eq!(result.samples.row(i), sample.row(i));
        }
    }
    let ordinary = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            voronoi_mode: LloydVoronoiMode::InputSites,
            ..options
        },
    )
    .unwrap();
    // Ordinary, non-joggled Voronoi construction has no geometry-only mean site.
    let expected_ordinary = array![
        [0.43708385328039334, 0.3590577613915673],
        [0.5778179796552952, 0.5510941742462723],
        [0.2, 0.75],
        [0.9, 0.9],
        [0.43347325315369645, 0.4070994827417337],
        [0.55, 0.8]
    ];
    assert_close(&ordinary.samples, &expected_ordinary, 1e-12);
}

/// Incomplete geometry or distance work preserves the last complete sample and cannot imply convergence.
#[test]
fn resource_caps_preserve_samples_and_expose_actual_partial_work() {
    let sample = six_sites();
    let options = LloydOptions {
        maximum_iterations: 1,
        tolerance: 0.0,
        retain_geometry: true,
        retain_history: true,
        ..Default::default()
    };
    let complete = relax_lloyd_unit(sample.view(), &options).unwrap();
    let work = complete.work;
    assert_eq!(
        work.total,
        work.triangulation_tests
            + work.simplex_tests
            + work.site_tests
            + work.vertex_comparisons
            + work.separation_pairs
    );
    for cap in [0, 1, 14, 20, work.total - 1] {
        let limited = relax_lloyd_unit(
            sample.view(),
            &LloydOptions {
                maximum_geometry_work: cap,
                ..options
            },
        )
        .unwrap();
        assert_eq!(limited.termination, LloydTermination::MaximumGeometryWork);
        assert_eq!(limited.samples, sample);
        assert_eq!(limited.iterations, 0);
        assert!(!limited.converged);
        assert!(limited.work.total <= cap);
        assert!(limited.history.unwrap().is_empty());
        if cap == work.total - 1 {
            let geometry = limited.last_geometry.unwrap();
            assert!(geometry.complete);
            assert!(!geometry.committed);
            assert_eq!(limited.work.completed_builds, 1);
        }
    }
    let vertices = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            maximum_vertices: 1,
            ..options
        },
    )
    .unwrap();
    assert_eq!(vertices.termination, LloydTermination::MaximumVertices);
    assert_eq!(vertices.samples, sample);
    let partial = vertices.last_geometry.unwrap();
    assert_eq!(partial.vertices.nrows(), 1);
    assert!(!partial.complete && !partial.committed);
    let no_iterations = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            maximum_iterations: 0,
            ..options
        },
    )
    .unwrap();
    assert_eq!(
        no_iterations.termination,
        LloydTermination::MaximumIterations
    );
    assert_eq!(no_iterations.work, LloydWork::default());
    assert_eq!(no_iterations.samples, sample);
}

/// Exact cocircular incidence merges vertices; incomplete or ill-conditioned geometry keeps old sites.
#[test]
fn degeneracy_and_conditioning_have_explicit_nonconverged_results() {
    let options = LloydOptions {
        maximum_iterations: 1,
        tolerance: 0.0,
        voronoi_mode: LloydVoronoiMode::InputSites,
        retain_geometry: true,
        ..Default::default()
    };
    for (sample, expected) in [
        (
            array![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
            LloydTermination::DegenerateGeometry,
        ),
        (array![[0.0, 0.0]], LloydTermination::DegenerateGeometry),
        (
            array![[0.0, 0.0], [1.0, 0.0], [0.5, 1e-15]],
            LloydTermination::NumericalGeometry,
        ),
        (
            array![[0.0, 0.0], [1e-200, 0.0], [0.0, 1e-200]],
            LloydTermination::NumericalGeometry,
        ),
    ] {
        let result = relax_lloyd_unit(sample.view(), &options).unwrap();
        assert_eq!(result.termination, expected, "{:?}", result.detail);
        assert_eq!(result.samples, sample);
        assert!(!result.converged);
        assert_eq!(result.iterations, 0);
        assert!(result.detail.is_some());
    }
    let square = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];
    let result = relax_lloyd_unit(square.view(), &options).unwrap();
    assert_eq!(
        result.termination,
        LloydTermination::MaximumIterations,
        "{:?}",
        result.detail
    );
    let geometry = result.last_geometry.unwrap();
    assert_eq!(geometry.vertices, array![[0.5, 0.5]]);
    assert!(geometry.cell_vertices.iter().all(|x| x == &vec![0]));
    assert_eq!(result.samples.row(0), result.samples.row(4));
}

/// Optional evidence cannot change the trajectory; only the declared strict distance-change test sets convergence.
#[test]
fn history_retention_preserves_trajectory_and_tolerance_signal() {
    let sample = six_sites();
    let options = LloydOptions {
        maximum_iterations: 4,
        tolerance: 0.0,
        ..Default::default()
    };
    let plain = relax_lloyd_unit(sample.view(), &options).unwrap();
    let rich = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            retain_history: true,
            retain_geometry: true,
            history_stride: 2,
            history_limit: Some(2),
            ..options
        },
    )
    .unwrap();
    assert_eq!(plain.iterations, 4, "{:?}", plain.detail);
    assert_eq!(plain.samples, rich.samples);
    assert_eq!(plain.work, rich.work);
    assert_eq!(plain.termination, rich.termination);
    let history = rich.history.unwrap();
    assert_eq!(
        history.iter().map(|r| r.iteration).collect::<Vec<_>>(),
        vec![2, 4]
    );
    assert_eq!(history.last().unwrap().samples, rich.samples);
    let tolerance = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            tolerance: 3.0,
            ..options
        },
    )
    .unwrap();
    assert_eq!(tolerance.termination, LloydTermination::ToleranceSatisfied);
    assert_eq!(tolerance.iterations, 1);
    assert!(tolerance.converged);
}

/// Fixed physical coordinates, seeded generation, post-relaxation ranking, and total candidate work remain explicit.
#[test]
fn latin_candidates_replay_and_rank_with_separate_total_evidence() {
    let bounds = DesignBox::new(array![-2.0, 7.0, 10.0], array![2.0, 7.0, 20.0]).unwrap();
    let options = LatinHypercubeOptions {
        criterion: LatinHypercubeCriterion::Maximin,
        iterations: 3,
        optimization: Some(LatinOptimization::Lloyd(LloydOptions {
            maximum_iterations: 1,
            tolerance: 0.0,
            ..Default::default()
        })),
        retain_history: true,
        ..Default::default()
    };
    let result = sample_latin_hypercube_with_options(
        &bounds,
        8,
        &mut ChaCha8Rng::seed_from_u64(17),
        &options,
    )
    .unwrap();
    let replay = sample_latin_hypercube_with_options(
        &bounds,
        8,
        &mut ChaCha8Rng::seed_from_u64(17),
        &options,
    )
    .unwrap();
    assert_eq!(result.samples, replay.samples);
    assert_eq!(result.lloyd_work, replay.lloyd_work);
    assert_eq!(result.lloyd_free_coordinates, Some(vec![0, 2]));
    assert!(result.samples.column(1).iter().all(|&x| x == 7.0));
    assert!(
        bounds
            .contains(result.samples.view())
            .unwrap()
            .iter()
            .all(|&x| x)
    );
    let history = result.history.as_ref().unwrap();
    let best = history
        .iter()
        .max_by(|a, b| a.quality.total_cmp(&b.quality))
        .unwrap();
    assert_eq!(result.quality, best.quality);
    assert_eq!(result.samples, best.samples);
    assert_eq!(
        result.lloyd.as_ref().unwrap().samples,
        best.lloyd.as_ref().unwrap().samples
    );
    assert_eq!(
        result.lloyd_work.unwrap().total,
        history
            .iter()
            .map(|x| x.lloyd.as_ref().unwrap().work.total)
            .sum()
    );
    assert_eq!(result.lloyd_terminations.as_ref().unwrap().len(), 3);
    assert_eq!(result.proposed_swaps, 0);
    let default = sample_latin_hypercube_with_options(
        &bounds,
        8,
        &mut ChaCha8Rng::seed_from_u64(17),
        &LatinHypercubeOptions::default(),
    )
    .unwrap();
    let explicit = sample_latin_hypercube_with_options(
        &bounds,
        8,
        &mut ChaCha8Rng::seed_from_u64(17),
        &LatinHypercubeOptions {
            optimization: Some(LatinOptimization::None),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(default.samples, explicit.samples);
    assert!(default.lloyd.is_none() && default.lloyd_work.is_none());
}

/// Higher-dimensional enumeration uses the same source vertex-mean update without a planar substitute.
#[test]
fn three_dimensional_vertices_match_independent_source_reference() {
    let sample = array![
        [0.9707419050019443, 0.6510060159004796, 0.4310117615677058],
        [0.37723363952499167, 0.8195714300534743, 0.23323144583358202],
        [0.11091854826015501, 0.9477152623130649, 0.6292255458993463],
        [0.3270402641495408, 0.39178829042493624, 0.49664409290395706],
        [0.5005763628183961, 0.8155028154848811, 0.5141883194884301],
        [0.3254367190848264, 0.6432031113486677, 0.18948519935533148],
        [0.14852294545398081, 0.7399609304748911, 0.9466918304376034],
        [0.8378333539020918, 0.32401475876832475, 0.2418664292967586]
    ];
    let mut expected = sample.clone();
    expected.row_mut(1).assign(&array![
        0.6076994886256875,
        0.6316187169359341,
        0.3686048006563186
    ]);
    expected.row_mut(5).assign(&array![
        0.415529717039148,
        0.5891808114815384,
        0.4662145690956065
    ]);
    let result = relax_lloyd_unit(
        sample.view(),
        &LloydOptions {
            maximum_iterations: 1,
            tolerance: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        result.termination,
        LloydTermination::MaximumIterations,
        "{:?}",
        result.detail
    );
    assert_eq!(result.iterations, 1);
    assert_eq!(result.work.triangulation_tests, 0);
    assert!(result.work.simplex_tests > 0);
    assert_close(&result.samples, &expected, 1e-8);
}

/// A practical 1000-site planar Latin sample completes useful geometry under the unchanged default work cap.
#[test]
fn thousand_site_planar_design_completes_a_useful_bounded_iteration() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let initial = sample_latin_hypercube_with_options(
        &bounds,
        1000,
        &mut ChaCha8Rng::seed_from_u64(1809831),
        &LatinHypercubeOptions::default(),
    )
    .unwrap();
    let options = LatinHypercubeOptions {
        optimization: Some(LatinOptimization::Lloyd(LloydOptions {
            maximum_iterations: 1,
            tolerance: 0.0,
            ..Default::default()
        })),
        ..Default::default()
    };
    let result = sample_latin_hypercube_with_options(
        &bounds,
        1000,
        &mut ChaCha8Rng::seed_from_u64(1809831),
        &options,
    )
    .unwrap();
    let relaxed = result.lloyd.unwrap();
    assert_eq!(
        relaxed.termination,
        LloydTermination::MaximumIterations,
        "{:?}",
        relaxed.detail
    );
    assert_eq!(relaxed.iterations, 1);
    assert!(relaxed.work.total <= LloydOptions::default().maximum_geometry_work);
    assert!(relaxed.work.triangulation_tests > 0);
    assert!(relaxed.work.vertices > 1000);
    assert!(!relaxed.converged);
    let moved = result
        .samples
        .rows()
        .into_iter()
        .zip(initial.samples.rows())
        .filter(|(a, b)| a != b)
        .count();
    assert!(moved > 100, "Only {moved} sites moved");
    println!(
        "1000-site native Latin: {moved} moved sites; {:?}; {} seconds",
        relaxed.work, relaxed.elapsed_seconds
    );
}

/// Invalid geometry is rejected before random draws; empty and all-fixed designs return explicit no-work evidence.
#[test]
fn invalid_and_no_work_domains_preserve_rng_and_truthful_status() {
    let options = LatinHypercubeOptions {
        optimization: Some(LatinOptimization::Lloyd(Default::default())),
        ..Default::default()
    };
    let one_free = DesignBox::new(array![0.0, 7.0], array![1.0, 7.0]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let mut replay = rng.clone();
    assert!(sample_latin_hypercube_with_options(&one_free, 8, &mut rng, &options).is_err());
    assert_eq!(rng.next_u64(), replay.next_u64());
    let mut rng = replay.clone();
    let mut reference = rng.clone();
    let empty = sample_latin_hypercube_with_options(&one_free, 0, &mut rng, &options).unwrap();
    assert_eq!(empty.samples.dim(), (0, 2));
    assert_eq!(empty.lloyd_work, Some(LloydWork::default()));
    assert!(empty.lloyd_terminations.unwrap().is_empty());
    assert_eq!(rng.next_u64(), reference.next_u64());
    let fixed = DesignBox::new(array![3.0, 7.0], array![3.0, 7.0]).unwrap();
    let mut rng = replay.clone();
    let mut reference = rng.clone();
    let result = sample_latin_hypercube_with_options(
        &fixed,
        3,
        &mut rng,
        &LatinHypercubeOptions {
            strength: LatinHypercubeStrength::Two,
            ..options
        },
    )
    .unwrap();
    assert_eq!(
        result.lloyd.unwrap().termination,
        LloydTermination::NoFreeCoordinates
    );
    assert_eq!(result.lloyd_work, Some(LloydWork::default()));
    assert_eq!(rng.next_u64(), reference.next_u64());
    for sample in [
        array![[f64::NAN, 0.1]],
        array![[f64::INFINITY, 0.1]],
        array![[-0.1, 0.1]],
        array![[0.1]],
    ] {
        assert!(relax_lloyd_unit(sample.view(), &LloydOptions::default()).is_err());
    }
    assert!(
        relax_lloyd_unit(
            six_sites().view(),
            &LloydOptions {
                tolerance: f64::NAN,
                ..Default::default()
            }
        )
        .is_err()
    );
}
