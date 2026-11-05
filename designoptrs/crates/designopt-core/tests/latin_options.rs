//! Latin design options preserve marginal strata and explicit quality-search controls.

use designopt_core::{
    DesignBox, LatinHypercubeCriterion, LatinHypercubeOptions, LatinHypercubeStrength,
    LatinOptimization, sample_latin_hypercube_with_options,
};
use ndarray::array;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// A strength-two orthogonal array balances every coarse symbol pair and retains fine Latin strata.
#[test]
fn strength_two_balances_pairs_and_preserves_each_marginal_stratum() {
    let bounds = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    let options = LatinHypercubeOptions {
        strength: LatinHypercubeStrength::Two,
        scramble: false,
        ..Default::default()
    };
    let result = sample_latin_hypercube_with_options(
        &bounds,
        4,
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
    )
    .unwrap();
    for first in 0..3 {
        let mut strata: Vec<usize> = result
            .samples
            .column(first)
            .iter()
            .map(|value| (4.0 * value).floor() as usize)
            .collect();
        strata.sort_unstable();
        assert_eq!(strata, vec![0, 1, 2, 3]);
        for second in first + 1..3 {
            let mut pairs: Vec<(usize, usize)> = result
                .samples
                .rows()
                .into_iter()
                .map(|row| {
                    (
                        (2.0 * row[first]).floor() as usize,
                        (2.0 * row[second]).floor() as usize,
                    )
                })
                .collect();
            pairs.sort_unstable();
            assert_eq!(pairs, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
        }
    }
    assert!(
        sample_latin_hypercube_with_options(
            &bounds,
            8,
            &mut ChaCha8Rng::seed_from_u64(3),
            &options
        )
        .is_err()
    );
}

/// Independent candidate ranking never chooses a worse maximin candidate and bounded swaps preserve Latin strata.
#[test]
fn quality_search_retains_the_best_candidate_and_records_bounded_swaps() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let options = LatinHypercubeOptions {
        criterion: LatinHypercubeCriterion::Maximin,
        iterations: 3,
        optimization: Some(LatinOptimization::CoordinateDescent {
            maximum_swaps: 20,
            maximum_stall: 5,
        }),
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
    assert!(result.proposed_swaps <= 60);
    assert!(result.accepted_swaps <= result.proposed_swaps);
    let history = result.history.unwrap();
    assert_eq!(history.len(), 3);
    assert!(
        history
            .iter()
            .all(|candidate| candidate.quality <= result.quality)
    );
    for column in 0..2 {
        let mut strata: Vec<usize> = result
            .samples
            .column(column)
            .iter()
            .map(|value| (value * 8.0).floor() as usize)
            .collect();
        strata.sort_unstable();
        assert_eq!(strata, (0..8).collect::<Vec<usize>>());
    }
}
