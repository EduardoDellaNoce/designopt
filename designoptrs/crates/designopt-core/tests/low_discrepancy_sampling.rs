//! Check sequence order, continuation, randomization and interval balance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DesignBox, DesignOptError, LowDiscrepancyOptions, halton_sample, sobol_sample,
};
use ndarray::{Array1, Axis, array, concatenate};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

type Sampler = fn(
    &DesignBox,
    usize,
    &mut ChaCha8Rng,
    &LowDiscrepancyOptions,
) -> designopt_core::Result<ndarray::Array2<f64>>;

/// Check the exact deterministic DesignOptPy outputs, including the last valid index.
#[test]
fn consecutive_blocks_match_designoptpy() {
    let document: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/low-discrepancy-sampling.json"
    ))
    .unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let mut untouched = rng.clone();
    for case in cases {
        let bound = |name: &str| {
            Array1::from_iter(
                case["design_box"][name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap()),
            )
        };
        let design_box = DesignBox::new(bound("lower"), bound("upper")).unwrap();
        let count = case["n_sample"].as_u64().unwrap() as usize;
        let options = LowDiscrepancyOptions {
            start_index: case["start_index"].as_u64().unwrap(),
            ..Default::default()
        };
        for (name, result) in [
            (
                "halton_sample",
                halton_sample(&design_box, count, &mut rng, &options),
            ),
            (
                "sobol_sample",
                sobol_sample(&design_box, count, &mut rng, &options),
            ),
        ] {
            if let Some(error) = case["error"].as_str() {
                assert_eq!(
                    result.unwrap_err(),
                    DesignOptError::InvalidInput(error.into())
                );
                continue;
            }
            let rows = result.unwrap();
            assert_eq!(rows.dim(), (count, design_box.dimension()));
            for ((i, j), value) in rows.indexed_iter() {
                assert_eq!(
                    *value,
                    case[name][i][j].as_f64().unwrap(),
                    "{name} ({i}, {j})"
                );
            }
        }
    }
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

/// A new block must preserve the digit permutations even when its indices require more bits.
#[test]
fn seed_and_start_index_replay_one_scrambled_sequence() {
    let bounds = DesignBox::new(array![0., 3., 0., 0.], array![1., 3., 1., 1.]).unwrap();
    let samplers: [Sampler; 2] = [halton_sample, sobol_sample];
    for sampler in samplers {
        let block = |start_index, count, seed| {
            let options = LowDiscrepancyOptions {
                start_index,
                scramble: true,
            };
            sampler(
                &bounds,
                count,
                &mut ChaCha8Rng::seed_from_u64(seed),
                &options,
            )
            .unwrap()
        };
        let whole = block(0, 17, 81);
        let first = block(0, 7, 81);
        let rest = block(7, 10, 81);
        assert_eq!(
            whole,
            concatenate(Axis(0), &[first.view(), rest.view()]).unwrap()
        );
        assert_ne!(whole, block(0, 17, 82));
        assert!(whole.column(1).iter().all(|&x| x == 3.));
    }
}

/// Randomizing rows independently would destroy digit balance in aligned blocks.
#[test]
fn scrambled_coordinates_visit_each_interval_once() {
    let bounds = DesignBox::new(Array1::zeros(3), Array1::ones(3)).unwrap();
    let cases: [(Sampler, [usize; 3]); 2] =
        [(halton_sample, [16, 27, 25]), (sobol_sample, [32, 32, 32])];
    for (sampler, sizes) in cases {
        for (column, count) in sizes.into_iter().enumerate() {
            let options = LowDiscrepancyOptions {
                start_index: count as u64,
                scramble: true,
            };
            let rows =
                sampler(&bounds, count, &mut ChaCha8Rng::seed_from_u64(81), &options).unwrap();
            let mut bins: Vec<_> = rows
                .column(column)
                .iter()
                .map(|&x| (x * count as f64) as usize)
                .collect();
            bins.sort_unstable();
            assert!(bins.into_iter().eq(0..count));
        }
    }
}

/// Validate the full direction table and reject requests exceeding it even for zero rows.
#[test]
fn only_free_coordinates_count_toward_the_sobol_limit() {
    let mut upper = Array1::ones(21_202);
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let options = LowDiscrepancyOptions::default();
    let too_many = DesignBox::new(Array1::zeros(upper.len()), upper.clone()).unwrap();
    assert!(matches!(
        sobol_sample(&too_many, 0, &mut rng, &options),
        Err(DesignOptError::InvalidInput(_))
    ));
    upper[0] = 0.;
    let bounds = DesignBox::new(Array1::zeros(upper.len()), upper).unwrap();
    let rows = sobol_sample(&bounds, 2, &mut rng, &options).unwrap();
    assert_eq!(rows[(1, 21_201)], 0.5);
}
