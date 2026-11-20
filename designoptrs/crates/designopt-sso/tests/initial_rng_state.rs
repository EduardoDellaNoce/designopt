//! Protect the initial random-generator state that box and component results record for replay.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use designopt_sso::{BoxSsoOptions, optimize_box, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, Axis, array};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return the disk performance deficit `x1^2 + x2^2 - 0.5` without physical requirements.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return small box options for a fast seeded run of the disk fixture.
fn box_options() -> BoxSsoOptions {
    BoxSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(1),
        ..BoxSsoOptions::default()
    }
}

/// The seeded box and component entry points record the generator that they create from the seed.
///
/// Regression: a seeded run records only the seed provenance and no generator state.
#[test]
fn seeded_runs_record_the_initial_generator() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let mut evaluator = disk;
    let boxes = optimize_box_seeded(&mut evaluator, &initial, &domain, &box_options(), 7)?;
    assert_eq!(boxes.initial_rng_state, Some(ChaCha8Rng::seed_from_u64(7)));
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        ..ComponentSsoOptions::default()
    };
    let components =
        optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &options, 7)?;
    assert_eq!(
        components.initial_rng_state,
        Some(ChaCha8Rng::seed_from_u64(7))
    );
    Ok(())
}

/// A caller-owned generator that already made three draws is recorded in its state before the run's first draw.
/// A run from a clone of the record repeats the run: equal box, evaluated rows, and record purities.
///
/// Regression: the record misses the advanced state, or later draws change it, so a replay differs.
#[test]
fn an_advanced_generator_is_recorded_before_the_first_draw() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    for _ in 0..3 {
        let _: u64 = rng.random();
    }
    let advanced = rng.clone();
    let mut evaluator = disk;
    let first = optimize_box(&mut evaluator, &initial, &domain, &box_options(), &mut rng)?;
    assert_eq!(first.initial_rng_state.as_ref(), Some(&advanced));
    let mut replay_rng = first.initial_rng_state.clone().expect("recorded state");
    let replay = optimize_box(
        &mut evaluator,
        &initial,
        &domain,
        &box_options(),
        &mut replay_rng,
    )?;
    assert_eq!(replay.candidate_box, first.candidate_box);
    assert_eq!(replay.evaluated_rows, first.evaluated_rows);
    let purities = |records: &[designopt_sso::BoxIterationRecord]| {
        records
            .iter()
            .map(|record| record.purity)
            .collect::<Vec<_>>()
    };
    assert_eq!(purities(&replay.iterations), purities(&first.iterations));
    Ok(())
}

/// A small generator of another type, a 64-bit counter with a fixed odd increment.
struct CountingGenerator(u64);

impl RngCore for CountingGenerator {
    /// Return the upper half of the next 64-bit value.
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Advance the counter by a fixed odd increment and return a mixed copy of it.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Fill the bytes from successive 64-bit values.
    fn fill_bytes(&mut self, destination: &mut [u8]) {
        for chunk in destination.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

/// A run with a generator that is not a `ChaCha8Rng` records no state, because it cannot copy an unknown state.
///
/// Regression: a run invents a state for an unknown generator type.
#[test]
fn an_unknown_generator_records_no_state() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let mut evaluator = disk;
    let result = optimize_box(
        &mut evaluator,
        &initial,
        &domain,
        &box_options(),
        &mut CountingGenerator(5),
    )?;
    assert!(result.initial_rng_state.is_none());
    assert!(result.evaluated_rows > 0);
    Ok(())
}
