//! Behavior of the need-sized rejection batches of `RegionSamplingOptions::adaptive_batch_size`.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::array;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Need-sized batches return the rows of the default rule with fewer proposals.
#[test]
fn need_sized_batches_keep_the_samples_with_fewer_proposals() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    // The cut removes the corner `x + y > 1.55`, so about 90 percent of the proposal box is inside.
    // The default rule then labels a second full batch of 1000 rows; the option sizes it by the missing rows.
    let cut = PlanarCut::new(array![0.775, 0.775], array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    let region = Region::Planar(PlanarRegion::from_box(domain.clone(), domain, vec![cut]).unwrap());
    let draw = |adaptive_batch_size: bool| {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let options = RegionSamplingOptions {
            adaptive_batch_size,
            retain_history: true,
            ..Default::default()
        };
        let result = sample_rejection(&region, 1000, &mut rng, &options).unwrap();
        (result, rng.random::<u64>())
    };
    // Both rules keep the first accepted rows of one proposal stream, so the samples are equal.
    // The generator advances less with the option, so the next draw of the caller differs.
    let (default, default_next) = draw(false);
    let (adaptive, adaptive_next) = draw(true);
    assert_eq!(default.samples, adaptive.samples);
    assert_eq!(default.padding_samples, adaptive.padding_samples);
    assert_eq!(default.attempted_count, 2000);
    assert!(
        adaptive.attempted_count < 1500,
        "{}",
        adaptive.attempted_count
    );
    assert_eq!(adaptive.history.unwrap()[0].proposals, 1000);
    assert_ne!(default_next, adaptive_next);
}
