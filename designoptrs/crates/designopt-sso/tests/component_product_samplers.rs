//! Protects the joint product sampler and the choices of the independent component sampler.

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::{
    BoundingBoxRegion, DynamicRegion, DynamicRegionProvider, DynamicRegionSnapshot, Region,
    RegionCapabilities, RegionClassification, RegionDescriptor, RegionResult,
    RegionSamplingOptions, RegionSamplingTermination,
};
use designopt_sso::components::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a one-coordinate box region with domain `[0, 1]` and the box `[lower, upper]`.
fn interval(lower: f64, upper: f64) -> Region {
    Region::BoundingBox(
        BoundingBoxRegion::from_box(
            DesignBox::new(array![0.0], array![1.0]).unwrap(),
            DesignBox::new(array![lower], array![upper]).unwrap(),
        )
        .unwrap(),
    )
}

/// The joint sampler keeps only designs inside every component region, charges one membership test per component
/// and proposed design, and draws uniform designs in the product.
///
/// Two one-coordinate components with regions `[0, 0.5]` in domains `[0, 1]`, proposals in the domains, 400 designs,
/// seed 7. Each column mean of a uniform `[0, 0.5]` sample is `0.25` with standard error about `0.007`, so the test
/// allows `0.03`.
///
/// Regression: a joint sampler must keep only product members and charge `k` tests per proposal.
#[test]
fn joint_sampler_returns_product_members_and_counts_one_test_per_component() {
    let regions = [interval(0.0, 0.5), interval(0.0, 0.5)];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let options = RegionSamplingOptions {
        maximum_padding: 10_000,
        retain_history: true,
        ..Default::default()
    };
    let joint = JointSamplingOptions {
        sample_design_space: true,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result =
        sample_all_feasible_with(&regions, &layout, 400, &mut rng, &options, &joint, None).unwrap();
    assert_eq!(result.termination, RegionSamplingTermination::Complete);
    assert_eq!(result.samples.dim(), (400, 2));
    assert!(
        result
            .samples
            .iter()
            .all(|value| (0.0..=0.5).contains(value))
    );
    assert!(result.padding_samples.nrows() > 0);
    assert!(
        result
            .padding_samples
            .rows()
            .into_iter()
            .all(|row| row.iter().any(|value| *value > 0.5))
    );
    assert_eq!(result.attempted_count % 2, 0);
    assert!(result.attempted_count >= 800);
    let history = result.history.as_ref().unwrap();
    assert_eq!(history.last().unwrap().proposals, result.attempted_count);
    assert_eq!(history.last().unwrap().batches, result.batches);
    for column in result.samples.columns() {
        let mean = column.mean().unwrap();
        assert!((mean - 0.25).abs() < 0.03, "column mean {mean}");
    }
}

/// The joint sampler reports a batch limit and a certain proposal limit as statuses, never as partial samples.
///
/// One batch of 10 designs cannot fill 100 designs, so the batch cap stops the request. A cap of 150 tests cannot
/// fill 100 designs of two components (200 tests at least), so the request stops before any work.
///
/// Regression: limits are status signals, not partial samples.
#[test]
fn joint_sampler_reports_limits_without_partial_rows() {
    let regions = [interval(0.0, 0.5), interval(0.0, 0.5)];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let batch_capped = RegionSamplingOptions {
        maximum_batches: Some(1),
        maximum_refill_batch_size: Some(10),
        maximum_padding: 100,
        ..Default::default()
    };
    let limited = sample_all_feasible(&regions, &layout, 100, &mut rng, &batch_capped).unwrap();
    assert_eq!(limited.termination, RegionSamplingTermination::BatchLimit);
    assert_eq!(limited.samples.nrows(), 0);
    assert_eq!(limited.padding_samples.nrows(), 0);
    assert_eq!(limited.batches, 1);
    assert_eq!(limited.attempted_count, 20);

    let proposal_capped = RegionSamplingOptions {
        maximum_evaluations: Some(150),
        ..Default::default()
    };
    let refused = sample_all_feasible(&regions, &layout, 100, &mut rng, &proposal_capped).unwrap();
    assert_eq!(
        refused.termination,
        RegionSamplingTermination::ProposalLimit
    );
    assert_eq!(refused.samples.nrows(), 0);
    assert_eq!((refused.attempted_count, refused.batches), (0, 0));

    let partial = ComponentLayout::new_partial(vec![vec![0], vec![1]], 3).unwrap();
    assert!(matches!(
        sample_all_feasible(&regions, &partial, 10, &mut rng, &RegionSamplingOptions::default()),
        Err(DesignOptError::InvalidInput(message)) if message.contains("complete component partition")
    ));
}

/// A query-only dynamic interval `[0, 0.5]` in the domain `[0, 1]`. `permitted` sets its `rejection_sampling`
/// capability; it declares no other capability.
#[derive(Clone)]
struct QueryInterval {
    permitted: bool,
}

impl DynamicRegionProvider for QueryInterval {
    /// Return an independent copy.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Export the interval, its support, and the one optional capability.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let support = DesignBox::new(array![0.0], array![0.5])?;
        DynamicRegionSnapshot::new(
            RegionDescriptor::new("test.query-interval", 1, serde_json::json!({}))?,
            DesignBox::new(array![0.0], array![1.0])?,
            support.clone(),
            Some(support),
            None,
            RegionCapabilities {
                rejection_sampling: self.permitted,
                ..Default::default()
            },
        )
    }
    /// Classify by the closed interval `[0, 0.5]`.
    fn classify(&mut self, rows: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let score = rows.column(0).mapv(|x| (-x).max(x - 0.5));
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
}

/// The joint sampler refuses a dynamic region whose provider does not permit uniform proposal rejection, as the
/// per-component sampler does, and samples the same region once the provider permits it.
///
/// Regression: the joint sampler must not draw rejection samples from a region that forbids them.
#[test]
fn joint_sampler_requires_the_rejection_sampling_capability() {
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let options = RegionSamplingOptions::default();
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let dynamic = |permitted: bool| {
        Region::Dynamic(DynamicRegion::new(Box::new(QueryInterval { permitted })).unwrap())
    };
    let forbidden = [interval(0.0, 0.5), dynamic(false)];
    assert!(matches!(
        sample_all_feasible(&forbidden, &layout, 5, &mut rng, &options),
        Err(DesignOptError::Numerical(message))
            if message.contains("CapabilityUnavailable") && message.contains("rejection sampling")
    ));
    let permitted = [interval(0.0, 0.5), dynamic(true)];
    let result = sample_all_feasible(&permitted, &layout, 5, &mut rng, &options).unwrap();
    assert_eq!(result.termination, RegionSamplingTermination::Complete);
    assert_eq!(result.samples.nrows(), 5);
}

/// The per-component cap stops a component that the total cap alone would let fill.
///
/// Component 0 accepts every proposal in its domain; component 1 accepts 1 percent of its domain. With a cap of 60
/// membership tests per component, component 1 cannot accept 50 rows; without the cap, the request completes.
///
/// Regression: the local cap must stop a component before the total cap.
#[test]
fn individual_sampler_honors_the_per_component_cap() {
    let regions = [interval(0.0, 1.0), interval(0.0, 0.01)];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let options = RegionSamplingOptions::default();
    let capped = IndividualSamplingOptions {
        sample_design_space: true,
        maximum_evaluations_per_component: Some(60),
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let limited =
        sample_individual_feasible_with(&regions, &layout, 50, &mut rng, &options, &capped, None)
            .unwrap();
    assert_eq!(
        limited.termination,
        RegionSamplingTermination::ProposalLimit
    );
    assert_eq!(limited.samples.nrows(), 0);
    let uncapped = IndividualSamplingOptions {
        maximum_evaluations_per_component: None,
        ..capped.clone()
    };
    let filled =
        sample_individual_feasible_with(&regions, &layout, 50, &mut rng, &options, &uncapped, None)
            .unwrap();
    assert_eq!(filled.termination, RegionSamplingTermination::Complete);
    assert_eq!(filled.samples.nrows(), 50);
    assert!(matches!(
        IndividualSamplingOptions {
            maximum_evaluations_per_component: Some(0),
            ..Default::default()
        }
        .validate(),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// The base sampler receives the chosen proposal box, and output outside that box is refused.
///
/// The region `[0.25, 0.75]` lies in the domain `[0, 1]`. The base sampler returns `lower + 0.3 * width` of the box
/// it receives, so every row is 0.3 for the domain and 0.4 for the sampling box; both lie in the region.
///
/// Regression: the base sampler and the box choice must reach the proposals, and bad output must be refused.
#[test]
fn individual_sampler_uses_the_design_space_and_a_custom_base_sampler() {
    let regions = [interval(0.25, 0.75)];
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let options = RegionSamplingOptions::default();
    let mut fraction =
        |bounds: &DesignBox, count: usize, _rng: &mut dyn RngCore| -> Result<Array2<f64>> {
            Ok(Array2::from_shape_fn(
                (count, bounds.dimension()),
                |(_, j)| bounds.lower()[j] + 0.3 * (bounds.upper()[j] - bounds.lower()[j]),
            ))
        };
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for (sample_design_space, expected) in [(true, 0.3), (false, 0.4)] {
        let choices = IndividualSamplingOptions {
            sample_design_space,
            ..Default::default()
        };
        let result = sample_individual_feasible_with(
            &regions,
            &layout,
            5,
            &mut rng,
            &options,
            &choices,
            Some(&mut fraction),
        )
        .unwrap();
        assert_eq!(result.batches, 1);
        assert!(
            result
                .samples
                .iter()
                .all(|value| (value - expected).abs() < 1e-12)
        );
    }
    let mut outside = |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
        Ok(Array2::from_elem((count, 1), 2.0))
    };
    assert!(matches!(
        sample_individual_feasible_with(
            &regions,
            &layout,
            5,
            &mut rng,
            &options,
            &IndividualSamplingOptions::default(),
            Some(&mut outside),
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// A partial layout leaves its uncovered columns NaN in the independent sampler and is refused elsewhere.
///
/// Components cover columns 0 and 2 of three. With `require_complete_component_partition = false`, column 1 is NaN
/// in the samples and in the padding.
/// With the default flag, and in component SSO, the layout is an input error.
///
/// Regression: partial layouts must stay confined to this sampler.
#[test]
fn individual_sampler_leaves_uncovered_columns_nan_for_a_partial_layout() {
    let regions = [interval(0.0, 0.5), interval(0.5, 1.0)];
    let layout = ComponentLayout::new_partial(vec![vec![0], vec![2]], 3).unwrap();
    assert!(!layout.require_complete());
    let options = RegionSamplingOptions {
        maximum_padding: 5,
        ..Default::default()
    };
    // Proposals in the domains give rejected rows, so the padding holds rows too.
    let partial = IndividualSamplingOptions {
        sample_design_space: true,
        require_complete_component_partition: false,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let result =
        sample_individual_feasible_with(&regions, &layout, 20, &mut rng, &options, &partial, None)
            .unwrap();
    assert_eq!(result.samples.dim(), (20, 3));
    assert!(result.samples.column(1).iter().all(|value| value.is_nan()));
    assert!(
        result
            .samples
            .column(0)
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(
        result
            .samples
            .column(2)
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(result.padding_samples.nrows() > 0);
    assert!(
        result
            .padding_samples
            .column(1)
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(matches!(
        sample_individual_feasible_with(
            &regions,
            &layout,
            20,
            &mut rng,
            &options,
            &IndividualSamplingOptions::default(),
            None,
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    let mut evaluator = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let design_space = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    assert!(matches!(
        optimize_components(
            &mut evaluator,
            &regions,
            &design_space,
            &layout,
            &ComponentSsoOptions::default(),
            &mut rng,
        ),
        Err(DesignOptError::InvalidInput(message)) if message == "component layout must cover every design variable"
    ));
}

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The refill cap of the joint sampler bounds the designs of each batch and does not change the returned designs.
///
/// The vector `G030-refill-batches.json` comes from DesignOptPy `sample_all_feasible`: two one-coordinate
/// components whose regions equal their domains `[0, 1]`, so every proposal is accepted, and 20 designs. The cap 7
/// (`RegionSamplingOptions::maximum_refill_batch_size`) gives the batches 7, 7, and 6; no cap gives one batch. Each design costs
/// one membership test per component, so both cases charge 40 tests. Counts compare exactly. Each batch continues
/// one proposal stream, so the capped and the uncapped samples of one seed are equal bit for bit.
///
/// Regression: the cap must bound each refill and must not change the returned designs.
#[test]
fn joint_sampler_refill_cap_splits_batches() {
    let vector = reference_vector("G030-refill-batches.json");
    let components = usize::try_from(vector["components"].as_u64().unwrap()).unwrap();
    let count = usize::try_from(vector["count"].as_u64().unwrap()).unwrap();
    let regions: Vec<Region> = (0..components).map(|_| interval(0.0, 1.0)).collect();
    let layout =
        ComponentLayout::new((0..components).map(|j| vec![j]).collect(), components).unwrap();
    let mut samples = Vec::new();
    for case in vector["cases"].as_array().unwrap() {
        let batch_size = case["maximum_refill_batch_size"]
            .as_u64()
            .map(|cap| usize::try_from(cap).unwrap());
        let options = RegionSamplingOptions {
            maximum_refill_batch_size: batch_size,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let result = sample_all_feasible(&regions, &layout, count, &mut rng, &options).unwrap();
        let expected = |name: &str| usize::try_from(case[name].as_u64().unwrap()).unwrap();
        assert_eq!(result.termination, RegionSamplingTermination::Complete);
        assert_eq!(result.batches, expected("batches"), "cap {batch_size:?}");
        assert_eq!(
            result.attempted_count,
            expected("attempted_count"),
            "cap {batch_size:?}"
        );
        assert_eq!(
            result.samples.nrows(),
            expected("accepted_count"),
            "cap {batch_size:?}"
        );
        samples.push(result.samples);
    }
    assert_eq!(samples[0], samples[1]);
}
