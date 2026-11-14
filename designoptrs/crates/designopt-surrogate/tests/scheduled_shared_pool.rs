//! Behavior checks for the opt-in shared pool of a scheduled top-down round.

use designopt_core::{DesignBox, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Predict the first coordinate with a deviation that peaks at the domain center, and count predictions.
struct CountingModel {
    data: TrainingData,
    calls: Cell<usize>,
}

impl PredictionModel for CountingModel {
    /// Return the coordinate as mean and a positive center-peaked deviation.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.calls.set(self.calls.get() + 1);
        let sigma = x.mapv(|v| 1.0 - (v - 0.5).powi(2));
        Prediction::new(x.to_owned(), Some(sigma), Some(UncertaintyKind::Latent))
    }
}
impl TrainableModel for CountingModel {
    /// Retain finite paired observations.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = TrainingData::from_arrays(x, y, None)?;
        Ok(())
    }
}
impl SurrogateModel for CountingModel {
    /// Return the current finite fit observations.
    fn training_data(&self) -> Option<&TrainingData> {
        Some(&self.data)
    }
}

/// Run one scheduled round with one limit request and three exploration requests on a one-output model.
fn round(share_round_pool: bool) -> (Vec<LearningWorkflowSelection>, usize) {
    let x = array![[0.1], [0.9]];
    let model = CountingModel {
        data: TrainingData::from_arrays(x.view(), x.view(), None).unwrap(),
        calls: Cell::new(0),
    };
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut strategy =
        ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.25, 0.75, 1).unwrap());
    strategy.individual_limit_cadence = IndividualLimitCadence::CombinedOnly;
    strategy.exploration_cadence = Some(1);
    strategy.candidate_count = Some(64);
    strategy.retain_candidates = true;
    strategy.share_round_pool = share_round_pool;
    let selections = strategy
        .propose(&request, 1, &mut ChaCha8Rng::seed_from_u64(5))
        .unwrap();
    (selections, model.calls.get())
}

/// With the option, all default requests of a round rank one pool that is predicted once.
/// Without it, each request draws and predicts its own pool, as before.
/// Protects against a shared pool that is drawn again per request, and against a changed default.
#[test]
fn shared_round_pool_draws_and_predicts_one_pool_per_round() {
    let (shared, shared_calls) = round(true);
    assert_eq!(shared.len(), 4);
    assert_eq!(shared_calls, 1);
    let pool = shared[0].selection.candidates.as_ref().unwrap();
    assert!(
        shared
            .iter()
            .all(|item| item.selection.candidates.as_ref() == Some(pool))
    );
    let (independent, independent_calls) = round(false);
    assert_eq!(independent.len(), 4);
    assert_eq!(independent_calls, 4);
    assert_ne!(
        independent[0].selection.candidates,
        independent[1].selection.candidates
    );
}
