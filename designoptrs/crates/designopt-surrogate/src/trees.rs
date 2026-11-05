//! Native weighted regression trees and bootstrap forests with independent trees per output.

use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

/// Regression-tree split and leaf controls.
#[derive(Debug, Clone)]
pub struct RegressionTreeOptions {
    pub maximum_depth: Option<usize>,
    pub minimum_samples_split: usize,
    pub minimum_samples_leaf: usize,
    /// Optional number of randomly proposed coordinates per node. `None` uses every coordinate.
    pub maximum_features: Option<usize>,
    /// Required decrease in globally normalized weighted mean squared error.
    /// A split whose decrease equals zero is accepted when this value is zero, as in scikit-learn.
    pub minimum_impurity_decrease: f64,
    pub seed: u64,
}

impl Default for RegressionTreeOptions {
    fn default() -> Self {
        Self {
            maximum_depth: None,
            minimum_samples_split: 2,
            minimum_samples_leaf: 1,
            maximum_features: None,
            minimum_impurity_decrease: 0.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct TreeNode {
    value: f64,
    split: Option<(usize, f64, usize, usize)>,
}

#[derive(Debug, Clone)]
struct RegressionTree {
    nodes: Vec<TreeNode>,
}

impl RegressionTree {
    /// Route one finite design down inclusive-left coordinate thresholds to its weighted leaf response.
    fn predict_row(&self, row: ArrayView1<'_, f64>) -> f64 {
        let mut index = 0;
        while let Some((feature, threshold, left, right)) = self.nodes[index].split {
            index = if row[feature] <= threshold {
                left
            } else {
                right
            };
        }
        self.nodes[index].value
    }
}

/// Native piecewise-constant squared-error regression, independently fitted for each output.
/// Every split searches retained feature thresholds and minimizes weighted within-child squared residuals.
#[derive(Debug, Clone, Default)]
pub struct RegressionTreeSurrogate {
    pub options: RegressionTreeOptions,
    data: Option<TrainingData>,
    trees: Vec<RegressionTree>,
    /// Fitted node count per response output.
    pub node_counts: Vec<usize>,
}

impl RegressionTreeSurrogate {
    /// Construct an unfitted weighted regression tree with explicit split controls.
    pub fn new(options: RegressionTreeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for RegressionTreeSurrogate {
    /// Predict the fitted weighted mean in each query's leaf. Uncertainty is unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        Prediction::new(
            Array2::from_shape_fn((samples.nrows(), self.trees.len()), |(i, j)| {
                self.trees[j].predict_row(samples.row(i))
            }),
            None,
            None,
        )
    }
}

impl TrainableModel for RegressionTreeSurrogate {
    /// Fit independent unweighted trees to finite paired observations.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit coordinate-threshold splits minimizing weighted squared error. Zero-weight rows cannot form a leaf.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        validate_options(&self.options, samples.ncols())?;
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let weights = normalized_weights(&data);
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut trees = Vec::new();
        for j in 0..data.measures.ncols() {
            trees.push(build_tree(
                data.samples.view(),
                data.measures.column(j),
                weights.view(),
                &self.options,
                &mut rng,
            )?);
        }
        self.node_counts = trees.iter().map(|t| t.nodes.len()).collect();
        self.trees = trees;
        self.data = Some(data);
        Ok(())
    }
}

impl SurrogateModel for RegressionTreeSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Bootstrap forest settings. Each response output receives its own independently fitted ensemble.
#[derive(Debug, Clone)]
pub struct EnsembleTreeOptions {
    pub trees: usize,
    pub bootstrap: bool,
    pub tree: RegressionTreeOptions,
    pub seed: u64,
}

impl Default for EnsembleTreeOptions {
    fn default() -> Self {
        Self {
            trees: 100,
            bootstrap: true,
            tree: RegressionTreeOptions::default(),
            seed: 0,
        }
    }
}

/// Native bootstrap averaging of weighted squared-error regression trees.
/// Tree-to-tree spread is not reported as probabilistic response uncertainty.
#[derive(Debug, Clone, Default)]
pub struct EnsembleTreeSurrogate {
    pub options: EnsembleTreeOptions,
    data: Option<TrainingData>,
    forests: Vec<Vec<RegressionTree>>,
}

impl EnsembleTreeSurrogate {
    /// Construct an unfitted native forest with explicit tree count and bootstrap policy.
    pub fn new(options: EnsembleTreeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for EnsembleTreeSurrogate {
    /// Average independent tree predictions for each output. Return no posterior uncertainty.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        Prediction::new(
            Array2::from_shape_fn((samples.nrows(), self.forests.len()), |(i, j)| {
                self.forests[j]
                    .iter()
                    .map(|tree| tree.predict_row(samples.row(i)) / self.forests[j].len() as f64)
                    .sum()
            }),
            None,
            None,
        )
    }
}

impl TrainableModel for EnsembleTreeSurrogate {
    /// Fit unweighted bootstrap ensembles to finite paired data.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit each bootstrap tree using resampled row multiplicities times supplied observation weights.
    /// Native random choices are reproducible for the configured seed; they do not reproduce scikit-learn's generator.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        validate_options(&self.options.tree, samples.ncols())?;
        if self.options.trees == 0 {
            return Err(DesignOptError::InvalidInput(
                "forest tree count must be positive".into(),
            ));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let base = normalized_weights(&data);
        let active: Vec<usize> = (0..base.len()).filter(|&i| base[i] > 0.0).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut forests = Vec::new();
        for j in 0..data.measures.ncols() {
            let mut forest = Vec::new();
            for _ in 0..self.options.trees {
                let weights = if self.options.bootstrap {
                    let mut multiplicity = Array1::<f64>::zeros(base.len());
                    for _ in 0..active.len() {
                        multiplicity[active[rng.random_range(0..active.len())]] += 1.0;
                    }
                    &base * &multiplicity
                } else {
                    base.clone()
                };
                forest.push(build_tree(
                    data.samples.view(),
                    data.measures.column(j),
                    weights.view(),
                    &self.options.tree,
                    &mut rng,
                )?);
            }
            forests.push(forest);
        }
        self.forests = forests;
        self.data = Some(data);
        Ok(())
    }
}

impl SurrogateModel for EnsembleTreeSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Validate finite impurity controls and nonempty permitted split/leaf/feature counts.
fn validate_options(options: &RegressionTreeOptions, dimensions: usize) -> Result<()> {
    if dimensions == 0
        || options.minimum_samples_split < 2
        || options.minimum_samples_leaf == 0
        || options
            .maximum_features
            .is_some_and(|v| v == 0 || v > dimensions)
        || !options.minimum_impurity_decrease.is_finite()
        || options.minimum_impurity_decrease < 0.0
    {
        return Err(DesignOptError::InvalidInput("invalid tree input width, split count, leaf count, feature count, or impurity decrease".into()));
    }
    Ok(())
}

/// Normalize finite nonnegative observation weights by their largest value for stable tree calculations.
fn normalized_weights(data: &TrainingData) -> Array1<f64> {
    let weights = data
        .sample_weights
        .clone()
        .unwrap_or_else(|| Array1::ones(data.samples.nrows()));
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    weights / maximum
}

/// Calculate a weighted mean and centered squared error using incremental centered updates.
fn moments(
    rows: &[usize],
    target: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> (f64, f64, f64) {
    let (mut mass, mut mean, mut squared) = (0.0, 0.0, 0.0);
    for &i in rows {
        let next = mass + weights[i];
        let delta = target[i] - mean;
        let updated = mean + weights[i] / next * delta;
        squared += weights[i] * delta * (target[i] - updated);
        mass = next;
        mean = updated;
    }
    (mass, mean, squared.max(0.0))
}

/// Grow a tree with an explicit node stack. This avoids recursion limits for deep unpruned trees.
fn build_tree(
    samples: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    options: &RegressionTreeOptions,
    rng: &mut ChaCha8Rng,
) -> Result<RegressionTree> {
    let rows: Vec<usize> = (0..samples.nrows()).filter(|&i| weights[i] > 0.0).collect();
    let total_weight = rows.iter().map(|&i| weights[i]).sum::<f64>();
    let mut tree = RegressionTree {
        nodes: vec![TreeNode {
            value: 0.0,
            split: None,
        }],
    };
    let mut work = vec![(0, rows, 0_usize)];
    while let Some((node, rows, depth)) = work.pop() {
        let (mass, mean, parent_error) = moments(&rows, target, weights);
        if !mean.is_finite() || !parent_error.is_finite() {
            return Err(DesignOptError::Numerical(
                "tree weighted moments exceed finite numerical range".into(),
            ));
        }
        tree.nodes[node].value = mean;
        if rows.len() < options.minimum_samples_split
            || rows.len() / 2 < options.minimum_samples_leaf
            // scikit-learn treats a node as pure when its mean squared error is at most machine epsilon.
            || parent_error <= f64::EPSILON * mass
            || options
                .maximum_depth
                .is_some_and(|maximum| depth >= maximum)
        {
            continue;
        }
        let mut features: Vec<usize> = (0..samples.ncols()).collect();
        if let Some(count) = options.maximum_features {
            features.shuffle(rng);
            features.truncate(count);
        }
        let mut best: Option<(f64, usize, f64)> = None;
        for feature in features {
            let mut sorted = rows.clone();
            sorted.sort_by(|&a, &b| samples[[a, feature]].total_cmp(&samples[[b, feature]]));
            // Prefix and suffix centered moments avoid subtracting large raw second moments.
            let mut prefix = Vec::with_capacity(sorted.len());
            let (mut mass, mut mean, mut squared) = (0.0, 0.0, 0.0);
            for &i in &sorted {
                let next = mass + weights[i];
                let delta = target[i] - mean;
                let updated = mean + weights[i] / next * delta;
                squared += weights[i] * delta * (target[i] - updated);
                mass = next;
                mean = updated;
                prefix.push(squared.max(0.0));
            }
            let mut suffix = vec![0.0; sorted.len()];
            let (mut mass, mut mean, mut squared) = (0.0, 0.0, 0.0);
            for k in (0..sorted.len()).rev() {
                let i = sorted[k];
                let next = mass + weights[i];
                let delta = target[i] - mean;
                let updated = mean + weights[i] / next * delta;
                squared += weights[i] * delta * (target[i] - updated);
                mass = next;
                mean = updated;
                suffix[k] = squared.max(0.0);
            }
            for k in options.minimum_samples_leaf..=sorted.len() - options.minimum_samples_leaf {
                let lo = samples[[sorted[k - 1], feature]];
                let hi = samples[[sorted[k], feature]];
                if lo >= hi {
                    continue;
                }
                let decrease = parent_error - prefix[k - 1] - suffix[k];
                // As in scikit-learn, a split with zero decrease is allowed when the required decrease is zero.
                // It lets a tree separate patterns such as XOR, where no single split lowers the error.
                if decrease / total_weight + f64::EPSILON < options.minimum_impurity_decrease {
                    continue;
                }
                if best.is_none_or(|(gain, _, _)| decrease > gain) {
                    let midpoint = lo / 2.0 + hi / 2.0;
                    best = Some((decrease, feature, if midpoint < hi { midpoint } else { lo }));
                }
            }
        }
        if let Some((_, feature, threshold)) = best {
            let (left_rows, right_rows): (Vec<usize>, Vec<usize>) = rows
                .into_iter()
                .partition(|&i| samples[[i, feature]] <= threshold);
            let left = tree.nodes.len();
            let right = left + 1;
            tree.nodes.push(TreeNode {
                value: 0.0,
                split: None,
            });
            tree.nodes.push(TreeNode {
                value: 0.0,
                split: None,
            });
            tree.nodes[node].split = Some((feature, threshold, left, right));
            work.push((right, right_rows, depth + 1));
            work.push((left, left_rows, depth + 1));
        }
    }
    Ok(tree)
}
