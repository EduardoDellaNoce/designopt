//! Weighted regression trees and bootstrap forests, fitted independently for each output.

use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::parallel::{WorkerCount, item_stream, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

/// Split and leaf settings of one tree of [`RegressionTreeSurrogate`] or [`EnsembleTreeSurrogate`].
///
/// Row counts include only rows with a positive weight.
#[derive(Debug, Clone)]
pub struct TreeGrowthOptions {
    /// Largest node depth; the root has depth 0, so `Some(0)` gives a constant model. Default: `None`, no limit.
    pub maximum_depth: Option<usize>,
    /// Fewest rows that a node needs before it can split, at least 2. Default: `2`.
    pub minimum_samples_split: usize,
    /// Fewest rows in each child of a split, at least 1. Default: `1`.
    pub minimum_samples_leaf: usize,
    /// Number of randomly proposed coordinates per node, from 1 to the design width.
    /// Default: `None`, every coordinate at every node.
    pub maximum_features: Option<usize>,
    /// Required decrease of the weighted squared error of a split, divided by the total weight of the root,
    /// finite and nonnegative. Default: `0`.
    /// With zero, a split that leaves the error unchanged is accepted, as in scikit-learn. This lets a tree
    /// separate patterns such as XOR, where no single split lowers the error.
    pub minimum_impurity_decrease: f64,
}

impl Default for TreeGrowthOptions {
    fn default() -> Self {
        Self {
            maximum_depth: None,
            minimum_samples_split: 2,
            minimum_samples_leaf: 1,
            maximum_features: None,
            minimum_impurity_decrease: 0.0,
        }
    }
}

/// Settings of [`RegressionTreeSurrogate`].
#[derive(Debug, Clone, Default)]
pub struct RegressionTreeOptions {
    /// Split and leaf settings. Default: [`TreeGrowthOptions::default`].
    pub tree: TreeGrowthOptions,
    /// Seed of the feature proposals. Default: `0`.
    pub seed: u64,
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

/// Piecewise-constant regression tree with a weighted squared-error criterion, one tree per output.
///
/// The model predicts means only; its prediction has no uncertainty.
///
/// # Theory
///
/// A regression tree splits the design space with coordinate thresholds `x_j <= t` into boxes (leaves), and
/// predicts the weighted mean response of the training rows in the leaf of a query. The tree grows greedily from
/// the root: each node takes the split that most decreases the weighted sum of squared residuals around the child
/// means. Candidate thresholds are the midpoints between neighboring distinct values of a coordinate.
/// A node stays a leaf when it has too few rows, reaches the largest depth, has no split with the required
/// decrease, or is pure (its weighted mean squared error is at most machine epsilon).
/// Greedy splits are not globally optimal, and an unlimited tree interpolates noise. The tree cannot extrapolate:
/// every prediction lies within the range of the training responses.
#[derive(Debug, Clone, Default)]
pub struct RegressionTreeSurrogate {
    /// Settings of the next fit.
    pub options: RegressionTreeOptions,
    data: Option<TrainingData>,
    trees: Vec<RegressionTree>,
    /// Fitted node count per response output.
    pub node_counts: Vec<usize>,
}

impl RegressionTreeSurrogate {
    /// Return an unfitted tree with these settings.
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
    /// Fit one unweighted tree per output to the finite paired rows. Errors: as for `fit_weighted`.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit one tree per output with weighted squared error. Zero-weight rows do not enter any node.
    ///
    /// Rows with a nonfinite value are left out. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for a zero design width, an option outside its domain (see [`TreeGrowthOptions`]),
    ///   or invalid rows or weights.
    /// - `Numerical` when the weighted moments of a node overflow.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        validate_options(&self.options.tree, samples.ncols())?;
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let weights = normalized_weights(&data);
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut trees = Vec::new();
        for j in 0..data.measures.ncols() {
            trees.push(build_tree(
                data.samples.view(),
                data.measures.column(j),
                weights.view(),
                &self.options.tree,
                Some(&mut rng),
            )?);
        }
        self.node_counts = trees.iter().map(|t| t.nodes.len()).collect();
        self.trees = trees;
        self.data = Some(data);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for RegressionTreeSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Settings of [`EnsembleTreeSurrogate`].
#[derive(Debug, Clone)]
pub struct EnsembleTreeOptions {
    /// Trees per output, positive. Default: `100`.
    pub trees: usize,
    /// Fit each tree to a bootstrap sample. Default: `true`.
    /// With `false`, every tree sees the same rows, so the trees differ only by their feature proposals.
    pub bootstrap: bool,
    /// Split and leaf settings of every tree. Default: [`TreeGrowthOptions::default`].
    pub tree: TreeGrowthOptions,
    /// Seed of the bootstrap draws and the feature proposals. Default: `0`.
    pub seed: u64,
    /// Random streams of the trees. Default: [`ForestStreams::Shared`], one stream for the whole forest.
    pub streams: ForestStreams,
    /// Threads that build the trees of each output. Default: one, the serial build on the calling thread.
    ///
    /// The forest does not depend on the worker count. With the shared stream, the trees draw their bootstrap
    /// weights first, in tree order, and then build on several threads. This needs no feature subsampling
    /// (`tree.maximum_features = None`), because each feature proposal draws from the stream during the build.
    /// With feature subsampling, several workers need [`ForestStreams::PerTree`]; the shared stream then returns
    /// an input error. The shared stream on several workers holds the bootstrap weights of all trees of one
    /// output at once: `trees` times the row count values.
    pub workers: WorkerCount,
}

/// Random-stream policy of a bootstrap forest.
///
/// A stream is the sequence of random numbers that one generator produces from its seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForestStreams {
    /// One ChaCha8 generator, seeded with `seed`, supplies the bootstrap draws and the feature proposals of every
    /// tree, in output order and tree order.
    #[default]
    Shared,
    /// Tree `t` of output `j` draws its bootstrap weights and its feature proposals from its own stream,
    /// `designopt_core::parallel::item_stream(seed, j * trees + t)`.
    ///
    /// Tradeoff: the forest differs from the shared-stream forest with the same seed. Both forests follow the same
    /// sampling distribution. The per-tree streams let trees with feature subsampling build on several workers,
    /// and the forest still does not depend on the worker count.
    PerTree,
}

impl Default for EnsembleTreeOptions {
    fn default() -> Self {
        Self {
            trees: 100,
            bootstrap: true,
            tree: TreeGrowthOptions::default(),
            seed: 0,
            streams: ForestStreams::Shared,
            workers: WorkerCount::ONE,
        }
    }
}

/// Bootstrap forest of weighted squared-error regression trees, one forest per output.
///
/// # Theory
///
/// Bootstrap aggregation (bagging) fits each tree to a bootstrap sample: as many rows as there are rows with
/// positive weight, drawn uniformly with replacement. A row drawn `m` times enters the tree with `m` times its
/// weight. The forest predicts the mean of its trees. Averaging trees fitted to different samples reduces the
/// variance of a single deep tree; feature subsampling (`tree.maximum_features`) decorrelates the trees further.
/// The spread between trees is not a calibrated uncertainty, so the prediction reports none.
#[derive(Debug, Clone, Default)]
pub struct EnsembleTreeSurrogate {
    /// Settings of the next fit.
    pub options: EnsembleTreeOptions,
    data: Option<TrainingData>,
    forests: Vec<Vec<RegressionTree>>,
}

impl EnsembleTreeSurrogate {
    /// Return an unfitted forest with these settings.
    pub fn new(options: EnsembleTreeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for EnsembleTreeSurrogate {
    /// Average the tree predictions of each output. The prediction has no uncertainty.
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
    /// Fit one unweighted forest per output to the finite paired rows. Errors: as for `fit_weighted`.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit one forest per output; each tree weights a row by its observation weight times its bootstrap count.
    ///
    /// The same seed gives the same forest. The trees of one output build on
    /// [`EnsembleTreeOptions::workers`] threads; the result and the first error in tree order do not depend
    /// on the worker count. Rows with a nonfinite value are left out. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for a zero tree count, an invalid tree setting (see [`TreeGrowthOptions`]), invalid
    ///   rows or weights, or feature subsampling with [`ForestStreams::Shared`] on more than one worker.
    /// - `Numerical` when the weighted moments of a node overflow.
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
        let workers = self.options.workers;
        let streams = self.options.streams;
        if streams == ForestStreams::Shared
            && !workers.is_serial()
            && self.options.tree.maximum_features.is_some()
        {
            return Err(DesignOptError::InvalidInput(
                "a forest with feature subsampling on several workers needs per-tree streams (ForestStreams::PerTree): the shared stream supplies the feature proposals during each build".into(),
            ));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let base = normalized_weights(&data);
        let active: Vec<usize> = (0..base.len()).filter(|&i| base[i] > 0.0).collect();
        let (bootstrap, seed, tree_count) = (
            self.options.bootstrap,
            self.options.seed,
            self.options.trees,
        );
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut forests = Vec::new();
        for j in 0..data.measures.ncols() {
            let samples = data.samples.view();
            let target = data.measures.column(j);
            let tree = &self.options.tree;
            let forest = match streams {
                // The serial shared stream: draw the bootstrap of a tree, then build it, in tree order.
                ForestStreams::Shared if workers.is_serial() => {
                    let mut forest = Vec::with_capacity(tree_count);
                    for _ in 0..tree_count {
                        let weights = bootstrap_weights(&base, &active, bootstrap, &mut rng);
                        forest.push(build_tree(
                            samples,
                            target,
                            weights.view(),
                            tree,
                            Some(&mut rng),
                        )?);
                    }
                    forest
                }
                // Without feature subsampling, a build draws nothing. Draw all bootstraps first, in tree order,
                // so the shared stream keeps its serial order; then the builds are independent.
                ForestStreams::Shared => {
                    let all_weights: Vec<Array1<f64>> = (0..tree_count)
                        .map(|_| bootstrap_weights(&base, &active, bootstrap, &mut rng))
                        .collect();
                    try_map_ordered(workers, &all_weights, |_, weights| {
                        build_tree(samples, target, weights.view(), tree, None)
                    })?
                }
                // Every tree draws from its own stream, so the trees are independent.
                ForestStreams::PerTree => {
                    let indices: Vec<usize> = (0..tree_count).collect();
                    try_map_ordered(workers, &indices, |t, _| {
                        let mut stream = item_stream(seed, (j * tree_count + t) as u64);
                        let weights = bootstrap_weights(&base, &active, bootstrap, &mut stream);
                        build_tree(samples, target, weights.view(), tree, Some(&mut stream))
                    })?
                }
            };
            forests.push(forest);
        }
        self.forests = forests;
        self.data = Some(data);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

/// Return the training weights of one forest tree: the base weights times bootstrap row multiplicities.
///
/// Inputs: the normalized base weights, the rows with positive base weight, the bootstrap flag, and the generator.
/// With `bootstrap`, the tree draws `active.len()` rows uniformly with replacement from the active rows, and each
/// weight is its base weight times the number of draws of its row. Without `bootstrap`, it returns the base weights
/// and draws nothing.
fn bootstrap_weights(
    base: &Array1<f64>,
    active: &[usize],
    bootstrap: bool,
    rng: &mut ChaCha8Rng,
) -> Array1<f64> {
    if !bootstrap {
        return base.clone();
    }
    let mut multiplicity = Array1::<f64>::zeros(base.len());
    for _ in 0..active.len() {
        multiplicity[active[rng.random_range(0..active.len())]] += 1.0;
    }
    base * &multiplicity
}

impl SurrogateModel for EnsembleTreeSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Validate finite impurity controls and nonempty permitted split/leaf/feature counts.
fn validate_options(options: &TreeGrowthOptions, dimensions: usize) -> Result<()> {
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

/// Sort rows by one feature value, with ties in increasing row order.
///
/// Input: rows in increasing order and one feature column. Output: the rows ordered by `total_cmp` of the feature.
/// The sort is stable, so equal values keep increasing row order. This order is a total order on (value, row).
fn sorted_by_feature(rows: &[usize], samples: ArrayView2<'_, f64>, feature: usize) -> Vec<usize> {
    let mut sorted = rows.to_vec();
    sorted.sort_by(|&a, &b| samples[[a, feature]].total_cmp(&samples[[b, feature]]));
    sorted
}

/// Find the best threshold split of one feature from its sorted rows. Update `best` when the decrease is larger.
///
/// Inputs: the node rows sorted by the feature, the data, the parent error, the total root weight, the options,
/// two scratch buffers, and the incumbent `(decrease, feature, threshold)`. The prefix and suffix centered moments
/// give the child errors at every cut. A cut needs distinct neighboring values and `minimum_samples_leaf` rows on
/// each side. The threshold is the midpoint of the neighbors, or the lower value when the midpoint rounds up.
#[allow(clippy::too_many_arguments)] // Keep the sorted rows, data, controls, buffers, and incumbent visible.
fn best_feature_split(
    sorted: &[usize],
    feature: usize,
    samples: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    parent_error: f64,
    total_weight: f64,
    options: &TreeGrowthOptions,
    prefix: &mut Vec<f64>,
    suffix: &mut Vec<f64>,
    best: &mut Option<(f64, usize, f64)>,
) {
    // Prefix and suffix centered moments avoid subtracting large raw second moments.
    prefix.clear();
    let (mut mass, mut mean, mut squared) = (0.0, 0.0, 0.0);
    for &i in sorted {
        let next = mass + weights[i];
        let delta = target[i] - mean;
        let updated = mean + weights[i] / next * delta;
        squared += weights[i] * delta * (target[i] - updated);
        mass = next;
        mean = updated;
        prefix.push(squared.max(0.0));
    }
    suffix.clear();
    suffix.resize(sorted.len(), 0.0);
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
        // A split with zero decrease passes a zero requirement (see `minimum_impurity_decrease`).
        if decrease / total_weight + f64::EPSILON < options.minimum_impurity_decrease {
            continue;
        }
        if best.is_none_or(|(gain, _, _)| decrease > gain) {
            let midpoint = lo / 2.0 + hi / 2.0;
            *best = Some((decrease, feature, if midpoint < hi { midpoint } else { lo }));
        }
    }
}

/// Grow a tree with an explicit node stack. This avoids recursion limits for deep unpruned trees.
///
/// Inputs: finite rows, one target column, nonnegative weights (zero-weight rows are left out), the options,
/// and the generator that proposes features when `maximum_features` is set. Without feature subsampling, the tree
/// draws no random numbers, and the generator can be None. Output: the fitted tree, a numerical error when the
/// weighted moments overflow, or an input error when feature subsampling has no generator.
///
/// Each node sorts its rows by every proposed feature and scans the cuts of each sorted list.
/// Without feature subsampling, every node uses every feature. The tree then sorts the root rows once per feature
/// and splits each sorted list stably into the two children. A stable split of a list in (value, row) order keeps
/// that order, so each child list equals a sort of the child rows, and every split is the same as with sorting
/// at each node. This removes the sort of `r log r` comparisons per node and feature, for `d` lists of memory.
///
/// Every open node owns one segment `start..end` of the row list and of each sorted list. A split reorders the
/// segment in place, left child rows first, so the tree needs no list allocation per node.
fn build_tree(
    samples: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    options: &TreeGrowthOptions,
    mut rng: Option<&mut ChaCha8Rng>,
) -> Result<RegressionTree> {
    // The node rows stay in increasing row order, so the node moments add the rows in that order.
    let mut row_list: Vec<usize> = (0..samples.nrows()).filter(|&i| weights[i] > 0.0).collect();
    let total_weight = row_list.iter().map(|&i| weights[i]).sum::<f64>();
    let mut tree = RegressionTree {
        nodes: vec![TreeNode {
            value: 0.0,
            split: None,
        }],
    };
    // Without subsampling, keep one sorted row list per feature.
    let mut sorted_lists = options.maximum_features.is_none().then(|| {
        (0..samples.ncols())
            .map(|feature| sorted_by_feature(&row_list, samples, feature))
            .collect::<Vec<_>>()
    });
    let mut work = vec![(0, 0, row_list.len(), 0_usize)];
    let (mut prefix, mut suffix, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
    let mut goes_left = vec![false; samples.nrows()];
    while let Some((node, start, end, depth)) = work.pop() {
        let rows = &row_list[start..end];
        let (mass, mean, parent_error) = moments(rows, target, weights);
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
        let mut best: Option<(f64, usize, f64)> = None;
        if let Some(lists) = &sorted_lists {
            for (feature, sorted) in lists.iter().enumerate() {
                best_feature_split(
                    &sorted[start..end],
                    feature,
                    samples,
                    target,
                    weights,
                    parent_error,
                    total_weight,
                    options,
                    &mut prefix,
                    &mut suffix,
                    &mut best,
                );
            }
        } else {
            let mut features: Vec<usize> = (0..samples.ncols()).collect();
            if let Some(count) = options.maximum_features {
                let Some(rng) = rng.as_deref_mut() else {
                    return Err(DesignOptError::InvalidInput(
                        "tree feature subsampling needs a random stream".into(),
                    ));
                };
                features.shuffle(rng);
                features.truncate(count);
            }
            for feature in features {
                let sorted = sorted_by_feature(rows, samples, feature);
                best_feature_split(
                    &sorted,
                    feature,
                    samples,
                    target,
                    weights,
                    parent_error,
                    total_weight,
                    options,
                    &mut prefix,
                    &mut suffix,
                    &mut best,
                );
            }
        }
        if let Some((_, feature, threshold)) = best {
            for &i in rows {
                goes_left[i] = samples[[i, feature]] <= threshold;
            }
            // Split the node segment of every list stably: each child keeps the order of its parent.
            let middle =
                start + stable_partition(&mut row_list[start..end], &goes_left, &mut scratch);
            if let Some(lists) = &mut sorted_lists {
                for list in lists.iter_mut() {
                    stable_partition(&mut list[start..end], &goes_left, &mut scratch);
                }
            }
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
            work.push((right, middle, end, depth + 1));
            work.push((left, start, middle, depth + 1));
        }
    }
    Ok(tree)
}

/// Move the rows marked left to the front of `segment`, and keep the order within both groups.
///
/// Inputs: one segment of row indices, one mark per supplied row, and a reusable buffer. Output: the left count.
/// Left rows move forward in place, because a left row never moves behind its old position. The right rows
/// wait in the buffer and then fill the end of the segment.
fn stable_partition(segment: &mut [usize], goes_left: &[bool], scratch: &mut Vec<usize>) -> usize {
    scratch.clear();
    let mut left = 0;
    for position in 0..segment.len() {
        let row = segment[position];
        if goes_left[row] {
            segment[left] = row;
            left += 1;
        } else {
            scratch.push(row);
        }
    }
    segment[left..].copy_from_slice(scratch);
    left
}
