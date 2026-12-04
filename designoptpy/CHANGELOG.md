# Changelog

This file covers every DesignOptPy distribution: `designoptpy`, its component packages, and the Box X-Ray application.

## Unreleased

- Changed selection of the SVM hyperparameter search (`train_svm_classifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. Before, the first tied pair won, which could label every training row alike. The selected pair, `search_score`, and predictions can change. Tradeoff: one more SVC fit per tied pair.
- Added `SklearnSvmClassifier.training_score`: the balanced accuracy of a two-class fit on its training rows.
- Renamed `ClassificationPrediction.boundary_distance` to `decision_score`, without an alias.
- Changed the sign of the scores of `SklearnSvmClassifier.predict` for a one-class fit of False: the scores are now positive for True, as in `decision_function`.
- Removed the `"solution"` name of `measure_choice`; use `"performance"`. `find_uncertainty_score` now defaults to `measure_choice="performance"`, so its records store `"performance"`.
- Renamed the protocol `LimitAcquisition` of `designoptpy.surrogate.sampling` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.

## 0.1.0 - 2026-11-30

First release.
