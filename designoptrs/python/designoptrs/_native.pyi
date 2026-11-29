"""Typed boundaries for the optional native DesignOptRs extension."""
from typing import Literal, Sequence, final, Callable, Generator, NotRequired, TypeAlias, Generic, Mapping, Self, overload
from pathlib import Path
from os import PathLike
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .contracts import BfgsUpdateRecord, CoordinateControl, FloatArray, BoolArray, BoxMeasure, BoxOptimizationResult, BoxProgress, BoxSsoOptions, DesignEvaluator, Gradient, LimitedMemoryBfgsOptions, Objective, VectorizedObjective, PointOptimizationResult, PointProgress, TrimOptions, TrimResult, BatchModel, BottomUpMapping, DeficitConversionOptions, DifferentiationOptions, DifferentiationResult, IntegrationOptions, IntegrationResult, MappingDiagnostics, Ode, OdeWithOutputs, FilterOptions, FilterResult, PatternProgress, PatternSearchOptions, PatternSearchResult, RegionCriterion, SamplingResult, TrussResult, SurrogateFitDiagnostics, SurrogateKind, SurrogateOptions, TrainingData, ActiveSetOptions, ConjugacyCallback, ConvergenceCallback, GradientMethod, GradientOptimizationResult, GradientProgress, Hessian, LinearConstraintsOptions, LocalOptions, ProgramResult, SimplexOptions, ConstrainedMethod, ConstrainedOptions, ConstrainedOptimizationResult, ConstrainedProgress, ConstraintCallback, DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationMethod, PopulationProgress, PopulationResult, XRayEvaluator, XRayProjectionResult, XRayWorkPlan, XRayStoredBoxResult, ClassifierKind, ClassifierOptions, ClassifierFitDiagnostics, ClassificationPrediction, ScalarizationOptions, ScalarizationResult, GoldenSectionOptions, BacktrackingOptions, ScalarLineSearchIteration, ScalarLineSearchResult, CustomLineSearchSelection, CustomLineSearch, SequentialOptions, MovingAsymptotesOptions, FeasibleStartOptions, CustomInnerResult, FeasibleStartResult, CovarianceMatrixAdaptationOptions, BruteForceOptions, ParetoSearchOptions, MultiobjectivePopulation, ParetoIteration, ParetoResult, BooleanArray, CountSchedule, RegionDefinition, RegionClassification, GeometryWorkPolicy, RegionSamplingOptions, HitAndRunOptions, RegionSamplingRecord, RegionSamplingResult, MeasureOptions, MeasureEstimate, PlanarTrimmingOptions, CornerTrimmingOptions, DesignLabels, RandomProvenance, ComponentTrimmingOptions, ComponentSsoOptions, ComponentCutRecord, ComponentTrimResult, ComponentTrimData, ComponentLeannessResult, ComponentGeometryEvidence, FinalizationTimings, SsoOperationSummary, ChaChaGeneratorState, TrimmingTimings, ComponentIterationRecord, ComponentOptimizationResult, RegressionKernel, GaussianCovariance, GaussianTrend, NonlinearResponse, NonlinearJacobian, KernelRidgeOptions, SupportVectorRegressionOptions, RegressionTreeOptions, EnsembleTreeOptions, NeuralNetworkOptions, NonlinearOptions, StepwiseLinearOptions, KernelRidgeFitDiagnostics, TreeFitDiagnostics, EnsembleFitDiagnostics, SupportVectorOutputDiagnostics, SupportVectorFitDiagnostics, NeuralTrainingStep, NeuralFitDiagnostics, NonlinearOutputDiagnostics, NonlinearFitDiagnostics, StepwiseTrial, StepwiseOutputDiagnostics, StepwiseFitDiagnostics, GaussianNativeCallbackName, GaussianComponentProvenance, GaussianProcessProvenance, GaussianProvenance, OptimizationDirection, BatchAcquisition, AcquisitionOptimizerOptions, AcquisitionOptimizationResult, CandidateSelection, RegressionMetrics, CrossValidationOptions, CrossValidationFold, CrossValidationResult, ModelSelectionOptions, ModelSelectionScore, ModelSelectionResult, ResponseEvaluator, LearningAcquisition, LearningStrategy, LearningStopReason, LearningRunOptions, PredictedRegion, ActiveLearningOptions, ClassifierActiveLearningOptions, EffectiveLearningRunOptions, EffectiveClassifierLearningOptions, LearningIteration, ActiveLearningResult, ClassifierLearningIteration, ClassifierActiveLearningResult, OptimizationStatus, AugmentedLagrangianOptions, ScorerCallbacks, PerformanceScorerCallbacks, MinkowskiParameters, MinkowskiMetric, StandardizedParameters, StandardizedMetric, MahalanobisParameters, MahalanobisMetric, DistanceMetric, SuppliedDistance, PooledDistanceParameters, PooledDistance, CompensationDistancePolicy, NearestNeighborParameters, NearestNeighborPath, CompensationPathPolicy, CompensationScoring, CompensationRetention, CompensationOptions, MultiFidelityDiagnostics, CompensationSearchResult, CompensationSolverEvidence, CompensationSampleDiagnostics, CompensationBaseEvaluationRecord, CompensationDiagnostics, UncertaintyValidationStatus, FrozenConversionPolicy, UncertaintyThresholdResult, UncertaintyScoreSearchOptions, UncertaintyValidationIteration, UncertaintyScoreSearchResult, RayStartSelector, RayDirectionSampler, DesignBoxSampler, SamplingDistanceOptions, LineSearchSamplingOptions, RegionalPoolOptions, SamplingTarget, SamplingRayIteration, SamplingRayResult, TwoRaySamplingEvidence, LineSearchSamplingDiagnostics, LineSearchSamplingResult, EffectiveRegionalPoolOptions, RegionalSamplingDiagnostics, RegionalSamplingResult, BoxIteration, DeficitScoringOptions, PopulationIteration, AssignmentGeneticOptions, BoxBatchCase, BoxBatchOutput, BoxBatchRun, BoxGrouping, BoxIterationMetrics, BoxRunMetrics, CommonDesignOptions, CommonDesignResult, CommonalityEntry, CommonalityValidationResult, ComponentBatchCase, ComponentBatchOutput, ComponentBatchRun, ComponentIterationMetrics, ComponentRunMetrics, ConstraintToleranceEvidence, ContinuousOptimizerOutput, ContinuousSearchOptions, ContinuousSearchResult, CornerCutData, CornerCutTag, DescriptiveStatistics, DirectSamplingOptions, DomainPopulationOptions, EffectiveAcquisitionOptimizerOptions, EffectiveOptimalSamplingOptions, FamilyAssignmentSearch, FamilyDiagnostics, FamilyOptimizationCandidate, FamilyOptimizationOptions, FamilyOptimizationResult, FamilyTermination, FamilyTrial, FastForwardDiagnostics, FeasibleParetoCandidate, FeasibleParetoIteration, FeasibleParetoResult, FeasiblePopulationCandidate, FeasiblePopulationIteration, FeasiblePopulationResult, FiniteDifferenceCoefficientResult, GeneticAssignmentSearch, GeneticOperators, GroupingOptions, GroupingResult, LiteralBatchCase, OptimalSamplingDiagnostics, OptimalSamplingOptions, OptimalSamplingResult, ParetoViolationTies, PhysicalCandidateEvidence, PlanarCutData, PlanarCutTag, PopulationConvergenceState, PopulationDomainEvidence, PopulationFeasibilityOptions, PopulationSampler, RandomGroupingOptions, RegionGeometryEvidence, SamplingAcquisition, SamplingOptimizationIteration, SamplingOptimizationQuery, SamplingOptimizationReport, SamplingOptimizationTrial, SamplingOptimizer, ScalarDomainMethod, ScoreThreshold, SearchOutcome, SignalDerivativeResult, StencilAdapter, StencilDerivativeResult, StencilModel, StencilOptions, TrimmingProposal, AffineCoefficientRecovery, CallbackProgramOptions, CoefficientEvaluation, CoefficientEvaluationCounts, CoefficientFunction, CoefficientProbeOptions, CoefficientRecoveryEvidence, CoefficientValidationEvidence, LinearCallbackProgramResult, LinearProgramRecovery, ProgramBoundsInput, ProgramValidationEvidence, QuadraticCallbackProgramResult, QuadraticCoefficientRecovery, QuadraticProgramRecovery, SurrogateCallback, SurrogateCallbackFactory, SurrogateTemplate, GaussNewtonOptions, LeastSquaresIteration, LeastSquaresOptions, LeastSquaresResult, LeastSquaresTrial, LevenbergMarquardtOptions, NelderMeadIteration, NelderMeadOptions, NelderMeadResult, NelderMeadTrial, TrustRegionIteration, TrustRegionOptions, TrustRegionResult, TrussEvaluationDiagnostics, TrussMappingResult, ArchiveLimits, Band2d, Camera3d, Color, ColorCategory, ConstrainedCallbacks, ConstrainedIteration, ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions, ConstrainedPatternSearchResult, ConstrainedPollEvaluation, ConstraintJacobianProvider, ContourSegment, CoordinateOrder, CountedInnerOptimizer, CsvOptions, CustomInnerSelection, DistanceOptions, FieldLimits, Label3d, SceneLegendEntry, LevelTriangle, Line3d, LinearConstraintsEvidence, LiteralLimits, MetadataScalar, OutputLimits, PlotOptions, Point3d, ReferenceLine, ScalarDerivativeProvider, SceneDefinition, Series2d, SpreadsheetKind, Triangle3d, TrussPlotOptions, HistoryLineName, WorkbookCellKind, WorkbookLimits, WorkbookModelData, ZipLimits, BoxRegionSamplingOptions, BoxRegionSamplingResult, ClassificationEvaluationArrays, ClassificationMetrics, ConfusionMatrix, ContinuousMappingOptions, ContinuousMappingSetup, CoreHitAndRunHistory, CoreHitAndRunOptions, CoreHitAndRunResult, CoreHitAndRunTransition, DesignSpaceGridData, DynamicWorkEvidence, EffectiveLearningSnapshotOptions, EffectiveLearningWorkflowOptions, FixedVariableDesignData, FunctionalCurveHandle, FunctionalModel, InterpolatorFactory, LatinCandidateDiagnostics, LatinCoordinateDescentOptions, LatinHypercubeOptions, LatinHypercubeResult, LearningFitStage, LearningPredictionWork, LearningSamplingEvidence, LearningSnapshotOptions, LearningWorkflowCallbacks, LearningWorkflowIteration, LearningWorkflowOptions, LearningWorkflowResult, LearningWorkflowSelection, LearningWorkflowSnapshot, LearningWorkflowStrategyOptions, MetadataT, AnalyticalScore, AnalyticalSnapshotCallback, CallableMappingMetadata, DynamicGeometryEvidence, DynamicProviderProposal, DynamicRegionOperations, DynamicRegionProvider, DynamicRegionSnapshot, DynamicSubsetEvidence, DynamicTrimmingProposal, FamilyOptimizer, FamilyOptimizerReport, FamilyOptimizerRequest, FeasibilityT, ModelSelectionLoss, OutputT, PerformanceT, PreparedFamilyAssignment, RegionCapabilities, RegionDescriptor, RegionJson, RegionMetadataData, RegionMetadataOnly, RegionRegistryRestore, RegionSnapshotCallback, SnapshotRegionProvider, SurrogateMappingMetadata, SystemT, ValidationSplit, GaussianHyperparameterTermination, EffectiveLloydOptions, LatinLloydOptimization, LloydGeometryDiagnostics, LloydIteration, LloydOptions, LloydResult, LloydTermination, LloydWork, BoundarySelectionOptions, BoundarySelectionResult, DistancePathResult, EffectiveGaussianCovarianceSolution, GaussianCallbackOptimizerProvenance, GaussianCovarianceOptimizer, GaussianCovarianceOptimizerDiagnostics, GaussianCovarianceOptimizerProvenance, GaussianCovarianceOptimizerTrial, GaussianCovarianceProblem, GaussianCovarianceSolution, GaussianLogCoordinate, PointDistanceOptions, RegionDistanceOptions, RegionIndexArray, RegionLineSearchHistory, RegionLineSearchOptions, RegionLineSearchResult, RegionMetricSource, SelectMaxDistanceResult, GaussianProcessFitDiagnostics, BayesianBatchOptimizer, BayesianOptimizationBatch, BayesianOptimizationReport, BayesianOutputSelection, BayesianWorkflowCallbacks, BayesianWorkflowIteration, BayesianWorkflowOptions, BayesianWorkflowResult, EffectiveBayesianWorkflowOptions, MappingLearningCallbacks, MappingLearningEvaluationRecord, MappingLearningEvent, MappingLearningResult, StagedOutputT, ClassifierBoundaryDiagnostics, ClassifierBoundaryOptions, ClassifierMappingLearningEvent, ClassifierMappingLearningResult, ClassifierWorkflowCallbacks, ClassifierWorkflowIteration, ClassifierWorkflowResult, ClassifierWorkflowSnapshot, XRayConfigurationStamp, XRayConfigurationStatus, XRayEvaluatorFactory, XRayInputEvaluatorFactory, XRayInputProvider, XRayInputRecord, XRayInputSamplerFactory, XRayJobKind, XRayResultKind, XRayJsonValue, XRayOptimizationEvidence, XRayOptimizationIteration, XRayOptimizationWorkPlan, XRayPredictionWork, XRayProgress, XRayProjectionEvidence, XRayResourceLimits, XRayResultEvidence, XRaySampler, XRaySamplerFactory, XRaySamplingDiagnostics, XRaySamplingPolicy, XRaySelectedSample, EstimatorFactory, EstimatorFitAdapter, EstimatorPredictionAdapter, EstimatorT, CallbackModelT, EstimatorGeneralizedFitAdapter, GeneralizedSurrogateFit, DirectDistanceParameters, EffectiveDistanceMetric, MahalanobisDistanceParameters, MinkowskiDistanceParameters, StandardizedDistanceParameters, CustomLineSearchChoice, CustomLineSearchGenerator, LocalBacktrackingOptions, LocalGoldenSectionOptions, ComponentCutDescription, ComponentCutDiagnostic, ComponentCutMeasureQuery, ComponentCutRanker, ComponentExternalWork, ComponentMeasureReply, ComponentPassCut, ComponentPassDiagnostic, ComponentPassRanker, ComponentStrategyOutcome, ComponentStrategyWork, ComponentTrimmerOutput, ComponentTrimmerRequest, ComponentTrimmingControls, ComponentWholeTrimmer, DynamicCutMetadata, DynamicCutTag, GaussianKernel, GaussianBasis, GaussianOptimizationParameter, GaussianOptimizationControl, GaussianFallbackOptions, GaussianCovarianceGradientQuery, GaussianCovarianceGradientEvaluation, GaussianBuiltinCovarianceProvenance, GaussianBuiltinTrendProvenance, GaussianCallbackComponentProvenance, GaussianFamilyScore, GaussianOutputFitDiagnostics, RandomFeatureKernelOptions, RandomFeatureOutputDiagnostics, RandomFeatureKernelDiagnostics, RegressionFactoryEstimatorOptions, RegressionFactoryOptions, RegressionFactoryTreeParameters, RegressionFactoryEnsembleParameters, RegressionFactoryKernelParameters, RegressionFactoryNetworkParameters, RegressionFactoryTreeEvidence, RegressionFactoryEnsembleEvidence, RegressionFactoryKernelEvidence, RegressionFactoryNetworkEvidence, RegressionFactoryParameters, RegressionFactoryTrial, RegressionFactoryOutputDiagnostics, RegressionFactoryDiagnostics, StationarityOptions, ObservationWitness, SlpDiagnostics, SqpDiagnostics, MmaSubproblemOptions, MmaSubproblemResult, MmaSubproblemSolver, EvaluationBudget, PopulationConvergenceOptions, PopulationStop, FeasiblePopulationStop, VelocityOptionT, ConvergenceOptionT, PopulationVelocitySampler, PopulationConvergenceCallback, XRayNumericArray, XRaySessionInputLimits, XRayUnavailableMetadata, XRayChunkedMetadata, CandidateSliceMembership, CandidateSliceMembershipRecord, CandidateSliceClassifier, SsoTerminationReason, GrowthRateUpdate, ComponentPassMeasureQuery, FittedCoordinateStencil, StencilSampleLayout, CallbackProgramQualification, XRayNumericChannelLayout, FamilyStopReason, SampleRanking, FamilyRejectionReason, SubproblemCheck, SubproblemEvidence, SubsetResult, AssignmentResult, AssignmentSchemeData, AssignmentEnumeration, RestrictedAssignmentEnumeration, VariantScoreCallback, FamilyFinalStatus, CommonDesignFinderReport, CommonDesignFinder, RegionScoringOptions, PlanarRegionOptions, CornerRegionOptions, HullRegionOptions, BoxRegionOptions, MembershipOptionT, CommonOptimizerOptionT, ConstraintOptionT, FamilyConstraintOptionT, FamilyOptimizerOptionT, FamilyMembershipResidual, FamilyVariantConstraint, FamilyCompleteConstraint, FamilyOptimizerWithOptions, TrussConditionMethod, TubeSectionProperties, IndexBaseConversion, TrussTopology, BarPropertyTrussStudy, TrussUnits, MovableNodeTrussStudy, BfgsInverseUpdateRecord, ObjectiveBaseTerms, FamilyMetaheuristic, FamilyMetaheuristicWithOptions, MetaheuristicOptionT, StationarityEvidence, EvaluationOptions
__all__ = ['PointBounds', 'OdeEvaluation', 'integrate_ode_runge_kutta_with_outputs', 'FilterState', 'filter_first_order', 'low_pass_filter_first_order', 'derivative_with_low_pass_filter', 'spencer_smoothing', 'Classifier', 'ConstraintResiduals', 'optimize_constrained', 'optimize_population', 'XRayDomain', 'XRaySampleData', 'XRayEvaluation', 'compute_xray_projections', 'DesignBox', 'DesignEvaluation', 'InterpolationCurve', 'FunctionalVariable', 'build_functional_samples', 'Ellipsoid', 'pairwise_distances', 'sample_box', 'score_deficits', 'MappingResponse', 'MappedDesignEvaluator', 'expand_fixed_variables', 'sample_latin_hypercube', 'sample_full_factorial', 'sample_rejection', 'pattern_search_defaults', 'pattern_search', 'RungeKuttaTableau', 'finite_differences_coefficients', 'finite_differences_derivative', 'differentiate', 'integrate_ode_runge_kutta', 'TrussDesignRejected', 'TrussModel', 'TrussGeometry', 'prepare_truss_geometry', 'analyze_truss', 'Prediction', 'Surrogate', 'LinearProgram', 'QuadraticProgram', 'solve_linear_program', 'solve_quadratic_program', 'optimize_gradient', 'measure_to_deficit', 'limited_memory_bfgs_defaults', 'limited_memory_bfgs', 'box_sso_defaults', 'optimize_box', 'trim_box', 'CandidateRegion', 'ComponentLayout', 'ResponseLimits', 'SelectedSurrogate', 'backtracking_search', 'brute_force_sampling', 'classify_designs', 'component_phase_iterations', 'component_sso_defaults', 'confidence_bound', 'covariance_matrix_adaptation', 'cross_validate', 'estimate_region_measure', 'expected_improvement', 'find_feasible_start', 'gaussian_straddle_acquisition', 'golden_section_search', 'initialize_component_regions', 'maximum_uncertainty', 'nondominated_mask', 'objective_base_terms', 'optimize_acquisition', 'optimize_components', 'optimize_components_from_box', 'pareto_search', 'probability_of_improvement', 'regression_metrics', 'sample_component_shapes', 'sample_individual_feasible', 'sample_all_feasible', 'sample_region', 'scalarize', 'scalarize_linear', 'scalarize_quadratic', 'scalarize_worst_case', 'select_model', 'select_objective_terms', 'train_active', 'train_classifier_active', 'trim_components', 'NativeEvaluator', 'compensation_defaults', 'find_uncertainty_score', 'sample_exploration_line_search', 'sample_exploration_random', 'sample_limit_line_search', 'sample_limit_random', 'validate_uncertainty_threshold', 'AssignmentIterator', 'AssignmentScheme', 'StencilDifferentiationPlan', 'assignment_schemes', 'descriptive_statistics', 'differentiate_stencil', 'common_bounds', 'find_common_design', 'finite_differences_coefficients_with_diagnostics', 'gradient_from_function_values', 'group_boxes', 'group_intervals', 'group_regions', 'iter_assignment_schemes', 'make_components_lean', 'optimize_population_domain', 'optimize_product_family', 'paired_difference_statistics', 'pareto_search_domain', 'prediction_range_from_training', 'read_box_batch_cases', 'read_component_batch_cases', 'region_trimming_candidates', 'run_box_batch', 'run_component_batch', 'sample_exploration_optimal_acquisition', 'sample_limit_optimal_acquisition', 'score_threshold_decision', 'signal_derivative', 'validate_component_commonality', 'write_batch_cases', 'AffineCoefficients', 'CallbackSurrogate', 'FunctionEvaluation', 'QuadraticCoefficients', 'extract_affine_coefficients', 'extract_quadratic_coefficients', 'recover_linear_program', 'recover_quadratic_program', 'solve_linear_program_callbacks', 'solve_quadratic_program_callbacks', 'validate_affine_coefficients', 'validate_quadratic_coefficients', 'nelder_mead', 'optimize_least_squares', 'trust_region', 'PredictionRange', 'TrussApplicationDefinition', 'evaluate_movable_node_truss', 'evaluate_truss_bar_properties_movable_nodes', 'tube_section_properties', 'compute_affine_rank', 'convert_index_base', 'truss_topology', 'bar_property_truss_study', 'movable_node_truss_study', 'TRUSS_TOPOLOGY_NAMES', 'BAR_PROPERTY_TRUSS_STUDY_NAMES', 'MOVABLE_NODE_TRUSS_STUDY_NAMES', 'evaluate_truss_bar_properties', 'evaluate_truss_bar_properties_fixed_material', 'truss_performance_names', 'two_bar_definition', 'ContourData', 'IsosurfaceData', 'MmaSubproblem', 'PreparedDistanceMetric', 'RunArchive', 'Scene3d', 'SpreadsheetValue', 'SvgPlot', 'Workbook', 'WorkbookCell', 'bfgs_inverse_update', 'boxes_svg', 'contours_2d', 'diagnostic_svg', 'ellipse_svg', 'ellipsoid_scene', 'finite_difference_gradient', 'finite_difference_hessian', 'finite_difference_jacobian', 'fletcher_reeves_coefficient', 'format_spreadsheet_value', 'heatmap_svg', 'history_svg', 'history_xy_svg', 'intervals_svg', 'isosurface_scene', 'isosurfaces_3d', 'level_crossings_1d', 'mma_subproblem', 'parse_spreadsheet_value', 'pattern_search_with_constraints', 'population_svg', 'projected_gradient_norm', 'read_csv', 'read_numeric_csv', 'read_workbook_model_data', 'scatter_matrix_svg', 'scatter_svg', 'scatter_svg_colored', 'staged_output_files', 'surrogate_svg', 'svg_grid', 'truss_diagnostic_svg', 'write_csv', 'write_numeric_csv', 'ContinuousVariableMapping', 'FixedVariableMapping', 'FunctionalCurve', 'GridResponse', 'arithmetic_crossover', 'damped_bfgs_hessian_update', 'boundary_mutation', 'classification_evaluation_metrics', 'classification_membership_metrics', 'classification_metrics', 'compute_design_space_grid_value', 'confusion_matrix', 'evaluate_samples', 'heuristic_crossover', 'inverse_fitness', 'is_negligible_step', 'learning_workflow_defaults', 'normalized_fitness', 'roulette_wheel_selection', 'sample_box_region', 'sample_hit_and_run', 'sample_latin_hypercube_with_options', 'train_learning_workflow', 'uniform_mutation', 'variable_exchange_crossover', 'CallableMapping', 'DynamicRegionCut', 'MappingPrediction', 'MappingResult', 'MeasureOutput', 'RegionMetadata', 'RegionRegistry', 'SurrogateMapping', 'ValidationPlan', 'analytical_region', 'apply_dynamic_trimmings', 'dynamic_region', 'dynamic_region_with_evidence', 'dynamic_subset_evidence', 'dynamic_trimming_candidates', 'initialize_dynamic_region', 'region_metadata', 'box_measure_minimum_length', 'box_volumes', 'box_measure_volume', 'finite_solver_residuals', 'relax_lloyd_unit', 'boundary_samples', 'closest_points_with_different_labels', 'prepare_distance_metric', 'region_limit_line_search', 'select_max_distance', 'sort_min_distance', 'with_gaussian_covariance_optimizer', 'grown_initial_sampling_region', 'train_bayesian_workflow', 'LearningEvaluation', 'train_mapping_workflow', 'CheckedXRayResult', 'WorkflowClassifier', 'XRayEvaluatorRegistry', 'XRayInputSnapshot', 'XRayJobControl', 'XRaySamplingOutcome', 'XRaySession', 'XRayWorker', 'read_xray_diagnostic_archive', 'read_xray_workbook', 'train_classifier_workflow', 'estimator_surrogate', 'ScheduledSelector', 'ComponentStrategyCut', 'trim_components_with_strategies', 'finite_difference_gradient_and_hessian', 'ClassificationPredicate', 'with_gaussian_selection_loss', 'MmaSubproblemContext', 'CandidateSliceData', 'candidate_slice', 'ackley', 'branin', 'default_candidate_count', 'BatchCaseLimits', 'CaseLimitsWarning', 'restricted_assignment_schemes', 'enumerate_assignment_schemes', 'optimize_product_family_runs', 'bfgs_inverse_update_with_record', 'objective_change_within_tolerance', 'nonlinear_constraint_violation', 'verify_constrained_stationarity', 'box_history_svg', 'surrogate_residual_svg', 'surrogate_calibration_svg']

@final
class ConstraintResiduals:
    """Own physical inequality and equality residual vectors, without replacing signed infinity."""

    def __new__(cls, inequality: ArrayLike | None=None, equality: ArrayLike | None=None) -> ConstraintResiduals:
        """Copy residual families; absent families are empty and NaN is invalid."""
        ...

    @property
    def inequality(self) -> FloatArray:
        """Return copied inequality residuals, feasible when no greater than their tolerances."""
        ...

    @property
    def equality(self) -> FloatArray:
        """Return copied equality residuals, feasible when their absolute values meet tolerances."""
        ...

    @property
    def violation(self) -> float:
        """Return maximum positive inequality or absolute equality residual before tolerances."""
        ...

@final
class Classifier:
    """Own a native SVM or logistic fit with copied Boolean training labels and model-specific evidence."""

    def __new__(cls, kind: ClassifierKind='svm', *, options: ClassifierOptions | None=None) -> Classifier:
        """Construct an unfitted native family, rejecting unknown or mistyped controls."""
        ...

    def fit(self, samples: ArrayLike, labels: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Fit paired designs and actual Boolean labels with optional nonnegative observation weights."""
        ...

    def classify(self, samples: ArrayLike) -> ClassificationPrediction:
        """Return copied labels, positive-for-true finite scores, and optional model probabilities."""
        ...

    @property
    def diagnostics(self) -> ClassifierFitDiagnostics | None:
        """Return copied numerical fit evidence or None before successful fitting."""
        ...

    @property
    def support_vectors(self) -> FloatArray | None:
        """Return copied original-coordinate SVM support rows, or None before fit or for logistic models."""
        ...

    @property
    def center(self) -> FloatArray | None:
        """Return copied fitted sample centers, or None before fitting."""
        ...

    @property
    def scale(self) -> FloatArray | None:
        """Return copied fitted sample scales, or None before fitting."""
        ...

def optimize_population(method: PopulationMethod, objective: Objective | VectorizedObjective, bounds: DesignBox, *, initial: ArrayLike | None=None, seed: int=0, options: DifferentialEvolutionOptions | ParticleSwarmOptions | GeneticAlgorithmOptions | None=None, convergence_options: PopulationConvergenceOptions | None=None, velocity_sampling: PopulationVelocitySampler[VelocityOptionT] | None=None, velocity_sampling_options: dict[str, VelocityOptionT] | None=None, progress: PopulationProgress | None=None, vectorized: bool=False) -> PopulationResult:
    """Return native bounded population search, best finite observation, and optional variation evidence. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

@final
class XRaySampleData:
    """Owns nonempty observed designs and aligned direct measures with copied named columns."""

    def __new__(cls, design_samples: ArrayLike, performance_measures: ArrayLike, *, physical_measures: ArrayLike | None=None, variable_names: Sequence[str] | None=None, quantity_names: Sequence[str] | None=None) -> XRaySampleData:
        """Copies finite design rows and non-NaN measures; absent physical data has zero columns."""
        ...

    @property
    def number_rows(self) -> int:
        """Returns the positive stored row count without evaluating a model."""
        ...

    @property
    def design_samples(self) -> FloatArray:
        """Returns an independent finite design-matrix copy."""
        ...

    @property
    def performance_measures(self) -> FloatArray:
        """Returns copied direct performance measures, preserving signed infinity."""
        ...

    @property
    def physical_measures(self) -> FloatArray:
        """Returns copied direct physical measures; zero columns mean no physical requirements."""
        ...

    @property
    def variable_names(self) -> list[str]:
        """Returns copied unique design-column names, possibly empty before alignment."""
        ...

    @property
    def quantity_names(self) -> list[str]:
        """Returns copied unique performance-column names, possibly empty before alignment."""
        ...

    def aligned(self, variable_names: Sequence[str], quantity_names: Sequence[str]) -> XRaySampleData:
        """Copies columns into the requested name order; missing or repeated names fail."""
        ...

@final
class XRayDomain:
    """Own an immutable native projection-domain snapshot with checked declared resource limits."""

    def __new__(cls, design_space: DesignBox, solution_box: DesignBox, performance_quantities: list[str], *, physical_quantities: list[str] | None=None, desired_pairs: list[list[int]] | None=None, samples_per_pair: int=3000, batch_size: int=10000, requirement_space: Literal['Omega0', 'Omega1', 'Omega2', 'Omega3']='Omega2', evaluator_id: str='python-callback', evaluator_version: str='1') -> XRayDomain:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @staticmethod
    def from_json(configuration: str) -> XRayDomain:
        """Use checked native inputs and return copied evidence for from_json."""
        ...

    @staticmethod
    def from_stored_data(sample_data: XRaySampleData, *, design_space: DesignBox | None=None, solution_box: DesignBox | None=None, quantity_lower: Sequence[float] | None=None, quantity_upper: Sequence[float] | None=None, quantity_colors: Sequence[tuple[int, int, int]] | None=None, desired_pairs: Sequence[tuple[int, int]] | None=None) -> XRayDomain:
        """Create a stored-only domain from observations and defaults."""
    @staticmethod
    def from_samples(sample_data: XRaySampleData, configuration: str) -> XRayDomain:
        """Aligns observations to full native configuration JSON and selects stored-source mode."""
        ...

    @property
    def source_mode(self) -> Literal['model', 'stored']:
        """Returns the exclusive observation source used by this immutable domain."""
        ...

    def stored_evaluation(self) -> XRayEvaluation[None]:
        """Converts stored direct measures through declared limits without model calls."""
        ...

    def trim_stored_box(self, *, options: BoxSsoOptions | None=None, seed: int=0, measure: Callable[[DesignBox, float | None], float] | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None) -> XRayStoredBoxResult:
        """Trims existing rows with native box controls or the optimize_box strategy callables; unseen designs remain unqualified."""
        ...

    @property
    def configuration_json(self) -> str:
        """Use checked native inputs and return copied evidence for configuration_json."""
        ...

    @property
    def work_plan(self) -> XRayWorkPlan:
        """Use checked native inputs and return copied evidence for work_plan."""
        ...

@final
class XRayEvaluation(Generic[MetadataT]):
    """Own native deficit evidence and optional copied raw measure matrices."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluation[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, evaluation: DesignEvaluation, *, performance_measure: ArrayLike | None=None, physical_measure: ArrayLike | None=None, numeric_channels: dict[str, ArrayLike] | None=None, metadata: MetadataT | None=None) -> XRayEvaluation[MetadataT]:
        """Copy optional channels; projection computation checks the complete declared schema."""
        ...
    @property
    def evaluation(self) -> DesignEvaluation:
        """Returns an independent copy of the retained normalized deficit evaluation."""
        ...

    @property
    def performance_measure(self) -> FloatArray | None:
        """Returns copied direct performance measures, or None when unavailable."""
        ...

    @property
    def physical_measure(self) -> FloatArray | None:
        """Returns copied physical measures; available zero-column data stays an array."""
        ...


@overload
def compute_xray_projections(domain: XRayDomain, evaluator: XRayEvaluator[MetadataT], *, seed: int=0, maximum_seconds: float | None=None) -> XRayProjectionResult[MetadataT]:
    """Computes model projections synchronously with copied callbacks and a cooperative deadline."""
    ...

@overload
def compute_xray_projections(domain: XRayDomain, evaluator: None=None, *, seed: int=0, maximum_seconds: float | None=None) -> XRayProjectionResult[None]:
    """Projects stored rows without an evaluator; a model source still requires its callback."""
    ...

@final
class PointBounds:
    """A closed point domain with finite or outward-infinite endpoints and finite evaluated designs."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> PointBounds:
        """Own matching nonempty ordered endpoints; reject NaN and inward infinities."""
        ...

    @staticmethod
    def unbounded(dimension: int) -> PointBounds:
        """Return an unrestricted domain with a positive coordinate count."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return copied lower endpoints, possibly containing negative infinity."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return copied upper endpoints, possibly containing positive infinity."""
        ...

    @property
    def dimension(self) -> int:
        """Return the positive coordinate count."""
        ...

    @property
    def lengths(self) -> FloatArray:
        """Return nonnegative widths; unbounded or overflowing widths are positive infinity."""
        ...

    def contains(self, point: ArrayLike) -> bool:
        """Test one finite matching point against the inclusive domain."""
        ...

    def clip(self, point: ArrayLike) -> FloatArray:
        """Return a finite projected point; reject NaN or remaining infinite coordinates."""
        ...

    def maximum_step(self, point: ArrayLike, direction: ArrayLike) -> float:
        """Return a nonnegative feasible ray limit, possibly positive infinity."""
        ...

@final
class DesignBox:
    """A finite, closed box. Every array property returns a copy."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> DesignBox:
        """Copy one-dimensional, ordered bounds with matching nonzero length."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return the lower coordinate bounds."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return the upper coordinate bounds."""
        ...

    @property
    def dimension(self) -> int:
        """Return the nonzero number of coordinates."""
        ...

    @property
    def lengths(self) -> FloatArray:
        """Return upper minus lower for each coordinate."""
        ...

    @property
    def volume(self) -> float:
        """Return the product of lengths, which can overflow."""
        ...

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return inclusive membership for each row of a sample matrix."""
        ...

    def interpolate(self, unit_samples: ArrayLike) -> FloatArray:
        """Map finite unit rows in [0,1] to physical coordinates, keeping fixed values exact."""
        ...

    def unit_coordinates(self, samples: ArrayLike) -> FloatArray:
        """Map finite physical rows to unit coordinates; mismatched fixed coordinates give positive infinity."""
        ...

    def classify(self, samples: ArrayLike) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and the largest signed face violation per finite row."""
        ...

    def as_array(self) -> FloatArray:
        """Return a copied matrix with lower bounds in row zero and upper bounds in row one."""
        ...

    def grow(self, domain: DesignBox, rate: float) -> DesignBox:
        """Move faces by finite nonnegative rate times domain widths; clip them."""
        ...

@final
class DesignEvaluation:
    """Copied, row-aligned signed deficit matrices without NaN values."""

    def __new__(cls, performance_deficit: ArrayLike, physical_feasibility_deficit: ArrayLike | None=None, *, metadata: object | None=None) -> DesignEvaluation:
        """Copy deficit matrices and keep one optional shared metadata object. A missing physical group has zero columns."""
        ...

    @property
    def metadata(self) -> object | MultiFidelityEvaluationMetadata | CompensationDiagnostics | None:
        """Return the attached metadata object, the record of a multi-fidelity or compensation evaluator, or None."""
        ...

    @property
    def performance_deficit(self) -> FloatArray:
        """Return one performance deficit row per sample."""
        ...

    @property
    def physical_feasibility_deficit(self) -> FloatArray:
        """Return physical feasibility deficit rows, including empty groups."""
        ...

    @property
    def n_samples(self) -> int:
        """Return the number of sample rows."""
        ...

@final
class InterpolationCurve:
    """Own finite scalar support data and native linear or shape-preserving cubic interpolation."""

    def __new__(cls, locations: ArrayLike, values: ArrayLike, *, method: Literal['pchip', 'linear']='pchip', extrapolate: bool=True) -> InterpolationCurve:
        """Copy finite nonempty aligned values with strictly increasing support locations."""
        ...

    @property
    def locations(self) -> FloatArray:
        """Return copied strictly increasing support locations."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return copied finite support values."""
        ...

    def __call__(self, queries: ArrayLike) -> FloatArray:
        """Evaluate a finite query vector under the declared extrapolation policy."""
        ...

@final
class FunctionalVariable:
    """Own free function-node locations and prescribed fixed support values."""

    def __new__(cls, free_locations: ArrayLike, *, fixed_locations: ArrayLike | None=None, fixed_values: ArrayLike | None=None) -> FunctionalVariable:
        """Copy finite nodes; fixed support replaces coincident free nodes and rejects contradictions."""
        ...

    @property
    def free_locations(self) -> FloatArray:
        """Return remaining increasing free locations after fixed-node replacement."""
        ...

    @property
    def fixed_locations(self) -> FloatArray:
        """Return sorted unique fixed locations."""
        ...

    @property
    def fixed_values(self) -> FloatArray:
        """Return prescribed values aligned with fixed locations."""
        ...

def build_functional_samples(samples: ArrayLike, variables: Sequence[FunctionalVariable], *, method: Literal['pchip', 'linear']='pchip', extrapolate: bool=True) -> list[list[InterpolationCurve]]:
    """Build native curves per row from concatenated free values; fixed-only variables consume zero columns."""
    ...

@final
class Ellipsoid:
    """Own a finite center, positive semi-axes, and orthonormal local-to-global rotation columns."""

    def __new__(cls, center: ArrayLike, semi_axes: ArrayLike, rotation: ArrayLike | None=None) -> Ellipsoid:
        """Copy checked matching geometry; omitted rotation uses identity."""
        ...

    @property
    def center(self) -> FloatArray:
        """Return copied finite center coordinates."""
        ...

    @property
    def semi_axes(self) -> FloatArray:
        """Return copied positive semi-axis lengths."""
        ...

    @property
    def rotation(self) -> FloatArray:
        """Return copied orthonormal rotation columns."""
        ...

    @property
    def volume(self) -> float:
        """Return positive native volume or raise for an unrepresentable numerical result."""
        ...

    def classify(self, samples: ArrayLike, tolerance: float=0.0) -> tuple[BoolArray, FloatArray]:
        """Return membership and squared-radius-minus-one scores; nonnegative tolerance changes labels only."""
        ...

    def quadratic_form(self) -> FloatArray:
        """Return the positive-definite inverse-square geometry matrix when representable."""
        ...

def pairwise_distances(first: ArrayLike, second: ArrayLike, *, metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'minkowski', 'seuclidean', 'mahalanobis', 'cosine', 'correlation']='euclidean', power: float | None=None, variance: ArrayLike | None=None, inverse_covariance: ArrayLike | None=None, workers: int=1) -> FloatArray:
    """Compare finite point rows with a native metric and fixed supplied scale parameters."""
    ...

def sample_box(bounds: DesignBox, count: int, *, seed: int=0) -> FloatArray:
    """Return count uniform sample rows using an independent seeded stream."""
    ...

def score_deficits(deficits: ArrayLike, weights: ArrayLike | None=None, *, good_policy: Literal['geometric-mean', 'worst-case']='geometric-mean', bad_policy: Literal['euclidean-norm', 'worst-case']='euclidean-norm') -> tuple[BoolArray, FloatArray]:
    """Return feasibility labels and geometric-margin or violation-norm scores."""
    ...

@final
class MappingResponse:
    """Copy physical response matrices before signed requirement conversion."""

    def __new__(cls, performance_measure: ArrayLike, physical_feasibility_measure: ArrayLike | None=None) -> MappingResponse:
        """Copy response groups with equal row counts and no NaN values."""
        ...

    @property
    def performance_measure(self) -> FloatArray:
        """Return copied sample-major performance measures."""
        ...

    @property
    def physical_feasibility_measure(self) -> FloatArray:
        """Return copied sample-major physical feasibility measures."""
        ...

    @property
    def n_samples(self) -> int:
        """Return the shared number of response rows."""
        ...

@final
class MappedDesignEvaluator:
    """Compose native fixed-coordinate expansion and batch-independent response conversion."""

    def __new__(cls, mapping: BottomUpMapping, *, performance_policy: DeficitConversionOptions | None=None, physical_policy: DeficitConversionOptions | None=None, fixed_coordinates: Sequence[float | None] | None=None, retain_diagnostics: bool=False) -> MappedDesignEvaluator:
        """Store a physical response model, native conversion policies, and optional diagnostics."""
        ...

    def __call__(self, samples: ArrayLike) -> DesignEvaluation:
        """Return signed deficits for finite sample-major input rows."""
        ...

    def set_diagnostics(self, enabled: bool) -> None:
        """Start fresh native diagnostics, or clear them when disabled."""
        ...

    @property
    def diagnostics(self) -> MappingDiagnostics | None:
        """Return copied successful-call evidence, or None when disabled."""
        ...

def expand_fixed_variables(samples: ArrayLike, coordinates: Sequence[float | None]) -> FloatArray:
    """Insert finite prescribed coordinates; None consumes one reduced input column."""
    ...

def sample_latin_hypercube(bounds: DesignBox, count: int, *, seed: int=0) -> FloatArray:
    """Return independently permuted, jittered equal-stratum samples without maximin refinement."""
    ...

def sample_full_factorial(bounds: DesignBox, levels: int, *, condensed: bool=False) -> FloatArray:
    """Return all level combinations; first coordinate varies fastest."""
    ...

def sample_rejection(bounds: DesignBox, count: int, criterion: RegionCriterion, *, seed: int=0, max_iterations: int=1000, max_proposals: int | None=None, retain_history: bool=False) -> SamplingResult:
    """Return accepted rows and an explicit requested-count or proposal-budget completion signal."""
    ...

def pattern_search_defaults() -> PatternSearchOptions:
    """Return native derivative-free coordinate-polling defaults."""
    ...

def pattern_search(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: DesignBox, *, options: PatternSearchOptions | None=None, progress: PatternProgress | None=None, vectorized: bool=False) -> PatternSearchResult:
    """Minimize a bounded scalar with explicit geometric mesh-convergence evidence. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

@final
class RungeKuttaTableau:
    """Store a checked, explicit, consistent integration coefficient table."""

    def __new__(cls, coefficients: ArrayLike, weights: ArrayLike, nodes: ArrayLike) -> RungeKuttaTableau:
        """Copy a square strictly lower triangular matrix and matching finite vectors."""
        ...

    @property
    def stages(self) -> int:
        """Return the positive number of derivative stages per interval."""
        ...

    @property
    def coefficients(self) -> FloatArray:
        """Return copied stage coefficients."""
        ...

    @property
    def weights(self) -> FloatArray:
        """Return copied final weights."""
        ...

    @property
    def nodes(self) -> FloatArray:
        """Return copied stage time fractions."""
        ...

def finite_differences_coefficients(offsets: ArrayLike, order: int) -> FloatArray:
    """Return polynomial finite-difference weights at offset zero."""
    ...

def finite_differences_derivative(values: ArrayLike, step: float, *, order: int=1, stencil_width: int=3) -> FloatArray:
    """Differentiate a uniformly spaced finite signal with shifted endpoint stencils."""
    ...

def differentiate(samples: ArrayLike, model: BatchModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: DifferentiationOptions | None=None) -> DifferentiationResult:
    """Return native bounded Jacobians, optional Hessians, counts, and optional stencil evidence."""
    ...

def integrate_ode_runge_kutta(ode: Ode, times: ArrayLike, initial_state: ArrayLike, *, external_input: ArrayLike | None=None, options: IntegrationOptions | None=None) -> IntegrationResult:
    """Return a complete reached prefix from native fixed-grid coupled-state integration."""
    ...

class TrussDesignRejected(RuntimeError):
    """Indicate rejected geometry, rigidity, or equilibrium with no accepted mechanical response."""

@final
class TrussModel:
    """Store checked finite geometry, positive properties, finite loads, and numeric supports."""

    def __new__(cls, node_positions: ArrayLike, connectivity: ArrayLike, cross_section_areas: ArrayLike, young_moduli: ArrayLike, node_forces: ArrayLike, prescribed_displacements: ArrayLike) -> TrussModel:
        """Copy node-major inputs; finite supports prescribe coordinates and NaN leaves them free."""
        ...

    @property
    def node_positions(self) -> FloatArray:
        """Return copied node coordinates."""
        ...

    @property
    def connectivity(self) -> NDArray[np.uintp]:
        """Return copied zero-based integer endpoint pairs."""
        ...

    def with_properties_and_loads(self, cross_section_areas: ArrayLike, young_moduli: ArrayLike, node_forces: ArrayLike) -> TrussModel:
        """Reuse geometry and supports with new positive properties and finite loads."""
        ...

@final
class TrussGeometry:
    """Retain immutable prepared native geometry and support-rigidity evidence."""

def prepare_truss_geometry(model: TrussModel) -> TrussGeometry:
    """Prepare exactly matching geometry for reuse across property or load changes."""
    ...

def analyze_truss(model: TrussModel, geometry: TrussGeometry | None=None, *, keep_diagnostics: bool=False, condition_method: TrussConditionMethod='exact') -> TrussResult:
    """Return native sparse small-displacement equilibrium or a distinct typed failure."""
    ...

@final
class Prediction:
    """Own finite predicted means and optional aligned nonnegative standard deviations."""

    def __new__(cls, mean: ArrayLike, standard_deviation: ArrayLike | None=None, uncertainty_kind: Literal['latent', 'response'] | None=None) -> Prediction:
        """Copy checked prediction arrays; a named uncertainty convention requires deviations."""
        ...

    @property
    def mean(self) -> FloatArray:
        """Return copied sample-by-output predicted means."""
        ...

    @property
    def standard_deviation(self) -> FloatArray | None:
        """Return copied available standard deviations, or None when unavailable."""
        ...

    @property
    def uncertainty_kind(self) -> Literal['latent', 'response'] | None:
        """Return the available predictive uncertainty convention."""
        ...

    def select(self, indices: Sequence[int]) -> Prediction:
        """Return selected zero-based output columns, including repeated or zero columns."""
        ...

@final
class Surrogate:
    """Train, predict, and append observations through a selected native model family."""

    def __new__(cls, kind: SurrogateKind='linear', *, options: SurrogateOptions | None=None, covariance: GaussianCovariance | None=None, trend: GaussianTrend | None=None, response: NonlinearResponse | None=None, jacobian: NonlinearJacobian | None=None) -> Surrogate:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def kind(self) -> SurrogateKind:
        """Return the selected native family name."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Filter nonfinite paired rows and fit natively; unsupported weights raise an error."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Append valid observations and refit; failed replacement preserves prior state."""
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: Sequence[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Predict finite query rows with optional latent uncertainty and selected outputs; uncertainty=False returns means only."""
        ...

    def fit_generalized(self, samples: ArrayLike, measures: ArrayLike, weight_matrix: ArrayLike) -> None:
        """Fit correlated observation weights for the linear family only."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """Return copied accepted observations and filtering evidence, or None before fitting."""
        ...

    @property
    def coefficients(self) -> FloatArray | None:
        """Return fitted linear or polynomial coefficients when available."""
        ...

    @property
    def exponents(self) -> NDArray[np.uint32] | None:
        """Return fitted polynomial monomial powers when available."""
        ...

    @property
    def fitted_length_scales(self) -> FloatArray | None:
        """Return fitted Gaussian coordinate length scales when available."""
        ...

    @property
    def fitted_signal_standard_deviation(self) -> list[float | None] | None:
        """Return each fitted signal deviation; custom covariance entries are None."""
        ...

    @property
    def fitted_noise_standard_deviation(self) -> FloatArray | None:
        """Return fitted output noise deviations in original response units."""
        ...

    @property
    def fitted_noise_standard_deviation_lower_bound(self) -> FloatArray | None:
        """Return fitted output noise lower bounds in original response units."""
        ...

    @property
    def fitted_rational_quadratic_alpha(self) -> list[float | None] | None:
        """Return fitted shape values, with None entries for other kernel families."""
        ...

    @property
    def fitted_log_marginal_likelihood(self) -> FloatArray | None:
        """Return each fitted output's profiled log marginal likelihood."""
        ...

    @property
    def diagnostics(self) -> SurrogateFitDiagnostics | None:
        """Return native family-specific fit evidence, or None before successful fitting."""
        ...

    @property
    def selected_terms(self) -> list[list[list[int]]] | None:
        """Return each fitted output's retained main-effect and interaction coordinate indices."""
        ...

    @property
    def term_names(self) -> list[list[str]] | None:
        """Return each fitted output's display names in coefficient order."""
        ...

    @property
    def term_coefficients(self) -> list[FloatArray] | None:
        """Return each output's copied intercept and term coefficient vector."""
        ...

    @property
    def provenance(self) -> GaussianProvenance | None:
        """Use checked native inputs and return copied evidence for provenance."""
        ...

@final
class LinearProgram:
    """Own a finite linear objective with affine rows and outward-infinite variable bounds."""

    def __new__(cls, linear: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: LinearConstraintsOptions | None=None, constant: float=0.0) -> LinearProgram:
        """Copy and validate linear coefficients, bounds, and optional finite constraint rows."""
        ...

    @property
    def linear(self) -> FloatArray:
        """Return copied linear objective coefficients."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return copied lower bounds, including absent bounds marked by negative infinity."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return copied upper bounds, including absent bounds marked by positive infinity."""
        ...

    @property
    def constant(self) -> float:
        """Return the finite additive objective constant."""
        ...

    @property
    def constraints(self) -> LinearConstraintsEvidence:
        """Return owned copies of all four original affine coefficient arrays."""
        ...

@final
class QuadraticProgram:
    """Own x.T*Q*x + linear dot x + constant with numerically nonnegative curvature."""

    def __new__(cls, quadratic: ArrayLike, linear: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: LinearConstraintsOptions | None=None, constant: float=0.0) -> QuadraticProgram:
        """Copy and validate finite coefficients, outward-infinite bounds, and optional affine rows."""
        ...

    @property
    def quadratic(self) -> FloatArray:
        """Return copied quadratic coefficients; their symmetric part defines the scalar."""
        ...

    @property
    def linear(self) -> FloatArray:
        """Return copied linear objective coefficients."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return copied lower variable endpoints."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return copied upper variable endpoints."""
        ...

    @property
    def constant(self) -> float:
        """Return the finite additive objective constant."""
        ...

    @property
    def constraints(self) -> LinearConstraintsEvidence:
        """Return owned copies of all four original affine coefficient arrays."""
        ...

def solve_linear_program(program: LinearProgram, *, options: SimplexOptions | None=None) -> ProgramResult:
    """Return native simplex candidate, status, multipliers, and independent numerical certificates."""
    ...

def solve_quadratic_program(program: QuadraticProgram, initial_point: ArrayLike, *, options: ActiveSetOptions | None=None) -> ProgramResult:
    """Return native convex active-set candidate and original-model KKT evidence."""
    ...

def measure_to_deficit(measure: ArrayLike, *, lower_limit: ArrayLike | None=None, upper_limit: ArrayLike | None=None, normalization_factor: ArrayLike | None=None, weight: ArrayLike | None=None, weight_lower_limit: ArrayLike | None=None, weight_upper_limit: ArrayLike | None=None, normalize_with_measure: bool=False, reject_positive_infinity: bool=False) -> tuple[FloatArray, FloatArray]:
    """Return normalized signed deficits and their resolved per-response factors."""
    ...

def limited_memory_bfgs_defaults() -> LimitedMemoryBfgsOptions:
    """Return a new dictionary containing all native point-solver defaults."""
    ...

def box_sso_defaults() -> BoxSsoOptions:
    """Return a new dictionary containing all native box workflow defaults."""
    ...

def trim_box(samples: ArrayLike, viable: ArrayLike, orders: list[list[int]], candidate: DesignBox | None=None, *, options: TrimOptions | None=None) -> TrimResult:
    """Return greedy trimming geometry, completeness, and residual exclusion counts."""
    ...

@final
class CandidateRegion:
    """Describe checked native fields for CandidateRegion."""

    @staticmethod
    def box_region(domain: DesignBox, candidate: DesignBox | None=None, *, options: BoxRegionOptions | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for box_region."""
        ...

    @staticmethod
    def fit_box(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, options: BoxRegionOptions | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for fit_box."""
        ...

    @staticmethod
    def fit_hull(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, geometry_work: GeometryWorkPolicy | None=None, options: HullRegionOptions | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for fit_hull."""
        ...

    @staticmethod
    def planar(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None, variant_score: bool=False, options: PlanarRegionOptions | None=None, scoring: RegionScoringOptions | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for planar."""
        ...

    @staticmethod
    def corner_removal(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None, variant_score: bool=False, options: CornerRegionOptions | None=None, scoring: RegionScoringOptions | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for corner_removal."""
        ...

    @property
    def kind(self) -> Literal['bounding-box', 'convex-hull', 'planar', 'corner-removal', 'dynamic']:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def bounds(self) -> DesignBox:
        """Use checked native inputs and return copied evidence for bounds."""
        ...

    @property
    def sampling_box(self) -> DesignBox:
        """Use checked native inputs and return copied evidence for sampling_box."""
        ...

    @property
    def definition(self) -> RegionDefinition | None:
        """Use checked native inputs and return copied evidence for definition."""
        ...

    def classify(self, samples: ArrayLike, *, include_bounding_box: bool=True, distance_to_plane_tolerance: float | None=None) -> RegionClassification:
        """Use checked native inputs and return copied evidence for classify."""
        ...

    def contains(self, samples: ArrayLike) -> BooleanArray:
        """Use checked native inputs and return copied evidence for contains."""
        ...

    def expanded(self, rate: float, *, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for expanded."""
        ...

    def exact_measure(self, *, geometry_work: GeometryWorkPolicy | None=None) -> float | None:
        """Use checked native inputs and return copied evidence for exact_measure."""
        ...

    def geometry_change(self, other: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> RegionGeometryEvidence:
        """Use checked native inputs and return copied evidence for geometry_change."""
        ...

    def is_subset(self, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> bool:
        """Use checked native inputs and return copied evidence for is_subset."""
        ...

    def convex_hull_evidence(self, tolerance: float=1e-9, fixed_variables: ArrayLike | None=None, *, maximum_candidates: int | None=1000000) -> PlanarHullEvidence:
        """Return the vertices, facets, and measure of a planar region or slice, or an explicit status."""
        ...

    @property
    def membership_box(self) -> DesignBox | None:
        """Use checked native inputs and return copied evidence for membership_box."""
        ...
    @staticmethod
    def pending_hull(domain: DesignBox, *, candidate: DesignBox | None=None, options: HullRegionOptions | None=None) -> CandidateRegion:
        """Create an uninitialized hull or pending box seed without enumerating its corners."""
        ...

    def with_evidence(self, samples: ArrayLike) -> CandidateRegion:
        """Copy finite evidence through the region's initialization or fixed-envelope rule."""
        ...

    def evidence_classification_rows(self, samples: ArrayLike) -> int:
        """Return the exact native classification-row cost before attaching finite evidence."""
        ...

    def facet_deficits(self, samples: ArrayLike, *, tolerance: float | None=None) -> FloatArray:
        """Return fitted hull facet deficits for finite sample rows before aggregate ranking."""
        ...

    @property
    def plot_envelope(self) -> DesignBox:
        """Return the plotting envelope independently from certified membership bounds."""
        ...

    @property
    def needs_initial_evidence(self) -> bool:
        """Return whether native geometry still needs its first finite evidence rows."""
        ...

    def generated(self, samples: ArrayLike, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]] | Sequence[tuple[ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None) -> CandidateRegion:
        """Replace planar or corner cuts and finite evidence; infer an omitted envelope from in-domain rows."""
        ...

    def updated(self, samples: ArrayLike, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]] | Sequence[tuple[ArrayLike, ArrayLike]], *, trial: bool=False, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
        """Add planar or corner cuts and refresh evidence once; trial mode skips detailed redundancy proofs."""
        ...


@final
class ComponentLayout:
    """Describe checked native fields for ComponentLayout."""

    def __new__(cls, indices: Sequence[Sequence[int]], dimension: int, require_complete: bool=True) -> ComponentLayout:
        """Check disjoint nonempty components; require_complete=False accepts a partial layout."""
        ...

    @property
    def require_complete(self) -> bool:
        """Return whether the components must cover every coordinate exactly once."""
        ...

    @property
    def indices(self) -> list[list[int]]:
        """Use checked native inputs and return copied evidence for indices."""
        ...

    @property
    def dimension(self) -> int:
        """Use checked native inputs and return copied evidence for dimension."""
        ...

    @property
    def n_components(self) -> int:
        """Use checked native inputs and return copied evidence for n_components."""
        ...

    def project_box(self, bounds: DesignBox, component: int) -> DesignBox:
        """Use checked native inputs and return copied evidence for project_box."""
        ...

@final
class ResponseLimits:
    """Describe checked native fields for ResponseLimits."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> ResponseLimits:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for lower."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for upper."""
        ...

@final
class SelectedSurrogate:
    """Describe checked native fields for SelectedSurrogate."""

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Predict finite query rows with optional latent uncertainty and selected outputs; uncertainty=False returns means only."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for fit."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for update."""
        ...

@final
class FilterState:
    """Keep finite immutable continuation evidence for native first-order filters."""

    def __new__(cls, value: float, signal_value: float, time: float, time_constant: float, *, kind: Literal['low-pass', 'derivative']='low-pass') -> FilterState:
        """Copy finite values and a positive time constant for advancing sample chunks."""
        ...

    @property
    def value(self) -> float:
        """Return the last filtered observation or derivative estimate."""
        ...

    @property
    def signal_value(self) -> float:
        """Return the last unfiltered signal observation."""
        ...

    @property
    def time(self) -> float:
        """Return the last processed sample time."""
        ...

    @property
    def time_constant(self) -> float:
        """Return the positive effective time constant retained across chunks."""
        ...

    @property
    def kind(self) -> Literal['low-pass', 'derivative']:
        """Return the operation that owns this continuation state."""
        ...

@final
class OdeEvaluation:
    """Store a checked finite derivative vector and optional finite auxiliary outputs."""

    def __new__(cls, derivative: ArrayLike, output: ArrayLike | None=None) -> OdeEvaluation:
        """Copy finite vectors; the native integrator separately checks their widths."""
        ...

    @property
    def derivative(self) -> FloatArray:
        """Return an owned derivative vector."""
        ...

    @property
    def output(self) -> FloatArray | None:
        """Return copied auxiliary values or None when unavailable."""
        ...

def filter_first_order(signal: ArrayLike, times: ArrayLike, *, kind: Literal['low-pass', 'derivative']='low-pass', options: FilterOptions | None=None) -> FilterResult:
    """Filter finite advancing samples natively and return values plus continuation state."""
    ...

def low_pass_filter_first_order(signal: ArrayLike, times: ArrayLike, time_constant: float=0.01) -> FloatArray:
    """Smooth at least two finite observations at strictly increasing sample times."""
    ...

def derivative_with_low_pass_filter(signal: ArrayLike, times: ArrayLike, time_constant: float=0.01, *, startup_polynomial_degree: int=3) -> FloatArray:
    """Estimate filtered derivatives using native startup interpolation and trapezoidal updates."""
    ...

def spencer_smoothing(signal: ArrayLike) -> FloatArray:
    """Smooth at least nine finite samples while preserving the first and last three."""
    ...

def integrate_ode_runge_kutta_with_outputs(ode: OdeWithOutputs, times: ArrayLike, initial_state: ArrayLike, *, external_input: ArrayLike | None=None, options: IntegrationOptions | None=None, output_policy: Literal['auto', 'required', 'disabled']='auto') -> IntegrationResult:
    """Integrate a finite native OdeEvaluation model with separately counted auxiliary calls."""
    ...

@final
class NativeEvaluator:
    """Describe checked native fields for NativeEvaluator."""

    @staticmethod
    def leaf(callback: Callable[[FloatArray], DesignEvaluation]) -> NativeEvaluator:
        """Use checked native inputs and return copied evidence for leaf."""
        ...

    @staticmethod
    def multi_fidelity(low: NativeEvaluator, high: NativeEvaluator, decision: Callable[[FloatArray, DesignEvaluation], ArrayLike], *, physical_policy: Literal['verify-all', 'trust-low-fidelity']='trust-low-fidelity', retain_evaluations: bool=False) -> NativeEvaluator:
        """Use checked native inputs and return copied evidence for multi_fidelity."""
        ...

    @staticmethod
    def compensation(base: NativeEvaluator, a_mask: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, options: CompensationOptions | None=None, precomputed_designs: ArrayLike | None=None, distance: Callable[[FloatArray, FloatArray], float] | None=None, distance_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, scorers: ScorerCallbacks | None=None, start_batch_row_metadata: StartBatchRowMetadata | None=None) -> NativeEvaluator:
        """Use checked native inputs and return copied evidence for compensation."""
        ...

    def evaluate(self, samples: ArrayLike) -> DesignEvaluation:
        """Return checked deficits of finite rows."""
        ...

    def __call__(self, samples: ArrayLike) -> DesignEvaluation:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

    @property
    def diagnostics(self) -> MultiFidelityDiagnostics | CompensationDiagnostics | FastForwardDiagnostics | None:
        """Use checked native inputs and return copied evidence for diagnostics."""
        ...

    @staticmethod
    def prediction(performance: Callable[[FloatArray], ArrayLike] | None=None, physical: Callable[[FloatArray], ArrayLike] | None=None, *, performance_default: ArrayLike | None=None, physical_default: ArrayLike | None=None, performance_conversion: DeficitConversionOptions | None=None, physical_conversion: DeficitConversionOptions | None=None, performance_range: PredictionRange | DesignBox | Literal['unrestricted', 'reject-all'] | None=None, physical_range: PredictionRange | DesignBox | Literal['unrestricted', 'reject-all'] | None=None, retain_diagnostics: bool=False) -> NativeEvaluator:
        """Use checked native inputs and return copied evidence for prediction."""
        ...

@final
class StencilDifferentiationPlan:
    """Describe checked native fields for StencilDifferentiationPlan."""

    def __new__(cls, samples: ArrayLike, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None) -> StencilDifferentiationPlan:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def evaluation_points(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for evaluation_points."""
        ...

    @property
    def step_sizes(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for step_sizes."""
        ...

    @property
    def relative_points(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for relative_points."""
        ...

    @property
    def reciprocal_condition(self) -> float:
        """Use checked native inputs and return copied evidence for reciprocal_condition."""
        ...

    @property
    def ill_conditioned(self) -> bool:
        """Use checked native inputs and return copied evidence for ill_conditioned."""
        ...

    @property
    def replaces_base_row(self) -> bool:
        """Return whether the known base value replaced planned row 0."""
        ...

    def from_function_values(self, values: ArrayLike) -> StencilDerivativeResult:
        """Use checked native inputs and return copied evidence for from_function_values."""
        ...

    def from_group_values(self, group: int, values: ArrayLike) -> StencilDerivativeResult:
        """Reconstruct one output group from stored rows, inserting its known base row when the plan replaced it."""
        ...

    def evaluate(self, model: StencilModel, *, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
        """Use checked native inputs and return copied evidence for evaluate."""
        ...
    @property
    def sample_layouts(self) -> list[StencilSampleLayout]:
        """Return each sample's actual block, optional base row, and applied coordinate stencils."""
        ...


@final
class AssignmentScheme:
    """Describe checked native fields for AssignmentScheme."""

    def __new__(cls, groups: Sequence[int]) -> AssignmentScheme:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @staticmethod
    def canonicalize(labels: Sequence[int]) -> AssignmentScheme:
        """Use checked native inputs and return copied evidence for canonicalize."""
        ...

    @property
    def groups(self) -> list[int]:
        """Use checked native inputs and return copied evidence for groups."""
        ...

    @property
    def number_of_groups(self) -> int:
        """Use checked native inputs and return copied evidence for number_of_groups."""
        ...

    @property
    def memberships(self) -> list[list[int]]:
        """Use checked native inputs and return copied evidence for memberships."""
        ...

@final
class AssignmentIterator:
    """Describe checked native fields for AssignmentIterator."""

    def __iter__(self) -> AssignmentIterator:
        """Use checked native inputs and return copied evidence for __iter__."""
        ...

    def __next__(self) -> AssignmentScheme:
        """Use checked native inputs and return copied evidence for __next__."""
        ...

@final
class FunctionEvaluation:
    """Describe checked native fields for FunctionEvaluation."""

    def __new__(cls, values: list[ArrayLike], *, metadata: dict[str, str] | None=None) -> FunctionEvaluation:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @staticmethod
    def single(values: ArrayLike) -> FunctionEvaluation:
        """Use checked native inputs and return copied evidence for single."""
        ...

    @property
    def values(self) -> list[FloatArray]:
        """Use checked native inputs and return copied evidence for values."""
        ...

    @property
    def metadata(self) -> dict[str, str]:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

@final
class AffineCoefficients:
    """Describe checked native fields for AffineCoefficients."""

    def __new__(cls, linear: ArrayLike, constant: ArrayLike) -> AffineCoefficients:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def linear(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for linear."""
        ...

    @property
    def constant(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for constant."""
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        """Use checked native inputs and return copied evidence for evaluate."""
        ...

@final
class QuadraticCoefficients:
    """Describe checked native fields for QuadraticCoefficients."""

    def __new__(cls, quadratic: ArrayLike, linear: ArrayLike, constant: ArrayLike) -> QuadraticCoefficients:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def quadratic(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for quadratic."""
        ...

    @property
    def linear(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for linear."""
        ...

    @property
    def constant(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for constant."""
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        """Use checked native inputs and return copied evidence for evaluate."""
        ...

@final
class CallbackSurrogate:
    """Describe checked native fields for CallbackSurrogate."""

    def __new__(cls, factory: Callable[[], CallbackModelT], *, n_predictors: int | None=None, generalized_fit: GeneralizedSurrogateFit[CallbackModelT] | None=None) -> CallbackSurrogate:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for fit."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for update."""
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Predict finite query rows with optional latent uncertainty and selected outputs; uncertainty=False returns means only."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """Use checked native inputs and return copied evidence for training_data."""
        ...

    @property
    def n_predictors(self) -> int | None:
        """Use checked native inputs and return copied evidence for n_predictors."""
        ...

@final
class PredictionRange:
    """Describe checked native fields for PredictionRange."""

    @staticmethod
    def from_bounds(lower: ArrayLike, upper: ArrayLike) -> PredictionRange:
        """Retain explicit prediction endpoints, including outward infinities and reversed trusted bounds."""
        ...

    @property
    def lower(self) -> FloatArray | None:
        """Return copied explicit or training lower endpoints when available."""
        ...

    @property
    def upper(self) -> FloatArray | None:
        """Return copied explicit or training upper endpoints when available."""
        ...

    @property
    def kind(self) -> Literal['unrestricted', 'training-box', 'trusted-box', 'training-data', 'reject-all']:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def bounds(self) -> DesignBox | None:
        """Use checked native inputs and return copied evidence for bounds."""
        ...

    @property
    def design_dimension(self) -> int | None:
        """Use checked native inputs and return copied evidence for design_dimension."""
        ...

    @property
    def response_width(self) -> int | None:
        """Use checked native inputs and return copied evidence for response_width."""
        ...

@final
class TrussApplicationDefinition:
    """Describe checked native fields for TrussApplicationDefinition."""

    def __new__(cls, node_positions: ArrayLike, prescribed_displacements: ArrayLike, node_forces: ArrayLike, connectivity: ArrayLike) -> TrussApplicationDefinition:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def node_positions(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for node_positions."""
        ...

    @property
    def prescribed_displacements(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for prescribed_displacements."""
        ...

    @property
    def node_forces(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for node_forces."""
        ...

    @property
    def connectivity(self) -> NDArray[np.uintp]:
        """Use checked native inputs and return copied evidence for connectivity."""
        ...

@final
class PreparedDistanceMetric:
    """Own fixed metric parameters for finite point rows with a checked coordinate count."""

    def __new__(cls, dimension: int, *, options: DistanceOptions | None=None) -> PreparedDistanceMetric:
        """Copy supplied parameters; statistical matrices must be positive definite and well-conditioned."""
        ...

    @staticmethod
    def from_population(samples: ArrayLike, *, metric: Literal['mahalanobis', 'seuclidean']='mahalanobis') -> PreparedDistanceMetric:
        """Prepare finite sample-major rows once. Empty coordinate spaces return zero distances."""
        ...

    @property
    def dimension(self) -> int:
        """Use checked native inputs and return copied evidence for dimension."""
        ...

    @property
    def metric(self) -> EffectiveDistanceMetric:
        """Use checked native inputs and return copied evidence for metric."""
        ...

    def pairwise(self, first: ArrayLike, second: ArrayLike, *, workers: int=1) -> FloatArray:
        """Use checked native inputs and return copied evidence for pairwise."""
        ...

    def distance(self, first: ArrayLike, second: ArrayLike) -> float:
        """Use checked native inputs and return copied evidence for distance."""
        ...

@final
class MmaSubproblem:
    """Describe checked native fields for MmaSubproblem."""

    def __new__(cls, initial_point: ArrayLike, positive_coefficients: ArrayLike, negative_coefficients: ArrayLike, constants: ArrayLike, lower_asymptote: ArrayLike, upper_asymptote: ArrayLike, bounds: DesignBox, *, equality_initial_values: ArrayLike | None=None, equality_gradients: ArrayLike | None=None) -> MmaSubproblem:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def initial_point(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for initial_point."""
        ...

    @property
    def positive_coefficients(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for positive_coefficients."""
        ...

    @property
    def negative_coefficients(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for negative_coefficients."""
        ...

    @property
    def constants(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for constants."""
        ...

    @property
    def lower_asymptote(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for lower_asymptote."""
        ...

    @property
    def upper_asymptote(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for upper_asymptote."""
        ...

    @property
    def bounds(self) -> DesignBox:
        """Use checked native inputs and return copied evidence for bounds."""
        ...

    @property
    def equality_initial_values(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for equality_initial_values."""
        ...

    @property
    def equality_gradients(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for equality_gradients."""
        ...


@final
class RunArchive:
    """Describe checked native fields for RunArchive."""

    def __new__(cls, arrays: dict[str, ArrayLike], *, metadata: dict[str, MetadataScalar] | None=None) -> RunArchive:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def arrays(self) -> dict[str, FloatArray]:
        """Use checked native inputs and return copied evidence for arrays."""
        ...

    @property
    def metadata(self) -> dict[str, MetadataScalar]:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

    def encode(self, *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> bytes:
        """Use checked native inputs and return copied evidence for encode."""
        ...

    def write(self, path: str | PathLike[str], *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> None:
        """Use checked native inputs and return copied evidence for write."""
        ...

    @staticmethod
    def decode(data: bytes, *, limits: ArchiveLimits | None=None) -> RunArchive:
        """Use checked native inputs and return copied evidence for decode."""
        ...

    @staticmethod
    def read(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive:
        """Use checked native inputs and return copied evidence for read."""
        ...

@final
class WorkbookCell:
    """Describe checked native fields for WorkbookCell."""

    def __new__(cls, kind: WorkbookCellKind, value: MetadataScalar=None) -> WorkbookCell:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def kind(self) -> WorkbookCellKind:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def value(self) -> MetadataScalar:
        """Use checked native inputs and return copied evidence for value."""
        ...

@final
class Workbook:
    """Describe checked native fields for Workbook."""

    def __new__(cls, sheets: dict[str, Sequence[Sequence[WorkbookCell]]]) -> Workbook:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def sheets(self) -> dict[str, list[list[WorkbookCell]]]:
        """Use checked native inputs and return copied evidence for sheets."""
        ...

    @staticmethod
    def read(path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> Workbook:
        """Read a bounded XLSX or ODS file (`.ods` suffix) with saved formula results and no formula evaluation."""
        ...

    def write(self, path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> None:
        """Use checked native inputs and return copied evidence for write."""
        ...

    def model_data(self, quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData:
        """Use checked native inputs and return copied evidence for model_data."""
        ...

@final
class SpreadsheetValue:
    """Describe checked native fields for SpreadsheetValue."""

    def __new__(cls, kind: SpreadsheetKind, value: float | bool | str | ArrayLike | Sequence[Sequence[SpreadsheetValue]]) -> SpreadsheetValue:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def kind(self) -> SpreadsheetKind:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def value(self) -> float | bool | str | FloatArray | list[list[SpreadsheetValue]]:
        """Use checked native inputs and return copied evidence for value."""
        ...

@final
class SvgPlot:
    """Describe checked native fields for SvgPlot."""

    @property
    def svg(self) -> str:
        """Use checked native inputs and return copied evidence for svg."""
        ...

    @property
    def plotted(self) -> int:
        """Return the number of finite items drawn, counting every surface triangle, written or culled."""
        ...

    @property
    def skipped(self) -> int:
        """Use checked native inputs and return copied evidence for skipped."""
        ...

    @property
    def hidden_back_faces(self) -> int:
        """Return the culled back faces of closed translucent surfaces, which `plotted` counts but the SVG omits."""
        ...

    def write(self, path: str | PathLike[str]) -> None:
        """Use checked native inputs and return copied evidence for write."""
        ...

@final
class ContourData:
    """Describe checked native fields for ContourData."""

    @property
    def segments(self) -> list[ContourSegment]:
        """Use checked native inputs and return copied evidence for segments."""
        ...

    @property
    def skipped_cells(self) -> int:
        """Use checked native inputs and return copied evidence for skipped_cells."""
        ...

    def svg(self, *, options: PlotOptions | None=None) -> SvgPlot:
        """Use checked native inputs and return copied evidence for svg."""
        ...

@final
class IsosurfaceData:
    """Describe checked native fields for IsosurfaceData."""

    @property
    def triangles(self) -> list[LevelTriangle]:
        """Use checked native inputs and return copied evidence for triangles."""
        ...

    @property
    def skipped_cells(self) -> int:
        """Use checked native inputs and return copied evidence for skipped_cells."""
        ...

@final
class Scene3d:
    """Describe checked native fields for Scene3d."""

    def __new__(cls, *, points: Sequence[Point3d] | None=None, lines: Sequence[Line3d] | None=None, triangles: Sequence[Triangle3d] | None=None, labels: Sequence[Label3d] | None=None, legend: Sequence[SceneLegendEntry] | None=None, axis_limits: Sequence[Sequence[float]] | None=None, title: str='') -> Scene3d:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def definition(self) -> SceneDefinition:
        """Use checked native inputs and return copied evidence for definition."""
        ...

    def svg(self, *, camera: Camera3d | None=None, options: PlotOptions | None=None) -> SvgPlot:
        """Use checked native inputs and return copied evidence for svg."""
        ...

@final
class GridResponse(Generic[MetadataT]):
    """Finite primary and optional secondary scalar groups with opaque typed metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[GridResponse[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, primary: ArrayLike, secondary: ArrayLike | None=None, metadata: MetadataT | None=None) -> GridResponse[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def primary(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for primary."""
        ...

    @property
    def secondary(self) -> FloatArray | None:
        """Use checked native inputs and return copied evidence for secondary."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

@final
class FunctionalCurve:
    """Owned custom mutable curve returned by a native functional mapping."""

    def __call__(self, queries: ArrayLike) -> FloatArray:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

@final
class FixedVariableMapping:
    """Native fixed-coordinate insertion and full-design data reduction."""

    def __new__(cls, coordinates: Sequence[float | None], *, mapping: Callable[[FloatArray], MappingResponse] | None=None) -> FixedVariableMapping:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @classmethod
    def from_mask(cls, is_fixed: ArrayLike, fixed_values: ArrayLike, *, mapping: Callable[[FloatArray], MappingResponse] | None=None) -> FixedVariableMapping:
        """Use checked native inputs and return copied evidence for from_mask."""
        ...

    @property
    def free_dimension(self) -> int:
        """Use checked native inputs and return copied evidence for free_dimension."""
        ...

    @property
    def free_indices(self) -> list[int]:
        """Use checked native inputs and return copied evidence for free_indices."""
        ...

    def expand(self, samples: ArrayLike) -> FloatArray:
        """Use checked native inputs and return copied evidence for expand."""
        ...

    def reduce_bounds(self, lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Use checked native inputs and return copied evidence for reduce_bounds."""
        ...

    def transform_design_data(self, *, lower_bound: ArrayLike | None=None, upper_bound: ArrayLike | None=None, initial_design: ArrayLike | None=None, component_indices: Sequence[Sequence[int]] | None=None) -> FixedVariableDesignData:
        """Use checked native inputs and return copied evidence for transform_design_data."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

@final
class ContinuousVariableMapping:
    """Native nodal reconstruction with optional system mapping and custom interpolation factory."""

    def __new__(cls, variables: Sequence[FunctionalVariable], *, mapping: FunctionalModel | None=None, method: Literal['pchip', 'linear'] | None=None, extrapolate: bool | None=None, interpolator_factory: InterpolatorFactory | None=None) -> ContinuousVariableMapping:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @classmethod
    def from_design_spaces(cls, base_variable_bounds: ArrayLike, functional_bounds: ArrayLike, initial_design: ArrayLike, *, mapping: FunctionalModel | None=None, options: ContinuousMappingOptions | None=None, interpolator_factory: InterpolatorFactory | None=None) -> ContinuousMappingSetup:
        """Use checked native inputs and return copied evidence for from_design_spaces."""
        ...

    @property
    def n_discrete_values(self) -> int:
        """Use checked native inputs and return copied evidence for n_discrete_values."""
        ...

    def set_method(self, method: Literal['pchip', 'linear']) -> None:
        """Use checked native inputs and return copied evidence for set_method."""
        ...

    def set_extrapolate(self, enabled: bool) -> None:
        """Use checked native inputs and return copied evidence for set_extrapolate."""
        ...

    def build_functions(self, samples: ArrayLike) -> list[list[FunctionalCurveHandle]]:
        """Use checked native inputs and return copied evidence for build_functions."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

@final
class MappingResult(Generic[MetadataT]):
    """Checked optional physical measure groups and opaque typed metadata for a declared sample count."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[MappingResult[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, n_samples: int, performance: ArrayLike | None=None, physical_feasibility: ArrayLike | None=None, metadata: MetadataT | None=None) -> MappingResult[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def n_samples(self) -> int:
        """Use checked native inputs and return copied evidence for n_samples."""
        ...

    @property
    def performance(self) -> FloatArray | None:
        """Use checked native inputs and return copied evidence for performance."""
        ...

    @property
    def physical_feasibility(self) -> FloatArray | None:
        """Use checked native inputs and return copied evidence for physical_feasibility."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

    def to_response(self) -> MappingResponse:
        """Use checked native inputs and return copied evidence for to_response."""
        ...

@final
class MeasureOutput(Generic[MetadataT]):
    """Copied feasibility callback values and opaque metadata; native consumption validates numerical rows."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[MeasureOutput[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, values: ArrayLike, metadata: MetadataT | None=None) -> MeasureOutput[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def values(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for values."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

@final
class MappingPrediction(Generic[OutputT]):
    """Copied explicit mean values and opaque model output; native consumption requires finite aligned rows."""

    @classmethod
    def __class_getitem__(cls, _output_type: type[OutputT]) -> type[MappingPrediction[OutputT]]:
        """Return this runtime class with its static model-output type preserved."""
        ...

    def __new__(cls, values: ArrayLike, output: OutputT) -> MappingPrediction[OutputT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def values(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for values."""
        ...

    @property
    def output(self) -> OutputT:
        """Use checked native inputs and return copied evidence for output."""
        ...

@final
class CallableMapping(Generic[SystemT, FeasibilityT]):
    """Native callable source precedence, repeated default feasibility, and original typed metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_types: tuple[type[SystemT], type[FeasibilityT]]) -> type[CallableMapping[SystemT, FeasibilityT]]:
        """Return this runtime class with both static metadata types preserved."""
        ...

    def __new__(cls, system_function: Callable[[FloatArray], MappingResult[SystemT]], *, feasibility_function: Callable[[FloatArray], MeasureOutput[FeasibilityT]] | None=None, default_feasibility: ArrayLike | None=None) -> CallableMapping[SystemT, FeasibilityT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def response(self, samples: ArrayLike) -> MappingResult[SystemT | CallableMappingMetadata[SystemT, FeasibilityT]]:
        """Use checked native inputs and return copied evidence for response."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

    @property
    def last_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None:
        """Use checked native inputs and return copied evidence for last_output."""
        ...

    def take_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None:
        """Use checked native inputs and return copied evidence for take_output."""
        ...

@final
class SurrogateMapping(Generic[PerformanceT, FeasibilityT]):
    """Native finite mean/default channels with explicit typed model-output evidence."""

    @classmethod
    def __class_getitem__(cls, _output_types: tuple[type[PerformanceT], type[FeasibilityT]]) -> type[SurrogateMapping[PerformanceT, FeasibilityT]]:
        """Return this runtime class with both static model-output types preserved."""
        ...

    def __new__(cls, *, performance_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[PerformanceT]] | None=None, feasibility_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[FeasibilityT]] | None=None, default_performance: ArrayLike | None=None, default_feasibility: ArrayLike | None=None, performance_trusted_range: ArrayLike | None=None, feasibility_trusted_range: ArrayLike | None=None, mean_only: bool=False, performance_measure_index: Sequence[int] | None=None, feasibility_measure_index: Sequence[int] | None=None) -> SurrogateMapping[PerformanceT, FeasibilityT]:
        """Compose the channels; a trusted range or measure index without its model raises ValueError here."""
        ...

    def response(self, samples: ArrayLike) -> MappingResult[SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction]]:
        """Use checked native inputs and return copied evidence for response."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Use checked native inputs and return copied evidence for __call__."""
        ...

    @property
    def last_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None:
        """Use checked native inputs and return copied evidence for last_output."""
        ...

    def take_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None:
        """Use checked native inputs and return copied evidence for take_output."""
        ...

@final
class RegionMetadata:
    """Describe checked native fields for RegionMetadata."""

    @staticmethod
    def from_json(metadata: str) -> RegionMetadata:
        """Use checked native inputs and return copied evidence for from_json."""
        ...

    def to_json(self) -> str:
        """Use checked native inputs and return copied evidence for to_json."""
        ...

    @property
    def snapshot(self) -> DynamicRegionSnapshot:
        """Use checked native inputs and return copied evidence for snapshot."""
        ...

    @property
    def data(self) -> RegionMetadataData:
        """Use checked native inputs and return copied evidence for data."""
        ...

@final
class RegionRegistry:
    """Describe checked native fields for RegionRegistry."""

    def __new__(cls) -> RegionRegistry:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def register(self, key: str, version: int, restore: Callable[[DynamicRegionSnapshot], DynamicRegionProvider], *, snapshot: RegionSnapshotCallback | None=None, immutable: bool=False) -> None:
        """Use checked native inputs and return copied evidence for register."""
        ...

    def restore(self, metadata: RegionMetadata) -> CandidateRegion:
        """Use checked native inputs and return copied evidence for restore."""
        ...

@final
class DynamicRegionCut:
    """Describe checked native fields for DynamicRegionCut."""

    @property
    def metadata(self) -> RegionJson:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

    @property
    def source_snapshot(self) -> int:
        """Use checked native inputs and return copied evidence for source_snapshot."""
        ...

    @property
    def descriptor(self) -> RegionDescriptor:
        """Use checked native inputs and return copied evidence for descriptor."""
        ...

@final
class ValidationPlan:
    """Immutable native held-out coverage and literal non-complement training sets."""

    def __new__(cls, observation_count: int, folds: Sequence[ValidationSplit]) -> ValidationPlan:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def observation_count(self) -> int:
        """Use checked native inputs and return copied evidence for observation_count."""
        ...

    @property
    def folds(self) -> list[ValidationSplit]:
        """Use checked native inputs and return copied evidence for folds."""
        ...

@final
class LearningEvaluation(Generic[MetadataT]):
    """Owned optional physical channels and opaque metadata; signed infinity is accepted, NaN is rejected."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[LearningEvaluation[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, performance: ArrayLike | None=None, physical_feasibility: ArrayLike | None=None, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @staticmethod
    def from_response(response: MappingResponse, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        """Use checked native inputs and return copied evidence for from_response."""
        ...

    @property
    def performance(self) -> FloatArray | None:
        """Use checked native inputs and return copied evidence for performance."""
        ...

    @property
    def physical_feasibility(self) -> FloatArray | None:
        """Use checked native inputs and return copied evidence for physical_feasibility."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Use checked native inputs and return copied evidence for metadata."""
        ...

@final
class WorkflowClassifier:
    """Native classifier plus exact retained labels; decision predictions have no standard deviation."""

    def __new__(cls, classifier: Classifier) -> WorkflowClassifier:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @staticmethod
    def from_fitted(classifier: Classifier, samples: ArrayLike, labels: ArrayLike, predicate: ClassificationPredicate) -> WorkflowClassifier:
        """Use checked native inputs and return copied evidence for from_fitted."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for fit."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Use checked native inputs and return copied evidence for update."""
        ...

    def predict(self, samples: ArrayLike) -> Prediction:
        """Use checked native inputs and return copied evidence for predict."""
        ...

    def classify(self, samples: ArrayLike) -> ClassificationPrediction:
        """Use checked native inputs and return copied evidence for classify."""
        ...

    @property
    def classifier(self) -> Classifier:
        """Use checked native inputs and return copied evidence for classifier."""
        ...

    @property
    def labels(self) -> BoolArray | None:
        """Use checked native inputs and return copied evidence for labels."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """Use checked native inputs and return copied evidence for training_data."""
        ...

    @property
    def predicate(self) -> ClassificationPredicate | None:
        """Return the retained response-limit rule, or None before a workflow supplies it."""
        ...

@final
class XRayInputSnapshot:
    """Describe checked native fields for XRayInputSnapshot."""

    def __new__(cls, version: str, inputs: Mapping[str, XRayJsonValue], *, complete: bool) -> XRayInputSnapshot:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def version(self) -> str:
        """Use checked native inputs and return copied evidence for version."""
        ...

    @property
    def inputs(self) -> dict[str, XRayJsonValue]:
        """Use checked native inputs and return copied evidence for inputs."""
        ...

    @property
    def complete(self) -> bool:
        """Use checked native inputs and return copied evidence for complete."""
        ...

@final
class XRaySamplingOutcome:
    """Describe checked native fields for XRaySamplingOutcome."""

    def __new__(cls, samples: ArrayLike, *, prediction_work: XRayPredictionWork | None=None) -> XRaySamplingOutcome:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def samples(self) -> FloatArray:
        """Use checked native inputs and return copied evidence for samples."""
        ...

    @property
    def prediction_work(self) -> XRayPredictionWork | None:
        """Use checked native inputs and return copied evidence for prediction_work."""
        ...

@final
class XRayJobControl:
    """Describe checked native fields for XRayJobControl."""

    def __new__(cls, maximum_seconds: float) -> XRayJobControl:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def cancel(self) -> None:
        """Use checked native inputs and return copied evidence for cancel."""
        ...

    def check(self) -> None:
        """Use checked native inputs and return copied evidence for check."""
        ...

    @property
    def progress(self) -> XRayProgress:
        """Use checked native inputs and return copied evidence for progress."""
        ...

    @property
    def cancellation_requested(self) -> bool:
        """Use checked native inputs and return copied evidence for cancellation_requested."""
        ...

    @property
    def maximum_seconds(self) -> float:
        """Use checked native inputs and return copied evidence for maximum_seconds."""
        ...

@final
class CheckedXRayResult(Generic[MetadataT]):
    """Describe checked native fields for CheckedXRayResult[MetadataT]."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[CheckedXRayResult[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    @property
    def kind(self) -> XRayResultKind:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def evidence(self) -> XRayResultEvidence[MetadataT]:
        """Use checked native inputs and return copied evidence for evidence."""
        ...

    @property
    def candidate_box(self) -> DesignBox | None:
        """Use checked native inputs and return copied evidence for candidate_box."""
        ...

@final
class XRaySession(Generic[MetadataT]):
    """Describe checked native fields for XRaySession[MetadataT]."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRaySession[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls, domain: XRayDomain, evaluator: XRayEvaluator[MetadataT] | None=None, *, sampler: XRaySampler | None=None, protocol_version: str='python-configuration-v1') -> XRaySession[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def bind_evaluator(self, evaluator: XRayEvaluator[MetadataT]) -> None:
        """Use checked native inputs and return copied evidence for bind_evaluator."""
        ...

    def bind_sampler(self, sampler: XRaySampler | None=None) -> None:
        """Use checked native inputs and return copied evidence for bind_sampler."""
        ...

    @property
    def domain(self) -> XRayDomain:
        """Use checked native inputs and return copied evidence for domain."""
        ...

    def replace_configuration_json(self, configuration: str) -> None:
        """Use checked native inputs and return copied evidence for replace_configuration_json."""
        ...

    def set_solution_box(self, bounds: DesignBox) -> None:
        """Use checked native inputs and return copied evidence for set_solution_box."""
        ...

    def set_sampling(self, id: str, *, version: str='1', options: Mapping[str, XRayJsonValue] | None=None) -> None:
        """Use checked native inputs and return copied evidence for set_sampling."""
        ...

    def set_optimization_options(self, options: BoxSsoOptions) -> None:
        """Use checked native inputs and return copied evidence for set_optimization_options."""
        ...

    @property
    def optimization_work_plan(self) -> XRayOptimizationWorkPlan:
        """Use checked native inputs and return copied evidence for optimization_work_plan."""
        ...

    def compute_projections(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Use checked native inputs and return copied evidence for compute_projections."""
        ...

    def trim_stored_box(self, *, options: BoxSsoOptions | None=None, seed: int=0, measure: Callable[[DesignBox, float | None], float] | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None) -> XRayStoredBoxResult:
        """Trims stored observations, optionally with the optimize_box strategy callables, without changing the session or evaluating a model."""
        ...

    def compute_optimization(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Use checked native inputs and return copied evidence for compute_optimization."""
        ...

    def relabel_projections(self, *, scope: Literal['labels', 'labels-and-limits']='labels', seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Relabel the retained model projections for the current inputs without a sampler or model call.

        ``labels`` admits activation, requirement-space, marker-criterion, and optimization-option edits.
        ``labels-and-limits`` also admits limit edits and converts deficits again from the retained raw
        measures. Use it only for an evaluator whose raw measures do not depend on the limits.
        The evidence keeps the samples, seed, and counts of the earlier model run, and ``relabel`` names it.
        Commit the candidate with ``commit``. Another edit, or stored observations, raise ValueError.
        """
        ...

    def commit(self, result: CheckedXRayResult[MetadataT]) -> None:
        """Use checked native inputs and return copied evidence for commit."""
        ...

    @property
    def projection_result(self) -> CheckedXRayResult[MetadataT] | None:
        """Use checked native inputs and return copied evidence for projection_result."""
        ...

    @property
    def optimization_result(self) -> CheckedXRayResult[MetadataT] | None:
        """Use checked native inputs and return copied evidence for optimization_result."""
        ...

    @property
    def projections_configuration_status(self) -> XRayConfigurationStatus:
        """Use checked native inputs and return copied evidence for projections_configuration_status."""
        ...

    @property
    def optimization_configuration_status(self) -> XRayConfigurationStatus:
        """Use checked native inputs and return copied evidence for optimization_configuration_status."""
        ...

    @property
    def projections_current(self) -> bool:
        """Use checked native inputs and return copied evidence for projections_current."""
        ...

    @property
    def optimization_current(self) -> bool:
        """Use checked native inputs and return copied evidence for optimization_current."""
        ...

    def discard_optimization(self) -> None:
        """Use checked native inputs and return copied evidence for discard_optimization."""
        ...

    def select_nearest(self, projection_index: int, x: float, y: float) -> XRaySelectedSample:
        """Use checked native inputs and return copied evidence for select_nearest."""
        ...

    @property
    def selected(self) -> XRaySelectedSample | None:
        """Use checked native inputs and return copied evidence for selected."""
        ...

    def session_json(self) -> bytes:
        """Use checked native inputs and return copied evidence for session_json."""
        ...

    @staticmethod
    def from_session_json(data: bytes, *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        """Use checked native inputs and return copied evidence for from_session_json."""
        ...

    @staticmethod
    def read_session(path: str | PathLike[str], *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        """Use checked native inputs and return copied evidence for read_session."""
        ...

    def results_csv(self) -> bytes:
        """Use checked native inputs and return copied evidence for results_csv."""
        ...

    def results_workbook(self) -> bytes:
        """Return the XLSX bytes of the results workbook of the current projections."""
        ...

    def export_results_workbook(self, path: str | PathLike[str]) -> None:
        """Write the results workbook to a new file; an existing destination raises OSError."""
        ...

    def projection_svg(self, projection_index: int, *, width: int=720, height: int=540) -> SvgPlot:
        """Use checked native inputs and return copied evidence for projection_svg."""
        ...

    def projection_style(self) -> ProjectionStyle:
        """Return the projection style of the configuration classes and display options, with every field."""
        ...

    def projection_svg_with_style(self, projection_index: int, style: ProjectionStyle, *, options: PlotOptions | None=None) -> SvgPlot:
        """Render one current projection with a caller style; None axis labels take the variable labels of the pair."""
        ...

    def export_csv(self, path: str | PathLike[str]) -> None:
        """Use checked native inputs and return copied evidence for export_csv."""
        ...

    def export_svg(self, path: str | PathLike[str], projection_index: int, *, width: int=720, height: int=540) -> None:
        """Use checked native inputs and return copied evidence for export_svg."""
        ...

    def export_session(self, path: str | PathLike[str]) -> None:
        """Use checked native inputs and return copied evidence for export_session."""
        ...

    def export_bundle(self, path: str | PathLike[str]) -> list[Path]:
        """Use checked native inputs and return copied evidence for export_bundle."""
        ...

    def diagnostic_archive(self) -> RunArchive:
        """Use checked native inputs and return copied evidence for diagnostic_archive."""
        ...

    def diagnostic_archive_bytes(self, *, compression: Literal['deflated', 'stored']='deflated') -> bytes:
        """Use checked native inputs and return copied evidence for diagnostic_archive_bytes."""
        ...

    def export_diagnostics(self, path: str | PathLike[str], *, compression: Literal['deflated', 'stored']='deflated') -> None:
        """Use checked native inputs and return copied evidence for export_diagnostics."""
        ...

    def write_workbook(self, path: str | PathLike[str], *, workbook_limits: WorkbookLimits | None=None) -> None:
        """Use checked native inputs and return copied evidence for write_workbook."""
        ...

@final
class XRayEvaluatorRegistry(Generic[MetadataT]):
    """Describe checked native fields for XRayEvaluatorRegistry[MetadataT]."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluatorRegistry[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls) -> XRayEvaluatorRegistry[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayEvaluatorFactory[MetadataT], *, inputs: None=None) -> None:
        """Use checked native inputs and return copied evidence for register_evaluator_factory."""
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayInputEvaluatorFactory[MetadataT], *, inputs: XRayInputProvider) -> None:
        """Use checked native inputs and return copied evidence for register_evaluator_factory."""
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRaySamplerFactory, *, inputs: None=None) -> None:
        """Use checked native inputs and return copied evidence for register_sampler_factory."""
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRayInputSamplerFactory, *, inputs: XRayInputProvider) -> None:
        """Use checked native inputs and return copied evidence for register_sampler_factory."""
        ...

    @property
    def models(self) -> list[tuple[str, str]]:
        """Use checked native inputs and return copied evidence for models."""
        ...

    @property
    def sampler_policies(self) -> list[tuple[str, str]]:
        """Use checked native inputs and return copied evidence for sampler_policies."""
        ...

    def bind_session(self, session: XRaySession[MetadataT]) -> None:
        """Use checked native inputs and return copied evidence for bind_session."""
        ...

@final
class XRayWorker(Generic[MetadataT]):
    """Describe checked native fields for XRayWorker[MetadataT]."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayWorker[MetadataT]]:
        """Return this runtime class with its static metadata type preserved."""
        ...

    def __new__(cls) -> XRayWorker[MetadataT]:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    def start(self, kind: XRayJobKind, session: XRaySession[MetadataT], registry: XRayEvaluatorRegistry[MetadataT], *, seed: int=0) -> None:
        """Use checked native inputs and return copied evidence for start."""
        ...

    @property
    def is_busy(self) -> bool:
        """Use checked native inputs and return copied evidence for is_busy."""
        ...

    @property
    def kind(self) -> XRayJobKind | None:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def progress(self) -> XRayProgress | None:
        """Use checked native inputs and return copied evidence for progress."""
        ...

    def cancel(self) -> None:
        """Use checked native inputs and return copied evidence for cancel."""
        ...

    def poll(self) -> CheckedXRayResult[MetadataT] | None:
        """Use checked native inputs and return copied evidence for poll."""
        ...

    @property
    def completion_progress(self) -> XRayProgress | None:
        """Use checked native inputs and return copied evidence for completion_progress."""
        ...

@final
class ScheduledSelector:
    """Owned native regional selector configuration; callback state stays on its creating thread."""

    def __new__(cls, method: Literal['random', 'line_search', 'optimal']='random', *, candidate_count: int | None=None, ray_count: int | None=None, options: RegionalPoolOptions | LineSearchSamplingOptions | OptimalSamplingOptions | None=None, sampler: DesignBoxSampler | None=None, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> ScheduledSelector:
        """Use checked native inputs and return copied evidence for __new__."""
        ...

    @property
    def method(self) -> Literal['random', 'line_search', 'optimal']:
        """Use checked native inputs and return copied evidence for method."""
        ...

@final
class ComponentStrategyCut:
    """Describe checked native fields for ComponentStrategyCut."""

    @property
    def kind(self) -> Literal['planar', 'corner', 'dynamic']:
        """Use checked native inputs and return copied evidence for kind."""
        ...

    @property
    def description(self) -> ComponentCutDescription:
        """Use checked native inputs and return copied evidence for description."""
        ...

def differentiate_stencil(samples: ArrayLike, model: StencilModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
    """Use checked native inputs and return copied evidence for differentiate_stencil."""
    ...

def finite_differences_coefficients_with_diagnostics(offsets: ArrayLike, order: int, *, threshold: float=1e-12) -> FiniteDifferenceCoefficientResult:
    """Use checked native inputs and return copied evidence for finite_differences_coefficients_with_diagnostics."""
    ...

def signal_derivative(values: ArrayLike, spacing: ArrayLike | None=None, *, order: int=1, stencil_width: int=3) -> SignalDerivativeResult:
    """Use checked native inputs and return copied evidence for signal_derivative."""
    ...

def gradient_from_function_values(values: ArrayLike, is_base_point_included: bool, active_coefficients: ArrayLike, step_sizes: ArrayLike) -> FloatArray:
    """Use checked native inputs and return copied evidence for gradient_from_function_values."""
    ...

def box_volumes(lower: ArrayLike, upper: ArrayLike, factors: float | ArrayLike=1.0) -> FloatArray:
    """Return one scaled volume per row of finite, ordered box bounds.

    Bounds have equal (box_count, dimension) shapes. Dimension is positive; zero rows are valid.
    Factors are finite and nonnegative. A scalar or one-entry vector broadcasts across rows.
    Otherwise, supply one factor per row. Validate supplied factors even for empty batches.
    Each output preserves native scalar volume arithmetic with unit coordinate weights.
    Fixed sides and zero factors give zero. Final overflow gives positive infinity.
    Final underflow rounds to a subnormal value or zero. Strided real arrays are copied.
    """
    ...


def box_measure_volume(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    """Use checked native inputs and return copied evidence for box_measure_volume."""
    ...

def box_measure_minimum_length(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    """Use checked native inputs and return copied evidence for box_measure_minimum_length."""
    ...

def finite_solver_residuals(deficits: ArrayLike, weights: ArrayLike | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for finite_solver_residuals."""
    ...

def prepare_distance_metric(population: ArrayLike, *, options: RegionDistanceOptions | None=None) -> PreparedDistanceMetric:
    """Use checked native inputs and return copied evidence for prepare_distance_metric."""
    ...

def closest_points_with_different_labels(samples: ArrayLike, labels: ArrayLike, *, distance: RegionDistanceOptions | None=None, maximum_pairwise_distances: int | None=1000000) -> BoundarySelectionResult:
    """Use checked native inputs and return copied evidence for closest_points_with_different_labels."""
    ...

def boundary_samples(samples: ArrayLike, labels: ArrayLike, *, options: BoundarySelectionOptions | None=None) -> BoundarySelectionResult:
    """Use checked native inputs and return copied evidence for boundary_samples."""
    ...

def select_max_distance(reference: ArrayLike, query: ArrayLike, count: int | None=None, *, options: PointDistanceOptions | None=None) -> SelectMaxDistanceResult:
    """Use checked native inputs and return copied evidence for select_max_distance."""
    ...

def sort_min_distance(query: ArrayLike, initial_starts: int | None=None, *, options: PointDistanceOptions | None=None) -> DistancePathResult:
    """Use checked native inputs and return copied evidence for sort_min_distance."""
    ...

def region_limit_line_search(initial: ArrayLike, directions: ArrayLike, bounds: DesignBox, *, criterion: Callable[[FloatArray], ArrayLike] | CandidateRegion | None=None, options: RegionLineSearchOptions | None=None) -> RegionLineSearchResult:
    """Use checked native inputs and return copied evidence for region_limit_line_search."""
    ...

def evaluate_samples(function: Callable[[FloatArray], ArrayLike], samples: ArrayLike, *, mode: Literal['vectorized', 'per-row']='vectorized', output_shape: Sequence[int] | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for evaluate_samples."""
    ...

def classification_metrics(expected: ArrayLike, predicted: ArrayLike) -> ClassificationMetrics:
    """Use checked native inputs and return copied evidence for classification_metrics."""
    ...

def classification_evaluation_metrics(false_positive: float, false_negative: float, true_positive: float, true_negative: float) -> ClassificationMetrics:
    """Use checked native inputs and return copied evidence for classification_evaluation_metrics."""
    ...

def confusion_matrix(expected: ArrayLike, predicted: ArrayLike) -> ConfusionMatrix:
    """Use checked native inputs and return copied evidence for confusion_matrix."""
    ...

def classification_membership_metrics(false_positive: ArrayLike, false_negative: ArrayLike, true_positive: ArrayLike, true_negative: ArrayLike) -> ClassificationEvaluationArrays:
    """Use checked native inputs and return copied evidence for classification_membership_metrics."""
    ...

def compute_design_space_grid_value(function: Callable[[FloatArray], GridResponse[MetadataT]], bounds: DesignBox, number_points: int | Sequence[int], *, fixed_variables: ArrayLike | None=None) -> DesignSpaceGridData[MetadataT]:
    """Use checked native inputs and return copied evidence for compute_design_space_grid_value."""
    ...

def sample_latin_hypercube_with_options(bounds: DesignBox, count: int, *, options: LatinHypercubeOptions | None=None, seed: int=0) -> LatinHypercubeResult:
    """Use checked native inputs and return copied evidence for sample_latin_hypercube_with_options."""
    ...

def sample_hit_and_run(bounds: DesignBox, count: int, criterion: Callable[[FloatArray], ArrayLike], *, options: CoreHitAndRunOptions | None=None, seed: int=0) -> CoreHitAndRunResult:
    """Use checked native inputs and return copied evidence for sample_hit_and_run."""
    ...

def sample_box_region(bounds: DesignBox, count: int, *, criterion: Callable[[FloatArray], ArrayLike] | None=None, method: Literal['uniform', 'latin-hypercube']='uniform', latin_options: LatinHypercubeOptions | None=None, options: BoxRegionSamplingOptions | None=None, seed: int=0) -> BoxRegionSamplingResult:
    """Use checked native inputs and return copied evidence for sample_box_region."""
    ...

def relax_lloyd_unit(samples: ArrayLike, *, options: LloydOptions | None=None) -> LloydResult:
    """Use checked native inputs and return copied evidence for relax_lloyd_unit."""
    ...

def objective_base_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> ObjectiveBaseTerms:
    """Return the weighted raw, nominal, lower, and upper term matrices and the masks of the defined targets."""
    ...

def select_objective_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for select_objective_terms."""
    ...

def scalarize(values: ArrayLike, *, options: ScalarizationOptions | None=None, aggregation: Literal['linear', 'quadratic', 'worst-case']='linear', retain_terms: bool=False) -> ScalarizationResult:
    """Use checked native inputs and return copied evidence for scalarize."""
    ...

def scalarize_linear(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for scalarize_linear."""
    ...

def scalarize_quadratic(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for scalarize_quadratic."""
    ...

def scalarize_worst_case(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Use checked native inputs and return copied evidence for scalarize_worst_case."""
    ...

def golden_section_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, options: GoldenSectionOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Minimize a scalar, or with constraints or evaluation the native evaluator merit, along a line by golden-section search."""
    ...

def backtracking_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, directional_derivative: float | None=None, options: BacktrackingOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Shorten a line step until Armijo decrease passes on the scalar, or with constraints or evaluation on the native evaluator merit."""
    ...

def nonlinear_constraint_violation(residuals: ConstraintResiduals, *, equality_residual_weight: float=1.0) -> float:
    """Return sum(max(c, 0)) + equality_residual_weight * sum(h**2) of one residual record without a model call."""
    ...

def verify_constrained_stationarity(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: StationarityOptions | None=None, scale: float=1.0, objective_value: float | None=None, constraint_values: ConstraintResiduals | None=None, inequality_multipliers: ArrayLike | None=None, gradient_step: float=6.055454452393339e-06, jacobian_step: float=6.055454452393339e-06, use_relative_step_size: bool=True, typical_x: CoordinateControl=1.0, evaluation_batch_size: int | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None) -> StationarityEvidence:
    """Test first-order stationarity of one constrained design with the feasible-direction linear program and return the evidence."""
    ...

from .contracts import AcquisitionOptimizer, BayesianAcquisition, BayesianIteration, BayesianModel, BayesianOptimizationResult, BayesianOptions, BayesianPrediction, BayesianSampler, CombinedQuantityMapper, ExplorationUpdate, MappedOptimizationResult, MappedParetoResult, ModelTrainer, ParetoQuantitySolverOptions, QuantityEvaluationOptions, QuantityMapper, ResponseRetention, SolveOptions, SolveResult, SolverName, UncertaintyKind
__all__ += ['solve', 'optimize_quantities_of_interest', 'optimize_quantities_of_interest_pareto', 'optimize_performance_score', 'BayesianSurrogate', 'FeasibilityModel', 'bayesian_optimization', 'fit_bayesian_model']

def solve(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, solver: SolverName='sqp', options: SolveOptions | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, evaluation_budget: int | None=None, vectorized: bool=False, log_evaluations: bool=False, log_history_limit: int | None=None, return_best_feasible: bool=False, reuse_history_residuals: bool=True, refinement: SolverName | None=None, refinement_options: SolveOptions | None=None, feasible_start: FeasibleStartOptions | None=None, return_constraint_tolerance: float | None=None, constraint_backoff: float=0.0, backoff_tolerance: float | None=None) -> SolveResult:
    """Minimize an objective with one native solver and the workflow policies; details keep the native record."""
    ...

def optimize_quantities_of_interest(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1, evaluation: QuantityEvaluationOptions | None=None) -> MappedOptimizationResult:
    """Minimize mapped quantities of a bottom-up mapping over the free coordinates and qualify the returned design."""
    ...

def optimize_quantities_of_interest_pareto(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, options: ParetoQuantitySolverOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1) -> MappedParetoResult:
    """Run pareto-search on two or more mapped objective columns and return the reconstructed archive."""
    ...

def optimize_performance_score(evaluator: DesignEvaluator | NativeEvaluator, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, performance_weight: ArrayLike=1.0, physical_feasibility_weight: ArrayLike=1.0, fixed_variables: ArrayLike | None=None, score_good: Literal['geometric-mean', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, score_bad: Literal['euclidean-norm', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, response_cache_size: int=1, evaluation: EvaluationOptions | None=None) -> MappedOptimizationResult:
    """Minimize the weighted performance-deficit score of an evaluator under its physical-feasibility deficits."""
    ...

@final
class BayesianSurrogate:
    """Fitted native Gaussian-process model of a Bayesian optimization run; results, records, and fit_bayesian_model give it."""

    @property
    def length_scale(self) -> float | None:
        """Return the positive fitted length scale in standardized design units, or None for a model that is not a native Gaussian process."""
        ...

    @property
    def signal_variance(self) -> float | None:
        """Return the positive fitted signal variance in standardized response units, or None for a model that is not a native Gaussian process."""
        ...

    @property
    def noise(self) -> float | None:
        """Return the nonnegative fitted noise variance in standardized response units, or None for a model that is not a native Gaussian process."""
        ...

    @property
    def rational_quadratic_alpha(self) -> float | None:
        """Return the positive rational-quadratic shape, or None for another kernel or a model that is not a native Gaussian process."""
        ...

    def predict(self, points: ArrayLike, *, uncertainty_kind: UncertaintyKind='response') -> BayesianPrediction:
        """Return the predictive mean and nonnegative standard deviation of each design row."""
        ...

@final
class FeasibilityModel:
    """Probability of feasibility of one modeled-feasibility iteration: one model per inequality column; records hold it."""

    def probability(self, points: ArrayLike) -> FloatArray:
        """Return the probability of feasibility of each design row, values in [0, 1]."""
        ...

    @property
    def inequality_models(self) -> list[BayesianSurrogate | BayesianModel]:
        """Return the inequality models in column order."""
        ...

    @property
    def tolerances(self) -> FloatArray:
        """Return the finite nonnegative tolerance of each inequality column."""
        ...

def bayesian_optimization(objective: Objective | VectorizedObjective, bounds: DesignBox, *, initial_design: ArrayLike | None=None, options: BayesianOptions | None=None, seed: int=0, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, sampling_function: BayesianSampler | None=None, acquisition_function: Literal['expected_improvement', 'probability_of_improvement'] | BayesianAcquisition | None=None, acquisition_optimizer: AcquisitionOptimizer | None=None, exploration_update: ExplorationUpdate | None=None, model_trainer: ModelTrainer | None=None, stop_callback: Callable[[BayesianIteration], bool] | None=None) -> BayesianOptimizationResult:
    """Minimize an expensive objective on a finite box with Gaussian-process Bayesian optimization and caller collaborators."""
    ...

def fit_bayesian_model(points: ArrayLike, values: ArrayLike, options: BayesianOptions | None=None, *, previous: BayesianSurrogate | BayesianModel | None=None) -> BayesianSurrogate:
    """Fit one native Gaussian process with the built-in fit of bayesian_optimization; previous (a native BayesianSurrogate) is a warm start, another model raises TypeError."""
    ...

def find_feasible_start(constraints: Callable[[FloatArray], ConstraintResiduals], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: FeasibleStartOptions | None=None, callbacks: ConstrainedCallbacks | None=None) -> FeasibleStartResult:
    """Recover physical feasibility from signed residuals. A denied required final check returns unavailable feasibility and qualified budget termination."""
    ...

def covariance_matrix_adaptation(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_mean: ArrayLike, bounds: DesignBox, *, seed: int=0, options: CovarianceMatrixAdaptationOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    """Use checked native inputs and return copied evidence for covariance_matrix_adaptation. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

def brute_force_sampling(objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, points: ArrayLike | None=None, seed: int=0, options: BruteForceOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    """Use checked native inputs and return copied evidence for brute_force_sampling. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

def pareto_search(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, seed: int=0, options: ParetoSearchOptions | None=None, progress: Callable[[ParetoIteration], bool] | None=None, vectorized: bool=False) -> ParetoResult:
    """Use checked native inputs and return copied evidence for pareto_search. vectorized=True passes one 2-D array of designs per call and expects one objective row per design."""
    ...

def nondominated_mask(objectives: ArrayLike, tolerance: float=0.0) -> BoolArray:
    """Use checked native inputs and return copied evidence for nondominated_mask."""
    ...

def optimize_population_domain(method: ScalarDomainMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, initial: ArrayLike | None=None, initial_mean: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: DomainPopulationOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, sampling: PopulationSampler | None=None, convergence: Callable[[PopulationConvergenceState], bool] | PopulationConvergenceCallback[ConvergenceOptionT] | None=None, convergence_options: dict[str, ConvergenceOptionT] | None=None, velocity_sampling: PopulationVelocitySampler[VelocityOptionT] | None=None, velocity_sampling_options: dict[str, VelocityOptionT] | None=None, operators: GeneticOperators | None=None, direct: DirectSamplingOptions | None=None, progress: Callable[[FeasiblePopulationIteration], bool] | None=None, vectorized: bool=False) -> FeasiblePopulationResult:
    """Use checked native inputs and return copied evidence for optimize_population_domain. vectorized=True passes one 2-D array of designs per call to the objective and the constraints."""
    ...

def pareto_search_domain(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: ParetoSearchOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, violation_ties: ParetoViolationTies | None=None, sampling: PopulationSampler | None=None, progress: Callable[[FeasibleParetoIteration], bool] | None=None, vectorized: bool=False) -> FeasibleParetoResult:
    """Use checked native inputs and return copied evidence for pareto_search_domain. vectorized=True passes one 2-D array of designs per call and expects one objective row per design."""
    ...

def extract_affine_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> AffineCoefficientRecovery:
    """Use checked native inputs and return copied evidence for extract_affine_coefficients."""
    ...

def extract_quadratic_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> QuadraticCoefficientRecovery:
    """Use checked native inputs and return copied evidence for extract_quadratic_coefficients."""
    ...

def validate_affine_coefficients(function: CoefficientFunction, models: list[AffineCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    """Use checked native inputs and return copied evidence for validate_affine_coefficients."""
    ...

def validate_quadratic_coefficients(function: CoefficientFunction, models: list[QuadraticCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    """Use checked native inputs and return copied evidence for validate_quadratic_coefficients."""
    ...

def recover_linear_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> LinearProgramRecovery:
    """Use checked native inputs and return copied evidence for recover_linear_program."""
    ...

def recover_quadratic_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> QuadraticProgramRecovery:
    """Use checked native inputs and return copied evidence for recover_quadratic_program."""
    ...

def solve_linear_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: SimplexOptions | None=None) -> LinearCallbackProgramResult:
    """Use checked native inputs and return copied evidence for solve_linear_program_callbacks."""
    ...

def solve_quadratic_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: ActiveSetOptions | None=None) -> QuadraticCallbackProgramResult:
    """Use checked native inputs and return copied evidence for solve_quadratic_program_callbacks."""
    ...

def optimize_least_squares(method: Literal['gauss-newton', 'levenberg-marquardt'], residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, options: GaussNewtonOptions | LevenbergMarquardtOptions | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, progress: Callable[[LeastSquaresIteration], bool] | None=None) -> LeastSquaresResult:
    """Minimize half the squared finite residual norm, optionally within point bounds, and retain available convergence evidence."""
    ...

def trust_region(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: TrustRegionOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, progress: Callable[[TrustRegionIteration], bool] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> TrustRegionResult:
    """Minimize a bounded scalar with truncated-CG trust-region trials; with constraints, minimize the options["evaluation"] merit and qualify the design with the residuals."""
    ...

def nelder_mead(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: NelderMeadOptions | None=None, progress: Callable[[NelderMeadIteration], bool] | None=None) -> NelderMeadResult:
    """Search a finite box by simplex updates. Optional residuals qualify retained raw-objective vertices without fresh final callbacks."""
    ...

def limited_memory_bfgs(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LimitedMemoryBfgsOptions | None=None, gradient: ScalarDerivativeProvider | None=None, progress: PointProgress | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> PointOptimizationResult:
    """Minimize a bounded scalar with projected L-BFGS; with constraints, minimize the options["evaluation"] merit and qualify the design with the residuals. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

def optimize_gradient(method: GradientMethod, objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LocalOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, convergence: ConvergenceCallback | None=None, progress: GradientProgress | None=None, conjugacy_coefficient: ConjugacyCallback | None=None, line_search: CustomLineSearch | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> GradientOptimizationResult:
    """Run one local gradient method; with constraints, minimize the options["evaluation"] merit and qualify the design with the residuals. vectorized=True passes one 2-D array of designs per call and expects one value per design."""
    ...

def optimize_constrained(method: ConstrainedMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ConstrainedOptions | AugmentedLagrangianOptions | SequentialOptions | MovingAsymptotesOptions | None=None, progress: Callable[[ConstrainedIteration], bool] | None=None, callbacks: ConstrainedCallbacks | None=None, vectorized: bool=False) -> ConstrainedOptimizationResult:
    """Use checked native inputs and return copied evidence for optimize_constrained. vectorized=True passes one 2-D array of designs per call to the objective and the constraints."""
    ...

def mma_subproblem(problem: MmaSubproblem, *, options: MmaSubproblemOptions | None=None, solver: MmaSubproblemSolver | None=None) -> MmaSubproblemResult:
    """Solve a finite reciprocal model and return its candidate, artificial variables, and available optimality evidence."""
    ...

def pattern_search_with_constraints(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_point: ArrayLike, bounds: DesignBox, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]], *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ConstrainedPatternSearchOptions | None=None, progress: Callable[[ConstrainedPatternSearchIteration], bool] | None=None, vectorized: bool=False) -> ConstrainedPatternSearchResult:
    """Poll finite box coordinates using feasibility-first comparisons. Return accepted observations and optional feasibility under one total callback-row cap. vectorized=True passes one 2-D array of designs per call to the objective and the constraints."""
    ...

def finite_difference_gradient(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    """Differentiate a finite scalar with bounded three-point coordinate stencils and optional known-center reuse."""
    ...

def finite_difference_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    """Return a symmetric finite Hessian from bounded tensor-product stencils with reused center and axial values."""
    ...

def finite_difference_jacobian(function: Callable[[FloatArray], ArrayLike], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: ArrayLike | None=None) -> FloatArray:
    """Return finite response-by-variable derivatives from bounded stencils; fixed coordinates contribute zero columns."""
    ...

def projected_gradient_norm(point: ArrayLike, gradient: ArrayLike, bounds: PointBounds | DesignBox) -> float:
    """Use checked native inputs and return copied evidence for projected_gradient_norm."""
    ...

def bfgs_inverse_update(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12) -> tuple[FloatArray, bool]:
    """Use checked native inputs and return copied evidence for bfgs_inverse_update."""
    ...

def bfgs_inverse_update_with_record(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12, include_terms: bool=False) -> tuple[FloatArray, BfgsInverseUpdateRecord]:
    """Return the guarded inverse BFGS update of bfgs_inverse_update and a record of its decision and optional terms."""
    ...

def objective_change_within_tolerance(previous_value: float, current_value: float, *, absolute_tolerance: float=1e-06, relative_tolerance: float=0.0) -> bool:
    """Return whether two objective values differ by at most absolute_tolerance plus relative_tolerance times their larger magnitude."""
    ...

def damped_bfgs_hessian_update(hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike) -> tuple[FloatArray, BfgsUpdateRecord]:
    """Return a Powell-damped finite Hessian and its damping, curvature, and skip record."""
    ...

def is_negligible_step(step: ArrayLike, reference: ArrayLike) -> tuple[bool, float, FloatArray]:
    """Return step negligibility, its norm, and ten-spacing tolerances for each reference coordinate."""
    ...

def fletcher_reeves_coefficient(current: ArrayLike, previous: ArrayLike) -> float:
    """Use checked native inputs and return copied evidence for fletcher_reeves_coefficient."""
    ...

def normalized_fitness(objectives: ArrayLike, *, exponent: float=1.0) -> FloatArray:
    """Use checked native inputs and return copied evidence for normalized_fitness."""
    ...

def inverse_fitness(objectives: ArrayLike) -> FloatArray:
    """Use checked native inputs and return copied evidence for inverse_fitness."""
    ...

def roulette_wheel_selection(fitness: ArrayLike, *, pairs: int | None=None, seed: int=0) -> list[tuple[int, int]]:
    """Use checked native inputs and return copied evidence for roulette_wheel_selection."""
    ...

def arithmetic_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Use checked native inputs and return copied evidence for arithmetic_crossover."""
    ...

def variable_exchange_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Use checked native inputs and return copied evidence for variable_exchange_crossover."""
    ...

def heuristic_crossover(one: ArrayLike, two: ArrayLike, fitness_one: ArrayLike, fitness_two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Use checked native inputs and return copied evidence for heuristic_crossover."""
    ...

def uniform_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    """Use checked native inputs and return copied evidence for uniform_mutation."""
    ...

def boundary_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    """Use checked native inputs and return copied evidence for boundary_mutation."""
    ...

def sample_region(region: CandidateRegion, count: int, *, method: Literal['native', 'rejection', 'hit-and-run']='rejection', options: RegionSamplingOptions | HitAndRunOptions | None=None, seed: int=0) -> RegionSamplingResult:
    """Use checked native inputs and return copied evidence for sample_region."""
    ...

def estimate_region_measure(region: CandidateRegion, *, options: MeasureOptions | None=None, geometry_work: GeometryWorkPolicy | None=None) -> MeasureEstimate:
    """Use checked native inputs and return copied evidence for estimate_region_measure."""
    ...

def component_sso_defaults() -> ComponentSsoOptions:
    """Use checked native inputs and return copied evidence for component_sso_defaults."""
    ...

def component_phase_iterations(*, options: ComponentSsoOptions | None=None) -> tuple[int, int]:
    """Use checked native inputs and return copied evidence for component_phase_iterations."""
    ...

def initialize_component_regions(initial: DesignBox, domain: DesignBox, layout: ComponentLayout, kinds: Sequence[str] | None=None, *, geometry_work: GeometryWorkPolicy | None=None) -> list[CandidateRegion]:
    """Use checked native inputs and return copied evidence for initialize_component_regions."""
    ...

def optimize_components(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, *, options: ComponentSsoOptions | None=None, seed: int=0, progress: Callable[[ComponentIterationRecord], bool] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, geometry_change: Callable[[list[CandidateRegion], list[CandidateRegion]], float] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None=None) -> ComponentOptimizationResult:
    """Use checked native inputs and return copied evidence for optimize_components."""

def optimize_components_from_box(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, layout: ComponentLayout, *, kinds: Sequence[Literal['bounding-box', 'convex-hull', 'planar', 'corner-removal']] | None=None, options: ComponentSsoOptions | None=None, seed: int=0, progress: Callable[[ComponentIterationRecord], bool] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, geometry_change: Callable[[list[CandidateRegion], list[CandidateRegion]], float] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None=None) -> ComponentOptimizationResult:
    """Run optimize_components from a numeric seed box. The seed defines no earlier solution space, so the first accepted batch cannot converge."""
    ...

def trim_components(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, options: ComponentTrimmingOptions | None=None, seed: int=0) -> ComponentTrimResult:
    """Use checked native inputs and return copied evidence for trim_components."""
    ...

def sample_individual_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None=None, seed: int=0, sample_design_space: bool=False, maximum_evaluations_per_component: int | None=None, require_complete_component_partition: bool=True, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None) -> RegionSamplingResult:
    """Use checked native inputs and return copied evidence for sample_individual_feasible."""
    ...

def sample_all_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None=None, sample_design_space: bool=False, seed: int=0, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None) -> RegionSamplingResult:
    """Rejection-sample complete designs that every component region accepts at once."""
    ...

def sample_component_shapes(regions: Sequence[CandidateRegion], layout: ComponentLayout, *, shape_type: Literal['simple', 'advanced']='advanced', options: RegionSamplingOptions | None=None, seed: int=0) -> RegionSamplingResult:
    """Use checked native inputs and return copied evidence for sample_component_shapes."""
    ...

def compensation_defaults() -> CompensationOptions:
    """Use checked native inputs and return copied evidence for compensation_defaults."""
    ...

def optimize_box(evaluator: Callable[[FloatArray], DesignEvaluation] | NativeEvaluator, initial: DesignBox, domain: DesignBox, *, options: BoxSsoOptions | None=None, seed: int=0, progress: Callable[[BoxIteration], bool] | None=None, measure: Callable[[DesignBox, float], float] | None=None, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None, growth_adaptation: Callable[[float, float, int, float], float] | None=None, geometry_change: Callable[[DesignBox, DesignBox], float] | None=None, scorers: PerformanceScorerCallbacks | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation] | NativeEvaluator], object] | None=None) -> BoxOptimizationResult:
    """Use checked native inputs and return copied evidence for optimize_box."""
    ...

def prediction_range_from_training(samples: ArrayLike, measures: ArrayLike, *, conversion: DeficitConversionOptions | None=None, empty_policy: Literal['error', 'reject-all']='error') -> PredictionRange:
    """Use checked native inputs and return copied evidence for prediction_range_from_training."""
    ...

def score_threshold_decision(samples: ArrayLike, low_evaluation: DesignEvaluation, *, performance: ScoreThreshold | None=None, physical: ScoreThreshold | None=None) -> BooleanArray:
    """Use checked native inputs and return copied evidence for score_threshold_decision."""
    ...

def region_trimming_candidates(samples: ArrayLike, target: int, keep: ArrayLike, *, kind: Literal['planar', 'corner-removal']='planar', options: PlanarTrimmingOptions | CornerTrimmingOptions | None=None, geometry_work: GeometryWorkPolicy | None=None) -> list[TrimmingProposal]:
    """Use checked native inputs and return copied evidence for region_trimming_candidates."""
    ...

def make_components_lean(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, is_auxiliary: ArrayLike, *, options: ComponentTrimmingOptions | None=None) -> ComponentLeannessResult:
    """Use checked native inputs and return copied evidence for make_components_lean."""
    ...

def iter_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', allowed_patterns: Sequence[Sequence[bool]] | None=None) -> AssignmentIterator:
    """Iterate canonical partitions in the selected order, optionally restricting groups to supplied membership patterns."""
    ...

def assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups') -> list[AssignmentScheme]:
    """Collect every canonical partition in the selected order. Use iter_assignment_schemes when consuming only a prefix."""
    ...

def group_intervals(intervals: Sequence[Sequence[float]]) -> BoxGrouping:
    """Use checked native inputs and return copied evidence for group_intervals."""
    ...

def group_boxes(boxes: Sequence[DesignBox], component_indices: Sequence[Sequence[int]] | None=None) -> list[BoxGrouping]:
    """Use checked native inputs and return copied evidence for group_boxes."""
    ...

def common_bounds(regions: Sequence[CandidateRegion]) -> DesignBox | None:
    """Return the box that contains every admissible shared design, or None when no shared design exists."""
    ...

def find_common_design(regions: Sequence[CandidateRegion], *, options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonDesignResult:
    """Use checked native inputs and return copied evidence for find_common_design."""
    ...

def group_regions(regions: Sequence[CandidateRegion], *, method: Literal['clique-auto', 'clique-repeat-search', 'clique-depth-level', 'clique-pure-backtracking', 'random']='clique-auto', common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | RandomGroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, sampler: PopulationSampler | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> GroupingResult:
    """Use checked native inputs and return copied evidence for group_regions."""
    ...

def validate_component_commonality(regions: Sequence[CandidateRegion], patterns: Sequence[Sequence[bool]] | None=None, *, common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonalityValidationResult:
    """Use checked native inputs and return copied evidence for validate_component_commonality."""
    ...

def optimize_product_family(cost: Callable[[FloatArray, AssignmentScheme], float], *, boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, assignments: Sequence[AssignmentScheme | Sequence[int]] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[FamilyOptimizerOptionT] | None=None, optimizer_options: dict[str, FamilyOptimizerOptionT] | None=None, common_optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None, metaheuristic: FamilyMetaheuristic | FamilyMetaheuristicWithOptions[MetaheuristicOptionT] | None=None, metaheuristic_options: dict[str, MetaheuristicOptionT] | None=None) -> FamilyOptimizationResult:
    """Optimize a product family; with assignment_search "custom", the metaheuristic generator proposes the assignment labels."""
    ...

def optimize_product_family_runs(cost: Callable[[FloatArray, AssignmentScheme], float], *, seeds: Sequence[int], boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> list[FamilyOptimizationResult]:
    """Run one genetic family search per seed in one call; later runs reuse the solved assignments of earlier runs.

    Every solve must draw no random number. Differential evolution, and a group score optimizer when the
    score search runs, raise ValueError. The call takes no optimizer, because a Python optimizer receives
    a seed drawn from the native generator.
    """
    ...

def run_box_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, cases: Sequence[BoxBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[BoxBatchRun]:
    """Use checked native inputs and return copied evidence for run_box_batch."""
    ...

def run_component_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, cases: Sequence[ComponentBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[ComponentBatchRun]:
    """Use checked native inputs and return copied evidence for run_component_batch."""
    ...

def descriptive_statistics(values: Sequence[float | None]) -> DescriptiveStatistics:
    """Use checked native inputs and return copied evidence for descriptive_statistics."""
    ...

def paired_difference_statistics(pairs: Sequence[tuple[float | None, float | None]]) -> DescriptiveStatistics:
    """Use checked native inputs and return copied evidence for paired_difference_statistics."""
    ...

def read_box_batch_cases(path: str | PathLike[str], *, fixed_options: BoxSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[BoxBatchCase]:
    """Read a delimited-text, XLSX, or ODS box case table; `delimiter` replaces the suffix rule of delimited text."""
    ...

def read_component_batch_cases(path: str | PathLike[str], *, fixed_options: ComponentSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[ComponentBatchCase]:
    """Read a delimited-text, XLSX, or ODS component case table; `delimiter` replaces the suffix rule of delimited text."""
    ...

def write_batch_cases(path: str | PathLike[str], cases: Sequence[LiteralBatchCase], *, sheet: str | None=None) -> None:
    """Use checked native inputs and return copied evidence for write_batch_cases."""
    ...

def compute_affine_rank(points: ArrayLike) -> int | None:
    """Return the affine rank of a finite point set, or None when its singular values are not representable."""
    ...

def convert_index_base(is_in_subset: ArrayLike, index_query: ArrayLike, direction: Literal['subset-to-full', 'full-to-subset']) -> IndexBaseConversion:
    """Translate zero-based positions between a full list and a masked subset; NaN marks an unavailable position."""
    ...

def two_bar_definition(load: float) -> TrussApplicationDefinition:
    """Use checked native inputs and return copied evidence for two_bar_definition."""
    ...

def truss_performance_names(definition: TrussApplicationDefinition, *, normalized_stress: bool=True, local_buckling: bool=False) -> list[str]:
    """Use checked native inputs and return copied evidence for truss_performance_names."""
    ...

def evaluate_truss_bar_properties(designs: ArrayLike, definition: TrussApplicationDefinition, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Use checked native inputs and return copied evidence for evaluate_truss_bar_properties."""
    ...

def evaluate_truss_bar_properties_fixed_material(designs: ArrayLike, definition: TrussApplicationDefinition, density: ArrayLike, yield_strength: ArrayLike, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Use checked native inputs and return copied evidence for evaluate_truss_bar_properties_fixed_material."""
    ...

def evaluate_truss_bar_properties_movable_nodes(designs: ArrayLike, definition: TrussApplicationDefinition, *, density: ArrayLike | Callable[[FloatArray], ArrayLike], yield_strength: ArrayLike | Callable[[FloatArray], ArrayLike], poisson_ratio: ArrayLike | Callable[[FloatArray], ArrayLike] | None=None, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Evaluate radius, thickness, and modulus blocks with movable node coordinates and fixed or modulus-dependent materials."""
    ...

def tube_section_properties(radius: ArrayLike, thickness: ArrayLike) -> TubeSectionProperties:
    """Return the area, second moment of area, and wall deficit of hollow circular sections."""
    ...

def truss_topology(name: str) -> TrussTopology:
    """Return one library truss topology with its start, design space, and figure settings."""
    ...

def bar_property_truss_study(name: str) -> BarPropertyTrussStudy:
    """Return one fixed-node topology of the bar-property teaching study with its SSO settings."""
    ...

def movable_node_truss_study(name: str) -> MovableNodeTrussStudy:
    """Return one movable-node topology with bar properties, units, design spaces, and SSO settings."""
    ...

TRUSS_TOPOLOGY_NAMES: tuple[str, ...]
BAR_PROPERTY_TRUSS_STUDY_NAMES: tuple[str, ...]
MOVABLE_NODE_TRUSS_STUDY_NAMES: tuple[str, ...]

def evaluate_movable_node_truss(designs: ArrayLike, definition: TrussApplicationDefinition, cross_section_areas: ArrayLike, young_moduli: ArrayLike, *, density: ArrayLike | None=None, moments_of_inertia: ArrayLike | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact') -> TrussMappingResult:
    """Use checked native inputs and return copied evidence for evaluate_movable_node_truss."""
    ...

def dynamic_region(provider: DynamicRegionProvider, *, snapshot: RegionSnapshotCallback | None=None, immutable: bool=False) -> CandidateRegion:
    """Use checked native inputs and return copied evidence for dynamic_region."""
    ...

def analytical_region(domain: DesignBox, *, score: AnalyticalScore | None=None, sampling_bounds: DesignBox | None=None, consider_sampling_box: bool=True, descriptor: RegionDescriptor | None=None, snapshot: AnalyticalSnapshotCallback | None=None, immutable: bool=False) -> CandidateRegion:
    """Use checked native inputs and return copied evidence for analytical_region."""
    ...

def region_metadata(region: CandidateRegion) -> RegionMetadata:
    """Use checked native inputs and return copied evidence for region_metadata."""
    ...

def dynamic_trimming_candidates(region: CandidateRegion, samples: ArrayLike, target: int, keep: ArrayLike, *, geometry_work: GeometryWorkPolicy | None=None) -> list[DynamicTrimmingProposal]:
    """Use checked native inputs and return copied evidence for dynamic_trimming_candidates."""
    ...

def apply_dynamic_trimmings(region: CandidateRegion, samples: ArrayLike, retained: ArrayLike, cuts: Sequence[DynamicRegionCut], *, trial: bool=False, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
    """Use checked native inputs and return copied evidence for apply_dynamic_trimmings."""
    ...

def dynamic_subset_evidence(region: CandidateRegion, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> DynamicSubsetEvidence:
    """Use checked native inputs and return copied evidence for dynamic_subset_evidence."""
    ...

def initialize_dynamic_region(region: CandidateRegion, initial: DesignBox, *, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
    """Use checked native inputs and return copied evidence for initialize_dynamic_region."""
    ...

def dynamic_region_with_evidence(region: CandidateRegion, samples: ArrayLike) -> CandidateRegion:
    """Use checked native inputs and return copied evidence for dynamic_region_with_evidence."""
    ...

def trim_components_with_strategies(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, protected: ArrayLike | None=None, options: ComponentTrimmingOptions | None=None, seed: int=0, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None) -> ComponentStrategyOutcome:
    """Use checked native inputs and return copied evidence for trim_components_with_strategies."""
    ...

def learning_workflow_defaults(profile: Literal['default', 'top-down']='default') -> EffectiveLearningWorkflowOptions:
    """Use checked native inputs and return copied evidence for learning_workflow_defaults."""
    ...

def train_learning_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: LearningWorkflowCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, seed: int=0) -> LearningWorkflowResult:
    """Use checked native inputs and return copied evidence for train_learning_workflow."""
    ...

def estimator_surrogate(factory: EstimatorFactory[EstimatorT], *, fit: EstimatorFitAdapter[EstimatorT], predict: EstimatorPredictionAdapter[EstimatorT], n_predictors: int | None=None, generalized_fit: EstimatorGeneralizedFitAdapter[EstimatorT] | None=None) -> CallbackSurrogate:
    """Use checked native inputs and return copied evidence for estimator_surrogate."""
    ...

def train_classifier_workflow(model: Classifier | WorkflowClassifier, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, limits: ResponseLimits, *, response: Literal['performance', 'physical_feasibility']='performance', initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: ClassifierBoundaryOptions | None=None, callbacks: ClassifierWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, trace: Callable[[ClassifierMappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> ClassifierMappingLearningResult[MetadataT]:
    """Use checked native inputs and return copied evidence for train_classifier_workflow."""
    ...

def train_mapping_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, *, response: Literal['performance', 'physical_feasibility']='performance', selector: Callable[[LearningEvaluation[MetadataT]], ArrayLike] | None=None, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: MappingLearningCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, trace: Callable[[MappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> MappingLearningResult[MetadataT]:
    """Use checked native inputs and return copied evidence for train_mapping_workflow."""
    ...

def grown_initial_sampling_region(bounds: DesignBox, initial_region: DesignBox | None=None, growth: float=0.1) -> DesignBox:
    """Use checked native inputs and return copied evidence for grown_initial_sampling_region."""
    ...

def train_bayesian_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, initial_region_growth: float | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: BayesianWorkflowOptions | None=None, callbacks: BayesianWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, optimizer: BayesianBatchOptimizer | None=None, seed: int=0) -> BayesianWorkflowResult:
    """Use checked native inputs and return copied evidence for train_bayesian_workflow."""
    ...

def with_gaussian_covariance_optimizer(model: Surrogate, optimizer: GaussianCovarianceOptimizer | None=None, *, name: str='python_covariance_optimizer') -> Surrogate:
    """Use checked native inputs and return copied evidence for with_gaussian_covariance_optimizer."""
    ...

def classify_designs(measures: ArrayLike, limits: ResponseLimits) -> BoolArray:
    """Use checked native inputs and return copied evidence for classify_designs."""
    ...

def gaussian_straddle_acquisition(prediction: Prediction, limits: ResponseLimits, exploration_factor: float=0.0) -> FloatArray:
    """Use checked native inputs and return copied evidence for gaussian_straddle_acquisition."""
    ...

def expected_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Use checked native inputs and return copied evidence for expected_improvement."""
    ...

def probability_of_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Use checked native inputs and return copied evidence for probability_of_improvement."""
    ...

def confidence_bound(prediction: Prediction, output: int, *, factor: float=1.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Use checked native inputs and return copied evidence for confidence_bound."""
    ...

def maximum_uncertainty(prediction: Prediction) -> FloatArray:
    """Use checked native inputs and return copied evidence for maximum_uncertainty."""
    ...

def optimize_acquisition(acquisition: BatchAcquisition, bounds: DesignBox, starts: ArrayLike, *, options: AcquisitionOptimizerOptions | None=None) -> AcquisitionOptimizationResult:
    """Use checked native inputs and return copied evidence for optimize_acquisition."""
    ...

def regression_metrics(truth: ArrayLike, predicted: ArrayLike, *, weights: ArrayLike | None=None, n_predictors: int | None=None) -> RegressionMetrics:
    """Use checked native inputs and return copied evidence for regression_metrics."""
    ...

def cross_validate(model: Surrogate | CallbackSurrogate, samples: ArrayLike, measures: ArrayLike, *, options: CrossValidationOptions | None=None) -> CrossValidationResult:
    """Use checked native inputs and return copied evidence for cross_validate."""
    ...

def select_model(candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *, options: ModelSelectionOptions | None=None, loss: Callable[[FloatArray, FloatArray], float] | None=None) -> ModelSelectionResult:
    """Use checked native inputs and return copied evidence for select_model."""
    ...

def train_active(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator, bounds: DesignBox, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, strategy: LearningStrategy='uncertainty', limits: ResponseLimits | None=None, options: ActiveLearningOptions | None=None, seed: int=0, acquisition: LearningAcquisition | None=None) -> ActiveLearningResult:
    """Run native sequential response learning and return copied evidence.

    The limit and top-down ``exploration_factor`` defaults to 0. ``bayesian-uncertainty`` evaluates
    one novel proposal per output in each round and rejects ``batch_size``.
    """
    ...

def train_classifier_active(classifier: Classifier, evaluate: ResponseEvaluator, bounds: DesignBox, limits: ResponseLimits, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, options: ClassifierActiveLearningOptions | None=None, seed: int=0) -> ClassifierActiveLearningResult:
    """Use checked native inputs and return copied evidence for train_classifier_active."""
    ...

def validate_uncertainty_threshold(model: Surrogate | CallbackSurrogate, samples: ArrayLike, observed: ArrayLike, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None) -> UncertaintyThresholdResult:
    """Use checked native inputs and return copied evidence for validate_uncertainty_threshold."""
    ...

def find_uncertainty_score(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator | Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox | None, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None, options: UncertaintyScoreSearchOptions | None=None, seed: int=0, sampler: UncertaintyCandidateSampler | None=None, score_good: VariantScoreCallback | None=None, score_bad: VariantScoreCallback | None=None) -> UncertaintyScoreSearchResult:
    """Check evenly spaced ranks of a candidate pool sorted by absolute predicted score, with optional sampler and scorers."""
    ...

def sample_limit_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    """Select up to one novel limit-boundary design by native two-ray search and return copied evidence.

    An omitted ray_count uses max(1, default_candidate_count(d) // 85) rays, about one default pool of predicted rows.
    """
    ...

def sample_exploration_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    """Select up to one novel regional design by native two-ray chord search and return copied evidence.

    An omitted ray_count uses max(1, default_candidate_count(d) // 84) rays, about one default pool of predicted rows.
    """
    ...

def sample_limit_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    """Use checked native inputs and return copied evidence for sample_limit_random."""
    ...

def sample_exploration_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    """Use checked native inputs and return copied evidence for sample_exploration_random."""
    ...

def sample_limit_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    """Use checked native inputs and return copied evidence for sample_limit_optimal_acquisition."""
    ...

def sample_exploration_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    """Use checked native inputs and return copied evidence for sample_exploration_optimal_acquisition."""
    ...

def read_workbook_model_data(path: str | PathLike[str], quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData:
    """Read bounded XLSX or ODS workbook training data; missing or unparseable numeric cells remain NaN."""
    ...

def read_csv(path: str | PathLike[str], *, options: CsvOptions | None=None) -> list[list[str]]:
    """Use checked native inputs and return copied evidence for read_csv."""
    ...

def write_csv(path: str | PathLike[str], rows: Sequence[Sequence[str]], *, options: CsvOptions | None=None) -> None:
    """Use checked native inputs and return copied evidence for write_csv."""
    ...

def read_numeric_csv(path: str | PathLike[str], *, options: CsvOptions | None=None) -> list[list[float | None]]:
    """Use checked native inputs and return copied evidence for read_numeric_csv."""
    ...

def write_numeric_csv(path: str | PathLike[str], rows: Sequence[Sequence[float | None]], *, options: CsvOptions | None=None) -> None:
    """Use checked native inputs and return copied evidence for write_numeric_csv."""
    ...

def parse_spreadsheet_value(text: str, *, limits: LiteralLimits | None=None) -> SpreadsheetValue:
    """Use checked native inputs and return copied evidence for parse_spreadsheet_value."""
    ...

def format_spreadsheet_value(value: SpreadsheetValue, *, limits: LiteralLimits | None=None) -> str:
    """Use checked native inputs and return copied evidence for format_spreadsheet_value."""
    ...

def staged_output_files(destinations: Sequence[str | PathLike[str]], write: Callable[[list[str]], StagedOutputT], *, limits: OutputLimits | None=None) -> StagedOutputT:
    """Use checked native inputs and return copied evidence for staged_output_files."""
    ...

def scatter_svg(points: ArrayLike, *, labels: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for scatter_svg."""
    ...

def scatter_svg_colored(points: ArrayLike, colors: Sequence[Sequence[int]], *, categories: Sequence[ColorCategory] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for scatter_svg_colored."""
    ...

def history_svg(values: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for history_svg."""
    ...

def history_xy_svg(coordinates: ArrayLike, values: ArrayLike, *, order: Literal['strictly-increasing', 'nondecreasing']='strictly-increasing', line: HistoryLineName='line', options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for history_xy_svg."""
    ...

def intervals_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for intervals_svg."""
    ...

def boxes_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for boxes_svg."""
    ...

def heatmap_svg(x_edges: ArrayLike, y_edges: ArrayLike, values: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for heatmap_svg."""
    ...

def diagnostic_svg(series: Sequence[Series2d], *, bands: Sequence[Band2d] | None=None, references: Sequence[ReferenceLine] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for diagnostic_svg."""
    ...

def level_crossings_1d(x: ArrayLike, values: ArrayLike, level: float, *, limits: FieldLimits | None=None) -> list[float]:
    """Use checked native inputs and return copied evidence for level_crossings_1d."""
    ...

def contours_2d(x: ArrayLike, y: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
    """Use checked native inputs and return copied evidence for contours_2d."""
    ...

def isosurfaces_3d(x: ArrayLike, y: ArrayLike, z: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> IsosurfaceData:
    """Use checked native inputs and return copied evidence for isosurfaces_3d."""
    ...

def svg_grid(plots: Sequence[SvgPlot], columns: int) -> SvgPlot:
    """Use checked native inputs and return copied evidence for svg_grid."""
    ...

def scatter_matrix_svg(samples: ArrayLike, labels: Sequence[str], *, lower_triangle_only: bool=False, good: ArrayLike | None=None, box_lower: ArrayLike | None=None, box_upper: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for scatter_matrix_svg."""
    ...

def ellipse_svg(center: Sequence[float], radii: Sequence[float], *, rotation_degrees: float=0.0, segments: int=64, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for ellipse_svg."""
    ...

def population_svg(objectives: ArrayLike, x_objective: int, y_objective: int, *, ranks: Sequence[int] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for population_svg."""
    ...

def surrogate_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for surrogate_svg."""
    ...

def surrogate_residual_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for surrogate_residual_svg."""
def surrogate_calibration_svg(observed: ArrayLike, predicted: ArrayLike, standard_deviation: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for surrogate_calibration_svg."""
    ...

def box_history_svg(lower: ArrayLike, upper: ArrayLike, names: Sequence[str], *, coordinates: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for box_history_svg."""
    ...

def isosurface_scene(data: IsosurfaceData, *, opacity: float=0.6) -> Scene3d:
    """Use checked native inputs and return copied evidence for isosurface_scene."""
    ...

def ellipsoid_scene(center: ArrayLike, semi_axis_vectors: ArrayLike, *, latitude: int=16, longitude: int=32, limits: FieldLimits | None=None) -> Scene3d:
    """Use checked native inputs and return copied evidence for ellipsoid_scene."""
    ...

def truss_diagnostic_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, cross_section_areas: ArrayLike | None=None, element_response: ArrayLike | None=None, node_displacements: ArrayLike | None=None, style: TrussPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Use checked native inputs and return copied evidence for truss_diagnostic_svg."""
    ...

def read_xray_workbook(path: str | PathLike[str], evaluator_id: str, evaluator_version: str, *, limits: XRayResourceLimits | None=None, workbook_limits: WorkbookLimits | None=None) -> XRayDomain:
    """Read a bounded XLSX or ODS X-Ray workbook with explicit evaluator identity and version."""
    ...

def read_xray_diagnostic_archive(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive:
    """Use checked native inputs and return copied evidence for read_xray_diagnostic_archive."""
    ...

def finite_difference_gradient_and_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> tuple[FloatArray, FloatArray]:
    """Return bounded finite gradient and Hessian arrays from shared second-order probes."""
    ...

@final
class ClassificationPredicate:
    """Retain the response channel and inclusive limits that define classifier labels."""

    def __new__(cls, response: Literal['performance', 'physical_feasibility'], limits: ResponseLimits) -> ClassificationPredicate:
        """Normalize one response-limit rule for retained classifier labels."""
        ...

    def matches(self, other: ClassificationPredicate) -> bool:
        """Compare normalized response channels and scalar-broadcast limit vectors."""
        ...

    @property
    def response(self) -> Literal['performance', 'physical_feasibility']:
        """Return the response channel that supplies the classified measurements."""
        ...

    @property
    def limits(self) -> ResponseLimits:
        """Return an independent copy of the normalized inclusive limits."""
        ...

def with_gaussian_selection_loss(model: Surrogate, loss: Callable[[FloatArray, FloatArray], float], *, name: str='python_gaussian_selection_loss') -> Surrogate:
    """Copy a Gaussian model with a named finite loss for complete held-out single-output arrays."""
    ...

@final
class MmaSubproblemContext:
    """Own artificial-variable objective and constraint callbacks for a synchronous reciprocal-model solve."""

    def objective(self, variables: ArrayLike) -> FloatArray:
        """Return one complete reciprocal-model objective per supplied [design, artificial] variable row."""
        ...

    def constraints(self, variables: ArrayLike) -> FloatArray:
        """Return approximation-minus-artificial-variable residuals for each supplied variable row."""
        ...

@final
class CandidateSliceData:
    """Retain sampled candidate geometry for rendering without further membership calls."""

    @property
    def dimensions(self) -> list[int]:
        """Return original coordinate indices in displayed axis order."""
        ...

    @property
    def query_count(self) -> int:
        """Return the exact number of grid nodes submitted to membership classification."""
        ...

    @property
    def classification_batches(self) -> int:
        """Return the actual number of membership callback invocations."""
        ...

    @property
    def intervals(self) -> list[list[float]]:
        """Return closed inside intervals for a one-dimensional slice."""
        ...

    @property
    def filled_triangles(self) -> list[list[list[float]]]:
        """Return physical fill triangles for a two-dimensional sampled interpolant."""
        ...

    @property
    def vertices(self) -> list[list[float]]:
        """Return distinct physical vertices for a three-dimensional slice."""
        ...

    @property
    def faces(self) -> list[list[int]]:
        """Return zero-based triangle vertex indices for a three-dimensional slice."""
        ...

    @property
    def closed_surface(self) -> bool:
        """Return True when the faces form a closed surface with outward winding, checked exactly on the returned faces."""
        ...

    def svg(self, *, options: PlotOptions | None=None, camera: Camera3d | None=None, variable_names: Sequence[str] | None=None) -> SvgPlot:
        """Render retained geometry; camera settings apply to three-dimensional slices."""
        ...

def candidate_slice(bounds: DesignBox, plot_envelope: DesignBox, dimensions: Sequence[int], fixed_variables: ArrayLike, classifier: CandidateSliceClassifier, *, step_size: float | None=None, maximum_grid_points: int | None=2000000, membership_batch_size: int | None=10000, coarse_grid_stride: int | None=None) -> CandidateSliceData:
    """Sample one to three displayed coordinates within an explicit envelope under checked grid and batch limits.

    ``coarse_grid_stride=None`` classifies every grid node. A positive stride classifies every stride-th node first and
    refines only cells near a label change, so it queries fewer designs but can miss a feature smaller than a coarse cell.
    """
    ...

def ackley(points: ArrayLike, *, a: float=20.0, b: float=0.2, c: float=6.283185307179586) -> FloatArray:
    """Evaluate the Ackley benchmark on finite design rows with configurable finite coefficients."""
    ...

def branin(points: ArrayLike, *, a: float=1.0, b: float=0.12918450914398066, c: float=1.5915494309189535, r: float=6.0, s: float=10.0, t: float=0.039788735772973836) -> FloatArray:
    """Evaluate the Branin benchmark on finite two-coordinate rows with configurable finite coefficients."""
    ...

def default_candidate_count(n_dimensions: int) -> int:
    """Return the dimension-based positive random-pool count without allocating a candidate pool.

    The two-ray samplers divide this count by 85 (limit) or 84 (exploration) rows per ray, with a minimum of one ray.
    """
    ...

@final
class BatchCaseLimits:
    """Set common execution caps while preserving each batch case's declared options."""

    def __new__(cls, *, sample_count: int | None=None, maximum_iterations: int | None=None, maximum_function_evaluations: int | None=None) -> BatchCaseLimits:
        """Validate optional integer caps; sample counts are positive and other caps can be zero."""
        ...

    @property
    def sample_count(self) -> int | None:
        """Return the common maximum phase sample count when configured."""
        ...

    @property
    def maximum_iterations(self) -> int | None:
        """Return the cap on each resolved phase iteration count."""
        ...

    @property
    def maximum_function_evaluations(self) -> int | None:
        """Return the cap on each case's total model design-row budget."""
        ...

class CaseLimitsWarning(UserWarning):
    """Report changed executed settings or newly equalized cases after common limits apply."""
    ...

def enumerate_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> AssignmentEnumeration:
    """Enumerate every set partition under one optional budget of entered search states."""
    ...

def restricted_assignment_schemes(n_variants: Sequence[int], patterns_by_component: Sequence[Sequence[Sequence[bool]]], *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> RestrictedAssignmentEnumeration:
    """Enumerate allowed complete sharing groups under one optional admitted-state budget."""
    ...

# Region geometry descriptions and point hulls of the wave-1 binding exposure (part 2b).
from .contracts import UncertaintyCandidateSampler
from .contracts import ConvexHullFacets, FacetMembershipOptions, FacetReferences, GeometryDescription, InwardHullFacets, LinearProgrammingMembership, LinearProgrammingMembershipOptions, MultiFidelityEvaluationMetadata, PlanarHullEvidence, StartBatchRowMetadata

def describe_geometry(region: CandidateRegion, *, geometry: GeometryWorkPolicy | None=None) -> GeometryDescription:
    """Return the normalized description of a region that the geometry comparisons use."""
    ...

def compute_convex_hull(points: ArrayLike, *, geometry: GeometryWorkPolicy | None=None) -> ConvexHullFacets:
    """Return the zero-based facet row indices and the measure of the convex hull of finite point rows."""
    ...

def find_facet_reference_point_normal(facet_vertices: ArrayLike, facet_indices: ArrayLike, *, face_point_preference: Literal['center', 'vertex']='center') -> FacetReferences:
    """Return one reference point and one unit normal of arbitrary sign per supplied facet."""
    ...

def find_convex_hull_facet_normal_inside(points: ArrayLike, *, face_point_preference: Literal['center', 'vertex']='center', geometry: GeometryWorkPolicy | None=None) -> InwardHullFacets:
    """Return the hull facets with reference points (centers or first vertices), inward unit normals, the measure, and the outward plane shifts."""
    ...

def is_in_convex_hull_with_facet_normal(facet_points: ArrayLike, inward_normals: ArrayLike, query_points: ArrayLike, *, options: FacetMembershipOptions | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> RegionClassification:
    """Classify query rows against inward facet planes; optional scorers replace the built-in variant score."""
    ...

def is_in_convex_hull_linear_programming(hull_points: ArrayLike, query_points: ArrayLike, *, options: LinearProgrammingMembershipOptions | None=None, geometry: GeometryWorkPolicy | None=None) -> LinearProgrammingMembership:
    """Classify query rows by one feasibility linear program per row over the hull points."""
    ...

__all__ += ['describe_geometry', 'compute_convex_hull', 'find_facet_reference_point_normal', 'find_convex_hull_facet_normal_inside', 'is_in_convex_hull_with_facet_normal', 'is_in_convex_hull_linear_programming']

# Point-optimization figures: result views, progress views, objective landscapes, and animation writers.
from .contracts import ConstraintRecord, ConstraintSlice, DesignVariableSummaryPlotOptions, FrameSequence, GifSummary, GradientArrow, GradientStep, HistoryRendererName, LandscapeObjective, LineSearchTrial, PairContour, ParetoArchivePlotOptions, PointResultFigure, PointResultLandscape, PointResultPlotOptions, PopulationFrame, ScalarizedObjectivePlotOptions

POPULATION_MATRIX_VARIABLES: int
FRAME_MANIFEST_FILE: str
FRAME_SEQUENCE_SCHEMA: str

@final
class LandscapeGrid:
    """Hold a scalar landscape on a grid of two design coordinates; `+inf` marks an unavailable value."""

    def __new__(cls, first: int, second: int, x: ArrayLike, y: ArrayLike, values: ArrayLike) -> LandscapeGrid:
        """Validate and keep a caller grid with values of shape [len(y), len(x)]."""
        ...

    @property
    def first(self) -> int:
        """Return the zero-based design coordinate along x (the grid columns)."""
        ...

    @property
    def second(self) -> int:
        """Return the zero-based design coordinate along y (the grid rows)."""
        ...

    @property
    def x(self) -> FloatArray:
        """Return a copy of the nodes of coordinate first."""
        ...

    @property
    def y(self) -> FloatArray:
        """Return a copy of the nodes of coordinate second."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return a copy of the values of shape [len(y), len(x)]."""
        ...

    @property
    def unavailable_points(self) -> int:
        """Return the number of unavailable values (+inf)."""
        ...

    def quantile_levels(self, count: int) -> list[float] | None:
        """Return contour levels at interior value quantiles of the finite values, or None."""
        ...

    def contours(self, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
        """Return the contours of the finite part of the landscape; cells with an unavailable corner are omitted."""
        ...

def point_optimization_results_svg(iterations: ArrayLike, designs: ArrayLike, objective_values: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, feasible: Sequence[bool | None] | None=None, landscape: PointResultLandscape | None=None, gradient: GradientArrow | None=None, style: PointResultPlotOptions | None=None, options: PlotOptions | None=None) -> PointResultFigure:
    """Draw the result dashboard of one point-optimization run from its retained history."""
    ...

def pareto_archive_svg(pareto_designs: ArrayLike, pareto_objectives: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, final_population_objectives: ArrayLike | None=None, style: ParetoArchivePlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the Pareto front and the archive designs of a multiobjective run."""
    ...

def scalarized_objectives_svg(iterations: ArrayLike, base_objectives: ArrayLike, scalar_objectives: ArrayLike, *, style: ScalarizedObjectivePlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the raw objective histories and their projections colored by the recorded scalar."""
    ...

def design_variable_summaries_svg(iterations: ArrayLike, designs: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, style: DesignVariableSummaryPlotOptions | None=None, options: PlotOptions | None=None) -> list[SvgPlot]:
    """Draw one three-panel summary figure per design variable."""
    ...

def design_limits(lower: float, upper: float, history: ArrayLike, use_design_space_limits: bool) -> tuple[float, float]:
    """Return finite display limits of one design coordinate from its bounds and its recorded values."""
    ...

def objective_progress_pairs(dimension: int, *, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None) -> tuple[list[list[int]], int]:
    """Return the shown coordinate pairs of the objective progress view and the number of available pairs."""
    ...

def population_matrix_pairs(dimension: int, selected_variables: Sequence[int] | None=None) -> list[list[int]]:
    """Return the zero-based [across, up] pairs of the lower-triangle population matrix in panel order."""
    ...

def objective_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, populations: Sequence[ArrayLike] | None=None, contours: Sequence[PairContour] | None=None, frame: int | None=None, algorithm: str | None=None, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None, include_legend: bool=True, include_arrow: bool=True, arrow_scale: float=0.01, line_type: HistoryRendererName='line', variable_names: Sequence[str] | None=None, use_design_space_as_axis_limits: bool=True, background_label: str='objective', options: PlotOptions | None=None) -> SvgPlot:
    """Draw the pair panels with the path and the objective history of a point-optimization run."""
    ...

def gradient_progress_svg(initial_point: ArrayLike, steps: Sequence[GradientStep], lower: ArrayLike, upper: ArrayLike, *, contour: ContourData | None=None, frame: int | None=None, optimization_method: str='Conjugate gradient', design_variable_names: Sequence[str] | None=None, arrow_scale: float | None=None, use_design_space_as_axis_limits: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the gradient and search-direction progress of a two- or three-variable gradient run."""
    ...

def line_search_progress_svg(trials: Sequence[LineSearchTrial], *, iteration: int, search_step_size: float, design_step_size: float, converged: bool, selected_objective_value: float, curve: ArrayLike | None=None, frame: int | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the trials of one line search and the step that the solver record retained."""
    ...

def line_search_curve_step_sizes(trials: Sequence[LineSearchTrial], *, search_step_size: float, discretization: int) -> list[float]:
    """Return the equally spaced step sizes of the reference curve of the line-search view."""
    ...

def constraint_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, records: Sequence[ConstraintRecord], lower: ArrayLike, upper: ArrayLike, *, tolerance: float | None=None, contour: ContourData | None=None, constraints: ConstraintSlice | None=None, frame: int | None=None, optimization_method: str | None=None, design_variable_names: Sequence[str] | None=None, arrow_scale: float=0.01, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, background_label: str='objective', options: PlotOptions | None=None) -> SvgPlot:
    """Draw the design panel, the objective history, and the largest constraint violation of a constrained run."""
    ...

def population_progress_svg(frames: Sequence[PopulationFrame], initial_population: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, method: str='Population', contour: ContourData | None=None, frame: int | None=None, selected_variables: Sequence[int] | None=None, variable_names: Sequence[str] | None=None, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the generations of a population method as a lower-triangle matrix of pair panels."""
    ...

def check_landscape_budget(pair_count: int, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> int:
    """Return the grid points of a view after the cap check, before any evaluation."""
    ...

def objective_landscape(fixed_design: ArrayLike, first: int, second: int, x_limits: tuple[float, float], y_limits: tuple[float, float], lower: ArrayLike, upper: ArrayLike, objective: LandscapeObjective, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> LandscapeGrid:
    """Evaluate a scalar on the slice of a fixed design that varies two coordinates over a grid."""
    ...

def write_frame_sequence(parent: str | PathLike[str], name: str, plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, initial_frame: int | None=None, selected_frames: Sequence[int] | None=None, slider_label: str='frame', title: str='') -> FrameSequence:
    """Write SVG frames as one numbered sequence folder with a manifest."""
    ...

def write_gif(path: str | PathLike[str], plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, frame_delay_milliseconds: float | None=None, loop_count: int=0, comment: str | None=None, scale: float=1.0, quantization_speed: int=10, workers: int | None=None) -> GifSummary:
    """Write SVG frames as one GIF file."""
    ...

__all__ += ['POPULATION_MATRIX_VARIABLES', 'FRAME_MANIFEST_FILE', 'FRAME_SEQUENCE_SCHEMA', 'LandscapeGrid', 'point_optimization_results_svg', 'pareto_archive_svg', 'scalarized_objectives_svg', 'design_variable_summaries_svg', 'design_limits', 'objective_progress_pairs', 'population_matrix_pairs', 'objective_progress_svg', 'gradient_progress_svg', 'line_search_progress_svg', 'line_search_curve_step_sizes', 'constraint_progress_svg', 'population_progress_svg', 'check_landscape_budget', 'objective_landscape', 'write_frame_sequence', 'write_gif']

# Convex hull figures, palettes, azimuth turns, truss structure figures, and component figures.
from .contracts import AzimuthRotationFrame, AzimuthRotationOptions, ComponentPlotOptions, PaletteRequest, RotationGifOptions, TolPaletteName, TrussStructureOptions

def convex_hull_svg(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the supplied facets of a one- or two-coordinate convex hull without computing or repairing it."""
    ...

def convex_hull_scene(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike) -> Scene3d:
    """Convert the supplied triangular facets of a three-coordinate convex hull to a translucent scene."""
    ...

def color_palette_ibm(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    """Return IBM palette colors as rows of red, green, and blue in [0, 1]."""
    ...

def color_palette_okabe_ito(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    """Return Okabe-Ito palette colors as rows of red, green, and blue in [0, 1]."""
    ...

def color_palette_tol(index: PaletteRequest | Sequence[PaletteRequest] | None=None, palette_type: TolPaletteName='bright') -> FloatArray:
    """Return Paul Tol palette colors as rows of red, green, and blue in [0, 1]; indices wrap cyclically."""
    ...

def azimuth_rotation_frame_count(rotation: AzimuthRotationOptions | None=None) -> int:
    """Return the number of frames of one azimuth turn."""
    ...

def azimuth_rotation_frame(scene: Scene3d, camera: Camera3d | None, frame: int, *, rotation: AzimuthRotationOptions | None=None, options: PlotOptions | None=None) -> AzimuthRotationFrame:
    """Render one frame of a full azimuth turn of a scene with the scale and size shared by every frame."""
    ...

def azimuth_rotation_gif(scene: Scene3d, camera: Camera3d | None, path: str | PathLike[str], *, rotation: AzimuthRotationOptions | None=None, options: PlotOptions | None=None, gif_options: RotationGifOptions | None=None) -> GifSummary:
    """Write one full azimuth turn of a scene as a looping GIF file."""
    ...

def truss_structure_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, node_forces: ArrayLike | None=None, prescribed_displacements: ArrayLike | None=None, cross_section_areas: ArrayLike | None=None, initial_design: ArrayLike | None=None, initial_displacements: ArrayLike | None=None, optimized_design: ArrayLike | None=None, optimized_displacements: ArrayLike | None=None, sample_designs: ArrayLike | None=None, sample_displacements: ArrayLike | None=None, style: TrussStructureOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the initial, optimized, and sampled trusses with the support wall, loads, supports, and legend."""
    ...

def component_boxes_svg(lower: ArrayLike, upper: ArrayLike, component_indices: Sequence[Sequence[int]], *, variable_names: Sequence[str] | None=None, style: ComponentPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the box of each component in that component's own coordinates."""
    ...

def component_regions_svg(slices: Sequence[CandidateSliceData], *, variable_names: Sequence[Sequence[str]] | None=None, style: ComponentPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the candidate region of each component in that component's own coordinates."""
    ...

def movable_node_positions(designs: ArrayLike, definition: TrussApplicationDefinition) -> FloatArray:
    """Return one complete node geometry per design of a movable-node truss, shape (n_samples, n_nodes, n_dimensions)."""
    ...

__all__ += ['convex_hull_svg', 'convex_hull_scene', 'color_palette_ibm', 'color_palette_okabe_ito', 'color_palette_tol', 'azimuth_rotation_frame_count', 'azimuth_rotation_frame', 'azimuth_rotation_gif', 'truss_structure_svg', 'component_boxes_svg', 'component_regions_svg', 'movable_node_positions']

# SSO run-history views, region-state evolution, box scenes, styled projections, and batch figures.
from .contracts import BatchFigureRun, BatchMeasureScale, BatchViewOptions, BoxSceneStyle, EvolutionLegend, EvolutionPanel, NamedPlot, ProjectionData, ProjectionStyle, SensitivityView, SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SsoRunHistory

def sso_metric_views(history: SsoRunHistory, *, options: SsoMetricOptions | None=None) -> list[NamedPlot]:
    """Draw the single-run views of one SSO run history; a view without recorded evidence is left out."""
    ...

def sso_comparison_views(box_runs: Sequence[SsoComparisonRun], component_runs: Sequence[SsoComparisonRun], *, options: SsoComparisonOptions | None=None) -> list[NamedPlot]:
    """Draw the comparison views of several box and component run histories with one style per run."""
    ...

def component_evolution_svg(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the supplied region states and classified samples of one component in one iteration, one or two coordinates."""
    ...

def component_evolution_scene(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None) -> Scene3d:
    """Build the 3D scene of one region-state evolution panel of three coordinates."""
    ...

def box_scene(lower: ArrayLike, upper: ArrayLike, *, dimensions: Sequence[int] | None=None, style: BoxSceneStyle | None=None) -> Scene3d:
    """Build the scene of a three-dimensional box: twelve edges and, with alpha above zero, six faces."""
    ...

def projection_svg(data: ProjectionData, *, style: ProjectionStyle | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw one projection pair as layered markers with interval guides and the solution box."""
    ...

def batch_measure_scale_relative(normalization: float, source: str) -> BatchMeasureScale:
    """Return the measure scale of a component batch whose measures are divided by a box measure."""
    ...

def batch_comparison_svgs(runs: Sequence[BatchFigureRun], *, box_run: SsoRunHistory | None=None, scale: BatchMeasureScale | None=None, options: BatchViewOptions | None=None) -> list[NamedPlot]:
    """Draw the batch comparison views of several runs and an optional box run."""
    ...

def batch_sensitivity_svg(view: SensitivityView, *, scale: BatchMeasureScale | None=None, options: BatchViewOptions | None=None) -> SvgPlot:
    """Draw the one-option sensitivity view of one selection."""
    ...

def export_component(name: str) -> str:
    """Return a case ID or option name as one portable, distinct folder name."""
    ...

def identifier(text: str) -> str:
    """Return a case ID or option name as figure text that reads as typed."""
    ...

__all__ += ['sso_metric_views', 'sso_comparison_views', 'component_evolution_svg', 'component_evolution_scene', 'box_scene', 'projection_svg', 'batch_measure_scale_relative', 'batch_comparison_svgs', 'batch_sensitivity_svg', 'export_component', 'identifier']


# Population stage views, Bayesian progress figures, and surrogate figures.
from .contracts import BayesianAcquisitionKind, BayesianFrame, BayesianHistory, ClassLabel, CrossValidationPlotOptions, ObjectiveGrid, PopulationStageData, PopulationStageHistory, PopulationStageOptions, ProgressFigure, ProgressHistory, ProgressPlotOptions, RegressionMetricsView, SectionPlotOptions, SectionPredictor

MAX_STAGE_PAIR_ROWS: int
MAX_SWARM_PANELS: int
MAX_CONNECTED_GROUPS: int
STACK_TOLERANCE: float

def population_stage_data(history: PopulationStageHistory, *, frame: int | None=None, contour: ObjectiveGrid | None=None, style: PopulationStageOptions | None=None) -> PopulationStageData:
    """Return the geometry of one population stage view: the numbers that population_stage_svg draws."""
    ...

def population_stage_svg(history: PopulationStageHistory, *, frame: int | None=None, contour: ObjectiveGrid | None=None, style: PopulationStageOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw one population stage view; frame=None is the static view of the last record and frame=k one animation frame."""
    ...

def bayesian_frame_svg(frame: BayesianFrame, *, include_legend: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    """Draw one Bayesian progress frame: the prediction with its 95 % band above and the acquisition below."""
    ...

def bayesian_history_svg(history: BayesianHistory, *, include_legend: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    """Draw the best objective and the largest acquisition value of each retained iteration of a Bayesian run."""
    ...

def bayesian_history_objective_points(history: BayesianHistory) -> FloatArray:
    """Return the [iteration, best objective] points of the history view, the initial value first (NaN for None)."""
    ...

def bayesian_history_acquisition_points(history: BayesianHistory) -> FloatArray:
    """Return the [iteration, largest predicted improvement] points of the history view (NaN without scores)."""
    ...

def bayesian_history_acquisition_series(history: BayesianHistory) -> list[tuple[BayesianAcquisitionKind, FloatArray]]:
    """Return the [iteration, largest score] points of each score kind present, in the kind order of the history view."""
    ...

def bayesian_history_segments(points: ArrayLike) -> list[list[int]]:
    """Return the runs of finite rows with consecutive iteration numbers that the history view joins by lines."""
    ...

def bayesian_history_objective_axis_is_logarithmic(history: BayesianHistory) -> bool:
    """Return whether the best-objective panel of the history view uses a logarithmic axis."""
    ...

def surrogate_sections_svg(training_designs: ArrayLike, training_measures: ArrayLike, predict: SectionPredictor, *, options: SectionPlotOptions | None=None) -> SvgPlot:
    """Draw one-variable sections of a model through the mean of its training designs."""
    ...

def top_down_iteration_progress_svg(history: ProgressHistory, *, options: ProgressPlotOptions | None=None) -> list[ProgressFigure]:
    """Draw one top-down learning progress figure per selected measure and selected round."""
    ...

def cross_validation_svg(true_measures: ArrayLike, predictions: ArrayLike, fold_index: Sequence[int], metrics: RegressionMetricsView | RegressionMetrics, fold_metrics: Sequence[RegressionMetricsView | RegressionMetrics | None], *, options: CrossValidationPlotOptions | None=None) -> SvgPlot:
    """Compare held-out predictions with observations, pooled or with one panel per fold and measure."""
    ...

def classifier_training_svg(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    """Draw two-column classifier training designs as the accepted group, the rejected group, and support-vector rings."""
    ...

def classifier_training_scene(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None) -> Scene3d:
    """Convert three-column classifier training designs into a scene with the two groups and the support vectors."""
    ...

__all__ += ['MAX_STAGE_PAIR_ROWS', 'MAX_SWARM_PANELS', 'MAX_CONNECTED_GROUPS', 'STACK_TOLERANCE', 'population_stage_data', 'population_stage_svg', 'bayesian_frame_svg', 'bayesian_history_svg', 'bayesian_history_objective_points', 'bayesian_history_acquisition_points', 'bayesian_history_acquisition_series', 'bayesian_history_segments', 'bayesian_history_objective_axis_is_logarithmic', 'surrogate_sections_svg', 'top_down_iteration_progress_svg', 'cross_validation_svg', 'classifier_training_svg', 'classifier_training_scene']


# Boundary-band selection of the training designs near a requirement limit.
from .contracts import BoundaryBandSelection

def select_boundary_band(deficits: ArrayLike, *, band: float=0.1, minimum_count: int=20) -> BoundaryBandSelection:
    """Select the designs whose absolute deficit lies in an inclusive band, widened to the minimum count nearest to a limit."""
    ...

__all__ += ['select_boundary_band']
