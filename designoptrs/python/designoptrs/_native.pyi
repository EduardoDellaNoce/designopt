"""Type stubs of the native DesignOptRs extension; `help()` on each object gives the full contract."""
from typing import Literal, Sequence, final, Callable, Generator, NotRequired, TypeAlias, Generic, Mapping, Self, overload
from pathlib import Path
from os import PathLike
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .contracts import TruncatedNewtonOptions, TruncatedNewtonIteration, TruncatedNewtonResult, SpectralProjectedGradientOptions, SpectralProjectedGradientIteration, SpectralProjectedGradientResult, ProximalGradientOptions, ProximalGradientIteration, ProximalGradientResult, StochasticGradientOptions, StochasticGradientIteration, StochasticGradientResult, FeasibleDirectionsOptions, GradientProjectionOptions, InteriorPointOptions, TrustRegionSqpOptions, FilterSqpOptions, ReducedHessianSqpOptions, GeneralizedReducedGradientOptions, CobyqaOptions, QuadraticInteriorPointOptions, AdmmOptions, BrentOptions, BrentSearchResult, PowellConjugateDirectionsOptions, PowellConjugateDirectionsIteration, PowellConjugateDirectionsResult, SubplexOptions, SubplexIteration, SubplexResult, DividingRectanglesOptions, DividingRectanglesIteration, DividingRectanglesResult, SimulatedAnnealingOptions, SimulatedAnnealingIteration, SimulatedAnnealingResult, StogoOptions, StogoIteration, StogoResult, BasinHoppingOptions, BasinHoppingIteration, BasinHoppingResult, MultistartOptions, MultistartIteration, MultistartResult, SimplicialHomologyOptions, SimplicialHomologyIteration, SimplicialHomologyResult, RadialBasisOptimizationOptions, RadialBasisIteration, RadialBasisResult, TreeParzenEstimatorOptions, TreeParzenEstimatorIteration, TreeParzenEstimatorResult, RandomForestOptions, RandomForestIteration, RandomForestResult, SuccessiveHalvingOptions, SuccessiveHalvingIteration, SuccessiveHalvingResult, MultiobjectiveBayesianOptions, MultiobjectiveBayesianIteration, MultiobjectiveBayesianResult, StrengthParetoEvolutionOptions, StrengthParetoEvolutionIteration, StrengthParetoEvolutionResult, HypervolumeEvolutionOptions, HypervolumeEvolutionIteration, HypervolumeEvolutionResult, DecompositionEvolutionOptions, DecompositionEvolutionIteration, DecompositionEvolutionResult, ScalarizedParetoFrontOptions, ScalarizedEvaluation, ScalarizedParetoIteration, ScalarizedParetoFrontResult, CobylaOptions, CobylaIteration, CobylaResult, UobyqaOptions, UobyqaIteration, UobyqaResult, NewuoaOptions, NewuoaIteration, NewuoaResult, BobyqaOptions, BobyqaIteration, BobyqaResult, LincoaOptions, LincoaIteration, LincoaResult, ImplicitFilteringOptions, ImplicitFilteringIteration, ImplicitFilteringResult, TrustRegionReflectiveOptions, TrustRegionReflectiveIteration, DogboxOptions, DogboxIteration, LinearLeastSquaresOptions, LinearLeastSquaresIteration, LinearLeastSquaresResult, EquationResult, PowellHybridOptions, PowellHybridIteration, BroydenOptions, BroydenIteration
from .contracts import ConicInteriorPointOptions, ConicInteriorPointIteration, ConicProgrammingResult, BranchAndBoundOptions, BranchAndBoundIteration, BranchAndBoundResult
from .contracts import NonlinearBranchAndBoundOptions, OuterApproximationOptions, SpatialBranchAndBoundOptions, NonlinearBranchAndBoundIteration, OuterApproximationIteration, SpatialBranchAndBoundIteration, NonlinearBranchAndBoundResult, OuterApproximationResult, SpatialBranchAndBoundResult
from .contracts import ProgramIteration, BfgsUpdateRecord, CoordinateControl, FloatArray, BoolArray, BoxMeasure, BoxOptimizationResult, BoxProgress, BoxSsoOptions, DesignEvaluator, Gradient, LimitedMemoryBfgsOptions, Objective, VectorizedObjective, PointOptimizationResult, PointProgress, TrimOptions, TrimResult, BatchModel, BottomUpMapping, DeficitConversionOptions, DifferentiationOptions, DifferentiationResult, IntegrationOptions, IntegrationResult, MappingDiagnostics, Ode, OdeWithOutputs, FilterOptions, FilterResult, PatternProgress, PatternSearchOptions, PatternSearchResult, RegionCriterion, SamplingResult, TrussResult, SurrogateFitDiagnostics, SurrogateKind, SurrogateOptions, TrainingData, ActiveSetOptions, ConjugacyCallback, ConvergenceCallback, GradientMethod, GradientOptimizationResult, GradientProgress, Hessian, LinearConstraintsOptions, LocalOptions, ModifiedNewtonOptions, QuasiNewtonOptions, ProgramResult, SimplexOptions, ConstrainedMethod, PenaltyOptions, ConstrainedOptimizationResult, ConstrainedProgress, ConstraintCallback, DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationMethod, PopulationProgress, PopulationResult, XRayEvaluator, XRayProjectionResult, XRayWorkPlan, XRayStoredBoxResult, ClassifierKind, ClassifierOptions, ClassifierFitDiagnostics, ClassificationPrediction, ScalarizationOptions, ScalarizationResult, GoldenSectionOptions, BacktrackingOptions, ScalarLineSearchIteration, ScalarLineSearchResult, CustomLineSearchSelection, CustomLineSearch, SlpOptions, SqpOptions, FiniteDifferenceHessianOptions, DampedBfgsHessianOptions, MovingAsymptotesOptions, FeasibleStartOptions, CustomInnerResult, FeasibleStartResult, CovarianceMatrixAdaptationOptions, BruteForceOptions, ParetoSearchOptions, MultiobjectivePopulation, ParetoIteration, ParetoResult, BooleanArray, CountSchedule, RegionDefinition, RegionClassification, GeometryWorkPolicy, RegionSamplingOptions, HitAndRunOptions, RegionSamplingRecord, RegionSamplingResult, MeasureOptions, MeasureEstimate, PlanarTrimmingOptions, CornerTrimmingOptions, DesignLabels, RandomProvenance, ComponentTrimmingOptions, ComponentSsoOptions, ComponentCutRecord, ComponentTrimResult, ComponentTrimData, ComponentLeannessResult, ComponentGeometryEvidence, FinalizationTimings, SsoOperationSummary, ChaChaGeneratorState, TrimmingTimings, ComponentIterationRecord, ComponentOptimizationResult, RegressionKernel, GaussianCovariance, GaussianTrend, NonlinearResponse, NonlinearJacobian, KernelRidgeOptions, SupportVectorRegressionOptions, RegressionTreeOptions, EnsembleTreeOptions, NeuralNetworkOptions, NonlinearOptions, StepwiseLinearOptions, KernelRidgeFitDiagnostics, TreeFitDiagnostics, EnsembleFitDiagnostics, SupportVectorOutputDiagnostics, SupportVectorFitDiagnostics, NeuralTrainingStep, NeuralFitDiagnostics, NonlinearOutputDiagnostics, NonlinearFitDiagnostics, StepwiseTrial, StepwiseOutputDiagnostics, StepwiseFitDiagnostics, GaussianNativeCallbackName, GaussianComponentProvenance, GaussianProcessProvenance, GaussianProvenance, OptimizationDirection, BatchAcquisition, AcquisitionOptimizerOptions, AcquisitionOptimizationResult, CandidateSelection, RegressionMetrics, CrossValidationOptions, CrossValidationFold, CrossValidationResult, ModelSelectionOptions, ModelSelectionScore, ModelSelectionResult, ResponseEvaluator, LearningAcquisition, LearningStrategy, LearningStopReason, LearningRunOptions, PredictedRegion, ActiveLearningOptions, ClassifierActiveLearningOptions, EffectiveLearningRunOptions, EffectiveClassifierLearningOptions, LearningIteration, ActiveLearningResult, ClassifierLearningIteration, ClassifierActiveLearningResult, OptimizationStatus, AugmentedLagrangianOptions, ScorerCallbacks, PerformanceScorerCallbacks, MinkowskiParameters, MinkowskiMetric, StandardizedParameters, StandardizedMetric, MahalanobisParameters, MahalanobisMetric, DistanceMetric, SuppliedDistance, PooledDistanceParameters, PooledDistance, CompensationDistancePolicy, NearestNeighborParameters, NearestNeighborPath, CompensationPathPolicy, CompensationScoring, CompensationRetention, CompensationOptions, MultiFidelityDiagnostics, CompensationSearchResult, CompensationSolverEvidence, CompensationSampleDiagnostics, CompensationBaseEvaluationRecord, CompensationDiagnostics, UncertaintyValidationStatus, FrozenConversionPolicy, UncertaintyThresholdResult, UncertaintyScoreSearchOptions, UncertaintyValidationIteration, UncertaintyScoreSearchResult, RayStartSelector, RayDirectionSampler, DesignBoxSampler, SamplingDistanceOptions, LineSearchSamplingOptions, RegionalPoolOptions, SamplingTarget, SamplingRayIteration, SamplingRayResult, TwoRaySamplingEvidence, LineSearchSamplingDiagnostics, LineSearchSamplingResult, EffectiveRegionalPoolOptions, RegionalSamplingDiagnostics, RegionalSamplingResult, BoxIteration, DeficitScoringOptions, PopulationIteration, AssignmentGeneticOptions, BoxBatchCase, BoxBatchOutput, BoxBatchRun, BoxGrouping, BoxIterationMetrics, BoxRunMetrics, CommonDesignOptions, CommonDesignResult, CommonalityEntry, CommonalityValidationResult, ComponentBatchCase, ComponentBatchOutput, ComponentBatchRun, ComponentIterationMetrics, ComponentRunMetrics, ConstraintToleranceEvidence, ContinuousOptimizerOutput, ContinuousSearchOptions, ContinuousSearchResult, CornerCutData, CornerCutTag, DescriptiveStatistics, DirectSamplingOptions, DomainPopulationOptions, EffectiveAcquisitionOptimizerOptions, EffectiveOptimalSamplingOptions, FamilyAssignmentSearch, FamilyDiagnostics, FamilyOptimizationCandidate, FamilyOptimizationOptions, FamilyOptimizationResult, FamilyTermination, FamilyTrial, FastForwardDiagnostics, FeasibleParetoCandidate, FeasibleParetoIteration, FeasibleParetoResult, FeasiblePopulationCandidate, FeasiblePopulationIteration, FeasiblePopulationResult, FiniteDifferenceCoefficientResult, GeneticAssignmentSearch, GeneticOperators, GroupingOptions, GroupingResult, LiteralBatchCase, OptimalSamplingDiagnostics, OptimalSamplingOptions, OptimalSamplingResult, ParetoViolationTies, PhysicalCandidateEvidence, PlanarCutData, PlanarCutTag, PopulationConvergenceState, PopulationDomainEvidence, PopulationFeasibilityOptions, PopulationSampler, RandomGroupingOptions, RegionGeometryEvidence, SamplingAcquisition, SamplingOptimizationIteration, SamplingOptimizationQuery, SamplingOptimizationReport, SamplingOptimizationTrial, SamplingOptimizer, ScalarDomainMethod, ScoreThreshold, SearchOutcome, SignalDerivativeResult, StencilAdapter, StencilDerivativeResult, StencilModel, StencilOptions, TrimmingProposal, AffineCoefficientRecovery, CallbackProgramOptions, CoefficientEvaluation, CoefficientEvaluationCounts, CoefficientFunction, CoefficientProbeOptions, CoefficientRecoveryEvidence, CoefficientValidationEvidence, LinearCallbackProgramResult, LinearProgramRecovery, ProgramBoundsInput, ProgramValidationEvidence, QuadraticCallbackProgramResult, QuadraticCoefficientRecovery, QuadraticProgramRecovery, SurrogateCallback, SurrogateCallbackFactory, SurrogateTemplate, GaussNewtonOptions, LeastSquaresIteration, LeastSquaresOptions, LeastSquaresResult, LeastSquaresTrial, LevenbergMarquardtOptions, NelderMeadIteration, NelderMeadOptions, NelderMeadResult, NelderMeadTrial, TrustRegionIteration, TrustRegionOptions, TrustRegionResult, TrussEvaluationDiagnostics, TrussMappingResult, ArchiveLimits, Band2d, Camera3d, Color, ColorCategory, ConstrainedCallbacks, ConstrainedIteration, ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions, ConstrainedPatternSearchResult, ConstrainedPollEvaluation, ConstraintJacobianProvider, ContourSegment, CoordinateOrder, CountedInnerOptimizer, CsvOptions, CustomInnerSelection, DistanceOptions, FieldLimits, Label3d, SceneLegendEntry, LevelTriangle, Line3d, LinearConstraintsEvidence, LiteralLimits, MetadataScalar, OutputLimits, FigureOptions, AxesOptions, Point3d, ReferenceLine, ScalarDerivativeProvider, SceneDefinition, Series2d, SpreadsheetKind, Triangle3d, TrussPlotOptions, HistoryLineName, WorkbookCellKind, WorkbookLimits, WorkbookModelData, ZipLimits, BoxRegionSamplingOptions, BoxRegionSamplingResult, ClassificationEvaluationArrays, ClassificationMetrics, ConfusionMatrix, ContinuousMappingOptions, ContinuousMappingSetup, CoreHitAndRunHistory, CoreHitAndRunOptions, CoreHitAndRunResult, CoreHitAndRunTransition, DesignSpaceGridData, DynamicWorkEvidence, EffectiveLearningSnapshotOptions, EffectiveLearningWorkflowOptions, FixedVariableDesignData, FunctionalCurveHandle, FunctionalModel, InterpolatorFactory, LatinCandidateDiagnostics, LatinCoordinateDescentOptions, LatinHypercubeOptions, LatinHypercubeResult, LearningFitStage, LearningPredictionWork, LearningSamplingEvidence, LearningSnapshotOptions, LearningWorkflowCallbacks, LearningWorkflowIteration, LearningWorkflowOptions, LearningWorkflowResult, LearningWorkflowSelection, LearningWorkflowSnapshot, LearningWorkflowStrategyOptions, MetadataT, AnalyticalScore, AnalyticalSnapshotCallback, CallableMappingMetadata, DynamicGeometryEvidence, DynamicProviderProposal, DynamicRegionOperations, DynamicRegionProvider, DynamicRegionSnapshot, DynamicSubsetEvidence, DynamicTrimmingProposal, FamilyOptimizer, FamilyOptimizerReport, FamilyOptimizerRequest, FeasibilityT, ModelSelectionLoss, OutputT, PerformanceT, PreparedFamilyAssignment, RegionCapabilities, RegionDescriptor, RegionJson, RegionMetadataData, RegionMetadataOnly, RegionRegistryRestore, RegionSnapshotCallback, SnapshotRegionProvider, SurrogateMappingMetadata, SystemT, ValidationSplit, GaussianHyperparameterTermination, EffectiveLloydOptions, LatinLloydOptimization, LloydGeometryDiagnostics, LloydIteration, LloydOptions, LloydResult, LloydTermination, LloydWork, BoundarySelectionOptions, BoundarySelectionResult, DistancePathResult, EffectiveGaussianCovarianceSolution, GaussianCallbackOptimizerProvenance, GaussianCovarianceOptimizer, GaussianCovarianceOptimizerDiagnostics, GaussianCovarianceOptimizerProvenance, GaussianCovarianceOptimizerTrial, GaussianCovarianceProblem, GaussianCovarianceSolution, GaussianLogCoordinate, PointDistanceOptions, RegionDistanceOptions, RegionIndexArray, RegionLineSearchHistory, RegionLineSearchOptions, RegionLineSearchResult, RegionMetricSource, SelectMaxDistanceResult, GaussianProcessFitDiagnostics, BayesianBatchOptimizer, BayesianOptimizationBatch, BayesianOptimizationReport, BayesianOutputSelection, BayesianWorkflowCallbacks, BayesianWorkflowIteration, BayesianWorkflowOptions, BayesianWorkflowResult, EffectiveBayesianWorkflowOptions, MappingLearningCallbacks, MappingLearningEvaluationRecord, MappingLearningEvent, MappingLearningResult, StagedOutputT, ClassifierBoundaryDiagnostics, ClassifierBoundaryOptions, ClassifierMappingLearningEvent, ClassifierMappingLearningResult, ClassifierWorkflowCallbacks, ClassifierWorkflowIteration, ClassifierWorkflowResult, ClassifierWorkflowSnapshot, XRayConfigurationStamp, XRayConfigurationStatus, XRayEvaluatorFactory, XRayInputEvaluatorFactory, XRayInputProvider, XRayInputRecord, XRayInputSamplerFactory, XRayJobKind, XRayResultKind, XRayJsonValue, XRayOptimizationEvidence, XRayOptimizationIteration, XRayOptimizationWorkPlan, XRayPredictionWork, XRayProgress, XRayProjectionEvidence, XRayResourceLimits, XRayResultEvidence, XRaySampler, XRaySamplerFactory, XRaySamplingDiagnostics, XRaySamplingPolicy, XRaySelectedSample, EstimatorFactory, EstimatorFitAdapter, EstimatorPredictionAdapter, EstimatorT, CallbackModelT, EstimatorGeneralizedFitAdapter, GeneralizedSurrogateFit, DirectDistanceParameters, EffectiveDistanceMetric, MahalanobisDistanceParameters, MinkowskiDistanceParameters, StandardizedDistanceParameters, CustomLineSearchChoice, CustomLineSearchGenerator, LocalBacktrackingOptions, LocalGoldenSectionOptions, ComponentCutDescription, ComponentCutDiagnostic, ComponentCutMeasureQuery, ComponentCutRanker, ComponentExternalWork, ComponentMeasureReply, ComponentPassCut, ComponentPassDiagnostic, ComponentPassRanker, ComponentStrategyOutcome, ComponentStrategyWork, ComponentTrimmerOutput, ComponentTrimmerRequest, ComponentTrimmingControls, ComponentWholeTrimmer, DynamicCutMetadata, DynamicCutTag, GaussianKernel, GaussianBasis, GaussianOptimizationParameter, GaussianOptimizationControl, GaussianFallbackOptions, GaussianCovarianceGradientQuery, GaussianCovarianceGradientEvaluation, GaussianBuiltinCovarianceProvenance, GaussianBuiltinTrendProvenance, GaussianCallbackComponentProvenance, GaussianFamilyScore, GaussianOutputFitDiagnostics, RandomFeatureKernelOptions, RandomFeatureOutputDiagnostics, RandomFeatureKernelDiagnostics, RegressionFactoryEstimatorOptions, RegressionFactoryOptions, RegressionFactoryTreeParameters, RegressionFactoryEnsembleParameters, RegressionFactoryKernelParameters, RegressionFactoryNetworkParameters, RegressionFactoryTreeEvidence, RegressionFactoryEnsembleEvidence, RegressionFactoryKernelEvidence, RegressionFactoryNetworkEvidence, RegressionFactoryParameters, RegressionFactoryTrial, RegressionFactoryOutputDiagnostics, RegressionFactoryDiagnostics, StationarityOptions, ObservationWitness, SlpDiagnostics, SqpDiagnostics, MmaSubproblemOptions, MmaSubproblemResult, MmaSubproblemSolver, EvaluationBudget, PopulationConvergenceOptions, PopulationStop, FeasiblePopulationStop, VelocityOptionT, ConvergenceOptionT, PopulationVelocitySampler, PopulationConvergenceCallback, XRayNumericArray, XRaySessionInputLimits, XRayUnavailableMetadata, XRayChunkedMetadata, CandidateSliceMembership, CandidateSliceMembershipRecord, CandidateSliceClassifier, SsoTerminationReason, GrowthRateUpdate, ComponentPassMeasureQuery, FittedCoordinateStencil, StencilSampleLayout, CallbackProgramQualification, XRayNumericChannelLayout, FamilyStopReason, SampleRanking, FamilyRejectionReason, SubproblemCheck, SubproblemEvidence, SubsetResult, AssignmentResult, AssignmentSchemeData, AssignmentEnumeration, RestrictedAssignmentEnumeration, VariantScoreCallback, FamilyFinalStatus, CommonDesignFinderReport, CommonDesignFinder, RegionScoringOptions, PlanarRegionOptions, CornerRegionOptions, HullRegionOptions, BoxRegionOptions, MembershipOptionT, CommonOptimizerOptionT, ConstraintOptionT, FamilyConstraintOptionT, FamilyOptimizerOptionT, FamilyMembershipResidual, FamilyVariantConstraint, FamilyCompleteConstraint, FamilyOptimizerWithOptions, TrussConditionMethod, TubeSectionProperties, IndexBaseConversion, TrussTopology, BarPropertyTrussStudy, TrussUnits, MovableNodeTrussStudy, BfgsInverseUpdateRecord, ObjectiveBaseTerms, FamilyMetaheuristic, FamilyMetaheuristicWithOptions, MetaheuristicOptionT, StationarityEvidence, EvaluationOptions
__all__ = ['PointBounds', 'OdeEvaluation', 'integrate_ode_runge_kutta_with_outputs', 'FilterState', 'filter_first_order', 'low_pass_filter_first_order', 'derivative_with_low_pass_filter', 'spencer_smoothing', 'Classifier', 'ConstraintResiduals', 'optimize_constrained', 'optimize_population', 'XRayDomain', 'XRaySampleData', 'XRayEvaluation', 'compute_xray_projections', 'DesignBox', 'DesignEvaluation', 'InterpolationCurve', 'FunctionalVariable', 'build_functional_samples', 'Ellipsoid', 'pairwise_distances', 'sample_box', 'score_deficits', 'MappingResponse', 'MappedDesignEvaluator', 'expand_fixed_variables', 'sample_latin_hypercube', 'sample_full_factorial', 'sample_rejection', 'pattern_search_defaults', 'pattern_search', 'RungeKuttaTableau', 'finite_differences_coefficients', 'finite_differences_derivative', 'differentiate', 'integrate_ode_runge_kutta', 'TrussDesignRejected', 'TrussModel', 'TrussGeometry', 'prepare_truss_geometry', 'analyze_truss', 'Prediction', 'Surrogate', 'LinearProgram', 'QuadraticProgram', 'simplex', 'solve_linear_interior_point', 'solve_quadratic_program', 'optimize_gradient', 'measure_to_deficit', 'limited_memory_bfgs_defaults', 'limited_memory_bfgs', 'box_sso_defaults', 'optimize_box', 'trim_box', 'CandidateRegion', 'ComponentLayout', 'ResponseLimits', 'SelectedSurrogate', 'backtracking_search', 'brute_force_sampling', 'classify_designs', 'component_phase_iterations', 'component_sso_defaults', 'confidence_bound', 'covariance_matrix_adaptation', 'cross_validate', 'estimate_region_measure', 'expected_improvement', 'find_feasible_start', 'gaussian_straddle_acquisition', 'golden_section_search', 'initialize_component_regions', 'maximum_uncertainty', 'nondominated_mask', 'objective_base_terms', 'optimize_acquisition', 'optimize_components', 'optimize_components_from_box', 'pareto_search', 'probability_of_improvement', 'regression_metrics', 'sample_component_shapes', 'sample_individual_feasible', 'sample_all_feasible', 'sample_region', 'scalarize', 'scalarize_linear', 'scalarize_quadratic', 'scalarize_worst_case', 'select_model', 'select_objective_terms', 'train_active', 'train_classifier_active', 'trim_components', 'NativeEvaluator', 'compensation_defaults', 'find_uncertainty_score', 'sample_exploration_line_search', 'sample_exploration_random', 'sample_limit_line_search', 'sample_limit_random', 'validate_uncertainty_threshold', 'AssignmentIterator', 'AssignmentScheme', 'StencilDifferentiationPlan', 'assignment_schemes', 'descriptive_statistics', 'differentiate_stencil', 'common_bounds', 'find_common_design', 'finite_differences_coefficients_with_diagnostics', 'gradient_from_function_values', 'group_boxes', 'group_intervals', 'group_regions', 'iter_assignment_schemes', 'make_components_lean', 'optimize_population_domain', 'optimize_product_family', 'paired_difference_statistics', 'pareto_search_domain', 'prediction_range_from_training', 'read_box_batch_cases', 'read_component_batch_cases', 'region_trimming_candidates', 'run_box_batch', 'run_component_batch', 'sample_exploration_optimal_acquisition', 'sample_limit_optimal_acquisition', 'score_threshold_decision', 'signal_derivative', 'validate_component_commonality', 'write_batch_cases', 'AffineCoefficients', 'CallbackSurrogate', 'FunctionEvaluation', 'QuadraticCoefficients', 'extract_affine_coefficients', 'extract_quadratic_coefficients', 'recover_linear_program', 'recover_quadratic_program', 'solve_linear_program_callbacks', 'solve_quadratic_program_callbacks', 'validate_affine_coefficients', 'validate_quadratic_coefficients', 'nelder_mead', 'optimize_least_squares', 'trust_region', 'PredictionRange', 'TrussApplicationDefinition', 'evaluate_movable_node_truss', 'evaluate_truss_bar_properties_movable_nodes', 'tube_section_properties', 'compute_affine_rank', 'convert_index_base', 'truss_topology', 'bar_property_truss_study', 'movable_node_truss_study', 'TRUSS_TOPOLOGY_NAMES', 'BAR_PROPERTY_TRUSS_STUDY_NAMES', 'MOVABLE_NODE_TRUSS_STUDY_NAMES', 'evaluate_truss_bar_properties', 'evaluate_truss_bar_properties_fixed_material', 'truss_performance_names', 'two_bar_definition', 'ContourData', 'IsosurfaceData', 'MmaSubproblem', 'PreparedDistanceMetric', 'RunArchive', 'Scene3d', 'SpreadsheetValue', 'SvgPlot', 'Workbook', 'WorkbookCell', 'bfgs_inverse_update', 'boxes_svg', 'contours_2d', 'diagnostic_svg', 'ellipse_svg', 'ellipsoid_scene', 'finite_difference_gradient', 'finite_difference_hessian', 'finite_difference_jacobian', 'fletcher_reeves_coefficient', 'format_spreadsheet_value', 'heatmap_svg', 'history_svg', 'history_xy_svg', 'intervals_svg', 'isosurface_scene', 'isosurfaces_3d', 'level_crossings_1d', 'mma_subproblem', 'parse_spreadsheet_value', 'pattern_search_with_constraints', 'population_svg', 'projected_gradient_norm', 'read_csv', 'read_numeric_csv', 'read_workbook_model_data', 'scatter_matrix_svg', 'scatter_svg', 'scatter_svg_colored', 'staged_output_files', 'surrogate_svg', 'svg_grid', 'truss_diagnostic_svg', 'write_csv', 'write_numeric_csv', 'ContinuousVariableMapping', 'FixedVariableMapping', 'FunctionalCurve', 'GridResponse', 'arithmetic_crossover', 'damped_bfgs_hessian_update', 'boundary_mutation', 'classification_evaluation_metrics', 'classification_membership_metrics', 'classification_metrics', 'compute_design_space_grid_value', 'confusion_matrix', 'evaluate_samples', 'heuristic_crossover', 'inverse_fitness', 'is_negligible_step', 'learning_workflow_defaults', 'normalized_fitness', 'roulette_wheel_selection', 'sample_box_region', 'sample_hit_and_run', 'sample_latin_hypercube_with_options', 'train_learning_workflow', 'uniform_mutation', 'variable_exchange_crossover', 'CallableMapping', 'DynamicRegionCut', 'MappingPrediction', 'MappingResult', 'MeasureOutput', 'RegionMetadata', 'RegionRegistry', 'SurrogateMapping', 'ValidationPlan', 'analytical_region', 'apply_dynamic_trimmings', 'dynamic_region', 'dynamic_region_with_evidence', 'dynamic_subset_evidence', 'dynamic_trimming_candidates', 'initialize_dynamic_region', 'region_metadata', 'box_measure_minimum_length', 'box_volumes', 'box_measure_volume', 'finite_solver_residuals', 'relax_lloyd_unit', 'boundary_samples', 'closest_points_with_different_labels', 'prepare_distance_metric', 'region_limit_line_search', 'select_max_distance', 'sort_min_distance', 'with_gaussian_covariance_optimizer', 'grown_initial_sampling_region', 'train_bayesian_workflow', 'LearningEvaluation', 'train_mapping_workflow', 'CheckedXRayResult', 'WorkflowClassifier', 'XRayEvaluatorRegistry', 'XRayInputSnapshot', 'XRayJobControl', 'XRaySamplingOutcome', 'XRaySession', 'XRayWorker', 'read_xray_diagnostic_archive', 'read_xray_workbook', 'train_classifier_workflow', 'estimator_surrogate', 'ScheduledSelector', 'ComponentStrategyCut', 'trim_components_with_strategies', 'finite_difference_gradient_and_hessian', 'ClassificationPredicate', 'with_gaussian_selection_loss', 'MmaSubproblemContext', 'CandidateSliceData', 'candidate_slice', 'ackley', 'branin', 'default_candidate_count', 'BatchCaseLimits', 'CaseLimitsWarning', 'restricted_assignment_schemes', 'enumerate_assignment_schemes', 'optimize_product_family_runs', 'bfgs_inverse_update_with_record', 'objective_change_within_tolerance', 'nonlinear_constraint_violation', 'verify_constrained_stationarity', 'box_history_svg', 'surrogate_residual_svg', 'surrogate_calibration_svg']

@final
class ConstraintResiduals:
    """Constraint residuals of one design."""

    def __new__(cls, inequality: ArrayLike | None=None, equality: ArrayLike | None=None) -> ConstraintResiduals:
        """Copy the optional one-dimensional residual groups; an absent group is empty."""
        ...

    @property
    def inequality(self) -> FloatArray:
        """Return a copy of the inequality residuals."""
        ...

    @property
    def equality(self) -> FloatArray:
        """Return a copy of the equality residuals."""
        ...

    @property
    def violation(self) -> float:
        """Return the maximum positive inequality or absolute equality residual before tolerances."""
        ...

@final
class Classifier:
    """A Boolean classifier: a support-vector machine (SVM) or two-class logistic regression."""

    def __new__(cls, kind: ClassifierKind='svm', *, options: ClassifierOptions | None=None) -> Classifier:
        """Create an unfitted classifier of `kind` "svm" (default) or "logistic"."""
        ...

    def fit(self, samples: ArrayLike, labels: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Fit designs (one per row) to Boolean labels with optional nonnegative row weights."""
        ...

    def classify(self, samples: ArrayLike) -> ClassificationPrediction:
        """Classify finite query rows; return `{labels, decision, probability_true}`."""
        ...

    @property
    def diagnostics(self) -> ClassifierFitDiagnostics | None:
        """Return the fit diagnostics of the family as a dict with `kind`, or None before a successful fit."""
        ...

    @property
    def support_vectors(self) -> FloatArray | None:
        """Return a copy of the SVM support vectors in original coordinates."""
        ...

    @property
    def center(self) -> FloatArray | None:
        """Return the fitted SVM weighted center in original coordinates, or None when unavailable."""
        ...

    @property
    def scale(self) -> FloatArray | None:
        """Return the fitted positive SVM scale, or None when unavailable."""
        ...

def optimize_population(method: PopulationMethod, objective: Objective | VectorizedObjective, bounds: DesignBox, *, initial: ArrayLike | None=None, seed: int=0, options: DifferentialEvolutionOptions | ParticleSwarmOptions | GeneticAlgorithmOptions | None=None, convergence_options: PopulationConvergenceOptions | None=None, velocity_sampling: PopulationVelocitySampler[VelocityOptionT] | None=None, velocity_sampling_options: dict[str, VelocityOptionT] | None=None, progress: PopulationProgress | None=None, vectorized: bool=False) -> PopulationResult:
    """Minimize a scalar objective over a box with one population method."""
    ...

@final
class XRaySampleData:
    """Stored observations: finite design rows and their direct measures, for a stored X-Ray domain."""

    def __new__(cls, design_samples: ArrayLike, performance_measures: ArrayLike, *, physical_measures: ArrayLike | None=None, variable_names: Sequence[str] | None=None, quantity_names: Sequence[str] | None=None) -> XRaySampleData:
        """Copy and check the observations."""
        ...

    @property
    def number_rows(self) -> int:
        """The number of stored observations, at least one."""
        ...

    @property
    def design_samples(self) -> FloatArray:
        """The finite design rows."""
        ...

    @property
    def performance_measures(self) -> FloatArray:
        """The direct performance measures, including infinite rejection markers."""
        ...

    @property
    def physical_measures(self) -> FloatArray:
        """The physical measures; zero columns mean no physical requirements."""
        ...

    @property
    def variable_names(self) -> list[str]:
        """The design-column names; empty when none were given."""
        ...

    @property
    def quantity_names(self) -> list[str]:
        """The performance-column names; empty when none were given."""
        ...

    def aligned(self, variable_names: Sequence[str], quantity_names: Sequence[str]) -> XRaySampleData:
        """Return a copy with the columns in the given name order."""
        ...

@final
class XRayDomain:
    """A checked, immutable X-Ray domain: the boxes, the quantities, the projection pairs, and the work settings."""

    def __new__(cls, design_space: DesignBox, solution_box: DesignBox, performance_quantities: list[str], *, physical_quantities: list[str] | None=None, desired_pairs: list[list[int]] | None=None, samples_per_pair: int=3000, batch_size: int=10000, batch_across_pairs: bool=False, requirement_space: Literal['Omega0', 'Omega1', 'Omega2', 'Omega3']='Omega2', evaluator_id: str='python-callback', evaluator_version: str='1') -> XRayDomain:
        """Build the domain."""
        ...

    @staticmethod
    def from_json(configuration: str) -> XRayDomain:
        """Return a domain from a complete JSON configuration, with a new identity."""
        ...

    @staticmethod
    def from_stored_data(sample_data: XRaySampleData, *, design_space: DesignBox | None=None, solution_box: DesignBox | None=None, quantity_lower: Sequence[float] | None=None, quantity_upper: Sequence[float] | None=None, quantity_colors: Sequence[tuple[int, int, int]] | None=None, desired_pairs: Sequence[tuple[int, int]] | None=None) -> XRayDomain:
        """Return a stored domain from observations, with defaults for everything that the data do not fix."""
    @staticmethod
    def from_samples(sample_data: XRaySampleData, configuration: str) -> XRayDomain:
        """Return a stored domain from observations and a complete JSON configuration."""
        ...

    @property
    def source_mode(self) -> Literal['model', 'stored']:
        """The source mode: "model" (a sampler and an evaluator run) or "stored" (observations only)."""
        ...

    def stored_evaluation(self) -> XRayEvaluation[None]:
        """Return the stored responses converted with the current measure limits, as an `XRayEvaluation`; no model is called."""
        ...

    def trim_stored_box(self, *, options: BoxSsoOptions | None=None, seed: int=0, measure: Callable[[DesignBox, float | None], float] | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None) -> XRayStoredBoxResult:
        """Shrink a box around the valid stored rows; no model or sampler runs."""
        ...

    @property
    def configuration_json(self) -> str:
        """The complete JSON configuration; signed infinite limits use "+Infinity" and "-Infinity"."""
        ...

    @property
    def work_plan(self) -> XRayWorkPlan:
        """The planned work; a model plan applies the row cap, stored observations do not."""
        ...

@final
class XRayEvaluation(Generic[MetadataT]):
    """Deficits of one evaluator batch, with optional raw measures, numeric channels, and metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluation[MetadataT]]:
        """Return the class itself for `XRayEvaluation[T]`."""
        ...

    def __new__(cls, evaluation: DesignEvaluation, *, performance_measure: ArrayLike | None=None, physical_measure: ArrayLike | None=None, numeric_channels: dict[str, ArrayLike] | None=None, metadata: MetadataT | None=None) -> XRayEvaluation[MetadataT]:
        """Copy the deficits, the measures, the channels, and the metadata."""
        ...
    @property
    def evaluation(self) -> DesignEvaluation:
        """The deficit record, as a new `DesignEvaluation`."""
        ...

    @property
    def performance_measure(self) -> FloatArray | None:
        """The direct performance measures, or None when the evaluator gave deficits only."""
        ...

    @property
    def physical_measure(self) -> FloatArray | None:
        """The direct physical measures, or None when not available."""
        ...


@overload
def compute_xray_projections(domain: XRayDomain, evaluator: XRayEvaluator[MetadataT], *, seed: int=0, maximum_seconds: float | None=None) -> XRayProjectionResult[MetadataT]:
    """Compute the two-variable projections of an X-Ray domain on the calling thread."""
    ...

@overload
def compute_xray_projections(domain: XRayDomain, evaluator: None=None, *, seed: int=0, maximum_seconds: float | None=None) -> XRayProjectionResult[None]:
    """Compute the two-variable projections of an X-Ray domain on the calling thread."""
    ...

from .contracts import ConjugateGradientOptions, ReferenceMinimum

@final
class ResidualBenchmark:
    """A residual problem with a single-point callback for optimize_least_squares."""

    @property
    def name(self) -> str:
        """Problem name."""
        ...

    @property
    def initial_design(self) -> FloatArray:
        """Starting point as a new vector."""
        ...

    def residual(self, point: ArrayLike) -> FloatArray:
        """Return the residual vector at one point."""
        ...

    def objective(self, point: ArrayLike) -> float:
        """Return half the squared residual norm at one point."""
        ...

@final
class ScalarBenchmark:
    """A scalar test problem for point solvers."""

    @property
    def name(self) -> str:
        """Problem name."""
        ...

    @property
    def initial_design(self) -> FloatArray:
        """Starting point as a new vector."""
        ...

    @property
    def bounds(self) -> PointBounds:
        """Variable intervals, with outward infinities for unbounded variables."""
        ...

    @property
    def integer_variables(self) -> list[int]:
        """Zero-based indices of the integer variables."""
        ...

    @property
    def linear_constraints(self) -> LinearConstraintsOptions:
        """Affine matrices and right sides. Missing families have zero rows."""
        ...

    def objective(self, point: ArrayLike) -> float:
        """Return the scalar cost at one point."""
        ...

    def evaluate_constraints(self, point: ArrayLike) -> ConstraintResiduals:
        """Return ConstraintResiduals at one point. Linear rows precede nonlinear rows."""
        ...

def more_garbow_hillstrom(number: int) -> ReferenceMinimum[ResidualBenchmark]:
    """Return a reference minimum for Moré-Garbow-Hillstrom problem 1 to 35."""
    ...

def hock_schittkowski(number: int) -> ReferenceMinimum[ScalarBenchmark]:
    """Return a constrained problem, reference design, value and active set."""
    ...

def maros_meszaros(name: str) -> ReferenceMinimum[QuadraticProgram]:
    """Return a quadratic program and its reference minimum, including the objective offset."""
    ...

def mixed_integer_linear() -> ReferenceMinimum[ScalarBenchmark]:
    """Return a linear capacity problem and its minimum over three integer choices."""
    ...

def mixed_integer_nonlinear() -> ReferenceMinimum[ScalarBenchmark]:
    """Return a quarter disk problem and its minimum over three integer choices."""
    ...

def minimum_enclosing_ball() -> ReferenceMinimum[ScalarBenchmark]:
    """Return a three-point enclosing disk problem and its minimum radius."""
    ...

def lovasz_theta_cycle() -> ReferenceMinimum[ScalarBenchmark]:
    """Return the five-cycle semidefinite problem and its negative theta minimum."""
    ...

def zdt(points: ArrayLike, *, number: int=1) -> FloatArray:
    """Return two objectives per row for Zitzler-Deb-Thiele problem 1 to 6."""
    ...

def dtlz(points: ArrayLike, *, number: int=2, objectives: int=3) -> FloatArray:
    """Return objectives for each design of Deb-Thiele-Laumanns-Zitzler problem 1 to 7."""
    ...

def wfg(points: ArrayLike, *, number: int=4, objectives: int=3, position_variables: int | None=None) -> FloatArray:
    """Return objectives for each design of Walking Fish Group problem 4 or 5."""
    ...

def pareto_reference_front(name: str, parameters: ArrayLike) -> FloatArray:
    """Map position rows to ZDT1-6, DTLZ1-7, WFG4 or WFG5 reference objectives."""
    ...

@final
class BunchKaufmanFactorization:
    """Permuted symmetric factors returned by bunch_kaufman."""

    @property
    def permutation(self) -> NDArray[np.int64]:
        """Original indices in elimination order."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Unit lower triangular factor."""
        ...

    @property
    def block_diagonal(self) -> FloatArray:
        """Symmetric factor with scalar and two-by-two pivots."""
        ...

    @property
    def inertia(self) -> tuple[int, int, int]:
        """Positive, negative and zero eigenvalue counts of the computed pivots."""
        ...

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Solve for one vector or for one right-hand side per column."""
        ...

def bunch_kaufman(matrix: ArrayLike) -> BunchKaufmanFactorization:
    """Factor a finite symmetric matrix, which may be indefinite or singular."""
    ...

def trust_region_secular_equation(step: ArrayLike, lower_cholesky: ArrayLike, radius: float) -> tuple[float, float]:
    """Return the secular residual and its derivative with respect to the shift."""
    ...

@final
class PointBounds:
    """A closed box domain of point optimization whose endpoints can be infinite outward."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> PointBounds:
        """Copy the checked endpoint arrays."""
        ...

    @staticmethod
    def unbounded(dimension: int) -> PointBounds:
        """Return an unrestricted domain with `dimension` coordinates (a positive int)."""
        ...

    @property
    def lower(self) -> FloatArray:
        """The lower endpoints, as a new array; entries can be `-inf`."""
        ...

    @property
    def upper(self) -> FloatArray:
        """The upper endpoints, as a new array; entries can be `+inf`."""
        ...

    @property
    def dimension(self) -> int:
        """The positive coordinate count."""
        ...

    @property
    def lengths(self) -> FloatArray:
        """The nonnegative widths."""
        ...

    def contains(self, point: ArrayLike) -> bool:
        """Return whether `point` is finite and inside the closed bounds; a wrong length gives False."""
        ...

    def clip(self, point: ArrayLike) -> FloatArray:
        """Return the projection of `point` onto the domain, as a new finite array."""
        ...

    def maximum_step(self, point: ArrayLike, direction: ArrayLike) -> float:
        """Return the largest feasible step from a contained finite point along a finite direction."""
        ...

@final
class DesignBox:
    """A closed, finite box with one lower and upper bound per coordinate."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> DesignBox:
        """Copy finite ordered bounds into a checked native box."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return a copy of the finite lower bounds, with shape (dimension,)."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return a copy of the finite upper bounds, with shape (dimension,)."""
        ...

    @property
    def dimension(self) -> int:
        """Return the nonzero number of coordinates."""
        ...

    @property
    def lengths(self) -> FloatArray:
        """Return upper minus lower for each coordinate as a new array."""
        ...

    @property
    def volume(self) -> float:
        """Return the product of coordinate lengths; the product can overflow to infinity."""
        ...

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return one inclusive membership label per row of a sample matrix."""
        ...

    def interpolate(self, unit_samples: ArrayLike) -> FloatArray:
        """Map finite unit-coordinate rows in `[0,1]` to physical coordinates, preserving exact fixed values."""
        ...

    def unit_coordinates(self, samples: ArrayLike) -> FloatArray:
        """Map finite physical rows to unit coordinates; mismatched fixed coordinates return positive infinity."""
        ...

    def classify(self, samples: ArrayLike) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and largest signed face violation for each finite sample row."""
        ...

    def as_array(self) -> FloatArray:
        """Return a copied two-row bound matrix, with lower endpoints first and upper endpoints second."""
        ...

    def grow(self, domain: DesignBox, rate: float) -> DesignBox:
        """Return a new box with each face moved outward by `rate` times the `domain` width, clipped to `domain`."""
        ...

@final
class DesignEvaluation:
    """Signed deficits for a batch of designs, with one design per matrix row."""

    def __new__(cls, performance_deficit: ArrayLike, physical_feasibility_deficit: ArrayLike | None=None, *, metadata: object | None=None) -> DesignEvaluation:
        """Copy two row-aligned deficit matrices into a checked evaluation record."""
        ...

    @property
    def metadata(self) -> object | MultiFidelityEvaluationMetadata | CompensationDiagnostics | None:
        """Return the metadata of the evaluation, or None when the evaluation carries none."""
        ...

    @property
    def performance_deficit(self) -> FloatArray:
        """Return a copy of the sample-by-requirement performance deficits."""
        ...

    @property
    def physical_feasibility_deficit(self) -> FloatArray:
        """Return a copy of the sample-by-requirement physical feasibility deficits."""
        ...

    @property
    def n_samples(self) -> int:
        """Return the number of evaluated sample rows, including an empty batch."""
        ...

@final
class InterpolationCurve:
    """A one-dimensional interpolation curve: linear, or shape-preserving cubic ("pchip")."""

    def __new__(cls, locations: ArrayLike, values: ArrayLike, *, method: Literal['pchip', 'linear']='pchip', extrapolate: bool=True) -> InterpolationCurve:
        """Create a curve from finite support locations, strictly increasing, and one finite value per location."""
        ...

    @property
    def locations(self) -> FloatArray:
        """Return a copy of the strictly increasing support locations."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return a copy of the support values, in location order."""
        ...

    def __call__(self, queries: ArrayLike) -> FloatArray:
        """Return one value per finite query location."""
        ...

@final
class FunctionalVariable:
    """A functional variable: a curve with free support locations and fixed points with prescribed values."""

    def __new__(cls, free_locations: ArrayLike, *, fixed_locations: ArrayLike | None=None, fixed_values: ArrayLike | None=None) -> FunctionalVariable:
        """Create a variable from finite free locations and optional fixed locations and values."""
        ...

    @property
    def free_locations(self) -> FloatArray:
        """Return a copy of the free locations that remain after the fixed points replace coincident nodes."""
        ...

    @property
    def fixed_locations(self) -> FloatArray:
        """Return a copy of the sorted, unique fixed locations."""
        ...

    @property
    def fixed_values(self) -> FloatArray:
        """Return a copy of the fixed values, one per fixed location."""
        ...

def build_functional_samples(samples: ArrayLike, variables: Sequence[FunctionalVariable], *, method: Literal['pchip', 'linear']='pchip', extrapolate: bool=True) -> list[list[InterpolationCurve]]:
    """Return one list of `InterpolationCurve` objects per finite design row."""
    ...

@final
class Ellipsoid:
    """An ellipsoid with a center, positive semi-axes, and an orthonormal local-to-global rotation."""

    def __new__(cls, center: ArrayLike, semi_axes: ArrayLike, rotation: ArrayLike | None=None) -> Ellipsoid:
        """Create an ellipsoid from finite arrays of matching dimension; `rotation=None` is the identity."""
        ...

    @property
    def center(self) -> FloatArray:
        """Return a copy of the center."""
        ...

    @property
    def semi_axes(self) -> FloatArray:
        """Return a copy of the positive semi-axis lengths."""
        ...

    @property
    def rotation(self) -> FloatArray:
        """Return a copy of the rotation matrix; its columns are the orthonormal axis directions."""
        ...

    @property
    def volume(self) -> float:
        """Return the positive volume; a volume that a float cannot represent raises `RuntimeError`."""
        ...

    def classify(self, samples: ArrayLike, tolerance: float=0.0) -> tuple[BoolArray, FloatArray]:
        """Return `(inside, scores)` for finite sample rows."""
        ...

    def quadratic_form(self) -> FloatArray:
        """Return the positive-definite matrix `A` with `(x - c)^T A (x - c) <= 1` inside the ellipsoid."""
        ...

def pairwise_distances(first: ArrayLike, second: ArrayLike, *, metric: Literal['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'minkowski', 'seuclidean', 'mahalanobis', 'cosine', 'correlation']='euclidean', power: float | None=None, variance: ArrayLike | None=None, inverse_covariance: ArrayLike | None=None, workers: int=1) -> FloatArray:
    """Return the matrix of distances between the rows of two finite point matrices of equal width."""
    ...

def sample_box(bounds: DesignBox, count: int, *, seed: int=0) -> FloatArray:
    """Draw count uniform samples from a finite box with an independent seeded stream."""
    ...

def score_deficits(deficits: ArrayLike, weights: ArrayLike | None=None, *, good_policy: Literal['geometric-mean', 'worst-case']='geometric-mean', bad_policy: Literal['euclidean-norm', 'worst-case']='euclidean-norm') -> tuple[BoolArray, FloatArray]:
    """Label and score a sample-by-requirement signed deficit matrix."""
    ...

@final
class MappingResponse:
    """The response measures of a batch of designs, before conversion to deficits."""

    def __new__(cls, performance_measure: ArrayLike, physical_feasibility_measure: ArrayLike | None=None) -> MappingResponse:
        """Create a response from a performance measure matrix and an optional physical feasibility measure matrix."""
        ...

    @property
    def performance_measure(self) -> FloatArray:
        """Return a copy of the performance measures, one row per design."""
        ...

    @property
    def physical_feasibility_measure(self) -> FloatArray:
        """Return a copy of the physical feasibility measures, one row per design."""
        ...

    @property
    def n_samples(self) -> int:
        """Return the number of designs (rows)."""
        ...

@final
class MappedDesignEvaluator:
    """A design evaluator that calls a Python response model and converts its measures to deficits."""

    def __new__(cls, mapping: BottomUpMapping, *, performance_policy: DeficitConversionOptions | None=None, physical_policy: DeficitConversionOptions | None=None, fixed_coordinates: Sequence[float | None] | None=None, retain_diagnostics: bool=False) -> MappedDesignEvaluator:
        """Create the evaluator from `mapping` and one deficit policy per measure group."""
        ...

    def __call__(self, samples: ArrayLike) -> DesignEvaluation:
        """Return the `DesignEvaluation` (signed deficits) of finite design rows."""
        ...

    def set_diagnostics(self, enabled: bool) -> None:
        """Start new diagnostics when `enabled` is True, or clear them when it is False."""
        ...

    @property
    def diagnostics(self) -> MappingDiagnostics | None:
        """Return the diagnostics dict, or None when the diagnostics are disabled."""
        ...

def expand_fixed_variables(samples: ArrayLike, coordinates: Sequence[float | None]) -> FloatArray:
    """Return full design rows: the reduced `samples` with the fixed coordinates inserted."""
    ...

def halton_sample(design_box: DesignBox, n_sample: int, *, start_index: int=0, scramble: bool=False, seed: int=0) -> FloatArray:
    """Return a block of the Halton sequence in a finite box."""
    ...

def sobol_sample(design_box: DesignBox, n_sample: int, *, start_index: int=0, scramble: bool=False, seed: int=0) -> FloatArray:
    """Return a block of the Sobol sequence in a finite box."""
    ...

def sample_latin_hypercube(bounds: DesignBox, count: int, *, seed: int=0) -> FloatArray:
    """Draw `count` randomized Latin hypercube rows from a finite box."""
    ...

def sample_full_factorial(bounds: DesignBox, levels: int, *, condensed: bool=False) -> FloatArray:
    """Return every combination of equally spaced coordinate levels in a finite box."""
    ...

def sample_rejection(bounds: DesignBox, count: int, criterion: RegionCriterion, *, seed: int=0, max_iterations: int=1000, max_proposals: int | None=None, retain_history: bool=False) -> SamplingResult:
    """Draw uniform proposals in a box and keep the rows that a Boolean criterion accepts."""
    ...

def pattern_search_defaults() -> PatternSearchOptions:
    """Return a new dict with the default pattern search options."""
    ...

def pattern_search(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: DesignBox, *, options: PatternSearchOptions | None=None, progress: PatternProgress | None=None, vectorized: bool=False) -> PatternSearchResult:
    """Poll a finite box. The reuse_poll_values option skips exact repeats for deterministic objectives."""
    ...

@final
class RungeKuttaTableau:
    """An explicit Runge-Kutta coefficient table (Butcher tableau)."""

    def __new__(cls, coefficients: ArrayLike, weights: ArrayLike, nodes: ArrayLike) -> RungeKuttaTableau:
        """Create a tableau from a square coefficient matrix and finite weight and node vectors of matching length."""
        ...

    @property
    def stages(self) -> int:
        """Return the positive number of derivative stages per interval."""
        ...

    @property
    def coefficients(self) -> FloatArray:
        """Return a copy of the strictly lower triangular stage coefficients."""
        ...

    @property
    def weights(self) -> FloatArray:
        """Return a copy of the stage weights."""
        ...

    @property
    def nodes(self) -> FloatArray:
        """Return a copy of the stage time fractions (nodes)."""
        ...

def finite_differences_coefficients(offsets: ArrayLike, order: int) -> FloatArray:
    """Return the finite-difference weights of a derivative for distinct finite offsets."""
    ...

def finite_differences_derivative(values: ArrayLike, step: float, *, order: int=1, stencil_width: int=3) -> FloatArray:
    """Return one derivative per value of a finite, uniformly spaced signal."""
    ...

def differentiate(samples: ArrayLike, model: BatchModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: DifferentiationOptions | None=None) -> DifferentiationResult:
    """Estimate the Jacobian, and optionally the Hessian, of a model at finite design rows."""
    ...

def integrate_ode_runge_kutta(ode: Ode, times: ArrayLike, initial_state: ArrayLike, *, external_input: ArrayLike | None=None, options: IntegrationOptions | None=None) -> IntegrationResult:
    """Integrate the ordinary differential equation `y' = ode(y, u, t)` over strictly increasing finite `times`."""
    ...

class TrussDesignRejected(RuntimeError):
    """Raised when a truss design has no accepted mechanical response: a mechanism, an unresolved bar length, a stiffness that rounding decides, or failed equilibrium."""

@final
class TrussModel:
    """A pin-jointed truss with small displacements: geometry, material, loads, and supports."""

    def __new__(cls, node_positions: ArrayLike, connectivity: ArrayLike, cross_section_areas: ArrayLike, young_moduli: ArrayLike, node_forces: ArrayLike, prescribed_displacements: ArrayLike) -> TrussModel:
        """Copy and check the model."""
        ...

    @property
    def node_positions(self) -> FloatArray:
        """The node coordinates, as a new array."""
        ...

    @property
    def connectivity(self) -> NDArray[np.uintp]:
        """The zero-based element end nodes, as a new array."""
        ...

    def with_properties_and_loads(self, cross_section_areas: ArrayLike, young_moduli: ArrayLike, node_forces: ArrayLike) -> TrussModel:
        """Return a model with the same geometry and supports and new properties and node forces."""
        ...

@final
class TrussGeometry:
    """Prepared geometry and support-rigidity record of a truss model, for repeated analyses."""

def prepare_truss_geometry(model: TrussModel) -> TrussGeometry:
    """Prepare the sparse geometry and the support-rigidity record of one model."""
    ...

def analyze_truss(model: TrussModel, geometry: TrussGeometry | None=None, *, keep_diagnostics: bool=False, condition_method: TrussConditionMethod='exact') -> TrussResult:
    """Solve the supported linear equilibrium of a truss with sparse matrices."""
    ...

@final
class Prediction:
    """Predicted means with optional standard deviations of the same shape."""

    def __new__(cls, mean: ArrayLike, standard_deviation: ArrayLike | None=None, uncertainty_kind: Literal['latent', 'response'] | None=None) -> Prediction:
        """Check and copy the means, the deviations, and the kind."""
        ...

    @property
    def mean(self) -> FloatArray:
        """The means, as a new array of shape `(samples, outputs)`."""
        ...

    @property
    def standard_deviation(self) -> FloatArray | None:
        """The standard deviations, as a new array, or None when unavailable."""
        ...

    @property
    def uncertainty_kind(self) -> Literal['latent', 'response'] | None:
        """The uncertainty convention: "latent", "response", or None when unknown."""
        ...

    def select(self, indices: Sequence[int]) -> Prediction:
        """Return a new prediction with the zero-based output columns `indices`; repeats and an empty selection are valid."""
        ...

@final
class Surrogate:
    """A trainable multi-output regression model: fit, predict, and update with rows of samples."""

    def __new__(cls, kind: SurrogateKind='linear', *, options: SurrogateOptions | None=None, covariance: GaussianCovariance | None=None, trend: GaussianTrend | None=None, response: NonlinearResponse | None=None, jacobian: NonlinearJacobian | None=None) -> Surrogate:
        """Build the family and install the Python callables."""
        ...

    @property
    def kind(self) -> SurrogateKind:
        """The family name."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Replace the fit with paired matrices `samples` and `measures` and optional nonnegative row `weights`."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Append paired observations and refit; a failed refit keeps the prior state."""
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: Sequence[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Return the `Prediction` of finite query rows."""
        ...

    def fit_generalized(self, samples: ArrayLike, measures: ArrayLike, weight_matrix: ArrayLike) -> None:
        """Fit with a correlated observation weight matrix (generalized least squares); "linear" only."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """The accepted training data and the filtering record, as new arrays, or None before a fit."""
        ...

    @property
    def coefficients(self) -> FloatArray | None:
        """The fitted coefficients of a "linear" or "polynomial" model, or None."""
        ...

    @property
    def exponents(self) -> NDArray[np.uint32] | None:
        """The monomial powers of a fitted "polynomial" model, or None."""
        ...

    @property
    def fitted_length_scales(self) -> FloatArray | None:
        """The fitted length scales, one row per output and one column per input, or None before a fit."""
        ...

    @property
    def fitted_signal_standard_deviation(self) -> list[float | None] | None:
        """The fitted signal deviations in response units; a custom covariance gives None entries."""
        ...

    @property
    def fitted_noise_standard_deviation(self) -> FloatArray | None:
        """The fitted noise deviations in response units."""
        ...

    @property
    def fitted_noise_standard_deviation_lower_bound(self) -> FloatArray | None:
        """The lower bounds of the noise deviations in response units."""
        ...

    @property
    def fitted_rational_quadratic_alpha(self) -> list[float | None] | None:
        """The fitted rational-quadratic shapes; another kernel gives None entries."""
        ...

    @property
    def fitted_log_marginal_likelihood(self) -> FloatArray | None:
        """The profiled log marginal likelihood of each fitted output."""
        ...

    @property
    def diagnostics(self) -> SurrogateFitDiagnostics | None:
        """The fit records of the family, including the fallback and search termination of a Gaussian process."""
        ...

    @property
    def selected_terms(self) -> list[list[list[int]]] | None:
        """The terms of each output of a fitted "stepwise-linear" model, each a list of zero-based coordinates, or None."""
        ...

    @property
    def term_names(self) -> list[list[str]] | None:
        """The display term names of a fitted "stepwise-linear" model in coefficient order, or None."""
        ...

    @property
    def term_coefficients(self) -> list[FloatArray] | None:
        """The intercept and term coefficients of each output of a fitted "stepwise-linear" model, or None."""
        ...

    @property
    def provenance(self) -> GaussianProvenance | None:
        """The fitted Gaussian-process component names and whether the callbacks can be serialized, or None for another family."""
        ...

@final
class LinearProgram:
    """A linear program: minimize `linear @ x + constant` subject to affine rows and bounds."""

    def __new__(cls, linear: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: LinearConstraintsOptions | None=None, constant: float=0.0, integer_variables: list[int] | None=None) -> LinearProgram:
        """Copy and check the coefficients, the bounds, and the optional affine rows."""
        ...

    @property
    def integer_variables(self) -> list[int]:
        """Zero-based indices of integer variables."""
        ...

    @property
    def linear(self) -> FloatArray:
        """The linear coefficients, as a new array."""
        ...

    @property
    def lower(self) -> FloatArray:
        """The lower bounds, as a new array; `-inf` means no lower bound."""
        ...

    @property
    def upper(self) -> FloatArray:
        """The upper bounds, as a new array; `+inf` means no upper bound."""
        ...

    @property
    def constant(self) -> float:
        """The finite additive constant."""
        ...

    @property
    def constraints(self) -> LinearConstraintsEvidence:
        """The affine matrices and right sides, as a new dictionary; an absent family has zero rows."""
        ...

@final
class QuadraticProgram:
    """A convex quadratic program: minimize `x @ Q @ x + linear @ x + constant` subject to affine rows and bounds."""

    def __new__(cls, quadratic: ArrayLike, linear: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: LinearConstraintsOptions | None=None, constant: float=0.0) -> QuadraticProgram:
        """Copy and check the coefficients, the bounds, and the optional affine rows."""
        ...

    @property
    def quadratic(self) -> FloatArray:
        """The quadratic coefficients `Q`, as a new array; their symmetric part defines the objective."""
        ...

    @property
    def linear(self) -> FloatArray:
        """The linear coefficients, as a new array."""
        ...

    @property
    def lower(self) -> FloatArray:
        """The lower bounds, as a new array; `-inf` means no lower bound."""
        ...

    @property
    def upper(self) -> FloatArray:
        """The upper bounds, as a new array; `+inf` means no upper bound."""
        ...

    @property
    def constant(self) -> float:
        """The finite additive constant."""
        ...

    @property
    def constraints(self) -> LinearConstraintsEvidence:
        """The affine matrices and right sides, as a new dictionary; an absent family has zero rows."""
        ...

def simplex(program: LinearProgram, *, options: SimplexOptions | None=None) -> ProgramResult:
    """Solve a continuous linear program with the dense simplex method."""
    ...

def solve_linear_interior_point(program: LinearProgram, *, options: QuadraticInteriorPointOptions | None=None, progress: Callable[[ProgramIteration], bool] | None=None) -> ProgramResult:
    """Solve a continuous linear program with the homogeneous interior-point method."""
    ...

def solve_quadratic_program(program: QuadraticProgram, initial_point: ArrayLike, *, options: ActiveSetOptions | QuadraticInteriorPointOptions | AdmmOptions | None=None, method: Literal['active-set', 'interior-point', 'admm']='active-set', progress: Callable[[ProgramIteration], bool] | None=None) -> ProgramResult:
    """Solve a convex quadratic program with the selected method."""
    ...

def measure_to_deficit(measure: ArrayLike, *, lower_limit: ArrayLike | None=None, upper_limit: ArrayLike | None=None, normalization_factor: ArrayLike | None=None, weight: ArrayLike | None=None, weight_lower_limit: ArrayLike | None=None, weight_upper_limit: ArrayLike | None=None, normalize_with_measure: bool=False, reject_positive_infinity: bool=False) -> tuple[FloatArray, FloatArray]:
    """Convert sample-by-response measurements into normalized signed deficits."""
    ...

def limited_memory_bfgs_defaults() -> LimitedMemoryBfgsOptions:
    """Return a new dictionary with the default options of `limited_memory_bfgs`."""
    ...

def box_sso_defaults() -> BoxSsoOptions:
    """Return a new dictionary with the default options of `optimize_box`, including full greedy trimming."""
    ...

def trim_box(samples: ArrayLike, viable: ArrayLike, orders: list[list[int]], candidate: DesignBox | None=None, *, options: TrimOptions | None=None) -> TrimResult:
    """Greedily trim a candidate box so that it excludes the sample rows in the given orders."""
    ...

@final
class CandidateRegion:
    """An immutable candidate region: a design-space subset with a membership rule."""

    @staticmethod
    def box_region(domain: DesignBox, candidate: DesignBox | None=None, *, options: BoxRegionOptions | None=None) -> CandidateRegion:
        """Return a box region: the whole domain, or the contained `candidate` box."""
        ...

    @staticmethod
    def fit_box(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, options: BoxRegionOptions | None=None) -> CandidateRegion:
        """Fit the tight inclusive box of the finite rows labeled inside, and keep the aligned labels."""
        ...

    @staticmethod
    def fit_hull(domain: DesignBox, samples: ArrayLike, inside: ArrayLike, *, geometry_work: GeometryWorkPolicy | None=None, options: HullRegionOptions | None=None) -> CandidateRegion:
        """Fit a full-dimensional convex hull to the finite rows labeled inside."""
        ...

    @staticmethod
    def planar(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None, variant_score: bool=False, options: PlanarRegionOptions | None=None, scoring: RegionScoringOptions | None=None) -> CandidateRegion:
        """Return a box intersected with inclusive half-spaces."""
        ...

    @staticmethod
    def corner_removal(domain: DesignBox, cuts: Sequence[tuple[ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None, variant_score: bool=False, options: CornerRegionOptions | None=None, scoring: RegionScoringOptions | None=None) -> CandidateRegion:
        """Return a box with open orthants removed."""
        ...

    @property
    def kind(self) -> Literal['bounding-box', 'convex-hull', 'planar', 'corner-removal', 'dynamic']:
        """The region kind: "bounding-box", "convex-hull", "planar", "corner-removal", or "dynamic"."""
        ...

    @property
    def bounds(self) -> DesignBox:
        """The declared finite domain, as a new `DesignBox`."""
        ...

    @property
    def sampling_box(self) -> DesignBox:
        """The proposal box, as a new `DesignBox`."""
        ...

    @property
    def definition(self) -> RegionDefinition | None:
        """The retained evidence (sample, inside, and shape arrays), or None when the region keeps none."""
        ...

    def classify(self, samples: ArrayLike, *, include_bounding_box: bool=True, distance_to_plane_tolerance: float | None=None) -> RegionClassification:
        """Classify finite rows (one design per row) and return the record `{is_inside, score}`."""
        ...

    def contains(self, samples: ArrayLike) -> BooleanArray:
        """Return one inclusive membership label per finite row."""
        ...

    def expanded(self, rate: float, *, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
        """Return the region grown by `rate`, a finite nonnegative fraction of the domain widths."""
        ...

    def exact_measure(self, *, geometry_work: GeometryWorkPolicy | None=None) -> float | None:
        """Return the exact measure in design-space units, or None when only an estimate is available."""
        ...

    def geometry_change(self, other: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> RegionGeometryEvidence:
        """Compare this region with `other` on the same domain."""
        ...

    def is_subset(self, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> bool:
        """Return whether this region lies completely inside `container`."""
        ...

    def convex_hull_evidence(self, tolerance: float=1e-9, fixed_variables: ArrayLike | None=None, *, maximum_candidates: int | None=1000000) -> PlanarHullEvidence:
        """Return the vertices, facets, and measure of a planar region or of one slice."""
        ...

    @property
    def membership_box(self) -> DesignBox | None:
        """A certified box that contains every member, or None when the region declares none."""
        ...
    @staticmethod
    def pending_hull(domain: DesignBox, *, candidate: DesignBox | None=None, options: HullRegionOptions | None=None) -> CandidateRegion:
        """Return an uninitialized hull region, or a hull seeded from the `candidate` box."""
        ...

    def with_evidence(self, samples: ArrayLike) -> CandidateRegion:
        """Return the region with finite evidence rows attached by its initialization or fixed-envelope rule."""
        ...

    def facet_deficits(self, samples: ArrayLike, *, tolerance: float | None=None) -> FloatArray:
        """Return the facet deficits of a hull region before aggregate ranking."""
        ...

    @property
    def plot_envelope(self) -> DesignBox:
        """The plotting extent, as a new `DesignBox`."""
        ...

    @property
    def needs_initial_evidence(self) -> bool:
        """True when a cut or hull region still needs evidence to define its first envelope."""
        ...

    def generated(self, samples: ArrayLike, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]] | Sequence[tuple[ArrayLike, ArrayLike]], *, candidate: DesignBox | None=None) -> CandidateRegion:
        """Return the planar or corner region with new cuts and new evidence."""
        ...

    def updated(self, samples: ArrayLike, cuts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]] | Sequence[tuple[ArrayLike, ArrayLike]], *, trial: bool=False) -> CandidateRegion:
        """Return the planar or corner region with added cuts and evidence refreshed once."""
        ...


@final
class ComponentLayout:
    """An ordered partition of the design coordinates into components, with zero-based indices."""

    def __new__(cls, indices: Sequence[Sequence[int]], dimension: int, require_complete: bool=True) -> ComponentLayout:
        """Create a layout from nonempty, disjoint index lists; each list keeps its coordinate order."""
        ...

    @property
    def require_complete(self) -> bool:
        """Return whether the layout must cover every coordinate exactly once."""
        ...

    @property
    def indices(self) -> list[list[int]]:
        """Return a copy of the index lists."""
        ...

    @property
    def dimension(self) -> int:
        """Return the number of coordinates of a complete design."""
        ...

    @property
    def n_components(self) -> int:
        """Return the number of components."""
        ...

    def project_box(self, bounds: DesignBox, component: int) -> DesignBox:
        """Return the coordinates of a full-design box that belong to one component, in the component order."""
        ...

@final
class ResponseLimits:
    """Inclusive response intervals, one `[lower, upper]` pair per model output."""

    def __new__(cls, lower: ArrayLike, upper: ArrayLike) -> ResponseLimits:
        """Copy two float vectors of equal length."""
        ...

    @property
    def lower(self) -> FloatArray:
        """Return a copy of the lower endpoints; a disabled bound is negative infinity."""
        ...

    @property
    def upper(self) -> FloatArray:
        """Return a copy of the upper endpoints; a disabled bound is positive infinity."""
        ...

@final
class SelectedSurrogate:
    """The model that `select_model` chose, refitted on all accepted rows."""

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Return the `Prediction` of finite query rows."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Replace the fit with new observations and optional nonnegative row weights."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Append observations and refit."""
        ...

@final
class FilterState:
    """The saved state of a first-order filter, to continue filtering with the next chunk of samples."""

    def __new__(cls, value: float, signal_value: float, time: float, time_constant: float, *, kind: Literal['low-pass', 'derivative']='low-pass') -> FilterState:
        """Create a state from finite values; `kind` is "low-pass" (default) or "derivative"."""
        ...

    @property
    def value(self) -> float:
        """Return the last filtered output or derivative estimate."""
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
        """Return the effective time constant of the filter recurrence."""
        ...

    @property
    def kind(self) -> Literal['low-pass', 'derivative']:
        """Return the filter kind that produced this state."""
        ...

@final
class OdeEvaluation:
    """One ODE model evaluation: a finite derivative vector and an optional finite auxiliary-output vector."""

    def __new__(cls, derivative: ArrayLike, output: ArrayLike | None=None) -> OdeEvaluation:
        """Copy a finite derivative vector and an optional finite output vector."""
        ...

    @property
    def derivative(self) -> FloatArray:
        """Return a copy of the state-derivative vector."""
        ...

    @property
    def output(self) -> FloatArray | None:
        """Return a copy of the auxiliary outputs, or None when the model supplied none."""
        ...

def filter_first_order(signal: ArrayLike, times: ArrayLike, *, kind: Literal['low-pass', 'derivative']='low-pass', options: FilterOptions | None=None) -> FilterResult:
    """Filter finite signal samples at strictly increasing times; return `{values, state}`."""
    ...

def low_pass_filter_first_order(signal: ArrayLike, times: ArrayLike, time_constant: float=0.01) -> FloatArray:
    """Smooth a finite signal with a first-order low-pass filter; the first output equals the first sample."""
    ...

def derivative_with_low_pass_filter(signal: ArrayLike, times: ArrayLike, time_constant: float=0.01, *, startup_polynomial_degree: int=3) -> FloatArray:
    """Estimate the derivative of a finite signal with a first-order low-pass filter."""
    ...

def spencer_smoothing(signal: ArrayLike) -> FloatArray:
    """Smooth at least nine finite samples with the Spencer filter inside and polynomial filters at the edges."""
    ...

def integrate_ode_runge_kutta_with_outputs(ode: OdeWithOutputs, times: ArrayLike, initial_state: ArrayLike, *, external_input: ArrayLike | None=None, options: IntegrationOptions | None=None, output_policy: Literal['auto', 'required', 'disabled']='auto') -> IntegrationResult:
    """Integrate an ODE model that returns `OdeEvaluation`, and sample its auxiliary outputs at `times`."""
    ...

@final
class NativeEvaluator:
    """A stateful native evaluator: a Python model leaf, a prediction model, or a composite of other evaluators."""

    @staticmethod
    def leaf(callback: Callable[[FloatArray], DesignEvaluation]) -> NativeEvaluator:
        """Create a leaf evaluator from a Python model `callback(samples) -> DesignEvaluation`."""
        ...

    @staticmethod
    def multi_fidelity(low: NativeEvaluator, high: NativeEvaluator, decision: Callable[[FloatArray, DesignEvaluation], ArrayLike], *, physical_policy: Literal['verify-all', 'trust-low-fidelity']='trust-low-fidelity', retain_evaluations: bool=False) -> NativeEvaluator:
        """Combine a low-fidelity and a high-fidelity evaluator with a decision of the high-fidelity rows."""
        ...

    @staticmethod
    def compensation(base: NativeEvaluator, a_mask: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, options: CompensationOptions | None=None, precomputed_designs: ArrayLike | None=None, distance: Callable[[FloatArray, FloatArray], float] | None=None, distance_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, scorers: ScorerCallbacks | None=None, start_batch_row_metadata: StartBatchRowMetadata | None=None) -> NativeEvaluator:
        """Create a compensation evaluator: for each A-space row, search the bounded B-space for a valid design."""
        ...

    def __call__(self, samples: ArrayLike) -> DesignEvaluation:
        """Evaluate finite design rows and return a `DesignEvaluation`; a callback exception propagates unchanged."""
        ...

    @property
    def diagnostics(self) -> MultiFidelityDiagnostics | CompensationDiagnostics | FastForwardDiagnostics | None:
        """Return a copy of the diagnostics of the last call, or None before the first call, for plain leaves, and for an evaluator that retains no diagnostics."""
        ...

    @staticmethod
    def prediction(performance: Callable[[FloatArray], ArrayLike] | None=None, physical: Callable[[FloatArray], ArrayLike] | None=None, *, performance_default: ArrayLike | None=None, physical_default: ArrayLike | None=None, performance_conversion: DeficitConversionOptions | None=None, physical_conversion: DeficitConversionOptions | None=None, performance_range: PredictionRange | DesignBox | Literal['unrestricted', 'reject-all'] | None=None, physical_range: PredictionRange | DesignBox | Literal['unrestricted', 'reject-all'] | None=None, retain_diagnostics: bool=False) -> NativeEvaluator:
        """Create an evaluator that predicts response measures and converts them to deficits."""
        ...

@final
class StencilDifferentiationPlan:
    """A finite-difference plan for finite sample rows and distinct integer stencil offsets."""

    def __new__(cls, samples: ArrayLike, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None) -> StencilDifferentiationPlan:
        """Check the samples and the options and build the plan."""
        ...

    @property
    def evaluation_points(self) -> FloatArray:
        """The model evaluation rows, as a new array, ordered by sample and then by stencil block."""
        ...

    @property
    def step_sizes(self) -> FloatArray:
        """The requested steps before bound fitting, as a new array of shape `(samples, coordinates)`."""
        ...

    @property
    def relative_points(self) -> FloatArray:
        """The original integer offsets, as a new array, including the pruned zero-weight entries."""
        ...

    @property
    def reciprocal_condition(self) -> float:
        """The smallest reciprocal condition of the applied fitted stencils, or 1 when no stencil is applied."""
        ...

    @property
    def ill_conditioned(self) -> bool:
        """Whether `reciprocal_condition` is below 1e-12; no warning is issued."""
        ...

    @property
    def replaces_base_row(self) -> bool:
        """Whether the known `base_value` replaced planned row 0, so `evaluation_points` omits it."""
        ...

    def from_function_values(self, values: ArrayLike) -> StencilDerivativeResult:
        """Return the derivatives of one output group from stored responses aligned with `evaluation_points`."""
        ...

    def from_group_values(self, group: int, values: ArrayLike) -> StencilDerivativeResult:
        """Return the derivatives of output group `group` from stored responses aligned with `evaluation_points`."""
        ...

    def evaluate(self, model: StencilModel, *, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
        """Evaluate the plan rows with `model` and differentiate every returned response group."""
        ...
    @property
    def sample_layouts(self) -> list[StencilSampleLayout]:
        """The row layout of each sample and the fitted stencil record of each coordinate."""
        ...


@final
class AssignmentScheme:
    """An assignment scheme: canonical group labels that state which variants share a component design."""

    def __new__(cls, groups: Sequence[int]) -> AssignmentScheme:
        """Create a scheme from canonical labels in restricted-growth form; invalid labels raise `ValueError`."""
        ...

    @staticmethod
    def canonicalize(labels: Sequence[int]) -> AssignmentScheme:
        """Relabel nonnegative group labels in order of first appearance; the sharing relation does not change."""
        ...

    @property
    def groups(self) -> list[int]:
        """Return a copy of the canonical labels, in variant order."""
        ...

    @property
    def number_of_groups(self) -> int:
        """Return the number of groups."""
        ...

    @property
    def memberships(self) -> list[list[int]]:
        """Return the zero-based variant indices of each group."""
        ...

@final
class AssignmentIterator:
    """A lazy iterator over assignment schemes; its memory grows with the variant count and the restrictions only."""

    def __iter__(self) -> AssignmentIterator:
        """Return this iterator."""
        ...

    def __next__(self) -> AssignmentScheme:
        """Return the next assignment scheme, or stop after the last one."""
        ...

@final
class FunctionEvaluation:
    """The grouped outputs of one callback batch, with optional text metadata."""

    def __new__(cls, values: list[ArrayLike], *, metadata: dict[str, str] | None=None) -> FunctionEvaluation:
        """Copy the output groups and the optional metadata."""
        ...

    @staticmethod
    def single(values: ArrayLike) -> FunctionEvaluation:
        """Return an evaluation with one output group and no metadata."""
        ...

    @property
    def values(self) -> list[FloatArray]:
        """The output groups, as new arrays."""
        ...

    @property
    def metadata(self) -> dict[str, str]:
        """The application metadata, as a new dictionary."""
        ...

@final
class AffineCoefficients:
    """Affine response coefficients: `output = linear @ x + constant`, one row per output column."""

    def __new__(cls, linear: ArrayLike, constant: ArrayLike) -> AffineCoefficients:
        """Copy the coefficients and check their dimensions."""
        ...

    @property
    def linear(self) -> FloatArray:
        """The coefficients, as a new array of shape `(output_count, variable_count)`."""
        ...

    @property
    def constant(self) -> FloatArray:
        """The constants, as a new array with one value per output column."""
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        """Return the model outputs of finite design rows, one output row per design."""
        ...

@final
class QuadraticCoefficients:
    """Quadratic response coefficients: `output = x @ Q @ x + linear @ x + constant` per output column."""

    def __new__(cls, quadratic: ArrayLike, linear: ArrayLike, constant: ArrayLike) -> QuadraticCoefficients:
        """Copy the coefficients and check their dimensions."""
        ...

    @property
    def quadratic(self) -> FloatArray:
        """The quadratic coefficients, as a new array of shape `(output_count, variable_count, variable_count)`."""
        ...

    @property
    def linear(self) -> FloatArray:
        """The linear coefficients, as a new array with one row per output column."""
        ...

    @property
    def constant(self) -> FloatArray:
        """The constants, as a new array with one value per output column."""
        ...

    def evaluate(self, points: ArrayLike) -> FloatArray:
        """Return the model outputs of finite design rows, one output row per design."""
        ...

@final
class CallbackSurrogate:
    """A surrogate that fits and predicts with Python models, for every function that accepts a surrogate."""

    def __new__(cls, factory: Callable[[], CallbackModelT], *, n_predictors: int | None=None, generalized_fit: GeneralizedSurrogateFit[CallbackModelT] | None=None) -> CallbackSurrogate:
        """Create an unfitted surrogate."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Fit a fresh model to finite paired rows with optional nonnegative row weights."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Append finite paired rows to the training data and fit a fresh model to all rows."""
        ...

    def predict(self, samples: ArrayLike, *, latent: bool=False, outputs: list[int] | None=None, uncertainty: bool=True) -> Prediction:
        """Predict finite query rows and return a `Prediction`."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """Return a copy of the training data, or None before a successful fit."""
        ...

    @property
    def n_predictors(self) -> int | None:
        """Return the predictor count for adjusted R-squared, or None."""
        ...

@final
class PredictionRange:
    """The design range in which a prediction model is trusted, with the schema of its training data."""

    @staticmethod
    def from_bounds(lower: ArrayLike, upper: ArrayLike) -> PredictionRange:
        """Create an inclusive trust range from bounds of equal positive width without NaN."""
        ...

    @property
    def lower(self) -> FloatArray | None:
        """Return a copy of the lower trust endpoints, or None when the policy has no bounds."""
        ...

    @property
    def upper(self) -> FloatArray | None:
        """Return a copy of the upper trust endpoints, or None when the policy has no bounds."""
        ...

    @property
    def kind(self) -> Literal['unrestricted', 'training-box', 'trusted-box', 'training-data', 'reject-all']:
        """Return the name of the trust policy."""
        ...

    @property
    def bounds(self) -> DesignBox | None:
        """Return the trust bounds as a `DesignBox`, or None when no finite ordered box represents the policy."""
        ...

    @property
    def design_dimension(self) -> int | None:
        """Return the design width of the training data or of a supplied box, otherwise None."""
        ...

    @property
    def response_width(self) -> int | None:
        """Return the response width of the training data, or None without training data."""
        ...

@final
class TrussApplicationDefinition:
    """Shared geometry, supports, loads, and connectivity of a parametric truss."""

    def __new__(cls, node_positions: ArrayLike, prescribed_displacements: ArrayLike, node_forces: ArrayLike, connectivity: ArrayLike) -> TrussApplicationDefinition:
        """Copy and check the definition."""
        ...

    @property
    def node_positions(self) -> FloatArray:
        """The node coordinates, as a new array; NaN marks a movable coordinate."""
        ...

    @property
    def prescribed_displacements(self) -> FloatArray:
        """The prescribed displacements, as a new array; NaN marks a free coordinate."""
        ...

    @property
    def node_forces(self) -> FloatArray:
        """The nodal loads, as a new array."""
        ...

    @property
    def connectivity(self) -> NDArray[np.uintp]:
        """The zero-based element end nodes, as a new array of shape `(elements, 2)`."""
        ...

@final
class PreparedDistanceMetric:
    """A distance metric with fixed parameters, ready for repeated comparisons."""

    def __new__(cls, dimension: int, *, options: DistanceOptions | None=None) -> PreparedDistanceMetric:
        """Prepare a metric for `dimension` coordinates from an options dictionary."""
        ...

    @staticmethod
    def from_population(samples: ArrayLike, *, metric: Literal['mahalanobis', 'seuclidean']='mahalanobis') -> PreparedDistanceMetric:
        """Prepare a statistical metric from the unbiased statistics of finite sample rows."""
        ...

    @property
    def dimension(self) -> int:
        """Return the number of coordinates; it can be zero when the metric allows it."""
        ...

    @property
    def metric(self) -> EffectiveDistanceMetric:
        """Return the metric name and its parameters as a dictionary."""
        ...

    def pairwise(self, first: ArrayLike, second: ArrayLike, *, workers: int=1) -> FloatArray:
        """Return the matrix of distances between the rows of two finite sample matrices of equal width."""
        ...

    def distance(self, first: ArrayLike, second: ArrayLike) -> float:
        """Return the distance between two finite coordinate vectors."""
        ...

@final
class MmaSubproblem:
    """A convex reciprocal approximation of the method of moving asymptotes (MMA), in physical coordinates."""

    def __new__(cls, initial_point: ArrayLike, positive_coefficients: ArrayLike, negative_coefficients: ArrayLike, constants: ArrayLike, lower_asymptote: ArrayLike, upper_asymptote: ArrayLike, bounds: DesignBox, *, equality_initial_values: ArrayLike | None=None, equality_gradients: ArrayLike | None=None) -> MmaSubproblem:
        """Copy finite coefficients, a move box of positive width, and optional affine equalities."""
        ...

    @property
    def initial_point(self) -> FloatArray:
        """Return a copy of the expansion point."""
        ...

    @property
    def positive_coefficients(self) -> FloatArray:
        """Return a copy of the coefficients p of the upper asymptote terms, one row per response."""
        ...

    @property
    def negative_coefficients(self) -> FloatArray:
        """Return a copy of the coefficients q of the lower asymptote terms, one row per response."""
        ...

    @property
    def constants(self) -> FloatArray:
        """Return a copy of the constant of each response."""
        ...

    @property
    def lower_asymptote(self) -> FloatArray:
        """Return a copy of the lower asymptotes."""
        ...

    @property
    def upper_asymptote(self) -> FloatArray:
        """Return a copy of the upper asymptotes."""
        ...

    @property
    def bounds(self) -> DesignBox:
        """Return a copy of the move box."""
        ...

    @property
    def equality_initial_values(self) -> FloatArray:
        """Return a copy of the equality values at the expansion point."""
        ...

    @property
    def equality_gradients(self) -> FloatArray:
        """Return a copy of the equality gradients, one row per equality."""
        ...


@final
class RunArchive:
    """Immutable run data: named real arrays of any shape and typed scalar metadata, stored as a versioned ZIP archive."""

    def __new__(cls, arrays: dict[str, ArrayLike], *, metadata: dict[str, MetadataScalar] | None=None) -> RunArchive:
        """Copy the arrays and the metadata."""
        ...

    @property
    def arrays(self) -> dict[str, FloatArray]:
        """The arrays, as a new dictionary of new arrays."""
        ...

    @property
    def metadata(self) -> dict[str, MetadataScalar]:
        """The metadata, as a new dictionary; None, bool, int, float, and str stay distinct."""
        ...

    def encode(self, *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> bytes:
        """Return the archive as bytes."""
        ...

    def write(self, path: str | PathLike[str], *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> None:
        """Write the archive to `path`; the parent folder must exist."""
        ...

    @staticmethod
    def decode(data: bytes, *, limits: ArchiveLimits | None=None) -> RunArchive:
        """Return the archive decoded from bytes; a malformed structure or an unsupported schema raises `ValueError`."""
        ...

    @staticmethod
    def read(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive:
        """Return the archive read from `path`."""
        ...

@final
class WorkbookCell:
    """One typed workbook cell; an empty cell differs from zero, empty text, and NaN."""

    def __new__(cls, kind: WorkbookCellKind, value: MetadataScalar=None) -> WorkbookCell:
        """Check the kind and copy the value."""
        ...

    @property
    def kind(self) -> WorkbookCellKind:
        """The cell kind; it is never inferred from the text."""
        ...

    @property
    def value(self) -> MetadataScalar:
        """The cell value, or None for an empty cell."""
        ...

@final
class Workbook:
    """Immutable ordered workbook sheets of `WorkbookCell` rows, with bounded XLSX and ODS persistence."""

    def __new__(cls, sheets: dict[str, Sequence[Sequence[WorkbookCell]]]) -> Workbook:
        """Copy the sheets and check every cell."""
        ...

    @property
    def sheets(self) -> dict[str, list[list[WorkbookCell]]]:
        """The sheets, as a new dictionary of new rows; the sheet order and the row lengths stay."""
        ...

    @staticmethod
    def read(path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> Workbook:
        """Read an XLSX or ODS file; a formula cell gives its saved result."""
        ...

    def write(self, path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> None:
        """Write the sheets as XLSX literal values; reserved markers keep nonfinite numbers, errors, and dates."""
        ...

    def model_data(self, quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData:
        """Return the paired design and response arrays of a one- or two-sheet workbook."""
        ...

@final
class SpreadsheetValue:
    """A parsed spreadsheet literal: a number, bool, text, matrix, or nested cells."""

    def __new__(cls, kind: SpreadsheetKind, value: float | bool | str | ArrayLike | Sequence[Sequence[SpreadsheetValue]]) -> SpreadsheetValue:
        """Check the kind and copy the value."""
        ...

    @property
    def kind(self) -> SpreadsheetKind:
        """The literal kind; no text or matrix is evaluated as code."""
        ...

    @property
    def value(self) -> float | bool | str | FloatArray | list[list[SpreadsheetValue]]:
        """The value: a copied scalar or matrix, or new rows of nested literals."""
        ...

@final
class SvgPlot:
    """An SVG document with the counts of drawn and omitted items."""

    @property
    def svg(self) -> str:
        """Return the self-contained SVG text."""
        ...

    @property
    def plotted(self) -> int:
        """Return the number of finite items drawn."""
        ...

    @property
    def skipped(self) -> int:
        """Return the number of omitted items."""
        ...

    @property
    def hidden_back_faces(self) -> int:
        """Return the number of surface triangles that `plotted` counts but the document does not write."""
        ...

    def write(self, path: str | PathLike[str]) -> None:
        """Write the SVG text to `path`; the parent folder must exist, and a failure raises `OSError`."""
        ...

    def with_embedded_font(self) -> SvgPlot:
        """Return a copy whose SVG embeds the CMU Serif glyphs that its text uses."""
        ...

    def with_description(self, title: str='', description: str='') -> SvgPlot:
        """Return a copy with an accessible name and description that state what the figure shows."""
        ...

@final
class ContourData:
    """Contour segments of sampled level sets."""

    @property
    def segments(self) -> list[ContourSegment]:
        """Return a new list of segment dicts, with the level and the two endpoints, in generation order."""
        ...

    @property
    def skipped_cells(self) -> int:
        """Return the number of grid cells omitted because a sampled corner was nonfinite."""
        ...

    def svg(self, *, color_label: str="", figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
        """Draw the contours as an `SvgPlot`."""
        ...

@final
class IsosurfaceData:
    """Isosurface triangles of sampled level sets; they describe an interpolant, not exact model normals."""

    @property
    def triangles(self) -> list[LevelTriangle]:
        """Return a new list of triangle dicts, with the level and three finite vertices."""
        ...

    @property
    def skipped_cells(self) -> int:
        """Return the number of voxels omitted because a corner sample was nonfinite."""
        ...

@final
class Scene3d:
    """A three-dimensional scene of points, lines, triangles, and labels for orthographic rendering."""

    def __new__(cls, *, points: Sequence[Point3d] | None=None, lines: Sequence[Line3d] | None=None, triangles: Sequence[Triangle3d] | None=None, labels: Sequence[Label3d] | None=None, legend: Sequence[SceneLegendEntry] | None=None, axis_limits: Sequence[Sequence[float]] | None=None, title: str='') -> Scene3d:
        """Create a scene from point, line, triangle, label, and legend dictionaries."""
        ...

    @property
    def definition(self) -> SceneDefinition:
        """Return a new dict of the primitives; changing it does not change the scene."""
        ...

    def svg(self, *, camera: Camera3d | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
        """Draw the scene with parallel viewing rays and depth sorting."""
        ...

@final
class GridResponse(Generic[MetadataT]):
    """The response of a grid callback: one primary column, optional secondary values, and opaque metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[GridResponse[MetadataT]]:
        """Support the type hint `GridResponse[Metadata]`; every parameter gives the same class."""
        ...

    def __new__(cls, primary: ArrayLike, secondary: ArrayLike | None=None, metadata: MetadataT | None=None) -> GridResponse[MetadataT]:
        """Copy one finite primary column and optional row-aligned secondary values with zero or one column."""
        ...

    @property
    def primary(self) -> FloatArray:
        """Return a copy of the primary column."""
        ...

    @property
    def secondary(self) -> FloatArray | None:
        """Return a copy of the secondary values, or None."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Return the metadata object by identity, or None."""
        ...

@final
class FunctionalCurve:
    """A curve that a custom interpolator factory built; the factory decides the shapes and the extrapolation."""

    def __call__(self, queries: ArrayLike) -> FloatArray:
        """Evaluate the curve at a real query array or scalar and return a copy of the output."""
        ...

@final
class FixedVariableMapping:
    """A mapping from reduced design rows (the free coordinates) to full designs with prescribed fixed coordinates."""

    def __new__(cls, coordinates: Sequence[float | None], *, mapping: Callable[[FloatArray], MappingResponse] | None=None) -> FixedVariableMapping:
        """Create the mapping from a nonempty list with one entry per full coordinate."""
        ...

    @classmethod
    def from_mask(cls, is_fixed: ArrayLike, fixed_values: ArrayLike, *, mapping: Callable[[FloatArray], MappingResponse] | None=None) -> FixedVariableMapping:
        """Create the mapping from a Boolean mask of the fixed coordinates and one finite value per True entry."""
        ...

    @property
    def free_dimension(self) -> int:
        """Return the number of free coordinates, the column count of the reduced rows."""
        ...

    @property
    def free_indices(self) -> list[int]:
        """Return the zero-based full indices of the free coordinates, in increasing order."""
        ...

    def expand(self, samples: ArrayLike) -> FloatArray:
        """Return the full designs of finite reduced rows, with the fixed values inserted."""
        ...

    def reduce_bounds(self, lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Remove the fixed coordinates from two finite full-width bound vectors."""
        ...

    def transform_design_data(self, *, lower_bound: ArrayLike | None=None, upper_bound: ArrayLike | None=None, initial_design: ArrayLike | None=None, component_indices: Sequence[Sequence[int]] | None=None) -> FixedVariableDesignData:
        """Reduce optional full-design vectors to the free coordinates and remap the component index groups."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Expand the reduced rows, call `mapping` with the full designs, and return its `MappingResponse`."""
        ...

@final
class ContinuousVariableMapping:
    """A mapping from design rows to functional variables (curves), optionally followed by a Python system model."""

    def __new__(cls, variables: Sequence[FunctionalVariable], *, mapping: FunctionalModel | None=None, method: Literal['pchip', 'linear'] | None=None, extrapolate: bool | None=None, interpolator_factory: InterpolatorFactory | None=None) -> ContinuousVariableMapping:
        """Create the mapping from `FunctionalVariable` records and an optional system model `mapping`."""
        ...

    @classmethod
    def from_design_spaces(cls, base_variable_bounds: ArrayLike, functional_bounds: ArrayLike, initial_design: ArrayLike, *, mapping: FunctionalModel | None=None, options: ContinuousMappingOptions | None=None, interpolator_factory: InterpolatorFactory | None=None) -> ContinuousMappingSetup:
        """Create the mapping and the expanded design data from the bounds of each functional variable."""
        ...

    @property
    def n_discrete_values(self) -> int:
        """Return the design width: the free nodal values after fixed support points remove coincident nodes."""
        ...

    def set_method(self, method: Literal['pchip', 'linear']) -> None:
        """Set the native interpolation to "pchip" or "linear"; a mapping with a custom factory raises an error."""
        ...

    def set_extrapolate(self, enabled: bool) -> None:
        """Allow or forbid native extrapolation beyond the support."""
        ...

    def build_functions(self, samples: ArrayLike) -> list[list[FunctionalCurveHandle]]:
        """Return one list of curves per finite design row; an empty batch makes no factory call."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Build the curves, call `mapping`, and require a `MappingResponse` with one row per design."""
        ...

@final
class MappingResult(Generic[MetadataT]):
    """The response of a mapping: optional performance and physical feasibility groups and optional metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[MappingResult[MetadataT]]:
        """Return the class itself, so that `MappingResult[T]` works as a type annotation."""
        ...

    def __new__(cls, n_samples: int, performance: ArrayLike | None=None, physical_feasibility: ArrayLike | None=None, metadata: MetadataT | None=None) -> MappingResult[MetadataT]:
        """Create a result for `n_samples` designs."""
        ...

    @property
    def n_samples(self) -> int:
        """Return the number of designs, also when both groups are absent."""
        ...

    @property
    def performance(self) -> FloatArray | None:
        """Return a copy of the performance measures, or None when the group is absent."""
        ...

    @property
    def physical_feasibility(self) -> FloatArray | None:
        """Return a copy of the physical feasibility measures, or None when the group is absent."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Return the metadata object itself, or None."""
        ...

    def to_response(self) -> MappingResponse:
        """Return a `MappingResponse` in which an absent group has zero columns; this result does not change."""
        ...

@final
class MeasureOutput(Generic[MetadataT]):
    """The output of a separate physical feasibility function: real measure rows and optional metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[MeasureOutput[MetadataT]]:
        """Return the class itself, so that `MeasureOutput[T]` works as a type annotation."""
        ...

    def __new__(cls, values: ArrayLike, metadata: MetadataT | None=None) -> MeasureOutput[MetadataT]:
        """Create an output from real measure rows and an optional metadata object."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return a copy of the measure rows; +inf marks a design that the function rejects."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Return the metadata object itself, or None."""
        ...

@final
class MappingPrediction(Generic[OutputT]):
    """The output of a custom predictor: the predicted means and the model output object."""

    @classmethod
    def __class_getitem__(cls, _output_type: type[OutputT]) -> type[MappingPrediction[OutputT]]:
        """Return the class itself, so that `MappingPrediction[T]` works as a type annotation."""
        ...

    def __new__(cls, values: ArrayLike, output: OutputT) -> MappingPrediction[OutputT]:
        """Create a prediction from the predicted means (one row per design) and a model output object."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return a copy of the predicted means."""
        ...

    @property
    def output(self) -> OutputT:
        """Return the model output object itself."""
        ...

@final
class CallableMapping(Generic[SystemT, FeasibilityT]):
    """A mapping from a Python system function, with an optional separate physical feasibility source."""

    @classmethod
    def __class_getitem__(cls, _metadata_types: tuple[type[SystemT], type[FeasibilityT]]) -> type[CallableMapping[SystemT, FeasibilityT]]:
        """Return the class itself, so that `CallableMapping[S, F]` works as a type annotation."""
        ...

    def __new__(cls, system_function: Callable[[FloatArray], MappingResult[SystemT]], *, feasibility_function: Callable[[FloatArray], MeasureOutput[FeasibilityT]] | None=None, default_feasibility: ArrayLike | None=None) -> CallableMapping[SystemT, FeasibilityT]:
        """Create the mapping from a system function and optional physical feasibility sources."""
        ...

    def response(self, samples: ArrayLike) -> MappingResult[SystemT | CallableMappingMetadata[SystemT, FeasibilityT]]:
        """Return the `MappingResult` of finite design rows; an absent group stays None."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Return the `MappingResponse` of finite design rows and keep its metadata in `last_output`."""
        ...

    @property
    def last_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None:
        """Return the metadata of the last successful call of the object, or None; `response` does not change it."""
        ...

    def take_output(self) -> SystemT | CallableMappingMetadata[SystemT, FeasibilityT] | None:
        """Return the metadata of the last call of the object and clear it."""
        ...

@final
class SurrogateMapping(Generic[PerformanceT, FeasibilityT]):
    """A mapping whose measure groups come from surrogate predictions or default rows."""

    @classmethod
    def __class_getitem__(cls, _output_types: tuple[type[PerformanceT], type[FeasibilityT]]) -> type[SurrogateMapping[PerformanceT, FeasibilityT]]:
        """Return the class itself, so that `SurrogateMapping[P, F]` works as a type annotation."""
        ...

    def __new__(cls, *, performance_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[PerformanceT]] | None=None, feasibility_model: Surrogate | CallbackSurrogate | Callable[[FloatArray], MappingPrediction[FeasibilityT]] | None=None, default_performance: ArrayLike | None=None, default_feasibility: ArrayLike | None=None, performance_trusted_range: ArrayLike | None=None, feasibility_trusted_range: ArrayLike | None=None, mean_only: bool=False, performance_measure_index: Sequence[int] | None=None, feasibility_measure_index: Sequence[int] | None=None) -> SurrogateMapping[PerformanceT, FeasibilityT]:
        """Create the mapping from optional models and optional finite default rows."""
        ...

    def response(self, samples: ArrayLike) -> MappingResult[SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction]]:
        """Return the `MappingResult` of finite design rows; its metadata is the surrogate metadata dict."""
        ...

    def __call__(self, samples: ArrayLike) -> MappingResponse:
        """Return the `MappingResponse` of finite design rows and keep its metadata in `last_output`."""
        ...

    @property
    def last_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None:
        """Return the metadata of the last successful call of the object, or None before the first call."""
        ...

    def take_output(self) -> SurrogateMappingMetadata[PerformanceT | Prediction, FeasibilityT | Prediction] | None:
        """Return the metadata of the last call of the object and clear it."""
        ...

@final
class RegionMetadata:
    """Data-only metadata of a dynamic region; it holds no provider code and does not promise portable restoration."""

    @staticmethod
    def from_json(metadata: str) -> RegionMetadata:
        """Parse JSON metadata."""
        ...

    def to_json(self) -> str:
        """Encode the metadata as JSON; provider code and captured state are not part of it."""
        ...

    @property
    def snapshot(self) -> DynamicRegionSnapshot:
        """Return a copy of the configuration snapshot, with `DesignBox` objects and copied evidence arrays."""
        ...

    @property
    def data(self) -> RegionMetadataData:
        """Return a copy of all metadata fields, with the executable and portable-restoration flags (both False)."""
        ...

@final
class RegionRegistry:
    """A registry of restore callbacks for `RegionMetadata`; a metadata name never imports or runs code by itself."""

    def __new__(cls) -> RegionRegistry:
        """Create an empty registry; a restore succeeds only after a matching entry is registered."""
        ...

    def register(self, key: str, version: int, restore: Callable[[DynamicRegionSnapshot], DynamicRegionProvider], *, snapshot: RegionSnapshotCallback | None=None, immutable: bool=False) -> None:
        """Register `restore(snapshot)` for a descriptor `key` and `version`."""
        ...

    def restore(self, metadata: RegionMetadata) -> CandidateRegion:
        """Restore a region through the entry of the matching key and version."""
        ...

@final
class DynamicRegionCut:
    """A custom cut that a dynamic region proposed; it applies only to the region that proposed it."""

    @property
    def metadata(self) -> RegionJson:
        """Return a copy of the data-only cut metadata."""
        ...

    @property
    def source_snapshot(self) -> int:
        """Return the identity of the source region in this process; it does not prove equal geometry elsewhere."""
        ...

    @property
    def descriptor(self) -> RegionDescriptor:
        """Return a copy of the provider descriptor."""
        ...

@final
class ValidationPlan:
    """A fixed cross-validation plan over the accepted rows (the rows left after nonfinite rows are removed)."""

    def __new__(cls, observation_count: int, folds: Sequence[ValidationSplit]) -> ValidationPlan:
        """Create a plan for `observation_count` accepted rows from a list of fold dicts."""
        ...

    @property
    def observation_count(self) -> int:
        """Return the number of accepted rows of the plan."""
        ...

    @property
    def folds(self) -> list[ValidationSplit]:
        """Return new fold dicts, in plan order and with the index order of each fold."""
        ...

@final
class LearningEvaluation(Generic[MetadataT]):
    """One batch of physical evaluations: optional performance and physical feasibility rows and opaque metadata."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[LearningEvaluation[MetadataT]]:
        """Support the type hint `LearningEvaluation[Metadata]`; every parameter gives the same class."""
        ...

    def __new__(cls, performance: ArrayLike | None=None, physical_feasibility: ArrayLike | None=None, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        """Copy the optional row-aligned channels; NaN raises `ValueError`, and signed infinity is valid."""
        ...

    @staticmethod
    def from_response(response: MappingResponse, metadata: MetadataT | None=None) -> LearningEvaluation[MetadataT]:
        """Copy both channels of a `MappingResponse` and keep `metadata` by identity."""
        ...

    @property
    def performance(self) -> FloatArray | None:
        """Return a copy of the performance rows, or None when unavailable."""
        ...

    @property
    def physical_feasibility(self) -> FloatArray | None:
        """Return a copy of the physical feasibility rows, or None when unavailable."""
        ...

    @property
    def metadata(self) -> MetadataT | None:
        """Return the opaque metadata object by identity, or None when absent."""
        ...

@final
class WorkflowClassifier:
    """A classifier for `train_classifier_workflow`, with its Boolean labels stored as 0/1 targets."""

    def __new__(cls, classifier: Classifier) -> WorkflowClassifier:
        """Wrap a copy of an unfitted `Classifier` configuration."""
        ...

    @staticmethod
    def from_fitted(classifier: Classifier, samples: ArrayLike, labels: ArrayLike, predicate: ClassificationPredicate) -> WorkflowClassifier:
        """Wrap a fitted classifier with its finite training designs and Boolean labels, without fitting again."""
        ...

    def fit(self, samples: ArrayLike, measures: ArrayLike, *, weights: ArrayLike | None=None) -> None:
        """Fit 0/1 targets in a one-column array; the targets become Boolean labels."""
        ...

    def update(self, samples: ArrayLike, measures: ArrayLike, *, combined_weights: ArrayLike | None=None) -> None:
        """Append rows with 0/1 targets and fit the classifier again on all rows."""
        ...

    def predict(self, samples: ArrayLike) -> Prediction:
        """Return the signed decisions as a one-column `Prediction` without standard deviation."""
        ...

    def classify(self, samples: ArrayLike) -> ClassificationPrediction:
        """Classify finite rows, as `Classifier.classify` does."""
        ...

    @property
    def classifier(self) -> Classifier:
        """Return a copy of the wrapped `Classifier`, with its fit diagnostics."""
        ...

    @property
    def labels(self) -> BoolArray | None:
        """Return a copy of the Boolean training labels, or None before a successful fit."""
        ...

    @property
    def training_data(self) -> TrainingData | None:
        """Return a copy of the training data with 0/1 targets, as `CallbackSurrogate.training_data` does."""
        ...

    @property
    def predicate(self) -> ClassificationPredicate | None:
        """Return the `ClassificationPredicate` that made the labels, or None before a workflow supplies it."""
        ...

@final
class XRayInputSnapshot:
    """A versioned JSON declaration of the inputs that affect the results of an evaluator or sampler."""

    def __new__(cls, version: str, inputs: Mapping[str, XRayJsonValue], *, complete: bool) -> XRayInputSnapshot:
        """Copy and check the declaration."""
        ...

    @property
    def version(self) -> str:
        """The declaration protocol version."""
        ...

    @property
    def inputs(self) -> dict[str, XRayJsonValue]:
        """The declared inputs as JSON-compatible containers; None marks an unavailable value."""
        ...

    @property
    def complete(self) -> bool:
        """The author's completeness claim."""
        ...

@final
class XRaySamplingOutcome:
    """The return value of a custom X-Ray sampler: design rows and optional prediction work."""

    def __new__(cls, samples: ArrayLike, *, prediction_work: XRayPredictionWork | None=None) -> XRaySamplingOutcome:
        """Copy and check the outcome."""
        ...

    @property
    def samples(self) -> FloatArray:
        """The design rows, as a new array."""
        ...

    @property
    def prediction_work(self) -> XRayPredictionWork | None:
        """The reported prediction work `{rows, batches}`, or None when it is unknown."""
        ...

@final
class XRayJobControl:
    """Cooperative cancellation, completed-work progress, and a time allowance for one X-Ray job."""

    def __new__(cls, maximum_seconds: float) -> XRayJobControl:
        """Start the clock."""
        ...

    def cancel(self) -> None:
        """Request cancellation at the next cooperative check."""
        ...

    def check(self) -> None:
        """Raise when the job is cancelled (`RuntimeError`) or the time allowance has passed (`TimeoutError`)."""
        ...

    @property
    def progress(self) -> XRayProgress:
        """The completed progress, as the dictionary of `compute_xray_projections`."""
        ...

    @property
    def cancellation_requested(self) -> bool:
        """True after `cancel`; the time allowance does not change it."""
        ...

    @property
    def maximum_seconds(self) -> float:
        """The time allowance in seconds."""
        ...

@final
class CheckedXRayResult(Generic[MetadataT]):
    """A complete X-Ray result and its producing inputs, kept until a session commits it."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[CheckedXRayResult[MetadataT]]:
        """Return the class itself for `CheckedXRayResult[T]`."""
        ...

    @property
    def kind(self) -> XRayResultKind:
        """The operation of the result: "projections", "optimization", or "stored-trim"."""
        ...

    @property
    def evidence(self) -> XRayResultEvidence[MetadataT]:
        """The numerical evidence, as a new dictionary."""
        ...

    @property
    def candidate_box(self) -> DesignBox | None:
        """The candidate box of an optimization or a stored trim, or None for projections."""
        ...

@final
class XRaySession(Generic[MetadataT]):
    """A live X-Ray study: a domain, its Python evaluator and sampler, and its committed evidence."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRaySession[MetadataT]]:
        """Return the class itself for `XRaySession[T]`."""
        ...

    def __new__(cls, domain: XRayDomain, evaluator: XRayEvaluator[MetadataT] | None=None, *, sampler: XRaySampler | None=None, protocol_version: str='python-configuration-v1') -> XRaySession[MetadataT]:
        """Copy the domain and bind the optional collaborators."""
        ...

    def bind_evaluator(self, evaluator: XRayEvaluator[MetadataT]) -> None:
        """Bind an evaluator and its live `configuration_snapshot` declaration; no sample row is evaluated."""
        ...

    def bind_sampler(self, sampler: XRaySampler | None=None) -> None:
        """Bind a custom sampler and its live declaration; None restores the sampler of the configuration."""
        ...

    @property
    def domain(self) -> XRayDomain:
        """A copy of the session domain with the live observers, the identity, and the revision."""
        ...

    def replace_configuration_json(self, configuration: str) -> None:
        """Replace the complete JSON configuration in one step."""
        ...

    def set_solution_box(self, bounds: DesignBox) -> None:
        """Replace the solution box; it must have the dimension of the domain and lie inside the design space."""
        ...

    def set_sampling(self, id: str, *, version: str='1', options: Mapping[str, XRayJsonValue] | None=None) -> None:
        """Select the projection sampling policy."""
        ...

    def set_optimization_options(self, options: BoxSsoOptions) -> None:
        """Set the box SSO options of the configuration (`BoxSsoOptions` keys)."""
        ...

    @property
    def optimization_work_plan(self) -> XRayOptimizationWorkPlan:
        """The planned optimization rows and array work, as JSON-compatible values; no model is evaluated."""
        ...

    def compute_projections(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Compute the projections of the session domain and return a checked result; the live session does not change."""
        ...

    def trim_stored_box(self, *, options: BoxSsoOptions | None=None, seed: int=0, measure: Callable[[DesignBox, float | None], float] | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None) -> XRayStoredBoxResult:
        """Shrink a box around the valid stored rows; the session does not change."""
        ...

    def compute_optimization(self, *, seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Compute a box SSO candidate on the session domain and return a checked result with its arrays, counts, and producing inputs."""
        ...

    def relabel_projections(self, *, scope: Literal['labels', 'labels-and-limits']='labels', seed: int=0, control: XRayJobControl | None=None, maximum_seconds: float | None=None) -> CheckedXRayResult[MetadataT]:
        """Relabel the retained model projections for the current inputs without a sampler or model call."""
        ...

    def commit(self, result: CheckedXRayResult[MetadataT]) -> None:
        """Install a checked result when its producing inputs still match the live session."""
        ...

    @property
    def projection_result(self) -> CheckedXRayResult[MetadataT] | None:
        """The retained projection result, also when it is history; None without evidence."""
        ...

    @property
    def optimization_result(self) -> CheckedXRayResult[MetadataT] | None:
        """The retained optimization result; None without evidence."""
        ...

    @property
    def projections_configuration_status(self) -> XRayConfigurationStatus:
        """The freshness record of the retained projections, from the input declarations; no sample row is evaluated."""
        ...

    @property
    def optimization_configuration_status(self) -> XRayConfigurationStatus:
        """The freshness record of the accepted optimization configuration."""
        ...

    @property
    def projections_current(self) -> bool:
        """True when the retained projections match the numerical inputs; undeclared inputs stay unverifiable."""
        ...

    @property
    def optimization_current(self) -> bool:
        """True when the retained optimization matches the installed candidate box and the live declarations."""
        ...

    def discard_optimization(self) -> None:
        """Discard the retained optimization; the domain and the projection evidence stay."""
        ...

    def select_nearest(self, projection_index: int, x: float, y: float) -> XRaySelectedSample:
        """Select the retained full design nearest to a point of one projection; no model is called."""
        ...

    @property
    def selected(self) -> XRaySelectedSample | None:
        """The selected sample `{projection_index, sample_index, values, performance_deficit, physical_deficit, performance_measure, physical_measure}`, or None."""
        ...

    def session_json(self) -> bytes:
        """Return the versioned session JSON as bytes; stale evidence raises before any byte is returned."""
        ...

    @staticmethod
    def from_session_json(data: bytes, *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        """Restore a session from versioned JSON bytes, with no executable model and no invented detail arrays."""
        ...

    @staticmethod
    def read_session(path: str | PathLike[str], *, limits: XRayResourceLimits | None=None, input_limits: XRaySessionInputLimits | None=None) -> XRaySession[XRayJsonValue]:
        """Read and check a session file; the parameters are those of `from_session_json`."""
        ...

    def results_csv(self) -> bytes:
        """Return the quoted CSV bytes of the current projections; signed infinite deficits stay explicit."""
        ...

    def results_workbook(self) -> bytes:
        """Return the XLSX bytes of the results workbook of the current projections."""
        ...

    def export_results_workbook(self, path: str | PathLike[str]) -> None:
        """Write the results workbook of `results_workbook` to a new file."""
        ...

    def projection_svg(self, projection_index: int, *, width: int=720, height: int=540) -> SvgPlot:
        """Render one current projection as a bounded SVG (scalable vector graphics) document without a window."""
        ...

    def projection_style(self) -> ProjectionStyle:
        """Return the projection style of the session configuration, for `projection_svg_with_style`."""
        ...

    def projection_svg_with_style(self, projection_index: int, style: ProjectionStyle, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
        """Render one current projection with a caller style."""
        ...

    def export_csv(self, path: str | PathLike[str]) -> None:
        """Write the current sample tables as CSV to a new path."""
        ...

    def export_svg(self, path: str | PathLike[str], projection_index: int, *, width: int=720, height: int=540) -> None:
        """Write one current SVG panel to a new path, within the encoded-byte limits; the parameters follow `projection_svg`."""
        ...

    def export_session(self, path: str | PathLike[str]) -> None:
        """Write the versioned session evidence to a new path; an existing file raises `OSError`."""
        ...

    def export_bundle(self, path: str | PathLike[str]) -> list[Path]:
        """Write the CSV, the session JSON, and every SVG panel into a new directory within one combined byte limit; return the written paths."""
        ...

    def diagnostic_archive(self) -> RunArchive:
        """Return the SSO diagnostic archive as a `RunArchive`, with retained empty arrays and explicit missing metadata."""
        ...

    def diagnostic_archive_bytes(self, *, compression: Literal['deflated', 'stored']='deflated') -> bytes:
        """Return the diagnostic archive as bytes, with exact floating-point bit patterns."""
        ...

    def export_diagnostics(self, path: str | PathLike[str], *, compression: Literal['deflated', 'stored']='deflated') -> None:
        """Write the diagnostic archive to a new path; `compression` is that of `diagnostic_archive_bytes`."""
        ...

    def write_workbook(self, path: str | PathLike[str], *, workbook_limits: WorkbookLimits | None=None) -> None:
        """Write the five-sheet X-Ray configuration workbook to a new path; `workbook_limits` are the limits of `Workbook` (default None)."""
        ...

@final
class XRayEvaluatorRegistry(Generic[MetadataT]):
    """Python factories that construct X-Ray evaluators and samplers on a background worker."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayEvaluatorRegistry[MetadataT]]:
        """Return the class itself for `XRayEvaluatorRegistry[T]`."""
        ...

    def __new__(cls) -> XRayEvaluatorRegistry[MetadataT]:
        """Create an empty registry."""
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayEvaluatorFactory[MetadataT], *, inputs: None=None) -> None:
        """Register an evaluator factory under a unique ID."""
        ...

    @overload
    def register_evaluator_factory(self, id: str, version: str, factory: XRayInputEvaluatorFactory[MetadataT], *, inputs: XRayInputProvider) -> None:
        """Register an evaluator factory under a unique ID."""
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRaySamplerFactory, *, inputs: None=None) -> None:
        """Register a custom sampler factory under a unique ID."""
        ...

    @overload
    def register_sampler_factory(self, id: str, version: str, factory: XRayInputSamplerFactory, *, inputs: XRayInputProvider) -> None:
        """Register a custom sampler factory under a unique ID."""
        ...

    @property
    def models(self) -> list[tuple[str, str]]:
        """The registered evaluator `(id, version)` pairs, in name order."""
        ...

    @property
    def sampler_policies(self) -> list[tuple[str, str]]:
        """The registered sampler `(id, version)` pairs and the built-in "uniform" and "latin-hypercube" policies, in name order."""
        ...

    def bind_session(self, session: XRaySession[MetadataT]) -> None:
        """Bind the selected live input declarations to the session; no model is constructed and no numerical work starts."""
        ...

@final
class XRayWorker(Generic[MetadataT]):
    """Run one X-Ray calculation in the background, with its own channel for the original Python exceptions."""

    @classmethod
    def __class_getitem__(cls, _metadata_type: type[MetadataT]) -> type[XRayWorker[MetadataT]]:
        """Return the class itself for `XRayWorker[T]`."""
        ...

    def __new__(cls) -> XRayWorker[MetadataT]:
        """Create an idle worker."""
        ...

    def start(self, kind: XRayJobKind, session: XRaySession[MetadataT], registry: XRayEvaluatorRegistry[MetadataT], *, seed: int=0) -> None:
        """Start a background job on a copy of the session domain."""
        ...

    @property
    def is_busy(self) -> bool:
        """True while an unfinished or unread job owns this worker, also during a cooperative cancellation."""
        ...

    @property
    def kind(self) -> XRayJobKind | None:
        """The kind of the active job: "projections", "optimization", or "relabel"; None when idle."""
        ...

    @property
    def progress(self) -> XRayProgress | None:
        """The completed progress of the active job as the dictionary of `compute_xray_projections`, or None when idle."""
        ...

    def cancel(self) -> None:
        """Request a cooperative cancellation."""
        ...

    def poll(self) -> CheckedXRayResult[MetadataT] | None:
        """Return the complete result without waiting, or None while the job runs or the worker is idle."""
        ...

    @property
    def completion_progress(self) -> XRayProgress | None:
        """The progress at completion after `poll`, also for a failed job; None when there is no report or the report failed."""
        ...

@final
class ScheduledSelector:
    """A regional sampler configuration for the scheduled limit and exploration requests of a learning workflow."""

    def __new__(cls, method: Literal['random', 'line-search', 'optimal']='random', *, candidate_count: int | None=None, ray_count: int | None=None, options: RegionalPoolOptions | LineSearchSamplingOptions | OptimalSamplingOptions | None=None, sampler: DesignBoxSampler | None=None, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> ScheduledSelector:
        """Check the method, its controls, and the callables."""
        ...

    @property
    def method(self) -> Literal['random', 'line-search', 'optimal']:
        """The sampler method: "random", "line-search", or "optimal"."""
        ...

@final
class ComponentStrategyCut:
    """One candidate cut of a component region, as a ranker receives it."""

    @property
    def kind(self) -> Literal['planar', 'corner', 'dynamic']:
        """Return the name of the cut variant."""
        ...

    @property
    def description(self) -> ComponentCutDescription:
        """Return a copy of the cut as a tagged dict of data."""
        ...

def differentiate_stencil(samples: ArrayLike, model: StencilModel, *, order: Literal['jacobian', 'hessian']='jacobian', options: StencilOptions | None=None, adapter: StencilAdapter | None=None) -> list[StencilDerivativeResult]:
    """Plan and evaluate a finite-difference derivative in one call."""
    ...

def finite_differences_coefficients_with_diagnostics(offsets: ArrayLike, order: int, *, threshold: float=1e-12) -> FiniteDifferenceCoefficientResult:
    """Return the polynomial derivative weights of finite distinct `offsets` and their conditioning record."""
    ...

def signal_derivative(values: ArrayLike, spacing: ArrayLike | None=None, *, order: int=1, stencil_width: int=3) -> SignalDerivativeResult:
    """Differentiate a finite signal on a uniform grid with polynomial finite-difference stencils."""
    ...

def gradient_from_function_values(values: ArrayLike, is_base_point_included: bool, active_coefficients: ArrayLike, step_sizes: ArrayLike) -> FloatArray:
    """Return Jacobians from stored response blocks of a finite-difference stencil."""
    ...

def box_volumes(lower: ArrayLike, upper: ArrayLike, factors: float | ArrayLike=1.0) -> FloatArray:
    """Return one native scalar-kernel volume per row of finite, ordered box bounds."""
    ...


def box_measure_volume(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    """Return the weighted volume of `bounds` times `useful_fraction`, a finite value in `[0, 1]`."""
    ...

def box_measure_minimum_length(bounds: DesignBox, useful_fraction: float=1.0, *, weights: ArrayLike | None=None) -> float:
    """Return the minimum over the coordinates of the interval length divided by its positive weight."""
    ...

def finite_solver_residuals(deficits: ArrayLike, weights: ArrayLike | None=None) -> FloatArray:
    """Return finite solver residuals from signed deficits; the input is not changed."""
    ...

def prepare_distance_metric(population: ArrayLike, *, options: RegionDistanceOptions | None=None) -> PreparedDistanceMetric:
    """Prepare a distance metric from finite sample rows; supplied parameters are kept, not estimated again."""
    ...

def closest_points_with_different_labels(samples: ArrayLike, labels: ArrayLike, *, distance: RegionDistanceOptions | None=None, maximum_pairwise_distances: int | None=1000000) -> BoundarySelectionResult:
    """Select, for each label, the rows nearest to a row of the opposite label."""
    ...

def boundary_samples(samples: ArrayLike, labels: ArrayLike, *, options: BoundarySelectionOptions | None=None) -> BoundarySelectionResult:
    """Return the union of the nearest-opposite-label selections of several metrics."""
    ...

def select_max_distance(reference: ArrayLike, query: ArrayLike, count: int | None=None, *, options: PointDistanceOptions | None=None) -> SelectMaxDistanceResult:
    """Select `count` distinct query rows, farthest first from the reference rows and the rows already chosen."""
    ...

def sort_min_distance(query: ArrayLike, initial_starts: int | None=None, *, options: PointDistanceOptions | None=None) -> DistancePathResult:
    """Order the query rows along a short path by nearest-neighbor steps, from several start rows."""
    ...

def region_limit_line_search(initial: ArrayLike, directions: ArrayLike, bounds: DesignBox, *, criterion: Callable[[FloatArray], ArrayLike] | CandidateRegion | None=None, options: RegionLineSearchOptions | None=None) -> RegionLineSearchResult:
    """Search along rays from `initial` rows in `directions` for the limit of a region inside `bounds`."""
    ...

def evaluate_samples(function: Callable[[FloatArray], ArrayLike], samples: ArrayLike, *, mode: Literal['vectorized', 'per-row']='vectorized', output_shape: Sequence[int] | None=None) -> FloatArray:
    """Evaluate `function` on finite design rows and return the stacked responses."""
    ...

def classification_metrics(expected: ArrayLike, predicted: ArrayLike) -> ClassificationMetrics:
    """Compare two Boolean label arrays of equal shape over all entries and return the classification ratios."""
    ...

def classification_evaluation_metrics(false_positive: float, false_negative: float, true_positive: float, true_negative: float) -> ClassificationMetrics:
    """Return the classification ratios of four counts."""
    ...

def confusion_matrix(expected: ArrayLike, predicted: ArrayLike) -> ConfusionMatrix:
    """Return the confusion masks of two Boolean label arrays, with their counts and `sample_count`."""
    ...

def classification_membership_metrics(false_positive: ArrayLike, false_negative: ArrayLike, true_positive: ArrayLike, true_negative: ArrayLike) -> ClassificationEvaluationArrays:
    """Return the classification ratios of four Boolean membership arrays, counted along axis zero."""
    ...

def compute_design_space_grid_value(function: Callable[[FloatArray], GridResponse[MetadataT]], bounds: DesignBox, number_points: int | Sequence[int], *, fixed_variables: ArrayLike | None=None) -> DesignSpaceGridData[MetadataT]:
    """Evaluate `function` on a structured grid of one to three free coordinates of the design space."""
    ...

def sample_latin_hypercube_with_options(bounds: DesignBox, count: int, *, options: LatinHypercubeOptions | None=None, seed: int=0) -> LatinHypercubeResult:
    """Draw `count` Latin hypercube samples in `bounds`."""
    ...

def sample_hit_and_run(bounds: DesignBox, count: int, criterion: Callable[[FloatArray], ArrayLike], *, options: CoreHitAndRunOptions | None=None, seed: int=0) -> CoreHitAndRunResult:
    """Sample `count` rows of the region inside `bounds` where `criterion` is True, by hit-and-run moves."""
    ...

def sample_box_region(bounds: DesignBox, count: int, *, criterion: Callable[[FloatArray], ArrayLike] | None=None, method: Literal['uniform', 'latin-hypercube']='uniform', latin_options: LatinHypercubeOptions | None=None, options: BoxRegionSamplingOptions | None=None, seed: int=0) -> BoxRegionSamplingResult:
    """Draw `count` rows in `bounds` from full proposal batches, and keep the rows that `criterion` accepts."""
    ...

def relax_lloyd_unit(samples: ArrayLike, *, options: LloydOptions | None=None) -> LloydResult:
    """Spread finite rows in the unit cube by modified Lloyd relaxation."""
    ...

def objective_base_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> ObjectiveBaseTerms:
    """Return the weighted raw, nominal-deviation, lower-violation, and upper-violation term matrices."""
    ...

def select_objective_terms(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Return the selected weighted term matrix of finite response rows."""
    ...

def scalarize(values: ArrayLike, *, options: ScalarizationOptions | None=None, aggregation: Literal['linear', 'quadratic', 'worst-case']='linear', retain_terms: bool=False) -> ScalarizationResult:
    """Reduce finite response rows to one value per row, and optionally return the selected terms."""
    ...

def scalarize_linear(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Sum the selected signed terms of each finite response row; see `scalarize`."""
    ...

def scalarize_quadratic(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Sum the squared selected weighted terms of each finite response row; see `scalarize`."""
    ...

def scalarize_worst_case(values: ArrayLike, options: ScalarizationOptions | None=None) -> FloatArray:
    """Take the signed maximum selected term of each finite response row; see `scalarize`."""
    ...

def golden_section_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, options: GoldenSectionOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Minimize `objective` along a line by golden-section search."""
    ...

from .contracts import StrongWolfeOptions, ApproximateWolfeOptions, LineSearchResult

def strong_wolfe_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, trial_gradient: Callable[[FloatArray], ArrayLike], directional_derivative: float | None=None, options: StrongWolfeOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Test sufficient decrease and the absolute directional derivative."""
    ...

def approximate_wolfe_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, trial_gradient: Callable[[FloatArray], ArrayLike], directional_derivative: float | None=None, options: ApproximateWolfeOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Test ordinary Wolfe conditions or the approximate conditions near a minimum."""
    ...

def backtracking_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, directional_derivative: float | None=None, options: BacktrackingOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> ScalarLineSearchResult:
    """Shorten a step along a line until it meets the Armijo sufficient-decrease condition."""
    ...

def nonlinear_constraint_violation(residuals: ConstraintResiduals, *, equality_residual_weight: float=1.0) -> float:
    """Return the violation sum(max(c, 0)) + w * sum(h^2) of one `ConstraintResiduals` record."""
    ...

def verify_constrained_stationarity(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: StationarityOptions | None=None, scale: float=1.0, objective_value: float | None=None, constraint_values: ConstraintResiduals | None=None, inequality_multipliers: ArrayLike | None=None, gradient_step: float=6.055454452393339e-06, jacobian_step: float=6.055454452393339e-06, use_relative_step_size: bool=True, typical_x: CoordinateControl=1.0, evaluation_batch_size: int | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None) -> StationarityEvidence:
    """Test first-order stationarity of one constrained design and return the `StationarityEvidence` record."""
    ...

from .contracts import AcquisitionOptimizer, BayesianAcquisition, BayesianIteration, BayesianModel, BayesianOptimizationResult, BayesianOptions, BayesianPrediction, BayesianSampler, CombinedQuantityMapper, ExplorationUpdate, MappedOptimizationResult, MappedParetoResult, ModelTrainer, ParetoQuantitySolverOptions, QuantityEvaluationOptions, QuantityMapper, ResponseRetention, SolveOptions, SolveResult, SolverName, UncertaintyKind
__all__ += ['solve', 'optimize_quantities_of_interest', 'optimize_quantities_of_interest_pareto', 'optimize_performance_score', 'BayesianSurrogate', 'FeasibilityModel', 'bayesian_optimization', 'fit_bayesian_model']

def solve(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, solver: SolverName='sqp', options: SolveOptions | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, linear_constraints: LinearConstraintsOptions | None=None, linear_tolerance: float | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, evaluation_budget: int | None=None, vectorized: bool=False, log_evaluations: bool=False, log_history_limit: int | None=None, return_best_feasible: bool=False, reuse_history_residuals: bool=True, refinement: SolverName | None=None, refinement_options: SolveOptions | None=None, feasible_start: FeasibleStartOptions | None=None, return_constraint_tolerance: float | None=None, constraint_backoff: float=0.0, backoff_tolerance: float | None=None) -> SolveResult:
    """Minimize a Python objective on bounds with one named solver and the workflow policies."""
    ...

def optimize_quantities_of_interest(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1, evaluation: QuantityEvaluationOptions | None=None) -> MappedOptimizationResult:
    """Minimize mapped quantities of a Python bottom-up mapping over the free design coordinates."""
    ...

def optimize_quantities_of_interest_pareto(mapping: BottomUpMapping, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, objective: QuantityMapper, *, inequality: QuantityMapper | None=None, equality: QuantityMapper | None=None, combined: CombinedQuantityMapper | None=None, fixed_variables: ArrayLike | None=None, options: ParetoQuantitySolverOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, constraint_tolerance: float | None=None, response_cache_size: int=1) -> MappedParetoResult:
    """Run Pareto search on two or more mapped objective columns of a Python bottom-up mapping."""
    ...

def optimize_performance_score(evaluator: DesignEvaluator | NativeEvaluator, initial_design: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, performance_weight: ArrayLike=1.0, physical_feasibility_weight: ArrayLike=1.0, fixed_variables: ArrayLike | None=None, score_good: Literal['geometric-mean', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, score_bad: Literal['euclidean-norm', 'worst-case'] | Callable[[FloatArray, FloatArray], ArrayLike] | None=None, solver: SolverName='sqp', options: SolveOptions | None=None, response_retention: ResponseRetention='metrics', maximum_response_records: int | None=None, evaluation_budget: int | None=None, noisy_repeat_evaluations: bool=False, response_cache_size: int=1, evaluation: EvaluationOptions | None=None) -> MappedOptimizationResult:
    """Minimize the deficit score of a Python design evaluator under its weighted physical-feasibility deficits."""
    ...

@final
class BayesianSurrogate:
    """Fitted Gaussian-process model of a Bayesian optimization run, shared with its records."""

    @property
    def length_scale(self) -> float | None:
        """Return the positive fitted length scale in standardized design units, or None."""
        ...

    @property
    def signal_variance(self) -> float | None:
        """Return the positive fitted signal variance in standardized response units, or None."""
        ...

    @property
    def noise(self) -> float | None:
        """Return the nonnegative fitted noise variance in standardized response units, or None."""
        ...

    @property
    def rational_quadratic_alpha(self) -> float | None:
        """Return the positive rational-quadratic shape of the model, or None for another kernel."""
        ...

    def predict(self, points: ArrayLike, *, uncertainty_kind: UncertaintyKind='response') -> BayesianPrediction:
        """Return `{mean, standard_deviation, uncertainty_kind}` with one finite entry per design row."""
        ...

@final
class FeasibilityModel:
    """Probability of feasibility of one modeled-feasibility iteration: one model per inequality column."""

    def probability(self, points: ArrayLike) -> FloatArray:
        """Return the probability of feasibility of each design row, values in `[0, 1]`."""
        ...

    @property
    def inequality_models(self) -> list[BayesianSurrogate | BayesianModel]:
        """Return the inequality models in column order."""
        ...

    @property
    def tolerances(self) -> FloatArray:
        """Return a copy of the finite nonnegative tolerance of each inequality column."""
        ...

def bayesian_optimization(objective: Objective | VectorizedObjective, bounds: DesignBox, *, initial_design: ArrayLike | None=None, options: BayesianOptions | None=None, seed: int=0, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, sampling_function: BayesianSampler | None=None, acquisition_function: Literal['expected_improvement', 'probability_of_improvement'] | BayesianAcquisition | None=None, acquisition_optimizer: AcquisitionOptimizer | None=None, exploration_update: ExplorationUpdate | None=None, model_trainer: ModelTrainer | None=None, stop_callback: Callable[[BayesianIteration], bool] | None=None) -> BayesianOptimizationResult:
    """Minimize an expensive objective on a finite DesignBox with Gaussian-process Bayesian optimization."""
    ...

def fit_bayesian_model(points: ArrayLike, values: ArrayLike, options: BayesianOptions | None=None, *, previous: BayesianSurrogate | BayesianModel | None=None) -> BayesianSurrogate:
    """Fit one Gaussian process with the built-in fit of `bayesian_optimization` and return a `BayesianSurrogate`."""
    ...

def find_feasible_start(constraints: Callable[[FloatArray], ConstraintResiduals], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: FeasibleStartOptions | None=None, callbacks: ConstrainedCallbacks | None=None) -> FeasibleStartResult:
    """Find a start point inside the bounds that satisfies the constraints, with residual evaluations only."""
    ...

def covariance_matrix_adaptation(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_mean: ArrayLike, bounds: DesignBox, *, seed: int=0, options: CovarianceMatrixAdaptationOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    """Minimize a scalar objective with the covariance matrix adaptation evolution strategy (CMA-ES)."""
    ...

def brute_force_sampling(objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, points: ArrayLike | None=None, seed: int=0, options: BruteForceOptions | None=None, progress: Callable[[PopulationIteration], bool] | None=None, vectorized: bool=False) -> PopulationResult:
    """Evaluate explicit or sampled designs in a box and keep the best; no population model guides the draws."""
    ...

def pareto_search(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, seed: int=0, options: ParetoSearchOptions | None=None, progress: Callable[[ParetoIteration], bool] | None=None, vectorized: bool=False) -> ParetoResult:
    """Approximate the Pareto front in a box with dominance ranks and crowding selection."""
    ...

def achievement_scalarizing_function(objectives: ArrayLike, reference: ArrayLike, weights: ArrayLike, *, augmentation: float=0.0) -> FloatArray:
    """Score each objective row against the reference point."""
    ...

def hypervolume_contributions(front: ArrayLike, reference: ArrayLike, *, monte_carlo_samples: int | None=None, rng: int | None=None) -> FloatArray | None:
    """Return each row's exclusive volume, or None when the calculation is unavailable."""
    ...

def ideal_point(objectives: ArrayLike) -> FloatArray:
    """Return the sample minimum of each objective."""
    ...

def nadir_estimate(objectives: ArrayLike) -> FloatArray:
    """Return the sample maximum of each objective on the nondominated front."""
    ...

def normalize_by_intercepts(objectives: ArrayLike) -> FloatArray:
    """Translate by the ideal point and scale by the estimated intercepts."""
    ...

def reference_directions(n_objectives: int, partitions: int, *, inner_partitions: int | None=None) -> FloatArray:
    """Generate one or two layers of reference directions on the unit simplex."""
    ...

def nondominated_mask(objectives: ArrayLike, tolerance: float=0.0) -> BoolArray:
    """Return a mask of the rows that no other row dominates by more than `tolerance`; every column is minimized."""
    ...

def optimize_population_domain(method: ScalarDomainMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, bounds: DesignBox, *, initial: ArrayLike | None=None, initial_mean: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: DomainPopulationOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, sampling: PopulationSampler | None=None, convergence: Callable[[PopulationConvergenceState], bool] | PopulationConvergenceCallback[ConvergenceOptionT] | None=None, convergence_options: dict[str, ConvergenceOptionT] | None=None, velocity_sampling: PopulationVelocitySampler[VelocityOptionT] | None=None, velocity_sampling_options: dict[str, VelocityOptionT] | None=None, operators: GeneticOperators | None=None, direct: DirectSamplingOptions | None=None, progress: Callable[[FeasiblePopulationIteration], bool] | None=None, vectorized: bool=False) -> FeasiblePopulationResult:
    """Run a population method with physical constraints and integer variables."""
    ...

def pareto_search_domain(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: ParetoSearchOptions | None=None, feasibility: PopulationFeasibilityOptions | None=None, violation_ties: ParetoViolationTies | None=None, sampling: PopulationSampler | None=None, progress: Callable[[FeasibleParetoIteration], bool] | None=None, vectorized: bool=False) -> FeasibleParetoResult:
    """Approximate a Pareto front with physical constraints and integer variables, then verify the archive."""
    ...

def extract_affine_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> AffineCoefficientRecovery:
    """Recover affine models from a callback by probing designs in batches."""
    ...

def extract_quadratic_coefficients(function: CoefficientFunction | None, dimension: int, *, options: CoefficientProbeOptions | None=None) -> QuadraticCoefficientRecovery:
    """Recover quadratic models from a callback by probing designs in batches."""
    ...

def validate_affine_coefficients(function: CoefficientFunction, models: list[AffineCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    """Validate affine models against independent callback samples."""
    ...

def validate_quadratic_coefficients(function: CoefficientFunction, models: list[QuadraticCoefficients], *, options: CoefficientProbeOptions | None=None, tolerance: float=1e-08) -> CoefficientValidationEvidence:
    """Validate quadratic models against independent callback samples."""
    ...

def recover_linear_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> LinearProgramRecovery:
    """Recover a `LinearProgram` from objective and constraint callbacks inside bounds."""
    ...

def recover_quadratic_program(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None) -> QuadraticProgramRecovery:
    """Recover a `QuadraticProgram` from objective and constraint callbacks inside bounds."""
    ...

def solve_linear_program_callbacks(objective: CoefficientFunction, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: SimplexOptions | None=None) -> LinearCallbackProgramResult:
    """Recover, optionally validate, and solve a callback linear program."""
    ...

def solve_quadratic_program_callbacks(objective: CoefficientFunction, initial_point: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, constraints: CoefficientFunction | None=None, options: CallbackProgramOptions | None=None, solver_options: ActiveSetOptions | None=None) -> QuadraticCallbackProgramResult:
    """Recover, optionally validate, and solve a callback quadratic program."""
    ...

@overload
def optimize_least_squares(method: Literal['gauss-newton', 'levenberg-marquardt'], residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, options: GaussNewtonOptions | LevenbergMarquardtOptions | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, progress: Callable[[LeastSquaresIteration], bool] | None=None) -> LeastSquaresResult[LeastSquaresIteration]:
    """Fit residuals with Gauss-Newton or Levenberg-Marquardt and a linear or robust loss."""
    ...

@overload
def optimize_least_squares(method: Literal['dogbox'], residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, options: DogboxOptions | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, progress: Callable[[DogboxIteration], bool] | None=None) -> LeastSquaresResult[DogboxIteration]:
    """Fit residuals with rectangular trust-region steps."""
    ...

@overload
def optimize_least_squares(method: Literal['trust-region-reflective'], residuals: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, options: TrustRegionReflectiveOptions | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, progress: Callable[[TrustRegionReflectiveIteration], bool] | None=None) -> LeastSquaresResult[TrustRegionReflectiveIteration]:
    """Fit residuals with strictly interior reflective steps."""
    ...

def hessian_vector_product(point: ArrayLike, vector: ArrayLike, *, hessian_vector_function: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, gradient: Callable[[FloatArray], ArrayLike] | None=None, gradient_at_point: ArrayLike | None=None, bounds: PointBounds | DesignBox | None=None, difference: Literal['one-sided', 'central']='one-sided') -> FloatArray:
    """Apply the Hessian to a vector with a callback or feasible gradient probes."""
    ...

def trust_region(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: TrustRegionOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, hessian_vector_function: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, progress: Callable[[TrustRegionIteration], bool] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> TrustRegionResult:
    """Minimize `objective` inside `bounds` (a PointBounds or DesignBox) with a trust-region method."""
    ...

def nelder_mead(objective: Callable[[FloatArray], float], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: NelderMeadOptions | None=None, progress: Callable[[NelderMeadIteration], bool] | None=None) -> NelderMeadResult:
    """Run bounded Nelder-Mead. NelderMeadOptions includes rank_check_interval and defer_constraint_witness."""
    ...

def limited_memory_bfgs(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LimitedMemoryBfgsOptions | None=None, gradient: ScalarDerivativeProvider | None=None, progress: PointProgress | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> PointOptimizationResult:
    """Minimize a finite scalar objective inside bounds with projected limited-memory BFGS (L-BFGS)."""
    ...

def optimize_gradient(method: GradientMethod, objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: LocalOptions | ConjugateGradientOptions | QuasiNewtonOptions | ModifiedNewtonOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian: ScalarDerivativeProvider | None=None, convergence: ConvergenceCallback | None=None, progress: GradientProgress | None=None, conjugacy_coefficient: ConjugacyCallback | None=None, line_search: CustomLineSearch | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> GradientOptimizationResult:
    """Minimize `objective` from `initial_point` inside `bounds` with a local gradient method."""
    ...

def optimize_constrained(method: ConstrainedMethod, objective: Callable[[FloatArray], float] | VectorizedObjective, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: PenaltyOptions | AugmentedLagrangianOptions | SlpOptions | SqpOptions | MovingAsymptotesOptions | FeasibleDirectionsOptions | GradientProjectionOptions | InteriorPointOptions | TrustRegionSqpOptions | FilterSqpOptions | ReducedHessianSqpOptions | GeneralizedReducedGradientOptions | CobyqaOptions | None=None, progress: Callable[[ConstrainedIteration], bool] | None=None, callbacks: ConstrainedCallbacks | None=None, vectorized: bool=False) -> ConstrainedOptimizationResult:
    """Minimize a scalar objective subject to nonlinear constraints and bounds."""
    ...

def mma_subproblem(problem: MmaSubproblem, *, options: MmaSubproblemOptions | None=None, solver: MmaSubproblemSolver | None=None) -> MmaSubproblemResult:
    """Solve an `MmaSubproblem` and return the solution with its artificial variables and KKT evidence."""
    ...

def pattern_search_with_constraints(objective: Callable[[FloatArray], float] | VectorizedObjective, initial_point: ArrayLike, bounds: DesignBox, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]], *, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ConstrainedPatternSearchOptions | None=None, progress: Callable[[ConstrainedPatternSearchIteration], bool] | None=None, vectorized: bool=False) -> ConstrainedPatternSearchResult:
    """Poll a constrained box. Set reuse_poll_values in search to reuse complete observations."""
    ...

def finite_difference_gradient(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    """Return the gradient of a scalar `objective` at a finite point by three-point finite differences."""
    ...

def finite_difference_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> FloatArray:
    """Return the symmetric Hessian of a scalar `objective` by tensor-product three-point finite differences."""
    ...

def finite_difference_jacobian(function: Callable[[FloatArray], ArrayLike], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: ArrayLike | None=None) -> FloatArray:
    """Return the response-by-variable Jacobian of a vector `function` by finite differences."""
    ...

def projected_gradient_norm(point: ArrayLike, gradient: ArrayLike, bounds: PointBounds | DesignBox) -> float:
    """Return the infinity norm of the projected gradient at a point inside `bounds` (a PointBounds or DesignBox)."""
    ...

def dfp_inverse_update(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12, form: Literal['product', 'rank-two']='product') -> tuple[FloatArray, bool]:
    """Return the Davidon-Fletcher-Powell inverse Hessian and whether the update applied."""
    ...

def bfgs_inverse_update(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12) -> tuple[FloatArray, bool]:
    """Return `(matrix, applied)`: the Broyden-Fletcher-Goldfarb-Shanno (BFGS) update of a symmetric inverse Hessian."""
    ...

def bfgs_inverse_update_with_record(inverse_hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike, *, curvature_tolerance: float=1e-12, include_terms: bool=False) -> tuple[FloatArray, BfgsInverseUpdateRecord]:
    """Return the BFGS inverse update of `bfgs_inverse_update` and a record that explains the decision."""
    ...

def objective_change_within_tolerance(previous_value: float, current_value: float, *, absolute_tolerance: float=1e-06, relative_tolerance: float=0.0) -> bool:
    """Decide whether two successive objective values differ by at most a combined tolerance."""
    ...

def damped_bfgs_hessian_update(hessian: ArrayLike, step: ArrayLike, gradient_change: ArrayLike) -> tuple[FloatArray, BfgsUpdateRecord]:
    """Return `(matrix, record)`: the Powell-damped BFGS update of a Hessian (not its inverse)."""
    ...

def is_negligible_step(step: ArrayLike, reference: ArrayLike) -> tuple[bool, float, FloatArray]:
    """Return `(negligible, norm, tolerance)`: whether a finite step is negligible in every coordinate."""
    ...

def fletcher_reeves_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike) -> float:
    """Return the Fletcher–Reeves coefficient or zero for a restart."""
    ...

def polak_ribiere_plus_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike) -> float:
    """Return the Polak–Ribière+ coefficient or zero for a restart."""
    ...

def hestenes_stiefel_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike) -> float:
    """Return the Hestenes–Stiefel coefficient or zero for a restart."""
    ...

def dai_yuan_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike) -> float:
    """Return the Dai–Yuan coefficient or zero for a restart."""
    ...

def hager_zhang_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike) -> float:
    """Return the Hager–Zhang coefficient or zero for a restart."""
    ...

def normalized_fitness(objectives: ArrayLike, *, exponent: float=1.0) -> FloatArray:
    """Return the normalized fitness in [0, 1] of minimization objectives."""
    ...

def inverse_fitness(objectives: ArrayLike) -> FloatArray:
    """Return `min(objectives) / objectives` for finite, strictly positive objectives."""
    ...

def roulette_wheel_selection(fitness: ArrayLike, *, pairs: int | None=None, seed: int=0) -> list[tuple[int, int]]:
    """Draw weighted parent pairs of distinct zero-based indices."""
    ...

def arithmetic_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Return two complementary convex averages of paired parent rows."""
    ...

def variable_exchange_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Exchange paired coordinates independently with probability 1/2."""
    ...

def heuristic_crossover(one: ArrayLike, two: ArrayLike, fitness_one: ArrayLike, fitness_two: ArrayLike, *, seed: int=0) -> tuple[FloatArray, FloatArray]:
    """Copy the fitter parent and extrapolate a second child away from the worse parent."""
    ...

def laplace_crossover(one: ArrayLike, two: ArrayLike, *, seed: int=0, location: float=0.0, scale: float=0.15, integer_scale: float=0.35, integer_variables: Sequence[int] | None=None, truncate: bool=True) -> tuple[FloatArray, FloatArray]:
    """Apply a shared Laplace displacement to each parent pair."""
    ...

def power_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0, exponent: float=10.0, integer_exponent: float=4.0, integer_variables: Sequence[int] | None=None) -> FloatArray:
    """Move coordinates toward a bound with a power-distributed step."""
    ...

def uniform_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    """Replace one random coordinate per parent row with a uniform value inside `bounds`."""
    ...

def boundary_mutation(parents: ArrayLike, bounds: DesignBox, *, seed: int=0) -> FloatArray:
    """Move one random coordinate per parent row to a box endpoint, each endpoint with probability 1/2."""
    ...

def sample_region(region: CandidateRegion, count: int, *, method: Literal['native', 'rejection', 'hit-and-run']='rejection', options: RegionSamplingOptions | HitAndRunOptions | None=None, seed: int=0) -> RegionSamplingResult:
    """Draw `count` rows inside a region."""
    ...

def estimate_region_measure(region: CandidateRegion, *, options: MeasureOptions | None=None, geometry_work: GeometryWorkPolicy | None=None) -> MeasureEstimate:
    """Return the exact or Monte Carlo measure of a region, in design-space units."""
    ...

def component_sso_defaults() -> ComponentSsoOptions:
    """Return the default `ComponentSsoOptions` as a dict; optional phase limits stay unresolved (None)."""
    ...

def component_phase_iterations(*, options: ComponentSsoOptions | None=None) -> tuple[int, int]:
    """Return the (exploration, consolidation) iteration counts that the planner resolves from `options`."""
    ...

def initialize_component_regions(initial: DesignBox, domain: DesignBox, layout: ComponentLayout, kinds: Sequence[str] | None=None, *, geometry_work: GeometryWorkPolicy | None=None) -> list[CandidateRegion]:
    """Create one region per component from a finite seed box inside a finite domain box."""
    ...

def optimize_components(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, *, options: ComponentSsoOptions | None=None, seed: int=0, progress: Callable[[ComponentIterationRecord], bool] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, geometry_change: Callable[[list[CandidateRegion], list[CandidateRegion]], float] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None=None) -> ComponentOptimizationResult:
    """Find a component solution space: grow, sample, evaluate, and trim a Cartesian product of component regions."""

def optimize_components_from_box(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, layout: ComponentLayout, *, kinds: Sequence[Literal['bounding-box', 'convex-hull', 'planar', 'corner-removal']] | None=None, options: ComponentSsoOptions | None=None, seed: int=0, progress: Callable[[ComponentIterationRecord], bool] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, geometry_change: Callable[[list[CandidateRegion], list[CandidateRegion]], float] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation]], object] | None=None) -> ComponentOptimizationResult:
    """Run `optimize_components` from a finite seed box `initial` and one region kind per component."""
    ...

def trim_components(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, options: ComponentTrimmingOptions | None=None, seed: int=0) -> ComponentTrimResult:
    """Trim component regions so that they exclude unwanted evaluated designs."""
    ...

def sample_individual_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None=None, seed: int=0, sample_design_space: bool=False, maximum_evaluations_per_component: int | None=None, require_complete_component_partition: bool=True, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None) -> RegionSamplingResult:
    """Sample full designs whose component coordinates lie in each component region, one component at a time."""
    ...

def sample_all_feasible(regions: Sequence[CandidateRegion], layout: ComponentLayout, count: int, *, options: RegionSamplingOptions | None=None, sample_design_space: bool=False, seed: int=0, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None) -> RegionSamplingResult:
    """Rejection-sample complete designs that lie inside every component region at once."""
    ...

def sample_component_shapes(regions: Sequence[CandidateRegion], layout: ComponentLayout, *, shape_type: Literal['simple', 'advanced']='advanced', options: RegionSamplingOptions | None=None, seed: int=0) -> RegionSamplingResult:
    """Build auxiliary full-design rows that trace the shape of each component region, without a model call."""
    ...

def compensation_defaults() -> CompensationOptions:
    """Return the default compensation options as a dict."""
    ...

def optimize_box(evaluator: Callable[[FloatArray], DesignEvaluation] | NativeEvaluator, initial: DesignBox, domain: DesignBox, *, options: BoxSsoOptions | None=None, seed: int=0, progress: Callable[[BoxIteration], bool] | None=None, measure: Callable[[DesignBox, float], float] | None=None, sampler: Callable[[DesignBox, int, int], ArrayLike] | None=None, trimmer: Callable[[FloatArray, BooleanArray, list[list[int]], DesignBox, TrimOptions], TrimResult] | None=None, growth_adaptation: Callable[[float, float, int, float], float] | None=None, geometry_change: Callable[[DesignBox, DesignBox], float] | None=None, scorers: PerformanceScorerCallbacks | None=None, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, leanness_ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, evaluator_snapshot: Callable[[Callable[[FloatArray], DesignEvaluation] | NativeEvaluator], object] | None=None) -> BoxOptimizationResult:
    """Approximate a box solution space with sampled evaluator batches."""
    ...

def prediction_range_from_training(samples: ArrayLike, measures: ArrayLike, *, conversion: DeficitConversionOptions | None=None, empty_policy: Literal['error', 'reject-all']='error') -> PredictionRange:
    """Return a `PredictionRange` that trusts the bounding box of the training rows that satisfy every requirement."""
    ...

def score_threshold_decision(samples: ArrayLike, low_evaluation: DesignEvaluation, *, performance: ScoreThreshold | None=None, physical: ScoreThreshold | None=None) -> BooleanArray:
    """Select the rows that need the detailed model: the rows with a low-fidelity score in an uncertainty band."""
    ...

def region_trimming_candidates(samples: ArrayLike, target: int, keep: ArrayLike, *, kind: Literal['planar', 'corner-removal']='planar', options: PlanarTrimmingOptions | CornerTrimmingOptions | None=None) -> list[TrimmingProposal]:
    """Propose planar or corner cuts that remove a target row from finite evidence."""
    ...

def make_components_lean(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, is_auxiliary: ArrayLike, *, options: ComponentTrimmingOptions | None=None) -> ComponentLeannessResult:
    """Trim component regions to remove the evaluated rows that are not useful."""
    ...

def iter_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', allowed_patterns: Sequence[Sequence[bool]] | None=None) -> AssignmentIterator:
    """Return a lazy iterator over every assignment scheme of `n_variants` variants."""
    ...

def assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups') -> list[AssignmentScheme]:
    """Return the list of every assignment scheme of `n_variants` variants, without a count cap."""
    ...

def group_intervals(intervals: Sequence[Sequence[float]]) -> BoxGrouping:
    """Group finite intervals into the fewest groups that share a common point (interval stabbing)."""
    ...

def group_boxes(boxes: Sequence[DesignBox], component_indices: Sequence[Sequence[int]] | None=None) -> list[BoxGrouping]:
    """Group boxes greedily for each requested component, a list of coordinate indices."""
    ...

def common_bounds(regions: Sequence[CandidateRegion]) -> DesignBox | None:
    """Return the box that contains every admissible shared design, or None when no shared design exists."""
    ...

def find_common_design(regions: Sequence[CandidateRegion], *, options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonDesignResult:
    """Find one design that lies in every region, and verify it at the end."""
    ...

def group_regions(regions: Sequence[CandidateRegion], *, method: Literal['clique-auto', 'clique-repeat-search', 'clique-depth-level', 'clique-pure-backtracking', 'random']='clique-auto', common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | RandomGroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, sampler: PopulationSampler | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> GroupingResult:
    """Group regions so that the regions of each group share a common design."""
    ...

def validate_component_commonality(regions: Sequence[CandidateRegion], patterns: Sequence[Sequence[bool]] | None=None, *, common_options: CommonDesignOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, options: GroupingOptions | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> CommonalityValidationResult:
    """Check which commonality patterns of each component admit a common design, by cardinality frontier."""
    ...

def optimize_product_family(cost: Callable[[FloatArray, AssignmentScheme], float], *, boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, assignments: Sequence[AssignmentScheme | Sequence[int]] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, seed: int=0, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[FamilyOptimizerOptionT] | None=None, optimizer_options: dict[str, FamilyOptimizerOptionT] | None=None, common_optimizer: FamilyOptimizer | FamilyOptimizerWithOptions[CommonOptimizerOptionT] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None, metaheuristic: FamilyMetaheuristic | FamilyMetaheuristicWithOptions[MetaheuristicOptionT] | None=None, metaheuristic_options: dict[str, MetaheuristicOptionT] | None=None) -> FamilyOptimizationResult:
    """Optimize a product family: choose the assignment scheme and the shared designs that minimize `cost`."""
    ...

def optimize_product_family_runs(cost: Callable[[FloatArray, AssignmentScheme], float], *, seeds: Sequence[int], boxes: Sequence[DesignBox] | None=None, coordinates: Sequence[int] | None=None, regions: Sequence[CandidateRegion] | None=None, options: FamilyOptimizationOptions[MembershipOptionT, CommonOptimizerOptionT] | None=None, constraint: Callable[[FloatArray], ArrayLike] | FamilyVariantConstraint[ConstraintOptionT] | None=None, constraint_options: dict[str, ConstraintOptionT] | None=None, family_constraint: Callable[[FloatArray, AssignmentScheme], ArrayLike | tuple[ArrayLike, ArrayLike]] | FamilyCompleteConstraint[FamilyConstraintOptionT] | None=None, family_constraint_options: dict[str, FamilyConstraintOptionT] | None=None, cancellation: Callable[[], bool] | None=None, prepared_assignments: Sequence[PreparedFamilyAssignment] | None=None, finder: CommonDesignFinder | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> list[FamilyOptimizationResult]:
    """Run several genetic family searches that share solved assignments, one per seed, in seed order."""
    ...

def run_box_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial: DesignBox, domain: DesignBox, cases: Sequence[BoxBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[BoxBatchRun]:
    """Run box solution space cases in input order, each from the same seeded random stream."""
    ...

def run_component_batch(evaluator: Callable[[FloatArray], DesignEvaluation], initial_regions: Sequence[CandidateRegion], domain: DesignBox, layout: ComponentLayout, cases: Sequence[ComponentBatchCase], *, seed: int=0, retain_optimization_results: bool=True, case_limits: BatchCaseLimits | None=None) -> list[ComponentBatchRun]:
    """Run component solution space cases in input order, each from the same seeded random stream."""
    ...

def descriptive_statistics(values: Sequence[float | None]) -> DescriptiveStatistics:
    """Summarize finite observations with the mean and the unbiased sample variance."""
    ...

def paired_difference_statistics(pairs: Sequence[tuple[float | None, float | None]]) -> DescriptiveStatistics:
    """Summarize the differences of (case, reference) pairs, as `descriptive_statistics` does."""
    ...

def read_box_batch_cases(path: str | PathLike[str], *, fixed_options: BoxSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[BoxBatchCase]:
    """Read a box case table (CSV, TSV, TXT, DAT, XLSX, or ODS) and return checked cases for `run_box_batch`."""
    ...

def read_component_batch_cases(path: str | PathLike[str], *, fixed_options: ComponentSsoOptions | None=None, sheet: str | None=None, delimiter: str | None=None) -> list[ComponentBatchCase]:
    """Read a component case table and return checked cases for `run_component_batch`."""
    ...

def write_batch_cases(path: str | PathLike[str], cases: Sequence[LiteralBatchCase], *, sheet: str | None=None) -> None:
    """Write a batch case table (CSV or XLSX) that the case table readers can read back."""
    ...

def compute_affine_rank(points: ArrayLike) -> int | None:
    """Return the affine rank of a finite point set: the dimension of the smallest affine subspace that holds it."""
    ...

def convert_index_base(is_in_subset: ArrayLike, index_query: ArrayLike, direction: Literal['subset-to-full', 'full-to-subset']) -> IndexBaseConversion:
    """Translate zero-based positions between a full list and the subset that a Boolean mask selects."""
    ...

def two_bar_definition(load: float) -> TrussApplicationDefinition:
    """Return the planar two-bar teaching definition under a vertical load."""
    ...

def truss_performance_names(definition: TrussApplicationDefinition, *, normalized_stress: bool=True, local_buckling: bool=False) -> list[str]:
    """Return the performance column names of the tube evaluators without evaluating designs."""
    ...

def evaluate_truss_bar_properties(designs: ArrayLike, definition: TrussApplicationDefinition, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Evaluate tube bars whose design rows hold five properties per element."""
    ...

def evaluate_truss_bar_properties_fixed_material(designs: ArrayLike, definition: TrussApplicationDefinition, density: ArrayLike, yield_strength: ArrayLike, *, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Evaluate tube bars whose design rows hold radius, thickness, and Young's modulus, with fixed density and yield strength."""
    ...

def evaluate_truss_bar_properties_movable_nodes(designs: ArrayLike, definition: TrussApplicationDefinition, *, density: ArrayLike | Callable[[FloatArray], ArrayLike], yield_strength: ArrayLike | Callable[[FloatArray], ArrayLike], poisson_ratio: ArrayLike | Callable[[FloatArray], ArrayLike] | None=None, material_feasibility_estimator: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, material_feasibility_estimator_batch: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact', nonfinite_material_policy: Literal['raise', 'reject']='raise') -> TrussMappingResult:
    """Evaluate tube bars with variable materials together with movable node coordinates."""
    ...

def tube_section_properties(radius: ArrayLike, thickness: ArrayLike) -> TubeSectionProperties:
    """Return the area, second moment of area, and wall deficit of hollow circular sections."""
    ...

def truss_topology(name: str) -> TrussTopology:
    """Return one library truss topology."""
    ...

def bar_property_truss_study(name: str) -> BarPropertyTrussStudy:
    """Return one fixed-node topology of the bar-property teaching study with its SSO settings."""
    ...

def movable_node_truss_study(name: str) -> MovableNodeTrussStudy:
    """Return one topology of the movable-node teaching studies with its bar properties, units, design spaces, and SSO settings."""
    ...

TRUSS_TOPOLOGY_NAMES: tuple[str, ...]
BAR_PROPERTY_TRUSS_STUDY_NAMES: tuple[str, ...]
MOVABLE_NODE_TRUSS_STUDY_NAMES: tuple[str, ...]

def evaluate_movable_node_truss(designs: ArrayLike, definition: TrussApplicationDefinition, cross_section_areas: ArrayLike, young_moduli: ArrayLike, *, density: ArrayLike | None=None, moments_of_inertia: ArrayLike | None=None, keep_diagnostics: bool=False, workers: int=1, condition_method: TrussConditionMethod='exact') -> TrussMappingResult:
    """Evaluate trusses whose design rows choose the movable node coordinates."""
    ...

def dynamic_region(provider: DynamicRegionProvider, *, snapshot: RegionSnapshotCallback | None=None, immutable: bool=False) -> CandidateRegion:
    """Create a region whose geometry a Python provider object defines, and freeze it."""
    ...

def analytical_region(domain: DesignBox, *, score: AnalyticalScore | None=None, sampling_bounds: DesignBox | None=None, consider_sampling_box: bool=True, descriptor: RegionDescriptor | None=None, snapshot: AnalyticalSnapshotCallback | None=None, immutable: bool=False) -> CandidateRegion:
    """Create a frozen region of the designs in `domain` whose score is nonpositive."""
    ...

def region_metadata(region: CandidateRegion) -> RegionMetadata:
    """Return the `RegionMetadata` of a dynamic region; provider code and captured state are not exported."""
    ...

def dynamic_trimming_candidates(region: CandidateRegion, samples: ArrayLike, target: int, keep: ArrayLike, *, geometry_work: GeometryWorkPolicy | None=None) -> list[DynamicTrimmingProposal]:
    """Return the custom cuts that the provider proposes, each with its sample removal mask."""
    ...

def apply_dynamic_trimmings(region: CandidateRegion, samples: ArrayLike, retained: ArrayLike, cuts: Sequence[DynamicRegionCut], *, trial: bool=False, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
    """Apply selected custom cuts together and return the new region; `trial=True` returns a trial region."""
    ...

def dynamic_subset_evidence(region: CandidateRegion, container: CandidateRegion, *, geometry_work: GeometryWorkPolicy | None=None) -> DynamicSubsetEvidence:
    """Return the provider's proof that `region` lies inside `container`, with optional work counts."""
    ...

def initialize_dynamic_region(region: CandidateRegion, initial: DesignBox, *, geometry_work: GeometryWorkPolicy | None=None) -> CandidateRegion:
    """Return a new frozen region that the provider initializes from the box `initial`."""
    ...

def dynamic_region_with_evidence(region: CandidateRegion, samples: ArrayLike) -> CandidateRegion:
    """Return a copy of the region with `samples` classified and attached as evidence."""
    ...

def trim_components_with_strategies(regions: Sequence[CandidateRegion], layout: ComponentLayout, samples: ArrayLike, acceptable: ArrayLike, useful: ArrayLike, scores: ArrayLike, *, protected: ArrayLike | None=None, options: ComponentTrimmingOptions | None=None, seed: int=0, ordering: Callable[[FloatArray], Sequence[Sequence[int]]] | None=None, trimmer: ComponentWholeTrimmer | None=None, cut_ranker: ComponentCutRanker | None=None, component_ranker: ComponentCutRanker | None=None, pass_ranker: ComponentPassRanker | None=None) -> ComponentStrategyOutcome:
    """Trim component regions with Python rankers or a Python whole trimmer."""
    ...

def learning_workflow_defaults(profile: Literal['default', 'top-down']='default') -> EffectiveLearningWorkflowOptions:
    """Return the default workflow options of a profile, with every nested `run` and `snapshot` key."""
    ...

def train_learning_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: LearningWorkflowCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, seed: int=0) -> LearningWorkflowResult:
    """Learn a surrogate of the responses in rounds of fitting, proposing new designs, and evaluating them."""
    ...

def estimator_surrogate(factory: EstimatorFactory[EstimatorT], *, fit: EstimatorFitAdapter[EstimatorT], predict: EstimatorPredictionAdapter[EstimatorT], n_predictors: int | None=None, generalized_fit: EstimatorGeneralizedFitAdapter[EstimatorT] | None=None) -> CallbackSurrogate:
    """Return a `CallbackSurrogate` that fits and predicts with any Python estimator through two adapters."""
    ...

def train_classifier_workflow(model: Classifier | WorkflowClassifier, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, limits: ResponseLimits, *, response: Literal['performance', 'physical_feasibility']='performance', initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: ClassifierBoundaryOptions | None=None, callbacks: ClassifierWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, trace: Callable[[ClassifierMappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> ClassifierMappingLearningResult[MetadataT]:
    """Learn a classifier of the response limits in rounds near its decision boundary."""
    ...

def train_mapping_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox, *, response: Literal['performance', 'physical_feasibility']='performance', selector: Callable[[LearningEvaluation[MetadataT]], ArrayLike] | None=None, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_evaluation: LearningEvaluation[MetadataT] | None=None, initial_region: DesignBox | None=None, strategy: Literal['uncertainty', 'distance', 'scheduled_top_down']='uncertainty', limits: ResponseLimits | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: LearningWorkflowStrategyOptions | None=None, callbacks: MappingLearningCallbacks | None=None, limit_selector: ScheduledSelector | None=None, exploration_selector: ScheduledSelector | None=None, trace: Callable[[MappingLearningEvent[MetadataT]], None] | None=None, seed: int=0) -> MappingLearningResult[MetadataT]:
    """Learn a surrogate of selected responses, and keep every evaluated channel and its metadata."""
    ...

def grown_initial_sampling_region(bounds: DesignBox, initial_region: DesignBox | None=None, growth: float=0.1) -> DesignBox:
    """Return the initial sampling region: `initial_region` grown by `growth` times the `bounds` widths, clipped to `bounds`."""
    ...

def train_bayesian_workflow(model: Surrogate | CallbackSurrogate, evaluate: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initialization: Literal['sample', 'designs', 'observations', 'model']='sample', initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, initial_region: DesignBox | None=None, initial_region_growth: float | None=None, options: LearningWorkflowOptions | EffectiveLearningWorkflowOptions | None=None, strategy_options: BayesianWorkflowOptions | None=None, callbacks: BayesianWorkflowCallbacks | None=None, sampler: DesignBoxSampler | None=None, optimizer: BayesianBatchOptimizer | None=None, seed: int=0) -> BayesianWorkflowResult:
    """Learn a surrogate by adding, per output, the design of largest predicted uncertainty in each round."""
    ...

def with_gaussian_covariance_optimizer(model: Surrogate, optimizer: GaussianCovarianceOptimizer | None=None, *, name: str='python_covariance_optimizer') -> Surrogate:
    """Return a copy of a Gaussian-process `Surrogate` whose next fits use a custom covariance optimizer."""
    ...

def classify_designs(measures: ArrayLike, limits: ResponseLimits) -> BoolArray:
    """Return one bool per row of `measures`: True when every measure lies inside its limits."""
    ...

def gaussian_straddle_acquisition(prediction: Prediction, limits: ResponseLimits, exploration_factor: float=0.0) -> FloatArray:
    """Score each prediction row by how close it lies to a response limit (straddle acquisition)."""
    ...

def expected_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Return the expected improvement of each prediction row over the best response `best` of one output."""
    ...

def probability_of_improvement(prediction: Prediction, output: int, best: float, *, exploration: float=0.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Return the probability that each prediction row improves on `best` by more than `exploration`."""
    ...

def confidence_bound(prediction: Prediction, output: int, *, factor: float=1.0, direction: OptimizationDirection='minimize') -> FloatArray:
    """Return the confidence-bound score `s * mean + factor * sd` of each prediction row for one output."""
    ...

def maximum_uncertainty(prediction: Prediction) -> FloatArray:
    """Return the largest predicted standard deviation over the outputs of each prediction row."""
    ...

def optimize_acquisition(acquisition: BatchAcquisition, bounds: DesignBox, starts: ArrayLike, *, options: AcquisitionOptimizerOptions | None=None) -> AcquisitionOptimizationResult:
    """Maximize a Python batch acquisition by bounded coordinate search from each start row."""
    ...

def regression_metrics(truth: ArrayLike, predicted: ArrayLike, *, weights: ArrayLike | None=None, n_predictors: int | None=None) -> RegressionMetrics:
    """Return the regression metrics of each output for finite `truth` and `predicted` matrices of equal shape."""
    ...

def cross_validate(model: Surrogate | CallbackSurrogate, samples: ArrayLike, measures: ArrayLike, *, options: CrossValidationOptions | None=None) -> CrossValidationResult:
    """Cross-validate `model`: fit one copy per fold, predict the held-out rows, and fit one model on all rows."""
    ...

def select_model(candidates: Sequence[tuple[str, Surrogate | CallbackSurrogate]], samples: ArrayLike, measures: ArrayLike, *, options: ModelSelectionOptions | None=None, loss: Callable[[FloatArray, FloatArray], float] | None=None) -> ModelSelectionResult:
    """Choose the candidate with the smallest held-out loss and refit it on all accepted rows."""
    ...

def train_active(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator, bounds: DesignBox, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, strategy: LearningStrategy='uncertainty', limits: ResponseLimits | None=None, options: ActiveLearningOptions | None=None, seed: int=0, acquisition: LearningAcquisition | None=None) -> ActiveLearningResult:
    """Train a surrogate `model` by active learning: fit, propose new designs, evaluate them, and repeat."""
    ...

def train_classifier_active(classifier: Classifier, evaluate: ResponseEvaluator, bounds: DesignBox, limits: ResponseLimits, *, initial_designs: ArrayLike | None=None, initial_measures: ArrayLike | None=None, options: ClassifierActiveLearningOptions | None=None, seed: int=0) -> ClassifierActiveLearningResult:
    """Train a Boolean `classifier` by active learning; a design is labeled good when its responses meet `limits`."""
    ...

def validate_uncertainty_threshold(model: Surrogate | CallbackSurrogate, samples: ArrayLike, observed: ArrayLike, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None) -> UncertaintyThresholdResult:
    """Compare the requirement labels of model predictions with those of observed measures at the same designs."""
    ...

def find_uncertainty_score(model: Surrogate | CallbackSurrogate, evaluate: ResponseEvaluator | Callable[[FloatArray], LearningEvaluation[MetadataT]], bounds: DesignBox | None, *, conversion: DeficitConversionOptions | None=None, scoring: DeficitScoringOptions | None=None, options: UncertaintyScoreSearchOptions | None=None, seed: int=0, sampler: UncertaintyCandidateSampler | None=None, score_good: VariantScoreCallback | None=None, score_bad: VariantScoreCallback | None=None) -> UncertaintyScoreSearchResult:
    """Evaluate a bounded sample of designs spread across the ranks of the absolute predicted score."""
    ...

def sample_limit_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    """Select up to one novel design near the response limits by searching along rays."""
    ...

def sample_exploration_line_search(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, ray_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: LineSearchSamplingOptions | None=None, seed: int=0, start_selector: RayStartSelector | None=None, direction_sampler: RayDirectionSampler | None=None) -> LineSearchSamplingResult:
    """Select up to one novel design inside the requested response region by searching along rays."""
    ...

def sample_limit_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    """Select up to one novel design near the response limits from a random pool."""
    ...

def sample_exploration_random(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, candidate_count: int | None=None, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: RegionalPoolOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None) -> RegionalSamplingResult:
    """Select up to one novel design inside the requested response region from a random pool."""
    ...

def sample_limit_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    """Select up to one novel design near the response limits by maximizing an acquisition from several starts."""
    ...

def sample_exploration_optimal_acquisition(model: Surrogate | CallbackSurrogate, bounds: DesignBox, output: int, *, lower: float | None=None, upper: float | None=None, evaluation_ledger: ArrayLike | None=None, allow_repeated_evaluations: bool=False, requested_count: int=1, options: OptimalSamplingOptions | None=None, seed: int=0, sampler: DesignBoxSampler | None=None, acquisition: SamplingAcquisition | None=None, optimizer: SamplingOptimizer | None=None) -> OptimalSamplingResult:
    """Select up to one novel design inside the requested response region by maximizing an acquisition from several starts."""
    ...

def read_workbook_model_data(path: str | PathLike[str], quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData:
    """Read the model data of an XLSX or ODS file; the parameters and the result are as for `Workbook.model_data`."""
    ...

def read_csv(path: str | PathLike[str], *, options: CsvOptions | None=None, rectangular: bool=True) -> list[list[str]]:
    """Read the literal text rows of a CSV file."""
    ...

def write_csv(path: str | PathLike[str], rows: Sequence[Sequence[str]], *, options: CsvOptions | None=None, rectangular: bool=True) -> None:
    """Write literal text rows to a CSV file with native quoting; `options` and `rectangular` are as for `read_csv`."""
    ...

def read_numeric_csv(path: str | PathLike[str], *, options: CsvOptions | None=None) -> list[list[float | None]]:
    """Read a CSV file of numbers; an empty cell is None, which differs from an explicit NaN or infinity."""
    ...

def write_numeric_csv(path: str | PathLike[str], rows: Sequence[Sequence[float | None]], *, options: CsvOptions | None=None) -> None:
    """Write rows of float or None to a CSV file; None, NaN, and signed infinities stay distinct."""
    ...

def parse_spreadsheet_value(text: str, *, limits: LiteralLimits | None=None) -> SpreadsheetValue:
    """Parse literal text into a `SpreadsheetValue` with a data grammar; no expression is evaluated."""
    ...

def format_spreadsheet_value(value: SpreadsheetValue, *, limits: LiteralLimits | None=None) -> str:
    """Format a `SpreadsheetValue` as literal text; `limits` are as for `parse_spreadsheet_value`."""
    ...

def staged_output_files(destinations: Sequence[str | PathLike[str]], write: Callable[[list[str]], StagedOutputT], *, limits: OutputLimits | None=None) -> StagedOutputT:
    """Write a group of output files through staged paths, so the destinations change together or not at all."""
    ...

def scatter_svg(points: ArrayLike, *, labels: ArrayLike | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a scatter plot of two-column point rows, with optional Boolean labels."""
    ...

def scatter_svg_colored(points: ArrayLike, colors: Sequence[Sequence[int]], *, categories: Sequence[ColorCategory] | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a scatter plot of two-column point rows with one `[r, g, b]` integer color per row."""
    ...

def history_svg(values: ArrayLike, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a history line of one value per zero-based index; a missing value breaks the line."""
    ...

def history_xy_svg(coordinates: ArrayLike, values: ArrayLike, *, order: Literal['strictly-increasing', 'nondecreasing']='strictly-increasing', line: HistoryLineName='line', figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw values against their coordinates, in the given order."""
    ...

def intervals_svg(lower: ArrayLike, upper: ArrayLike, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw one closed interval per index from `lower` and `upper`."""
    ...

def boxes_svg(lower: ArrayLike, upper: ArrayLike, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw two-dimensional boxes, one per row of `lower` and `upper`."""
    ...

def heatmap_svg(x_edges: ArrayLike, y_edges: ArrayLike, values: ArrayLike, *, color_label: str="", figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw sampled cells shaped y-by-x with a numerical color key."""
    ...

def diagnostic_svg(series: Sequence[Series2d], *, bands: Sequence[Band2d] | None=None, references: Sequence[ReferenceLine] | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None, note: str='') -> SvgPlot:
    """Draw a diagnostic plot of labeled series, bands, and reference lines."""
    ...

def level_crossings_1d(x: ArrayLike, values: ArrayLike, level: float, *, limits: FieldLimits | None=None) -> list[float]:
    """Return the coordinates where sampled `values` cross `level` along increasing `x`."""
    ...

def contours_2d(x: ArrayLike, y: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
    """Return the `ContourData` of a y-by-x grid of values at the given levels."""
    ...

def isosurfaces_3d(x: ArrayLike, y: ArrayLike, z: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> IsosurfaceData:
    """Return the `IsosurfaceData` of a z-by-y-by-x grid of values at the given levels."""
    ...

def svg_grid(plots: Sequence[SvgPlot], columns: int) -> SvgPlot:
    """Combine plots into one SVG grid with `columns` columns."""
    ...

def scatter_matrix_svg(samples: ArrayLike, labels: Sequence[str], *, pairs: Literal['full', 'lower-triangle', 'measure-variable']='full', measure_count: int=0, good: ArrayLike | None=None, box_lower: ArrayLike | None=None, box_upper: ArrayLike | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a scatter matrix: one panel per pair of variables, under one shared item limit."""
    ...

def ellipse_svg(center: Sequence[float], radii: Sequence[float], *, rotation_degrees: float=0.0, segments: int=64, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a finite ellipse as a polygon of `segments` chords (default 64)."""
    ...

def population_svg(objectives: ArrayLike, x_objective: int, y_objective: int, *, ranks: Sequence[int] | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw two objective columns of a population, with optional integer ranks."""
    ...

def surrogate_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw predicted against observed values, with optional standard deviations as error bars."""
    ...

def surrogate_residual_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw the residual (prediction minus observation) against the observation, with optional deviations."""
def surrogate_validation_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, title: str='', panels: Sequence[FigureOptions | None] | None=None, axes: Sequence[AxesOptions | None] | None=None) -> SvgPlot:
    """Draw the identity view and the residual view of a surrogate side by side, under `title`."""
    ...

def surrogate_calibration_svg(observed: ArrayLike, predicted: ArrayLike, standard_deviation: ArrayLike, *, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the coverage calibration curve of Gaussian predictions: observed against nominal coverage."""
    ...

def box_history_svg(lower: ArrayLike, upper: ArrayLike, names: Sequence[str], *, coordinates: ArrayLike | None=None, coordinate_label: str | None=None, coordinate_limits: tuple[float, float] | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the lower and upper bound of each variable of a box sequence in stacked panels."""
    ...

def isosurface_scene(data: IsosurfaceData, *, opacity: float=0.6) -> Scene3d:
    """Return a `Scene3d` of the triangles of an `IsosurfaceData`, with the given `opacity` (default 0.6)."""
    ...

def ellipsoid_scene(center: ArrayLike, semi_axis_vectors: ArrayLike, *, latitude: int=16, longitude: int=32, limits: FieldLimits | None=None) -> Scene3d:
    """Return a `Scene3d` of a polygonal ellipsoid from a finite center and three semi-axis vectors."""
    ...

def truss_diagnostic_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, cross_section_areas: ArrayLike | None=None, element_response: ArrayLike | None=None, node_displacements: ArrayLike | None=None, style: TrussPlotOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw a truss with its displacements, areas, and member responses, with a color key of the response."""
    ...

def read_xray_workbook(path: str | PathLike[str], evaluator_id: str, evaluator_version: str, *, limits: XRayResourceLimits | None=None, workbook_limits: WorkbookLimits | None=None) -> XRayDomain:
    """Read an X-Ray configuration workbook (XLSX or ODS) into a domain; no executable code is loaded."""
    ...

def read_xray_diagnostic_archive(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive:
    """Read an X-Ray diagnostic archive for inspection; no result is installed and no model is rebuilt."""
    ...

def finite_difference_gradient_and_hessian(objective: Callable[[FloatArray], float], point: ArrayLike, bounds: PointBounds | DesignBox | None=None, *, relative_step: CoordinateControl | None=None, typical_x: CoordinateControl | None=None, value_at_point: float | None=None) -> tuple[FloatArray, FloatArray]:
    """Return `(gradient, hessian)` of a scalar `objective` from the same probes."""
    ...

@final
class ClassificationPredicate:
    """The rule that turns evaluations into classifier labels: a response channel and its inclusive limits."""

    def __new__(cls, response: Literal['performance', 'physical_feasibility'], limits: ResponseLimits) -> ClassificationPredicate:
        """Create the rule from `response` ("performance" or "physical-feasibility") and `ResponseLimits`."""
        ...

    def matches(self, other: ClassificationPredicate) -> bool:
        """Return whether both predicates give the same labels, after scalar limits are broadcast."""
        ...

    @property
    def response(self) -> Literal['performance', 'physical_feasibility']:
        """Return the canonical response channel name."""
        ...

    @property
    def limits(self) -> ResponseLimits:
        """Return a copy of the normalized limits."""
        ...

def with_gaussian_selection_loss(model: Surrogate, loss: Callable[[FloatArray, FloatArray], float], *, name: str='python_gaussian_selection_loss') -> Surrogate:
    """Return a copy of a Gaussian-process `Surrogate` whose model selection uses a custom loss."""
    ...

@final
class MmaSubproblemContext:
    """The artificial-variable subproblem of MMA, as a custom `mma_solver` receives it."""

    def objective(self, variables: ArrayLike) -> FloatArray:
        """Return the subproblem objective for each [x, y] row."""
        ...

    def constraints(self, variables: ArrayLike) -> FloatArray:
        """Return `approximation(x) - y` for each supplied variable row."""
        ...

@final
class CandidateSliceData:
    """The sampled candidate region on a slice of one to three displayed coordinates, from `candidate_slice`."""

    @property
    def dimensions(self) -> list[int]:
        """Return the displayed zero-based design coordinates, in axis order."""
        ...

    @property
    def query_count(self) -> int:
        """Return the number of grid nodes that the classifier labeled."""
        ...

    @property
    def classification_batches(self) -> int:
        """Return the number of classifier calls."""
        ...

    @property
    def intervals(self) -> list[list[float]]:
        """Return the closed inside intervals of a 1D slice, or an empty list for a 2D or 3D slice."""
        ...

    @property
    def filled_triangles(self) -> list[list[list[float]]]:
        """Return the fill triangles of a 2D slice."""
        ...

    @property
    def vertices(self) -> list[list[float]]:
        """Return the distinct surface vertices of a 3D slice."""
        ...

    @property
    def faces(self) -> list[list[int]]:
        """Return the zero-based vertex indices of each surface triangle."""
        ...

    @property
    def closed_surface(self) -> bool:
        """Return True when the 3D faces form a closed surface with outward winding."""
        ...

    def svg(self, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None, camera: Camera3d | None=None, variable_names: Sequence[str] | None=None) -> SvgPlot:
        """Draw the slice without another classifier call; `camera` applies only to a 3D slice."""
        ...

def candidate_slice(bounds: DesignBox, plot_envelope: DesignBox, dimensions: Sequence[int], fixed_variables: ArrayLike, classifier: CandidateSliceClassifier, *, step_size: float | None=None, maximum_grid_points: int | None=2000000, membership_batch_size: int | None=10000, coarse_grid_stride: int | None=None) -> CandidateSliceData:
    """Sample the candidate region on a grid of a slice and return a `CandidateSliceData`."""
    ...

def ackley(points: ArrayLike, *, a: float=20.0, b: float=0.2, c: float=6.283185307179586) -> FloatArray:
    """Return the Ackley function value of each row of `points`."""
    ...

def branin(points: ArrayLike, *, a: float=1.0, b: float=0.12918450914398066, c: float=1.5915494309189535, r: float=6.0, s: float=10.0, t: float=0.039788735772973836) -> FloatArray:
    """Return the Branin function value of each row of `points`, which has two columns."""
    ...

def default_candidate_count(n_dimensions: int) -> int:
    """Return the default random-pool size for `n_dimensions` design variables; nothing is sampled."""
    ...

@final
class BatchCaseLimits:
    """Limits that apply to every case of a batch."""

    def __new__(cls, *, sample_count: int | None=None, maximum_iterations: int | None=None, maximum_function_evaluations: int | None=None) -> BatchCaseLimits:
        """Create the limits; a Boolean or fractional count raises `TypeError`, a zero sample count `ValueError`."""
        ...

    @property
    def sample_count(self) -> int | None:
        """Return the maximum sample count of each phase, or None."""
        ...

    @property
    def maximum_iterations(self) -> int | None:
        """Return the cap on the iteration count of each phase, or None."""
        ...

    @property
    def maximum_function_evaluations(self) -> int | None:
        """Return the cap on the total evaluated model rows of each case, or None."""
        ...

class CaseLimitsWarning(UserWarning):
    """Warning that the batch case limits changed the settings of a case or made two cases run equal settings."""
    ...

def enumerate_assignment_schemes(n_variants: int, *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> AssignmentEnumeration:
    """Enumerate the assignment schemes of `n_variants` variants under an optional budget of visited search states."""
    ...

def restricted_assignment_schemes(n_variants: Sequence[int], patterns_by_component: Sequence[Sequence[Sequence[bool]]], *, order: Literal['by-groups', 'restricted-growth']='by-groups', evaluation_budget: int | None=None) -> RestrictedAssignmentEnumeration:
    """Enumerate the assignment schemes of each component, restricted to its patterns, under one shared budget."""
    ...

# Region geometry descriptions and point hulls.
from .contracts import UncertaintyCandidateSampler
from .contracts import ConvexHullFacets, FacetMembershipOptions, FacetReferences, GeometryDescription, InwardHullFacets, LinearProgrammingMembership, LinearProgrammingMembershipOptions, MultiFidelityEvaluationMetadata, PlanarHullEvidence, StartBatchRowMetadata

def describe_geometry(region: CandidateRegion, *, geometry: GeometryWorkPolicy | None=None) -> GeometryDescription:
    """Return the normalized description of a region that the geometry comparisons use."""
    ...

def compute_convex_hull(points: ArrayLike, *, geometry: GeometryWorkPolicy | None=None) -> ConvexHullFacets:
    """Return the facets and the measure of the convex hull of finite points."""
    ...

def find_facet_reference_point_normal(facet_vertices: ArrayLike, facet_indices: ArrayLike, *, face_point_preference: Literal['center', 'vertex']='center') -> FacetReferences:
    """Return one reference point and one unit normal per supplied facet."""
    ...

def find_convex_hull_facet_normal_inside(points: ArrayLike, *, face_point_preference: Literal['center', 'vertex']='center', geometry: GeometryWorkPolicy | None=None) -> InwardHullFacets:
    """Return the hull facets with reference points, inward unit normals, and outward plane shifts."""
    ...

def is_in_convex_hull_with_facet_normal(facet_points: ArrayLike, inward_normals: ArrayLike, query_points: ArrayLike, *, options: FacetMembershipOptions | None=None, variant_good: VariantScoreCallback | None=None, variant_bad: VariantScoreCallback | None=None) -> RegionClassification:
    """Classify query points against inward facet planes."""
    ...

def is_in_convex_hull_linear_programming(hull_points: ArrayLike, query_points: ArrayLike, *, options: LinearProgrammingMembershipOptions | None=None, geometry: GeometryWorkPolicy | None=None) -> LinearProgrammingMembership:
    """Classify query points by one feasibility linear program per row over the hull points."""
    ...

__all__ += ['describe_geometry', 'compute_convex_hull', 'find_facet_reference_point_normal', 'find_convex_hull_facet_normal_inside', 'is_in_convex_hull_with_facet_normal', 'is_in_convex_hull_linear_programming']

# Point-optimization figures: result views, progress views, objective landscapes, and animation writers.
from .contracts import ConstraintRecord, ConstraintSlice, DesignVariableSummaryPlotOptions, FrameSequence, GifSummary, GradientArrow, GradientStep, HistoryRendererName, LandscapeObjective, LineSearchTrial, ParetoArchivePlotOptions, PointResultFigure, PointResultLandscape, PointResultPlotOptions, PopulationFrame, ScalarizedObjectivePlotOptions

POPULATION_MATRIX_VARIABLES: int
FRAME_MANIFEST_FILE: str
FRAME_SEQUENCE_SCHEMA: str

@final
class LandscapeGrid:
    """Prepared scalar landscape on a grid of two design coordinates."""

    def __new__(cls, first: int, second: int, x: ArrayLike, y: ArrayLike, values: ArrayLike) -> LandscapeGrid:
        """Create a grid from supplied nodes and values."""
        ...

    @property
    def first(self) -> int:
        """Return the zero-based design coordinate along `x` (the grid columns)."""
        ...

    @property
    def second(self) -> int:
        """Return the zero-based design coordinate along `y` (the grid rows)."""
        ...

    @property
    def x(self) -> FloatArray:
        """Return a copy of the nodes of coordinate `first`."""
        ...

    @property
    def y(self) -> FloatArray:
        """Return a copy of the nodes of coordinate `second`."""
        ...

    @property
    def values(self) -> FloatArray:
        """Return a copy of the values, shape `[len(y), len(x)]`; `+inf` marks an unavailable value."""
        ...

    @property
    def unavailable_points(self) -> int:
        """Return the number of unavailable values (`+inf`); the contours omit every cell with one."""
        ...

    def quantile_levels(self, count: int) -> list[float] | None:
        """Return `count` contour levels at interior value quantiles of the finite values."""
        ...

    def contours(self, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
        """Return the contours of the finite part of the landscape at finite, distinct `levels` (at most 64)."""
        ...

    def background(self, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ObjectiveBackground:
        """Return the objective background of the progress views: filled bands and level lines at `levels`."""
        ...

@final
class ObjectiveBackground:
    """Objective background of a progress view: filled contour bands and level lines of one pair."""

    @property
    def pair(self) -> list[int]:
        """Return the zero-based `[across, up]` design coordinates of the background."""
        ...

    @property
    def lines(self) -> ContourData:
        """Return the level lines and the omitted cells as `ContourData`."""
        ...

    @property
    def band_edges(self) -> list[float]:
        """Return the band edges, increasing: the finite minimum, the inner levels, and the finite maximum."""
        ...

def point_optimization_results_svg(iterations: ArrayLike, designs: ArrayLike, objective_values: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, feasible: Sequence[bool | None] | None=None, landscape: PointResultLandscape | None=None, gradient: GradientArrow | None=None, style: PointResultPlotOptions | None=None, figure: FigureOptions | None=None) -> PointResultFigure:
    """Draw the result dashboard of one point-optimization run from its retained history."""
    ...

def pareto_archive_svg(pareto_designs: ArrayLike, pareto_objectives: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, final_population_objectives: ArrayLike | None=None, style: ParetoArchivePlotOptions | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the Pareto archive of a multiobjective run."""
    ...

def scalarized_objectives_svg(iterations: ArrayLike, base_objectives: ArrayLike, scalar_objectives: ArrayLike, *, style: ScalarizedObjectivePlotOptions | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the scalarized-objective views of one run."""
    ...

def design_variable_summaries_svg(iterations: ArrayLike, designs: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, style: DesignVariableSummaryPlotOptions | None=None, figure: FigureOptions | None=None) -> list[SvgPlot]:
    """Draw one three-panel summary figure per design variable."""
    ...

def design_limits(lower: float, upper: float, history: ArrayLike, use_design_space_limits: bool) -> tuple[float, float]:
    """Return finite display limits `(low, high)` of one design coordinate from its bounds and its history."""
    ...

def objective_progress_pairs(dimension: int, *, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None) -> tuple[list[list[int]], int]:
    """Return the shown coordinate pairs of `objective_progress_svg` and the number of available pairs."""
    ...

def population_matrix_pairs(dimension: int, selected_variables: Sequence[int] | None=None) -> list[list[int]]:
    """Return the zero-based `[across, up]` pairs of the lower-triangle population matrix, in panel order."""
    ...

def objective_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, populations: Sequence[ArrayLike] | None=None, contours: Sequence[ObjectiveBackground] | None=None, frame: int | None=None, algorithm: str | None=None, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None, include_legend: bool=True, include_arrow: bool=True, arrow_scale: float=0.01, line_type: HistoryRendererName='line', variable_names: Sequence[str] | None=None, use_design_space_as_axis_limits: bool=True, background_label: str='objective', figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the objective progress of a point-optimization run."""
    ...

def gradient_progress_svg(initial_point: ArrayLike, steps: Sequence[GradientStep], lower: ArrayLike, upper: ArrayLike, *, contour: ObjectiveBackground | None=None, frame: int | None=None, optimization_method: str='Conjugate gradient', design_variable_names: Sequence[str] | None=None, arrow_scale: float | None=None, use_design_space_as_axis_limits: bool=True, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the gradient and search-direction progress of a two- or three-variable gradient run."""
    ...

def wolfe_conditions_svg(search: ScalarLineSearchResult | LineSearchResult, *, figure: FigureOptions | None=None) -> SvgPlot:
    """Compare objective changes and slopes with the retained Wolfe limits."""
    ...

def line_search_progress_svg(trials: Sequence[LineSearchTrial], *, iteration: int, search_step_size: float, design_step_size: float, converged: bool, selected_objective_value: float, curve: ArrayLike | None=None, frame: int | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the trials of one line search and the step that the solver record retained."""
    ...

def line_search_curve_step_sizes(trials: Sequence[LineSearchTrial], *, search_step_size: float, discretization: int) -> list[float]:
    """Return the step sizes of the reference curve of `line_search_progress_svg`."""
    ...

def constraint_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, records: Sequence[ConstraintRecord], lower: ArrayLike, upper: ArrayLike, *, tolerance: float | None=None, contour: ObjectiveBackground | None=None, constraints: ConstraintSlice | None=None, frame: int | None=None, optimization_method: str | None=None, design_variable_names: Sequence[str] | None=None, arrow_scale: float=0.01, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, background_label: str='objective', figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the constrained progress of a run."""
    ...

def population_progress_svg(frames: Sequence[PopulationFrame], initial_population: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, method: str='Population', contour: ObjectiveBackground | None=None, frame: int | None=None, selected_variables: Sequence[int] | None=None, variable_names: Sequence[str] | None=None, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the generations of a population method as a lower-triangle matrix of pair panels."""
    ...

def check_landscape_budget(pair_count: int, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> int:
    """Return the grid point count `pair_count * resolution**2` of a view after the cap check."""
    ...

def objective_landscape(fixed_design: ArrayLike, first: int, second: int, x_limits: tuple[float, float], y_limits: tuple[float, float], lower: ArrayLike, upper: ArrayLike, objective: LandscapeObjective, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> LandscapeGrid:
    """Evaluate a scalar on the slice of `fixed_design` that varies coordinates `first` and `second`."""
    ...

def write_frame_sequence(parent: str | PathLike[str], name: str, plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, initial_frame: int | None=None, selected_frames: Sequence[int] | None=None, slider_label: str='frame', title: str='') -> FrameSequence:
    """Write a list of SVG frames as a numbered frame sequence with a manifest, as one set."""
    ...

def write_gif(path: str | PathLike[str], plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, frame_delay_milliseconds: float | None=None, loop_count: int=0, comment: str | None=None, scale: float | None=None, quantization_speed: int=10, workers: int | None=None) -> GifSummary:
    """Write a list of SVG frames as one GIF file."""
    ...

__all__ += ['POPULATION_MATRIX_VARIABLES', 'FRAME_MANIFEST_FILE', 'FRAME_SEQUENCE_SCHEMA', 'LandscapeGrid', 'ObjectiveBackground', 'point_optimization_results_svg', 'pareto_archive_svg', 'scalarized_objectives_svg', 'design_variable_summaries_svg', 'design_limits', 'objective_progress_pairs', 'population_matrix_pairs', 'objective_progress_svg', 'gradient_progress_svg', 'line_search_progress_svg', 'wolfe_conditions_svg', 'line_search_curve_step_sizes', 'constraint_progress_svg', 'population_progress_svg', 'check_landscape_budget', 'objective_landscape', 'write_frame_sequence', 'write_gif']

# Convex hull figures, palettes, azimuth turns, truss structure figures, and component figures.
from .contracts import AzimuthRotationFrame, AzimuthRotationOptions, ComponentPlotOptions, PaletteRequest, RotationGifOptions, TolPaletteName, TrussStructureOptions

def convex_hull_svg(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike, *, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw the supplied facets of a one- or two-coordinate convex hull."""
    ...

def convex_hull_scene(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike) -> Scene3d:
    """Convert the supplied triangular facets of a three-coordinate convex hull to a `Scene3d`."""
    ...

def color_palette_ibm(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    """Return IBM palette colors as rows of red, green, and blue in [0, 1]."""
    ...

def color_palette_okabe_ito(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    """Return Okabe-Ito palette colors as rows of red, green, and blue in [0, 1]."""
    ...

def color_palette_tol(index: PaletteRequest | Sequence[PaletteRequest] | None=None, palette_type: TolPaletteName='bright') -> FloatArray:
    """Return Paul Tol palette colors as rows of red, green, and blue in [0, 1]."""
    ...

def azimuth_rotation_frame_count(rotation: AzimuthRotationOptions | None=None) -> int:
    """Return the number of frames of one azimuth turn."""
    ...

def azimuth_rotation_frame(scene: Scene3d, camera: Camera3d | None, frame: int, *, rotation: AzimuthRotationOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> AzimuthRotationFrame:
    """Render frame `frame` (zero-based) of one full azimuth turn of a scene."""
    ...

def azimuth_rotation_gif(scene: Scene3d, camera: Camera3d | None, path: str | PathLike[str], *, rotation: AzimuthRotationOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None, gif_options: RotationGifOptions | None=None) -> GifSummary:
    """Write one full azimuth turn of a scene as a looping GIF file."""
    ...

def truss_structure_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, node_forces: ArrayLike | None=None, prescribed_displacements: ArrayLike | None=None, cross_section_areas: ArrayLike | None=None, initial_design: ArrayLike | None=None, initial_displacements: ArrayLike | None=None, optimized_design: ArrayLike | None=None, optimized_displacements: ArrayLike | None=None, sample_designs: ArrayLike | None=None, sample_displacements: ArrayLike | None=None, style: TrussStructureOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw the structure figure of a movable-node truss."""
    ...

def component_boxes_svg(lower: ArrayLike, upper: ArrayLike, component_indices: Sequence[Sequence[int]], *, variable_names: Sequence[str] | None=None, style: ComponentPlotOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw the box of each component in that component's own coordinates."""
    ...

def component_regions_svg(slices: Sequence[CandidateSliceData], *, variable_names: Sequence[Sequence[str]] | None=None, style: ComponentPlotOptions | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw the candidate region of each component in that component's own coordinates."""
    ...

def movable_node_positions(designs: ArrayLike, definition: TrussApplicationDefinition) -> FloatArray:
    """Return one complete node geometry per design of a movable-node truss."""
    ...

__all__ += ['convex_hull_svg', 'convex_hull_scene', 'color_palette_ibm', 'color_palette_okabe_ito', 'color_palette_tol', 'azimuth_rotation_frame_count', 'azimuth_rotation_frame', 'azimuth_rotation_gif', 'truss_structure_svg', 'component_boxes_svg', 'component_regions_svg', 'movable_node_positions']

# SSO run-history views, region-state evolution, box scenes, styled projections, and batch figures.
from .contracts import BatchFigureRun, BatchMeasureScale, BatchViewOptions, BoxSceneStyle, EvolutionLegend, EvolutionPanel, NamedPlot, ProjectionData, ProjectionStyle, SensitivityView, SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SsoRunHistory

def sso_metric_views(history: SsoRunHistory, *, options: SsoMetricOptions | None=None) -> list[NamedPlot]:
    """Draw the single-run views of one SSO run history."""
    ...

def sso_comparison_views(box_runs: Sequence[SsoComparisonRun], component_runs: Sequence[SsoComparisonRun], *, options: SsoComparisonOptions | None=None) -> list[NamedPlot]:
    """Draw the comparison views of several box and component run histories."""
    ...

def component_evolution_svg(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw one region-state evolution panel of one or two coordinates."""
    ...

def component_evolution_scene(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None) -> Scene3d:
    """Build the 3D scene of one region-state evolution panel of three coordinates."""
    ...

def box_scene(lower: ArrayLike, upper: ArrayLike, *, dimensions: Sequence[int] | None=None, style: BoxSceneStyle | None=None) -> Scene3d:
    """Build the scene of a three-dimensional box: its twelve edges and, with `alpha > 0`, its faces."""
    ...

def projection_svg(data: ProjectionData, *, style: ProjectionStyle | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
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
    """Return the geometry of one population stage view: the numbers that `population_stage_svg` draws."""
    ...

def population_stage_svg(history: PopulationStageHistory, *, frame: int | None=None, contour: ObjectiveGrid | None=None, style: PopulationStageOptions | None=None, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw one population stage view."""
    ...

def bayesian_frame_svg(frame: BayesianFrame, *, include_legend: bool=True, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw one Bayesian progress frame of a one-variable run."""
    ...

def bayesian_history_svg(history: BayesianHistory, *, include_legend: bool=True, figure: FigureOptions | None=None) -> SvgPlot:
    """Draw the scalar history of a Bayesian run."""
    ...

def bayesian_history_objective_points(history: BayesianHistory) -> FloatArray:
    """Return the points of the best-objective panel as a float64 array of shape `(n_records + 1, 2)`."""
    ...

def bayesian_history_acquisition_points(history: BayesianHistory) -> FloatArray:
    """Return the points of the acquisition panel as an array of shape `(n_records, 2)`."""
    ...

def bayesian_history_acquisition_series(history: BayesianHistory) -> list[tuple[BayesianAcquisitionKind, FloatArray]]:
    """Return the acquisition points of each score kind present."""
    ...

def bayesian_history_segments(points: ArrayLike) -> list[list[int]]:
    """Return the line segments of a history point list as lists of zero-based row indices."""
    ...

def bayesian_history_objective_axis_is_logarithmic(history: BayesianHistory) -> bool:
    """Return whether the best-objective panel of `bayesian_history_svg` uses a logarithmic axis."""
    ...

def surrogate_sections_svg(training_designs: ArrayLike, training_measures: ArrayLike, predict: SectionPredictor, *, options: SectionPlotOptions | None=None) -> SvgPlot:
    """Draw one-variable sections of a model through the column mean of its training designs."""
    ...

def top_down_iteration_progress_svg(history: ProgressHistory, *, options: ProgressPlotOptions | None=None) -> list[ProgressFigure]:
    """Draw the top-down learning progress: one figure per selected measure and selected round."""
    ...

def cross_validation_svg(true_measures: ArrayLike, predictions: ArrayLike, fold_index: Sequence[int], metrics: RegressionMetricsView | RegressionMetrics, fold_metrics: Sequence[RegressionMetricsView | RegressionMetrics | None], *, options: CrossValidationPlotOptions | None=None) -> SvgPlot:
    """Compare held-out predictions with observations: one panel per measure, or per measure and fold."""
    ...

def classifier_training_svg(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None, figure: FigureOptions | None=None, axes: AxesOptions | None=None) -> SvgPlot:
    """Draw two-column classifier training designs."""
    ...

def classifier_training_scene(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None) -> Scene3d:
    """Convert three-column classifier training designs into a 3D scene."""
    ...

__all__ += ['MAX_STAGE_PAIR_ROWS', 'MAX_SWARM_PANELS', 'MAX_CONNECTED_GROUPS', 'STACK_TOLERANCE', 'population_stage_data', 'population_stage_svg', 'bayesian_frame_svg', 'bayesian_history_svg', 'bayesian_history_objective_points', 'bayesian_history_acquisition_points', 'bayesian_history_acquisition_series', 'bayesian_history_segments', 'bayesian_history_objective_axis_is_logarithmic', 'surrogate_sections_svg', 'top_down_iteration_progress_svg', 'cross_validation_svg', 'classifier_training_svg', 'classifier_training_scene']


# Boundary-band selection of the training designs near a requirement limit.
from .contracts import BoundaryBandSelection

def select_boundary_band(deficits: ArrayLike, *, band: float=0.1, minimum_count: int=20) -> BoundaryBandSelection:
    """Select the training designs whose absolute deficit lies in a band, widened to a minimum count."""
    ...

__all__ += ['select_boundary_band']

def truncated_newton(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: TruncatedNewtonOptions | None=None, gradient: ScalarDerivativeProvider | None=None, hessian_vector_function: Callable[[FloatArray, FloatArray], ArrayLike] | None=None, line_search: CustomLineSearch | None=None, progress: Callable[[TruncatedNewtonIteration], bool] | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> TruncatedNewtonResult:
    """Minimize a smooth bounded merit by truncated Newton steps."""
    ...

def spectral_projected_gradient(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: SpectralProjectedGradientOptions | None=None, gradient: ScalarDerivativeProvider | None=None, progress: Callable[[SpectralProjectedGradientIteration], bool] | None=None, vectorized: bool=False, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None) -> SpectralProjectedGradientResult:
    """Minimize a smooth box merit with spectral projection and a nonmonotone Armijo search."""
    ...

def prox_l1(v: ArrayLike, step: float, *, weight: float=1.0, bounds: PointBounds | DesignBox | None=None) -> FloatArray:
    """Apply weighted L1 soft thresholding to design rows inside optional bounds."""
    ...

def prox_box(v: ArrayLike, step: float, *, bounds: PointBounds | DesignBox) -> FloatArray:
    """Project design rows onto a closed box."""
    ...

def prox_nonnegative(v: ArrayLike, step: float) -> FloatArray:
    """Set negative coordinates of design rows to zero."""
    ...

def prox_l2_ball(v: ArrayLike, step: float, *, radius: float=1.0) -> FloatArray:
    """Project design rows onto a Euclidean ball about zero."""
    ...

def proximal_gradient(smooth: Callable[[FloatArray], ArrayLike], smooth_gradient: Callable[[FloatArray], ArrayLike], prox: Callable[[FloatArray, float], ArrayLike], nonsmooth_value: Callable[[FloatArray], ArrayLike], initial_design: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, evaluation_budget: int | None=None, options: ProximalGradientOptions | None=None, progress: Callable[[ProximalGradientIteration], bool] | None=None) -> ProximalGradientResult:
    """Minimize a smooth term plus a closed convex term from one starting design."""
    ...


def stochastic_gradient(objective: Callable[[FloatArray, NDArray[np.uintp]], ArrayLike], gradient: Callable[[FloatArray, NDArray[np.uintp]], ArrayLike], n_samples: int, initial_design: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, evaluation_budget: int | None=None, seed: int=0, options: StochasticGradientOptions | None=None, progress: Callable[[StochasticGradientIteration], bool] | None=None) -> StochasticGradientResult:
    """Minimize a finite mean loss with shuffled mini-batches and box projection."""
    ...

def brent_search(objective: Callable[[FloatArray], float], starting_point: ArrayLike, direction: ArrayLike, maximum_step: float, *, minimum_step: float=0.0, options: BrentOptions | None=None, starting_value: float | None=None, bounds: PointBounds | DesignBox | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation: EvaluationOptions | None=None) -> BrentSearchResult:
    """Minimize a scalar along a bounded line with Brent's method."""
    ...

def powell_conjugate_directions(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: PowellConjugateDirectionsOptions | None=None, progress: Callable[[PowellConjugateDirectionsIteration], bool] | None=None, vectorized: bool=False) -> PowellConjugateDirectionsResult:
    """Minimize a scalar merit inside finite bounds with Powell's conjugate directions."""
    ...

def subplex(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: SubplexOptions | None=None, progress: Callable[[SubplexIteration], bool] | None=None, vectorized: bool=False) -> SubplexResult:
    """Minimize a scalar merit over a finite box by adaptive subspace searches."""
    ...

def dividing_rectangles(objective: Objective | VectorizedObjective, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: DividingRectanglesOptions | None=None, progress: Callable[[DividingRectanglesIteration], bool] | None=None, vectorized: bool=False) -> DividingRectanglesResult:
    """Minimize a scalar objective in a finite box by dividing rectangles (DIRECT)."""
    ...

def simulated_annealing(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: SimulatedAnnealingOptions | None=None, progress: Callable[[SimulatedAnnealingIteration], bool] | None=None, vectorized: bool=False) -> SimulatedAnnealingResult:
    """Search a finite box by simulated annealing."""
    ...

def stogo(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: StogoOptions | None=None, gradient: ScalarDerivativeProvider | None=None, progress: Callable[[StogoIteration], bool] | None=None, vectorized: bool=False) -> StogoResult:
    """Minimize a smooth box objective by stochastic global optimization (StoGO)."""
    ...

def basin_hopping(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: BasinHoppingOptions | None=None, progress: Callable[[BasinHoppingIteration], bool] | None=None, vectorized: bool=False) -> BasinHoppingResult:
    """Search for lower minima by perturbing and locally minimizing a design."""
    ...

def multistart(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: MultistartOptions | None=None, progress: Callable[[MultistartIteration], bool] | None=None, vectorized: bool=False) -> MultistartResult:
    """Minimize a scalar objective with local searches from selected samples in a finite box."""
    ...

def strength_pareto_evolution(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: StrengthParetoEvolutionOptions | None=None, verify_final_archive: bool=True, progress: Callable[[StrengthParetoEvolutionIteration], bool] | None=None, vectorized: bool=False) -> StrengthParetoEvolutionResult:
    """Approximate a feasible front by the Strength Pareto Evolutionary Algorithm 2 (SPEA2)."""
    ...

def simplicial_homology_global_optimization(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: SimplicialHomologyOptions | None=None, progress: Callable[[SimplicialHomologyIteration], bool] | None=None, vectorized: bool=False) -> SimplicialHomologyResult:
    """Refine a simplicial grid and solve locally at candidate minima."""
    ...

def radial_basis_optimization(objective: Objective | VectorizedObjective, bounds: PointBounds | DesignBox, *, initial_design: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: RadialBasisOptimizationOptions | None=None, progress: Callable[[RadialBasisIteration], bool] | None=None, vectorized: bool=False) -> RadialBasisResult:
    """Balance radial basis predictions against distance from sampled designs."""
    ...

def tree_parzen_estimator(objective: Objective | VectorizedObjective, bounds: PointBounds | DesignBox, *, initial_design: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, options: TreeParzenEstimatorOptions | None=None, progress: Callable[[TreeParzenEstimatorIteration], bool] | None=None, vectorized: bool=False) -> TreeParzenEstimatorResult:
    """Rank proposals by the ratio of densities fitted to two groups of observations."""
    ...

def random_forest_optimization(objective: Objective | VectorizedObjective, bounds: PointBounds | DesignBox, *, initial_design: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, options: RandomForestOptions | None=None, progress: Callable[[RandomForestIteration], bool] | None=None, vectorized: bool=False) -> RandomForestResult:
    """Select trials by forest improvement and periodic uniform sampling."""
    ...

def successive_halving(objective: Callable[[FloatArray, float], ArrayLike], bounds: PointBounds | DesignBox, min_resource: float, max_resource: float, *, evaluation_budget: int | None=None, resource_budget: float | None=None, options: SuccessiveHalvingOptions | None=None, progress: Callable[[SuccessiveHalvingIteration], bool] | None=None) -> SuccessiveHalvingResult:
    """Promote designs through increasing resources in one bracket or a Hyperband schedule."""
    ...

def multiobjective_bayesian_optimization(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: MultiobjectiveBayesianOptions | None=None, verify_final_archive: bool=True, progress: Callable[[MultiobjectiveBayesianIteration], bool] | None=None, vectorized: bool=False) -> MultiobjectiveBayesianResult:
    """Select tradeoffs by scalarized improvement or expected hypervolume improvement."""
    ...

def hypervolume_evolution(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: HypervolumeEvolutionOptions | None=None, verify_final_archive: bool=True, progress: Callable[[HypervolumeEvolutionIteration], bool] | None=None, vectorized: bool=False) -> HypervolumeEvolutionResult:
    """Approximate a Pareto front with one child and one deletion per generation."""
    ...

def decomposition_evolution(objective: Callable[[FloatArray], ArrayLike], bounds: DesignBox, *, initial: ArrayLike | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, integer_variables: list[int] | None=None, seed: int=0, options: DecompositionEvolutionOptions | None=None, verify_final_archive: bool=True, progress: Callable[[DecompositionEvolutionIteration], bool] | None=None, vectorized: bool=False) -> DecompositionEvolutionResult:
    """Search for tradeoffs with the multiobjective evolutionary algorithm based on decomposition (MOEA/D)."""
    ...

@final
class ScalarizedProblem:
    """Reusable scalarization of a deterministic vector objective."""

    def evaluate(self, objective: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, bounds: PointBounds | DesignBox, points: ArrayLike, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, vectorized: bool=False) -> ScalarizedEvaluation:
        """Evaluate transformed rows, including any auxiliary coordinate last."""
        ...

    def solve(self, objective: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, solver: SolverName='sqp', options: SolveOptions | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation_budget: int | None=None, vectorized: bool=False) -> SolveResult:
        """Solve from one original start. The evaluation budget counts transformed rows."""
        ...

def epsilon_constraint_problem(epsilon: ArrayLike, *, primary: int=0) -> ScalarizedProblem:
    """Limit all objectives except the zero-based primary column, in objective order."""
    ...

def chebyshev_problem(ideal: ArrayLike, weights: ArrayLike, *, augmentation: float=0.0001) -> ScalarizedProblem:
    """Bound weighted deviations from the ideal by a free last coordinate."""
    ...

def achievement_problem(reference: ArrayLike, weights: ArrayLike, *, augmentation: float=0.0001) -> ScalarizedProblem:
    """Divide deviations from the reference by positive weights and minimize the augmented maximum."""
    ...

def scalarized_pareto_front(objective: Callable[[FloatArray], ArrayLike], initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: ScalarizedParetoFrontOptions | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, evaluation_budget: int | None=None, progress: Callable[[ScalarizedParetoIteration], bool] | None=None, vectorized: bool=False) -> ScalarizedParetoFrontResult:
    """Estimate nondominated tradeoffs from a payoff table and scalar subproblems."""
    ...

def normal_boundary_intersection_problem(payoff_table: ArrayLike, beta: ArrayLike) -> ScalarizedProblem:
    """Build a normal boundary intersection from payoff rows and simplex weights."""
    ...

def goal_attainment_problem(goals: ArrayLike, weights: ArrayLike) -> ScalarizedProblem:
    """Minimize gamma subject to F(x) - goals <= gamma * weights."""
    ...

def minimax_problem() -> ScalarizedProblem:
    """Minimize an upper bound on all objectives."""
    ...

def goal_outcomes(transformation: ScalarizedProblem, objective: Callable[[FloatArray], ArrayLike], bounds: PointBounds | DesignBox, result: SolveResult, *, vectorized: bool=False) -> list[bool | None]:
    """Observe which goals the returned design meets in one fresh call outside the solve budget."""
    ...

def cobyla(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: CobylaOptions | None=None, progress: Callable[[CobylaIteration], bool] | None=None, vectorized: bool=False) -> CobylaResult:
    """Reduce the maximum constraint violation and then improve the cost using linear models."""
    ...

def uobyqa(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: UobyqaOptions | None=None, progress: Callable[[UobyqaIteration], bool] | None=None, vectorized: bool=False) -> UobyqaResult:
    """Fit a full quadratic model from unbounded samples."""
    ...

def newuoa(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: NewuoaOptions | None=None, progress: Callable[[NewuoaIteration], bool] | None=None, vectorized: bool=False) -> NewuoaResult:
    """Minimize an unconstrained objective with minimum-change curvature updates."""
    ...

def bobyqa(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, options: BobyqaOptions | None=None, progress: Callable[[BobyqaIteration], bool] | None=None, vectorized: bool=False) -> BobyqaResult:
    """Minimize inside a finite box."""
    ...

def lincoa(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, linear_constraints: LinearConstraintsOptions | None=None, linear_tolerance: float | None=None, options: LincoaOptions | None=None, progress: Callable[[LincoaIteration], bool] | None=None, vectorized: bool=False) -> LincoaResult:
    """Minimize from a feasible point with optional linear_constraints (Ax <= b and Ex = d)."""
    ...

def implicit_filtering(objective: Objective | VectorizedObjective, initial_point: ArrayLike, bounds: PointBounds | DesignBox, *, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: ImplicitFilteringOptions | None=None, progress: Callable[[ImplicitFilteringIteration], bool] | None=None, vectorized: bool=False) -> ImplicitFilteringResult:
    """Minimize a scalar merit in a finite box by implicit filtering."""
    ...

@final
class LinearLeastSquares:
    """Dense linear residuals with one interval per variable."""

    def __new__(cls, matrix: ArrayLike, rhs: ArrayLike, bounds: PointBounds | DesignBox) -> LinearLeastSquares:
        """Copy and validate the coefficients and bounds."""
        ...

    @property
    def matrix(self) -> FloatArray:
        """Copy the coefficient matrix with one column per variable."""
        ...

    @property
    def rhs(self) -> FloatArray:
        """Copy the target vector with one entry per matrix row."""
        ...

    @property
    def bounds(self) -> PointBounds:
        """Return the closed intervals as PointBounds."""
        ...

    def objective(self, points: ArrayLike) -> FloatArray:
        """Return half the squared residual norm per design row."""
        ...

def nonnegative_least_squares(A: ArrayLike, b: ArrayLike, *, options: LinearLeastSquaresOptions | None=None, progress: Callable[[LinearLeastSquaresIteration], bool] | None=None) -> LinearLeastSquaresResult:
    """Fit A @ x to b with nonnegative variables by the Lawson-Hanson method."""
    ...

def bounded_least_squares(A: ArrayLike, b: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, options: LinearLeastSquaresOptions | None=None, progress: Callable[[LinearLeastSquaresIteration], bool] | None=None) -> LinearLeastSquaresResult:
    """Fit A @ x to b between lower and upper by the Stark-Parker method."""
    ...

def powell_hybrid(residual: Callable[[FloatArray], ArrayLike], initial_design: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, evaluation_budget: int | None=None, options: PowellHybridOptions | None=None, progress: Callable[[PowellHybridIteration], bool] | None=None) -> EquationResult[PowellHybridIteration]:
    """Solve a square system with scaled dogleg steps and Broyden updates."""
    ...

def broyden(residual: Callable[[FloatArray], ArrayLike], initial_design: ArrayLike, *, bounds: PointBounds | DesignBox | None=None, jacobian: Callable[[FloatArray], ArrayLike] | None=None, evaluation_budget: int | None=None, options: BroydenOptions | None=None, progress: Callable[[BroydenIteration], bool] | None=None) -> EquationResult[BroydenIteration]:
    """Find a root of a square system with direct or inverse Broyden updates."""
    ...

__all__ += ['truncated_newton', 'spectral_projected_gradient', 'prox_l1', 'prox_box', 'prox_nonnegative', 'prox_l2_ball', 'proximal_gradient', 'stochastic_gradient', 'brent_search', 'powell_conjugate_directions', 'subplex', 'dividing_rectangles', 'simulated_annealing', 'stogo', 'basin_hopping', 'multistart', 'simplicial_homology_global_optimization', 'radial_basis_optimization', 'tree_parzen_estimator', 'random_forest_optimization', 'successive_halving', 'multiobjective_bayesian_optimization', 'strength_pareto_evolution', 'hypervolume_evolution', 'decomposition_evolution', 'ScalarizedProblem', 'epsilon_constraint_problem', 'chebyshev_problem', 'achievement_problem', 'scalarized_pareto_front', 'normal_boundary_intersection_problem', 'goal_attainment_problem', 'minimax_problem', 'goal_outcomes', 'cobyla', 'uobyqa', 'newuoa', 'bobyqa', 'lincoa', 'implicit_filtering', 'LinearLeastSquares', 'bounded_least_squares', 'nonnegative_least_squares', 'powell_hybrid', 'broyden']

@final
class Interval:
    """A closed scalar interval with an enclosure guarantee."""

    def __new__(cls, lower: float, upper: float, *, bound_rigorous: bool = True) -> Interval: ...
    @property
    def lower(self) -> float:
        """Return the lower endpoint."""
        ...
    @property
    def upper(self) -> float:
        """Return the upper endpoint."""
        ...
    @property
    def bound_rigorous(self) -> bool:
        """Return whether the interval has a finite enclosure guarantee."""
        ...
    def __neg__(self) -> Interval: ...
    def __add__(self, other: Interval | float, /) -> Interval: ...
    def __radd__(self, other: float, /) -> Interval: ...
    def __sub__(self, other: Interval | float, /) -> Interval: ...
    def __rsub__(self, other: float, /) -> Interval: ...
    def __mul__(self, other: Interval | float, /) -> Interval: ...
    def __rmul__(self, other: float, /) -> Interval: ...
    def __truediv__(self, other: Interval | float, /) -> Interval: ...
    def __rtruediv__(self, other: float, /) -> Interval: ...
    def __pow__(self, exponent: float, /) -> Interval: ...
    def exp(self) -> Interval:
        """Estimate the exponential range."""
        ...
    def log(self) -> Interval:
        """Estimate the natural logarithm range for a positive interval."""
        ...
    def sin(self) -> Interval:
        """Estimate the sine range in radians."""
        ...
    def cos(self) -> Interval:
        """Estimate the cosine range in radians."""
        ...
    def tan(self) -> Interval:
        """Estimate the tangent range in radians."""
        ...

@final
class HessianBounds:
    """Eigenvalue limits for a symmetric Hessian."""

    @property
    def lower(self) -> float:
        """Return the lower eigenvalue limit."""
        ...
    @property
    def upper(self) -> float:
        """Return the upper eigenvalue limit."""
        ...
    @property
    def bound_rigorous(self) -> bool:
        """Return whether the limits carry a finite enclosure guarantee."""
        ...

def hessian_eigenvalue_bounds(
    hessian: Sequence[Sequence[Interval]], *, dimension: int | None = None
) -> HessianBounds:
    """Bound eigenvalues from a nonempty square interval Hessian."""
    ...

def estimate_hessian_bounds(
    values: Callable[[FloatArray], ArrayLike], lower: ArrayLike, upper: ArrayLike
) -> tuple[HessianBounds, ...]:
    """Estimate Hessian eigenvalue ranges at the center of a finite box."""
    ...

@final
class NonnegativeCone:
    """Require each slack entry to be nonnegative."""

    def __new__(cls, dimension: int) -> NonnegativeCone:
        """Create a block with positive dimension."""
        ...

    @property
    def dimension(self) -> int:
        """Return the number of slack entries."""
        ...

@final
class SecondOrderCone:
    """Require the first slack entry to bound the Euclidean norm of the others."""

    def __new__(cls, dimension: int) -> SecondOrderCone:
        """Create a block with at least two entries."""
        ...

    @property
    def dimension(self) -> int:
        """Return the number of slack entries."""
        ...

@final
class PositiveSemidefiniteCone:
    """Require the symmetric slack matrix to have only nonnegative eigenvalues."""

    def __new__(cls, order: int) -> PositiveSemidefiniteCone:
        """Supply the positive order of the square matrix."""
        ...

    @property
    def order(self) -> int:
        """Return the number of matrix rows."""
        ...

    @property
    def dimension(self) -> int:
        """Return the number of packed slack entries."""
        ...

    def pack(self, matrix: ArrayLike) -> FloatArray:
        """Store the upper triangle by rows and scale off-diagonal entries by sqrt(2)."""
        ...

    def unpack(self, vector: ArrayLike) -> FloatArray:
        """Recover the symmetric matrix from a packed vector."""
        ...

@final
class ConicProgram:
    """Minimize c @ x with A @ x == b and h - G @ x in a product of cones."""

    def __new__(cls, c: ArrayLike, A: ArrayLike, b: ArrayLike, G: ArrayLike, h: ArrayLike, cones: tuple[NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone, ...] | list[NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone]) -> ConicProgram:
        """Copy the finite coefficients and check the slack partition."""
        ...

    @property
    def c(self) -> FloatArray:
        """Copy the linear objective coefficients."""
        ...

    @property
    def A(self) -> FloatArray:
        """Copy the equality matrix."""
        ...

    @property
    def b(self) -> FloatArray:
        """Copy the equality right-hand sides."""
        ...

    @property
    def G(self) -> FloatArray:
        """Copy the cone coefficient matrix."""
        ...

    @property
    def h(self) -> FloatArray:
        """Copy the cone right-hand sides."""
        ...

    @property
    def cones(self) -> tuple[NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone, ...]:
        """Return the cone blocks in row order."""
        ...

def solve_conic_program(program: ConicProgram, *, options: ConicInteriorPointOptions | None = None, progress: Callable[[ConicInteriorPointIteration], bool] | None = None) -> ConicProgrammingResult:
    """Solve a conic program and return its candidate, history and checked evidence."""
    ...

def branch_and_bound(program: LinearProgram, *, options: BranchAndBoundOptions | None=None, progress: Callable[[BranchAndBoundIteration], bool] | None=None) -> BranchAndBoundResult:
    """Minimize a linear program with integer variables by branch-and-bound."""
    ...

__all__ += ['Interval', 'HessianBounds', 'hessian_eigenvalue_bounds', 'estimate_hessian_bounds', 'NonnegativeCone', 'SecondOrderCone', 'PositiveSemidefiniteCone', 'ConicProgram', 'solve_conic_program', 'branch_and_bound']

def nonlinear_branch_and_bound(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, integer_variables: list[int] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, linear_constraints: LinearConstraintsOptions | None=None, linear_tolerance: float | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: NonlinearBranchAndBoundOptions | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None, progress: Callable[[NonlinearBranchAndBoundIteration], bool] | None=None, vectorized: bool=False) -> NonlinearBranchAndBoundResult:
    """Minimize a nonlinear objective by branching on integer variables."""
    ...

def outer_approximation(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, integer_variables: list[int] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, linear_constraints: LinearConstraintsOptions | None=None, linear_tolerance: float | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: OuterApproximationOptions | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None, progress: Callable[[OuterApproximationIteration], bool] | None=None, vectorized: bool=False) -> OuterApproximationResult:
    """Alternate fixed-integer local solves with mixed-integer linear master problems."""
    ...

def spatial_branch_and_bound(objective: Objective | VectorizedObjective, initial_design: ArrayLike, bounds: PointBounds | DesignBox, *, integer_variables: list[int] | None=None, constraints: Callable[[FloatArray], ConstraintResiduals] | Callable[[FloatArray], Sequence[ConstraintResiduals]] | None=None, linear_constraints: LinearConstraintsOptions | None=None, linear_tolerance: float | None=None, nonfinite_policy: Literal['error', 'reject']='error', inequality_tolerances: ArrayLike | None=None, equality_tolerances: ArrayLike | None=None, options: SpatialBranchAndBoundOptions | None=None, gradient: ScalarDerivativeProvider | None=None, jacobian: ConstraintJacobianProvider | None=None, interval_hessians: Callable[[tuple[Interval, ...]], Sequence[Sequence[Sequence[Interval]]]] | None=None, progress: Callable[[SpatialBranchAndBoundIteration], bool] | None=None, vectorized: bool=False) -> SpatialBranchAndBoundResult:
    """Search a finite box with convex lower estimates and local solves."""
    ...

__all__ += ['nonlinear_branch_and_bound', 'outer_approximation', 'spatial_branch_and_bound']
