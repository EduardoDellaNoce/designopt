# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multidisciplinary design optimization (MDO) with shared numerical models.

A discipline computes outputs from an ordered selection of design and response
columns. When disciplines use one another's outputs, a coupled analysis seeks
values that satisfy every model at once. An architecture determines who enforces
this agreement. See :mod:`designoptpy.mdo.formulation` for monolithic formulations
and :mod:`designoptpy.mdo.coordination` for distributed decisions.
"""

from .analysis import AnalysisOptions, AnalysisResult, HistoryOptions, Sweep, analyze
from .archive import (
    CoordinationRecord,
    RunRecord,
    TrialRecord,
    read_results,
    record_run,
    write_results,
)
from .aso import ASO
from .atc import ATC
from .attempts import AnalysisAttempt
from .bliss import BLISS
from .bliss2000 import BLISS2000
from .co import CO1, CO2
from .compatibility import Compatibility, check_compatibility
from .coordination import (
    CoordinationOptions,
    CoordinationResult,
    CoordinationStep,
    Decision,
    SubproblemDriver,
    SubproblemSolver,
)
from .csso import CSSO
from .decomposition import Decomposition
from .diagnostics import (
    ArchitectureDecision,
    ASODecision,
    ATCDecision,
    BLISS2000Decision,
    BLISSDecision,
    CODecision,
    CoordinationWork,
    CSSODecision,
    ECODecision,
    MDOISDecision,
    PenaltyDecision,
    QSDDecision,
    coordination_work,
    decision,
    decision_at,
)
from .dispatch import Distributed, Monolithic, solve
from .eco import ECO
from .fitting import (
    Fitter,
    Predictor,
    Sampler,
    SurrogateOptions,
    fit_linear,
    fit_quadratic,
    sample_stencil,
    surrogate_fitter,
)
from .formulation import (
    AAO,
    IDF,
    MDF,
    SAND,
    Formulation,
    MdoResult,
    Observation,
    formulate,
    mdf_gradient,
)
from .incumbent import FeasibleDesign
from .mdois import MDOIS
from .penalty import EPD, IPD
from .problem import Column, Design, Discipline, Group, Output, Problem, State, Term
from .qsd import QSD
from .sensitivities import (
    OptimalSensitivity,
    TotalDerivatives,
    optimal_sensitivity,
    total_derivatives,
)
from .states import LocalSolveError, LocalSolveOptions
from .study import Case, CaseDefinition, Study, compare, read_study
from .xdsm import XDSM, XDSMLink, XDSMNode, xdsm

__all__ = [
    "AAO",
    "ASO",
    "ATC",
    "BLISS",
    "BLISS2000",
    "CO1",
    "CO2",
    "CSSO",
    "ECO",
    "EPD",
    "IDF",
    "IPD",
    "MDF",
    "MDOIS",
    "QSD",
    "SAND",
    "XDSM",
    "ASODecision",
    "ATCDecision",
    "AnalysisAttempt",
    "AnalysisOptions",
    "AnalysisResult",
    "ArchitectureDecision",
    "BLISS2000Decision",
    "BLISSDecision",
    "CODecision",
    "CSSODecision",
    "Case",
    "CaseDefinition",
    "Column",
    "Compatibility",
    "CoordinationOptions",
    "CoordinationRecord",
    "CoordinationResult",
    "CoordinationStep",
    "CoordinationWork",
    "Decision",
    "Decomposition",
    "Design",
    "Discipline",
    "Distributed",
    "ECODecision",
    "FeasibleDesign",
    "Fitter",
    "Formulation",
    "Group",
    "HistoryOptions",
    "LocalSolveError",
    "LocalSolveOptions",
    "MDOISDecision",
    "MdoResult",
    "Monolithic",
    "Observation",
    "OptimalSensitivity",
    "Output",
    "PenaltyDecision",
    "Predictor",
    "Problem",
    "QSDDecision",
    "RunRecord",
    "Sampler",
    "State",
    "Study",
    "SubproblemDriver",
    "SubproblemSolver",
    "SurrogateOptions",
    "Sweep",
    "Term",
    "TotalDerivatives",
    "TrialRecord",
    "XDSMLink",
    "XDSMNode",
    "analyze",
    "check_compatibility",
    "compare",
    "coordination_work",
    "decision",
    "decision_at",
    "fit_linear",
    "fit_quadratic",
    "formulate",
    "mdf_gradient",
    "optimal_sensitivity",
    "read_results",
    "read_study",
    "record_run",
    "sample_stencil",
    "solve",
    "surrogate_fitter",
    "total_derivatives",
    "write_results",
    "xdsm",
]
