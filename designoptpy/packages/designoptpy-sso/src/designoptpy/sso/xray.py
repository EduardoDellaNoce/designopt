# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Box X-Ray engine: configure, compute, and export two-variable views of a design box.

Box X-Ray shows a solution box, a range for each design variable in which every design should
be valid: good and physically feasible. Each view is a projection onto two design variables:
it samples designs with these two variables across the design space and the other variables
inside the box, and it marks which designs violate which requirement. The engine needs no
display; the ``designoptpy-xray`` application draws its window on top of it.

An :class:`XRaySession` holds one :class:`XRayDomain` and its accepted results. It evaluates
the projections and optimizes the box from a model, or it filters and trims stored observations
(:class:`XRaySampleData`) without a model. :func:`parse_xray_workbook` reads a domain and its
session from an X-Ray workbook.

Projections. A model projection of the pair ``(i, j)`` samples ``i`` and ``j`` over the design
space and the other variables inside the solution box, as
:func:`designoptpy.sso.plotting.evaluate_selective_projection` does. Each row gets a performance
label, a physical feasibility label, a model-rejection flag, and the one-based index of the
violated requirement that colors it. A positive-infinity deficit is a model rejection in every
column, and every physical deficit decides physical feasibility.

Raw measures and deficits. A raw measure is an original model output. A deficit expresses the
violation of a limit by a raw measure (see :mod:`designoptpy.sso.evaluation`). An evaluator with
an ``evaluate`` method returns deficits itself. For a function or a ``response`` method, the
domain converts the raw measures with the declared quantity limits and physical limits. The
conversion of a row uses no other row, so a row gets the same deficit in any batch.

Activation. Activation selects the quantities that take part in the performance label. It is a
labeling decision, not a model result. A projection therefore keeps the deficits of every
quantity, and the activation decides only the labels, the scores, and the violation indices.
The box optimizer sees only deficits, so its evaluator disables an inactive quantity inside the
deficits instead.

Freshness. A result is current when the declared inputs that produced it equal the current
inputs. The domain declares its computation inputs in :meth:`XRayDomain.configuration_snapshot`.
Display settings and the work options (``reuse_unchanged_projections``, ``batch_across_pairs``,
and ``maximum_evaluation_batch_size``) are not inputs, so a change of them keeps every result
current. A session compares input values, not edit counts, so inputs that return to their
earlier values make a result current again. A collaborator, such as an evaluator, can declare
its own inputs with ``configuration_snapshot``. Undeclared state inside a callable stays
unverifiable. The domain identity distinguishes separately constructed domains; a snapshot keeps
it. The domain revision counts the accepted assignments to computation inputs. A background
computation records both, so that a session can reject a result whose domain changed while it
ran.

Computation and acceptance. ``XRaySession.compute_projections`` and
``XRaySession.compute_optimization`` work on a snapshot of the domain and return a complete
result record. ``XRaySession.commit_result`` accepts that record only when it is current.
``evaluate_projections`` and ``optimize`` do both steps. A background worker uses the two steps
separately, so it never changes the live session, and a rejected result never leaves a partial
update.

Admission. A model projection request is admitted only when its total sample count, pairs times
samples per pair, stays within a fixed cap (:meth:`XRayWorkPlan.validate`).
:meth:`XRayDomain.plan_workload` applies this rule before any array is allocated. The rule
belongs to the projection request, not to the domain configuration: a domain accepts any size,
so that the sample count and the pairs can change in any order. Stored observations need no
sampling and bypass the cap.

Sample reuse. Reuse rests on two facts. First, the projections of ``(a, b)`` and ``(b, a)``
sample the same distribution, so the transposed samples of one are a valid projection of the
other. Second, a solution-box edit of variable ``k`` leaves the sampling box of each pair that
shows ``k`` unchanged. A retained draw of such a pair is then a valid draw of the current
inputs, but only when the model responses do not depend on the bounds. A copied pair draws
nothing from the generator, so the later pairs take other values of the stream than in a full
run.

Relabeling. A relabel labels the retained samples again without a model call. A model response
is a function of the design and the declared model inputs. The quantity limits and the
activation enter only the conversion from raw measures to deficits and the labels. A relabel
therefore gives the labels of a new evaluation of the same rows.

Stored-data mode. A stored-data session converts the measured quantities of its observations
once, with the deficit conversion of model responses, and labels every observation once. Each
panel selects the observations inside the bounds of a sampled projection and keeps only their
row indices. No model or sampler runs. The box search starts at the extent of the valid rows and
only shrinks it; it never grows the box. A valid row is good for the active quantities and
physically feasible under the current limits, independently of a requirement space, and it has
no rejected response. A trimmed box states only what the stored rows show: a gap between the
rows inside the box remains untested, even when every retained row is valid.

The box optimizer grows and trims a box from sampled requirement evidence. Its box is neither a
best design nor a proof that every design in the box meets the requirements.
"""

from ._xray_data import XRaySampleData
from ._xray_domain import XRayDomain
from ._xray_runtime import (
    XRayOptimizationResult,
    XRayProjectionResult,
    XRayRelabelRecord,
    XRayReuseSource,
    XRaySession,
)
from ._xray_stored import XRayStoredBoxResult
from ._xray_types import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    SourceWorkbook,
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayResourceLimits,
    XRayWorkPlan,
)
from ._xray_workbook import parse_xray_workbook

__all__ = [
    "DesignParameter",
    "DesignVariable",
    "QuantityOfInterest",
    "SourceWorkbook",
    "XRayDomain",
    "XRayEvaluationCancelledError",
    "XRayOptimizationResult",
    "XRayOptimizationWorkPlan",
    "XRayProjectionResult",
    "XRayRelabelRecord",
    "XRayResourceLimits",
    "XRayReuseSource",
    "XRaySampleData",
    "XRaySession",
    "XRayStoredBoxResult",
    "XRayWorkPlan",
    "parse_xray_workbook",
]
