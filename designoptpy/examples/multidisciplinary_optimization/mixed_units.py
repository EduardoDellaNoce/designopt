# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Does changing units alter the optimum of a cooled conductor?

At fixed current a thicker wire dissipates less power. More airflow
removes heat faster. Both cost money. Let a be area divided by 2 mm²
and q be airflow divided by 10 L/s. Both ratios lie in [0.75, 2].

The wire model assumes a linear temperature rise from zero to twice
the mean rise T in kelvin. Its resistance increases by 0.4% per kelvin.
Midpoint integration gives the exact power P = 100 (1 + 0.004 T) / a
in watts for this linear profile. The cooler has thermal conductance
2.4 q in watts per kelvin, so T = P / (2.4 q). Eliminate P to find
T = 100 / (2.4 a q - 0.4). The denominator stays positive.

The requirement T <= 50 reduces to a q >= 1. The arithmetic mean of
a, a and q² bounds their geometric mean. Thus the cost 2 a + q² is at
least 3 (a q)^(2/3) >= 3. Equality requires a = q = 1.

Run with --si to use International System (SI) units for both designs.
Design scales keep the optimizer coordinates comparable. The models
and reported designs use the selected physical units. Repeat with
--si --unscaled. A fixed difference step can then probe very different
fractions of a design. Which searches still verify the exact solution?

Use --vector to return both mean and peak temperature rise. The wire
reads the mean. The requirement limits the peak to 100 K. Since the
peak is 2 T, the same optimum applies. The four monolithic formulations
now use analytical derivatives. Their row counts include Jacobians.

Concurrent subspace optimization (CSSO) runs twice. With shared designs
each local solver varies area and flow. With local designs the wire
solver varies only area and the cooler solver varies only flow. Both
system solvers vary both designs. Compare the rows needed for the
first feasible design and the best feasible cost.

Use --strips to change the cost of wire integration. The cooler needs
no integration. Equal row counts need not mean equal work.
Use --no-show for no windows or --no-save for no files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING or __package__:
    from . import _feedback, _study
else:
    import _feedback
    import _study


def _reference(si: bool) -> tuple[float, float]:
    """Return area and flow at the exact minimum in the selected units."""
    return (2e-6, 0.01) if si else (2.0, 10.0)


def problem(
    *, si: bool = False, scaled: bool = True, strips: int = 128, vector: bool = False
) -> tuple[mdo.Problem, dict[mdo.Output, float | tuple[float, float]]]:
    """Build the coupled wire and cooler model.

    Parameters
    ----------
    si : bool
        Use m² and m³/s. Otherwise use mm² and L/s.
    scaled : bool
        Scale each design by its reference value. False uses unit design scales.
    strips : int
        Positive number of equal wire segments for midpoint integration.
    vector : bool
        Return mean and peak rise and supply local Jacobians.

    Returns
    -------
    tuple
        Problem and initial power and temperature rise.

    Raises
    ------
    TypeError, ValueError
        The segment count is invalid.
    """
    area_ref, flow_ref = _reference(si)
    area = mdo.Design(
        "area", 1.3 * area_ref, (0.75 * area_ref, 2 * area_ref), scale=area_ref if scaled else 1.0
    )
    flow = mdo.Design(
        "flow", 1.2 * flow_ref, (0.75 * flow_ref, 2 * flow_ref), scale=flow_ref if scaled else 1.0
    )
    power = mdo.Output("power", scale=100.0)
    rise = (
        mdo.Output("rise", width=2, scale=[50.0, 100.0])
        if vector
        else mdo.Output("rise", scale=50.0)
    )
    mean = rise[0] if vector else rise
    constrained, limit = (rise[1], 100.0) if vector else (rise, 50.0)
    strips = validate_integer(strips, "strips", minimum=1)
    midpoints = (np.arange(strips) + 0.5) / strips

    def wire(inputs: FloatArray) -> FloatArray:
        a = inputs[:, 0] / area_ref
        local_rise = 2 * inputs[:, 1:2] * midpoints
        return 100 * (1 + 0.004 * local_rise).mean(axis=1) / a

    def cooler(inputs: FloatArray) -> FloatArray:
        q = inputs[:, 0] / flow_ref
        temperature = inputs[:, 1] / (2.4 * q)
        return np.column_stack((temperature, 2 * temperature)) if vector else temperature

    def cost(inputs: FloatArray) -> FloatArray:
        a, q = inputs[:, 0] / area_ref, inputs[:, 1] / flow_ref
        return 2 * a + q**2

    def wire_jacobian(inputs: FloatArray) -> FloatArray:
        area_value = inputs[0, 0]
        return np.array([[-wire(inputs)[0] / area_value, 0.4 * area_ref / area_value]])

    def cooler_jacobian(inputs: FloatArray) -> FloatArray:
        flow_value, watts = inputs[0]
        resistance = flow_ref / (2.4 * flow_value)
        slopes = np.array([-watts * resistance / flow_value, resistance])
        return np.vstack((slopes, 2 * slopes))

    def cost_jacobian(inputs: FloatArray) -> FloatArray:
        return np.array([[2 / area_ref, 2 * inputs[0, 1] / flow_ref**2]])

    model = mdo.Problem(
        designs=(area, flow),
        disciplines=(
            mdo.Discipline(
                "wire",
                wire,
                (area, mean),
                (power,),
                algebraic=True,
                jacobian=wire_jacobian if vector else None,
            ),
            mdo.Discipline(
                "cooler",
                cooler,
                (flow, power),
                (rise,),
                algebraic=True,
                jacobian=cooler_jacobian if vector else None,
            ),
        ),
        objectives=(mdo.Term(cost, (area, flow), jacobian=cost_jacobian if vector else None),),
        inequalities=(
            mdo.Term(
                lambda u: u / limit - 1,
                (constrained,),
                jacobian=(lambda u: np.ones_like(u) / limit) if vector else None,
            ),
        ),
    )
    return model, {power: 100.0, rise: (30.0, 60.0) if vector else 30.0}


def run(
    *,
    si: bool = False,
    scaled: bool = True,
    strips: int = 128,
    vector: bool = False,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> mdo.Study[mdo.MdoResult | mdo.CoordinationResult]:
    """Compare four monolithic formulations with concurrent subspace optimization.

    Parameters
    ----------
    si, scaled : bool
        Use SI units and enable reference design scales, respectively.
    strips : int
        Positive number of wire segments.
    vector : bool
        Limit peak rise and use analytical derivatives in the monolithic cases.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the study plots and retain them after return, respectively.

    Returns
    -------
    Study
        All six runs, including numerical stops.
    """
    model, start = problem(si=si, scaled=scaled, strips=strips, vector=vector)
    area, flow = model.designs
    wire, cooler = model.disciplines
    local = mdo.Decomposition(local_designs={wire: (area,), cooler: (flow,)})
    csso = mdo.CSSO(limit_search=True)
    methods = (
        mdo.MDF(gradient="direct" if vector else None),
        mdo.IDF(gradient="analytical" if vector else None),
        mdo.SAND(gradient="analytical" if vector else None),
        mdo.AAO(gradient="analytical" if vector else None),
        mdo.Case("CSSO shared", csso),
        mdo.Case("CSSO local", csso, decomposition=local),
    )
    with _feedback.run_folder("mixed_units", results_folder) as folder:
        reference = np.array(_reference(si))
        print(
            "Area and flow units", "m² and m³/s" if si else "mm² and L/s", "Wire segments", strips
        )
        print("Exact design", reference, "Power 120 W, rise 50 K, cost 3")
        if vector:
            print("Peak rise limit 100 K. Monolithic solves use analytical derivatives.")
        print("Design scales", model.design_scales)
        study = mdo.compare(model, methods, initial_couplings=start)
        _study.report(study)
        for label, result in zip(study.labels, study.runs, strict=True):
            if result.design is not None:
                print(
                    label, "Design", result.design, "Relative error", result.design / reference - 1
                )
            if vector and result.final is not None:
                temperatures = (
                    result.final.values[0, -2:]
                    if isinstance(result, mdo.MdoResult)
                    else result.final.responses[-2:]
                )
                print(label, "Mean and peak rise in K", temperatures)
            print(label, "Wire segments evaluated", strips * result.rows.get("wire", 0))
        if folder is not None:
            study.write(folder)
    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_session, plot_study

        title = "Cooled wire in SI units" if si else "Cooled wire in mm² and L/s"
        if not scaled:
            title += " (unscaled)"
        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("work", plot_study(study, case_name=title))
            record("solution", plot_study(study, metric="solution", case_name=title))
    return study


if __name__ == "__main__":
    parser = _feedback.parser(__doc__, replay=False)
    parser.add_argument("--si", action="store_true", help="use m² and m³/s")
    parser.add_argument("--unscaled", action="store_true", help="use unit design scales")
    parser.add_argument("--strips", type=int, default=128, help="number of wire segments")
    parser.add_argument("--vector", action="store_true", help="return mean and peak rise")
    args = parser.parse_args()
    run(
        si=args.si,
        scaled=not args.unscaled,
        strips=args.strips,
        vector=args.vector,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
    )
