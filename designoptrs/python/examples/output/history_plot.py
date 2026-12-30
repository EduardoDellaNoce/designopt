# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can we inspect progress after the solver returns?

Keep the objective value from each recorded step. A Scalable Vector
Graphics (SVG) plot preserves the curve as text. Inspect the plotted
and skipped counts before interpreting the curve. Use the solver status
to decide why the run stopped.

Try changing the start. In a notebook, use display(SVG(run().svg))
after importing SVG and display from IPython.display.
"""

import numpy as np

from designoptrs import DesignBox, SvgPlot, history_svg, limited_memory_bfgs
from designoptrs.contracts import FloatArray


def run() -> SvgPlot:
    """Return an in-memory objective plot without opening a window or writing a file."""

    def cost(point: FloatArray) -> float:
        x, y = point
        return float(x**2 + 20 * y**2)

    result = limited_memory_bfgs(
        cost,
        [1.0, -0.5],
        DesignBox([-2, -2], [2, 2]),
        options={"retain_history": True},
    )
    values = [step["objective_value"] for step in result["history"]]
    if not values:
        raise RuntimeError("The run has no recorded steps to plot.")
    plot = history_svg(values, figure={"title": "Objective by iteration"})
    np.testing.assert_equal(plot.plotted + plot.skipped, len(values))
    print(result["status"], "recorded cost from", values[0], "to", values[-1])
    print("Plotted", plot.plotted, "skipped", plot.skipped, "SVG characters", len(plot.svg))
    return plot


if __name__ == "__main__":
    run()
