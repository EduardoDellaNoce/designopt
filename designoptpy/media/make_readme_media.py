"""Generate the README images of DesignOptPy.

Run from the ``designoptpy`` folder: ``uv run python media/make_readme_media.py``.
The script overwrites the images in ``media/`` and prints the size of each image in
megabytes. Each image shows one recorded run, so a README reader sees what the diagnostics
of a solver look like. The X-Ray window image needs PySide6, which ``designoptpy-xray``
installs.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from designoptpy.core.geometry import Box
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR
from designoptpy.point import (
    Bounds,
    DifferentialEvolutionOptions,
    OptimizationProblem,
    QuasiNewtonOptions,
    solve,
)
from designoptpy.point.plotting import (
    AnimationOptions,
    plot_point_gradient_progress,
    plot_population_progress,
)
from designoptpy.sso import MappingEvaluator, optimize_box

MEDIA = Path(__file__).resolve().parent


def himmelblau(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Himmelblau function, which has four global minima, for each design row."""
    return (x[:, 0] ** 2 + x[:, 1] - 11.0) ** 2 + (x[:, 0] + x[:, 1] ** 2 - 7.0) ** 2


def rosenbrock(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Rosenbrock function, a curved valley with its minimum at [1, 1], for each row."""
    return 100.0 * (x[:, 1] - x[:, 0] ** 2) ** 2 + (1.0 - x[:, 0]) ** 2


def save_gif(animation_controller: object, path: Path) -> None:
    """Save an animation controller as a GIF and close its figure."""
    animation_controller.save(path)  # type: ignore[attr-defined]
    plt.close("all")


def differential_evolution_gif() -> None:
    """Animate the mutation, recombination, and selection stages of differential evolution."""
    problem = OptimizationProblem(
        objective=himmelblau,
        initial_design=np.array([[0.0, 0.0]]),
        bounds=Bounds([-5.0, -5.0], [5.0, 5.0]),
    )
    options = DifferentialEvolutionOptions(rng=3, population_size=16, max_iterations=12)
    result = solve(problem, "differential-evolution", options=options)
    controller = plot_population_progress(
        result,
        stage="differential_evolution",
        animate=True,
        # At the default resolution the 6.4 by 12.9 inch frames make a GIF over 2 MB; 94 DPI is
        # the smallest that keeps the shorter side at 600 pixels.
        animation_options=AnimationOptions(frames_per_second=1.5, dpi=94),
    )
    save_gif(controller, MEDIA / "differential_evolution.gif")


def quasi_newton_gif() -> None:
    """Animate the gradients, search directions, and accepted steps of a quasi-Newton search."""
    problem = OptimizationProblem(
        objective=rosenbrock,
        initial_design=np.array([[-1.5, 2.0]]),
        bounds=Bounds([-2.0, -1.0], [2.0, 3.0]),
    )
    result = solve(problem, "quasi-newton", options=QuasiNewtonOptions())
    controller = plot_point_gradient_progress(
        result,
        optimization_method="Quasi-Newton (BFGS)",
        layout="horizontal",
        animate=True,
        # Keep the landscape GIF below the README media limit of 2 MB.
        animation_options=AnimationOptions(frames_per_second=3.0, dpi=144),
    )
    save_gif(controller, MEDIA / "quasi_newton.gif")


def point_versus_box_png() -> None:
    """Compare a point optimum without margin with a box-shaped solution space of the same problem.

    Two performance requirements define the good designs: ``x1 * x2 >= 0.5`` and
    ``x1**2 + x2**2 <= 3``. Minimizing ``x1 + x2`` puts the point optimum on a requirement
    boundary, so any deviation can make it bad. The solution box keeps a range for each variable.
    """

    def responses(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the two requirement responses, both with upper limits, for each design row."""
        return np.column_stack((0.5 - x[:, 0] * x[:, 1], x[:, 0] ** 2 + x[:, 1] ** 2))

    evaluator = MappingEvaluator(responses, performance_upper=np.array([0.0, 3.0]))
    design_space = Box(np.zeros(2), np.full(2, 2.0))
    box = optimize_box(evaluator, np.array([1.0, 1.0]), design_space, rng=np.random.default_rng(5))
    solution = box.candidate_box

    rng = np.random.default_rng(1)
    samples = rng.uniform(0.0, 2.0, size=(3000, 2))
    good = np.all(responses(samples) <= [0.0, 3.0], axis=1)
    optimum = np.sqrt(0.5)

    figure, axes = plt.subplots(figsize=(5.0, 5.0), dpi=110, layout="constrained")
    axes.scatter(*samples[good].T, s=5, color=GOOD_COLOR, label="good design")
    axes.scatter(*samples[~good].T, s=5, color=BAD_COLOR, label="bad design")
    lower, upper = solution.lower, solution.upper
    axes.add_patch(
        Rectangle(lower, *(upper - lower), fill=False, linewidth=2.2, label="solution space (box)")
    )
    axes.plot(
        optimum, optimum, "*", markersize=16, color="black", label="point optimum of $x_1 + x_2$"
    )
    axes.set(xlim=(0, 2), ylim=(0, 2), xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    axes.set_title("A point optimum without margin,\nor a range for every variable")
    axes.legend(loc="upper right", framealpha=0.95, fontsize=8)
    figure.savefig(MEDIA / "point_versus_solution_space.png")
    plt.close(figure)


def xray_window_png() -> None:
    """Capture the Box X-Ray window after a box optimization, without showing it on the screen.

    Three requirements limit three design variables. Qt draws the window on its ``offscreen``
    platform, which needs no display. On Windows, that platform finds fonts only through
    ``QT_QPA_FONTDIR``, so the function points it at the system font folder.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    if windows_fonts.is_dir():
        os.environ.setdefault("QT_QPA_FONTDIR", str(windows_fonts))
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
    from designoptpy.xray import create_xray_gui

    def measures(samples: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a squared radius, a sum, and a difference for each design row."""
        x, y, z = samples.T
        return np.column_stack((x**2 + y**2, x + z, y - z))

    domain = XRayDomain(
        measures,
        (
            DesignVariable("x", -1.0, 1.0, -0.6, 0.6),
            DesignVariable("y", -1.0, 1.0, -0.6, 0.6),
            DesignVariable("z", -1.0, 1.0, -0.6, 0.6),
        ),
        (
            # Equal violation texts share one legend entry, so each requirement names its own.
            QuantityOfInterest(
                "squared_radius", upper=0.5, violation_text="squared radius above 0.5"
            ),
            QuantityOfInterest("sum", upper=0.8, violation_text="sum x + z above 0.8"),
            QuantityOfInterest(
                "difference", lower=-0.8, violation_text="difference y - z below -0.8"
            ),
        ),
        number_samples_per_plot=400,
    )
    application = QApplication.instance() or QApplication([])
    application.setFont(QFont("Arial", 9))
    controller = create_xray_gui(domain, show=False, rng=4, initial_evaluation=False)
    try:
        controller.optimize()
        window = controller.window
        # A golden landscape window (1500 x 927 pixels).
        window.resize(1500, 927)
        window.show()
        application.processEvents()
        if not window.grab().save(str(MEDIA / "xray_window.png")):
            raise OSError("Qt could not write xray_window.png")
    finally:
        controller.close()


if __name__ == "__main__":
    differential_evolution_gif()
    quasi_newton_gif()
    point_versus_box_png()
    xray_window_png()
    for image in sorted([*MEDIA.glob("*.gif"), *MEDIA.glob("*.png")]):
        print(f"{image.name}: {image.stat().st_size / 1e6:.2f} MB")
