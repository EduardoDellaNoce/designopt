# Numerical tools

[All examples](../README.md) · [Run a script](../README.md#run-a-script)

## Sample designs and check regions

| Script | What it shows |
| --- | --- |
| [sampling_methods.py](sampling_methods.py) | Compare sampling methods on three regions. Double Halton and Sobol samples and compare the coverage of a square grid. |
| [bounding_box_samples.py](bounding_box_samples.py) | Strict and relaxed bounding boxes, boundary samples, and shape-definition samples. |
| [convex_hull_membership.py](convex_hull_membership.py) | The facet-normal and the linear-programming tests of convex-hull membership. |
| [ellipse_classification.py](ellipse_classification.py) | Samples classified against a rotated ellipse and ellipsoid, beside the exact area and volume ratios. |
| [performance_score_contour.py](performance_score_contour.py) | How two measures become deficits, good/bad labels, and ranking scores on a grid. |

## Work with functions, signals and figures

| Script | What it shows |
| --- | --- |
| [coefficient_extraction.py](coefficient_extraction.py) | Probe designs that recover the coefficients of affine and quadratic callbacks. |
| [runge_kutta_oscillator.py](runge_kutta_oscillator.py) | Explicit Runge-Kutta methods against the analytic mass-spring oscillator. |
| [signal_filtering.py](signal_filtering.py) | Spencer smoothing, a low-pass filter, and a derivative filter on a noisy signal. |
| [color_gallery.py](color_gallery.py) | Every palette and colormap of DesignOptPy, with the usage rules of the figure style. |

See [solution spaces](../solution_spaces/README.md) for examples that use samples to grow and trim a region.
