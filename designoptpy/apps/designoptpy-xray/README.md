# designoptpy-xray

Box X-Ray is an interactive window for a solution box: a range for each design variable in which designs should be good.
Each plot shows two design variables. It samples them over the design space and all other variables inside the box,
so you see which requirement fails where. Drag a box edge, change a limit, and update the plot to see the effect.
Optimize the box, inspect single samples, and save the figures and the numeric evidence.

![The Box X-Ray window: configuration tabs on the left, three projections with the solution box on the right](https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/media/xray_window.png)

Green dots are valid designs. Each violated requirement has its own marker shape.
A bad sample shows its worst violated requirement.
The solid box is the box that the shown samples describe. The dashed box is the box that you edit.

## Install

```shell
python -m pip install designoptpy-xray
```

The `designoptpy` distribution also installs it. The window uses Qt through `PySide6-Essentials`,
which is available under the GNU Lesser General Public License (LGPL) version 3.
On a minimal Linux system, Qt also needs the system library `libEGL`.
On Linux without a display, the application uses Qt's `offscreen` platform, which draws into memory.

## Open a workbook

Installation provides the `designoptpy-xray` console command (also `python -m designoptpy.xray`).
It reads a Box X-Ray workbook (`.xlsx` or `.ods`) with the variables, requirements, and plots, and opens the window.

```shell
designoptpy-xray study.xlsx --evaluator my_models:crash_response --seed 1
```

- `--evaluator MODULE:ATTRIBUTE` imports the model from the running environment.
  The model is a function that returns one row of raw measures per design row,
  or an object with a `response` or `evaluate` method.
  A function receives the workbook's constant parameters as a second argument, when the workbook has any.
- Omit `--evaluator` when the workbook has a `Stored Samples` sheet. The window then shows the stored rows and runs no model.
- `--seed` makes the sampling reproducible. Without it, each start draws new samples.

`help(designoptpy.sso.xray.parse_xray_workbook)` describes the workbook sheets and the input limits.

**Security:** `--evaluator` imports and runs Python code with your permissions.
Use only trusted evaluator modules. The workbook itself is read as data and runs no code.

## Open a window from Python

This model returns the squared distance from the origin. The upper limit 0.5 accepts the designs inside a disk.

```python
import numpy as np
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designoptpy.xray import create_xray_gui


def measures(samples):  # one design per row, one raw measure per column
    return np.sum(samples**2, axis=1)[:, None]


domain = XRayDomain(
    measures,
    (
        DesignVariable("x", -1.0, 1.0, -0.5, 0.5),  # design space, then solution box
        DesignVariable("y", -1.0, 1.0, -0.5, 0.5),
    ),
    (QuantityOfInterest("squared_radius", upper=0.5),),
    number_samples_per_plot=100,
)
controller = create_xray_gui(domain, rng=4)  # in a script, waits until you close the window
```

To show stored measurements instead of a model, pass an `XRaySampleData` record as `XRayDomain(sample_data=...)`.

In the window, the buttons name their keys, such as **Update Plot (U)** and **Optimize (O)**.
Each control explains itself in its tooltip, and the line above the plots says what a click does.
Edits do not run the model. A colored notice states when the plot no longer shows the current inputs.

## Use it in a script

`create_xray_gui(domain, show=False)` builds a hidden window and computes the first plots before it returns.

```python
controller = create_xray_gui(domain, show=False, rng=4)
try:
    if controller.last_error is not None or not controller.ready:
        raise RuntimeError(f"projections are not usable: {controller.last_error}")
    controller.optimize()
    folder = controller.save()  # figures, results.csv, and data.npz
finally:
    controller.close()
```

`controller.save()` writes only current evidence, so its images and numeric files describe the same samples.
For numeric exports without a window, use `designoptpy.sso.xray.XRaySession` directly.

Samples are evidence, not proof. A box in which all shown samples are good can still contain bad designs between them.

## Learn more

- [designoptpy-sso](../../packages/designoptpy-sso/README.md) holds the X-Ray engine: domains, sessions, workbooks, and exports.
- [`xray_session.py`](../../examples/application_examples/xray_session.py) opens the five-variable car-crash workbook,
  and [`xray_stored_data.py`](../../examples/application_examples/xray_stored_data.py) shows stored rows.
  They are in the repository, not in this distribution.
- `help(designoptpy.xray.XRayController)` documents background jobs, cancellation, random numbers, and the saved files.
