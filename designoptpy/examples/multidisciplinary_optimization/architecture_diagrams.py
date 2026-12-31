# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Who controls a coupling when the Sellar equations stay the same?

Read each extended design structure matrix (XDSM) from a diagonal block.
Follow a row to a quantity. Follow its column to the receiving block.
Find y1 in each matrix. Is it a computed response, an optimizer variable,
or both? Which block makes the two disciplines agree?

The default set shows the four monolithic formulations and collaborative
optimization. Use --all to include every compatible Sellar assignment.
A diagram describes the intended process. It cannot establish convergence.
The independent subspace method cannot own the shared design in this model.
See sellar_study.py to compare actual runs and mdois.py for independent subspaces.

Use --no-show for no windows or --no-save for no files. The optional
--tikz and --pdf switches require the xdsm extra. PDF export also needs
pdflatex and the LaTeX packages used by pyXDSM.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback, sellar, sellar_study
else:
    import _feedback
    import sellar
    import sellar_study


def run(
    *,
    all_methods: bool = False,
    tikz: bool = False,
    pdf: bool = False,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, mdo.XDSM]:
    """Build architecture diagrams without evaluating a discipline.

    Parameters
    ----------
    all_methods : bool
        Include all compatible methods from the Sellar study.
    tikz, pdf : bool
        Also export editable diagrams or compiled figures.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show figures and keep them after return, respectively.

    Returns
    -------
    dict of str to XDSM
        One diagram per selected case.

    Raises
    ------
    ValueError
        A publication export was requested with file output disabled.
    """
    if results_folder is None and (tikz or pdf):
        raise ValueError("Enable file output to export TikZ or PDF diagrams.")
    model, _ = sellar.problem()
    diagrams = {}
    with _feedback.run_folder("architecture_diagrams", results_folder) as folder:
        for entry in sellar_study.cases(model):
            case = entry if isinstance(entry, mdo.Case) else mdo.Case(type(entry).__name__, entry)
            if not all_methods and case.label not in ("MDF", "IDF", "SAND", "AAO", "CO2"):
                continue
            check = mdo.check_compatibility(
                model, case.architecture, decomposition=case.decomposition
            )
            print(check.summary)
            if not check.compatible:
                continue
            diagram = mdo.xdsm(model, case.architecture, decomposition=case.decomposition)
            diagrams[case.label] = diagram
            if folder is not None:
                if tikz:
                    diagram.write_tikz(folder / f"{case.label}.tikz")
                if pdf:
                    diagram.write_pdf(folder / f"{case.label}.pdf")
    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_session

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            for label, diagram in diagrams.items():
                record(label, diagram.plot())
    return diagrams


if __name__ == "__main__":
    cli = _feedback.parser(__doc__, replay=False)
    cli.add_argument("--all", action="store_true", help="include all compatible methods")
    cli.add_argument("--tikz", action="store_true", help="export editable TikZ files")
    cli.add_argument("--pdf", action="store_true", help="compile publication figures")
    args = cli.parse_args()
    run(
        all_methods=args.all,
        tikz=args.tikz,
        pdf=args.pdf,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
    )
