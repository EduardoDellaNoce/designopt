# Multidisciplinary design optimization

[Run an example](../README.md#run-a-script) · [Point optimization](../tutorials/tutorial_06_point_optimization.py)

## Connections and one system optimizer

| Lesson | Question |
| --- | --- |
| [Ordered inputs and outputs](connections.py) | Which column does each discipline see? |
| [Coupled analysis](coupling.py) | Why does solving each discipline once leave a mismatch? |
| [Multidisciplinary feasible (MDF)](mdf.py) | How much work can one objective value require? |
| [Individual discipline feasible (IDF)](idf.py) | How can a trial cost less than the exact minimum? |
| [Compare MDF and IDF](compare.py) | Which method evaluates more rows on the [same model](_feedback.py)? |
| [Sellar benchmark](sellar.py) | How much work does nonlinear feedback require? |
| [Simultaneous analysis and design (SAND)](sand.py) | Can a trial meet a requirement while violating the governing equations? |
| [All-at-once (AAO)](aao.py) | Can the equations hold while the disciplines disagree? |
| [Sensitivity analysis](sensitivities.py) | How does a stricter requirement change the optimum? |

## Compare methods and inspect decisions

| Lesson | Question |
| --- | --- |
| [Feedback methods](feedback_methods.py) | Which iteration can solve an unstable feedback loop? |
| [Partial derivatives](partials.py) | How does an input change the cost through a feedback loop? |
| [Controlled benchmarks](benchmarks.py) | When do conditioning, scale and starting responses change the answer? |
| [Architecture study](sellar_study.py) | Which assignments let the methods use the same Sellar equations? |
| [Architecture diagrams](architecture_diagrams.py) | Who supplies each response, and which equations enforce agreement? |
| [Solver study](solver_study.py) | What work do derivatives, warm starts, retries and parallel evaluations change? |
| [Cooled conductor](mixed_units.py) | How do units and design ownership affect an electrothermal model? |
| [Replay saved records](replay.py) | How does the execution order differ from the model connections? |

## Coordination between optimizers

| Lesson | Question |
| --- | --- |
| [Multidisciplinary design optimization of independent subspaces (MDOIS)](mdois.py) | Why can successful local solves violate a system requirement? |
| [Analytical target cascading (ATC)](atc.py) | How does a consumer tell a producer what it needs? |
| [Three-level target cascading](hierarchy.py) | Which targets stay inside the drive group? |
| [Subproblem solvers](subproblem_solvers.py) | How does changing one optimizer affect total work? |
| [Custom driver](subproblem_drivers.py) | How can a discipline solve its own Point problem? |
| [Collaborative optimization (CO1)](co1.py) | Which local copies disagree with the proposed design? |
| [Collaborative optimization with squared distances (CO2)](co2.py) | How much disagreement can a small squared distance hide? |
| [Quasiseparable decomposition (QSD)](qsd.py) | Can a sufficient total budget still leave a negative margin? |
| [Exact penalty decomposition (EPD)](epd.py) | Why can the copies differ after the first sweep? |
| [Inexact penalty decomposition (IPD)](ipd.py) | Can a finite quadratic penalty enforce exact agreement? |

## Approximations and local sensitivities

| Lesson | Question |
| --- | --- |
| [Concurrent subspace optimization (CSSO)](csso.py) | Where does a fitted discipline lose accuracy? |
| [Surrogate refinement](refinement.py) | How can a prediction error change the next sample region? |
| [Bilevel integrated system synthesis (BLISS)](bliss.py) | Can local optima reverse the preferred shared step? |
| [Bilevel integrated system synthesis 2000 (BLISS-2000)](bliss2000.py) | What does a fitted discipline optimum mean? |
| [Enhanced collaborative optimization (ECO)](eco.py) | How does one local feasibility solve affect another? |
| [Asymmetric subspace optimization (ASO)](aso.py) | Why does the local optimum move with the outer design? |
