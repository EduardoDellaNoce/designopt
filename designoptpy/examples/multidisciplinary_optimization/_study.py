# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read the outcome of an architecture comparison before comparing work."""

from designoptpy import mdo


def report(study: mdo.Study[mdo.MdoResult | mdo.CoordinationResult]) -> None:
    """Print solver stops, verified progress and discipline work for a live study."""
    for name, objection in study.skipped:
        print("Skipped", name, objection.summary)
    first_stop = True
    for label, result in zip(study.labels, study.runs, strict=True):
        print(label, result.status, "Feasible", result.feasible, "Cost", result.objective_value)
        if not result.success and first_stop:
            print("  First unsuccessful run in study order", label, result.status)
            first_stop = False
        first, best = result.first_feasible, result.best_feasible
        if first is None or best is None:
            print("  No feasible design verified")
        else:
            print(
                "  First feasible cost",
                first.objective_value,
                "after",
                first.discipline_rows,
                "rows",
            )
            print(
                "  Best feasible cost", best.objective_value, "after", best.discipline_rows, "rows"
            )
        print("  Total rows", sum(result.rows.values()), dict(result.rows))
        if isinstance(result, mdo.MdoResult):
            print(
                "  Solver",
                result.solver,
                "Batches",
                result.n_evaluations,
                "Cache hits",
                result.cache_hits,
            )
        else:
            work = mdo.coordination_work(result)
            print(
                "  Exchanges",
                work.exchanges,
                "Recorded subproblems",
                work.retained_subproblems,
                "Recorded trials",
                work.retained_evaluations,
            )
            if not result.success and result.pending:
                decision = result.pending[-1]
                print("  Last pending decision", decision.label, decision.status)
