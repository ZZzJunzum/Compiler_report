"""Exact uniform-random cap baseline from the frozen full sweeps."""
import json
from math import comb
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results/cc2027/partition"
BUDGETS = (2, 3, 5)


def uniform_recovery(cohort, budget):
    best = cohort["strongest_ns"]
    if best is None:
        return None
    resolved = sorted(cohort["resolved"].values())
    values = [0] * (cohort["eligible"] - len(resolved)) + resolved
    draws = min(budget, len(values))
    subsets = comb(len(values), draws)
    # Index i is the last chosen rank in comb(i, draws - 1) subsets.
    expected = sum(value * comb(i, draws - 1) for i, value in enumerate(values)) / subsets
    return expected / best


def report(panel):
    cohorts = [cohort for host in panel["requests"].values() for cohort in host.values()
               if cohort["strongest_ns"] is not None]
    return {str(budget): mean(uniform_recovery(cohort, budget) for cohort in cohorts)
            if cohorts else None for budget in BUDGETS}


if __name__ == "__main__":
    print(json.dumps({
        panel: report(json.loads((RESULTS / f"screen-{panel}.json").read_text()))
        for panel in ("fresh", "retrospective")
    }, indent=2))
