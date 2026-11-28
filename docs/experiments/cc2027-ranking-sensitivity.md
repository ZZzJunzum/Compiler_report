# CC-PART-15 | Descriptive sensitivity of ranking results

Reanalyze the eight frozen cohorts and fixed three-build prefixes without new timings or reordering. Recompute the complete-sweep reference under at least 3/5, 4/5 and 5/5 positive process differences, retaining the same code-change and alias-floor criteria. For the omission check, omit each process once, recompute the alias floor and full-sweep reference on four processes, and require at least three positive differences. Forty omission calculations reuse the same eight cohorts; they are not independent measurements.

| Sign rule | Scoreable | Native recovery | Differential recovery |
| --- | ---: | ---: | ---: |
| At least 3/5 | 8/8 | 62.5% | 97.5% |
| At least 4/5 (primary) | 8/8 | 62.5% | 86.0% |
| All 5/5 | 6/8 | 83.3% | 100% |
| Leave one out | 40/40 | 62.5% | 91.2% |

The strict rule removes two unresolved reference cohorts from its denominator. These are sensitivity checks and do not replace the preregistered primary threshold. The original 4/5 result reproduces the stored report. See the per-cohort JSON for missing-reference outcomes and winner changes.

[Report](../../results/cc2027/partition/screen-sensitivity.json) · [Reanalysis code](../../paper/cc2027_ranking_sensitivity.py)
