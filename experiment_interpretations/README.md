# Experiment interpretations

This folder keeps descriptive interpretations of the two completed SPAD overnight sweeps. Each report records the grid, completion status, main observed patterns, and limits on comparisons. The reports summarize simulation outputs; they are not proofs of thresholds or asymptotic claims.

## Reports

- [First overnight sweep (`night04_12`)](night04_12/interpretation.md) — `n=1,000–30,000`, `m=2,3`, shifts `0, 1, 5, log(n), 2 log(n)`, 10 replicates.
- [Shift scaling and larger `m` sweep (`night_06_12`)](night_06_12/interpretation.md) — `n=1,000–30,000`, `m=2,3,4,6`, five growing shift functions, 5 replicates.

- [Local-limit predictions vs. stored runs (CSV)](local_limit_2026-12-21.csv) — all `a=0` configurations at `n=30,000`; columns `giant`, `def_leaf`, `def_sym` are parameter-free predictions, `sim_*` the simulated means. Produced by `scripts/check_local_limit.py`; theory in `report/appendix/local_limit.tex`.

## Reading the summaries

Reported isolation and giant-component values are means across the configurations explicitly named in each statement. Unless a report says otherwise, a stated average across shift settings and deletion exponents pools those settings; it is descriptive and should not be read as a single model configuration. Perfect-matching rates are computed only from runs with matching status `ok`. The two sweeps differ in both shift grids and replicate counts, so cross-run comparisons are suggestive rather than controlled shift-only comparisons.

Raw per-run rows, aggregated CSVs, logs, and plots remain in `results/` and `figures/`; they are the source of truth if these interpretations are revised.
