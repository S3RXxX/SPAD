# Shift scaling and larger-`m` sweep (`night_06_12`)

## Setup and completion

The run used seed 2027 and covered `n = 1,000, 3,000, 10,000, 30,000`; `m = 2, 3, 4, 6`; shifts `√n`, `n/log(n)`, `n`, `n log(n)`, and `n²`; `λ/m ∈ {0, 0.25, 0.5, 0.75, 0.9}`; `a ∈ {−1, 0, 1}`; and 5 replicates per configuration. The progress log records all 6,000 runs completed in 8.37 hours, with zero errors and zero matching timeouts. The run directory's `meta.json` was initially created by a dry run and retains `dry_run: true`; the final progress log and CSV row counts record the subsequent completed run.

Data: [`results/night_06_12/summary.csv`](../../results/night_06_12/summary.csv), [`runs.csv`](../../results/night_06_12/runs.csv), [`progress.log`](../../results/night_06_12/progress.log). Figures: [`figures/night_06_12/index.md`](../../figures/night_06_12/index.md).

## Observed patterns

- The five shift functions yielded very similar aggregate outcomes in this grid. At `n=30,000`, for each `m`, their mean isolated fractions, giant fractions, and matching deficiencies were close when averaged over deletion intensity and `a`. This means the run did not resolve differences among these shift scalings; all tested shifts are large compared with the earlier sweep's shifts over much of the size range.
- Larger `m` was associated with greater resilience to deletion. At `n=30,000`, `λ/m=0.75`, averaging over shift settings and `a`, the isolated fraction was about 0.36, 0.23, 0.16, and 0.075 for `m=2,3,4,6`, respectively. The giant fraction was about 0.01, 0.59, 0.79, and 0.92.
- The `m=2`, `λ/m=0.75` giant fraction declined across sizes, from about 0.063 at `n=1,000` to 0.012 at `n=30,000`; for `m=3` it remained around 0.58. This is compatible with a near-critical finite-size regime for `m=2`, but does not establish a threshold.
- Deletion exponent still mattered: at `n=30,000`, `λ/m=0.75`, `m=6`, mean isolation was about 0.11 for `a=−1` and 0.038 for `a=1`; the giant component was also smaller for `a=−1` in this setting.
- At `n=30,000`, `λ/m=0.25`, the perfect-matching rate averaged over shifts and deletion exponents was 0 for `m=2,3`, about 0.12 for `m=4`, and 0.84 for `m=6`. It was zero at `λ/m ≥ 0.5` for all four tested `m` values.

## Comparison with the first sweep

At shared `m`, `n`, and deletion levels, the new sweep generally had somewhat fewer isolates. For `n=30,000`, `λ/m=0.5`, the averaged isolated fraction was about 0.084 versus 0.132 for `m=2`, and 0.029 versus 0.066 for `m=3` (new versus first sweep).

At `m=2`, `n=30,000`, `λ/m=0.75`, the averaged giant fraction was about 0.012 in this sweep versus 0.162 in the first. This comparison is confounded: the first used `c ∈ {0,1,5,log(n),2 log(n)}`, while this sweep used much larger shifts, and the replicate counts differ (5 versus 10). It suggests that fragmentation differs under the larger-shift settings, but does not isolate a causal shift-scaling effect.

## Limits

There were only 5 replicates per configuration, and the grid did not hold numeric `c(n)` values fixed across shift families or against the earlier run. The averages are exploratory; they do not prove phase transitions or asymptotic behavior.
