# First overnight sweep (`night04_12`)

## Setup and completion

The run used seed 2026 and covered `n = 1,000, 3,000, 10,000, 30,000`; `m = 2, 3`; `c ∈ {0, 1, 5, log(n), 2 log(n)}`; `λ/m ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9}`; `a ∈ {−1, 0, 1}`; and 10 replicates per configuration. It completed 7,200 runs in 5.72 hours with zero logged errors and zero matching timeouts.

Data: [`results/night04_12/summary.csv`](../../results/night04_12/summary.csv), [`runs.csv`](../../results/night04_12/runs.csv), [`progress.log`](../../results/night04_12/progress.log). Figures: [`figures/night04_12/index.md`](../../figures/night04_12/index.md).

## Observed patterns

- Increasing deletion intensity generally increased the isolated fraction and reduced the giant component. For example, at `n=30,000`, averaging over the tested shifts and deletion exponents, the isolated fraction for `m=2` rose from 0 at `λ/m=0` to about 0.72 at `0.9`; the giant fraction fell from 1 to about 0.03. For `m=3`, the corresponding values were about 0.63 isolated and 0.08 giant at `0.9`.
- At fixed shift and deletion settings, isolation was broadly stable across the four tested sizes. For `c=0`, averaging over `m` and `a`, the isolated fraction was about 0.17 at `λ/m=0.5` and 0.75 at `0.9` across sizes. This grid did not show a size-dependent isolation threshold.
- Larger shifts were associated with fewer hubs and somewhat fewer isolates in the tested configurations. Averaged across deletion settings and exponents at `n=30,000`, `c=0` gave isolated fractions about 0.26 (`m=2`) and 0.21 (`m=3`); `c=2 log(n)` gave about 0.19 and 0.15. Maximum degrees also decreased sharply as the shift increased.
- Anti-preferential deletion (`a=−1`) tended to preserve larger hubs than uniform (`a=0`) or hub-targeted (`a=1`) deletion. The relative effects on isolation and giant size depended on `m` and deletion intensity.
- Perfect matchings were uncommon with deletion and absent in the tested configurations at high deletion levels. Matching deficiency often exceeded the isolated-vertex count, indicating additional matching obstructions beyond isolated vertices.

## Limits

There were 10 replicates per configuration, but the grid was exploratory and the `λ/m` spacing was coarse. These descriptive results do not locate thresholds or establish asymptotic behavior. The shift comparisons also combine several deletion settings when averaged.
