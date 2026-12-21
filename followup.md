# followup.md — state of the project (for LLM agents)

> **Rules for agents working on this repo**
> 1. Read this file first. **Update it** (status, decisions, changelog) whenever you change code or assumptions.
> 2. **Do not run experiments, benchmarks or long simulations yourself.** The user runs them. Running the unit tests (`pytest -q`) is fine.
> 3. Do not invent literature results. Anything marked *(unverified)* below must be checked before it goes into the paper.
> 4. Keep the code modular; every new metric goes in `spad/metrics.py` (or a new module) with a test in `tests/`.
5. **Deep generative models appendix** (`report/appendix/deep_generative.tex`, `\label{app:deepgen}`): a *small* side appendix comparing SPAD with learned graph generators (GraphRNN, NetGAN, DiGress, transformer-based G2PT and AutoGraph). Keep it **out of the presentations and out of the main results** (results, discussion, conclusions, abstract, figures). At most one pointer sentence from the discussion. It says explicitly that these models are out of the scope of this work and that experiments with them are future work; it reports no experiments and none are to be run.

## 1. Project

Research project for the course *Complex and Social Networks* (CSN, Master in Innovation and Research in Informatics, UPC). Proposal accepted. Author: Sergi Guimerà Roig. Final deliverable: a research paper in Springer LNCS format plus the code.

Title: *Phase Transitions and Isolated Vertices in Dynamic Social Networks: A Shifted Preferential Attachment Model with Edge Deletion.*

Idea: ER graphs have sharp threshold functions (isolated vertices disappear and a perfect matching appears around `p = log n / n`). Preferential attachment (PA) with fixed `m` has no isolated vertices. We study the **SPAD** model (shifted PA with edge deletion) and look for the analogue of these thresholds.

Hypotheses in the accepted proposal (current wording):
- **H1 (isolated vertices):** for fixed `m`, `q>0`, constant `c`, a positive fraction of vertices is isolated, so a threshold can only appear if a parameter scales with `n` (`q=q(n)` and/or `c=c(n)`, e.g. `c(n)=log n`). Expect an ER-like transition in the expected number of isolated vertices. Without deletion, larger `c` steepens the tail (exponent `3+c/m`).
- **H2 (deletion dynamics):** hub-targeted deletion (`a>0`) truncates the tail more than uniform deletion (which already removes edges at a vertex at a rate proportional to its degree); anti-preferential deletion (`a<0`) creates more isolated vertices.
- **H3 (perfect matching):** in ER the matching threshold coincides with the disappearance of isolated vertices. In PA-type graphs this fails for small `m` (many low-degree vertices hang on few hubs). Conjecture: the matching threshold coincides with the isolated-vertex threshold only when `c(n)` is large enough for the kernel to be close to uniform, and occurs strictly later for small `c`.

Planned work: (1) mean-field rate equations for `P(k)`; (2) simulations to locate thresholds (isolated vertices, giant component, perfect matching) with finite-size scaling; (3) ablations (shift only, deletion only, both; baselines ER, uniform attachment, BA); (4) comparison of degree distributions with a SNAP network (degree level only; ego-Facebook has mean degree ≈ 44, clustering ≈ 0.61 and no isolated vertices, so it cannot test isolated vertices or churn).

## 2. Formal definition of SPAD (as implemented)

Parameters: `n` (final size), `m ≥ 1` (fixed), `c = c(n) ≥ 0` (shift; depends on the final size but is constant during a run), `q ∈ [0,1]`, `r ≥ 1` integer, `lam = r·q < m`, `a ∈ ℝ`.

Start: clique on `m+1` vertices (labels `0..m`). For each step `t = m+2, …, n`:
1. **Growth.** Vertex `t` joins `m` **distinct** existing vertices by *successive sampling without replacement*; each draw has probability ∝ `d_u + c` (current degrees, before the newcomer's edges are added).
2. **Deletion.** Draw `D ~ Bin(r, q)`; remove `D` edges one after another, each chosen with probability ∝ `(d_u + d_v)^a` using the *current* degrees (updated after each removal). If fewer than `D` edges exist, all are removed.

Isolated vertices stay in the graph (inactive users); with `c>0` they can receive edges again, with `c=0` they never do. Special cases: `r=1` → at most one deletion per step; `r=m` → up to as many deletions as insertions; `r→∞, rq→lam` → Poisson(`lam`) deletions; `a=0` uniform edge deletion; `a>0` hub-targeted; `a<0` anti-preferential; `q=0` shifted PA without deletion. Net growth: `m − lam` edges per step.

## 3. Code map

```
spad/
  shifts.py       ConstantShift, LogShift, PowerShift, PowerLogShift (picklable c(n) objects), resolve_shift
  params.py       SPADParams (validated dataclass; from_lambda(n, m, lam, ...))
  graph.py        DynamicGraph: adjacency sets + edge list with O(1) random edge / removal,
                  degree histogram, max degree, isolated count, check_consistency()
  kernels.py      ShiftedPreferentialAttachment, UniformDeletion, DegreeSumDeletion (+ make_deletion_kernel)
  local_limit.py  analytic predictions from the local (tree) limit, a = 0: p_0, giant threshold/fraction,
                  matching bounds, critical shift c* (needs scipy, mpmath; NOT imported by spad/__init__)
  model.py        SPADModel (initialise/step/run with optional callback), SPADResult, RunStats
  matching.py     maximum_matching (leaf rule + networkx blossom per component), has_perfect_matching
  metrics.py      compute_metrics -> GraphMetrics; degree_distribution; component_sizes
  experiments.py  run_once, run_replicates, sweep (optional multiprocessing), write_csv
tests/test_spad.py   25 tests (all passing when last run)
tests/test_thresholds.py   13 tests: exactness of the augmenting-path matching, threshold script end to end at n <= 80
tests/test_local_limit.py   14 tests of the analytic predictions (no simulation)
examples/quickstart.py   usage examples (NOT executed by the assistant)
scripts/run_overnight.py   big resumable experiment runner (NOT executed by the assistant; only a --dry-run)
scripts/run_thresholds.py   the three threshold sweeps of app:local (window, cstar, giant); resumable; --report compares with theory (NOT executed by the assistant; only --dry-run and tiny tests)
scripts/check_meanfield.py numerical checks of the appendix formulas + comparison with results/ (fast, no simulation)
scripts/check_local_limit.py numerical checks of appendix app:local + comparison with results/ (~1.5 min, no simulation)
report/          LaTeX report (LNCS), one folder per section; build with latexmk -pdf main.tex
plotting/
  data.py         load runs.jsonl / runs.csv, derived quantities, aggregation (mean +- s.e.m. over replicates)
  figures.py      all figure functions, grouped: isolated, giant, matching, degree, diagnostics
  plot_results.py CLI: python plotting/plot_results.py --results results/<run> -> figures/<run>/
figures/          OUTPUT folder for the plots (one subfolder per experiment; regenerate freely)
experiment_interpretations/  written interpretation and provenance notes for completed overnight sweeps
                  (+ review_2026-12-18.md: check of all results and new findings)
presentations/    talks, one subfolder per talk (Beamer source, figure script, PDF, speaker notes)
```

Metrics available in `GraphMetrics`: `n_vertices, n_edges, mean_degree, max_degree, min_degree, second_moment (<k^2>), molloy_reed_ratio (<k^2>/<k>), n_isolated, frac_isolated, n_leaves, n_components, largest_component, second_largest_component, smallest_component, smallest_nontrivial_component, giant_fraction, matching_size, matching_deficiency, has_perfect_matching, matching_kernel_vertices`. Degree distribution: `degree_distribution(graph)`.

Conventions: isolated vertices are components of size 1, so `smallest_component = 1` whenever one exists (`smallest_nontrivial_component` ignores them). `matching_deficiency = n − 2·|M|`; a perfect matching needs `n` even and deficiency 0.

## 4. Implementation notes and design decisions

- **Exact samplers.** Attachment: one draw = mixture (prob `cV/(cV+2E)` uniform vertex, else an endpoint of a uniform edge, which is ∝ `d_u`); duplicates are rejected, which gives exact successive sampling. Deletion with `a≠0`: rejection from a uniform edge with acceptance `(s/s_ref)^a`, `s = d_u+d_v`, `s_ref = 2·max_degree` for `a>0` and `2` for `a<0`. Both fall back to exact numpy computations (O(V) / O(E)) if rejection takes too long; the counters `run_attachment_fallbacks` and `run_deletion_fallbacks` report how often. Check them in every sweep.
- **`c = 0` edge cases.** If fewer than `m` vertices have positive weight (possible after heavy deletion), the exact fallback takes all of them and fills the rest uniformly among the others. This is a modelling choice, not part of the proposal.
- **Randomness.** One `SeedSequence(seed)` is split into a `random.Random` stream (scalar draws) and a numpy `Generator` (binomial counts, fallbacks). Same seed ⇒ same graph.
- **Matching.** Exact speed-ups before networkx: drop isolated vertices; repeatedly match a degree-1 vertex with its neighbour (exact rule); run `nx.max_weight_matching(maxcardinality=True)` on each connected component of the remaining kernel. Verified equal to plain networkx on random graphs and small SPAD graphs in the tests.
- **Augmenting-path matching** (`maximum_matching(..., method="augment")`): greedy start + Edmonds search from each unmatched vertex; exact, tested against networkx and with Tutte-Berge certificates. Default is still "networkx" (old sweeps unchanged); `run_thresholds.py` uses "augment", because networkx took ~400 s per graph at n = 30k. Speed at n >= 10k is unmeasured: check `t_matching` in the first runs.
- **Performance: not benchmarked in this repo.** Earlier, a plain networkx matching on BA graphs with `m=2` took ≈ 0.24 s (n=1000), 0.83 s (n=2000), 3.6 s (n=4000), i.e. roughly quadratic; the leaf reduction should help but its gain is unmeasured. The user will run the real experiments; record timings here when available. Hub-targeted deletion (`a>0`) uses rejection with a loose bound and may be slow for large `n` and large `a`.

## 5. Status

Done:
- [x] SPAD simulator (all parameters above), reproducible seeds, kernels as swappable strategy classes.
- [x] Metrics: degrees, isolated vertices, components (largest, second largest, smallest, smallest non-trivial), Molloy–Reed ratio, maximum matching / perfect matching.
- [x] Replicates/sweeps with CSV output.
- [x] 25 unit tests (graph consistency, exactness of both kernels against analytic probabilities, edge counts, isolated vertices under deletion, matching vs networkx).

Not done / next steps:
- [x] Overnight experiments completed and summarized: first sweep (`night04_12`, 7200 runs, 5.72 h) and shift-scaling/larger-m sweep (`night_06_12`, 6000 runs, 8.37 h). Both logged zero errors and zero matching timeouts. See [`experiment_interpretations/`](experiment_interpretations/README.md) for per-run interpretations and source links.
- [x] Plotting code `plotting/` (13 figure types). Tested only on random placeholder rows with the same schema (deleted afterwards); **never run on real results** — the first real run may reveal layout problems (e.g. ranges, legends); fix them here.
- [x] User runs `--preset smoke` first, then the long run; record timings, failures and results here.
- [x] Mean-field rate equations and limiting degree distribution for a = 0 (see §6, report appendix); isolated fraction compared with simulations.
- [x] Simulated degree CCDFs vs mean-field CCDF (m=2, c=0, a=0, n=30k): visual agreement in all regimes, no fit (see review_2026-12-18.md). Still to do: quantitative tail-exponent fit; mean-field closure for a != 0.
- [ ] Isolated-vertex threshold: choose the scaling of `q(n)` and/or `c(n)`; plot expected number of isolated vertices vs the parameter for several `n` (finite-size scaling).
- [x] Theory of the giant component and matchings for a = 0 (report appendix `app:local`, see §6); matches all stored a = 0 runs at n = 30k. Threshold sweeps listed in the last \todo of that appendix are for the user to run.
- [ ] Giant-component threshold; compare with the configuration-model null model (Molloy–Reed on the simulated degree sequence).
- [ ] Perfect-matching threshold vs the isolated-vertex threshold (H3). Empirical at lam=0: m=2 needs c ~ 2 log n, m=3 has a PM for every c >= 1 but not for c = 0 (review_2026-12-18.md; double-check m=3, c=0).
- [ ] Condensation under a=-1, c=0 (one vertex holds ~89% of edges at n=30k, m=2, lam/m=0.75): characterise (max degree Theta(n)?).
- [ ] Ablations and baselines (ER, uniform attachment, BA) — BA/uniform attachment are SPAD with `c=0` / large `c`, `q=0`; ER needs a separate generator.
- [ ] SNAP comparison (choose dataset; KS distance on degree distributions; report clustering mismatch honestly).
- [ ] Time-series callbacks (use `SPADModel.run(callback=..., every=...)`) if dynamics are needed.
- [ ] Appendix `app:deepgen` (SPAD vs deep generative models, incl. transformers): draft written: states that deep generative models are out of scope and experiments are future work; outlines the families and their differences from SPAD (comparison table, why learned generators cannot test thresholds); last subsection = future work (benchmark idea, not to be run). Pointer sentence added at the end of `report/discussion/discussion.tex`. To do: compile check (LaTeX not installed in the assistant's container). Not in the talks or the main results (rule 5).
- [x] Open question for the supervisor: confirm the model details of §2 (clique start, distinct targets by successive sampling, deletion after growth in the same step).

## 6. Theory notes

**Verified (a = 0), written up in `report/appendix/derivation.tex`, checked by `python scripts/check_meanfield.py`:**
- Rate equation below is correct at mean-field level (derivation in the appendix). Notation: `alpha = m/A`, `beta = lam/(m-lam)`, `A = 2(m-lam)+c`.
- `p_0 > 0` for every `lam > 0` and every `c` (including `c -> inf`): a shift alone cannot remove isolated vertices.
- Closed form for `p_0` via 2F1 (two regimes `alpha >< beta`) and via 1F1 for `c -> inf`; matches the truncated recurrence to 1e-15.
- Tail: power law with `gamma = 1 + 1/(alpha-beta)` iff `m(m-lam) > lam*A` (i.e. `m(1-f)(1-2f) > f c`, `f = lam/m`); exponential `(alpha/beta)^k k^(c-1-1/(beta-alpha))` otherwise; stretched exponential at equality. `gamma > 3 + c/m` whenever `lam > 0`.
- Small `lam`: `p_0 ~ K_{m,c} lam^m`; heuristic isolated-vertex threshold at `lam(n) ~ n^(-1/m)` for any shift (first-moment, unproven; needs a dedicated sweep).
- Mean-field `p_0` matches the simulated isolated fraction (a = 0) of both overnight sweeps: max |diff| 0.004 over 130 configurations at n = 30,000, median 0.6 s.e.m. This explains why the five large shifts of `night_06_12` look alike (all near the `c -> inf` limit).

**Local limit (a = 0), `report/appendix/local_limit.tex`, checked by `python scripts/check_local_limit.py`:**
- Status of the claims: rigorous for uniform attachment (`c(n)/n -> inf`) given local convergence, whose routine moment proof is only indicated; for smaller `c` local convergence is a mean-field-type assumption. `|C1|/n -> zeta` above the threshold and matching thresholds at `c > c*` are conjectures. The window proposition is a proof sketch.
- Degree = birth-death-immigration process in log-time; gives `p_0` in all regimes, including `alpha = beta` (Tricomi U).
- Giant component iff spectral radius of an explicit operator > 1. `c -> inf`: closed form (zero of a 1F1), `f_c` = 0.7021, 0.8484, 0.9080, 0.9555 for m = 2, 3, 4, 6; `f_c` grows as `c` falls; for `c = 0` numerically supercritical for every `lam < m`.
- Matching: at `lam = 0` a linear number of vertices is unmatched iff `c < c*(m)` ("if" from a bound, "only if" conjectured), `c*(2) = 12.04`, `c*(3) = 0.36`, none for m = 4, 6. Explains the m = 3 jump between c = 0 and c = 1. Prediction: m = 2, `c = log n` gets perfect matchings only for n > 1.7e5.
- H3 refined: for m >= 3 and `c > c*` isolated vertices are the only bounded obstruction in the window `lam ~ n^(-1/m)`; for m = 2 infinitely many obstructions share that scale, so P(PM) stays strictly below P(no isolated vertex).
- Not done: `a != 0` (equation does not close; needs a neighbour-degree closure), comparison of `gamma` with simulated CCDFs.

**Original notes (kept for reference):**

- Mean-field rate equation for `a=0`, with `p_k` the limiting fraction of vertices of degree `k`, `A = 2(m−lam) + c`:
  `p_k = (m/A)[(k−1+c)p_{k−1} − (k+c)p_k] + (lam/(m−lam))[(k+1)p_{k+1} − k p_k] + 1{k=m}`.
  Without deletion this gives a tail exponent `3 + c/m`. At `k=0`: `p_0 (1 + m c/A) = lam p_1/(m−lam)`.
- Large-`k` analysis of that equation suggests a power-law regime iff `m(m−lam) > lam(2(m−lam)+c)` (equality = critical, otherwise exponential decay). This implies that a large shift with any `lam>0` destroys the power law. Needs verification against simulations and against the literature.
- First-moment heuristic for isolated vertices in a *different* model (Dereich–Mörters-type with constant attachment `β`, vertex `v` connects to each older vertex with probability `β/(v−1)`): `E[#isolated] ≈ n e^{−β}/(β+1)`, vanishing around `β ≈ log n − log log n`. Not derived for SPAD.
- `a=0` removes edges at a vertex at a rate proportional to its degree, so it is already "preferential" at vertex level; `a>0` is hub-targeted beyond that.

## 7. Literature map (what is known; verified against sources by the assistant unless noted)

- Shifted PA: degree exponent `3 + δ/m` (van der Hofstad, vol. 1). Giant component for affine attachment `f(k)=γk+β`, `0<β≤1`: exists iff `γ ≥ 1/2` or `β > (1/2−γ)²/(1−γ)` (Dereich–Mörters 2013). In that model out-degree is random (can be 0), which produces isolated vertices; CLT for their number: Betken (arXiv:1910.02668).
- Uniform removal of old links in growing PA: Dorogovtsev & Mendes, EPL 52, 33 (2000) and PRE 63, 056125 (2001) (mean-field). Cooper–Frieze–Vera (2004): random vertex deletion plus edge deletion; power law for small edge-deletion rate. Wu et al. (J. Appl. Probab. 46, 2009) and Deijfen–Lindholm (Physica A 388, 2009): edge deletion with a critical rate above which the tail becomes exponential (critical value depends on the model). Constantino & Saa (arXiv:2602.18892, 2026): uniform vs node-based edge deletion, mean-field solution with stretched-exponential law at the critical point — closest to SPAD. Budnick–Biham–Katzav (2025): *node* deletion (random and preferential).
- Matchings in PA: perfect matching a.a.s. for `m ≥ 1260`, none a.a.s. for `m = 2` although no vertex is isolated; threshold open (Frieze, Pérez-Giménez, Prałat, Reiniger, arXiv:1610.07988). So H3 cannot assume "min degree ≥ 1 ⇒ perfect matching".
- Uniform attachment: perfect matching whp for m >= 5, Hamiltonian for m >= 13 (Acan, arXiv:1908.03659). Percolation on PA models: threshold = 1/spectral radius of the local limit (Hazra, van der Hofstad, Ray, arXiv:2312.14085). Matching numbers converge under local convergence (Bordenave, Lelarge, Salez, PTRF 2013). Checked on 2026-12-21 from abstracts/search results only.
- Molloy–Reed is a theorem for random graphs with a given degree sequence under regularity conditions (asymptotic, `n→∞`; Janson–Luczak weaken the conditions). For SPAD it is only a heuristic; use it via a configuration-model null model.
- Books recommended by the supervisor: Newman, *Networks* (2nd ed., 2018: Ch. 11 random graphs, 12 configuration model, 13 network formation, 15 percolation); Dorogovtsev & Mendes, *Evolution of Networks* (2003) and *The Nature of Complex Networks* (2022) (equilibrium vs non-equilibrium networks; ER and configuration model are "equilibrium"). Chapter pointers come from tables of contents only; contents not checked.

- Deep generative models of graphs (only for appendix `app:deepgen`; bibliographic data checked against arXiv/proceedings pages on 2026-12-21, content checked only from abstracts): GraphRNN (You et al., ICML 2018: autoregressive RNN over node/edge additions; introduced MMD evaluation on degree/clustering/orbit statistics); NetGAN (Bojchevski et al., ICML 2018: GAN on random walks); DiGress (Vignac et al., ICLR 2023: discrete diffusion + graph transformer, cost O(n^2)); G2PT (Chen et al., ICML 2025, arXiv:2501.01073: decoder-only transformer, graphs as node/edge token sequences); AutoGraph (Chen, Krimmel, Borgwardt, NeurIPS 2025, arXiv:2502.02216: segmented Eulerian trails, prefixes = induced subgraphs, linear in #edges); O'Bray et al. (ICLR 2022): MMD comparisons depend strongly on kernel choice. Not to be confused: GraphGPT (Zhao et al., arXiv:2401.00529).

## 8. How to run

```bash
pip install -r requirements.txt        # numpy, networkx, pytest
pytest -q                              # unit tests (fast)
python -m examples.quickstart          # examples (user runs; writes spad_sweep.csv)
```

Large experiment (user runs it; the assistant must not):

```bash
python scripts/run_overnight.py --preset smoke --out results/smoke              # quick check
python scripts/run_overnight.py --preset night --out results/night --dry-run    # count tasks only
nohup python scripts/run_overnight.py --preset night --out results/night \
      --workers 8 --max-hours 9 > night.out 2>&1 &
python scripts/run_overnight.py --out results/night --summarize-only            # rebuild CSVs
```

Behaviour of `scripts/run_overnight.py`:
- Grid: `n` x `m` x shift spec `c` (`0`, `1`, `log`, `log2`, `pow0.5`, ...) x `lam_frac` (lambda = frac*m, must be < 1) x `a` x replicates; every grid value can be overridden on the command line (`--n 1000,3000 --c 0,log --lam-fracs 0,0.5 --a 0,1 --reps 5`). `--r 0` (default) picks the smallest valid `r` for each lambda.
- Output directory: `runs.jsonl` (one line per finished run, includes the degree histogram unless `--no-hist`), `runs.csv`, `summary.csv` (mean/std over replicates per configuration, fraction of runs with a perfect matching, number of matching timeouts), `progress.log`, `errors.log`, `meta.json`.
- Resume: re-run the same command with the same `--seed`; finished task ids are skipped; failed tasks are retried. Seeds are derived from `--seed` and the task id.
- Limits: `--max-hours` (stop submitting), `--matching-max-n` (default 100000, skip matching above it), `--matching-timeout` (default 900 s per matching, Linux/macOS only; recorded as `matching_status = "timeout"`). Rows have `matching_status` in {ok, timeout, skipped}; matching columns are `None` unless `ok`.
- Tasks are ordered replicate-by-replicate (small `n` first inside each replicate), so a stopped run still has balanced replicates.
- Per-run timings `t_sim`, `t_metrics`, `t_matching` are recorded: use them to calibrate the next run and fill in the performance note in §4.
- Plots: `python plotting/plot_results.py --results results/night` writes PNGs + `index.md` to `figures/night/` (`--formats png,pdf`, `--dpi`, `--only isolated,giant,matching,degree,diagnostics`, `--degree-n N`). Needs `runs.jsonl` for the degree plots (`runs.csv` works for the rest). Figures (one file per (m, a) where noted): `isolated_vs_lambda`, `isolated_count_vs_n` (H1); `giant_vs_lambda`, `second_component_vs_lambda`, `nontrivial_components_vs_lambda`; Molloy–Reed scatter views include `molloy_reed_vs_giant` (color = shift, marker = deletion exponent), `molloy_reed_vs_giant_by_m` (color = m, marker = deletion level, panels = a), and `molloy_reed_vs_giant_by_deletion` (color = deletion level, marker = m, panels = a); `perfect_matching_vs_lambda`, `deficiency_vs_lambda`, `excess_deficiency_vs_lambda` (unmatched non-isolated vertices / n, tests H3), `deficiency_vs_isolated` (deficiency >= #isolated; distance from the diagonal = obstruction beyond isolated vertices); `degree_ccdf` (H2, averaged histograms, rows = a, curves = lambda/m), `max_degree_vs_n`; `diagnostics` (run times, matching status, fallbacks). Error bars are standard errors of the mean over replicates. Perfect-matching probabilities use runs with matching status `ok` only.
- The grids in the presets are generic exploration grids, not yet tuned to the thresholds; threshold-specific scalings of `q(n)` / `c(n)` still have to be chosen (see §5).

Threshold sweeps (user runs them; theory in `report/appendix/local_limit.tex`):

```bash
python scripts/run_thresholds.py all --dry-run      # count tasks
python scripts/run_thresholds.py all --smoke        # tiny check -> results/thresholds_smoke_*
nohup python scripts/run_thresholds.py all --workers 12 --max-hours 9 > thresholds.out 2>&1 &
python scripts/run_thresholds.py all --report       # simulation vs theory (also report.csv)
```

- `window`: `c = n^2`, `lam = Lam n^(-1/m)`, m = 2, 3; `x = mu` = limiting mean number of isolated vertices; P(no isolated) vs P(perfect matching) (H3).
- `cstar`: `lam = 0`, m = 2, c = 10..14; unmatched fraction vs theory around c* = 12.04.
- `giant`: `lam/m = f_c + offset` for m = 2, 3 and c = 1, 5, n^2; no matching; estimates f_c from the crossing of |C1|/n^(2/3) (assumed exponent).

```python
from spad import SPADParams, SPADModel, compute_metrics
p = SPADParams.from_lambda(n=10_000, m=2, lam=0.5, c=1.0, a=0.0, seed=1)
g = SPADModel(p).run().graph
print(compute_metrics(g).to_dict())
```

## 9. Changelog

- v0.11.0: added `scripts/run_thresholds.py` (three threshold sweeps with report vs theory), `augmenting_matching` in `spad/matching.py`, `tests/test_thresholds.py`; the execution loop of `run_overnight.py` moved to `run_jobs()` (same behaviour). No sweep was run.

- v0.10.0: added `report/appendix/local_limit.tex` (giant component, matchings, refined H3), `spad/local_limit.py`, `scripts/check_local_limit.py`, `tests/test_local_limit.py`, `experiment_interpretations/local_limit_2026-12-21.csv` (predictions vs stored runs) and 4 references. No simulation was run.

- v0.9.0: added appendix `report/appendix/deep_generative.tex` (SPAD vs deep generative graph models, incl. transformers) with 6 new references; rule 5 keeps it out of the talks and main results.

- v0.8.0: review of all current results (`experiment_interpretations/review_2026-12-18.md`); `presentations/2026-12_math_seminar/` (Beamer deck for an informal 5-6 min talk, figure script, mock script); added matplotlib, pandas, scipy, mpmath to requirements.
- v0.7.0: added `report/` (LaTeX, LNCS) with introduction, methodology and mean-field appendix; added `scripts/check_meanfield.py`; theory notes in §6 verified for a = 0.
- v0.6.0: added two alternative Molloy–Reed scatter encodings: color by `m` or by deletion intensity `λ/m`, with panels for deletion exponent `a`.
- v0.5.0: added written interpretations and provenance notes for the two completed overnight experiments under `experiment_interpretations/`; recorded their completion and outputs here.
- v0.4.0: added `PowerLogShift` and runner specs for `n log n`, `n^2 log n`, and `n/log n` for the follow-up scaling sweep.
- v0.3.0: added `plotting/` (data loading, 13 figure types, CLI) and the `figures/` output folder; `matplotlib` added to requirements.
- v0.2.0: added `scripts/run_overnight.py` (resumable experiment runner with time budget, matching limits/timeouts, JSONL output, CSV summaries).
- v0.1.0: first implementation (model, kernels, metrics, matching, experiments helpers, 25 tests, quickstart, this file).
