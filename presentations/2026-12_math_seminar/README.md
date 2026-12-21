# Informal short talk (5–10 min), last seminar before Christmas 2026

- `slides.pdf` — the deck (16:9, 10 slides + 2 backup slides; slides build up step by step,
  so the PDF has 30 pages). For a printable version without the step-by-step reveals, add
  `handout` to the `\documentclass` options.
- `slides.tex` — Beamer source. Build: `latexmk -pdf slides.tex` (in this folder).
- `make_figures.py` — regenerates `figures/` from `results/night04_12` and `results/night_06_12`
  (run from the repository root: `python presentations/2026-12_math_seminar/make_figures.py`).
  It runs no simulation; the mean-field curves come from `scripts/check_meanfield.py`.

## Speaker notes (about 45–60 s per slide)

1. **Title.** The Christmas tree is a tree graph.
2. **Two famous random graphs.** ER: isolated vertices and the perfect matching appear together at
   log n / n. PA: nobody is ever alone (min degree m), yet for m = 2 there is no perfect matching
   (Frieze et al.). Click: real people also lose friends.
3. **Model.** Click through: newcomer with m edges ∝ degree + c; then on average λ edges deleted,
   ∝ (d_u + d_v)^a. Three knobs: c, λ, a. Lonely vertices stay and can come back if c > 0.
4. **The equation.** Read it as flows: gain a friend, lose a friend, newcomer. It is solvable
   (generating function, hypergeometric functions). Mean field, checked numerically.
5. **Forgetting kills the power law.** No fitted parameter. Click: phase diagram; a large shift
   plus any deletion gives an exponential tail.
6. **Some people always end up alone.** For fixed λ > 0 a fixed fraction is isolated, whatever c.
   So a threshold needs λ → 0; first-moment heuristic λ ≈ n^(−1/m) (not tested yet).
7. **Hubs hold everything together.** Same mean degree 1 everywhere. With hubs: giant component;
   without: it vanishes. ⟨k²⟩/⟨k⟩ > 2 predicts it although SPAD is not a configuration model.
8. **Matchings.** No deletion. m = 2: never a perfect matching for c ≤ 5, almost always with
   c = 2 log n. (m = 3: c = 0 almost never, c ≥ 1 always.) Purely empirical.
9. **Plot twist.** a = −1, c = 0: one hub holds ~89 % of the edges and the share grows with n.
   A small shift stops it. No theory yet.
10. **Sum up + Merry Christmas.** Invite ideas.

Backup: simulation grid; formulas.

## Caveats to say if asked

- Sizes only up to n = 30 000; 5–10 replicates per setting.
- The mean field is not rigorous; the threshold n^(−1/m) is a first-moment heuristic and has not been
  simulated yet (no sweep with λ depending on n).
- The perfect-matching results without deletion are empirical; for c = 0, m = 2 they agree with Frieze,
  Pérez-Giménez, Prałat and Reiniger (arXiv:1610.07988).
