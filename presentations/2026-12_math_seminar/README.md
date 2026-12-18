# Short talk for mathematicians (5–10 min), December 2026

- `slides.pdf` — the deck (16:9, 11 slides + 2 backup slides).
- `slides.tex` — Beamer source. Build: `latexmk -pdf slides.tex` (in this folder).
- `make_figures.py` — regenerates `figures/` from `results/night04_12` and `results/night_06_12`
  (run from the repository root: `python presentations/2026-12_math_seminar/make_figures.py`).
  It runs no simulation; the mean-field curves come from `scripts/check_meanfield.py`.

## Speaker notes (about 45–60 s per slide)

1. **Title.** "I will show what we know and end with questions where I would like your help."
2. **The question.** ER: isolated vertices disappear at log n / n, and a perfect matching appears at the
   same time. Preferential attachment never has isolated vertices (min degree m) but still has no perfect
   matching for m = 2. Real networks lose ties: what thresholds appear if PA also deletes edges?
3. **Model.** Two moves per step. Growth: m edges, probability ∝ degree + c. The shift c interpolates between
   PA (c = 0) and uniform attachment (c → ∞) and may depend on the final size n. Deletion: on average λ
   edges, chosen ∝ (d_u + d_v)^a. Isolated vertices stay and can come back if c > 0.
4. **Rate equation.** Read the three terms as flows: gain by attachment, loss by deletion, the newcomer at
   degree m. It is exact enough to solve with a generating function; it only closes for uniform deletion.
5. **Result 1 (tail).** Dots = simulations, lines = theory, no fitted parameter. λ/m < 1/2 with c = 0:
   power law with γ = 2 + m/(m − 2λ). Right panel: regions. Any λ > 0 plus a large shift gives an
   exponential tail.
6. **Result 2 (isolated).** p_0 > 0 for every λ > 0 and every shift: the shift alone cannot remove isolated
   vertices. Agreement within 0.004. A threshold needs λ(n) → 0; first-moment heuristic gives n^(−1/m).
   This is a heuristic, not a theorem.
7. **Result 3 (giant).** All four curves have mean degree 1. Hubs (c = 0) keep a giant component of 40 %;
   with a large shift it disappears. The configuration-model criterion ⟨k²⟩/⟨k⟩ > 2 predicts it correctly.
8. **Result 4 (matching).** No deletion, so no isolated vertices. m = 2: never a perfect matching for
   c ≤ 5; with c = 2 log n almost always at n = 30 000. m = 3: c = 0 almost never, c ≥ 1 always.
   Purely empirical.
9. **Condensation.** Anti-preferential deletion with c = 0: one vertex holds ~89 % of the edges, and the
   share grows with n. Disappears with a small shift. No theory yet.
10. **Questions.** Spend the remaining time here. Main asks: Poisson limit at λ = Λ n^(−1/m); perfect
    matching threshold in (m, c); condensation; why Molloy–Reed works.
11. **Summary.**

Backup: simulation grid; closed forms for p_0.

## Caveats to say if asked

- Sizes only up to n = 30 000; 5–10 replicates per setting.
- The mean field is not rigorous; the threshold n^(−1/m) is a first-moment heuristic and has not been
  simulated yet (no sweep with λ depending on n).
- The perfect-matching results without deletion are empirical; for c = 0, m = 2 they agree with Frieze,
  Pérez-Giménez, Prałat and Reiniger (arXiv:1610.07988).
