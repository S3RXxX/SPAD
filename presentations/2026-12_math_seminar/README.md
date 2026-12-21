# Informal short talk (5–10 min), last seminar before Christmas 2026

- `slides.pdf` — the deck (16:9, 10 slides + 4 backup slides; slides build up step by step,
  so the PDF has more pages than slides). For a printable version without the step-by-step reveals, add
  `handout` to the `\documentclass` options.
- `slides.tex` — Beamer source. Build: `latexmk -pdf slides.tex` (in this folder).
- `make_figures.py` — regenerates `figures/` from `results/night04_12` and `results/night_06_12`
  (run from the repository root: `python presentations/2026-12_math_seminar/make_figures.py`).
  It runs no simulation; the mean-field curves come from `scripts/check_meanfield.py`.

## Mock script (what to say, about 8 minutes)

A draft to adapt, not to read word for word. `[click]` marks a step on the slide.

**1. Title (20 s).**
"Hi everyone. Since it's the last seminar before Christmas, I'll keep it light. I'll show you a
random graph model I'm working on for my Complex and Social Networks project. And yes, that's a
Christmas tree, and yes, it is a tree."

**2. Two famous random graphs (50 s).**
"You all know Erdős–Rényi. Its nicest feature is its sharp thresholds: around p = log n / n the
isolated vertices disappear, and at exactly the same moment a perfect matching shows up.
[click] Then there is preferential attachment, the Barabási–Albert model: every newcomer brings
m edges and prefers popular vertices, so the rich get richer and you get a power law with
exponent 3. Since everyone arrives with m friends, nobody is ever alone, so there is no
isolated-vertex threshold to talk about.
[click] But in real social networks people also lose friends. So my question is: if we flatten
the preferential attachment a bit and let the network forget edges, do ER-style thresholds come back?"

**3. The SPAD way (50 s).**
"Here is one time step. [click] First a new vertex arrives and makes m friends, each chosen with
probability proportional to its degree plus a shift c. [click] Then the network forgets: on
average λ edges disappear, and an edge is picked with probability proportional to the sum of its
endpoints' degrees to the power a. [click] So there are three knobs. c goes from pure
preferential attachment, c = 0, to uniform attachment when c is huge. λ says how forgetful the
network is. a says who forgets: positive a hits edges between hubs, negative a hits edges between
loners. A vertex that loses all its edges stays in the network, and if c > 0 it can be picked again."

**4. One equation (60 s).**
"For uniform deletion, a = 0, we can write a rate equation for p_k, the fraction of vertices of
degree k. Just count flows. A vertex enters degree k from k − 1 when it gains an edge, and leaves
upwards when it gains one more. It also enters from k + 1 when it loses an edge, and leaves
downwards when it loses one. And every step one newcomer arrives with degree m.
[click] α is the attachment rate: m new edges spread over the total weight, degrees plus shifts.
β is the deletion rate: λ deleted edges spread over the m − λ edges per vertex.
[click] This is mean field, not a theorem, but we checked it against 13,200 simulations."

**5. Forgetting kills the power law (60 s).**
"Here is the degree distribution on a log–log plot. A straight line means a power law, and γ is
its steepness: the bigger γ, the fewer big hubs. [click] With no deletion we get the BA
value, 3. Deleting edges makes it steeper. Past λ/m = 1/2 the straight line bends down: the tail
becomes exponential. [click] The dots are simulations and the lines are the theory, and nothing
is fitted."

**6. Some people end up alone (70 s).**
"Now the isolated vertices, on a log scale. Left: pure preferential attachment. Right: a shift
much larger than any degree, so attachment is basically uniform. [click] The theory says that any
λ > 0 gives a positive fraction of isolated vertices, whatever the shift. But that fraction can
be tiny: for small λ it behaves like λ^m, because a vertex has to lose all of its m first edges.
[click] The dashed line is one vertex out of 30,000. Below it you don't expect to see a single
isolated vertex. For example, for m = 6 at λ/m = 0.25 the simulations found none, and the theory
predicts about 0.04 vertices. So the threshold lives where n λ^m is of order one, which means
λ about n^(−1/m). That's a back-of-the-envelope argument; I haven't tested it yet."

**7. Same average degree, different fate (60 s).**
"Here all four curves have the same average degree, exactly 1, which for Erdős–Rényi is the
critical point. [click] With c = 0 we have hubs, and the largest component keeps about 40 % of the
vertices. With a larger shift there are no hubs, and the largest component shrinks as n grows.
[click] Funnily enough, the configuration-model rule ⟨k²⟩/⟨k⟩ > 2, the numbers on the curves,
gets the right side in all four cases, even though our graph is not a configuration model."

**8. Having friends is not enough (60 s).**
"Now perfect matchings, with no deletion at all, so everyone has at least two friends. For m = 2
and small shifts we never found a perfect matching, consistent with a result of Frieze and
coauthors for pure preferential attachment. [click] Here's why: many young vertices only know the
same few hubs. Three vertices that only know the same two hubs: one of them has to stay single.
[click] The shift spreads the edges out, so fewer vertices share the same hubs, and for m = 2 a
perfect matching appears around c ≈ 2 log n."

**9. Where does the matching fail? (60 s).**
"Every dot is one simulated network: on the x-axis the fraction of isolated vertices, on the y-axis
the fraction of vertices left unmatched. On the diagonal, the only unmatched vertices would be the
isolated ones, as in ER. With a large shift we sit just above the diagonal: isolated vertices plus
a little bit. [click] Add the small shifts and you get new regions: on the left, networks with
almost no isolated vertices that still can't be matched, which are the hubs from the last slide.
And at the top, anti-preferential deletion with c = 0 makes one giant star that holds almost all the
edges, so almost nobody can be matched."

**10. To sum up (40 s).**
"So: [click] forgetting edges makes the tail steeper and eventually kills the power law; [click]
with deletion there are always some isolated vertices, so to make them disappear the deletion rate
has to shrink with n, roughly like n^(−1/m); [click] and hubs keep the network connected but block
perfect matchings. [click] That's it. Merry Christmas! Any ideas, comments or proofs are the best
presents."

Backup slides: when the tail is a power law (phase diagram), the giant star (a = −1),
the simulation grid, and the formulas.

## Caveats to say if asked

- Sizes only up to n = 30 000; 5–10 replicates per setting.
- The mean field is not rigorous; the threshold n^(−1/m) is a first-moment heuristic and has not been
  simulated yet (no sweep with λ depending on n).
- The perfect-matching results without deletion are empirical; for c = 0, m = 2 they agree with Frieze,
  Pérez-Giménez, Prałat and Reiniger (arXiv:1610.07988).
