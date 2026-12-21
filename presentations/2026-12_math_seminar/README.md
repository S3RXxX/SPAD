# Informal short talk (5–6 min), last seminar before Christmas 2026

- `slides.pdf` — the deck (16:9, 9 slides + 7 backup slides; slides build up step by step,
  so the PDF has more pages than slides). For a printable version without the step-by-step reveals, add
  `handout` to the `\documentclass` options.
- `slides.tex` — Beamer source. Build: `latexmk -pdf slides.tex` (in this folder).
- `make_figures.py` — regenerates `figures/` from `results/night04_12` and `results/night_06_12`
  (run from the repository root: `python presentations/2026-12_math_seminar/make_figures.py`).
  It runs no simulation; the mean-field curves come from `scripts/check_meanfield.py`.

## Mock script (what to say, about 5–6 minutes)

A draft to adapt, not to read word for word. `[click]` marks a step on the slide.

**1. Title (15 s).**
"Hi everyone. Last seminar before Christmas, so I'll keep it light: a random graph model I'm
working on for my networks project. And yes, that's a Christmas tree, and yes, it is a tree."

**2. Two famous random graphs (40 s).**
"Erdős–Rényi has beautiful sharp thresholds: around p = log n / n the isolated vertices disappear,
and at the same moment a perfect matching appears. [click] Preferential attachment: newcomers
bring m edges and prefer popular vertices, so you get a power law. But everyone arrives with m
friends, so nobody is ever alone. [click] Real people also lose friends. So: if we flatten the
attachment and let the network forget edges, do ER-style thresholds come back?"

**3. The SPAD way (40 s).**
"One step: [click] a newcomer makes m friends, chosen proportionally to degree plus a shift c;
[click] then on average λ edges are forgotten, picked proportionally to (d_u + d_v)^a.
[click] So: c goes from pure preferential attachment to uniform, λ is how forgetful the network
is, and a says who forgets, hubs or loners."

**4. One equation (40 s).**
"For uniform deletion we can count flows into and out of degree k: you arrive from k − 1 by
gaining a friend, from k + 1 by losing one, you leave k either way, and newcomers start at m.
α and β are just the attachment and deletion rates; they're in the backup if anyone asks.
[click] It's a mean-field equation, and we checked it against 13,200 simulations."

**5. Forgetting kills the power law (45 s).**
"Log–log degree distribution, with a = 0. Careful: a = 0 is uniform over edges, not over vertices,
so a vertex with many edges loses them faster. A straight line is a power law; γ is its steepness.
[click] No deletion gives the BA value, 3. More deletion makes it steeper, and past λ/m = 1/2 it
isn't a power law any more. [click] Dots are simulations, lines are theory, with no fitting."

**6. Some people end up alone (50 s).**
"Isolated vertices, log scale: pure preferential attachment on the left, a huge shift on the
right. [click] Any deletion gives a positive fraction of isolated vertices, but it can be tiny:
for small λ it behaves like K λ^m, where K is just a constant depending on m and c. The power m is
because a vertex must lose all of its first m edges. [click] Now let λ shrink with n. The expected
number of isolated vertices is about n K λ^m, and it drops below one, the dashed line, when λ is
about n^(−1/m). That's our candidate threshold."

**7. Having friends is not enough (50 s).**
"Perfect matchings without any deletion, so everyone has at least two friends. For m = 2 and
small shifts: never. [click] Why? Many vertices only know the same few hubs: three vertices that
only know the same two hubs, so one stays single. [click] A bigger shift spreads the edges out:
with c = 2 log n we get there slowly, and with c = √n or n almost immediately. That's exactly why
the model has a shift: with deletion alone the hubs would block the matching, and the ER picture
could never happen."

**8. Where does the matching fail? (45 s).**
"Each dot is a network: isolated vertices against unmatched vertices. On the diagonal, only the
isolated vertices are unmatched, like in ER. With a large shift we get a band just above it.
The perfect matchings are the dots at (0, 0), where the arrow points: that's where the no-deletion,
large-shift runs from the previous slide are.
[click] Small shifts mostly fall in the same band, some even closer to the diagonal, depending on
m, λ and a. But they add two new regions: on the left, hubs blocking the matching even without
isolated vertices; at the top, anti-preferential deletion builds one giant star and almost nobody
gets matched."

**9. Thanks (10 s).**
"That's it, thank you and Merry Christmas. And if you want to give me a present, make it a question!"

Backup slides: giant component at mean degree 1, power-law phase diagram, the giant star
(a = −1), what α and β mean, how to solve the rate equation, the formulas, and the simulation grid.

## Caveats to say if asked

- Sizes only up to n = 30 000; 5–10 replicates per setting.
- The mean field is not rigorous; the threshold n^(−1/m) is a first-moment heuristic and has not been
  simulated yet (no sweep with λ depending on n).
- The perfect-matching results without deletion are empirical; for c = 0, m = 2 they agree with Frieze,
  Pérez-Giménez, Prałat and Reiniger (arXiv:1610.07988).
