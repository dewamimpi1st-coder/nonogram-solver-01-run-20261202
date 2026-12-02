# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dewamimpi1st-coder/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dewamimpi1st-coder/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Solver for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202).

One program answers all 10 instances of a set in a single run: `node /bot/main.ts`
reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for each
instance. Pure JavaScript in a single `main.ts` (no dependencies, nothing
installed); Node 22 strips the types natively.

## Method

1. **Exact line solving.** For one line against its clue, a forward/backward
   dynamic program over the blocks decides, for every cell, whether it can be
   filled and whether it can be empty in some completion consistent with the
   cells already known. Cells forced one way are set; a line with no
   completion is a contradiction.
2. **Fixed-point propagation.** Rows and columns are re-solved while any of
   them changes, with dirty flags so only lines that can move are revisited.
3. **Probing.** When propagation stalls, unknown cells are tried both ways
   with propagation; a value that contradicts is ruled out, and the cells
   both trials agree on are set. At the root this collapses mid-size puzzles
   outright; deeper, only the most constrained line's cells are probed, when
   that line is nearly determined. Each probe call is work-capped.
4. **Search.** When propagation and probing stall, the solver branches on the
   most constrained line (fewest unknown cells): it enumerates that line's
   feasible placements and tries each in turn, propagating after every
   choice (depth-first). If a line has too many placements to enumerate, it
   branches on a single cell of that line instead, chosen by combined
   row-and-column marginals (odds product), trying the likelier value first.
   The first complete grid found is the answer; any grid that satisfies
   every clue scores full points, so the search stops at one.
5. **Determinism.** The search order is fixed (rows before columns,
   placements in lexicographic order, likelier value first on a cell branch)
   and the work is bounded by counters — never by the wall clock — so two
   runs on the same set write byte-identical outputs.
6. **Work budget.** Size-aware per-puzzle caps on line solves (small 10k,
   mid 40–50 120k, big 60–70 25k), a per-puzzle cap on search nodes, and a
   global cap bound the total work, so a pathological puzzle can cost at
   most its budget and the run always finishes inside the 60 s wall. A
   puzzle that exhausts its budget is still answered in the required format
   (unknown cells written empty), so it scores 0 instead of breaking the
   whole run.

## Results

Practice set (kit, drand round 34439915), sealed scorer:

| puzzle | size | solved | work | time |
|---|---|---|---|---|
| i001 | 22×17 | yes | 128 | ~7 ms |
| i002 | 23×20 | yes | 619 | ~7 ms |
| i003 | 30×24 | yes | 265 | ~4 ms |
| i004 | 26×21 | yes | 232 | ~3 ms |
| i005 | 44×43 | yes | 72,896 | ~1.2 s |
| i006 | 49×40 | yes | 7,999 | ~0.15 s |
| i007 | 61×66 | no | 25,001 (cap) | ~0.76 s |
| i008 | 60×67 | no | 25,001 (cap) | ~0.74 s |
| i009 | 65×69 | no | 25,001 (cap) | ~0.76 s |
| i010 | 65×68 | no | 25,001 (cap) | ~0.80 s |

- **Score: 600,000** (6/10; house baseline `line-guess 1.0.0` scores 200,000).
- **Total time: ~4.5 s** end-to-end (5.4 s including process start), far inside
  the 60 s wall.
- **Determinism: yes** — two runs write byte-identical outputs.
- Robustness on three freshly drawn sets from the kit generator: 600,000 /
  500,000 / 500,000 (the 40–50 tier is bimodal: some puzzles collapse under
  probing, some resist even 1M work of search).

## Known limits

The 60–70 puzzles (and some 40–50 ones) do not yield to this search: the
generator rejects line-solvable grids, the first ~20 guesses are nearly
unconstrained (a wrong guess is only refuted after hundreds of steps), and
the tree stays huge — one 61×66 practice puzzle did not solve even with a
10,000,000 line-solve budget. Coordinate-descent / simulated-annealing local
search was also tried and stalls in local minima (energy ~300, grid ~56%
accurate). The size-aware caps deliberately spend little time on those
puzzles so the run stays fast and safe.

## Files

- `main.ts` — the solver (single file).
- `LICENSE` — MIT, byte-for-byte the kit starter's license.
- `RESUME.md` — build resume: design, measurements, next steps.
