// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Written from scratch in this session. One program answers all 10 instances of
// a set in a single run: node /bot/main.ts reads /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt for each instance.
//
// Method
// ------
// 1. Exact line solving. For one line (a row or a column) against its clue, a
//    forward/backward dynamic program over the blocks decides, for every cell,
//    whether it can be filled and whether it can be empty in some completion
//    consistent with the cells already known. Cells forced one way are set;
//    a line with no completion is a contradiction. This is the standard exact
//    line solver, implemented here directly.
// 2. Fixed-point propagation. Rows and columns are re-solved while any of them
//    changes, with dirty flags so only lines that can move are revisited.
// 3. Probing. When propagation stalls, unknown cells are tried both ways
//    with propagation; a value that contradicts is ruled out, and the cells
//    both trials agree on are set. At the root this collapses mid-size
//    puzzles outright; deeper, only the most constrained line's cells are
//    probed, when that line is nearly determined. Each probe call is
//    work-capped.
// 4. Search. When propagation and probing stall, the solver branches on
//    the most constrained line (fewest unknown cells): it enumerates that
//    line's feasible placements and tries each in turn, propagating after
//    every choice (depth-first). If a line has too many placements to
//    enumerate, it branches on a single cell of that line instead. The
//    first complete grid found is the answer; any grid that satisfies
//    every clue scores full points, so the search stops at one.
// 5. Determinism. The search order is fixed (rows before columns, placements
//    in lexicographic order, filled before empty on a cell branch) and the
//    work is bounded by counters — never by the wall clock — so two runs on
//    the same set write byte-identical outputs.
// 6. Work budget. Size-aware per-puzzle caps on line solves (small 10k,
//    mid 40-50 120k, big 60-70 25k), a per-puzzle cap on search nodes, and
//    a global cap on line solves bound the total work, so a pathological
//    puzzle can cost at most its budget and the run always finishes inside
//    the 60 s wall. The root probe gets 80% of the puzzle's cap — it is
//    what collapses solvable mid-size puzzles — leaving 20% for search.
//    A puzzle that exhausts its budget is still answered in the required
//    format (unknown cells written empty), so it scores 0 instead of
//    breaking the whole run.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work caps. Size-aware, calibrated on the practice set plus three freshly
// drawn sets (see RESUME.md): small puzzles solve in under 1k work; mid
// puzzles (40-50) that are solvable need up to ~75k, while the intractable
// ones fail even at 1M, so a mid cap of 120k catches the solvable ones
// without burning the run on the hopeless ones; big puzzles (60-70) fail
// even at 10M, so they get only a brief try. The whole 10-puzzle set then
// stays far inside the 60 s wall on a 1-CPU grader, leaving room for a
// harder final draw.
//   side <= 30 -> 10k, 31-50 -> 120k, >= 51 -> 25k.
const MAX_LINE_SOLVES_TOTAL = 600000;
const MAX_SEARCH_NODES_PER_PUZZLE = 50000;
const MAX_PLACEMENTS_PER_LINE = 512;

// Probing caps. A probe trials cells both ways with propagation; it is
// work-capped per call so a probe that finds nothing cannot eat the
// puzzle's whole budget. The root probe gets 80% of the puzzle's cap —
// it is what collapses solvable mid puzzles — leaving 20% for search.
const PROBE_LINE_MAX_UNKNOWN = 30;
const PROBE_LINE_WORK_CAP = 5000;
const PROBE_ROOT_MAX_UNKNOWN = 2500;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving (one line against its clue)
// ---------------------------------------------------------------------------
//
// Scratch buffers, allocated once per puzzle and reused for every line solve:
//   fwd[j * (L + 1) + i]: blocks 0..j-1 fit inside cells [0, i)
//   bwd[j * (L + 2) + i]: blocks j..k-1 fit inside cells [i, L)
//   prefE[i] / prefF[i]: EMPTY / FILLED counts inside cells [0, i)
class LineSolver {
  constructor(maxLen) {
    this.fwd = new Uint8Array((maxLen + 2) * (maxLen + 2));
    this.bwd = new Uint8Array((maxLen + 2) * (maxLen + 3));
    this.prefE = new Int32Array(maxLen + 1);
    this.prefF = new Int32Array(maxLen + 1);
    this.fillMark = new Int32Array(maxLen + 2);
    this.canEmpty = new Uint8Array(maxLen);
    this.fwdC = new Float64Array((maxLen + 2) * (maxLen + 2));
    this.bwdC = new Float64Array((maxLen + 2) * (maxLen + 3));
    this.fillDiff = new Float64Array(maxLen + 2);
    this.marginals = new Float64Array(maxLen);
  }

  // Solves `line` (length L, values UNKNOWN/FILLED/EMPTY) against `clue`
  // (block lengths). Writes the forced cells into `out` (same length as the
  // line; cells forced neither way keep their input value). Returns false
  // when no completion of the line fits the clue.
  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, prefE, prefF, fillMark, canEmpty } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    // The DP loops below never write fwd[j][0] for j >= 1 or bwd[j][L] for
    // j < k (both are 0 by definition), so clear the used ranges first: a
    // reused solver must not read a previous line's leftovers there.
    fwd.subarray(0, (k + 1) * W1).fill(0);
    bwd.subarray(0, (k + 1) * W2).fill(0);
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
    const noFilled = (a, b) => prefF[b] - prefF[a] === 0;

    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const canFill = run > 0;
      const canE = canEmpty[c] === 1;
      if (!canFill && !canE) return false;
      if (line[c] === FILLED || line[c] === EMPTY) {
        out[c] = line[c];
      } else {
        out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
      }
    }
    return true;
  }

  // Counting version of the line DP: how many completions the line has,
  // and for every cell the fraction of completions that fill it. Used only
  // to choose what to branch on — never to decide correctness — so float
  // rounding here can only slow the search, never break it.
  // Returns {count, marginals} with marginals a Float64Array view of length
  // L (valid until the next analyze call), or {count: 0} when the line has
  // no completion at all.
  analyze(line, clue) {
    const L = line.length;
    const k = clue.length;
    const { fwdC, bwdC, prefE, prefF, fillDiff, marginals } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    fwdC.subarray(0, (k + 1) * W1).fill(0);
    bwdC.subarray(0, (k + 1) * W2).fill(0);
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
    const noFilled = (a, b) => prefF[b] - prefF[a] === 0;

    for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          n += j === 1 ? fwdC[s] : s >= 1 && line[s - 1] !== FILLED ? fwdC[prev + s - 1] : 0;
        }
        fwdC[base + i] = n;
      }
    }
    const total = fwdC[k * W1 + L];
    if (total === 0) return { count: 0, marginals: null };

    for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let n = line[i] !== FILLED ? bwdC[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          n += j === k - 1 ? bwdC[k * W2 + e] : e < L && line[e] !== FILLED ? bwdC[next + e + 1] : 0;
        }
        bwdC[base + i] = n;
      }
    }

    fillDiff.subarray(0, L + 1).fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwdC[s] : s >= 1 && line[s - 1] !== FILLED ? fwdC[prev + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwdC[k * W2 + e] : e < L && line[e] !== FILLED ? bwdC[next + e + 1] : 0;
        if (right === 0) continue;
        const w = left * right;
        fillDiff[s] += w;
        fillDiff[e] -= w;
      }
    }
    let acc = 0;
    for (let c = 0; c < L; c++) {
      acc += fillDiff[c];
      marginals[c] = acc / total;
    }
    return { count: total, marginals };
  }
}

// ---------------------------------------------------------------------------
// Fixed-point propagation over the whole grid
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.ls = new LineSolver(Math.max(this.W, this.H));
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.dRow = new Uint8Array(this.H);
    this.dCol = new Uint8Array(this.W);
    this.pRow = new Uint8Array(this.H);
    this.pCol = new Uint8Array(this.W);
    this.work = 0; // line solves spent on this puzzle
    this.nodes = 0; // search nodes spent on this puzzle
    this.outOfWork = false;
    // Size-aware per-puzzle work cap (see the cap comment above).
    const side = Math.max(this.W, this.H);
    this.perPuzzleCap = side <= 30 ? 10000 : side <= 50 ? 120000 : 25000;
    this.rootProbeCap = Math.floor(this.perPuzzleCap * 0.8);
  }

  // Line-solve to a fixed point on `grid` (changed in place), starting from
  // the dirty lines given. A line is re-solved only when one of its cells
  // changed, so a search node that sets one line costs a few line solves
  // instead of a whole pass over the grid.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, rowDirty, colDirty) {
    const { W, H, p } = this;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.spend()) return 'budget';
        if (!this.ls.solve(this.rowBuf, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.spend()) return 'budget';
        if (!this.ls.solve(this.colBuf, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // One unit of work. Returns false when the puzzle's work cap is hit.
  spend() {
    this.work++;
    if (this.work > this.perPuzzleCap || Solver.totalWork >= MAX_LINE_SOLVES_TOTAL) {
      this.outOfWork = true;
      return false;
    }
    Solver.totalWork++;
    return true;
  }

  verify(grid) {
    const { W, H, p } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClueOf(grid, y * W, W, 1), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(lineClueOf(grid, x, H, W), p.cols[x])) return false;
    }
    return true;
  }

  // The line with the fewest unknown cells (> 0), rows first, then columns.
  // Returns {kind: 'row'|'col', index, unknowns}.
  pickLine(grid) {
    const { W, H } = this;
    let best = null;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { kind: 'row', index: y, unknowns: n };
        if (n === 1) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { kind: 'col', index: x, unknowns: n };
        if (n === 1) return best;
      }
    }
    return best;
  }

  // All assignments of one line consistent with its clue and the cells
  // already known, in lexicographic order (EMPTY before FILLED at the first
  // differing cell, so the search is deterministic). Returns null when the
  // count passes the cap.
  placementsOf(line, clue) {
    const L = line.length;
    const k = clue.length;
    const out = [];
    const cur = new Int8Array(L).fill(EMPTY);
    const place = (j, pos) => {
      if (out.length > MAX_PLACEMENTS_PER_LINE) return false;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
        out.push(cur.slice());
        return true;
      }
      const len = clue[j];
      // Latest start: leave room for the remaining blocks plus separators.
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
      const last = L - len - rest;
      for (let s = pos; s <= last; s++) {
        // Cells before s must be empty-compatible; the block must not cover
        // a known EMPTY; the separator after the block (if any) must not
        // cover a known FILLED.
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break; // a FILLED cell before s can never be skipped
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        if (j < k - 1 && line[s + len] === FILLED) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        if (j < k - 1) cur[s + len] = EMPTY;
        if (!place(j + 1, s + len + 1)) return false;
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      }
      return true;
    };
    place(0, 0);
    return out.length > MAX_PLACEMENTS_PER_LINE ? null : out;
  }

  // One trial: `grid` with `cell` set to `value`, propagated from that
  // cell's row and column. Returns {status, grid}.
  trial(grid, cell, value) {
    const { W } = this;
    const g = grid.slice();
    g[cell] = value;
    this.dRow.fill(0);
    this.dCol.fill(0);
    this.dRow[(cell / W) | 0] = 1;
    this.dCol[cell % W] = 1;
    const status = this.propagate(g, this.dRow, this.dCol);
    return { status, grid: g };
  }

  // Probing on `grid` (changed in place): trial unknown cells both ways.
  // A value that contradicts is ruled out; the cells both trials agree on
  // are set. Which cells are probed depends on the node: at the root, every
  // unknown cell when the grid is not too open (a full probe collapses
  // mid-size puzzles); deeper, only the cells of the most constrained line,
  // when that line is nearly determined (then probing is cheap and usually
  // fixes cells). Each call is work-capped, so a probe that finds nothing
  // costs at most its cap. Returns {status, grid?} with status 'solved'
  // (grid holds the solution), 'contradiction', 'budget' or 'stuck'.
  probe(grid, depth) {
    const { W, H } = this;
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) return { status: 'stuck' };
    const startWork = this.work;
    let cells;
    let workCap;
    if (depth === 0 && unknowns <= PROBE_ROOT_MAX_UNKNOWN) {
      cells = null; // every unknown cell, row-major
      workCap = this.rootProbeCap;
    } else {
      const pick = this.pickLine(grid);
      if (!pick || pick.unknowns > PROBE_LINE_MAX_UNKNOWN) return { status: 'stuck' };
      cells = [];
      if (pick.kind === 'row') {
        const y = pick.index;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      } else {
        const x = pick.index;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      }
      workCap = PROBE_LINE_WORK_CAP;
    }
    this.pRow.fill(0);
    this.pCol.fill(0);
    for (let pass = 0; pass < 100; pass++) {
      let changed = false;
      const list = cells ?? null;
      const n = list === null ? grid.length : list.length;
      for (let t = 0; t < n; t++) {
        const cell = list === null ? t : list[t];
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - startWork > workCap) return { status: 'stuck' };
        if (this.outOfWork) return { status: 'budget' };
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') return { status: 'solved', grid: a.grid };
        if (this.outOfWork) return { status: 'budget' };
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') return { status: 'solved', grid: b.grid };
        if (this.outOfWork) return { status: 'budget' };
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return { status: 'contradiction' };
        }
        if (a.status === 'contradiction' || b.status === 'contradiction') {
          // Adopt the surviving trial's whole grid: it is already
          // propagated to a fixed point, so this takes every cell the
          // trial settled, not just the probed one.
          grid.set(a.status === 'contradiction' ? b.grid : a.grid);
          changed = true;
          continue;
        }
        // Both trials consistent: fix every cell the two trials agree on,
        // then propagate the fixes before the next trial.
        let fixed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            this.pRow[(i / W) | 0] = 1;
            this.pCol[i % W] = 1;
            fixed = true;
          }
        }
        if (fixed) {
          changed = true;
          const st = this.propagate(grid, this.pRow, this.pCol);
          if (st === 'solved') return { status: 'solved', grid };
          if (st === 'contradiction') return { status: 'contradiction' };
          if (st === 'budget' || this.outOfWork) return { status: 'budget' };
          this.pRow.fill(0);
          this.pCol.fill(0);
        }
      }
      if (!changed) return { status: 'stuck' };
      if (this.work - startWork > workCap) return { status: 'stuck' };
    }
    return { status: 'stuck' };
  }

  // Depth-first search from `grid` (changed in place by propagation),
  // starting from the dirty lines given. Returns a solved grid, or null
  // when the budget is spent or the tree is exhausted without a solution.
  search(grid, rowDirty, colDirty, depth = 0) {
    if (this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE || this.outOfWork) return null;
    this.nodes++;
    const status = this.propagate(grid, rowDirty, colDirty);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    // Probe before branching: trial cells both ways and fix what the
    // trials rule out. This is what turns a loose puzzle's search from
    // thrashing into progress — a branch on a cell neither trial refutes
    // is a guess in the dark.
    const pr = this.probe(grid, depth);
    if (pr.status === 'solved') return pr.grid;
    if (pr.status !== 'stuck') return null;
    const pick = this.pickLine(grid);
    if (!pick) return null;
    const { W, H } = this;
    if (pick.kind === 'row') {
      const y = pick.index;
      const line = grid.subarray(y * W, (y + 1) * W);
      const placements = this.placementsCapped(line, this.p.rows[y]);
      if (placements !== null) {
        for (const pl of placements) {
          const g = grid.slice();
          g.set(pl, y * W);
          // Only the columns crossing a changed cell can move.
          this.dRow.fill(0);
          this.dCol.fill(0);
          for (let x = 0; x < W; x++) if (pl[x] !== line[x]) this.dCol[x] = 1;
          const solved = this.search(g, this.dRow, this.dCol, depth + 1);
          if (solved) return solved;
          if (this.outOfWork || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return null;
        }
        return null;
      }
      // Too many placements: branch on the line's most confident cell by
      // combined row-and-column marginals, trying the likelier value first.
      return this.branchCell(grid, this.branchCellCombined(grid, pick), depth);
    }
    const x = pick.index;
    const line = new Int8Array(H);
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    const placements = this.placementsCapped(line, this.p.cols[x]);
    if (placements !== null) {
      for (const pl of placements) {
        const g = grid.slice();
        for (let y = 0; y < H; y++) g[y * W + x] = pl[y];
        this.dRow.fill(0);
        this.dCol.fill(0);
        for (let y = 0; y < H; y++) if (pl[y] !== line[y]) this.dRow[y] = 1;
        const solved = this.search(g, this.dRow, this.dCol, depth + 1);
        if (solved) return solved;
        if (this.outOfWork || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return null;
      }
      return null;
    }
    // Too many placements: branch on the line's most confident cell by
    // combined row-and-column marginals, trying the likelier value first.
    return this.branchCell(grid, this.branchCellCombined(grid, pick), depth);
  }

  lineOf(grid, cand) {
    if (cand.kind === 'row') {
      return grid.subarray(cand.index * this.W, (cand.index + 1) * this.W);
    }
    const line = new Int8Array(this.H);
    for (let y = 0; y < this.H; y++) line[y] = grid[y * this.W + cand.index];
    return line;
  }

  // One unit of work for a counting-DP analysis: an analyze costs about
  // as much as a line solve, so it counts the same way and the work caps
  // bound the real time, not just the line solves.
  noteAnalyze() {
    this.work++;
    Solver.totalWork++;
    if (this.work > this.perPuzzleCap || Solver.totalWork >= MAX_LINE_SOLVES_TOTAL) {
      this.outOfWork = true;
    }
  }

  // The branch cell of a line by combined marginals: each unknown cell's
  // fill fraction in its row and in its column are combined (odds product,
  // prior one half — the row and column clues are the only evidence), and
  // the cell whose combined fraction is furthest from a half is branched
  // on, trying the likelier value first. On the practice set's big puzzles
  // the combined fraction's majority value matches the planted grid about
  // two thirds of the time, and over five sixths on the cells it is most
  // sure about — far better than a coin flip, so the search guesses right
  // far more often. Returns {cell, first}.
  branchCellCombined(grid, pick) {
    const { W, H } = this;
    const line = this.lineOf(grid, pick);
    const clue = pick.kind === 'row' ? this.p.rows[pick.index] : this.p.cols[pick.index];
    const own = this.ls.analyze(line, clue);
    this.noteAnalyze();
    const ownMarginals = own.marginals ? Float64Array.from(own.marginals.subarray(0, line.length)) : null;
    let best = null;
    let bestD = -1;
    let bestM = 0.5;
    const combine = (a, b) => {
      if (a <= 0) return 0;
      if (a >= 1) return 1;
      if (b <= 0) return 0;
      if (b >= 1) return 1;
      const odds = (a / (1 - a)) * (b / (1 - b));
      return odds / (1 + odds);
    };
    if (pick.kind === 'row') {
      const y = pick.index;
      for (let x = 0; x < W; x++) {
        if (line[x] !== UNKNOWN) continue;
        const colLine = new Int8Array(H);
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid[yy * W + x];
        const cm = this.ls.analyze(colLine, this.p.cols[x]);
        this.noteAnalyze();
        if (this.outOfWork) break;
        const m = combine(ownMarginals ? ownMarginals[x] : 0.5, cm.marginals ? cm.marginals[y] : 0.5);
        const d = Math.abs(m - 0.5);
        if (d > bestD) {
          bestD = d;
          bestM = m;
          best = y * W + x;
        }
      }
    } else {
      const x = pick.index;
      for (let y = 0; y < H; y++) {
        if (line[y] !== UNKNOWN) continue;
        const rowLine = grid.subarray(y * W, (y + 1) * W);
        const rm = this.ls.analyze(rowLine, this.p.rows[y]);
        this.noteAnalyze();
        if (this.outOfWork) break;
        const m = combine(rm.marginals ? rm.marginals[x] : 0.5, ownMarginals ? ownMarginals[y] : 0.5);
        const d = Math.abs(m - 0.5);
        if (d > bestD) {
          bestD = d;
          bestM = m;
          best = y * W + x;
        }
      }
    }
    if (best === null || best === undefined) {
      best = pick.kind === 'row' ? pick.index * W + firstUnknown(line) : firstUnknown(line) * W + pick.index;
    }
    return { cell: best, first: bestM >= 0.5 ? FILLED : EMPTY };
  }

  // A line's placements, but only when there are few of them: the counting
  // DP says first how many there are, so a loose line never pays the cost
  // of enumerating hundreds of placements it will not use. Returns null
  // when the count passes the cap.
  placementsCapped(line, clue) {
    const counted = this.ls.analyze(line, clue).count > MAX_PLACEMENTS_PER_LINE;
    this.noteAnalyze();
    if (counted) return null;
    return this.placementsOf(line, clue);
  }

  branchCell(grid, choice, depth = 0) {
    const { cell, first } = choice;
    const second = first === FILLED ? EMPTY : FILLED;
    const { W } = this;
    for (const v of [first, second]) {
      const g = grid.slice();
      g[cell] = v;
      this.dRow.fill(0);
      this.dCol.fill(0);
      this.dRow[(cell / W) | 0] = 1;
      this.dCol[cell % W] = 1;
      const solved = this.search(g, this.dRow, this.dCol, depth + 1);
      if (solved) return solved;
      if (this.outOfWork || this.nodes >= MAX_SEARCH_NODES_PER_PUZZLE) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const rowDirty = new Uint8Array(this.H).fill(1);
    const colDirty = new Uint8Array(this.W).fill(1);
    const solved = this.search(grid, rowDirty, colDirty);
    return { grid: solved ?? grid, solved: solved !== null, work: this.work, nodes: this.nodes };
  }
}

// Shared across puzzles in one run: the global work cap.
Solver.totalWork = 0;

function firstUnknown(line) {
  for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) return i;
  return -1;
}

// Block lengths of a line read out of a flat grid.
function lineClueOf(grid, start, count, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < count; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const { grid } = solver.solve();
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
