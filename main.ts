// Nonogram solver entry v2: line solving + probing search + CDCL fallback.
//
// Pipeline per puzzle:
//   1) lineSolve (cheap).
//   2) Small/medium (<=2500 cells): probing search (kit algorithm, fast
//      re-implementation). Shared pool 200k line solves, cap 150k each.
//   3) Mediums the search fails: a dependency-free MiniSat-style CDCL SAT
//      solver (cdcl.mjs, enc2 order encoding, ported from
//      FastNonogramSolver's sat.h) with phases seeded from line marginals
//      (marg.mjs). Shared pool 40k conflicts. This is what cracks the
//      "hard" 40-50 puzzles the search cannot finish (they need >2M line
//      solves but only ~35k CDCL conflicts).
//   4) Large (60-70): probing barely moves these, so only a small fixed
//      probe budget; output the partial grid in format.
// All budgets are work-based (line solves / conflicts), never wall clock,
// so two runs are byte-identical. No network at run time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { EMPTY, FILLED, UNKNOWN, makePuzzle, makeSolver, verify } from './solver.mjs';
import { solvePuzzle as cdclSolve } from './cdcl.mjs';
import { lineMarginals, makeScratch } from './marg.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function readPuzzle(text) {
  const t = text.replace(/\r/g, '').trimEnd().split('\n');
  const [w, h] = t[0].trim().split(/\s+/).map(Number);
  const rows = [];
  for (let i = 0; i < h; i++) {
    const s = (t[1 + i] || '').trim(); rows.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  const cols = [];
  for (let j = 0; j < w; j++) {
    const s = (t[1 + h + j] || '').trim(); cols.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  return makePuzzle(w, h, rows, cols);
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

// Phases for the CDCL from combined row/column line marginals on the
// partial grid, plus the known cells as unit clauses. Returns
// { known: Int8Array (0 unknown / 1 filled / 2 empty), phases: Uint8Array (index v+1) }.
function marginalPhases(puzzle, grid) {
  const W = puzzle.width, H = puzzle.height;
  const known = new Int8Array(W * H);
  for (let i = 0; i < grid.length; i++) known[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 2 : 0;
  const S = makeScratch(Math.max(W, H) + 2, 40);
  const buf = new Float64Array(Math.max(W, H));
  const colLine = new Int8Array(H);
  const rowP = new Float64Array(W * H), colP = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    lineMarginals(grid.subarray(y * W, (y + 1) * W), puzzle.rows[y], buf, S);
    for (let x = 0; x < W; x++) rowP[y * W + x] = buf[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
    lineMarginals(colLine, puzzle.cols[x], buf, S);
    for (let y = 0; y < H; y++) colP[y * W + x] = buf[y];
  }
  const phases = new Uint8Array(W * H + 1);
  for (let i = 0; i < W * H; i++) {
    const a = rowP[i], b = colP[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    const belief = den > 0 ? num / den : 0.5;
    phases[i + 1] = belief >= 0.5 ? 1 : 0;
  }
  return { known, phases };
}

// Work budgets (shared across the set; deterministic, no wall clock).
// Probe-search: mediums are bimodal in probe work (<=60k or >=250k), so
// a small pool catches the easy ones and the CDCL takes the rest.
// CDCL: per-medium cap stops one CDCL-hard medium (e.g. 43k conflicts)
// from eating the whole pool and starving an easy second medium (3k).
let mediumPool = 120000;      // probe-search line solves
const MEDIUM_CAP = 80000;     // per medium
let cdclPool = 25000;         // CDCL conflicts (shared)
const CDCL_CAP = 20000;       // per medium

for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const size = puzzle.width * puzzle.height;
  const solver = makeSolver(puzzle);
  let grid = new Int8Array(size);
  let done = false;
  // 1) line solving alone (cheap)
  const first = solver.lineSolve(grid, 5000);
  if (first.status === 'solved') {
    done = true;
  } else if (size <= 2500) {
    // 2) small/medium: probing search
    const budget = Math.max(0, Math.min(MEDIUM_CAP, mediumPool));
    const res = solver.search({ limit: 1, probing: true, budget, start: grid });
    mediumPool -= res.work;
    if (res.solutions.length === 1 && verify(puzzle, res.solutions[0])) {
      grid = res.solutions[0];
      done = true;
    } else if (cdclPool > 0) {
      // 3) CDCL fallback for mediums the search could not finish.
      // Per-medium cap: a CDCL-hard medium must not eat the whole pool.
      const { known, phases } = marginalPhases(puzzle, grid);
      const P = { w: puzzle.width, h: puzzle.height, rows: puzzle.rows, cols: puzzle.cols };
      const r = cdclSolve(P, known, Math.min(CDCL_CAP, cdclPool), phases);
      cdclPool -= r.conflicts;
      if (r.status === 'sat') {
        const g = new Int8Array(size);
        for (let i = 0; i < size; i++) g[i] = r.grid[i] === 1 ? FILLED : EMPTY;
        if (verify(puzzle, g)) { grid = g; done = true; }
      }
    }
  } else {
    // 4) large (60-70): probing barely moves these, spend only a small
    // fixed work budget and move on. Outputting the partial grid still
    // answers the instance in format.
    const pr = solver.probe(grid, 5000);
    if (pr.status === 'solved') done = true;
  }
  // If not solved, grid stays as the line-solved partial grid with
  // unknowns written as '.' (valid format, scores 0 for that instance).
  // `done` is only bookkeeping; the output is always written.
  void done;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
