// Nonogram solver entry: DP line solver + direct 2/3-CNF order encoding
// + pure-JS CDCL SAT solver with progressive propagation budgeting.
// 100% deterministic: budgeted by propagations, zero wall-clock or Math.random.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  EMPTY, FILLED, UNKNOWN,
  makePuzzle, lineSolve, verify, encodePuzzle, createCDCLSolver
} from './solver.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function readPuzzle(text) {
  const t = text.replace(/\r/g, '').trimEnd().split('\n');
  const [w, h] = t[0].trim().split(/\s+/).map(Number);
  const rows = [];
  for (let i = 0; i < h; i++) {
    const s = (t[1 + i] || '').trim();
    rows.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  const cols = [];
  for (let j = 0; j < w; j++) {
    const s = (t[1 + h + j] || '').trim();
    cols.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  return makePuzzle(w, h, rows, cols);
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[base + x] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}


function writeSol(it) {
  mkdirSync(join(O, it.id), { recursive: true });
  writeFileSync(join(O, it.id, 'solution.txt'), gridText(it.puzzle, it.grid));
}

const CDCL_OPTS = {
  varDecay: 0.88,
  clauseDecay: 0.999,
  restartMode: 'glucose',
  glucoseMinConfl: 50,
  glucoseRatio: 0.8,
  rephaseInterval: 5000,
  cellActBoost: 1.0,
  minimize: true,
  glucoseBump: true,
};

// Total propagation budget across all 10 puzzles (deterministic work metric).
// Measured ~2.2-2.6M props/sec on 60-70 puzzles -> 90M props runs in ~35-42s.
let propPool = 90_000_000;
const MEDIUM_CAP = 15_000_000;
const ROUND_STEPS = [3_000_000, 5_000_000, 8_000_000, 12_000_000, 16_000_000, 24_000_000];

const ids = readdirSync(I).sort();
const items = [];

// 1) Read all puzzles and run cheap DP line solving
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const size = puzzle.width * puzzle.height;
  const grid = new Int8Array(size);
  const ls = lineSolve(puzzle, grid, 5000);
  const solved = ls.status === 'solved' && verify(puzzle, grid);
  items.push({ id, puzzle, size, grid, solved });
}
for (const it of items) writeSol(it);

// 2) Solve remaining small/medium puzzles (size <= 2500), smallest first
const mediumQueue = items
  .filter((it) => !it.solved && it.size <= 2500)
  .sort((a, b) => a.size - b.size || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

for (const it of mediumQueue) {
  if (propPool <= 0) break;
  const enc = encodePuzzle(it.puzzle, it.grid);
  if (!enc) continue;
  const cdcl = createCDCLSolver(enc, CDCL_OPTS);
  const budget = Math.min(MEDIUM_CAP, propPool);
  const res = cdcl.solve(budget);
  propPool -= res.propagations;
  if (res.status === 'sat') {
    const sol = new Int8Array(it.size);
    for (let i = 0; i < it.size; i++) sol[i] = res.model[i] === 1 ? FILLED : EMPTY;
    if (verify(it.puzzle, sol)) {
      it.grid = sol;
      it.solved = true;
      writeSol(it);
    }
  }
}

// 3) Progressive resumable CDCL rounds on remaining large puzzles (smallest nVars first)
const largeQueue = [];
for (const it of items) {
  if (it.solved) continue;
  const enc = encodePuzzle(it.puzzle, it.grid);
  if (!enc) continue;
  largeQueue.push({ it, nVars: enc.nVars, cdcl: createCDCLSolver(enc, CDCL_OPTS), prevProps: 0 });
}
largeQueue.sort((a, b) => a.nVars - b.nVars || (a.it.id < b.it.id ? -1 : a.it.id > b.it.id ? 1 : 0));

let roundIdx = 0;
while (propPool > 0 && largeQueue.some((e) => !e.it.solved && !e.dead)) {
  const step = ROUND_STEPS[Math.min(roundIdx, ROUND_STEPS.length - 1)];
  roundIdx++;
  for (const entry of largeQueue) {
    if (propPool <= 0) break;
    if (entry.it.solved || entry.dead) continue;
    const budget = Math.min(step, propPool);
    const res = entry.cdcl.solve(budget);
    const used = res.propagations - entry.prevProps;
    entry.prevProps = res.propagations;
    propPool -= used;
    if (res.status === 'sat') {
      const sol = new Int8Array(entry.it.size);
      for (let i = 0; i < entry.it.size; i++) sol[i] = res.model[i] === 1 ? FILLED : EMPTY;
      if (verify(entry.it.puzzle, sol)) {
        entry.it.grid = sol;
        entry.it.solved = true;
        writeSol(entry.it);
      } else {
        entry.dead = true;
      }
      entry.cdcl = null;
    } else if (res.status === 'unsat') {
      entry.dead = true;
      entry.cdcl = null;
    }
  }
}

// 4) Write solutions in sorted instance order
for (const it of items) {
  mkdirSync(join(O, it.id), { recursive: true });
  writeFileSync(join(O, it.id, 'solution.txt'), gridText(it.puzzle, it.grid));
}
