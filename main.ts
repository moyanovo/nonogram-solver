// Nonogram solver entry: loopy belief propagation + decimation, finished by
// pure-JS CDCL SAT (direct 2/3-CNF order encoding). Wrong decimation fixes
// are recovered by a CDCL-verified downward scan over decimation levels.
// 100% deterministic: budgeted by propagations, fixed BP sweeps/thresholds,
// zero wall-clock or Math.random.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  EMPTY, FILLED, UNKNOWN,
  makePuzzle, lineSolve, verify, encodePuzzle, createCDCLSolver,
  bpDecimateLevels,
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
let propPool = 90_000_000;
const FIRST_SLICE = 5_000_000;
const ROUND_STEPS = [3_000_000, 5_000_000, 8_000_000, 12_000_000, 16_000_000, 24_000_000];
// Correction budgets.
const CHECK_CAP = 3_000_000; // first slice per level check
const CHECK_EXT = 5_000_000; // one resumable extension per indecisive check
const SCAN_CAP = 15_000_000; // total scan budget per puzzle
const PER_PUZZLE_CAP = 15_000_000; // total CDCL props per puzzle, all phases

const ids = readdirSync(I).sort();
const items = [];

// 1) Read all puzzles and run cheap DP line solving; write initial answers
// immediately so every instance is answered in format even on a timeout.
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const size = puzzle.width * puzzle.height;
  const grid = new Int8Array(size);
  const ls = lineSolve(puzzle, grid, 5000);
  const solved = ls.status === 'solved' && verify(puzzle, grid);
  items.push({ id, puzzle, size, grid, solved });
}

function writeSol(it) {
  mkdirSync(join(O, it.id), { recursive: true });
  writeFileSync(join(O, it.id, 'solution.txt'), gridText(it.puzzle, it.grid));
}
for (const it of items) writeSol(it);

// 2) BP-decimate every unsolved puzzle; keep per-level grids + final beliefs.
const entries = [];
for (const it of items) {
  if (it.solved) continue;
  const dec = bpDecimateLevels(it.puzzle, it.grid);
  if (dec.solved && verify(it.puzzle, it.grid)) {
    it.solved = true;
    writeSol(it);
    continue;
  }
  entries.push({
    it,
    levels: dec.levels,
    belief: dec.belief,
    level: dec.levels.length - 1,
    solver: null,
    prevProps: 0,
    spent: 0,
    dead: false,
    nVars: 0,
  });
}

function applyBeliefPhases(enc, e, grid) {
  if (!e.belief) return;
  const N = e.it.size;
  for (let i = 0; i < N; i++) {
    if (grid[i] === UNKNOWN) enc.initPhases[i] = e.belief[i] >= 0.5 ? 1 : 0;
  }
}

function modelToGrid(e, model) {
  const sol = new Int8Array(e.it.size);
  for (let i = 0; i < e.it.size; i++) sol[i] = model[i] === 1 ? FILLED : EMPTY;
  return sol;
}

function markSolved(e, model) {
  const sol = modelToGrid(e, model);
  if (!verify(e.it.puzzle, sol)) return false;
  e.it.grid = sol;
  e.it.solved = true;
  e.solver = null;
  writeSol(e.it);
  return true;
}

// Check one decimation level for satisfiability, with one resumable
// extension if the first slice is indecisive. Returns {status, props} and
// the model on sat. Charges the entry's spent budget and the global pool.
function checkLevel(e, level, scanLeft) {
  const grid = e.levels[level];
  const enc = encodePuzzle(e.it.puzzle, grid);
  if (!enc) return { status: 'unsat', props: 0, model: null };
  if (e.level > 0) applyBeliefPhases(enc, e, grid);
  const cdcl = createCDCLSolver(enc, CDCL_OPTS);
  const cap = Math.min(CHECK_CAP, scanLeft, propPool, PER_PUZZLE_CAP - e.spent);
  let res = cdcl.solve(cap);
  let props = res.propagations;
  if (res.status === 'budget' && props < CHECK_CAP + CHECK_EXT) {
    const ext = Math.min(CHECK_EXT, scanLeft - props, propPool - props, PER_PUZZLE_CAP - e.spent - props);
    if (ext > 0) {
      res = cdcl.solve(ext);
      props = res.propagations;
    }
  }
  e.spent += props;
  propPool -= props;
  return { status: res.status, props, model: res.status === 'sat' ? res.model : null };
}

// Recovery after an unsat proof at the current decimation level: scan levels
// downward from the top. Unsat proofs near the top are cheap (heavily
// decimated grids); the first sat level found yields a full solution.
// On abort (indecisive check or scan budget spent) fall back to the
// post-lineSolve grid (level 0).
function correct(e) {
  let scanProps = 0;
  for (let level = e.level - 1; level >= 1; level--) {
    if (scanProps >= SCAN_CAP || propPool <= 0 || e.spent >= PER_PUZZLE_CAP) break;
    const c = checkLevel(e, level, SCAN_CAP - scanProps);
    scanProps += c.props;
    if (c.status === 'sat') {
      if (markSolved(e, c.model)) return true;
      e.level = 0;
      e.solver = null;
      return false;
    }
    if (c.status !== 'unsat') break; // budget: indecisive, abort scan
  }
  e.level = 0;
  e.solver = null;
  return false;
}

// One CDCL attempt on the entry's current decimation level.
function attempt(e, budget) {
  if (e.it.solved || e.dead || propPool <= 0 || e.spent >= PER_PUZZLE_CAP) {
    if (e.spent >= PER_PUZZLE_CAP) e.dead = true;
    return;
  }
  if (!e.solver) {
    const grid = e.levels[e.level];
    const enc = encodePuzzle(e.it.puzzle, grid);
    if (!enc) { e.dead = true; return; }
    if (e.level > 0) applyBeliefPhases(enc, e, grid);
    e.solver = createCDCLSolver(enc, CDCL_OPTS);
    e.prevProps = 0;
    e.nVars = enc.nVars;
  }
  const slice = Math.min(budget, propPool, PER_PUZZLE_CAP - e.spent);
  const res = e.solver.solve(slice);
  const used = res.propagations - e.prevProps;
  e.prevProps = res.propagations;
  e.spent += used;
  propPool -= used;
  if (res.status === 'sat') {
    if (!markSolved(e, res.model)) e.dead = true;
  } else if (res.status === 'unsat') {
    e.solver = null;
    if (e.level > 0) correct(e);
    else e.dead = true;
  }
  // 'budget': keep the resumable solver for a later round.
}

// 3) First pass: one slice on each decimated grid, smallest puzzle first.
entries.sort((a, b) => a.it.size - b.it.size || (a.it.id < b.it.id ? -1 : a.it.id > b.it.id ? 1 : 0));
for (const e of entries) attempt(e, FIRST_SLICE);

// 4) Progressive resumable CDCL rounds on the rest (smallest nVars first).
entries.sort((a, b) => (a.nVars || 1e9) - (b.nVars || 1e9) || (a.it.id < b.it.id ? -1 : a.it.id > b.it.id ? 1 : 0));
let roundIdx = 0;
while (propPool > 0 && entries.some((e) => !e.it.solved && !e.dead)) {
  const step = ROUND_STEPS[Math.min(roundIdx, ROUND_STEPS.length - 1)];
  roundIdx++;
  for (const e of entries) {
    if (propPool <= 0) break;
    attempt(e, step);
  }
}

// 5) Final write of all solutions.
for (const it of items) writeSol(it);
