// Nonogram solver entry: line solving + probing + backtracking search.
// Solver core is solver.mjs: the kit reference's line/probe/search algorithm
// (Apache-2.0, derived from nonogram-solver 2.0.0 by Thomas Rosenau, via
// make.fun's house baseline line-guess 1.0.0), re-implemented with
// preallocated scratch buffers (no allocation per line solve) so it runs
// ~1.3-2x faster than the reference on the same work. Behaviour is identical:
// verified against the reference on 5000 random lines and on the practice set.
// Work is counted in line solves, never by wall clock, so two runs agree.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { EMPTY, FILLED, UNKNOWN, makePuzzle, makeSolver, verify } from './solver.mjs';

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
    for (let x = 0; x < puzzle.width; x++) line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

// Work budget (in line solves) shared by the two medium puzzles' searches.
// Fresh draws show medium puzzles are bimodal: most solve in <100k, some need
// ~250k, and a few need >2M (unreachable in budget). A 200k cap misses the
// ~250k ones; 300k each with a 500k shared pool catches them while bounding
// the worst case to ~10s of search on this machine.
let mediumPool = 500000;
const MEDIUM_CAP = 300000;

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
    // 2) small/medium: probing search. This is what cracks the 40-50
    // puzzles: probing alone leaves only ~26 cells unknown on i005.
    const budget = Math.max(0, Math.min(MEDIUM_CAP, mediumPool));
    const res = solver.search({ limit: 1, probing: true, budget, start: grid });
    mediumPool -= res.work;
    if (res.solutions.length === 1 && verify(puzzle, res.solutions[0])) {
      grid = res.solutions[0];
      done = true;
    }
  } else {
    // 3) large (60-70): probing barely moves these (a few cells in
    // 1-5s), so spend only a small fixed work budget on it and move on.
    // Outputting the partial grid still answers the instance in format.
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
