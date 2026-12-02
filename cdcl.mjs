// cdcl.mjs — dependency-free CDCL SAT solver (MiniSat-style) + nonogram
// order encoding (enc2, ported from FastNonogramSolver's sat.h encodeLineOrder).
//
// Why: Kissat solves the practice 60-70 puzzles in 4-49s with 24k-364k
// conflicts, while the probing DFS needs >30k nodes / >150s and usually
// fails. The instances are CDCL-easy but DFS-hard. This is a compact
// MiniSat-class solver: watched literals, VSIDS, 1-UIP learning, Luby
// restarts, phase saving, learnt-clause reduction. Deterministic: no
// Math.random, no wall-clock use; the budget is a conflict count.
//
// Usage (CLI): node cdcl.mjs <puzzle.txt> [conflictBudget] [knownGridFile]
//   prints JSON {solved, conflicts, decisions, propagations, ms, ...}
// Exports: solvePuzzle(P, known, conflictBudget) -> {solved, grid, conflicts, ...}
//   P = {w, h, rows, cols}; known = Int8Array (0 unknown / 1 filled / 2 empty),
//   grid returned as Int8Array of 0/1 (filled=1) when solved.
import fs from 'node:fs';

// ---------- encoder (enc2) ----------
// Cell (r,c) is variable r*W+c+1, exactly as in nonosolve's encodePuzzle.
export function encodePuzzle(P, known) {
  const { w: W, h: H, rows, cols } = P;
  const N = W * H;
  const clauses = [];
  let nvars = N;
  const newVar = () => ++nvars;
  // add a clause given literals, dropping false (0 sentinel) and skipping
  // tautologies (a literal whose value is forced true). Here 0 is never a
  // real literal; we pass already-resolved arrays, so just filter 0.
  const add = (lits) => {
    const out = [];
    let taut = false;
    for (const x of lits) {
      if (x === 0) continue;
      if (x === 0x7fffffff) { taut = true; break; } // forced true
      if (x === -0x7fffffff) continue;              // forced false
      out.push(x);
    }
    if (!taut) clauses.push(out);
  };
  const TRUE = 0x7fffffff, FALSE = -0x7fffffff;
  const neg = (x) => (x === TRUE ? FALSE : x === FALSE ? TRUE : -x);
  // encode one line: n cells, clue c[0..k-1], cell vars xv[0..n-1]
  function encodeLine(n, clue, xv) {
    const k = clue.length;
    if (k === 0) { for (let i = 0; i < n; i++) add([-xv[i]]); return true; }
    const lo = new Int32Array(k), hi = new Int32Array(k);
    let pos = 0;
    for (let j = 0; j < k; j++) { lo[j] = pos; pos += clue[j] + 1; }
    pos = n;
    for (let j = k - 1; j >= 0; j--) { hi[j] = pos - clue[j]; pos = hi[j] - 1; }
    for (let j = 0; j < k; j++) if (lo[j] > hi[j]) return false;
    // Y[j][p] for p in [lo[j], hi[j]) — block j starts at or before p
    const Y = [];
    for (let j = 0; j < k; j++) {
      const row = new Int32Array(n + 1);
      for (let p = lo[j]; p < hi[j]; p++) row[p] = newVar();
      Y.push(row);
    }
    const ylit = (j, p) => (p < lo[j] ? FALSE : p >= hi[j] ? TRUE : Y[j][p]);
    for (let j = 0; j < k; j++)
      for (let p = lo[j]; p < hi[j]; p++) add([neg(ylit(j, p)), ylit(j, p + 1)]);
    for (let j = 0; j + 1 < k; j++)
      for (let p = lo[j + 1]; p <= hi[j + 1]; p++) add([neg(ylit(j + 1, p)), ylit(j, p - clue[j] - 1)]);
    const cov = Array.from({ length: n }, () => []);
    for (let j = 0; j < k; j++) {
      for (let i = lo[j]; i < hi[j] + clue[j]; i++) {
        const a = ylit(j, i), b = neg(ylit(j, i - clue[j]));
        const v = newVar();
        add([-v, a]); add([-v, b]); add([v, neg(a), neg(b)]);
        add([-v, xv[i]]);
        cov[i].push(v);
      }
    }
    for (let i = 0; i < n; i++) {
      const cl = [-xv[i]];
      for (const v of cov[i]) cl.push(v);
      add(cl);
    }
    return true;
  }
  const xv = new Int32Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) xv[x] = y * W + x + 1;
    if (!encodeLine(W, rows[y], xv)) return null;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) xv[y] = y * W + x + 1;
    if (!encodeLine(H, cols[x], xv)) return null;
  }
  if (known) for (let i = 0; i < N; i++) if (known[i] === 1) clauses.push([i + 1]); else if (known[i] === 2) clauses.push([-(i + 1)]);
  return { nvars, clauses };
}

// ---------- CDCL solver ----------
export function solveCNF(nvars, clausesIn, conflictBudget = Infinity, phases = null, activities = null) {
  const nClauses0 = clausesIn.length;
  // Clauses stored as Int32Array; first two literals are the watched ones.
  const clauses = clausesIn.map((c) => Int32Array.from(c));
  // Learnt-clause bookkeeping (resizable).
  let learntA = new Uint8Array(Math.max(1024, nClauses0 * 2));
  let clauseActA = new Float32Array(learntA.length);
  const growClauseArrays = (need) => {
    if (learntA.length >= need) return;
    const nn = Math.max(need, learntA.length * 2);
    const l2 = new Uint8Array(nn); l2.set(learntA); learntA = l2;
    const a2 = new Float32Array(nn); a2.set(clauseActA); clauseActA = a2;
  };
  const nVars = nvars;
  // watch lists: index for literal l: (abs(l) << 1) | (l < 0 ? 1 : 0)
  const widx = (l) => (Math.abs(l) << 1) | (l < 0 ? 1 : 0);
  const watches = Array.from({ length: (nVars + 1) * 2 }, () => []);
  for (let ci = 0; ci < clauses.length; ci++) {
    const c = clauses[ci];
    if (c.length === 0) return { status: 'unsat', conflicts: 0, decisions: 0, propagations: 0 };
    if (c.length === 1) { /* unit: handled by initial enqueue below */ }
    else { watches[widx(c[0])].push(ci); watches[widx(c[1])].push(ci); }
  }
  const assign = new Int8Array(nVars + 1); // 0 unassigned, 1 true, -1 false
  const level = new Int32Array(nVars + 1);
  const reason = new Int32Array(nVars + 1).fill(-1);
  const phase = new Uint8Array(nVars + 1); // phase saving: 1 = true
  if (phases) for (let v = 1; v <= nVars && v < phases.length; v++) phase[v] = phases[v] ? 1 : 0;
  const activity = new Float64Array(nVars + 1);
  if (activities) for (let v = 1; v <= nVars && v < activities.length; v++) activity[v] = activities[v];
  const trail = [];
  const trailLim = [];
  let qhead = 0;
  let conflicts = 0, decisions = 0, propagations = 0;
  let varInc = 1.0;
  const VAR_DECAY = 0.95, CLAUSE_DECAY = 0.999;
  let clauseInc = 1.0;
  const valueOf = (l) => { const a = assign[Math.abs(l)]; return a === 0 ? 0 : (l > 0 ? a : -a); }; // 1 true, -1 false, 0 unassigned
  const enqueue = (l, rsn) => {
    const v = Math.abs(l);
    assign[v] = l > 0 ? 1 : -1;
    level[v] = trailLim.length;
    reason[v] = rsn;
    phase[v] = l > 0 ? 1 : 0;
    trail.push(l);
  };
  // --- VSIDS indexed binary heap (max activity; ties -> smaller var) ---
  const heap = [];
  const heapPos = new Int32Array(nVars + 1).fill(-1);
  const heapBetter = (a, b) => activity[a] > activity[b] || (activity[a] === activity[b] && a < b);
  const heapSwap = (i, j) => { const t = heap[i]; heap[i] = heap[j]; heap[j] = t; heapPos[heap[i]] = i; heapPos[heap[j]] = j; };
  const heapUp = (i) => { while (i > 0) { const p = (i - 1) >> 1; if (heapBetter(heap[i], heap[p])) { heapSwap(i, p); i = p; } else break; } };
  const heapDown = (i) => { for (;;) { let m = i; const l = i * 2 + 1, r = l + 1; if (l < heap.length && heapBetter(heap[l], heap[m])) m = l; if (r < heap.length && heapBetter(heap[r], heap[m])) m = r; if (m === i) break; heapSwap(i, m); i = m; } };
  const heapPush = (v) => { if (heapPos[v] >= 0) return; heapPos[v] = heap.length; heap.push(v); heapUp(heap.length - 1); };
  const heapPop = () => {
    if (heap.length === 0) return -1;
    const top = heap[0];
    heapPos[top] = -1;
    const last = heap.pop();
    if (heap.length > 0) { heap[0] = last; heapPos[last] = 0; heapDown(0); }
    return top;
  };
  const heapBump = (v) => { const i = heapPos[v]; if (i >= 0) heapUp(i); };
  for (let v = 1; v <= nVars; v++) heapPush(v);
  const bumpVar = (v) => {
    activity[v] += varInc;
    if (activity[v] > 1e100) { for (let i = 1; i <= nVars; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
    heapBump(v);
  };
  const bumpClause = (ci) => {
    clauseActA[ci] += clauseInc;
    if (clauseActA[ci] > 1e20) { for (let i = 0; i < clauses.length; i++) clauseActA[i] *= 1e-20; clauseInc *= 1e-20; }
  };
  // --- propagation (two watched literals) ---
  // returns conflicting clause index or -1
  // Hot loop: valueOf is inlined (assign array read directly).
  const A = assign;
  function propagate() {
    while (qhead < trail.length) {
      const p = trail[qhead++]; // p is TRUE; -p just became false
      const ws = watches[widx(-p)];
      let i = 0, j = 0;
      while (i < ws.length) {
        const ci = ws[i];
        const c = clauses[ci];
        // ensure c[1] is the false literal -p
        if (c[0] === -p) { const t = c[0]; c[0] = c[1]; c[1] = t; }
        const first = c[0];
        const af = A[first < 0 ? -first : first];
        if (af !== 0 && (first > 0 ? af === 1 : af === -1)) { ws[j++] = ci; i++; continue; } // satisfied
        let found = -1;
        for (let k = 2; k < c.length; k++) {
          const lit = c[k], av = A[lit < 0 ? -lit : lit];
          // literal is not false  <=>  unassigned or true
          if (av === 0 || (lit > 0 ? av === 1 : av === -1)) { found = k; break; }
        }
        if (found !== -1) {
          c[1] = c[found]; c[found] = -p;
          watches[widx(c[1])].push(ci);
          i++;
          continue;
        }
        ws[j++] = ci;
        propagations++;
        if (af !== 0 && (first > 0 ? af === -1 : af === 1)) {
          // Conflict: keep the unprocessed remainder of the watch list
          // (MiniSat copies it); otherwise those clauses would be scanned
          // twice later and could enqueue a literal twice.
          i++; // current clause already kept at ws[j-1]
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return ci;
        }
        enqueue(first, ci); // unit
        i++;
      }
      ws.length = j;
    }
    return -1;
  }
  // --- conflict analysis (1-UIP, MiniSat) ---
  const seen = new Uint8Array(nVars + 1);
  function analyze(confl) {
    const learntCl = [0]; // placeholder for asserting literal
    let backLevel = 0;
    let pathC = 0;
    let p = 0; // literal (0 = none)
    let c = confl;
    let idx = trail.length - 1;
    for (;;) {
      const cl = clauses[c];
      const start = p === 0 ? 0 : 1;
      for (let j = start; j < cl.length; j++) {
        const q = cl[j];
        const v = Math.abs(q);
        if (seen[v] || level[v] === 0) continue;
        seen[v] = 1;
        bumpVar(v);
        if (level[v] >= trailLim.length) pathC++;
        else { learntCl.push(q); if (level[v] > backLevel) backLevel = level[v]; }
      }
      // select next literal on the trail (current level, seen)
      let t;
      do { t = trail[idx--]; } while (!seen[Math.abs(t)]);
      p = t;
      c = reason[Math.abs(p)];
      seen[Math.abs(p)] = 0;
      if (--pathC <= 0) break;
    }
    learntCl[0] = -p;
    // Clear the seen flags left set on the learnt clause's literals
    // (vars at levels below the current one were marked but never resolved
    // in the loop above; leaving them set would corrupt the next analysis).
    for (const q of learntCl) seen[Math.abs(q)] = 0;
    return { learnt: learntCl, backLevel };
  }
  function cancelTo(lv) {
    while (trailLim.length > lv) {
      const start = trailLim.pop();
      for (let i = trail.length - 1; i >= start; i--) {
        const v = Math.abs(trail[i]);
        assign[v] = 0; reason[v] = -1;
        if (heapPos[v] < 0) heapPush(v);
      }
      trail.length = start;
    }
    if (qhead > trail.length) qhead = trail.length;
  }
  // --- clause database reduction (at restarts) ---
  // Only runs once the learnt DB is big; removing half the lowest-activity
  // learnt clauses each time keeps propagation lists short.
  function reduceDB() {
    if (clauses.length - nClauses0 < 8000) return;
    // remove half of the learnt clauses with lowest activity, never locked ones
    const locked = new Set();
    for (let v = 1; v <= nVars; v++) if (reason[v] >= 0) locked.add(reason[v]);
    const cands = [];
    for (let ci = nClauses0; ci < clauses.length; ci++) {
      if (clauses[ci] === null || locked.has(ci) || clauses[ci].length <= 2) continue;
      cands.push(ci);
    }
    cands.sort((a, b) => clauseActA[a] - clauseActA[b]);
    const remove = cands.slice(0, (cands.length / 2) | 0);
    if (remove.length === 0) return;
    const remSet = new Set(remove);
    // drop them from watch lists (lazy: mark null, skip in propagate)
    for (const ci of remove) clauses[ci] = null;
    for (let w = 0; w < watches.length; w++) {
      const ws = watches[w];
      if (ws.length === 0) continue;
      let j = 0;
      for (let i = 0; i < ws.length; i++) if (!remSet.has(ws[i])) ws[j++] = ws[i];
      ws.length = j;
    }
    // compact clause storage occasionally (keep indices stable otherwise)
  }
  // --- initial units ---
  for (let ci = 0; ci < nClauses0; ci++) {
    const c = clauses[ci];
    if (c.length === 1) {
      if (valueOf(c[0]) === -1) return { status: 'unsat', conflicts: 0, decisions: 0, propagations: 0 };
      if (valueOf(c[0]) === 0) enqueue(c[0], -1);
    }
  }
  // remove assigned vars from heap lazily (pop checks assign)
  const luby = (i) => {
    let size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    while (size - 1 !== i) { size = (size - 1) >> 1; seq--; i = i % size; }
    return 1 << seq;
  };
  let conflictsSinceRestart = 0, restartIdx = 0, restartLimit = 100;
  let reduceCounter = 0;
  for (;;) {
    const confl = propagate();
    if (confl >= 0) {
      conflicts++;
      conflictsSinceRestart++;
      if (conflicts > conflictBudget) return { status: 'budget', conflicts, decisions, propagations };
      if (trailLim.length === 0) return { status: 'unsat', conflicts, decisions, propagations };
      const { learnt: lc, backLevel } = analyze(confl);
      // store learnt clause
      const ci = clauses.length;
      growClauseArrays(ci + 1);
      const arr = Int32Array.from(lc);
      clauses.push(arr);
      learntA[ci] = 1;
      clauseActA[ci] = 0;
      if (arr.length > 1) { watches[widx(arr[0])].push(ci); watches[widx(arr[1])].push(ci); }
      varInc /= VAR_DECAY;
      clauseInc /= CLAUSE_DECAY;
      cancelTo(backLevel);
      if (arr.length === 1) enqueue(arr[0], ci);
      else enqueue(arr[0], ci);
      if (conflictsSinceRestart >= restartLimit) {
        cancelTo(0);
        conflictsSinceRestart = 0;
        restartLimit = 100 * luby(++restartIdx);
        if (++reduceCounter % 2 === 0) reduceDB();
      }
      continue;
    }
    // no conflict: check if all assigned
    let next = -1;
    while (heap.length > 0) {
      const v = heap[0];
      if (assign[v] === 0) { next = v; break; }
      heapPop();
    }
    if (next < 0) {
      // all assigned -> SAT
      const model = new Int8Array(nVars + 1);
      for (let v = 1; v <= nVars; v++) model[v] = assign[v];
      return { status: 'sat', model, conflicts, decisions, propagations };
    }
    decisions++;
    trailLim.push(trail.length);
    heapPop();
    const lit = phase[next] === 1 ? next : -next;
    enqueue(lit, -1);
  }
}

// ---------- puzzle-level solve ----------
export function solvePuzzle(P, known, conflictBudget = Infinity, phases = null, activities = null) {
  const enc = encodePuzzle(P, known);
  if (!enc) return { status: 'unsat', conflicts: 0, decisions: 0, propagations: 0, nvars: 0, nclauses: 0 };
  const res = solveCNF(enc.nvars, enc.clauses, conflictBudget, phases, activities);
  if (res.status !== 'sat') return { ...res, nvars: enc.nvars, nclauses: enc.clauses.length };
  const grid = new Int8Array(P.w * P.h);
  for (let i = 0; i < grid.length; i++) grid[i] = res.model[i + 1] === 1 ? 1 : 0;
  return { ...res, grid, nvars: enc.nvars, nclauses: enc.clauses.length };
}

// ---------- CLI ----------
function parsePuzzle(txt) {
  const t = txt.replace(/\r/g, '').trimEnd().split('\n');
  const [w, h] = t[0].trim().split(/\s+/).map(Number);
  const rows = [], cols = [];
  for (let i = 0; i < h; i++) { const s = (t[1 + i] || '').trim(); rows.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number)); }
  for (let j = 0; j < w; j++) { const s = (t[1 + h + j] || '').trim(); cols.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number)); }
  return { w, h, rows, cols };
}
if (process.argv[1] && process.argv[1].endsWith('cdcl.mjs')) {
  const P = parsePuzzle(fs.readFileSync(process.argv[2], 'utf8'));
  const budget = Number(process.argv[3] || 100000);
  let known = null;
  if (process.argv[4]) {
    const g = fs.readFileSync(process.argv[4], 'utf8').trim().split('\n');
    known = new Int8Array(P.w * P.h);
    for (let y = 0; y < P.h; y++) for (let x = 0; x < P.w; x++) known[y * P.w + x] = g[y][x] === '#' ? 1 : g[y][x] === '.' ? 2 : 0;
  }
  const t0 = Date.now();
  const r = solvePuzzle(P, known, budget);
  const out = { size: `${P.w}x${P.h}`, budget, status: r.status, conflicts: r.conflicts, decisions: r.decisions, propagations: r.propagations, ms: Date.now() - t0, nvars: r.nvars, nclauses: r.nclauses, confPerSec: r.conflicts ? Math.round(r.conflicts / ((Date.now() - t0) / 1000)) : 0 };
  if (r.status === 'sat') {
    // verify
    const { verify } = await import('/home/hatch/workspace/makefun-nonogram/nonogram-solver-01-run-20261202-kit/baselines/line-guess/nonogram.mjs');
    const { makePuzzle } = await import('/home/hatch/workspace/makefun-nonogram/nonogram-solver-01-run-20261202-kit/baselines/line-guess/nonogram.mjs');
    const puzzle = makePuzzle(P.w, P.h, P.rows, P.cols);
    const g = new Int8Array(P.w * P.h);
    for (let i = 0; i < g.length; i++) g[i] = r.grid[i] === 1 ? 1 : 2;
    out.verified = verify(puzzle, g);
  }
  console.log(JSON.stringify(out));
}
