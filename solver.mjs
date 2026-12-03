// solver.mjs — Allocation-free Nonogram line solver + direct 2/3-CNF order
// encoder + modern pure-JS CDCL SAT solver (inline binary watches, blocking
// literals, flat clause store with compaction, 1-UIP + recursive minimization,
// LBD + Glucose restarts, VSIDS heap, resumable propagation budget).
// 100% deterministic: zero Math.random(), zero wall-clock calls.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

export function cluesOf(cells, width, height) {
  const rows = [], cols = [];
  for (let y = 0; y < height; y++) rows.push(lineClue(cells.subarray(y * width, (y + 1) * width)));
  const col = new Int8Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) col[y] = cells[y * width + x];
    cols.push(lineClue(col));
  }
  return { rows, cols };
}

export function makePuzzle(width, height, rows, cols) {
  return { width, height, rows, cols };
}

export function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

export function makeLineScratch(maxL, maxK) {
  return {
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    maxL,
    maxK,
  };
}

export function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = S;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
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
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

export function lineSolve(puzzle, grid, budget = Infinity) {
  const { width: W, height: H, rows, cols } = puzzle;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (let i = 0; i < H; i++) if (rows[i].length > maxK) maxK = rows[i].length;
  for (let i = 0; i < W; i++) if (cols[i].length > maxK) maxK = cols[i].length;
  const S = makeLineScratch(maxL, maxK);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const v = grid[base + x];
        rowBuf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut, S)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[base + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        colBuf[y] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut, S)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ---------- Direct 2/3-CNF Order Encoder with DP Tightening + Marginals ----------
// Variables: 0 .. W*H-1 are cell vars (true=FILLED, false=EMPTY).
// Additional vars >= W*H are block-start order vars Y[j][p] ("block j starts <= p").
// Literal encoding: pos(v) = v << 1, neg(v) = (v << 1) | 1.
const LIT_TRUE = -1;
const LIT_FALSE = -2;

export function encodePuzzle(puzzle, known = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  let nVars = N;
  const units = [];
  const binPairs = []; // flat [a0, b0, a1, b1, ...]
  const longClauses = []; // array of [a, b, c]
  const yPhases = []; // phase (0 or 1) for vars >= N

  // Precomputed cell literals (with known substitution)
  const cellLit = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    const kv = known ? known[i] : UNKNOWN;
    if (kv === FILLED) { cellLit[i] = LIT_TRUE; units.push(i << 1); }
    else if (kv === EMPTY) { cellLit[i] = LIT_FALSE; units.push((i << 1) | 1); }
    else cellLit[i] = i << 1;
  }

  const neg = (l) => (l === LIT_TRUE ? LIT_FALSE : l === LIT_FALSE ? LIT_TRUE : (l ^ 1));

  const add2 = (a, b) => {
    if (a === LIT_TRUE || b === LIT_TRUE) return true;
    if (a === LIT_FALSE && b === LIT_FALSE) return false;
    if (a === LIT_FALSE) { units.push(b); return true; }
    if (b === LIT_FALSE) { units.push(a); return true; }
    if (a === b) { units.push(a); return true; }
    if (a === (b ^ 1)) return true;
    binPairs.push(a, b);
    return true;
  };

  const add3 = (a, b, c) => {
    if (a === LIT_TRUE || b === LIT_TRUE || c === LIT_TRUE) return true;
    // Drop LIT_FALSE
    if (a === LIT_FALSE) return add2(b, c);
    if (b === LIT_FALSE) return add2(a, c);
    if (c === LIT_FALSE) return add2(a, b);
    // Dedup / tautology
    if (a === (b ^ 1) || a === (c ^ 1) || b === (c ^ 1)) return true;
    if (a === b) return add2(a, c);
    if (a === c || b === c) return add2(a, b);
    longClauses.push([a, b, c]);
    return true;
  };

  const maxL = Math.max(W, H);
  let maxK = 0;
  for (let i = 0; i < H; i++) if (rows[i].length > maxK) maxK = rows[i].length;
  for (let i = 0; i < W; i++) if (cols[i].length > maxK) maxK = cols[i].length;

  const emptyBefore = new Int32Array(maxL + 1);
  const filledBefore = new Int32Array(maxL + 1);
  const cntFwd = new Float64Array((maxK + 1) * (maxL + 1));
  const cntBwd = new Float64Array((maxK + 1) * (maxL + 2));
  const fillProb = new Float64Array(maxL + 1);
  const rowCellProb = new Float64Array(N);
  const colCellProb = new Float64Array(N);

  function encodeLine(L, clue, xv, lineKnown, outProb) {
    const k = clue.length;
    if (k === 0) {
      for (let i = 0; i < L; i++) {
        if (lineKnown[i] === FILLED) return false;
        if (cellLit[xv[i]] !== LIT_FALSE) units.push((xv[i] << 1) | 1);
        outProb[i] = 0;
      }
      return true;
    }

    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (lineKnown[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (lineKnown[i] === FILLED ? 1 : 0);
    }

    const W1 = L + 1;
    for (let i = 0; i <= L; i++) cntFwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cntFwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ways = lineKnown[i - 1] !== FILLED ? cntFwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ways += cntFwd[s];
          else if (s >= 1 && lineKnown[s - 1] !== FILLED) ways += cntFwd[prev + s - 1];
        }
        cntFwd[base + i] = ways;
      }
    }
    const total = cntFwd[k * W1 + L];
    if (!(total > 0)) return false;

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) cntBwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) cntBwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ways = lineKnown[i] !== FILLED ? cntBwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ways += cntBwd[k * W2 + e];
          else if (e < L && lineKnown[e] !== FILLED) ways += cntBwd[next + e + 1];
        }
        cntBwd[base + i] = ways;
      }
    }

    const lo = new Int32Array(k);
    const hi = new Int32Array(k);
    const Y = Array.from({ length: k }, () => new Int32Array(L));
    for (let i = 0; i <= L; i++) fillProb[i] = 0;

    for (let j = 0; j < k; j++) {
      const len = clue[j];
      let firstP = -1, lastP = -1;
      for (let p = 0; p + len <= L; p++) {
        if (emptyBefore[p + len] - emptyBefore[p] !== 0) continue;
        const left = j === 0 ? cntFwd[p] : (p >= 1 && lineKnown[p - 1] !== FILLED ? cntFwd[j * W1 + p - 1] : 0);
        if (left === 0) continue;
        const e = p + len;
        const right = j === k - 1 ? cntBwd[k * W2 + e] : (e < L && lineKnown[e] !== FILLED ? cntBwd[(j + 1) * W2 + e + 1] : 0);
        if (right === 0) continue;
        if (firstP < 0) firstP = p;
        lastP = p;
        const prob = (left * right) / total;
        fillProb[p] += prob;
        fillProb[e] -= prob;
      }
      if (firstP < 0) return false;
      lo[j] = firstP;
      hi[j] = lastP;

      // Second pass on [firstP, lastP) to build Y[j][p] with variable aliasing + marginal phase
      let cumProb = 0;
      let prevLit = LIT_FALSE;
      for (let p = firstP; p < lastP; p++) {
        let prob = 0;
        if (emptyBefore[p + len] - emptyBefore[p] === 0) {
          const left = j === 0 ? cntFwd[p] : (p >= 1 && lineKnown[p - 1] !== FILLED ? cntFwd[j * W1 + p - 1] : 0);
          if (left > 0) {
            const e = p + len;
            const right = j === k - 1 ? cntBwd[k * W2 + e] : (e < L && lineKnown[e] !== FILLED ? cntBwd[(j + 1) * W2 + e + 1] : 0);
            if (right > 0) prob = (left * right) / total;
          }
        }
        if (prob > 0) {
          cumProb += prob;
          const v = nVars++;
          const lit = v << 1;
          Y[j][p] = lit;
          yPhases.push(cumProb >= 0.5 ? 1 : 0);
          prevLit = lit;
        } else {
          // Block j cannot start at p -> (start_j <= p) <=> (start_j <= p - 1)
          Y[j][p] = prevLit;
        }
      }
    }

    let runP = 0;
    for (let i = 0; i < L; i++) {
      runP += fillProb[i];
      outProb[i] = runP < 0 ? 0 : runP > 1 ? 1 : runP;
    }

    const ylit = (j, p) => (p < lo[j] ? LIT_FALSE : p >= hi[j] ? LIT_TRUE : Y[j][p]);

    // 1. Monotonicity: (~Y[j][p] | Y[j][p+1])
    for (let j = 0; j < k; j++) {
      for (let p = lo[j]; p < hi[j]; p++) {
        if (!add2(neg(ylit(j, p)), ylit(j, p + 1))) return false;
      }
    }
    // 2. Separation: (~Y[j+1][p] | Y[j][p - c[j] - 1])
    for (let j = 0; j + 1 < k; j++) {
      const gap = clue[j] + 1;
      for (let p = lo[j + 1]; p < hi[j + 1]; p++) {
        if (!add2(neg(ylit(j + 1, p)), ylit(j, p - gap))) return false;
      }
    }
    // 3. Forward Cover: (~Y[j][i] | Y[j][i - c[j]] | x[i])
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const iEnd = hi[j] + len;
      for (let i = lo[j]; i < iEnd; i++) {
        if (!add3(neg(ylit(j, i)), ylit(j, i - len), cellLit[xv[i]])) return false;
      }
    }
    // 4. Reverse Gap: (~x[i] | ~Y[j-1][i - c[j-1]] | Y[j][i]) for j = 0..k
    for (let j = 0; j <= k; j++) {
      const iStart = j === 0 ? 0 : lo[j - 1] + clue[j - 1];
      const iEnd = j === k ? L - 1 : hi[j] - 1;
      const prevLen = j > 0 ? clue[j - 1] : 0;
      for (let i = iStart; i <= iEnd; i++) {
        const yPrev = j === 0 ? LIT_TRUE : ylit(j - 1, i - prevLen);
        const yCurr = j === k ? LIT_FALSE : ylit(j, i);
        if (!add3(neg(cellLit[xv[i]]), neg(yPrev), yCurr)) return false;
      }
    }
    return true;
  }

  const xv = new Int32Array(maxL);
  const lineKnown = new Int8Array(maxL);
  const lineProb = new Float64Array(maxL);

  for (let y = 0; y < H; y++) {
    const base = y * W;
    for (let x = 0; x < W; x++) {
      xv[x] = base + x;
      lineKnown[x] = known ? known[base + x] : UNKNOWN;
    }
    if (!encodeLine(W, rows[y], xv, lineKnown, lineProb)) return null;
    for (let x = 0; x < W; x++) rowCellProb[base + x] = lineProb[x];
  }

  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const idx = y * W + x;
      xv[y] = idx;
      lineKnown[y] = known ? known[idx] : UNKNOWN;
    }
    if (!encodeLine(H, cols[x], xv, lineKnown, lineProb)) return null;
    for (let y = 0; y < H; y++) colCellProb[y * W + x] = lineProb[y];
  }

  const initPhases = new Uint8Array(nVars);
  for (let i = 0; i < N; i++) {
    const a = rowCellProb[i], b = colCellProb[i];
    const num = a * b;
    const den = num + (1 - a) * (1 - b);
    initPhases[i] = (den > 0 ? num / den : 0.5) >= 0.5 ? 1 : 0;
  }
  for (let i = N; i < nVars; i++) initPhases[i] = yPhases[i - N];

  return {
    nVars,
    nCells: N,
    units,
    binPairs,
    longClauses,
    initPhases,
  };
}

// ---------- Modern Pure-JS CDCL Solver ----------
export function createCDCLSolver(enc, opts = {}) {
  const nVars = enc.nVars;
  const varDecay = opts.varDecay ?? 0.95;
  const clauseDecay = opts.clauseDecay ?? 0.999;
  const restartMode = opts.restartMode ?? 'glucose'; // 'glucose' | 'luby'
  const lubyBase = opts.lubyBase ?? 64;
  const glucoseMinConfl = opts.glucoseMinConfl ?? 50;
  const glucoseRatio = opts.glucoseRatio ?? 0.8;
  const useMinimize = opts.minimize ?? true;
  const useGlucoseBump = opts.glucoseBump ?? true;
  const rephaseInterval = opts.rephaseInterval ?? 0; // 0 = disabled

  const val = new Int8Array(nVars * 2); // 0 unassigned, 1 true, -1 false
  const level = new Int32Array(nVars);
  const reason = new Int32Array(nVars).fill(-1); // -1 decision/lv0, >=0 long ci, <= -2 binary (-otherLit - 2)
  const phase = new Uint8Array(enc.initPhases);
  const initPhases = enc.initPhases;
  const bestPhase = new Uint8Array(enc.initPhases);
  const activity = new Float64Array(nVars);
  if (opts.cellActBoost) {
    for (let v = 0; v < enc.nCells; v++) activity[v] = opts.cellActBoost;
  }

  const trail = new Int32Array(nVars);
  const trailLim = new Int32Array(nVars);
  let trailTop = 0;
  let decLevel = 0;
  let qhead = 0;
  let qheadBin = 0;

  // Binary watch lists: binWatches[l] stores otherLit (when l becomes FALSE, otherLit must be TRUE)
  const binWatches = Array.from({ length: nVars * 2 }, () => []);
  const bp = enc.binPairs;
  for (let i = 0; i < bp.length; i += 2) {
    const a = bp[i], b = bp[i + 1];
    binWatches[a].push(b);
    binWatches[b].push(a);
  }

  // Flat long clause storage
  const longIn = enc.longClauses;
  const nClausesInit = longIn.length;
  let totalLits = 0;
  for (let i = 0; i < nClausesInit; i++) totalLits += longIn[i].length;

  let cdata = new Int32Array(Math.max(4096, totalLits * 2));
  let coff = new Int32Array(Math.max(1024, nClausesInit * 2));
  let clen = new Int32Array(Math.max(1024, nClausesInit * 2));
  let clbd = new Int32Array(coff.length);
  let learntA = new Uint8Array(coff.length);
  let clauseActA = new Float32Array(coff.length);
  let cdataLen = 0;
  let nClauses = 0;
  let nClauses0 = 0;

  const ensureClauseCap = (needLits) => {
    if (cdataLen + needLits > cdata.length) {
      const nd = new Int32Array(Math.max(cdata.length * 2, cdataLen + needLits));
      nd.set(cdata.subarray(0, cdataLen));
      cdata = nd;
    }
    if (nClauses >= coff.length) {
      const nn = coff.length * 2;
      const o2 = new Int32Array(nn); o2.set(coff); coff = o2;
      const l2 = new Int32Array(nn); l2.set(clen); clen = l2;
      const b2 = new Int32Array(nn); b2.set(clbd); clbd = b2;
      const r2 = new Uint8Array(nn); r2.set(learntA); learntA = r2;
      const a2 = new Float32Array(nn); a2.set(clauseActA); clauseActA = a2;
    }
  };

  // Blocking-literal watches: watches[l] stores interleaved [blocker, ci, blocker, ci, ...]
  const watches = Array.from({ length: nVars * 2 }, () => []);

  let unsatAtInit = false;
  for (let i = 0; i < nClausesInit; i++) {
    const cl = longIn[i];
    const L = cl.length;
    if (L === 0) { unsatAtInit = true; break; }
    if (L === 1) { enc.units.push(cl[0]); continue; }
    if (L === 2) {
      binWatches[cl[0]].push(cl[1]);
      binWatches[cl[1]].push(cl[0]);
      continue;
    }
    ensureClauseCap(L);
    const ci = nClauses++;
    coff[ci] = cdataLen;
    clen[ci] = L;
    clbd[ci] = 0;
    learntA[ci] = 0;
    clauseActA[ci] = 0;
    for (let k = 0; k < L; k++) cdata[cdataLen++] = cl[k];
    watches[cl[0]].push(cl[1], ci);
    watches[cl[1]].push(cl[0], ci);
  }
  nClauses0 = nClauses;

  const enqueue = (lit, rsn) => {
    const v = lit >>> 1;
    val[lit] = 1;
    val[lit ^ 1] = -1;
    level[v] = decLevel;
    reason[v] = decLevel === 0 ? -1 : rsn;
    phase[v] = (lit & 1) ^ 1;
    trail[trailTop++] = lit;
  };

  // Enqueue initial units
  for (let i = 0; i < enc.units.length; i++) {
    const lit = enc.units[i];
    const vq = val[lit];
    if (vq === -1) { unsatAtInit = true; break; }
    if (vq === 0) enqueue(lit, -1);
  }

  // Indexed binary max-heap for VSIDS (ties broken deterministically by smaller var)
  const heap = new Int32Array(nVars);
  const heapPos = new Int32Array(nVars);
  let heapLen = 0;

  const heapUp = (i) => {
    const v = heap[i];
    const av = activity[v];
    while (i > 0) {
      const p = (i - 1) >> 1;
      const pv = heap[p];
      const ap = activity[pv];
      if (av > ap || (av === ap && v < pv)) {
        heap[i] = pv;
        heapPos[pv] = i;
        i = p;
      } else break;
    }
    heap[i] = v;
    heapPos[v] = i;
  };

  const heapDown = (i) => {
    const v = heap[i];
    const av = activity[v];
    const half = heapLen >> 1;
    while (i < half) {
      let c = (i << 1) + 1;
      let cv = heap[c];
      let ac = activity[cv];
      const r = c + 1;
      if (r < heapLen) {
        const rv = heap[r];
        const ar = activity[rv];
        if (ar > ac || (ar === ac && rv < cv)) {
          c = r; cv = rv; ac = ar;
        }
      }
      if (ac > av || (ac === av && cv < v)) {
        heap[i] = cv;
        heapPos[cv] = i;
        i = c;
      } else break;
    }
    heap[i] = v;
    heapPos[v] = i;
  };

  for (let v = 0; v < nVars; v++) {
    if (val[v << 1] === 0) {
      heap[heapLen] = v;
      heapPos[v] = heapLen;
      heapUp(heapLen++);
    } else {
      heapPos[v] = -1;
    }
  }

  const heapPop = () => {
    const top = heap[0];
    heapPos[top] = -1;
    const last = heap[--heapLen];
    if (heapLen > 0) {
      heap[0] = last;
      heapPos[last] = 0;
      heapDown(0);
    }
    return top;
  };

  const heapPush = (v) => {
    if (heapPos[v] >= 0) return;
    heapPos[v] = heapLen;
    heap[heapLen] = v;
    heapUp(heapLen++);
  };

  let varInc = 1.0;
  let clauseInc = 1.0;

  const bumpVar = (v) => {
    const a = activity[v] + varInc;
    activity[v] = a;
    if (a > 1e100) {
      for (let i = 0; i < nVars; i++) activity[i] *= 1e-100;
      varInc *= 1e-100;
    }
    const pos = heapPos[v];
    if (pos >= 0) heapUp(pos);
  };

  const bumpClause = (ci) => {
    const a = clauseActA[ci] + clauseInc;
    clauseActA[ci] = a;
    if (a > 1e20) {
      for (let i = nClauses0; i < nClauses; i++) clauseActA[i] *= 1e-20;
      clauseInc *= 1e-20;
    }
  };

  let conflicts = 0;
  let decisions = 0;
  let propagations = 0;
  let status = unsatAtInit ? 'unsat' : 'running';

  let conflType = 0; // 1 = binary (conflA, conflB), 2 = long (conflCi)
  let conflA = 0, conflB = 0, conflCi = -1;

  function propagate() {
    for (;;) {
      while (qheadBin < trailTop) {
        const p = trail[qheadBin++];
        propagations++;
        const fl = p ^ 1;
        const bw = binWatches[fl];
        const bn = bw.length;
        for (let i = 0; i < bn; i++) {
          const q = bw[i];
          const vq = val[q];
          if (vq === 1) continue;
          if (vq === -1) {
            conflType = 1;
            conflA = fl;
            conflB = q;
            return true;
          }
          enqueue(q, -fl - 2);
        }
      }
      if (qhead >= trailTop) break;
      const p = trail[qhead++];
      const fl = p ^ 1;
      const ws = watches[fl];
      const wn = ws.length;
      let i = 0, j = 0;
      while (i < wn) {
        const blocker = ws[i];
        const ci = ws[i + 1];
        i += 2;
        if (val[blocker] === 1) {
          ws[j++] = blocker;
          ws[j++] = ci;
          continue;
        }
        const o = coff[ci];
        const L = clen[ci];
        if (cdata[o] === fl) {
          cdata[o] = cdata[o + 1];
          cdata[o + 1] = fl;
        }
        const first = cdata[o];
        const vf = val[first];
        if (vf === 1) {
          ws[j++] = first;
          ws[j++] = ci;
          continue;
        }
        let found = -1;
        if (L === 3) {
          const third = cdata[o + 2];
          if (val[third] !== -1) {
            cdata[o + 1] = third;
            cdata[o + 2] = fl;
            watches[third].push(first, ci);
            continue;
          }
        } else {
          for (let k = 2; k < L; k++) {
            if (val[cdata[o + k]] !== -1) { found = k; break; }
          }
          if (found !== -1) {
            const w = cdata[o + found];
            cdata[o + 1] = w;
            cdata[o + found] = fl;
            watches[w].push(first, ci);
            continue;
          }
        }
        ws[j++] = first;
        ws[j++] = ci;
        if (vf === -1) {
          while (i < wn) {
            ws[j++] = ws[i++];
            ws[j++] = ws[i++];
          }
          ws.length = j;
          conflType = 2;
          conflCi = ci;
          return true;
        }
        enqueue(first, ci);
      }
      ws.length = j;
    }
    return false;
  }

  // Conflict analysis scratch buffers
  const seen = new Uint8Array(nVars);
  const learntBuf = new Int32Array(nVars + 1);
  const toClear = new Int32Array(nVars + 1);
  const workStack = new Int32Array(nVars + 1);
  const lbdStamp = new Int32Array(nVars + 1);
  let lbdGen = 0;

  function litRedundant(startV, abstractLevel, clearTop) {
    let sp = 0;
    let tc = clearTop;
    workStack[sp++] = startV;
    while (sp > 0) {
      const u = workStack[--sp];
      const rsn = reason[u];
      if (rsn <= -2) {
        const q = -rsn - 2;
        const ov = q >>> 1;
        const olv = level[ov];
        if (!seen[ov] && olv > 0) {
          if (reason[ov] === -1 || (abstractLevel & (1 << (olv & 31))) === 0) {
            for (let k = clearTop; k < tc; k++) seen[toClear[k]] = 0;
            return -1;
          }
          seen[ov] = 1;
          toClear[tc++] = ov;
          workStack[sp++] = ov;
        }
      } else {
        const o = coff[rsn], L = clen[rsn];
        for (let k = 1; k < L; k++) {
          const q = cdata[o + k];
          const ov = q >>> 1;
          const olv = level[ov];
          if (!seen[ov] && olv > 0) {
            if (reason[ov] === -1 || (abstractLevel & (1 << (olv & 31))) === 0) {
              for (let m = clearTop; m < tc; m++) seen[toClear[m]] = 0;
              return -1;
            }
            seen[ov] = 1;
            toClear[tc++] = ov;
            workStack[sp++] = ov;
          }
        }
      }
    }
    return tc;
  }

  function analyze() {
    let learntLen = 1;
    let tc = 0;
    let pathC = 0;
    let idx = trailTop - 1;

    const visitLit = (q) => {
      const v = q >>> 1;
      const lv = level[v];
      if (seen[v] || lv === 0) return;
      seen[v] = 1;
      bumpVar(v);
      if (lv >= decLevel) {
        pathC++;
      } else {
        learntBuf[learntLen++] = q;
        toClear[tc++] = v;
      }
    };

    if (conflType === 1) {
      visitLit(conflA);
      visitLit(conflB);
    } else {
      if (learntA[conflCi]) bumpClause(conflCi);
      const o = coff[conflCi], L = clen[conflCi];
      for (let j = 0; j < L; j++) visitLit(cdata[o + j]);
    }

    let p = 0;
    for (;;) {
      let t;
      do { t = trail[idx--]; } while (!seen[t >>> 1]);
      p = t;
      const pv = p >>> 1;
      seen[pv] = 0;
      pathC--;
      if (pathC <= 0) break;
      const rsn = reason[pv];
      if (rsn <= -2) {
        visitLit(-rsn - 2);
      } else {
        if (learntA[rsn]) bumpClause(rsn);
        const o = coff[rsn], L = clen[rsn];
        for (let j = 1; j < L; j++) visitLit(cdata[o + j]);
      }
    }
    learntBuf[0] = p ^ 1;

    // Recursive clause minimization
    if (useMinimize && learntLen > 2) {
      let abstractLevel = 0;
      for (let i = 1; i < learntLen; i++) {
        abstractLevel |= 1 << (level[learntBuf[i] >>> 1] & 31);
      }
      let outLen = 1;
      for (let i = 1; i < learntLen; i++) {
        const q = learntBuf[i];
        const v = q >>> 1;
        if (reason[v] === -1) {
          learntBuf[outLen++] = q;
        } else {
          const nextTc = litRedundant(v, abstractLevel, tc);
          if (nextTc < 0) learntBuf[outLen++] = q;
          else tc = nextTc;
        }
      }
      learntLen = outLen;
    }

    for (let i = 0; i < tc; i++) seen[toClear[i]] = 0;

    // Compute backtrack level & swap max-level literal to position 1
    let backLevel = 0;
    if (learntLen > 1) {
      let maxIdx = 1;
      backLevel = level[learntBuf[1] >>> 1];
      for (let i = 2; i < learntLen; i++) {
        const lv = level[learntBuf[i] >>> 1];
        if (lv > backLevel) { backLevel = lv; maxIdx = i; }
      }
      if (maxIdx !== 1) {
        const tmp = learntBuf[1];
        learntBuf[1] = learntBuf[maxIdx];
        learntBuf[maxIdx] = tmp;
      }
    }

    // Compute LBD
    lbdGen++;
    let lbd = 0;
    for (let i = 0; i < learntLen; i++) {
      const lv = level[learntBuf[i] >>> 1];
      if (lbdStamp[lv] !== lbdGen) {
        lbdStamp[lv] = lbdGen;
        lbd++;
      }
    }

    // Glucose extra VSIDS bump for variables in learnt clause propagated by low-LBD learnt clauses
    if (useGlucoseBump) {
      for (let i = 1; i < learntLen; i++) {
        const v = learntBuf[i] >>> 1;
        const rsn = reason[v];
        if (rsn >= 0 && learntA[rsn] && clbd[rsn] < lbd) bumpVar(v);
      }
    }

    return { len: learntLen, backLevel, lbd };
  }

  function cancelTo(lv) {
    while (decLevel > lv) {
      const start = trailLim[--decLevel];
      while (trailTop > start) {
        const l = trail[--trailTop];
        const v = l >>> 1;
        val[v << 1] = 0;
        val[(v << 1) | 1] = 0;
        reason[v] = -1;
        if (heapPos[v] < 0) heapPush(v);
      }
    }
    if (qhead > trailTop) qhead = trailTop;
    if (qheadBin > trailTop) qheadBin = trailTop;
  }

  let reduceCount = 0;
  let nextReduceConfl = 4000;
  const cands = [];

  function reduceDB() {
    // Only called at decLevel === 0 (so no learnt clauses are locked).
    cands.length = 0;
    for (let ci = nClauses0; ci < nClauses; ci++) {
      if (clen[ci] > 2 && clbd[ci] > 2) cands.push(ci);
    }
    if (cands.length < 2000) return;
    // Keep lower LBD and higher activity; delete worst 50%
    cands.sort((a, b) => {
      const ta = clbd[a] <= 6 ? 0 : 1;
      const tb = clbd[b] <= 6 ? 0 : 1;
      if (ta !== tb) return tb - ta; // tier 1 (local) first to delete
      return clauseActA[a] - clauseActA[b];
    });
    const delCount = cands.length >> 1;
    for (let i = 0; i < delCount; i++) clen[cands[i]] = 0;

    // Compact clause database and remap watches
    const oldToNew = new Int32Array(nClauses);
    let newN = nClauses0;
    let newDataLen = nClauses0 > 0 ? coff[nClauses0 - 1] + clen[nClauses0 - 1] : 0;
    // Note: original clauses 0..nClauses0-1 are dense at start of cdata
    for (let ci = 0; ci < nClauses0; ci++) oldToNew[ci] = ci;
    for (let ci = nClauses0; ci < nClauses; ci++) {
      const L = clen[ci];
      if (L === 0) { oldToNew[ci] = -1; continue; }
      const nci = newN++;
      oldToNew[ci] = nci;
      const oldOff = coff[ci];
      if (newDataLen !== oldOff) {
        for (let k = 0; k < L; k++) cdata[newDataLen + k] = cdata[oldOff + k];
      }
      coff[nci] = newDataLen;
      clen[nci] = L;
      clbd[nci] = clbd[ci];
      learntA[nci] = 1;
      clauseActA[nci] = clauseActA[ci];
      newDataLen += L;
    }
    nClauses = newN;
    cdataLen = newDataLen;

    const nw = watches.length;
    for (let w = 0; w < nw; w++) {
      const ws = watches[w];
      const wn = ws.length;
      if (wn === 0) continue;
      let j = 0;
      for (let i = 0; i < wn; i += 2) {
        const nci = oldToNew[ws[i + 1]];
        if (nci >= 0) {
          ws[j++] = ws[i];
          ws[j++] = nci;
        }
      }
      ws.length = j;
    }
  }

  const luby = (i) => {
    let size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    while (size - 1 !== i) { size = (size - 1) >> 1; seq--; i = i % size; }
    return 1 << seq;
  };

  // Restart & rephasing state
  let conflictsSinceRestart = 0;
  let restartIdx = 0;
  let lubyLimit = lubyBase;
  let fastLBD = 0;
  let slowLBD = 0;
  let maxTrailTop = 0;
  let rephaseCount = 0;
  let nextRephaseConfl = rephaseInterval > 0 ? rephaseInterval : Infinity;

  function solve(propBudget = Infinity) {
    if (status === 'sat') {
      const model = new Int8Array(nVars);
      for (let v = 0; v < nVars; v++) model[v] = val[v << 1] === 1 ? 1 : 0;
      return { status: 'sat', model, conflicts, decisions, propagations };
    }
    if (status === 'unsat') {
      return { status: 'unsat', model: null, conflicts, decisions, propagations };
    }

    const propLimit = propBudget === Infinity ? Infinity : propagations + propBudget;

    for (;;) {
      if (propagate()) {
        conflicts++;
        conflictsSinceRestart++;
        if (decLevel === 0) {
          status = 'unsat';
          return { status: 'unsat', model: null, conflicts, decisions, propagations };
        }
        const { len, backLevel, lbd } = analyze();

        // Update Glucose EMA LBDs
        fastLBD = fastLBD === 0 ? lbd : fastLBD * (1 - 1 / 32) + lbd * (1 / 32);
        slowLBD = slowLBD === 0 ? lbd : slowLBD * (1 - 1 / 16384) + lbd * (1 / 16384);

        varInc /= varDecay;
        clauseInc /= clauseDecay;

        let learnRsn = -1;
        if (len === 1) {
          cancelTo(0);
          enqueue(learntBuf[0], -1);
        } else if (len === 2) {
          const a = learntBuf[0], b = learntBuf[1];
          binWatches[a].push(b);
          binWatches[b].push(a);
          cancelTo(backLevel);
          enqueue(a, -b - 2);
        } else {
          ensureClauseCap(len);
          const ci = nClauses++;
          coff[ci] = cdataLen;
          clen[ci] = len;
          clbd[ci] = lbd;
          learntA[ci] = 1;
          clauseActA[ci] = 0;
          bumpClause(ci);
          for (let k = 0; k < len; k++) cdata[cdataLen++] = learntBuf[k];
          const a = learntBuf[0], b = learntBuf[1];
          watches[a].push(b, ci);
          watches[b].push(a, ci);
          cancelTo(backLevel);
          enqueue(a, ci);
        }
        void learnRsn;

        // Check budget
        if (propagations >= propLimit) {
          return { status: 'budget', model: null, conflicts, decisions, propagations };
        }

        // Check restart
        let doRestart = false;
        if (restartMode === 'glucose') {
          if (conflictsSinceRestart >= glucoseMinConfl && fastLBD * glucoseRatio > slowLBD) {
            doRestart = true;
          }
        } else {
          if (conflictsSinceRestart >= lubyLimit) {
            doRestart = true;
            lubyLimit = lubyBase * luby(++restartIdx);
          }
        }

        if (doRestart) {
          cancelTo(0);
          conflictsSinceRestart = 0;
          if (conflicts >= nextReduceConfl) {
            reduceDB();
            reduceCount++;
            nextReduceConfl = conflicts + 2000 + 300 * reduceCount;
          }
          if (conflicts >= nextRephaseConfl) {
            rephaseCount++;
            nextRephaseConfl = conflicts + rephaseInterval;
            if ((rephaseCount & 1) === 1) {
              for (let v = 0; v < nVars; v++) phase[v] = bestPhase[v];
            } else {
              for (let v = 0; v < nVars; v++) phase[v] = initPhases[v];
            }
          }
        }
        continue;
      }

      if (propagations >= propLimit) {
        return { status: 'budget', model: null, conflicts, decisions, propagations };
      }

      // Track target phases at deepest conflict-free trail
      if (rephaseInterval > 0 && trailTop > maxTrailTop + 16) {
        maxTrailTop = trailTop;
        for (let i = 0; i < trailTop; i++) {
          const l = trail[i];
          bestPhase[l >>> 1] = (l & 1) ^ 1;
        }
      }

      // Pick next unassigned variable from VSIDS heap
      let next = -1;
      while (heapLen > 0) {
        const v = heapPop();
        if (val[v << 1] === 0) { next = v; break; }
      }
      if (next < 0) {
        status = 'sat';
        const model = new Int8Array(nVars);
        for (let v = 0; v < nVars; v++) model[v] = val[v << 1] === 1 ? 1 : 0;
        return { status: 'sat', model, conflicts, decisions, propagations };
      }
      decisions++;
      trailLim[decLevel++] = trailTop;
      const lit = phase[next] === 1 ? (next << 1) : ((next << 1) | 1);
      enqueue(lit, -1);
    }
  }

  return {
    solve,
    get stats() { return { conflicts, decisions, propagations, nClauses, decLevel }; },
  };
}

export function solvePuzzle(puzzle, known = null, propBudget = Infinity, opts = {}) {
  const enc = encodePuzzle(puzzle, known);
  if (!enc) return { status: 'unsat', grid: null, conflicts: 0, decisions: 0, propagations: 0, nVars: 0, nBin: 0, nLong: 0 };
  const cdcl = createCDCLSolver(enc, opts);
  const res = cdcl.solve(propBudget);
  const meta = {
    nVars: enc.nVars,
    nBin: enc.binPairs.length >> 1,
    nLong: enc.longClauses.length,
    conflicts: res.conflicts,
    decisions: res.decisions,
    propagations: res.propagations,
  };
  if (res.status !== 'sat') return { status: res.status, grid: null, ...meta };
  const grid = new Int8Array(enc.nCells);
  for (let i = 0; i < enc.nCells; i++) grid[i] = res.model[i] === 1 ? FILLED : EMPTY;
  return { status: 'sat', grid, ...meta };
}

// ---------- Loopy Belief Propagation + Decimation ----------
// Placement-factor-graph BP: each row/column is a factor over its cells.
// Factor->cell messages are weighted line marginals (bpmarg DP) with the
// cell's own prior divided out (extrinsic messages), damped, iterated to
// convergence. Combined belief = normalized product of row/col messages.
// Decimation fixes the most-confident cells in batches, re-runs lineSolve,
// and repeats. Deterministic: fixed sweep counts, fixed thresholds, ties
// broken by cell index. No randomness, no wall-clock use.

// Weighted per-line marginals: placement weights from per-cell priors u.
// line values: 0 unknown, 1 filled, 2 empty. out: Float64Array(L).
export function makeScratchW(maxL = 80, maxK = 48) {
  return {
    pe: new Int32Array(maxL + 1),
    pf: new Int32Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 2)),
    diff: new Float64Array(maxL + 1),
    pp: new Float64Array(maxL + 1),
    qp: new Float64Array(maxL + 1),
    sp: new Float64Array(maxL + 1),
  };
}

export function lineMarginalsW(line, clue, u, out, S) {
  const L = line.length, k = clue.length;
  const { pe, pf, fwd, bwd, diff, pp, qp, sp } = S;
  pe[0] = 0; pf[0] = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (line[i] === 2 ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === 1 ? 1 : 0);
  }
  pp[0] = 1; qp[0] = 1;
  for (let i = 0; i < L; i++) {
    const ui = u ? u[i] : 0.5;
    pp[i + 1] = pp[i] * ui;
    qp[i + 1] = qp[i] * (1 - ui);
  }
  sp[L] = 1;
  for (let i = L - 1; i >= 0; i--) sp[i] = sp[i + 1] * (1 - (u ? u[i] : 0.5));
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;
  const noFilled = (a, b) => pf[b] - pf[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? qp[i] : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== 1) v += fwd[base + i - 1] * (1 - (u ? u[i - 1] : 0.5));
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const bw = pp[i] / pp[s];
        if (j === 1) v += fwd[s] * bw;
        else if (s >= 1 && line[s - 1] !== 1) v += fwd[prev + s - 1] * (1 - (u ? u[s - 1] : 0.5)) * bw;
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? sp[i] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== 1) v += bwd[base + i + 1] * (1 - (u ? u[i] : 0.5));
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const bw = pp[e] / pp[i];
        if (j === k - 1) v += bwd[k * W2 + e] * bw;
        else if (e < L && line[e] !== 1) v += bwd[next + e + 1] * (1 - (u ? u[e] : 0.5)) * bw;
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  if (total <= 0) return 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let c = 0; c <= L; c++) diff[c] = 0;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else left = (s >= 1 && line[s - 1] !== 1) ? fwd[j * W1 + s - 1] * (1 - (u ? u[s - 1] : 0.5)) : 0;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else right = (e < L && line[e] !== 1) ? bwd[(j + 1) * W2 + e + 1] * (1 - (u ? u[e] : 0.5)) : 0;
      if (right === 0) continue;
      const w = left * (pp[e] / pp[s]) * right;
      diff[s] += w;
      diff[e] -= w;
    }
    let run = 0;
    for (let c = 0; c < L; c++) { run += diff[c]; out[c] += run; }
  }
  for (let c = 0; c < L; c++) out[c] /= total;
  return total;
}

const bpClamp = (v) => (v < 1e-3 ? 1e-3 : v > 1 - 1e-3 ? 1 - 1e-3 : v);

// One BP run on the current grid. state holds warm-start messages + scratch.
// Returns { belief, sweeps, maxDelta, contradiction }.
export function bpRun(puzzle, grid, state, opts = {}) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const maxSweeps = opts.maxSweeps ?? 30;
  const alpha = opts.alpha ?? 0.6;
  const tol = opts.tol ?? 1e-4;
  let { rowMsg, colMsg } = state;
  if (!rowMsg) {
    rowMsg = new Float64Array(N).fill(0.5);
    colMsg = new Float64Array(N).fill(0.5);
    state.rowMsg = rowMsg;
    state.colMsg = colMsg;
  }
  const S = state.scratch ?? (state.scratch = makeScratchW(Math.max(W, H) + 2, 48));
  const u = new Float64Array(Math.max(W, H));
  const post = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  let sweeps = 0, maxDelta = Infinity;
  for (let s = 0; s < maxSweeps && maxDelta > tol; s++) {
    sweeps = s + 1;
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) { line[x] = grid[base + x]; u[x] = bpClamp(colMsg[base + x]); }
      const tot = lineMarginalsW(line.subarray(0, W), rows[y], u.subarray(0, W), post.subarray(0, W), S);
      if (tot <= 0) return { belief: null, sweeps, maxDelta, contradiction: true };
      for (let x = 0; x < W; x++) {
        const i = base + x;
        if (grid[i] !== UNKNOWN) { rowMsg[i] = grid[i] === FILLED ? 1 : 0; continue; }
        const p = post[x], uu = u[x];
        const a = p / uu, b = (1 - p) / (1 - uu);
        let e = a + b > 0 ? a / (a + b) : 0.5;
        e = bpClamp(e);
        const nv = (1 - alpha) * rowMsg[i] + alpha * e;
        const d = Math.abs(nv - rowMsg[i]);
        if (d > maxDelta) maxDelta = d;
        rowMsg[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; u[y] = bpClamp(rowMsg[y * W + x]); }
      const tot = lineMarginalsW(line.subarray(0, H), cols[x], u.subarray(0, H), post.subarray(0, H), S);
      if (tot <= 0) return { belief: null, sweeps, maxDelta, contradiction: true };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) { colMsg[i] = grid[i] === FILLED ? 1 : 0; continue; }
        const p = post[y], uu = u[y];
        const a = p / uu, b = (1 - p) / (1 - uu);
        let e = a + b > 0 ? a / (a + b) : 0.5;
        e = bpClamp(e);
        const nv = (1 - alpha) * colMsg[i] + alpha * e;
        const d = Math.abs(nv - colMsg[i]);
        if (d > maxDelta) maxDelta = d;
        colMsg[i] = nv;
      }
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) { belief[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const a = rowMsg[i], b = colMsg[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return { belief, sweeps, maxDelta, contradiction: false };
}

// BP decimation loop. Mutates grid. Records a snapshot after each round.
// levels[0] = grid on entry (post-lineSolve); levels[r] = grid after round r.
// Returns { levels, belief, solved, rounds, stalled, contradicted }.
export function bpDecimateLevels(puzzle, grid, opts = {}) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const tau = opts.tau ?? 0.9999;
  const maxRounds = opts.maxRounds ?? 30;
  const batchFrac = opts.batchFrac ?? 0.05;
  const state = {};
  const levels = [grid.slice()];
  const order = new Int32Array(N);
  let rounds = 0, stalled = false, contradicted = false;
  let belief = null;
  for (;;) {
    if (rounds >= maxRounds) break;
    const r = bpRun(puzzle, grid, state, { maxSweeps: rounds === 0 ? 20 : 10, alpha: 0.6 });
    if (r.contradiction || !r.belief) { contradicted = true; break; }
    belief = r.belief;
    let n = 0;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) order[n++] = i;
    if (n === 0) break;
    order.subarray(0, n).sort((a, b) => {
      const ca = Math.abs(belief[a] - 0.5), cb = Math.abs(belief[b] - 0.5);
      return cb - ca || a - b;
    });
    const cap = Math.max(1, Math.floor(n * batchFrac));
    let batch = 0;
    while (batch < n && batch < cap && Math.abs(belief[order[batch]] - 0.5) >= tau - 0.5) batch++;
    if (batch === 0) { stalled = true; break; }
    rounds++;
    const checkpoint = grid.slice();
    for (let k = 0; k < batch; k++) {
      const i = order[k];
      grid[i] = belief[i] >= 0.5 ? FILLED : EMPTY;
    }
    const ls = lineSolve(puzzle, grid, 100000);
    if (ls.status === 'contradiction') {
      grid.set(checkpoint);
      const i = order[0];
      grid[i] = belief[i] >= 0.5 ? FILLED : EMPTY;
      const ls2 = lineSolve(puzzle, grid, 100000);
      if (ls2.status === 'contradiction') { grid.set(checkpoint); contradicted = true; break; }
      levels.push(grid.slice());
      if (ls2.status === 'solved') return { levels, belief, solved: true, rounds, stalled: false, contradicted: false };
    } else {
      levels.push(grid.slice());
      if (ls.status === 'solved') return { levels, belief, solved: true, rounds, stalled: false, contradicted: false };
    }
  }
  return { levels, belief, solved: false, rounds, stalled, contradicted };
}
