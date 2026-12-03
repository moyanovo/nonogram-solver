// solver.mjs — Nonogram hybrid solver combining:
//   1. Exact allocation-free DP line solver (lineSolve)
//   2. Tight-bound, underflow-proof Belief Propagation (standard & tempered/fractional rho < 1)
//   3. Damped Primal-Dual / Divide-and-Concur projection splitting (runPD, runWarmKickPD,
//      runSymplecticPD) + Exact Boltzmann Line-Sampling PD (runStochasticPD)
//   4. Tempered-BP zero-error backbone reduction (reduceWithTBP) & adaptive BP-decimation
//   5. Exact Local Repair + pure-JS CDCL SAT solver (2/3-CNF order encoding, 1-UIP, LBD)
// 100% deterministic: zero Math.random(), zero wall-clock calls, strictly work-budgeted.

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

export function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------- Exact Allocation-Free DP Line Solver ----------
export function makeLineScratch(maxL, maxK) {
  return {
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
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
      if (!ok && s >= 0 && emptyBefore[i] === emptyBefore[s]) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] === filledBefore[i] ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] === emptyBefore[i]) {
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
      if (emptyBefore[s + len] !== emptyBefore[s]) continue;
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
      let unk = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const v = grid[base + x];
        rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut, S)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[base + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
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

// ---------- Shared Tight-Bound Line Preprocessing for BP & Projection ----------
function prepLine(known, clueArr) {
  const L = known.length;
  const k = clueArr.length;
  const clue = Int32Array.from(clueArr);
  const pe = new Int32Array(L + 1);
  const pf = new Int32Array(L + 1);
  let unk = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (known[i] === EMPTY ? 1 : 0);
    pf[i + 1] = pf[i] + (known[i] === FILLED ? 1 : 0);
    if (known[i] === UNKNOWN) unk++;
  }
  if (k === 0) {
    if (pf[L] > 0) return null;
    return { L, k: 0, clue, known: known.slice(), pe, pf, lo: new Int32Array(0), hi: new Int32Array(0), trivial: true, fixed: new Uint8Array(L), hasKnown: true, ops: L };
  }
  if (unk === 0) {
    const fixed = new Uint8Array(L);
    for (let i = 0; i < L; i++) fixed[i] = known[i] === FILLED ? 1 : 0;
    return { L, k, clue, known: known.slice(), pe, pf, lo: new Int32Array(0), hi: new Int32Array(0), trivial: true, fixed, hasKnown: true, ops: L };
  }
  const hasKnown = unk < L;
  if (!hasKnown) {
    const lo = new Int32Array(k), hi = new Int32Array(k);
    let pos = 0;
    for (let j = 0; j < k; j++) { lo[j] = pos; pos += clue[j] + 1; }
    pos = L;
    for (let j = k - 1; j >= 0; j--) { pos -= clue[j]; hi[j] = pos; pos -= 1; }
    if (lo[0] > hi[0]) return null;
    let ops = 0;
    for (let j = 0; j < k; j++) ops += hi[j] - lo[j] + 1;
    return { L, k, clue, known: known.slice(), pe, pf, lo, hi, trivial: false, fixed: null, hasKnown: false, ops };
  }
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && known[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && pe[i] === pe[s]) {
        ok = j === 1 ? fwd[s] === 1 : (s >= 1 && known[s - 1] !== FILLED && fwd[prev + s - 1] === 1);
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return null;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = pf[L] === pf[i] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = known[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && pe[e] === pe[i]) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && known[e] !== FILLED && bwd[next + e + 1] === 1);
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const lo = new Int32Array(k), hi = new Int32Array(k);
  let ops = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    let first = -1, last = -1;
    for (let s = 0; s + len <= L; s++) {
      if (pe[s + len] !== pe[s]) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && known[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && known[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      if (first < 0) first = s;
      last = s;
    }
    if (first < 0) return null;
    lo[j] = first; hi[j] = last;
    ops += last - first + 1;
  }
  return { L, k, clue, known: known.slice(), pe, pf, lo, hi, trivial: false, fixed: null, hasKnown: true, ops };
}

export function prepPuzzle(puzzle, knownGrid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowMeta = new Array(H);
  const colMeta = new Array(W);
  const rbuf = new Int8Array(W), cbuf = new Int8Array(H);
  let maxK = 0, lineOps = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rbuf[x] = knownGrid[y * W + x];
    rowMeta[y] = prepLine(rbuf, rows[y]);
    if (!rowMeta[y]) return null;
    lineOps += rowMeta[y].ops;
    if (rows[y].length > maxK) maxK = rows[y].length;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) cbuf[y] = knownGrid[y * W + x];
    colMeta[x] = prepLine(cbuf, cols[x]);
    if (!colMeta[x]) return null;
    lineOps += colMeta[x].ops;
    if (cols[x].length > maxK) maxK = cols[x].length;
  }
  const maxL = Math.max(W, H);
  const S = {
    pref: new Float64Array(maxL + 1),
    dp: new Float64Array((maxK + 1) * (maxL + 1)),
    take: new Uint8Array((maxK + 1) * (maxL + 1)),
    obuf: new Uint8Array(maxL),
    wbuf: new Float64Array(maxL),
    lr: new Float64Array(maxL),
    prefLog: new Float64Array(maxL + 1),
    bw: new Float64Array((maxK + 1) * (maxL + 1)),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 2)),
    diff: new Float64Array(maxL + 1),
    invPrev: new Float64Array(maxK + 2),
    uBuf: new Float64Array(maxL),
    postBuf: new Float64Array(maxL),
  };
  const scale = Math.max(0.25, lineOps / 40000);
  return { puzzle, W, H, N: W * H, knownGrid, rowMeta, colMeta, S, lineOps, scale };
}

// ---------- Cached-Exp Tight-Bound Underflow-Proof Line Marginals ----------
function lineMarginalsLogOdds(meta, logOdds, out, S) {
  const { L, k, clue, known, pe, pf, lo, hi, trivial, fixed, hasKnown } = meta;
  if (trivial) {
    for (let i = 0; i < L; i++) out[i] = fixed[i];
    return 1;
  }
  const { prefLog, bw, fwd, bwd, diff, invPrev } = S;
  let mean = 0;
  for (let i = 0; i < L; i++) mean += logOdds[i];
  mean /= L;
  prefLog[0] = 0;
  let accLog = 0;
  for (let i = 0; i < L; i++) { accLog += logOdds[i] - mean; prefLog[i + 1] = accLog; }

  const W1 = L + 1, W2 = L + 2;

  if (!hasKnown) {
    for (let j = 0; j < k; j++) {
      const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
      let mL = -1e30;
      for (let s = loJ; s <= hiJ; s++) {
        const lw = prefLog[s + len] - prefLog[s];
        if (lw > mL) mL = lw;
      }
      for (let s = loJ; s <= hiJ; s++) bw[bOff + s] = Math.exp((prefLog[s + len] - prefLog[s]) - mL);
    }
    const len0 = clue[0], end0 = hi[0] + len0;
    let acc = 0;
    for (let i = len0; i <= end0; i++) { acc += bw[i - len0]; fwd[W1 + i] = acc; }
    invPrev[1] = 1;
    for (let j = 2; j <= k; j++) {
      const len = clue[j - 1], minI = lo[j - 1] + len, endPlace = hi[j - 1] + len;
      const base = j * W1, prevOff = (j - 1) * W1 - len - 1, bOff = (j - 1) * W1 - len;
      const prevNorm = fwd[(j - 1) * W1 + hi[j - 2] + clue[j - 2]];
      const ip = prevNorm > 0 ? 1 / prevNorm : 1;
      invPrev[j] = ip;
      let a = 0;
      for (let i = minI; i <= endPlace; i++) { a += fwd[prevOff + i] * ip * bw[bOff + i]; fwd[base + i] = a; }
    }
    const total = fwd[k * W1 + L];
    if (!(total > 0)) return 0;

    const loLast = lo[k - 1], hiLast = hi[k - 1], bLast = (k - 1) * W1;
    let bAcc = 0;
    for (let i = hiLast; i >= loLast; i--) { bAcc += bw[bLast + i]; bwd[(k - 1) * W2 + i] = bAcc; }
    for (let j = k - 2; j >= 0; j--) {
      const len = clue[j], loJ = lo[j], hiJ = hi[j];
      const base = j * W2, nextOff = (j + 1) * W2 + len + 1, bOff = j * W1;
      const ip = invPrev[j + 2];
      let ba = 0;
      for (let i = hiJ; i >= loJ; i--) { ba += bwd[nextOff + i] * ip * bw[bOff + i]; bwd[base + i] = ba; }
    }
    for (let c = 0; c < L; c++) out[c] = 0;
    const invTotal = 1 / total;
    for (let j = 0; j < k; j++) {
      const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
      const ipL = invPrev[j + 1], ipR = j < k - 1 ? invPrev[j + 2] : 1;
      const fBase = j * W1 - 1, bBase = (j + 1) * W2 + len + 1;
      for (let c = loJ; c <= hiJ + len; c++) diff[c] = 0;
      for (let s = loJ; s <= hiJ; s++) {
        const left = j === 0 ? 1 : fwd[fBase + s] * ipL;
        const right = j === k - 1 ? 1 : bwd[bBase + s] * ipR;
        const w = left * bw[bOff + s] * right * invTotal;
        diff[s] += w; diff[s + len] -= w;
      }
      let run = 0;
      const endC = hiJ + len;
      for (let c = loJ; c < endC; c++) { run += diff[c]; out[c] += run; }
    }
    for (let c = 0; c < L; c++) { if (out[c] < 0) out[c] = 0; else if (out[c] > 1) out[c] = 1; }
    return total;
  }

  // General case (hasKnown === true)
  for (let j = 0; j < k; j++) {
    const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
    let mL = -1e30;
    for (let s = loJ; s <= hiJ; s++) {
      if (pe[s + len] !== pe[s]) continue;
      const lw = prefLog[s + len] - prefLog[s];
      if (lw > mL) mL = lw;
    }
    for (let s = loJ; s <= hiJ; s++) bw[bOff + s] = pe[s + len] === pe[s] ? Math.exp((prefLog[s + len] - prefLog[s]) - mL) : 0;
  }
  const h0 = hi[0];
  for (let i = 0; i <= h0; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], loJ = lo[j - 1], hiJ = hi[j - 1];
    const minI = loJ + len, maxI = j < k ? hi[j] - 1 : L;
    const base = j * W1, prev = (j - 1) * W1, bOff = (j - 1) * W1;
    let prevMax = 0;
    if (j > 1) {
      const pMin = lo[j - 2] + clue[j - 2], pMax = hiJ - 1;
      for (let i = pMin; i <= pMax; i++) if (fwd[prev + i] > prevMax) prevMax = fwd[prev + i];
    }
    const ip = prevMax > 0 ? 1 / prevMax : 1;
    invPrev[j] = ip;
    fwd[base + minI - 1] = 0;
    for (let i = minI; i <= maxI; i++) {
      let v = known[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
      const s = i - len;
      if (s >= loJ && s <= hiJ && pe[i] === pe[s]) {
        const pv = j === 1 ? (pf[s] === 0 ? 1 : 0) : (s >= 1 && known[s - 1] !== FILLED ? fwd[prev + s - 1] * ip : 0);
        if (pv > 0) v += pv * bw[bOff + s];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (!(total > 0)) return 0;

  const lastMin = lo[k - 1] + clue[k - 1];
  for (let i = lastMin; i <= L; i++) bwd[k * W2 + i] = pf[L] === pf[i] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], loJ = lo[j], hiJ = hi[j];
    const minI = j > 0 ? lo[j - 1] + clue[j - 1] + 1 : 0, maxI = hiJ;
    const base = j * W2, next = (j + 1) * W2, bOff = j * W1;
    const ip = j < k - 1 ? invPrev[j + 2] : 1;
    bwd[base + maxI + 1] = 0;
    for (let i = maxI; i >= minI; i--) {
      let v = known[i] !== FILLED ? bwd[base + i + 1] : 0;
      const e = i + len;
      if (i >= loJ && e <= L && pe[e] === pe[i]) {
        const nv = j === k - 1 ? (pf[L] === pf[e] ? 1 : 0) : (e < L && known[e] !== FILLED ? bwd[next + e + 1] * ip : 0);
        if (nv > 0) v += nv * bw[bOff + i];
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  const invTotal = 1 / total;
  for (let j = 0; j < k; j++) {
    const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
    const ipL = invPrev[j + 1], ipR = j < k - 1 ? invPrev[j + 2] : 1;
    for (let c = loJ; c <= hiJ + len; c++) diff[c] = 0;
    for (let s = loJ; s <= hiJ; s++) {
      if (pe[s + len] !== pe[s]) continue;
      const left = j === 0 ? (pf[s] === 0 ? 1 : 0) : (s >= 1 && known[s - 1] !== FILLED ? fwd[j * W1 + s - 1] * ipL : 0);
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? (pf[L] === pf[e] ? 1 : 0) : (e < L && known[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] * ipR : 0);
      if (right === 0) continue;
      const w = left * bw[bOff + s] * right * invTotal;
      diff[s] += w; diff[e] -= w;
    }
    let run = 0;
    const endC = hiJ + len;
    for (let c = loJ; c < endC; c++) { run += diff[c]; out[c] += run; }
  }
  for (let c = 0; c < L; c++) { if (out[c] < 0) out[c] = 0; else if (out[c] > 1) out[c] = 1; }
  return total;
}

// Resumable standard Loopy BP (linear prob damping, fast warm-startable)
export function runBP(prep, state, opts = {}) {
  const { W, H, N, knownGrid, rowMeta, colMeta, S } = prep;
  const maxSweeps = opts.maxSweeps ?? 40;
  const alpha = opts.alpha ?? 0.6;
  const tol = opts.tol ?? 1e-4;
  const clampLo = opts.clamp ?? 1e-4;
  const clampHi = 1 - clampLo;
  if (!state.rowMsg) {
    state.rowMsg = new Float64Array(N).fill(0.5);
    state.colMsg = new Float64Array(N).fill(0.5);
  }
  const { rowMsg, colMsg } = state;
  const { uBuf, postBuf } = S;
  let sweeps = 0, maxDelta = Infinity;

  for (let s = 0; s < maxSweeps && maxDelta > tol; s++) {
    sweeps++;
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        let v = colMsg[base + x];
        if (v < clampLo) v = clampLo; else if (v > clampHi) v = clampHi;
        uBuf[x] = Math.log(v / (1 - v));
      }
      if (lineMarginalsLogOdds(rowMeta[y], uBuf, postBuf, S) <= 0) return { belief: null, contradiction: true, sweeps };
      for (let x = 0; x < W; x++) {
        const i = base + x;
        if (knownGrid[i] !== UNKNOWN) { rowMsg[i] = knownGrid[i] === FILLED ? 1 : 0; continue; }
        let uu = colMsg[i]; if (uu < clampLo) uu = clampLo; else if (uu > clampHi) uu = clampHi;
        const p = postBuf[x];
        const a = p / uu, b = (1 - p) / (1 - uu);
        let e = a + b > 0 ? a / (a + b) : 0.5;
        if (e < clampLo) e = clampLo; else if (e > clampHi) e = clampHi;
        const nv = (1 - alpha) * rowMsg[i] + alpha * e;
        const d = Math.abs(nv - rowMsg[i]);
        if (d > maxDelta) maxDelta = d;
        rowMsg[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        let v = rowMsg[y * W + x];
        if (v < clampLo) v = clampLo; else if (v > clampHi) v = clampHi;
        uBuf[y] = Math.log(v / (1 - v));
      }
      if (lineMarginalsLogOdds(colMeta[x], uBuf, postBuf, S) <= 0) return { belief: null, contradiction: true, sweeps };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (knownGrid[i] !== UNKNOWN) { colMsg[i] = knownGrid[i] === FILLED ? 1 : 0; continue; }
        let uu = rowMsg[i]; if (uu < clampLo) uu = clampLo; else if (uu > clampHi) uu = clampHi;
        const p = postBuf[y];
        const a = p / uu, b = (1 - p) / (1 - uu);
        let e = a + b > 0 ? a / (a + b) : 0.5;
        if (e < clampLo) e = clampLo; else if (e > clampHi) e = clampHi;
        const nv = (1 - alpha) * colMsg[i] + alpha * e;
        const d = Math.abs(nv - colMsg[i]);
        if (d > maxDelta) maxDelta = d;
        colMsg[i] = nv;
      }
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (knownGrid[i] !== UNKNOWN) { belief[i] = knownGrid[i] === FILLED ? 1 : 0; continue; }
    const a = rowMsg[i], b = colMsg[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return { belief, sweeps, maxDelta, contradiction: false };
}

// Tempered / Fractional BP (attenuates extrinsic log-odds by rho < 1 to cancel 4-cycle over-counting)
const clampP5 = (p) => (p < 1e-5 ? 1e-5 : p > 1 - 1e-5 ? 1 - 1e-5 : p);
const clampL10 = (v) => (v < -10 ? -10 : v > 10 ? 10 : v);

export function runTemperedBP(prep, opts = {}) {
  const { W, H, N, knownGrid, rowMeta, colMeta, S } = prep;
  const maxSweeps = opts.maxSweeps ?? 40;
  const alpha = opts.alpha ?? 0.5;
  const rho = opts.rho ?? 0.72;
  const tol = opts.tol ?? 1e-3;
  const lrRow = new Float64Array(N);
  const lrCol = new Float64Array(N);
  const { uBuf, postBuf } = S;
  let sweeps = 0;

  for (let s = 0; s < maxSweeps; s++) {
    sweeps++;
    let maxD = 0;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) uBuf[x] = lrCol[base + x];
      if (lineMarginalsLogOdds(rowMeta[y], uBuf, postBuf, S) <= 0) return { belief: null, contradiction: true, sweeps };
      for (let x = 0; x < W; x++) {
        const i = base + x;
        if (knownGrid[i] !== UNKNOWN) continue;
        const p = clampP5(postBuf[x]);
        const ext = clampL10(rho * (Math.log(p / (1 - p)) - uBuf[x]));
        const nv = (1 - alpha) * lrRow[i] + alpha * ext;
        const d = Math.abs(nv - lrRow[i]); if (d > maxD) maxD = d;
        lrRow[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) uBuf[y] = lrRow[y * W + x];
      if (lineMarginalsLogOdds(colMeta[x], uBuf, postBuf, S) <= 0) return { belief: null, contradiction: true, sweeps };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (knownGrid[i] !== UNKNOWN) continue;
        const p = clampP5(postBuf[y]);
        const ext = clampL10(rho * (Math.log(p / (1 - p)) - uBuf[y]));
        const nv = (1 - alpha) * lrCol[i] + alpha * ext;
        const d = Math.abs(nv - lrCol[i]); if (d > maxD) maxD = d;
        lrCol[i] = nv;
      }
    }
    if (maxD < tol) break;
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (knownGrid[i] !== UNKNOWN) belief[i] = knownGrid[i] === FILLED ? 1 : 0;
    else belief[i] = 1 / (1 + Math.exp(-clampL10(lrRow[i] + lrCol[i])));
  }
  return { belief, sweeps, contradiction: false };
}

// Zero-error backbone reduction via Tempered BP (rho = 0.65 -> 0.72) + lineSolve
export function reduceWithTBP(puzzle, known0, maxWorkBudget = 2200) {
  const N = puzzle.width * puzzle.height;
  const g = known0.slice();
  let workUsed = 0;
  for (const rho of [0.65, 0.72]) {
    for (let r = 0; r < 15 && workUsed < maxWorkBudget; r++) {
      const prep = prepPuzzle(puzzle, g);
      if (!prep) return { grid: known0.slice(), solved: false, workUsed };
      const sw = r === 0 ? 40 : 12;
      const br = runTemperedBP(prep, { maxSweeps: sw, alpha: 0.5, rho, tol: 0 });
      workUsed += br.sweeps * 5.0 * prep.scale;
      if (br.contradiction || !br.belief) break;
      const bel = br.belief;
      const order = [];
      for (let i = 0; i < N; i++) if (g[i] === UNKNOWN && Math.abs(bel[i] - 0.5) >= 0.49) order.push(i);
      if (order.length === 0) break;
      order.sort((a, b) => Math.abs(bel[b] - 0.5) - Math.abs(bel[a] - 0.5) || a - b);
      const take = Math.min(order.length, Math.max(1, Math.floor(order.length * 0.5)), 120);
      const cp = g.slice();
      for (let k = 0; k < take; k++) g[order[k]] = bel[order[k]] >= 0.5 ? FILLED : EMPTY;
      const ls = lineSolve(puzzle, g, 50000);
      if (ls.status === 'solved' && verify(puzzle, g)) return { grid: g, solved: true, workUsed };
      if (ls.status === 'contradiction') { g.set(cp); break; }
    }
  }
  return { grid: g, solved: false, workUsed };
}

// ---------- Fast Exact Hard Line Projection ----------
const NEG_INF = -1e30;

function projectLineFromPref(meta, out, S) {
  const { L, k, clue, lo, hi, hasKnown } = meta;
  const { pref, dp, take } = S;
  const W1 = L + 1;
  if (!hasKnown) {
    const len0 = clue[0], end0 = hi[0] + len0;
    let cur = NEG_INF;
    for (let i = len0; i <= end0; i++) {
      const v1 = pref[i] - pref[i - len0];
      if (v1 > cur) { cur = v1; take[W1 + i] = 1; } else take[W1 + i] = 0;
      dp[W1 + i] = cur;
    }
    for (let j = 2; j <= k; j++) {
      const len = clue[j - 1], minI = lo[j - 1] + len, endPlace = hi[j - 1] + len;
      const base = j * W1, prevOff = (j - 1) * W1 - len - 1;
      let c = NEG_INF;
      for (let i = minI; i <= endPlace; i++) {
        const v1 = dp[prevOff + i] + pref[i] - pref[i - len];
        if (v1 > c) { c = v1; take[base + i] = 1; } else take[base + i] = 0;
        dp[base + i] = c;
      }
    }
  } else {
    const { known, pe, pf } = meta;
    const h0 = hi[0];
    for (let i = 0; i <= h0; i++) dp[i] = pf[i] === 0 ? 0 : NEG_INF;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], loJ = lo[j - 1], hiJ = hi[j - 1];
      const minI = loJ + len, maxI = j < k ? hi[j] - 1 : L;
      const base = j * W1, prev = (j - 1) * W1;
      dp[base + minI - 1] = NEG_INF;
      for (let i = minI; i <= maxI; i++) {
        let best = known[i - 1] !== FILLED ? dp[base + i - 1] : NEG_INF, ch = 0;
        const s = i - len;
        if (s >= loJ && s <= hiJ && pe[i] === pe[s]) {
          let cand;
          if (j === 1) cand = pf[s] === 0 ? (pref[i] - pref[s]) : NEG_INF;
          else if (s >= 1 && known[s - 1] !== FILLED) {
            const pv = dp[prev + s - 1];
            cand = pv > NEG_INF * 0.5 ? pv + (pref[i] - pref[s]) : NEG_INF;
          } else cand = NEG_INF;
          if (cand > best) { best = cand; ch = 1; }
        }
        dp[base + i] = best; take[base + i] = ch;
      }
    }
  }
  for (let i = 0; i < L; i++) out[i] = 0;
  let j = k, i = L;
  while (j > 0) {
    if (take[j * W1 + i] === 1) {
      const len = clue[j - 1], s = i - len;
      for (let t = s; t < i; t++) out[t] = 1;
      j--; i = s - 1;
    } else i--;
  }
}

export function projectRows(prep, wGrid, outGrid) {
  const { W, H, rowMeta, S } = prep;
  const { pref, obuf } = S;
  for (let y = 0; y < H; y++) {
    const m = rowMeta[y], base = y * W;
    if (m.trivial) { const f = m.fixed; for (let x = 0; x < W; x++) outGrid[base + x] = f[x]; continue; }
    let acc = 0; pref[0] = 0;
    for (let x = 0; x < W; x++) { acc += wGrid[base + x]; pref[x + 1] = acc; }
    projectLineFromPref(m, obuf, S);
    for (let x = 0; x < W; x++) outGrid[base + x] = obuf[x];
  }
}

export function projectCols(prep, wGrid, outGrid) {
  const { W, H, colMeta, S } = prep;
  const { pref, obuf } = S;
  for (let x = 0; x < W; x++) {
    const m = colMeta[x];
    if (m.trivial) { const f = m.fixed; for (let y = 0; y < H; y++) outGrid[y * W + x] = f[y]; continue; }
    let acc = 0; pref[0] = 0;
    for (let y = 0; y < H; y++) { acc += wGrid[y * W + x]; pref[y + 1] = acc; }
    projectLineFromPref(m, obuf, S);
    for (let y = 0; y < H; y++) outGrid[y * W + x] = obuf[y];
  }
}

export function toGrid(bin) {
  const g = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) g[i] = bin[i] ? FILLED : EMPTY;
  return g;
}

// ---------- Damped Primal-Dual / Divide-and-Concur (with optional WarmKick / GS-Mix) ----------
export function runPD(prep, opts = {}) {
  const { puzzle, N, knownGrid } = prep;
  const maxIters = opts.maxIters ?? 800;
  const stagLimit = opts.stagLimit ?? 250;
  const beta = opts.beta ?? 0.8;
  const eta = opts.eta ?? 0.4;
  const decay = opts.decay ?? 0.99;
  const noise = opts.noise ?? 0.05;
  const gsMix = opts.gsMix ?? 0.0;
  const gsU = opts.gsU ?? 0.0;
  const kickStag = opts.kickStag ?? 0; // if >0, WarmKick instead of stopping on stagnation
  const kickMode = opts.kickMode ?? 'escalate'; // 'escalate' | 'bpblend' | 'uniform'
  const seed = opts.seed ?? 1234567;
  const initVec = opts.initVec ?? null;

  let rs = (seed >>> 0) || 0x12345678;
  const inv2p32 = 1 / 4294967296;

  const x = new Float64Array(N);
  const u = new Float64Array(N);
  const wA = new Float64Array(N);
  const wB = new Float64Array(N);
  const a = new Uint8Array(N);
  const b = new Uint8Array(N);
  const tmp = new Uint8Array(N);
  const bestA = new Uint8Array(N);
  const bestB = new Uint8Array(N);
  const bestMark = new Int32Array(N);
  const lastDiffMark = new Int32Array(N);

  for (let i = 0; i < N; i++) {
    if (knownGrid[i] === FILLED) x[i] = 1.0;
    else if (knownGrid[i] === EMPTY) x[i] = 0.0;
    else {
      rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
      const r = (rs >>> 0) * inv2p32 - 0.5;
      x[i] = initVec ? initVec[i] + r * 0.02 : 0.5 + r * 0.5;
    }
  }
  if (gsU !== 0) projectCols(prep, x, b);

  let minDiff = N + 1, localMin = N + 1, bestIter = 0, sinceBest = 0, sinceLocal = 0, kicks = 0;
  const oneMinusB = 1 - beta, halfB = 0.5 * beta;
  let itersRun = 0;

  for (let it = 1; it <= maxIters; it++) {
    itersRun = it;
    if (noise > 0) {
      for (let i = 0; i < N; i++) {
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        wA[i] = x[i] + u[i] + ((rs >>> 0) * inv2p32 - 0.5) * noise;
      }
    } else {
      for (let i = 0; i < N; i++) wA[i] = x[i] + u[i];
    }
    projectRows(prep, wA, a);

    if (gsU !== 0) {
      for (let i = 0; i < N; i++) {
        const um = u[i] + gsU * eta * (b[i] - a[i]);
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        wB[i] = x[i] - um + ((rs >>> 0) * inv2p32 - 0.5) * noise;
      }
    } else if (gsMix !== 0) {
      const om = 1 - gsMix;
      for (let i = 0; i < N; i++) {
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        wB[i] = om * x[i] + gsMix * a[i] - u[i] + ((rs >>> 0) * inv2p32 - 0.5) * noise;
      }
    } else if (noise > 0) {
      for (let i = 0; i < N; i++) {
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        wB[i] = x[i] - u[i] + ((rs >>> 0) * inv2p32 - 0.5) * noise;
      }
    } else {
      for (let i = 0; i < N; i++) wB[i] = x[i] - u[i];
    }
    projectCols(prep, wB, b);

    let d = 0;
    for (let i = 0; i < N; i++) {
      if (a[i] !== b[i]) { d++; lastDiffMark[i] = it; }
    }
    if (d < minDiff) {
      minDiff = d;
      bestIter = it;
      sinceBest = 0;
      bestA.set(a);
      bestB.set(b);
      bestMark.set(lastDiffMark);
    } else {
      sinceBest++;
    }
    if (d < localMin) { localMin = d; sinceLocal = 0; } else sinceLocal++;

    if (d === 0) {
      const sol = toGrid(a);
      if (verify(puzzle, sol)) return { solved: true, sol, iters: it, minDiff: 0 };
    } else if (d <= 24) {
      const ga = toGrid(a);
      if (verify(puzzle, ga)) return { solved: true, sol: ga, iters: it, minDiff: 0 };
      const gb = toGrid(b);
      if (verify(puzzle, gb)) return { solved: true, sol: gb, iters: it, minDiff: 0 };
      for (let i = 0; i < N; i++) wB[i] = a[i];
      projectCols(prep, wB, tmp);
      let d2 = 0; for (let i = 0; i < N; i++) if (a[i] !== tmp[i]) d2++;
      if (d2 === 0) {
        const g2 = toGrid(tmp);
        if (verify(puzzle, g2)) return { solved: true, sol: g2, iters: it, minDiff: 0 };
      }
    }

    if (kickStag === 0 && sinceBest >= stagLimit) break;

    for (let i = 0; i < N; i++) {
      x[i] = oneMinusB * x[i] + halfB * (a[i] + b[i]);
      u[i] = decay * u[i] + eta * (b[i] - a[i]);
    }

    if (kickStag > 0 && sinceLocal >= kickStag) {
      kicks++;
      sinceLocal = 0;
      localMin = N + 1;
      if (kickMode === 'escalate') {
        const lvl = (kicks - 1) % 4;
        const blur = [0.75, 0.55, 0.35, 0.15][lvl];
        const amp = [0.30, 0.50, 0.70, 0.90][lvl];
        const ud = [0.25, 0.10, 0.0, 0.0][lvl];
        for (let i = 0; i < N; i++) {
          if (knownGrid[i] !== UNKNOWN) continue;
          rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
          x[i] = 0.5 + blur * (x[i] - 0.5) + ((rs >>> 0) * inv2p32 - 0.5) * amp;
          u[i] *= ud;
        }
      } else if (kickMode === 'bpblend') {
        const lvl = (kicks - 1) % 3;
        const wbp = [0.35, 0.65, 0.0][lvl];
        const amp = [0.35, 0.45, 0.80][lvl];
        for (let i = 0; i < N; i++) {
          if (knownGrid[i] !== UNKNOWN) continue;
          rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
          const base = initVec ? (1 - wbp) * x[i] + wbp * initVec[i] : x[i];
          x[i] = 0.5 + 0.65 * (base - 0.5) + ((rs >>> 0) * inv2p32 - 0.5) * amp;
          u[i] *= 0.15;
        }
      } else {
        for (let i = 0; i < N; i++) {
          if (knownGrid[i] !== UNKNOWN) continue;
          rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
          x[i] = 0.5 + 0.7 * (x[i] - 0.5) + ((rs >>> 0) * inv2p32 - 0.5) * 0.35;
          u[i] *= 0.25;
        }
      }
    }
  }
  return { solved: false, sol: null, iters: itersRun, minDiff, bestIter, bestA, bestB, bestMark };
}

// ---------- Exact Boltzmann Line-Sampling PD (Stochastic PD) ----------
function sampleLineBoltzmann(meta, w, invT, out, S, rng) {
  const { L, k, clue, known, pe, pf, lo, hi, trivial, fixed, hasKnown } = meta;
  if (trivial) { for (let i = 0; i < L; i++) out[i] = fixed[i]; return; }
  const { prefLog, bw, fwd, invPrev } = S;
  let mean = 0;
  for (let i = 0; i < L; i++) mean += w[i];
  mean /= L;
  prefLog[0] = 0;
  let accLog = 0;
  for (let i = 0; i < L; i++) { accLog += invT * (w[i] - mean); prefLog[i + 1] = accLog; }

  const W1 = L + 1;
  if (!hasKnown) {
    for (let j = 0; j < k; j++) {
      const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
      let mL = -1e30;
      for (let s = loJ; s <= hiJ; s++) { const lw = prefLog[s + len] - prefLog[s]; if (lw > mL) mL = lw; }
      for (let s = loJ; s <= hiJ; s++) bw[bOff + s] = Math.exp((prefLog[s + len] - prefLog[s]) - mL);
    }
    const len0 = clue[0], end0 = hi[0] + len0;
    let acc = 0;
    for (let i = len0; i <= end0; i++) { acc += bw[i - len0]; fwd[W1 + i] = acc; }
    invPrev[1] = 1;
    for (let j = 2; j <= k; j++) {
      const len = clue[j - 1], minI = lo[j - 1] + len, endPlace = hi[j - 1] + len;
      const base = j * W1, prevOff = (j - 1) * W1 - len - 1, bOff = (j - 1) * W1 - len;
      const prevNorm = fwd[(j - 1) * W1 + hi[j - 2] + clue[j - 2]];
      const ip = prevNorm > 0 ? 1 / prevNorm : 1;
      invPrev[j] = ip;
      let a = 0;
      for (let i = minI; i <= endPlace; i++) { a += fwd[prevOff + i] * ip * bw[bOff + i]; fwd[base + i] = a; }
    }
    for (let i = 0; i < L; i++) out[i] = 0;
    let i = L;
    for (let j = k; j >= 1; j--) {
      const len = clue[j - 1], loJ = lo[j - 1], hiJ = Math.min(hi[j - 1], i - len);
      const bOff = (j - 1) * W1, prevBase = (j - 1) * W1 - 1, ip = invPrev[j];
      const total = fwd[j * W1 + Math.min(i, hi[j - 1] + len)];
      const r = rng() * total;
      let chosenS = loJ, cum = 0;
      for (let s = loJ; s <= hiJ; s++) {
        const wPlace = (j === 1 ? 1 : fwd[prevBase + s] * ip) * bw[bOff + s];
        if (wPlace > 0) chosenS = s;
        cum += wPlace;
        if (cum >= r) break;
      }
      for (let t = chosenS; t < chosenS + len; t++) out[t] = 1;
      i = chosenS - 1;
    }
    return;
  }

  for (let j = 0; j < k; j++) {
    const len = clue[j], loJ = lo[j], hiJ = hi[j], bOff = j * W1;
    let mL = -1e30;
    for (let s = loJ; s <= hiJ; s++) if (pe[s + len] === pe[s]) { const lw = prefLog[s + len] - prefLog[s]; if (lw > mL) mL = lw; }
    for (let s = loJ; s <= hiJ; s++) bw[bOff + s] = pe[s + len] === pe[s] ? Math.exp((prefLog[s + len] - prefLog[s]) - mL) : 0;
  }
  const h0 = hi[0];
  for (let i = 0; i <= h0; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], loJ = lo[j - 1], hiJ = hi[j - 1];
    const minI = loJ + len, maxI = j < k ? hi[j] - 1 : L;
    const base = j * W1, prev = (j - 1) * W1, bOff = (j - 1) * W1;
    let prevMax = 0;
    if (j > 1) { const pMin = lo[j - 2] + clue[j - 2], pMax = hiJ - 1; for (let i = pMin; i <= pMax; i++) if (fwd[prev + i] > prevMax) prevMax = fwd[prev + i]; }
    const ip = prevMax > 0 ? 1 / prevMax : 1;
    invPrev[j] = ip;
    fwd[base + minI - 1] = 0;
    for (let i = minI; i <= maxI; i++) {
      let v = known[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
      const s = i - len;
      if (s >= loJ && s <= hiJ && pe[i] === pe[s]) {
        const pv = j === 1 ? (pf[s] === 0 ? 1 : 0) : (s >= 1 && known[s - 1] !== FILLED ? fwd[prev + s - 1] * ip : 0);
        if (pv > 0) v += pv * bw[bOff + s];
      }
      fwd[base + i] = v;
    }
  }
  for (let i = 0; i < L; i++) out[i] = 0;
  let j = k, i = L;
  while (j > 0) {
    const len = clue[j - 1], loJ = lo[j - 1], hiJ = hi[j - 1];
    const base = j * W1, prev = (j - 1) * W1, bOff = (j - 1) * W1, ip = invPrev[j];
    const vSkip = known[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
    let vTake = 0;
    const s = i - len;
    if (s >= loJ && s <= hiJ && pe[i] === pe[s]) {
      const pv = j === 1 ? (pf[s] === 0 ? 1 : 0) : (s >= 1 && known[s - 1] !== FILLED ? fwd[prev + s - 1] * ip : 0);
      vTake = pv * bw[bOff + s];
    }
    if (vTake > 0 && (vSkip === 0 || rng() * (vSkip + vTake) < vTake)) {
      for (let t = s; t < i; t++) out[t] = 1;
      j--; i = s - 1;
    } else i--;
  }
}

export function runStochasticPD(prep, opts = {}) {
  const { puzzle, W, H, N, knownGrid, rowMeta, colMeta, S } = prep;
  const maxIters = opts.maxIters ?? 1800;
  const beta = opts.beta ?? 0.8;
  const eta = opts.eta ?? 0.4;
  const decay = opts.decay ?? 0.99;
  const invT0 = opts.invT0 ?? 5.0;
  const invTMax = opts.invTMax ?? 28.0;
  const invTCycle = opts.invTCycle ?? 0;
  const seed = opts.seed ?? 8888;
  const initVec = opts.initVec ?? null;

  let rs = (seed >>> 0) || 1;
  const inv2p32 = 1 / 4294967296;
  const rng = () => { rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5; return (rs >>> 0) * inv2p32; };

  const x = new Float64Array(N), u = new Float64Array(N);
  const wA = new Float64Array(N), wB = new Float64Array(N);
  const a = new Uint8Array(N), b = new Uint8Array(N);
  const { wbuf, obuf } = S;

  for (let i = 0; i < N; i++) {
    if (knownGrid[i] === FILLED) x[i] = 1;
    else if (knownGrid[i] === EMPTY) x[i] = 0;
    else x[i] = initVec ? initVec[i] : 0.5;
  }

  let minDiff = N + 1;
  const oneMinusB = 1 - beta, halfB = 0.5 * beta;
  for (let it = 1; it <= maxIters; it++) {
    const invT = invTCycle > 0
      ? invT0 + (invTMax - invT0) * (((it - 1) % invTCycle) / invTCycle)
      : invT0 + (invTMax - invT0) * (it / maxIters);

    for (let i = 0; i < N; i++) { wA[i] = x[i] + u[i]; wB[i] = x[i] - u[i]; }
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x0 = 0; x0 < W; x0++) wbuf[x0] = wA[base + x0];
      sampleLineBoltzmann(rowMeta[y], wbuf, invT, obuf, S, rng);
      for (let x0 = 0; x0 < W; x0++) a[base + x0] = obuf[x0];
    }
    for (let x0 = 0; x0 < W; x0++) {
      for (let y = 0; y < H; y++) wbuf[y] = wB[y * W + x0];
      sampleLineBoltzmann(colMeta[x0], wbuf, invT, obuf, S, rng);
      for (let y = 0; y < H; y++) b[y * W + x0] = obuf[y];
    }
    let d = 0;
    for (let i = 0; i < N; i++) if (a[i] !== b[i]) d++;
    if (d < minDiff) minDiff = d;
    if (d === 0) {
      const g = toGrid(a);
      if (verify(puzzle, g)) return { solved: true, sol: g, iters: it, minDiff: 0 };
    } else if (d <= 20) {
      const ga = toGrid(a); if (verify(puzzle, ga)) return { solved: true, sol: ga, iters: it, minDiff: 0 };
      const gb = toGrid(b); if (verify(puzzle, gb)) return { solved: true, sol: gb, iters: it, minDiff: 0 };
    }
    for (let i = 0; i < N; i++) {
      x[i] = oneMinusB * x[i] + halfB * (a[i] + b[i]);
      u[i] = decay * u[i] + eta * (b[i] - a[i]);
    }
  }
  return { solved: false, sol: null, iters: maxIters, minDiff };
}

// ---------- Direct 2/3-CNF Order Encoder + Pure-JS CDCL SAT Solver ----------
const LIT_TRUE = -1;
const LIT_FALSE = -2;

export function encodePuzzle(puzzle, known = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  let nVars = N;
  const units = [];
  const binPairs = [];
  const longClauses = [];
  const yPhases = [];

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
    if (a === LIT_FALSE) return add2(b, c);
    if (b === LIT_FALSE) return add2(a, c);
    if (c === LIT_FALSE) return add2(a, b);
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
    emptyBefore[0] = 0; filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (lineKnown[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (lineKnown[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) cntFwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cntFwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ways = lineKnown[i - 1] !== FILLED ? cntFwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] === emptyBefore[s]) {
          if (j === 1) ways += cntFwd[s];
          else if (s >= 1 && lineKnown[s - 1] !== FILLED) ways += cntFwd[prev + s - 1];
        }
        cntFwd[base + i] = ways;
      }
    }
    const total = cntFwd[k * W1 + L];
    if (!(total > 0)) return false;

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) cntBwd[k * W2 + i] = filledBefore[L] === filledBefore[i] ? 1 : 0;
    for (let j = 0; j < k; j++) cntBwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ways = lineKnown[i] !== FILLED ? cntBwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && emptyBefore[e] === emptyBefore[i]) {
          if (j === k - 1) ways += cntBwd[k * W2 + e];
          else if (e < L && lineKnown[e] !== FILLED) ways += cntBwd[next + e + 1];
        }
        cntBwd[base + i] = ways;
      }
    }
    const lo = new Int32Array(k), hi = new Int32Array(k);
    const Y = Array.from({ length: k }, () => new Int32Array(L));
    for (let i = 0; i <= L; i++) fillProb[i] = 0;

    for (let j = 0; j < k; j++) {
      const len = clue[j];
      let firstP = -1, lastP = -1;
      for (let p = 0; p + len <= L; p++) {
        if (emptyBefore[p + len] !== emptyBefore[p]) continue;
        const left = j === 0 ? cntFwd[p] : (p >= 1 && lineKnown[p - 1] !== FILLED ? cntFwd[j * W1 + p - 1] : 0);
        if (left === 0) continue;
        const e = p + len;
        const right = j === k - 1 ? cntBwd[k * W2 + e] : (e < L && lineKnown[e] !== FILLED ? cntBwd[(j + 1) * W2 + e + 1] : 0);
        if (right === 0) continue;
        if (firstP < 0) firstP = p;
        lastP = p;
        const prob = (left * right) / total;
        fillProb[p] += prob; fillProb[e] -= prob;
      }
      if (firstP < 0) return false;
      lo[j] = firstP; hi[j] = lastP;
      let cumProb = 0, prevLit = LIT_FALSE;
      for (let p = firstP; p < lastP; p++) {
        let prob = 0;
        if (emptyBefore[p + len] === emptyBefore[p]) {
          const left = j === 0 ? cntFwd[p] : (p >= 1 && lineKnown[p - 1] !== FILLED ? cntFwd[j * W1 + p - 1] : 0);
          if (left > 0) {
            const e = p + len;
            const right = j === k - 1 ? cntBwd[k * W2 + e] : (e < L && lineKnown[e] !== FILLED ? cntBwd[(j + 1) * W2 + e + 1] : 0);
            if (right > 0) prob = (left * right) / total;
          }
        }
        if (prob > 0) {
          cumProb += prob;
          const lit = (nVars++) << 1;
          Y[j][p] = lit;
          yPhases.push(cumProb >= 0.5 ? 1 : 0);
          prevLit = lit;
        } else {
          Y[j][p] = prevLit;
        }
      }
    }
    let runP = 0;
    for (let i = 0; i < L; i++) { runP += fillProb[i]; outProb[i] = runP < 0 ? 0 : runP > 1 ? 1 : runP; }
    const ylit = (j, p) => (p < lo[j] ? LIT_FALSE : p >= hi[j] ? LIT_TRUE : Y[j][p]);

    for (let j = 0; j < k; j++) for (let p = lo[j]; p < hi[j]; p++) if (!add2(neg(ylit(j, p)), ylit(j, p + 1))) return false;
    for (let j = 0; j + 1 < k; j++) {
      const gap = clue[j] + 1;
      for (let p = lo[j + 1]; p < hi[j + 1]; p++) if (!add2(neg(ylit(j + 1, p)), ylit(j, p - gap))) return false;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j], iEnd = hi[j] + len;
      for (let i = lo[j]; i < iEnd; i++) if (!add3(neg(ylit(j, i)), ylit(j, i - len), cellLit[xv[i]])) return false;
    }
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

  const xv = new Int32Array(maxL), lineKnown = new Int8Array(maxL), lineProb = new Float64Array(maxL);
  for (let y = 0; y < H; y++) {
    const base = y * W;
    for (let x = 0; x < W; x++) { xv[x] = base + x; lineKnown[x] = known ? known[base + x] : UNKNOWN; }
    if (!encodeLine(W, rows[y], xv, lineKnown, lineProb)) return null;
    for (let x = 0; x < W; x++) rowCellProb[base + x] = lineProb[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { const idx = y * W + x; xv[y] = idx; lineKnown[y] = known ? known[idx] : UNKNOWN; }
    if (!encodeLine(H, cols[x], xv, lineKnown, lineProb)) return null;
    for (let y = 0; y < H; y++) colCellProb[y * W + x] = lineProb[y];
  }

  const initPhases = new Uint8Array(nVars);
  for (let i = 0; i < N; i++) {
    const a = rowCellProb[i], b = colCellProb[i];
    const num = a * b, den = num + (1 - a) * (1 - b);
    initPhases[i] = (den > 0 ? num / den : 0.5) >= 0.5 ? 1 : 0;
  }
  for (let i = N; i < nVars; i++) initPhases[i] = yPhases[i - N];
  return { nVars, nCells: N, units, binPairs, longClauses, initPhases };
}

export function createCDCLSolver(enc, opts = {}) {
  const nVars = enc.nVars;
  const varDecay = opts.varDecay ?? 0.88;
  const clauseDecay = opts.clauseDecay ?? 0.999;
  const glucoseMinConfl = opts.glucoseMinConfl ?? 50;
  const glucoseRatio = opts.glucoseRatio ?? 0.8;
  const rephaseInterval = opts.rephaseInterval ?? 5000;

  const val = new Int8Array(nVars * 2);
  const level = new Int32Array(nVars);
  const reason = new Int32Array(nVars).fill(-1);
  const phase = new Uint8Array(enc.initPhases);
  const initPhases = enc.initPhases;
  const bestPhase = new Uint8Array(enc.initPhases);
  const activity = new Float64Array(nVars);
  if (opts.cellActBoost) for (let v = 0; v < enc.nCells; v++) activity[v] = opts.cellActBoost;

  const trail = new Int32Array(nVars);
  const trailLim = new Int32Array(nVars);
  let trailTop = 0, decLevel = 0, qhead = 0, qheadBin = 0;

  const binWatches = Array.from({ length: nVars * 2 }, () => []);
  const bp = enc.binPairs;
  for (let i = 0; i < bp.length; i += 2) {
    const a = bp[i], b = bp[i + 1];
    binWatches[a].push(b); binWatches[b].push(a);
  }

  const longIn = enc.longClauses;
  const nClausesInit = longIn.length;
  let totalLits = 0;
  for (let i = 0; i < nClausesInit; i++) totalLits += longIn[i].length;

  let cdata = new Int32Array(Math.max(4096, totalLits * 2));
  let coff = new Int32Array(Math.max(1024, nClausesInit * 2));
  let clen = new Int32Array(coff.length);
  let clbd = new Int32Array(coff.length);
  let learntA = new Uint8Array(coff.length);
  let clauseActA = new Float32Array(coff.length);
  let cdataLen = 0, nClauses = 0, nClauses0 = 0;

  const ensureClauseCap = (needLits) => {
    if (cdataLen + needLits > cdata.length) {
      const nd = new Int32Array(Math.max(cdata.length * 2, cdataLen + needLits));
      nd.set(cdata.subarray(0, cdataLen)); cdata = nd;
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

  const watches = Array.from({ length: nVars * 2 }, () => []);
  let unsatAtInit = false;
  for (let i = 0; i < nClausesInit; i++) {
    const cl = longIn[i], L = cl.length;
    if (L === 0) { unsatAtInit = true; break; }
    if (L === 1) { enc.units.push(cl[0]); continue; }
    if (L === 2) { binWatches[cl[0]].push(cl[1]); binWatches[cl[1]].push(cl[0]); continue; }
    ensureClauseCap(L);
    const ci = nClauses++;
    coff[ci] = cdataLen; clen[ci] = L; clbd[ci] = 0; learntA[ci] = 0; clauseActA[ci] = 0;
    for (let k = 0; k < L; k++) cdata[cdataLen++] = cl[k];
    watches[cl[0]].push(cl[1], ci);
    watches[cl[1]].push(cl[0], ci);
  }
  nClauses0 = nClauses;

  const enqueue = (lit, rsn) => {
    const v = lit >>> 1;
    val[lit] = 1; val[lit ^ 1] = -1;
    level[v] = decLevel;
    reason[v] = decLevel === 0 ? -1 : rsn;
    phase[v] = (lit & 1) ^ 1;
    trail[trailTop++] = lit;
  };
  for (let i = 0; i < enc.units.length; i++) {
    const lit = enc.units[i], vq = val[lit];
    if (vq === -1) { unsatAtInit = true; break; }
    if (vq === 0) enqueue(lit, -1);
  }

  const heap = new Int32Array(nVars), heapPos = new Int32Array(nVars);
  let heapLen = 0;
  const heapUp = (i) => {
    const v = heap[i], av = activity[v];
    while (i > 0) {
      const p = (i - 1) >> 1, pv = heap[p], ap = activity[pv];
      if (av > ap || (av === ap && v < pv)) { heap[i] = pv; heapPos[pv] = i; i = p; } else break;
    }
    heap[i] = v; heapPos[v] = i;
  };
  const heapDown = (i) => {
    const v = heap[i], av = activity[v], half = heapLen >> 1;
    while (i < half) {
      let c = (i << 1) + 1, cv = heap[c], ac = activity[cv];
      const r = c + 1;
      if (r < heapLen) { const rv = heap[r], ar = activity[rv]; if (ar > ac || (ar === ac && rv < cv)) { c = r; cv = rv; ac = ar; } }
      if (ac > av || (ac === av && cv < v)) { heap[i] = cv; heapPos[cv] = i; i = c; } else break;
    }
    heap[i] = v; heapPos[v] = i;
  };
  for (let v = 0; v < nVars; v++) {
    if (val[v << 1] === 0) { heap[heapLen] = v; heapPos[v] = heapLen; heapUp(heapLen++); } else heapPos[v] = -1;
  }
  const heapPop = () => {
    const top = heap[0]; heapPos[top] = -1;
    const last = heap[--heapLen];
    if (heapLen > 0) { heap[0] = last; heapPos[last] = 0; heapDown(0); }
    return top;
  };
  const heapPush = (v) => { if (heapPos[v] >= 0) return; heapPos[v] = heapLen; heap[heapLen] = v; heapUp(heapLen++); };

  let varInc = 1.0, clauseInc = 1.0;
  const bumpVar = (v) => {
    const a = activity[v] + varInc; activity[v] = a;
    if (a > 1e100) { for (let i = 0; i < nVars; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
    const pos = heapPos[v]; if (pos >= 0) heapUp(pos);
  };
  const bumpClause = (ci) => {
    const a = clauseActA[ci] + clauseInc; clauseActA[ci] = a;
    if (a > 1e20) { for (let i = nClauses0; i < nClauses; i++) clauseActA[i] *= 1e-20; clauseInc *= 1e-20; }
  };

  let conflicts = 0, decisions = 0, propagations = 0;
  let status = unsatAtInit ? 'unsat' : 'running';
  let conflType = 0, conflA = 0, conflB = 0, conflCi = -1;

  function propagate() {
    for (;;) {
      while (qheadBin < trailTop) {
        const p = trail[qheadBin++]; propagations++;
        const fl = p ^ 1, bw = binWatches[fl], bn = bw.length;
        for (let i = 0; i < bn; i++) {
          const q = bw[i], vq = val[q];
          if (vq === 1) continue;
          if (vq === -1) { conflType = 1; conflA = fl; conflB = q; return true; }
          enqueue(q, -fl - 2);
        }
      }
      if (qhead >= trailTop) break;
      const p = trail[qhead++], fl = p ^ 1, ws = watches[fl], wn = ws.length;
      let i = 0, j = 0;
      while (i < wn) {
        const blocker = ws[i], ci = ws[i + 1]; i += 2;
        if (val[blocker] === 1) { ws[j++] = blocker; ws[j++] = ci; continue; }
        const o = coff[ci], L = clen[ci];
        if (cdata[o] === fl) { cdata[o] = cdata[o + 1]; cdata[o + 1] = fl; }
        const first = cdata[o], vf = val[first];
        if (vf === 1) { ws[j++] = first; ws[j++] = ci; continue; }
        let found = -1;
        if (L === 3) {
          const third = cdata[o + 2];
          if (val[third] !== -1) { cdata[o + 1] = third; cdata[o + 2] = fl; watches[third].push(first, ci); continue; }
        } else {
          for (let k = 2; k < L; k++) if (val[cdata[o + k]] !== -1) { found = k; break; }
          if (found !== -1) { const w = cdata[o + found]; cdata[o + 1] = w; cdata[o + found] = fl; watches[w].push(first, ci); continue; }
        }
        ws[j++] = first; ws[j++] = ci;
        if (vf === -1) {
          while (i < wn) { ws[j++] = ws[i++]; ws[j++] = ws[i++]; }
          ws.length = j; conflType = 2; conflCi = ci; return true;
        }
        enqueue(first, ci);
      }
      ws.length = j;
    }
    return false;
  }

  const seen = new Uint8Array(nVars), learntBuf = new Int32Array(nVars + 1);
  const toClear = new Int32Array(nVars + 1), workStack = new Int32Array(nVars + 1);
  const lbdStamp = new Int32Array(nVars + 1);
  let lbdGen = 0;

  function litRedundant(startV, abstractLevel, clearTop) {
    let sp = 0, tc = clearTop;
    workStack[sp++] = startV;
    while (sp > 0) {
      const u = workStack[--sp], rsn = reason[u];
      if (rsn <= -2) {
        const ov = (-rsn - 2) >>> 1, olv = level[ov];
        if (!seen[ov] && olv > 0) {
          if (reason[ov] === -1 || (abstractLevel & (1 << (olv & 31))) === 0) { for (let k = clearTop; k < tc; k++) seen[toClear[k]] = 0; return -1; }
          seen[ov] = 1; toClear[tc++] = ov; workStack[sp++] = ov;
        }
      } else {
        const o = coff[rsn], L = clen[rsn];
        for (let k = 1; k < L; k++) {
          const ov = cdata[o + k] >>> 1, olv = level[ov];
          if (!seen[ov] && olv > 0) {
            if (reason[ov] === -1 || (abstractLevel & (1 << (olv & 31))) === 0) { for (let m = clearTop; m < tc; m++) seen[toClear[m]] = 0; return -1; }
            seen[ov] = 1; toClear[tc++] = ov; workStack[sp++] = ov;
          }
        }
      }
    }
    return tc;
  }

  function analyze() {
    let learntLen = 1, tc = 0, pathC = 0, idx = trailTop - 1;
    const visitLit = (q) => {
      const v = q >>> 1, lv = level[v];
      if (seen[v] || lv === 0) return;
      seen[v] = 1; bumpVar(v);
      if (lv >= decLevel) pathC++;
      else { learntBuf[learntLen++] = q; toClear[tc++] = v; }
    };
    if (conflType === 1) { visitLit(conflA); visitLit(conflB); }
    else { if (learntA[conflCi]) bumpClause(conflCi); const o = coff[conflCi], L = clen[conflCi]; for (let j = 0; j < L; j++) visitLit(cdata[o + j]); }
    let p = 0;
    for (;;) {
      let t; do { t = trail[idx--]; } while (!seen[t >>> 1]);
      p = t; const pv = p >>> 1; seen[pv] = 0; pathC--;
      if (pathC <= 0) break;
      const rsn = reason[pv];
      if (rsn <= -2) visitLit(-rsn - 2);
      else { if (learntA[rsn]) bumpClause(rsn); const o = coff[rsn], L = clen[rsn]; for (let j = 1; j < L; j++) visitLit(cdata[o + j]); }
    }
    learntBuf[0] = p ^ 1;
    if (learntLen > 2) {
      let abstractLevel = 0;
      for (let i = 1; i < learntLen; i++) abstractLevel |= 1 << (level[learntBuf[i] >>> 1] & 31);
      let outLen = 1;
      for (let i = 1; i < learntLen; i++) {
        const q = learntBuf[i], v = q >>> 1;
        if (reason[v] === -1) learntBuf[outLen++] = q;
        else { const ntc = litRedundant(v, abstractLevel, tc); if (ntc < 0) learntBuf[outLen++] = q; else tc = ntc; }
      }
      learntLen = outLen;
    }
    for (let i = 0; i < tc; i++) seen[toClear[i]] = 0;
    let backLevel = 0;
    if (learntLen > 1) {
      let maxIdx = 1; backLevel = level[learntBuf[1] >>> 1];
      for (let i = 2; i < learntLen; i++) { const lv = level[learntBuf[i] >>> 1]; if (lv > backLevel) { backLevel = lv; maxIdx = i; } }
      if (maxIdx !== 1) { const tmp = learntBuf[1]; learntBuf[1] = learntBuf[maxIdx]; learntBuf[maxIdx] = tmp; }
    }
    lbdGen++; let lbd = 0;
    for (let i = 0; i < learntLen; i++) { const lv = level[learntBuf[i] >>> 1]; if (lbdStamp[lv] !== lbdGen) { lbdStamp[lv] = lbdGen; lbd++; } }
    for (let i = 1; i < learntLen; i++) { const v = learntBuf[i] >>> 1, rsn = reason[v]; if (rsn >= 0 && learntA[rsn] && clbd[rsn] < lbd) bumpVar(v); }
    return { len: learntLen, backLevel, lbd };
  }

  function cancelTo(lv) {
    while (decLevel > lv) {
      const start = trailLim[--decLevel];
      while (trailTop > start) {
        const l = trail[--trailTop], v = l >>> 1;
        val[v << 1] = 0; val[(v << 1) | 1] = 0; reason[v] = -1;
        if (heapPos[v] < 0) heapPush(v);
      }
    }
    if (qhead > trailTop) qhead = trailTop;
    if (qheadBin > trailTop) qheadBin = trailTop;
  }

  let reduceCount = 0, nextReduceConfl = 4000;
  const cands = [];
  function reduceDB() {
    cands.length = 0;
    for (let ci = nClauses0; ci < nClauses; ci++) if (clen[ci] > 2 && clbd[ci] > 2) cands.push(ci);
    if (cands.length < 2000) return;
    cands.sort((a, b) => ((clbd[b] <= 6 ? 0 : 1) - (clbd[a] <= 6 ? 0 : 1)) || (clauseActA[a] - clauseActA[b]));
    const delCount = cands.length >> 1;
    for (let i = 0; i < delCount; i++) clen[cands[i]] = 0;
    const oldToNew = new Int32Array(nClauses);
    let newN = nClauses0;
    let newDataLen = nClauses0 > 0 ? coff[nClauses0 - 1] + clen[nClauses0 - 1] : 0;
    for (let ci = 0; ci < nClauses0; ci++) oldToNew[ci] = ci;
    for (let ci = nClauses0; ci < nClauses; ci++) {
      const L = clen[ci]; if (L === 0) { oldToNew[ci] = -1; continue; }
      const nci = newN++; oldToNew[ci] = nci;
      const oldOff = coff[ci];
      if (newDataLen !== oldOff) for (let k = 0; k < L; k++) cdata[newDataLen + k] = cdata[oldOff + k];
      coff[nci] = newDataLen; clen[nci] = L; clbd[nci] = clbd[ci]; learntA[nci] = 1; clauseActA[nci] = clauseActA[ci];
      newDataLen += L;
    }
    nClauses = newN; cdataLen = newDataLen;
    for (let w = 0; w < watches.length; w++) {
      const ws = watches[w], wn = ws.length; if (wn === 0) continue;
      let j = 0;
      for (let i = 0; i < wn; i += 2) { const nci = oldToNew[ws[i + 1]]; if (nci >= 0) { ws[j++] = ws[i]; ws[j++] = nci; } }
      ws.length = j;
    }
  }

  let conflictsSinceRestart = 0, fastLBD = 0, slowLBD = 0, maxTrailTop = 0, rephaseCount = 0;
  let nextRephaseConfl = rephaseInterval > 0 ? rephaseInterval : Infinity;

  function solve(propBudget = Infinity) {
    if (status === 'sat') {
      const model = new Int8Array(nVars); for (let v = 0; v < nVars; v++) model[v] = val[v << 1] === 1 ? 1 : 0;
      return { status: 'sat', model, conflicts, decisions, propagations };
    }
    if (status === 'unsat') return { status: 'unsat', model: null, conflicts, decisions, propagations };
    const propLimit = propBudget === Infinity ? Infinity : propagations + propBudget;

    for (;;) {
      if (propagate()) {
        conflicts++; conflictsSinceRestart++;
        if (decLevel === 0) { status = 'unsat'; return { status: 'unsat', model: null, conflicts, decisions, propagations }; }
        const { len, backLevel, lbd } = analyze();
        fastLBD = fastLBD === 0 ? lbd : fastLBD * (31 / 32) + lbd * (1 / 32);
        slowLBD = slowLBD === 0 ? lbd : slowLBD * (16383 / 16384) + lbd * (1 / 16384);
        varInc /= varDecay; clauseInc /= clauseDecay;

        if (len === 1) { cancelTo(0); enqueue(learntBuf[0], -1); }
        else if (len === 2) {
          const a = learntBuf[0], b = learntBuf[1];
          binWatches[a].push(b); binWatches[b].push(a);
          cancelTo(backLevel); enqueue(a, -b - 2);
        } else {
          ensureClauseCap(len);
          const ci = nClauses++;
          coff[ci] = cdataLen; clen[ci] = len; clbd[ci] = lbd; learntA[ci] = 1; clauseActA[ci] = 0;
          bumpClause(ci);
          for (let k = 0; k < len; k++) cdata[cdataLen++] = learntBuf[k];
          const a = learntBuf[0], b = learntBuf[1];
          watches[a].push(b, ci); watches[b].push(a, ci);
          cancelTo(backLevel); enqueue(a, ci);
        }
        if (propagations >= propLimit) return { status: 'budget', model: null, conflicts, decisions, propagations };

        if (conflictsSinceRestart >= glucoseMinConfl && fastLBD * glucoseRatio > slowLBD) {
          cancelTo(0); conflictsSinceRestart = 0;
          if (conflicts >= nextReduceConfl) { reduceDB(); reduceCount++; nextReduceConfl = conflicts + 2000 + 300 * reduceCount; }
          if (conflicts >= nextRephaseConfl) {
            rephaseCount++; nextRephaseConfl = conflicts + rephaseInterval;
            const src = (rephaseCount & 1) === 1 ? bestPhase : initPhases;
            for (let v = 0; v < nVars; v++) phase[v] = src[v];
          }
        }
        continue;
      }
      if (propagations >= propLimit) return { status: 'budget', model: null, conflicts, decisions, propagations };
      if (rephaseInterval > 0 && trailTop > maxTrailTop + 16) {
        maxTrailTop = trailTop;
        for (let i = 0; i < trailTop; i++) { const l = trail[i]; bestPhase[l >>> 1] = (l & 1) ^ 1; }
      }
      let next = -1;
      while (heapLen > 0) { const v = heapPop(); if (val[v << 1] === 0) { next = v; break; } }
      if (next < 0) {
        status = 'sat';
        const model = new Int8Array(nVars); for (let v = 0; v < nVars; v++) model[v] = val[v << 1] === 1 ? 1 : 0;
        return { status: 'sat', model, conflicts, decisions, propagations };
      }
      decisions++; trailLim[decLevel++] = trailTop;
      enqueue(phase[next] === 1 ? (next << 1) : ((next << 1) | 1), -1);
    }
  }
  return { solve };
}

export const CDCL_OPTS = {
  varDecay: 0.88, clauseDecay: 0.999, glucoseMinConfl: 50,
  glucoseRatio: 0.8, rephaseInterval: 5000, cellActBoost: 1.0,
};

// ---------- Exact Local Repair on Near-Solutions (2-24 disagreeing cells) ----------
export function tryLocalRepair(puzzle, knownGrid, traj, bpBelief, propCap = 350_000) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const { bestA, bestB, bestMark, bestIter } = traj;
  let propsUsed = 0;

  const attempt = (unfreeze) => {
    const g = new Int8Array(N);
    for (let i = 0; i < N; i++) {
      if (knownGrid[i] !== UNKNOWN) g[i] = knownGrid[i];
      else if (unfreeze[i]) g[i] = UNKNOWN;
      else g[i] = bestA[i] ? FILLED : EMPTY;
    }
    const ls = lineSolve(puzzle, g, 30000);
    if (ls.status === 'contradiction') return null;
    if (ls.status === 'solved' && verify(puzzle, g)) return g;
    const enc = encodePuzzle(puzzle, g);
    if (!enc) return null;
    for (let i = 0; i < N; i++) if (g[i] === UNKNOWN) enc.initPhases[i] = bestA[i];
    const cdcl = createCDCLSolver(enc, CDCL_OPTS);
    const res = cdcl.solve(propCap);
    propsUsed += res.propagations;
    if (res.status === 'sat') {
      const sol = new Int8Array(N);
      for (let i = 0; i < N; i++) sol[i] = res.model[i] === 1 ? FILLED : EMPTY;
      if (verify(puzzle, sol)) return sol;
    }
    return null;
  };

  const badRow = new Uint8Array(H), badCol = new Uint8Array(W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (bestA[y * W + x] !== bestB[y * W + x]) { badRow[y] = 1; badCol[x] = 1; }
  }
  const u1 = new Uint8Array(N);
  const cut = Math.max(1, bestIter - 120);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (badRow[y] || badCol[x] || bestMark[i] >= cut) u1[i] = 1;
  }
  const s1 = attempt(u1);
  if (s1) return { sol: s1, propsUsed };

  // Mask 1.5: wider recent-disagreement window (last 250 iters)
  if (bestIter > 150) {
    const u15 = new Uint8Array(u1);
    const cut15 = Math.max(1, bestIter - 250);
    for (let i = 0; i < N; i++) if (bestMark[i] >= cut15) u15[i] = 1;
    const s15 = attempt(u15);
    if (s15) return { sol: s15, propsUsed };
  }

  if (bpBelief) {
    const u2 = new Uint8Array(u1);
    for (let i = 0; i < N; i++) {
      const bpBit = bpBelief[i] >= 0.5 ? 1 : 0;
      if (bpBit !== bestA[i] || Math.abs(bpBelief[i] - 0.5) < 0.35) u2[i] = 1;
    }
    const s2 = attempt(u2);
    if (s2) return { sol: s2, propsUsed };
  }
  return { sol: null, propsUsed };
}

// ---------- Fast Non-Stalling BP-Decimation + PD (for hard multi-modal puzzles) ----------
export function runDecPD(puzzle, known0, maxWork = 4000, opts = {}) {
  const N = puzzle.width * puzzle.height;
  const tau = opts.tau ?? 0.999;
  const maxBatchFrac = opts.maxBatchFrac ?? 0.02;
  const maxBatchAbs = opts.maxBatchAbs ?? 30;
  const maxRounds = opts.maxRounds ?? 65;
  const pdEvery = opts.pdEvery ?? 5;

  let grid = known0.slice();
  const stack = [];
  let bpState = {};
  let backtracks = 0, workUsed = 0;

  const backtrack = () => {
    if (stack.length === 0 || backtracks >= 8) return false;
    const top = stack.pop();
    backtracks++;
    grid = top.grid;
    grid[top.cell] = top.val === FILLED ? EMPTY : FILLED;
    lineSolve(puzzle, grid, 40000);
    bpState = {};
    return true;
  };

  for (let rounds = 0; rounds < maxRounds && workUsed < maxWork; rounds++) {
    const unk = countUnknown(grid);
    if (unk === 0) {
      if (verify(puzzle, grid)) return { solved: true, sol: grid, workUsed };
      if (!backtrack()) break;
      continue;
    }
    const prep = prepPuzzle(puzzle, grid);
    if (!prep) { if (!backtrack()) break; continue; }

    if (unk <= 250) {
      const enc = encodePuzzle(puzzle, grid);
      if (enc) {
        const cdcl = createCDCLSolver(enc, CDCL_OPTS);
        const res = cdcl.solve(600_000);
        workUsed += res.propagations / 1600;
        if (res.status === 'sat') {
          const sol = new Int8Array(N);
          for (let i = 0; i < N; i++) sol[i] = res.model[i] === 1 ? FILLED : EMPTY;
          if (verify(puzzle, sol)) return { solved: true, sol, workUsed };
        }
        if (res.status === 'unsat') { if (!backtrack()) break; continue; }
      }
    }

    const sw = (rounds === 0 || !bpState.rowMsg) ? 35 : 10;
    const br = runBP(prep, bpState, { maxSweeps: sw, alpha: 0.6, clamp: 1e-5 });
    workUsed += br.sweeps * 5.0 * prep.scale;
    if (br.contradiction || !br.belief) { if (!backtrack()) break; continue; }
    const belief = br.belief;

    if (rounds > 0 && rounds % pdEvery === 0 && workUsed < maxWork) {
      const pd = runPD(prep, {
        maxIters: 400, stagLimit: 150, beta: 0.8, eta: 0.4, decay: 0.99, noise: 0.05,
        seed: 7001 + rounds * 131, initVec: belief,
      });
      workUsed += pd.iters * prep.scale;
      if (pd.solved) return { solved: true, sol: pd.sol, workUsed };
    }

    const order = [];
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) order.push(i);
    order.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5) || a - b);

    const cap = Math.max(1, Math.min(maxBatchAbs, Math.floor(order.length * maxBatchFrac)));
    const thr = tau - 0.5;
    let batch = 0;
    while (batch < order.length && batch < cap && Math.abs(belief[order[batch]] - 0.5) >= thr) batch++;

    const cp = grid.slice();
    if (batch > 1) {
      for (let k = 0; k < batch; k++) grid[order[k]] = belief[order[k]] >= 0.5 ? FILLED : EMPTY;
      const ls = lineSolve(puzzle, grid, 40000);
      if (ls.status === 'solved' && verify(puzzle, grid)) return { solved: true, sol: grid, workUsed };
      if (ls.status !== 'contradiction') continue;
      grid.set(cp);
    }

    const cell = order[0];
    const val = belief[cell] >= 0.5 ? FILLED : EMPTY;
    stack.push({ grid: cp, cell, val });
    grid[cell] = val;
    const ls1 = lineSolve(puzzle, grid, 40000);
    if (ls1.status === 'solved' && verify(puzzle, grid)) return { solved: true, sol: grid, workUsed };
    if (ls1.status === 'contradiction') {
      stack.pop(); backtracks++;
      grid.set(cp);
      grid[cell] = val === FILLED ? EMPTY : FILLED;
      const ls2 = lineSolve(puzzle, grid, 40000);
      bpState = {};
      if (ls2.status === 'solved' && verify(puzzle, grid)) return { solved: true, sol: grid, workUsed };
      if (ls2.status === 'contradiction') { if (!backtrack()) break; }
    }
  }
  return { solved: false, sol: null, workUsed };
}
