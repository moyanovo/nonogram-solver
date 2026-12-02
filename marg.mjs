// Fast per-line placement-count DP + marginals (float64).
// line: array-like with 0 unknown, 1 filled, 2 empty. out: Float64Array(L).
// scratch: preallocated buffers (see makeScratch). No allocation per call.
export function makeScratch(maxL = 80, maxK = 40) {
  return {
    pe: new Int32Array(maxL + 1),
    pf: new Int32Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 2)),
    diff: new Float64Array(maxL + 1),
  };
}

export function lineMarginals(line, clue, out, S) {
  const L = line.length, k = clue.length;
  const { pe, pf, fwd, bwd, diff } = S;
  pe[0] = 0; pf[0] = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (line[i] === 2 ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;
  const noFilled = (a, b) => pf[b] - pf[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // never written by the loop; fresh arrays are 0
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // same (bwd base row k is written below)
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== 1) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== 1) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== 1) v += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== 1) v += bwd[next + e + 1];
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
      else left = (s >= 1 && line[s - 1] !== 1) ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else right = (e < L && line[e] !== 1) ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      diff[s] += w;
      diff[e] -= w;
    }
    let run = 0;
    for (let c = 0; c < L; c++) { run += diff[c]; out[c] += run; }
  }
  for (let c = 0; c < L; c++) out[c] /= total;
  return total;
}
