// 2048 rules + n-tuple network. Shared by train.js (Node) and index.html (browser).
// Board: Uint8Array(16), row-major, each cell holds the tile exponent (0 = empty, 1 = 2, 11 = 2048).

// Precompute "slide toward cell 0" for every 4-cell line (4 nibbles = 16 bits).
const ROW_RES = new Uint16Array(65536), ROW_SCORE = new Uint32Array(65536);
for (let k = 0; k < 65536; k++) {
  const t = [k & 15, k >> 4 & 15, k >> 8 & 15, k >> 12 & 15].filter(x => x), out = [];
  let s = 0;
  for (let i = 0; i < t.length; i++) {
    // ponytail: 32768 tiles (exp 15) never merge, so each cell fits in a nibble
    if (t[i] === t[i + 1] && t[i] < 15) { out.push(t[i] + 1); s += 1 << (t[i] + 1); i++; }
    else out.push(t[i]);
  }
  while (out.length < 4) out.push(0);
  ROW_RES[k] = out[0] | out[1] << 4 | out[2] << 8 | out[3] << 12;
  ROW_SCORE[k] = s;
}

// LINES[dir] = four lines of cell indices, first index is where tiles slide to. 0=left 1=right 2=up 3=down
const LINES = [0, 1, 2, 3].map(d => [0, 1, 2, 3].map(i => [0, 1, 2, 3].map(j =>
  d === 0 ? i * 4 + j : d === 1 ? i * 4 + 3 - j : d === 2 ? j * 4 + i : (3 - j) * 4 + i)));

// Returns {board, score} for the afterstate, or null if the move changes nothing.
function move(b, d) {
  const n = new Uint8Array(16);
  let score = 0, moved = false;
  for (const L of LINES[d]) {
    const k = b[L[0]] | b[L[1]] << 4 | b[L[2]] << 8 | b[L[3]] << 12, r = ROW_RES[k];
    if (r !== k) moved = true;
    score += ROW_SCORE[k];
    n[L[0]] = r & 15; n[L[1]] = r >> 4 & 15; n[L[2]] = r >> 8 & 15; n[L[3]] = r >> 12;
  }
  return moved ? { board: n, score } : null;
}

// Drop a 2 (90%) or 4 (10%) on a random empty cell, in place.
function spawn(b) {
  const empty = [];
  for (let i = 0; i < 16; i++) if (!b[i]) empty.push(i);
  if (empty.length) b[empty[Math.random() * empty.length | 0]] = Math.random() < 0.9 ? 1 : 2;
  return b;
}

if (typeof module !== 'undefined') module.exports = { move, spawn };
