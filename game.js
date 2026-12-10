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

// N-tuple network: 5 base 4-tuples, each used in all 8 board symmetries with shared weights.
// ponytail: 4-tuples keep weights at 1.3 MB for the web; 6-tuples play far better but weigh ~270 MB.
const BASE = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [1, 2, 5, 6], [5, 6, 9, 10]];
const SYMS = [];
for (let m = 0; m < 2; m++) for (let r = 0; r < 4; r++) SYMS.push(p => {
  let y = p >> 2, x = p & 3;
  if (m) x = 3 - x;
  for (let i = 0; i < r; i++) [y, x] = [x, 3 - y];
  return y * 4 + x;
});
const FEAT_CELLS = [], FEAT_OFF = [];
BASE.forEach((cells, t) => SYMS.forEach(f => { FEAT_CELLS.push(cells.map(f)); FEAT_OFF.push(t * 65536); }));
const NFEAT = FEAT_CELLS.length;
const W = new Float32Array(BASE.length * 65536);

function value(b) {
  let v = 0;
  for (let i = 0; i < NFEAT; i++) {
    const c = FEAT_CELLS[i];
    v += W[FEAT_OFF[i] + (b[c[0]] | b[c[1]] << 4 | b[c[2]] << 8 | b[c[3]] << 12)];
  }
  return v;
}

function update(b, delta) {
  for (let i = 0; i < NFEAT; i++) {
    const c = FEAT_CELLS[i];
    W[FEAT_OFF[i] + (b[c[0]] | b[c[1]] << 4 | b[c[2]] << 8 | b[c[3]] << 12)] += delta;
  }
}

// Greedy over afterstates: argmax of reward + V(afterstate). Returns {dir, board, score} or null.
function bestMove(b) {
  let best = null, bestV = -Infinity;
  for (let d = 0; d < 4; d++) {
    const m = move(b, d);
    if (!m) continue;
    const v = m.score + value(m.board);
    if (v > bestV) { bestV = v; best = { dir: d, board: m.board, score: m.score }; }
  }
  return best;
}

if (typeof module !== 'undefined') module.exports = { move, spawn, value, update, bestMove, W, NFEAT };
