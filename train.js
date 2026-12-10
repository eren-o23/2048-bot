// TD(0) afterstate learning (Szubert & Jaskowski 2014). Usage: node train.js [games] [alpha]
// Resumes from weights.bin if present; saves it every 1000 games.
const fs = require('fs');
const G = require('./game.js');

const GAMES = +process.argv[2] || 100000;
const ALPHA = (+process.argv[3] || 0.1) / G.NFEAT;
const FILE = __dirname + '/weights.bin';

if (fs.existsSync(FILE)) {
  G.W.set(new Float32Array(new Uint8Array(fs.readFileSync(FILE)).buffer));
  console.log('resumed from weights.bin');
}

let sum = 0, wins = 0, best = 0;
const t0 = Date.now();
for (let g = 1; g <= GAMES; g++) {
  let b = G.spawn(G.spawn(new Uint8Array(16))), prev = null, score = 0;
  for (;;) {
    const m = G.bestMove(b);
    if (!m) { if (prev) G.update(prev, -ALPHA * G.value(prev)); break; }
    if (prev) G.update(prev, ALPHA * (m.score + G.value(m.board) - G.value(prev)));
    prev = m.board;
    score += m.score;
    b = G.spawn(m.board.slice());
  }
  const top = Math.max(...b);
  sum += score; if (top >= 11) wins++; best = Math.max(best, top);
  if (g % 1000 === 0) {
    console.log(`games ${g}  avg ${Math.round(sum / 1000)}  2048-rate ${(wins / 10).toFixed(1)}%  best ${1 << best}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    fs.writeFileSync(FILE, new Uint8Array(G.W.buffer));
    sum = wins = best = 0;
  }
}
