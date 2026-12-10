// Runs the Python game and bot (game.py, via Pyodide) off the main thread, so the page stays
// responsive while the bot thinks. Messages in: {cmd: 'new'} | {cmd: 'play', d}. Out: snapshots.
importScripts('https://cdn.jsdelivr.net/pyodide/v0.29.0/full/pyodide.js');

const GLUE = `
import game
from array import array
try:
    W = array('f')
    W.frombytes(open('weights.bin', 'rb').read())
except OSError:
    W = None
b = score = moves = 0
# Look 2 moves ahead when the board has K or fewer empty cells, else 1 (see evaluate.py for the numbers).
K = 4

def new_game():
    global b, score, moves
    b, score, moves = game.spawn(game.spawn(0)), 0, 0

def play(d):
    global b, score, moves
    a, s = game.move(b, d)
    if a == b:
        return False
    b, score, moves = game.spawn(a), score + s, moves + 1
    return True

def snapshot():
    vals = None
    if W is not None:
        vals = [None if v < -1e299 else v for v in game.rate_moves(W, b, K, [0.0] * 4)]
    return game.cells(b), score, moves, vals
`;

let py;
const ready = (async () => {
  const pyodide = await loadPyodide();
  pyodide.FS.writeFile('game.py', await (await fetch('game.py')).text());
  const w = await fetch('weights.bin');
  if (w.ok) pyodide.FS.writeFile('weights.bin', new Uint8Array(await w.arrayBuffer()));
  pyodide.runPython(GLUE);
  const g = name => pyodide.globals.get(name);
  py = { new_game: g('new_game'), play: g('play'), snapshot: g('snapshot') };
  return w.ok;
})();

function snapshot() {
  const t = performance.now(), p = py.snapshot(), [tiles, score, moves, vals] = p.toJs();
  p.destroy();
  return { type: 'state', tiles, score, moves, vals: vals ?? null, ms: performance.now() - t };
}

onmessage = async ({ data }) => {
  try {
    const bot = await ready;
    if (data.cmd === 'init') return postMessage({ type: 'ready', bot });
    if (data.cmd === 'new') py.new_game();
    if (data.cmd === 'play' && !py.play(data.d)) return postMessage({ type: 'unchanged' });
    postMessage(snapshot());
  } catch (e) {
    postMessage({ type: 'error', message: e.message });
  }
};
