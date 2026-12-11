// Runs the Python game and bot (game.py, via Pyodide) off the main thread, so the page stays
// responsive while the bot thinks. Messages in: {cmd: 'init'} | {cmd: 'new'} | {cmd: 'play', d}.
// Any other cmd (e.g. 'look') just sends a snapshot.
// Out: ready (game playable), progress, bot (weights loaded, or failed), state snapshots.
importScripts('https://cdn.jsdelivr.net/pyodide/v0.29.0/full/pyodide.js');

const NWEIGHTS6 = 4 * 16 ** 6;

const GLUE = `
import game
from array import array
W = None  # set once the weights have downloaded; until then you can play but the bot is off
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
    over = all(game.move(b, d)[0] == b for d in range(4))
    return game.cells(b), score, moves, vals, over
`;

let py;
const ready = (async () => {
  const pyodide = await loadPyodide();
  pyodide.FS.writeFile('game.py', await (await fetch('game.py')).text());
  pyodide.runPython(GLUE);
  const g = name => pyodide.globals.get(name);
  py = { pyodide, new_game: g('new_game'), play: g('play'), snapshot: g('snapshot') };
})();

// weights6.bin.gz (made by pack.py) holds the top 16 bits of each float32 weight. Unpack it in
// pieces as it downloads, straight into the Python array, so there's never a second full copy.
async function loadWeights() {
  const res = await fetch('weights6.bin.gz');
  if (!res.ok) throw new Error(`weights6.bin.gz: ${res.status}`);
  const total = +res.headers.get('content-length');
  let got = 0, pos = 0, carry = null, shown = -1;
  const counted = res.body.pipeThrough(new TransformStream({ transform(chunk, c) {
    got += chunk.length;
    const pct = total ? Math.floor(100 * got / total) : -1;
    if (pct !== shown || !total) postMessage({ type: 'progress', pct, mb: got / 1e6 });
    shown = pct;
    c.enqueue(chunk);
  } }));
  const reader = counted.pipeThrough(new DecompressionStream('gzip')).getReader();
  const { pyodide } = py;
  pyodide.runPython(`Wnew = array('f', [0.0]) * ${NWEIGHTS6}\nWbytes = memoryview(Wnew).cast('B')`);
  const put = pyodide.runPython('def put(at, chunk): Wbytes[at:at + chunk.byteLength] = chunk.to_py()\nput');
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    let bytes = value;
    if (carry) { bytes = new Uint8Array(carry.length + value.length); bytes.set(carry); bytes.set(value, carry.length); }
    const even = bytes.length & ~1;
    carry = even < bytes.length ? bytes.slice(even) : null;
    const half = new Uint16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + even));
    const full = new Uint32Array(half.length);
    for (let i = 0; i < half.length; i++) full[i] = half[i] << 16;
    if (pos + half.length > NWEIGHTS6) throw new Error('weights6.bin.gz is too big');
    put(4 * pos, new Uint8Array(full.buffer));
    pos += half.length;
  }
  put.destroy();
  if (pos !== NWEIGHTS6) throw new Error('weights6.bin.gz is incomplete');
  pyodide.runPython('W = Wnew\ndel Wnew, Wbytes, put');
}

function snapshot() {
  const t = performance.now(), p = py.snapshot(), [tiles, score, moves, vals, over] = p.toJs();
  p.destroy();
  return { type: 'state', tiles, score, moves, vals: vals ?? null, over, ms: performance.now() - t };
}

onmessage = async ({ data }) => {
  try {
    await ready;
    if (data.cmd === 'init') {
      postMessage({ type: 'ready' });
      return loadWeights().then(() => postMessage({ type: 'bot', ok: true }),
        e => postMessage({ type: 'bot', ok: false, message: e.message }));
    }
    if (data.cmd === 'new') py.new_game();
    if (data.cmd === 'play' && !py.play(data.d)) return postMessage({ type: 'unchanged' });
    postMessage(snapshot());
  } catch (e) {
    postMessage({ type: 'error', message: e.message });
  }
};
