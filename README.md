# 2048 bot: N-tuple network + TD learning, in Python

A playable 2048 page with a **Watch bot** button. The bot is a small n-tuple network trained by self-play with TD(0) on afterstates (Szubert & Jaśkowski, 2014). Training runs in Python compiled with Numba. The web page runs the same `game.py` in the browser through [Pyodide](https://pyodide.org).

## Play

```sh
python3 -m http.server     # then open http://localhost:8000
```

The page has to be served over http, because browsers won't load `game.py` and `weights.bin` from a page opened as a file. The first load downloads Pyodide, several MB.

## Train

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py [games] [alpha]   # defaults: 100000 games, alpha 0.1
.venv/bin/python test_game.py               # checks the move rules (also runs under plain python3)
```

Training resumes from `weights.bin` if it exists and saves every 1,000 games.

## How it works

- **Board:** one 64-bit int, 16 cells × 4 bits holding tile exponents (11 = 2048). Moves use a precomputed 65,536-entry lookup table, one entry per possible row.
- **Network:** 5 base 4-cell tuples (outer row, inner row, three 2×2 squares), each applied in all 8 board symmetries with shared weights. 5 × 16⁴ float32 = 1.3 MB.
- **Play:** greedy. Pick the move that maximises reward + V(afterstate).
- **Learning:** V(prev afterstate) += α · (r + V(next afterstate) − V(prev afterstate)), and toward 0 at game over.
- **One codebase, two speeds:** `game.py` uses Numba's `@njit` when it's installed, and otherwise runs as plain Python. Plain Python is the path the browser uses: about 0.1 ms per bot move.

## Results

200,000 training games, 2.5 minutes on an Apple Silicon Mac:

| Games | Avg score | 2048 rate |
|---|---|---|
| 3,000 | 18,500 | 27% |
| 15,000 | 33,700 | 70% |
| 100,000 | 40,500 | 83% |
| 200,000 | 41,600 | 83% |

Best tile seen: 8192. Larger 6-cell tuples or a few moves of lookahead would push this higher, at the cost of size or speed.
