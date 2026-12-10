# 2048 bot: N-tuple network + TD learning

A playable 2048 page with a **Watch bot** button. The bot is a small n-tuple network trained by self-play with TD(0) on afterstates (Szubert & Jaśkowski, 2014). Plain JavaScript, no dependencies.

## Run

```sh
python3 -m http.server     # then open http://localhost:8000
```

The page has to be served over http, because browsers won't load `weights.bin` from a page opened as a file.

## Train

```sh
node train.js [games] [alpha]   # defaults: 100000 games, alpha 0.1
node test.js                    # checks the move rules
```

Training resumes from `weights.bin` if it exists and saves every 1,000 games.

## How it works

- **Board:** 16 cells holding tile exponents (11 = 2048). Moves use a precomputed 65,536-entry lookup table, one entry per possible row.
- **Network:** 5 base 4-cell tuples (outer row, inner row, three 2×2 squares), each applied in all 8 board symmetries with shared weights. 5 × 16⁴ floats = 1.3 MB.
- **Play:** greedy. Pick the move that maximises reward + V(afterstate).
- **Learning:** V(prev afterstate) += α · (r + V(next afterstate) − V(prev afterstate)), and toward 0 at game over.

## Results

200,000 training games, about 7 minutes on an Apple Silicon Mac:

| Games | Avg score | 2048 rate |
|---|---|---|
| 3,000 | 18,000 | 26% |
| 15,000 | 35,000 | 72% |
| 200,000 | 42,000 | 85% |

Best tile seen: 8192. Larger 6-cell tuples or a few moves of lookahead would push this higher, at the cost of size or speed.
