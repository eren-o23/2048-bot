"""Measure the trained bot at several lookahead depths. Usage: python evaluate.py [games] [depths...]
e.g. python evaluate.py 1000 0 1 2   (depth 0 = greedy, as trained)"""
import sys
import time

import numpy as np
from numba import njit, prange

import game


@njit(parallel=True, cache=True)
def play_games(W, n, depth):
    """Plays n games in parallel without learning. Returns per-game (score, max tile exponent, moves)."""
    scores, tops, moves = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for g in prange(n):
        b = game.spawn(game.spawn(0))
        while True:
            d, a, s = game.search_move(W, b, depth)
            if d < 0:
                break
            scores[g] += s
            moves[g] += 1
            b = game.spawn(a)
        tops[g] = game.max_tile(b)
    return scores, tops, moves


W = np.fromfile('weights.bin', '<f4')
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
for depth in [int(x) for x in sys.argv[2:]] or [0, 1, 2]:
    t = time.time()
    scores, tops, moves = play_games(W, n, depth)
    t = time.time() - t
    rate = lambda e: 100 * np.mean(tops >= e)
    print(f'depth {depth}: 2048 {rate(11):.1f}%  4096 {rate(12):.1f}%  8192 {rate(13):.1f}%  '
          f'avg score {scores.mean():.0f}  {t:.0f}s ({1000 * t / moves.sum():.3f} ms/move, all cores)', flush=True)
