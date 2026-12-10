"""Measure the trained bot. Usage: python evaluate.py [games] [modes...] [--weights FILE]
Modes: 0, 1, 2 ... = look that many moves ahead (0 = greedy, as trained);
       lN = look N moves ahead, but only consider 2-tiles below the first level (cheaper, for N >= 3);
       aK = adaptive, as on the web page: 2 moves ahead (2-tiles only at the second level) when the
            board has K or fewer empty cells, otherwise 1.
e.g. python evaluate.py 1000 0 1 2 a6"""
import argparse
import time

import numpy as np
from numba import njit, prange

import game


@njit(parallel=True)  # no cache: it would go stale when game.py changes
def play_games(W, n, depth, light, k):
    """Plays n games in parallel without learning. depth >= 0: fixed lookahead; depth < 0: adaptive with k.
    Returns per-game (score, max tile exponent, moves)."""
    scores, tops, moves = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for g in prange(n):
        b, out = game.spawn(game.spawn(0)), np.empty(4)
        while True:
            if depth >= 0:
                d, a, s = game.search_move(W, b, depth, light)
            else:
                game.rate_moves(W, b, k, out)
                d = int(np.argmax(out))
                a, s = game.move(b, d)
                if out[d] < -1e299:
                    d = -1
            if d < 0:
                break
            scores[g] += s
            moves[g] += 1
            b = game.spawn(a)
        tops[g] = game.max_tile(b)
    return scores, tops, moves


p = argparse.ArgumentParser()
p.add_argument('games', type=int, nargs='?', default=1000)
p.add_argument('modes', nargs='*', default=['0', '1', '2'])
p.add_argument('--weights', default='weights.bin')
args = p.parse_args()
W = np.fromfile(args.weights, '<f4')
for mode in args.modes:
    depth, light, k = ((-1, 0, int(mode[1:])) if mode.startswith('a') else
                       (int(mode[1:]), 1, -1) if mode.startswith('l') else (int(mode), 0, -1))
    t = time.time()
    scores, tops, moves = play_games(W, args.games, depth, light, k)
    t = time.time() - t
    rate = lambda e: 100 * np.mean(tops >= e)
    print(f'{mode:>3}: 2048 {rate(11):.1f}%  4096 {rate(12):.1f}%  8192 {rate(13):.1f}%  16384 {rate(14):.1f}%  '
          f'32768 {rate(15):.1f}%  avg score {scores.mean():.0f}  best {1 << tops.max()}  {t:.0f}s', flush=True)
