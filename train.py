"""TD(0) self-play training. Usage: python train.py [games] [alpha]
Resumes from weights.bin if present; saves it every 1000 games."""
import os
import sys
import time

import numpy as np

import game

games = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
alpha = (float(sys.argv[2]) if len(sys.argv) > 2 else 0.1) / game.NFEAT
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.bin')

if os.path.exists(FILE):
    W = np.fromfile(FILE, '<f4')
    print('resumed from weights.bin')
else:
    W = np.zeros(game.NWEIGHTS, np.float32)

t0, done = time.time(), 0
while done < games:
    n = min(1000, games - done)
    total, wins, top = game.train_games(W, n, alpha)
    done += n
    print(f'games {done}  avg {total // n}  2048-rate {100 * wins / n:.1f}%  best {1 << top}  {time.time() - t0:.0f}s', flush=True)
    W.astype('<f4').tofile(FILE)
