"""Self-play training.

  python train.py [games] [--method td|decay|tc] [--alpha A] [--out FILE]

  td     plain TD(0), fixed learning rate (default alpha 0.1)
  decay  TD(0) with the learning rate falling linearly to a tenth of alpha by the end
  tc     temporal coherence: per-weight adaptive rates (default alpha 1.0)

Resumes from FILE (default weights.bin) if present; TC also keeps its accumulators in FILE.tc.
Saves every 1000 games."""
import argparse
import os
import time

import numpy as np

import game

p = argparse.ArgumentParser()
p.add_argument('games', type=int, nargs='?', default=100_000)
p.add_argument('--method', choices=['td', 'decay', 'tc'], default='td')
p.add_argument('--alpha', type=float)
p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.bin'))
args = p.parse_args()
alpha = args.alpha if args.alpha is not None else (1.0 if args.method == 'tc' else 0.1)
tc = args.method == 'tc'
TC_FILE = args.out + '.tc'

if os.path.exists(args.out):
    W = np.fromfile(args.out, '<f4')
    print(f'resumed from {args.out}')
else:
    W = np.zeros(game.NWEIGHTS, np.float32)
if tc and os.path.exists(TC_FILE):
    E, A = np.fromfile(TC_FILE, '<f4').reshape(2, -1).copy()
else:
    E, A = (np.zeros(W.size if tc else 1, np.float32) for _ in range(2))

t0, done = time.time(), 0
while done < args.games:
    n = min(1000, args.games - done)
    a = alpha * (1 - 0.9 * done / args.games) if args.method == 'decay' else alpha
    total, wins, top = game.train_games(W, n, a / game.NFEAT, E, A, tc)
    done += n
    print(f'games {done}  avg {total // n}  2048-rate {100 * wins / n:.1f}%  best {1 << top}  {time.time() - t0:.0f}s', flush=True)
    W.astype('<f4').tofile(args.out)
    if tc:
        np.concatenate([E, A]).astype('<f4').tofile(TC_FILE)
