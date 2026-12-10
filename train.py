"""Self-play training.

  python train.py [games] [--method td|decay|tc] [--alpha A] [--net 4|6] [--out FILE]

  td     plain TD(0), fixed learning rate (default alpha 0.1)
  decay  TD(0) with the learning rate falling linearly to a tenth of alpha by the end
  tc     temporal coherence: per-weight adaptive rates (default alpha 1.0)

--net 6 trains the big 6-cell-pattern network (268 MB, plus 536 MB of TC state; default FILE weights6.bin).
--stages 2 trains a second weight set for boards with a 16384 tile (default FILE weightsx2.bin or weights6x2.bin);
  a fresh run starts from the trained single-stage file, copied into both halves.
Resumes from FILE (default weights.bin) if present; TC also keeps its accumulators in FILE.tc.
Saves every 1000 games (10000 for --net 6)."""
import argparse
import os
import time

import numpy as np

import game

p = argparse.ArgumentParser()
p.add_argument('games', type=int, nargs='?', default=100_000)
p.add_argument('--method', choices=['td', 'decay', 'tc'], default='td')
p.add_argument('--alpha', type=float)
p.add_argument('--net', type=int, choices=[4, 6], default=4)
p.add_argument('--stages', type=int, choices=[1, 2], default=1)
p.add_argument('--out')
args = p.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
single = os.path.join(here, 'weights.bin' if args.net == 4 else 'weights6.bin')
args.out = args.out or (single if args.stages == 1 else single.replace('.bin', 'x2.bin'))
size, nfeat, save_every = (game.NWEIGHTS, game.NFEAT, 1000) if args.net == 4 else (game.NWEIGHTS6, game.NFEAT6, 10_000)
size *= args.stages
alpha = args.alpha if args.alpha is not None else (1.0 if args.method == 'tc' else 0.1)
tc = args.method == 'tc'
TC_FILE = args.out + '.tc'

src = args.out if os.path.exists(args.out) or args.stages == 1 else single
if os.path.exists(src):
    W = np.fromfile(src, '<f4')
    print(f'resumed from {src}')
else:
    W = np.zeros(size, np.float32)
copies = size // W.size  # 2 when a two-stage run starts from the single-stage file
W = np.tile(W, copies)
assert W.size == size, f'{src} is not a --net {args.net} --stages {args.stages} weights file'
if tc and os.path.exists(src + '.tc'):
    E, A = np.tile(np.fromfile(src + '.tc', '<f4').reshape(2, -1), copies)
else:
    E, A = (np.zeros(W.size if tc else 1, np.float32) for _ in range(2))

t0, done = time.time(), 0
while done < args.games:
    n = min(1000, args.games - done)
    a = alpha * (1 - 0.9 * done / args.games) if args.method == 'decay' else alpha
    total, wins, top = game.train_games(W, n, a / nfeat, E, A, tc)
    done += n
    print(f'games {done}  avg {total // n}  2048-rate {100 * wins / n:.1f}%  best {1 << top}  {time.time() - t0:.0f}s', flush=True)
    if done % save_every == 0 or done == args.games:
        W.astype('<f4').tofile(args.out)
        if tc:
            np.concatenate([E, A]).astype('<f4').tofile(TC_FILE)
