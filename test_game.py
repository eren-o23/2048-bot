"""Checks the move rules. Run with the venv (Numba) and with plain python3 (the browser's code path)."""
import game

B = lambda rows: game.board([e for r in rows for e in r])
E = [0, 0, 0, 0]

# left: [2,2,2,2] -> [4,4,_,_] (8 points); [2,_,2,4] -> [4,4,_,_] (4 points)
a, s = game.move(B([[1, 1, 1, 1], [1, 0, 1, 2], E, E]), 0)
assert game.cells(a)[:8] == [2, 2, 0, 0, 2, 2, 0, 0] and s == 12

# right, down, up
a, _ = game.move(B([[1, 1, 0, 2], E, E, E]), 1)
assert game.cells(a)[:4] == [0, 0, 2, 2]
a, _ = game.move(B([[1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], E]), 3)
assert game.cells(a)[0::4] == [0, 0, 2, 2]
a, _ = game.move(B([E, [3, 0, 0, 0], E, [3, 0, 0, 0]]), 2)
assert game.cells(a)[0::4] == [4, 0, 0, 0]

# bottom-right tile survives (cell 15 uses the int's top 4 bits)
a, _ = game.move(B([E, E, E, [0, 0, 15, 14]]), 1)
assert game.cells(a)[12:] == [0, 0, 15, 14]

# no-op move leaves the board unchanged
b = B([[1, 2, 0, 0], E, E, E])
assert game.move(b, 0)[0] == b

# spawn fills exactly one empty cell with a 2 or 4
c = game.cells(game.spawn(0))
assert sum(1 for x in c if x) == 1 and max(c) in (1, 2)

# temporal coherence: full step while errors agree, zero step once they cancel out
try:
    import numpy as np
    zeros = lambda: np.zeros(game.NWEIGHTS, np.float32)
except ImportError:
    zeros = lambda: [0.0] * game.NWEIGHTS
W, Etc, Atc, b = zeros(), zeros(), zeros(), B([[1, 0, 0, 0], E, E, E])
total = lambda: float(sum(W))
game.update_tc(W, Etc, Atc, b, 1.0, 0.5)
s1 = total()
assert abs(s1 - 0.5 * game.NFEAT) < 1e-3                    # first step: rate 1 for every pattern
game.update_tc(W, Etc, Atc, b, -1.0, 0.5)
s2 = total()
game.update_tc(W, Etc, Atc, b, 1.0, 0.5)
assert abs(total() - s2) < 0.5 * abs(s1)                    # errors flip-flopped -> steps shrink

print('ok')
