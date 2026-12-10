"""2048 rules + n-tuple network. Shared by train.py (Numba JIT) and index.html (plain Python in Pyodide).

Board: one 64-bit int, 16 cells x 4 bits, cell i (row-major) at bits 4i..4i+3, holding the tile
exponent (0 = empty, 1 = 2, 11 = 2048). Weights W: flat float32 array of 5 * 65536, passed in by the caller.
"""
import random

try:
    from numba import njit
    import numpy as np
    _table = lambda xs: np.array(xs, np.int64)
    SIGNED = True  # Numba boards are int64: cell 15 uses the sign bit
except ImportError:  # Pyodide: no Numba, run as plain Python on lists (fast enough to play)
    def njit(f=None, **_):
        return f if f else (lambda g: g)
    _table = lambda xs: xs
    SIGNED = False


def _row_tables():
    res, score = [0] * 65536, [0] * 65536
    for k in range(65536):
        t = [k >> (4 * i) & 15 for i in range(4)]
        t = [x for x in t if x]
        out, s, i = [], 0, 0
        while i < len(t):
            # ponytail: 32768 tiles (exp 15) never merge, so every cell fits in 4 bits
            if i + 1 < len(t) and t[i] == t[i + 1] and t[i] < 15:
                out.append(t[i] + 1); s += 1 << (t[i] + 1); i += 2
            else:
                out.append(t[i]); i += 1
        out += [0] * (4 - len(out))
        res[k] = out[0] | out[1] << 4 | out[2] << 8 | out[3] << 12
        score[k] = s
    return res, score


# Slide result for every 4-cell line, toward its first cell.
_res, _score = _row_tables()
ROW_RES, ROW_SCORE = _table(_res), _table(_score)

# LINES[d*16 + i*4 + j]: bit shift of the j-th cell of line i for direction d (0=left 1=right 2=up 3=down).
LINES = _table([4 * (i * 4 + j if d == 0 else i * 4 + 3 - j if d == 1 else j * 4 + i if d == 2 else (3 - j) * 4 + i)
                for d in range(4) for i in range(4) for j in range(4)])

# N-tuple network: 5 base 4-tuples, each used in all 8 board symmetries with shared weights.
# ponytail: 4-tuples keep weights at 1.3 MB for the web; 6-tuples play far better but weigh ~270 MB.
BASE = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [1, 2, 5, 6], [5, 6, 9, 10]]


def _sym(p, mirror, rot):
    y, x = p >> 2, p & 3
    if mirror:
        x = 3 - x
    for _ in range(rot):
        y, x = x, 3 - y
    return y * 4 + x


_feats = [(t, [_sym(p, m, r) for p in cells]) for t, cells in enumerate(BASE) for m in range(2) for r in range(4)]
FEAT_SHIFT = _table([4 * p for _, cells in _feats for p in cells])
FEAT_OFF = _table([t * 65536 for t, _ in _feats])
NFEAT = len(_feats)
NWEIGHTS = len(BASE) * 65536


@njit(cache=True)
def move(b, d):
    """Returns (afterstate, points). The afterstate equals b if the move changes nothing."""
    n, score = 0, 0
    for i in range(4):
        k = 0
        for j in range(4):
            k |= (b >> LINES[d * 16 + i * 4 + j] & 15) << (4 * j)
        r = ROW_RES[k]
        score += ROW_SCORE[k]
        for j in range(4):
            n |= (r >> (4 * j) & 15) << LINES[d * 16 + i * 4 + j]
    return n, score


@njit(cache=True)
def spawn(b):
    """Drop a 2 (90%) or 4 (10%) on a random empty cell."""
    empty = 0
    for i in range(16):
        if b >> (4 * i) & 15 == 0:
            empty += 1
    if empty == 0:
        return b
    k = int(random.random() * empty)
    tile = 2 if random.random() < 0.1 else 1
    for i in range(16):
        if b >> (4 * i) & 15 == 0:
            if k == 0:
                return b | tile << (4 * i)
            k -= 1
    return b


@njit(cache=True)
def value(W, b):
    v = 0.0
    for f in range(NFEAT):
        idx = 0
        for j in range(4):
            idx |= (b >> FEAT_SHIFT[f * 4 + j] & 15) << (4 * j)
        v += W[FEAT_OFF[f] + idx]
    return v


@njit(cache=True)
def update(W, b, delta):
    for f in range(NFEAT):
        idx = 0
        for j in range(4):
            idx |= (b >> FEAT_SHIFT[f * 4 + j] & 15) << (4 * j)
        W[FEAT_OFF[f] + idx] += delta


@njit(cache=True)
def update_tc(W, E, A, b, delta, alpha):
    """Temporal coherence (Beal & Smith): each weight's step is scaled by |E|/A, its error sum over its
    absolute error sum. Weights whose errors keep agreeing move fast; ones that flip-flop slow down."""
    for f in range(NFEAT):
        idx = 0
        for j in range(4):
            idx |= (b >> FEAT_SHIFT[f * 4 + j] & 15) << (4 * j)
        i = FEAT_OFF[f] + idx
        W[i] += alpha * (abs(E[i]) / A[i] if A[i] > 0 else 1.0) * delta
        E[i] += delta
        A[i] += abs(delta)


@njit(cache=True)
def best_move(W, b):
    """Greedy over afterstates: argmax of points + V(afterstate). Returns (dir, afterstate, points); dir -1 = game over."""
    best_d, best_a, best_s, best_v = -1, b, 0, -1e300
    for d in range(4):
        a, s = move(b, d)
        if a == b:
            continue
        v = s + value(W, a)
        if v > best_v:
            best_d, best_a, best_s, best_v = d, a, s, v
    return best_d, best_a, best_s


@njit  # no cache: Numba can't reload recursive functions from its cache
def _expect(W, a, depth, light):
    """Expectimax value of afterstate a: average over tile spawns (2: 90%, 4: 10%) of the best
    reply, looking `depth` moves ahead. depth 0 = the network's estimate. Game over scores 0.
    light: 0 = full search, 1 = full here but only 2-tiles below, 2 = only 2-tiles here and below."""
    if depth == 0:
        return value(W, a)
    total, empty = 0.0, 0
    for i in range(16):
        if a >> (4 * i) & 15 == 0:
            empty += 1
            for tile, p in ((1, 0.9), (2, 0.1)):
                if light == 2:
                    if tile == 2:
                        continue
                    p = 1.0
                b = a | tile << (4 * i)
                best = 0.0
                for d in range(4):
                    a2, s = move(b, d)
                    if a2 != b:
                        best = max(best, s + _expect(W, a2, depth - 1, 2 if light else 0))
                total += p * best
    return total / empty if empty else value(W, a)


@njit
def expect(W, a, depth):
    return _expect(W, a, depth, 0)


@njit
def search_move(W, b, depth):
    """Like best_move, but scores each afterstate with expectimax `depth` moves deep. Returns (dir, afterstate, points)."""
    best_d, best_a, best_s, best_v = -1, b, 0, -1e300
    for d in range(4):
        a, s = move(b, d)
        if a == b:
            continue
        v = s + expect(W, a, depth)
        if v > best_v:
            best_d, best_a, best_s, best_v = d, a, s, v
    return best_d, best_a, best_s


@njit(cache=True)
def empties(b):
    n = 0
    for i in range(16):
        if b >> (4 * i) & 15 == 0:
            n += 1
    return n


@njit
def rate_moves(W, b, k, out):
    """Fills out[d] with points + expectimax value of each direction (-1e300 if the move does nothing).
    Adaptive depth: 2 moves ahead (2-tiles only at the second level) when b has <= k empty cells, else 1.
    k = -1 is always 1 move ahead."""
    depth, light = (2, 1) if empties(b) <= k else (1, 0)
    for d in range(4):
        a, s = move(b, d)
        out[d] = -1e300 if a == b else s + _expect(W, a, depth, light)
    return out


@njit(cache=True)
def max_tile(b):
    m = 0
    for i in range(16):
        m = max(m, b >> (4 * i) & 15)
    return m


@njit(cache=True)
def learn(W, E, A, b, delta, alpha, tc):
    if tc:
        update_tc(W, E, A, b, delta, alpha)
    else:
        update(W, b, alpha * delta)


@njit(cache=True)
def train_games(W, n, alpha, E, A, tc):
    """TD(0) on afterstates (Szubert & Jaskowski 2014). Plays n games, learning as it goes.
    tc=True uses temporal coherence with accumulators E, A (same size as W); otherwise E, A are unused.
    Returns (total score, games reaching 2048, best tile exponent)."""
    total, wins, top = 0, 0, 0
    for _ in range(n):
        b, prev, score = spawn(spawn(0)), 0, 0  # prev == 0: no afterstate yet
        while True:
            d, a, s = best_move(W, b)
            if d < 0:
                if prev:
                    learn(W, E, A, prev, -value(W, prev), alpha, tc)
                break
            if prev:
                learn(W, E, A, prev, s + value(W, a) - value(W, prev), alpha, tc)
            prev, score = a, score + s
            b = spawn(a)
        t = max_tile(b)
        total += score
        wins += t >= 11
        top = max(top, t)
    return total, wins, top


def board(cells):
    """16 exponents (row-major) -> board int."""
    b = sum(e << (4 * i) for i, e in enumerate(cells))
    return b - (1 << 64) if SIGNED and b >= 1 << 63 else b


def cells(b):
    """Board int -> 16 exponents (row-major)."""
    return [b >> (4 * i) & 15 for i in range(16)]
