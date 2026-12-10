"""Checks: fast local_maxima == brute-force neighbour enumeration (1D, 2D, 3D, symmetric),
and a planted 2D motif is recovered as the top local maximum."""
from itertools import product
import numpy as np
from autoseed_graph.kmer_nd import count_patches, local_maxima, _symmetry_transforms, _apply


def brute(scores, shape, A, symmetric, mask=None):
    shape = tuple(shape); d = len(shape)
    mask = np.ones(shape, bool) if mask is None else mask
    cells = list(zip(*np.nonzero(mask)))
    tr = _symmetry_transforms(shape, mask)
    canon = (lambda p: min(_apply(p, *t).tobytes() for t in tr)) if symmetric else (lambda p: p.tobytes())
    out = set()
    for key, sc in scores.items():
        P0 = np.frombuffer(key, np.uint8).reshape(shape)
        orients = [_apply(P0, *t) for t in tr] if symmetric else [P0]
        nb = set()
        for P in orients:
            for idx in cells:  # substitutions within mask
                for a in range(A):
                    if a != P[idx]:
                        Q = P.copy(); Q[idx] = a; nb.add(canon(Q))
            for ax in range(d):  # shifts: Q placed one cell over; agree on overlap, other mask cells free
                for sgn in (+1, -1):
                    fixed, free = {}, []
                    for c in cells:
                        src = list(c); src[ax] += sgn; src = tuple(src)  # P cell overlapping Q cell c
                        if 0 <= src[ax] < shape[ax] and mask[src]:
                            fixed[c] = P[src]
                        else:
                            free.append(c)
                    if not fixed:
                        continue  # empty overlap: not a neighbour
                    for vals in product(range(A), repeat=len(free)):
                        Q = np.zeros(shape, np.uint8)
                        for c, v in fixed.items(): Q[c] = v
                        for c, v in zip(free, vals): Q[c] = v
                        nb.add(canon(Q))
        nb.discard(key)
        if all(sc > scores.get(q, 0) for q in nb):
            out.add(key)
    return out


rng = np.random.default_rng(0)
for dims, shape, A in [((200,), (4,), 4), ((15, 15), (2, 2), 3), ((6, 6, 6), (2, 2, 2), 2)]:
    for sym in [False, True]:
        arrs = [rng.integers(0, A, dims) for _ in range(3)]
        c = count_patches(arrs, shape, symmetric=sym)
        fast = {p.tobytes() for p, _ in local_maxima(c, shape, symmetric=sym)}
        assert fast == brute(c, shape, A, sym), (dims, sym)
        print(f"ok  dims={dims} shape={shape} symmetric={sym}  n_patches={len(c)} n_max={len(fast)}")

# arbitrary shapes: L-tromino, plus-sign (symmetric), 3D tripod, row-in-2D (empty overlap on one axis)
L = np.array([[1, 0], [1, 1]], bool)
plus = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
tripod = np.zeros((2, 2, 2), bool); tripod[0, 0, 0] = tripod[1, 0, 0] = tripod[0, 1, 0] = tripod[0, 0, 1] = True
row = np.array([[1, 1, 1]], bool)
for dims, mask, A in [((20, 20), L, 3), ((15, 15), plus, 2), ((7, 7, 7), tripod, 2), ((15, 15), row, 3)]:
    for sym in [False, True]:
        arrs = [rng.integers(0, A, dims) for _ in range(3)]
        c = count_patches(arrs, mask.shape, symmetric=sym, mask=mask)
        fast = {p.tobytes() for p, _ in local_maxima(c, mask.shape, symmetric=sym, mask=mask)}
        assert fast == brute(c, mask.shape, A, sym, mask), (mask.tolist(), sym)
        print(f"ok  mask={mask.astype(int).tolist()} symmetric={sym}  n_patches={len(c)} n_max={len(fast)}")

# planted 3x3 motif in 2D noise
motif = np.array([[0, 1, 2], [3, 0, 1], [2, 3, 0]], np.uint8)
arrs = []
for _ in range(20):
    a = rng.integers(0, 4, (40, 40)).astype(np.uint8)
    for _ in range(10):
        i, j = rng.integers(0, 37, 2); a[i:i+3, j:j+3] = motif
    arrs.append(a)
top = local_maxima(count_patches(arrs, (3, 3)), (3, 3))[0][0]
assert np.array_equal(top, motif); print("ok  planted 2D motif recovered as top local maximum")
