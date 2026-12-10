"""N-dimensional k-mer ("k-patch") counting and Huddinge-distance-1 local maxima.

Generalises the 1D local-maximum k-mer approach (Nitta et al. 2015 eLife) to
symbol grids of any dimension d (1D sequence, 2D plane, 3D volume, ...).

Data: integer-coded numpy arrays (symbols 0..A-1, A <= 255), all of the same ndim.
A "patch" is a window of shape `shape` (e.g. (k,) for 1D, (k, k) for 2D).

Huddinge-distance-1 neighbours of patch P (d-dimensional analogue of 1D):
  * substitution: P with exactly one cell changed;
  * shift: Q such that P shifted by one cell along any axis (either direction)
    overlaps Q on the shared (k-1)-thick slab, i.e. tail(P, axis) == head(Q, axis).
A patch is a local maximum if its score is strictly greater than the scores of
all its observed neighbours (unobserved neighbours have count 0).
"""
from collections import Counter, defaultdict
from itertools import permutations, product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _symmetry_transforms(shape, mask=None):
    """Axis permutations x axis flips that map a patch of `shape` onto the same shape
    (and, if `mask` is given, map the mask onto itself)."""
    d = len(shape)
    out = []
    for perm in permutations(range(d)):
        if tuple(shape[p] for p in perm) != tuple(shape):
            continue
        for flips in product([False, True], repeat=d):
            if mask is not None and not np.array_equal(_apply(mask, perm, flips), mask):
                continue
            out.append((perm, flips))
    return out


def _apply(patch, perm, flips):
    x = np.transpose(patch, perm)
    for ax, f in enumerate(flips):
        if f:
            x = np.flip(x, axis=ax)
    return x


def count_patches(arrays, shape, symmetric=False, mask=None):
    """Count all patches of `shape` in `arrays`.

    symmetric=True merges patches related by axis flips/permutations
    (d-dim analogue of reverse-complement merging); key = lexicographically
    smallest transform. Returns Counter{bytes_key: count}.
    mask: optional boolean array of `shape` giving an arbitrary fragment shape
    inside the bounding box; cells outside the mask are ignored (stored as 0).
    """
    shape = tuple(shape)
    counts = Counter()
    for arr in arrays:
        arr = np.asarray(arr, dtype=np.uint8)
        assert arr.ndim == len(shape)
        w = sliding_window_view(arr, shape).reshape(-1, int(np.prod(shape)))
        if mask is not None:
            w = np.where(np.asarray(mask, bool).ravel(), w, 0).astype(np.uint8)
        uniq, c = np.unique(w, axis=0, return_counts=True)
        for row, n in zip(uniq, c):
            counts[row.tobytes()] += int(n)
    if symmetric:
        tr = _symmetry_transforms(shape, mask)
        merged = Counter()
        for key, n in counts.items():
            p = np.frombuffer(key, np.uint8).reshape(shape)
            merged[min(_apply(p, *t).tobytes() for t in tr)] += n
        counts = merged
    return counts


def enrichment(counts, bg_counts, pseudo=1.0):
    """Score = (c+pseudo)/(b+pseudo) after scaling background to the same total."""
    scale = sum(counts.values()) / max(sum(bg_counts.values()), 1)
    return {k: (c + pseudo) / (bg_counts.get(k, 0) * scale + pseudo)
            for k, c in counts.items()}


def _top2(keys, scores):
    """Per group key: [(best_score, idx), (second_score, idx)]."""
    g = defaultdict(lambda: [(-np.inf, -1), (-np.inf, -1)])
    for i, (k, s) in enumerate(zip(keys, scores)):
        t = g[k]
        if s > t[0][0]:
            t[1] = t[0]
            t[0] = (s, i)
        elif s > t[1][0]:
            t[1] = (s, i)
    return g


def _max_excluding_self(query_keys, target_keys, scores):
    """For each i: max scores[j] over j != i with target_keys[j] == query_keys[i]."""
    g = _top2(target_keys, scores)
    out = np.full(len(scores), -np.inf)
    for i, q in enumerate(query_keys):
        if q in g:
            (s1, i1), (s2, _) = g[q]
            out[i] = s2 if i1 == i else s1
    return out


def local_maxima(scores, shape, symmetric=False, min_score=-np.inf, mask=None):
    """Return list of (patch_array, score) that are Huddinge-1 local maxima.

    `scores`: dict{bytes_key: score} (e.g. counts or enrichment).
    If symmetric=True, keys must come from count_patches(..., symmetric=True);
    neighbours are then compared in canonical (symmetry-merged) form.
    mask: same fragment-shape mask as passed to count_patches. Substitutions are
    only within the mask; a one-cell shift is a neighbour if the values agree on
    the overlap of the mask with its shifted copy (shifts with empty overlap skipped).
    """
    shape = tuple(shape)
    mask = np.ones(shape, bool) if mask is None else np.asarray(mask, bool)
    keys = list(scores)
    s = np.array([scores[k] for k in keys], dtype=float)
    P = np.stack([np.frombuffer(k, np.uint8).reshape(shape) for k in keys])
    N, d = len(keys), len(shape)

    # with symmetry merging, every oriented version of a patch must be searched
    variants = _symmetry_transforms(shape, mask) if symmetric else [(tuple(range(d)), (False,) * d)]
    best = np.full(N, -np.inf)
    for t in variants:
        Pt = np.stack([_apply(p, *t) for p in P])  # oriented versions
        flat = Pt.reshape(N, -1)
        # substitution neighbours: wildcard one cell (255 = wildcard)
        for j in np.flatnonzero(mask.ravel()):
            m = flat.copy()
            m[:, j] = 255
            k_self = [r.tobytes() for r in m]
            m0 = P.reshape(N, -1).copy()  # targets: canonical patches
            m0[:, j] = 255
            k_tgt = [r.tobytes() for r in m0]
            best = np.maximum(best, _max_excluding_self(k_self, k_tgt, s))
        # shift neighbours along each axis, both directions
        for ax in range(d):
            # overlap of mask with its one-cell-shifted copy (all-True for full box)
            sel = np.take(mask, range(0, shape[ax] - 1), axis=ax) & np.take(mask, range(1, shape[ax]), axis=ax)
            if not sel.any():
                continue
            head_t = [r.tobytes() for r in np.take(Pt, range(0, shape[ax] - 1), axis=ax + 1)[:, sel]]
            tail_t = [r.tobytes() for r in np.take(Pt, range(1, shape[ax]), axis=ax + 1)[:, sel]]
            head_0 = [r.tobytes() for r in np.take(P, range(0, shape[ax] - 1), axis=ax + 1)[:, sel]]
            tail_0 = [r.tobytes() for r in np.take(P, range(1, shape[ax]), axis=ax + 1)[:, sel]]
            best = np.maximum(best, _max_excluding_self(tail_t, head_0, s))  # +1 shift
            best = np.maximum(best, _max_excluding_self(head_t, tail_0, s))  # -1 shift

    keep = (s > best) & (s >= min_score)
    order = np.argsort(-s[keep])
    idx = np.flatnonzero(keep)[order]
    return [(P[i], s[i]) for i in idx]
