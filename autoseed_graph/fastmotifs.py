"""C/OpenMP-backed versions of graph_motifs.count_fragments and graph_motifs.grow.

Same inputs and identical outputs (same canonical keys). The C core enumerates node sets
(ESU) in parallel, computes the canonical form (exact replica of graph_motifs.canonical,
tested) and counts. The library (_fastlib) is built at install time by setup.py.
Limits: fragments of at most 10 nodes; edge labels nonzero integers in -128..127;
at most 65,535 distinct node labels.
"""
import ctypes as C
import importlib.machinery
import os
from collections import Counter

import numpy as np

from .graph_motifs import local_maxima, _score

_here = os.path.dirname(os.path.abspath(__file__))
_libs = [os.path.join(_here, "_fastlib" + suf) for suf in importlib.machinery.EXTENSION_SUFFIXES]
_lib = next((p for p in _libs if os.path.exists(p)), None)
if _lib is None:
    raise ImportError("autoseed_graph C core (_fastlib) was not built; reinstall with a C compiler "
                      "(pip install .) or use the pure-Python autoseed_graph.graph_motifs")


KMAX = 10  # as in fastmotifs.c


def _check_k(k):
    if not 1 <= int(k) <= KMAX:
        raise ValueError(f"fragment size k must be between 1 and {KMAX} for the C core")


class _Result(C.Structure):
    _fields_ = [("m", C.c_int64), ("kl", C.c_int), ("keys", C.POINTER(C.c_uint8)),
                ("counts", C.POINTER(C.c_int64)), ("rows", C.POINTER(C.c_int32)), ("k", C.c_int)]


_L = C.CDLL(_lib)
_P = np.ctypeslib.ndpointer
_g = [C.c_int, _P(np.int64), _P(np.int32), _P(np.int64), _P(np.int32), _P(np.int8), _P(np.uint16)]
_L.esu_count.argtypes = _g + [C.c_int, _P(np.uint8), C.c_int64, C.c_int64, C.c_int, C.c_int, C.c_int]
_L.esu_count.restype = C.POINTER(_Result)
_L.esu_collect.argtypes = _g + [C.c_int, _P(np.uint8), C.c_int64, C.c_int]
_L.esu_collect.restype = C.POINTER(_Result)
_L.extend_rows.argtypes = [C.c_int, _P(np.int64), _P(np.int32), _P(np.int32), C.c_int64, C.c_int, C.c_int]
_L.extend_rows.restype = C.POINTER(_Result)
_L.raw_keys.argtypes = [C.c_int, _P(np.int64), _P(np.int32), _P(np.int8), _P(np.uint16), _P(np.int32),
                        C.c_int64, C.c_int, _P(np.uint8), C.c_int]
_L.free_result.argtypes = [C.POINTER(_Result)]
_ex = _g + [_P(np.int32), C.c_int64, C.c_int, _P(np.uint8), C.c_int64, _P(np.uint8), C.c_int64]
_L.extend_count.argtypes = _ex + [C.c_int64, C.c_int, C.c_int]
_L.extend_count.restype = C.POINTER(_Result)
_L.extend_collect.argtypes = _ex + [C.c_int]
_L.extend_collect.restype = C.POINTER(_Result)
_L.canon_many.argtypes = [C.c_int, C.c_int, _P(np.uint16), _P(np.int8), _P(np.uint8)]


class _Graph:
    """CSR arrays of G (same coding as graph_motifs._prep)."""

    def __init__(self, G, label, edge_label, label_list):
        nodes = list(G.nodes)
        idx = {u: i for i, u in enumerate(nodes)}
        code = {l: i for i, l in enumerate(label_list)}
        if len(label_list) >= 65536:
            raise ValueError("at most 65,535 distinct node labels")
        self.n = len(nodes)
        self.lab = np.array([code[G.nodes[u][label]] for u in nodes], np.uint16)
        src, dst, el = [], [], []
        for a, b, data in G.edges(data=True):
            if a == b:
                continue  # self-loops ignored (as in graph_motifs)
            v = data[edge_label] if edge_label else 1
            if not (isinstance(v, (int, np.integer)) and v != 0 and -128 <= v <= 127):
                raise ValueError(f"edge labels must be nonzero integers in -128..127, got {v!r}")
            src.append(idx[a]); dst.append(idx[b]); el.append(v)
        src, dst, el = np.array(src, np.int64), np.array(dst, np.int64), np.array(el, np.int8)
        o = np.lexsort((dst, src))
        self.oidx = dst[o].astype(np.int32); self.olab = el[o]
        self.optr = np.zeros(self.n + 1, np.int64); np.add.at(self.optr, src + 1, 1); self.optr = np.cumsum(self.optr)
        und = np.unique(np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)]), axis=0) \
            if len(src) else np.zeros((0, 2), np.int64)
        self.nidx = und[:, 1].astype(np.int32)
        self.nptr = np.zeros(self.n + 1, np.int64); np.add.at(self.nptr, und[:, 0] + 1, 1); self.nptr = np.cumsum(self.nptr)

    def args(self):
        return (self.n, self.nptr, self.nidx, self.optr, self.oidx, self.olab, self.lab)


def _decode(b, k):
    """Canonical key bytes from C -> graph_motifs key (tuple labels, tuple adjacency)."""
    return (tuple(np.frombuffer(b[:2 * k], np.uint16).astype(int).tolist()),
            tuple(np.frombuffer(b[2 * k:], np.int8).astype(int).tolist()))


def _sorted_keys(keys, kl):
    keys = sorted(keys)
    return (np.frombuffer(b"".join(keys), np.uint8).copy() if keys else np.zeros(kl, np.uint8)), len(keys)


_SUPPORT = {"sets": 0, "mni": 1}


def _support_code(support):
    if support not in _SUPPORT:
        raise ValueError('support must be "sets" or "mni"')
    return _SUPPORT[support]


def _count(g, k, allowed=None, min_count=1, threads=0, n_parts=1, support="sets"):
    """{canonical key bytes: count} (only allowed keys if given; count >= min_count).
    n_parts > 1: exact hash-partitioned passes to bound memory."""
    kl = 2 * k + k * k
    al, na = _sorted_keys(allowed, kl) if allowed is not None else (np.zeros(kl, np.uint8), 0)
    if allowed is not None and na == 0:
        return {}
    r = _L.esu_count(*g.args(), k, al, na, min_count, n_parts, _support_code(support), threads)
    try:
        m = r.contents.m
        keys = np.ctypeslib.as_array(r.contents.keys, (m * kl,)).tobytes() if m else b""
        cnt = np.ctypeslib.as_array(r.contents.counts, (m,)).copy() if m else np.zeros(0, np.int64)
    finally:
        _L.free_result(r)
    return {keys[i * kl:(i + 1) * kl]: int(cnt[i]) for i in range(m)}


def _rows(r):
    try:
        m, k = r.contents.m, r.contents.k
        return np.ctypeslib.as_array(r.contents.rows, (m * k,)).reshape(m, k).copy() if m else np.zeros((0, k), np.int32)
    finally:
        _L.free_result(r)


def _ext(fn, g, rows, k, seed_keys, n_seed, allowed, n_allowed, min_count=None, threads=0, support="sets"):
    """Call extend_count (min_count given: returns {key bytes: count}) or extend_collect (returns rows)."""
    rows = np.ascontiguousarray(rows, np.int32)
    k2 = k + 1; kl2 = 2 * k2 + k2 * k2
    if not len(rows):
        return {} if fn is _L.extend_count else np.zeros((0, k2), np.int32)
    if allowed is None:
        allowed, n_allowed = np.zeros(kl2, np.uint8), 0
    if fn is _L.extend_collect:
        if n_allowed == 0:
            return np.zeros((0, k2), np.int32)
        return _rows(fn(*g.args(), rows, len(rows), k, seed_keys, n_seed, allowed, n_allowed, threads))
    r = fn(*g.args(), rows, len(rows), k, seed_keys, n_seed, allowed, n_allowed, min_count, _support_code(support), threads)
    try:
        m = r.contents.m
        keys = np.ctypeslib.as_array(r.contents.keys, (m * kl2,)).tobytes() if m else b""
        cnt = np.ctypeslib.as_array(r.contents.counts, (m,)).copy() if m else np.zeros(0, np.int64)
    finally:
        _L.free_result(r)
    return {keys[i * kl2:(i + 1) * kl2]: int(cnt[i]) for i in range(m)}


def _keys_of_rows(g, rows, threads):
    k = rows.shape[1]; kl = 2 * k + k * k
    out = np.zeros(len(rows) * kl, np.uint8)
    if len(rows):
        _L.raw_keys(g.n, g.optr, g.oidx, g.olab, g.lab, np.ascontiguousarray(rows, np.int32), len(rows), k, out, threads)
    return out.reshape(len(rows), kl)


def _group_rows(g, rows, threads):
    """{canonical key bytes: rows} for unique rows."""
    if not len(rows):
        return {}
    rows = np.unique(rows, axis=0)
    keys = _keys_of_rows(g, rows, threads)
    u, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(u) + 1))
    return {u[i].tobytes(): rows[order[bounds[i]:bounds[i + 1]]] for i in range(len(u))}


def canonical_c(labels, A):
    """C canonical form of one pattern (for testing against graph_motifs.canonical)."""
    k = len(labels)
    out = np.zeros(2 * k + k * k, np.uint8)
    _L.canon_many(1, k, np.asarray(labels, np.uint16), np.ascontiguousarray(A, np.int8).ravel(), out)
    return _decode(out.tobytes(), k)


def count_fragments(G, k, label="label", edge_label=None, threads=0, min_count=1, n_parts=1, support="sets"):
    """Same as graph_motifs.count_fragments (identical keys and counts, support "sets" or "mni");
    optionally only fragments with count >= min_count. n_parts > 1 lowers memory (exact)."""
    _check_k(k)
    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    g = _Graph(G, label, edge_label, label_list)
    return Counter({_decode(b, k): c for b, c in _count(g, k, None, min_count, threads, n_parts, support).items()}), label_list


def grow(G, null_graphs, k0, k_max, label="label", edge_label=None, min_count=5, pseudo=1.0, threads=0,
         n_parts=1, score="ratio", z_min=None, support="sets"):
    """Same as graph_motifs.grow (identical results). Data fragments below min_count and
    null fragments absent from the data are never transferred to Python. Extensions are counted in C
    without being stored; only occurrences of the current seeds are kept (memory-bounded)."""
    _check_k(k0); _check_k(k_max)
    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    gs = [_Graph(H, label, edge_label, label_list) for H in [G] + list(null_graphs)]
    n_null = len(null_graphs)
    obs = _count(gs[0], k0, None, min_count, threads, n_parts, support)
    counts = [obs] + [_count(g, k0, list(obs), 1, threads, 1, support) for g in gs[1:]]
    prev = None
    res = {}
    for k in range(k0, k_max + 1):
        obs = counts[0]
        exp = Counter()
        for cn in counts[1:]:
            exp.update(cn)
        dec = {b: _decode(b, k) for b, c in obs.items() if c >= min_count}
        sc = {dec[b]: _score(obs[b], exp.get(b, 0) / n_null, pseudo, score, z_min) for b in dec}
        sc = {key: v for key, v in sc.items() if v is not None}
        maxima = local_maxima(sc)
        enc = {v: b for b, v in dec.items()}
        res[k] = [(key, s, obs[enc[key]], exp.get(enc[key], 0) / n_null) for key, s in maxima]
        if k == k_max or not maxima:
            break
        seeds = [enc[key] for key, _ in maxima]
        kl = 2 * k + k * k
        sk, ns = _sorted_keys(seeds, kl)
        if prev is None:  # level k0: occurrences of the seeds by enumeration
            seed_rows = [_rows(_L.esu_collect(*g.args(), k, sk, ns, threads)) for g in gs]
        else:             # occurrences of the seeds among the extensions of the previous seeds
            p_rows, p_k, p_sk, p_ns = prev
            seed_rows = [_ext(_L.extend_collect, g, r, p_k, p_sk, p_ns, sk, ns, threads=threads)
                         for g, r in zip(gs, p_rows)]
        # (k+1)-node extensions, counted without storing them
        c0 = _ext(_L.extend_count, gs[0], seed_rows[0], k, sk, ns, None, 0, min_count, threads, support)
        al = list(c0)
        counts = [c0] + [(_ext(_L.extend_count, g, r, k, sk, ns, *_sorted_keys(al, 2 * (k + 1) + (k + 1) ** 2), 1, threads, support)
                          if al else {}) for g, r in zip(gs[1:], seed_rows[1:])]
        prev = (seed_rows, k, sk, ns)
    return res, label_list


def occurrences(G, keys, k, label="label", edge_label=None, threads=0):
    """Node sets (tuples of node ids of G) of all occurrences of the given fragment keys."""
    _check_k(k)
    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    g = _Graph(G, label, edge_label, label_list)
    nodes = list(G.nodes)
    enc = []
    for labels, flat in keys:
        b = np.asarray(labels, np.uint16).tobytes() + np.asarray(flat, np.int8).tobytes()
        enc.append(b)
    al, na = _sorted_keys(enc, 2 * k + k * k)
    rows = _rows(_L.esu_collect(*g.args(), k, al, na, threads))
    return [tuple(nodes[i] for i in r) for r in rows]
