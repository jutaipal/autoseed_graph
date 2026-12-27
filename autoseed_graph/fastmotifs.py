"""C/OpenMP-backed versions of graph_motifs.count_fragments and graph_motifs.grow.

Same inputs and identical outputs (same canonical keys). The C core enumerates node sets
(ESU) in parallel, computes the canonical form (exact replica of graph_motifs.canonical,
tested) and counts. The library (_fastlib) is built at install time by setup.py.
Limits: fragments of at most 16 nodes; edge labels nonzero integers in -128..127;
at most 65,535 distinct node labels.
"""
import ctypes as C
import importlib.machinery
import os
from collections import Counter

import networkx as nx
import numpy as np

from .graph_motifs import _score

_here = os.path.dirname(os.path.abspath(__file__))
_libs = [os.path.join(_here, "_fastlib" + suf) for suf in importlib.machinery.EXTENSION_SUFFIXES]
_lib = next((p for p in _libs if os.path.exists(p)), None)
if _lib is None:
    raise ImportError("autoseed_graph C core (_fastlib) was not built; reinstall with a C compiler "
                      "(pip install .) or use the pure-Python autoseed_graph.graph_motifs")


KMAX = 16  # as in fastmotifs.c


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
_exm = _g + [C.c_int, _P(np.int32), C.c_int64, _P(np.uint8), C.c_int64,
             _P(np.int32), C.c_int64, _P(np.uint8), C.c_int64, _P(np.uint8), C.c_int64]
_L.extend_multi_count.argtypes = _exm + [C.c_int64, C.c_int, C.c_int]
_L.extend_multi_count.restype = C.POINTER(_Result)
_L.extend_multi_collect.argtypes = _exm + [C.c_int]
_L.extend_multi_collect.restype = C.POINTER(_Result)
_L.canon_many.argtypes = [C.c_int, C.c_int, _P(np.uint16), _P(np.int8), _P(np.uint8)]


_L.null_directed.argtypes = [C.c_int64, _P(np.int32), _P(np.int32), _P(np.int32), _P(np.int64), _P(np.int64),
                             C.c_int64, C.c_uint64]
_L.null_directed.restype = C.c_int64
_L.null_undirected.argtypes = [C.c_int64, _P(np.int32), _P(np.int32), _P(np.int32), _P(np.int64), _P(np.int64),
                               C.c_int64, C.c_uint64]
_L.null_undirected.restype = C.c_int64
_L.null_reciprocal.argtypes = [C.c_int64, _P(np.int32), _P(np.int32), C.c_int64, _P(np.int32), _P(np.int32),
                               C.c_int64, C.c_uint64]
_L.null_reciprocal.restype = C.c_int64
_L.null_reciprocal_grouped.argtypes = [
    C.c_int64, _P(np.int32), _P(np.int32), _P(np.int32), _P(np.int64), _P(np.int64),
    C.c_int64, _P(np.int32), _P(np.int32), _P(np.int32), _P(np.int64), _P(np.int64), _P(np.uint8),
    C.c_int64, C.c_uint64,
]
_L.null_reciprocal_grouped.restype = C.c_int64


class NullGraph:
    """A null graph made by the C swaps: the nodes and node attributes of G, rewired edges.

    Accepted wherever these functions take a graph (count_fragments, grow, occurrences). Edge e keeps
    the attributes of the edge of G it came from. to_networkx() gives a networkx DiGraph.
    """

    def __init__(self, G, nodes, src, dst, eidx, accepted):
        self.G, self.nodes = G, nodes
        self._src, self._dst, self._eidx = src, dst, eidx      # node indices, original edge index (-1: none)
        self.accepted_swaps = int(accepted)
        self._edges = None

    def arrays(self):
        return self._src, self._dst, self._eidx

    def _orig_edges(self):
        if self._edges is None:
            self._edges = [(a, b) for a, b in self.G.edges if a != b]
        return self._edges

    def edge_values(self, name):
        """Value of edge attribute name for every original edge (index as in arrays()[2])."""
        if (self._eidx < 0).any():
            raise ValueError("this null graph has no edge attributes (randomized_reciprocal)")
        cache = self.__dict__.setdefault("_vals", {})
        if name not in cache:
            v = [self.G.edges[e][name] for e in self._orig_edges()]
            for x in v:
                if not (isinstance(x, (int, np.integer)) and x != 0 and -128 <= x <= 127):
                    raise ValueError(f"edge labels must be nonzero integers in -128..127, got {x!r}")
            cache[name] = np.array(v or [1], np.int64)
        return cache[name]

    def number_of_edges(self):
        return len(self._src)

    def to_networkx(self):
        H = nx.DiGraph()
        H.add_nodes_from(self.G.nodes(data=True))
        E = self._orig_edges()
        for a, b, e in zip(self._src, self._dst, self._eidx):
            H.add_edge(self.nodes[a], self.nodes[b], **(dict(self.G.edges[E[e]]) if e >= 0 else {}))
        return H


def _groups(G, edges, group, frozen, key=lambda e: e):
    """gof (group index per edge, -1 frozen), edge order by group, group offsets."""
    if group:
        lab = [group(a, b, G.edges[a, b]) for a, b in edges]
        ids = {g: i for i, g in enumerate(dict.fromkeys(lab))}
        gof = np.array([ids[g] for g in lab], np.int32)
    else:
        gof = np.zeros(len(edges), np.int32)
    if frozen:
        fz = {key(e) for e in frozen}
        gof[[i for i, e in enumerate(edges) if key(e) in fz]] = -1
    ng = int(gof.max()) + 1 if len(gof) and gof.max() >= 0 else 0
    order = np.argsort(gof, kind="stable").astype(np.int64)
    order = order[gof[order] >= 0]
    start = np.zeros(ng + 1, np.int64)
    np.add.at(start, gof[gof >= 0] + 1, 1)
    return gof, order, np.cumsum(start)


def _seed64(seed):
    return int(np.random.SeedSequence(seed).generate_state(1, np.uint64)[0])


def randomized(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """C version of graph_motifs.randomized (same swap rules; different random numbers). Returns a
    NullGraph: every node keeps its in/out degree (per group), edges keep their attributes."""
    nodes = list(G.nodes); idx = {u: i for i, u in enumerate(nodes)}
    edges = [(a, b) for a, b in G.edges if a != b]
    src = np.array([idx[a] for a, b in edges], np.int32); dst = np.array([idx[b] for a, b in edges], np.int32)
    gof, order, start = _groups(G, edges, group, frozen)
    acc = _L.null_directed(len(edges), src, dst, gof, order, start, swaps_per_edge * len(edges), _seed64(seed)) \
        if len(edges) else 0
    return NullGraph(G, nodes, src, dst, np.arange(len(edges)), acc)


def randomized_undirected(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """C version of graph_motifs.randomized_undirected (undirected edges stored as mutual pairs)."""
    nodes = list(G.nodes); idx = {u: i for i, u in enumerate(nodes)}
    und = [(a, b) for a, b in G.edges if idx[a] < idx[b]]
    for a, b in und:
        if not G.has_edge(b, a):
            raise ValueError(f"edge {a}->{b} is not mutual; randomized_undirected needs undirected edges")
    if sum(1 for a, b in G.edges if a != b) != 2 * len(und):
        raise ValueError("every edge must be mutual")
    ua = np.array([idx[a] for a, b in und], np.int32); ub = np.array([idx[b] for a, b in und], np.int32)
    gof, order, start = _groups(G, und, group, frozen, key=frozenset)
    acc = _L.null_undirected(len(und), ua, ub, gof, order, start, swaps_per_edge * len(und), _seed64(seed)) \
        if len(und) else 0
    E = [(a, b) for a, b in G.edges if a != b]; pos = {e: i for i, e in enumerate(E)}
    e_of = np.array([pos[e] for e in und], np.int64)       # attributes of the (a, b) direction
    return NullGraph(G, nodes, np.concatenate([ua, ub]), np.concatenate([ub, ua]), np.concatenate([e_of, e_of]), acc)


def randomized_reciprocal(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """C version of graph_motifs.randomized_reciprocal (keeps mutual partners; edge attributes dropped).
    Supports optional group(u, v, edge_data) -> hashable (preserving per-group single degrees and
    per-group mutual partner counts) and frozen edge set."""
    nodes = list(G.nodes); idx = {u: i for i, u in enumerate(nodes)}
    E = {(idx[a], idx[b]) for a, b in G.edges if a != b}
    mutual = [(a, b) for a, b in E if (b, a) in E and a < b]
    single = [(a, b) for a, b in E if (b, a) not in E]
    sa = np.array([a for a, b in single], np.int32); sb = np.array([b for a, b in single], np.int32)
    if group is None and frozen is None:
        pa = np.array([a for a, b in mutual], np.int32); pb = np.array([b for a, b in mutual], np.int32)
        acc = _L.null_reciprocal(len(sa), sa, sb, len(pa), pa, pb, swaps_per_edge, _seed64(seed))
    else:
        single_edges = [(nodes[a], nodes[b]) for a, b in single]
        sgof, sgorder, sgstart = _groups(G, single_edges, group, frozen)
        fz_und = {frozenset(e) for e in frozen} if frozen else set()
        rank_map = {}
        def _grank(g):
            r = rank_map.get(g)
            if r is None:
                r = len(rank_map)
                rank_map[g] = r
            return r
        pa_l, pb_l, pg_raw, psym_l = [], [], [], []
        for a, b in mutual:
            ua, ub = nodes[a], nodes[b]
            if group:
                r1 = _grank(group(ua, ub, G.edges[ua, ub]))
                r2 = _grank(group(ub, ua, G.edges[ub, ua]))
                if r1 > r2:
                    a, b = b, a
                    ua, ub = ub, ua
                    r1, r2 = r2, r1
                g = (r1, r2)
                sym = 1 if r1 == r2 else 0
            else:
                g = 0
                sym = 1
            pa_l.append(a); pb_l.append(b)
            pg_raw.append(None if frozenset((ua, ub)) in fz_und else g)
            psym_l.append(sym)
        p_ids = {g: i for i, g in enumerate(dict.fromkeys(g for g in pg_raw if g is not None))}
        pgof = np.array([-1 if g is None else p_ids[g] for g in pg_raw], np.int32)
        png = int(pgof.max()) + 1 if len(pgof) and pgof.max() >= 0 else 0
        pgorder = np.argsort(pgof, kind="stable").astype(np.int64)
        pgorder = pgorder[pgof[pgorder] >= 0]
        pgstart = np.zeros(png + 1, np.int64)
        np.add.at(pgstart, pgof[pgof >= 0] + 1, 1)
        pgstart = np.cumsum(pgstart)
        pa = np.array(pa_l, np.int32); pb = np.array(pb_l, np.int32)
        psym = np.array(psym_l, np.uint8)
        acc = _L.null_reciprocal_grouped(
            len(sa), sa, sb, sgof, sgorder, sgstart,
            len(pa), pa, pb, pgof, pgorder, pgstart, psym,
            swaps_per_edge, _seed64(seed),
        )
    src = np.concatenate([sa, pa, pb]); dst = np.concatenate([sb, pb, pa])
    return NullGraph(G, nodes, src, dst, np.full(len(src), -1, np.int64), acc)


class _Graph:
    """CSR arrays of G (same coding as graph_motifs._prep)."""

    def __init__(self, G, label, edge_label, label_list):
        if isinstance(G, NullGraph):
            return self._from_null(G, label, edge_label, label_list)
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

    def _from_null(self, H, label, edge_label, label_list):
        code = {l: i for i, l in enumerate(label_list)}
        self.n = len(H.nodes)
        self.lab = np.array([code[H.G.nodes[u][label]] for u in H.nodes], np.uint16)
        src, dst, eidx = H.arrays()
        el = H.edge_values(edge_label)[eidx] if edge_label else np.ones(len(src), np.int8)
        self._build(src.astype(np.int64), dst.astype(np.int64), el.astype(np.int8))

    def _build(self, src, dst, el):
        o = np.lexsort((dst, src))
        self.oidx = dst[o].astype(np.int32); self.olab = el[o]
        self.optr = np.zeros(self.n + 1, np.int64); np.add.at(self.optr, src + 1, 1); self.optr = np.cumsum(self.optr)
        und = np.unique(np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)]), axis=0) \
            if len(src) else np.zeros((0, 2), np.int64)
        self.nidx = und[:, 1].astype(np.int32)
        self.nptr = np.zeros(self.n + 1, np.int64); np.add.at(self.nptr, und[:, 0] + 1, 1); self.nptr = np.cumsum(self.nptr)

    def args(self):
        return (self.n, self.nptr, self.nidx, self.optr, self.oidx, self.olab, self.lab)

    def in_csr(self):
        """In-edges by target: iptr, iidx (sources, sorted), ilab."""
        if not hasattr(self, "_in"):
            src = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.optr))
            o = np.lexsort((src, self.oidx))
            iptr = np.zeros(self.n + 1, np.int64); np.add.at(iptr, self.oidx.astype(np.int64) + 1, 1)
            self._in = (np.cumsum(iptr), src[o].astype(np.int32), self.olab[o].copy())
        return self._in


def _label_list(G, label):
    base = G.G if isinstance(G, NullGraph) else G
    return sorted({base.nodes[u][label] for u in base.nodes}, key=str)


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
    _check_k(k)
    out = np.zeros(2 * k + k * k, np.uint8)
    _L.canon_many(1, k, np.asarray(labels, np.uint16), np.ascontiguousarray(A, np.int8).ravel(), out)
    return _decode(out.tobytes(), k)


def canonical_many(labels_batch, A_batch):
    """OpenMP-parallel C canonical forms for a batch of n patterns of size k <= KMAX.

    labels_batch: (n, k) integer array; A_batch: (n, k, k) or (n, k*k) integer array.
    Returns list of n canonical keys (tuple_labels, tuple_flat_adj).
    """
    lab = np.ascontiguousarray(labels_batch, np.uint16)
    n, k = lab.shape
    _check_k(k)
    A = np.ascontiguousarray(A_batch, np.int8).reshape(n * k * k)
    kl = 2 * k + k * k
    out = np.zeros(n * kl, np.uint8)
    if n:
        _L.canon_many(n, k, lab.ravel(), A, out)
    raw = out.tobytes()
    return [_decode(raw[i * kl:(i + 1) * kl], k) for i in range(n)]


def count_fragments(G, k, label="label", edge_label=None, threads=0, min_count=1, n_parts=1, support="sets"):
    """Same as graph_motifs.count_fragments (identical keys and counts, support "sets" or "mni");
    optionally only fragments with count >= min_count. n_parts > 1 lowers memory (exact)."""
    _check_k(k)
    label_list = _label_list(G, label)
    g = _Graph(G, label, edge_label, label_list)
    return Counter({_decode(b, k): c for b, c in _count(g, k, None, min_count, threads, n_parts, support).items()}), label_list


def _ext_multi(fn, g, kt, rows1, seed1, n_seed1, rows2, seed2, n_seed2, allowed, n_allowed,
               min_count=None, threads=0, support="sets"):
    """Call extend_multi_count or extend_multi_collect (disjoint 1-node + 2-node extensions)."""
    kl = 2 * kt + kt * kt
    r1 = np.ascontiguousarray(rows1, np.int32) if rows1 is not None and len(rows1) else np.zeros((0, kt - 1), np.int32)
    r2 = np.ascontiguousarray(rows2, np.int32) if rows2 is not None and len(rows2) else np.zeros((0, max(kt - 2, 1)), np.int32)
    s1 = seed1 if n_seed1 else np.zeros(max(2 * (kt - 1) + (kt - 1) ** 2, 1), np.uint8)
    s2 = seed2 if n_seed2 else np.zeros(max(2 * max(kt - 2, 1) + max(kt - 2, 1) ** 2, 1), np.uint8)
    if not len(r1) and not len(r2):
        return {} if fn is _L.extend_multi_count else np.zeros((0, kt), np.int32)
    if allowed is None:
        allowed, n_allowed = np.zeros(kl, np.uint8), 0
    if fn is _L.extend_multi_collect:
        if n_allowed == 0:
            return np.zeros((0, kt), np.int32)
        return _rows(fn(*g.args(), kt, r1, len(r1), s1, n_seed1, r2, len(r2), s2, n_seed2, allowed, n_allowed, threads))
    r = fn(*g.args(), kt, r1, len(r1), s1, n_seed1, r2, len(r2), s2, n_seed2, allowed, n_allowed,
           min_count, _support_code(support), threads)
    try:
        m = r.contents.m
        keys = np.ctypeslib.as_array(r.contents.keys, (m * kl,)).tobytes() if m else b""
        cnt = np.ctypeslib.as_array(r.contents.counts, (m,)).copy() if m else np.zeros(0, np.int64)
    finally:
        _L.free_result(r)
    return {keys[i * kl:(i + 1) * kl]: int(cnt[i]) for i in range(m)}


def grow(G, null_graphs, k0, k_max, label="label", edge_label=None, min_count=5, pseudo=1.0, threads=0,
         n_parts=1, score="ratio", z_min=None, support="sets", shoulders=False, alpha=0.05,
         undirected=False, neighbourhood="autoseed", return_details=False, max_step=1, on_level=None,
         vertical_shard=False, vertical_prior=5.0, alpha_vertical=None):
    """Same as graph_motifs.grow (identical results). With shoulders=False (default), data
    fragments below min_count and null fragments absent from the data are never transferred to
    Python. With shoulders=True, all fragments in data and nulls are counted symmetrically so
    stratified empirical-null max-statistics remain exactly exchangeable. With max_step=2,
    level k combines 1-node extensions from k - 1 and 2-node extensions from k - 2 in C
    (disjoint passes sharing one MNI/count table). With vertical_shard=True (requires
    shoulders=True), suppresses passive dangling-node carry-over from smaller selected motifs
    using parent-anchored vertical shard excess and Bonferroni-calibrated thinning significance.
    Extensions are counted in C without being stored; only occurrences of the active seeds are
    kept (memory-bounded)."""
    if max_step not in (1, 2):
        raise ValueError("max_step must be 1 or 2")
    if vertical_shard and not shoulders:
        raise ValueError("vertical_shard=True requires shoulders=True")
    _check_k(k0); _check_k(k_max)
    label_list = _label_list(G, label)
    gs = [_Graph(H, label, edge_label, label_list) for H in [G] + list(null_graphs)]
    n_null = len(null_graphs)
    parent_levels = {}
    att_rates = None
    if shoulders:
        from .shoulders import StreamingNullStats, screen_motifs, graph_attachment_rates
        if vertical_shard:
            att_rates = graph_attachment_rates(G, label=label, edge_label=edge_label, label_list=label_list)
    seed_state = {}  # k -> (seed_rows_per_graph, sk, ns) or None
    res = {}
    details = {}
    counts = None
    for k in range(k0, k_max + 1):
        if shoulders:
            # Stream observed + null counts one graph at a time directly into StreamingNullStats,
            # discarding each graph's count dict immediately (O(M) dict memory instead of O(D * M)).
            acc = StreamingNullStats(n_null)
            dec_cache = {}
            def _dec_row(raw):
                out = {}
                for b, c in raw.items():
                    dk = dec_cache.get(b)
                    if dk is None:
                        dk = _decode(b, k)
                        dec_cache[b] = dk
                    out[dk] = c
                return out
            dec_obs = None
            st1 = seed_state.get(k - 1) if k > k0 else None
            st2 = seed_state.get(k - 2) if (k > k0 and max_step == 2) else None
            for r_idx, g in enumerate(gs):
                if k == k0:
                    raw = _count(g, k0, None, 1, threads, n_parts, support)
                elif st2 is None:
                    p_rows, p_sk, p_ns = st1
                    raw = _ext(_L.extend_count, g, p_rows[r_idx], k - 1, p_sk, p_ns, None, 0, 1, threads, support)
                else:
                    r1s, sk1, ns1 = st1 if st1 is not None else ([None] * len(gs), None, 0)
                    r2s, sk2, ns2 = st2
                    raw = _ext_multi(_L.extend_multi_count, g, k, r1s[r_idx], sk1, ns1, r2s[r_idx], sk2, ns2,
                                     None, 0, 1, threads, support)
                row_d = _dec_row(raw)
                acc.add_row(r_idx, row_d)
                if r_idx == 0:
                    dec_obs = row_d
                del raw, row_d
            stats = acc.finalize()
            p_arg = ({kk: v for kk, v in parent_levels.items() if kk in (k - 1, k - 2)}
                     if (vertical_shard and k > k0) else None)
            scr = screen_motifs(
                dec_obs, alpha=alpha, min_count=min_count,
                undirected=undirected, neighbourhood=neighbourhood, stats=stats,
                parent_levels=p_arg, attachment_rates=att_rates,
                vertical_prior=vertical_prior, alpha_vertical=alpha_vertical,
            )
            details[k] = scr
            res[k] = [(r["key"], r["residual"], r["observed"], r["expected"]) for r in scr["selected"]]
            seeds = [_key_bytes(r["key"]) for r in scr["selected"]]
            if vertical_shard and scr["selected"]:
                parent_levels[k] = {
                    r["key"]: (int(r["observed"]), float(r["expected"]) * n_null)
                    for r in scr["selected"]
                }
        else:
            if k == k0:
                obs0 = _count(gs[0], k0, None, min_count, threads, n_parts, support)
                counts = [obs0] + [_count(g, k0, list(obs0), 1, threads, 1, support) for g in gs[1:]]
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
            seeds = [enc[key] for key, _ in maxima]
        if on_level is not None:
            on_level(k, res[k], details.get(k))
        if k == k_max:
            break
        if seeds:
            kl = 2 * k + k * k
            sk, ns = _sorted_keys(seeds, kl)
            if k == k0:
                seed_rows = [_rows(_L.esu_collect(*g.args(), k, sk, ns, threads)) for g in gs]
            else:
                st1 = seed_state.get(k - 1)
                st2 = seed_state.get(k - 2) if max_step == 2 else None
                if st2 is None:
                    p_rows, p_sk, p_ns = st1
                    seed_rows = [_ext(_L.extend_collect, g, r, k - 1, p_sk, p_ns, sk, ns, threads=threads)
                                 for g, r in zip(gs, p_rows)]
                else:
                    r1s, sk1, ns1 = st1 if st1 is not None else ([None] * len(gs), None, 0)
                    r2s, sk2, ns2 = st2
                    seed_rows = [_ext_multi(_L.extend_multi_collect, g, k, r1, sk1, ns1, r2, sk2, ns2,
                                            sk, ns, threads=threads)
                                 for g, r1, r2 in zip(gs, r1s, r2s)]
            seed_state[k] = (seed_rows, sk, ns)
        else:
            seed_state[k] = None
        seed_state.pop(k - max_step, None)
        # Prepare (k+1)-node extension counts (for shoulders=True, streamed at start of next iteration)
        st1 = seed_state.get(k)
        st2 = seed_state.get(k - 1) if max_step == 2 else None
        if st1 is None and st2 is None:
            break
        if not shoulders:
            kt = k + 1
            klt = 2 * kt + kt * kt
            if st2 is None:
                p_rows, p_sk, p_ns = st1
                c0 = _ext(_L.extend_count, gs[0], p_rows[0], k, p_sk, p_ns, None, 0, min_count, threads, support)
                al = list(c0)
                counts = [c0] + [(_ext(_L.extend_count, g, r, k, p_sk, p_ns, *_sorted_keys(al, klt), 1, threads, support)
                                  if al else {}) for g, r in zip(gs[1:], p_rows[1:])]
            else:
                r1s, sk1, ns1 = st1 if st1 is not None else ([None] * len(gs), None, 0)
                r2s, sk2, ns2 = st2
                c0 = _ext_multi(_L.extend_multi_count, gs[0], kt, r1s[0], sk1, ns1, r2s[0], sk2, ns2,
                                None, 0, min_count, threads, support)
                al = list(c0)
                al_k, al_n = _sorted_keys(al, klt) if al else (None, 0)
                counts = [c0] + [(_ext_multi(_L.extend_multi_count, g, kt, r1, sk1, ns1, r2, sk2, ns2,
                                             al_k, al_n, 1, threads, support)
                                  if al else {}) for g, r1, r2 in zip(gs[1:], r1s[1:], r2s[1:])]
    if return_details:
        return res, label_list, details
    return res, label_list


def occurrences(G, keys, k, label="label", edge_label=None, threads=0):
    """Node sets (tuples of node ids of G) of all occurrences of the given fragment keys."""
    _check_k(k)
    label_list = _label_list(G, label)
    g = _Graph(G, label, edge_label, label_list)
    nodes = list(G.nodes)
    enc = []
    for labels, flat in keys:
        b = np.asarray(labels, np.uint16).tobytes() + np.asarray(flat, np.int8).tobytes()
        enc.append(b)
    al, na = _sorted_keys(enc, 2 * k + k * k)
    rows = _rows(_L.esu_collect(*g.args(), k, al, na, threads))
    return [tuple(nodes[i] for i in r) for r in rows]


_L.row_orbits.argtypes = [C.c_int, _P(np.int64), _P(np.int32), _P(np.int8), _P(np.uint16), _P(np.int32),
                          C.c_int64, C.c_int, _P(np.uint8), _P(np.int32), C.c_int]
_L.twin_counts.argtypes = [C.c_int, _P(np.int64), _P(np.int32), _P(np.int8), _P(np.int64), _P(np.int32), _P(np.int8),
                           _P(np.uint16), _P(np.int32), _P(np.int32), C.c_int64, C.c_int, C.c_int, _P(np.int8),
                           _P(np.int8), C.c_int, _P(np.int64), C.POINTER(C.c_int64), C.c_int]


def _key_bytes(key):
    return np.asarray(key[0], np.uint16).tobytes() + np.asarray(key[1], np.int8).tobytes()


def twin_families(G, null_graphs, key, label="label", edge_label=None, n_max=100, threads=0, attached="all"):
    """Same as graph_motifs.twin_families (identical results), using the C core for occurrences and
    orbits. G and null graphs may be networkx graphs or NullGraph objects."""
    return twin_families_many(G, null_graphs, [key], label, edge_label, n_max, threads, attached)[key]


def twin_families_many(G, null_graphs, keys, label="label", edge_label=None, n_max=100, threads=0, attached="all"):
    """twin_families for several fragment keys at once (each graph is prepared once).
    Returns {key: [role dicts]} (see graph_motifs.twin_families)."""
    from .graph_motifs import twin_roles, canonical_orbits
    label_list = _label_list(G, label)
    todo = []
    for key in keys:
        k = len(key[0]); _check_k(k)
        roles = twin_roles(key, attached)
        _, korb = canonical_orbits(list(key[0]), np.array(key[1]).reshape(k, k))
        todo.append((key, k, roles, korb, np.frombuffer(_key_bytes(key), np.uint8).copy()))
    curves = {key: {i: [] for i in range(len(roles))} for key, _, roles, _, _ in todo}
    for H in [G] + list(null_graphs):
        g = _Graph(H, label, edge_label, label_list)
        iptr, iidx, ilab = g.in_csr()
        by_k = {}
        for item in todo:  # one enumeration per fragment size, split by canonical key
            if item[2]:
                by_k.setdefault(item[1], []).append(item)
        per_key = {}
        for k, items in by_k.items():
            kl = 2 * k + k * k
            al, na = _sorted_keys([_key_bytes(it[0]) for it in items], kl)
            rows = np.ascontiguousarray(_rows(_L.esu_collect(*g.args(), k, al, na, threads)), np.int32)
            orb = np.zeros(len(rows) * k, np.int32); rk = np.zeros(len(rows) * kl, np.uint8)
            if len(rows):
                _L.row_orbits(g.n, g.optr, g.oidx, g.olab, g.lab, rows, len(rows), k, rk, orb, threads)
            rk = rk.reshape(len(rows), kl); orb = orb.reshape(len(rows), k)
            for it in items:
                sel = (rk == np.frombuffer(_key_bytes(it[0]), np.uint8)).all(axis=1) if len(rows) else np.zeros(0, bool)
                per_key[it[0]] = (np.ascontiguousarray(rows[sel]), np.ascontiguousarray(orb[sel]).ravel())
        for key, k, roles, korb, kb in todo:
            if not roles:
                continue
            rows, orb = per_key[key]
            for ri, (O, core, att, rlab) in enumerate(roles):
                att_out = np.zeros(k, np.int8); att_in = np.zeros(k, np.int8)
                for c in core:
                    att_out[korb[c]], att_in[korb[c]] = att[c]
                m = np.zeros(max(len(rows), 1), np.int64); nc = C.c_int64(0)
                if len(rows):
                    _L.twin_counts(g.n, g.optr, g.oidx, g.olab, iptr, iidx, ilab, g.lab, rows, orb, len(rows), k,
                                   int(O[0]), att_out, att_in, int(rlab), m, C.byref(nc), threads)
                m = m[:nc.value]
                curves[key][ri].append(np.array([(m >= n).sum() for n in range(1, n_max + 1)]))
    return {key: [dict(role=O, core=core, observed=curves[key][i][0],
                       expected=np.mean(curves[key][i][1:], axis=0) if len(curves[key][i]) > 1 else np.zeros(n_max))
                  for i, (O, core, att, rlab) in enumerate(roles)]
            for key, k, roles, korb, kb in todo}


_L.neighbour_keys.argtypes = [C.c_int, C.c_int, _P(np.uint16), _P(np.int8), _P(np.uint8), _P(np.uint8), _P(np.uint8),
                              C.c_int]


def local_maxima(scores, min_score=-np.inf, threads=0):
    """Same as graph_motifs.local_maxima (identical results, ties included), with the neighbour-group
    canonical forms computed in C."""
    keys = list(scores)
    s = np.array([scores[k] for k in keys], dtype=float)
    member = [None] * len(keys)
    by_k = {}
    for i, key in enumerate(keys):
        by_k.setdefault(len(key[0]), []).append(i)
    for k, idx in by_k.items():
        _check_k(k)
        n = len(idx)
        lab = np.ascontiguousarray([keys[i][0] for i in idx], np.uint16).reshape(n * k)
        A = np.ascontiguousarray([keys[i][1] for i in idx], np.int8).reshape(n * k * k)
        if (lab == 65535).any():
            raise ValueError("label code 65535 is reserved")
        kl, kl1 = 2 * k + k * k, 2 * (k - 1) + (k - 1) ** 2
        sub = np.zeros(n * k * kl, np.uint8); dl = np.zeros(n * k * max(kl1, 1), np.uint8); ok = np.zeros(n * k, np.uint8)
        _L.neighbour_keys(n, k, lab, A, sub, dl, ok, threads)
        sub = sub.reshape(n, k, kl); dl = dl.reshape(n, k, max(kl1, 1)); ok = ok.reshape(n, k)
        for j, i in enumerate(idx):
            g = {("sub", k, sub[j, v].tobytes()) for v in range(k)}
            g |= {("del", k, dl[j, v].tobytes()) for v in range(k) if ok[j, v]}
            member[i] = g
    groups = {}
    for i, g in enumerate(member):  # top-2 per group, same order and tie rule as graph_motifs.local_maxima
        for gk in g:
            t = groups.setdefault(gk, [(-np.inf, -1), (-np.inf, -1)])
            if s[i] > t[0][0]:
                t[1] = t[0]
                t[0] = (s[i], i)
            elif s[i] > t[1][0]:
                t[1] = (s[i], i)
    out = []
    for i in range(len(keys)):
        best = -np.inf
        for gk in member[i]:
            (s1, i1), (s2, _) = groups[gk]
            best = max(best, s2 if i1 == i else s1)
        if s[i] > best and s[i] >= min_score:
            out.append((keys[i], s[i]))
    return sorted(out, key=lambda x: -x[1])
