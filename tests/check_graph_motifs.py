"""Checks for graph_motifs.py:
1. ESU enumeration == brute-force connected k-subsets.
2. Fast local_maxima == brute-force neighbour test using networkx isomorphism.
3. On sequences (directed paths), graph local maxima == kmer_nd 1D Huddinge local maxima.
4. Planted labelled feed-forward loop recovered."""
from collections import Counter
from itertools import combinations
import numpy as np
import networkx as nx
from networkx.algorithms.isomorphism import categorical_node_match, categorical_edge_match
from autoseed_graph.graph_motifs import count_fragments, local_maxima, canonical, _parts, _esu
from autoseed_graph import kmer_nd

rng = np.random.default_rng(1)


def rand_graph(n, p, L, signed=False):
    G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)), directed=True)
    for u in G.nodes:
        G.nodes[u]["label"] = int(rng.integers(L))
    for e in G.edges:
        G.edges[e]["sign"] = int(rng.choice([-1, 1]))
    return G


def to_nx(key):
    labels, A = _parts(key)
    H = nx.DiGraph()
    for i, l in enumerate(labels):
        H.add_node(i, label=l)
    for i, j in zip(*np.nonzero(A)):
        H.add_edge(int(i), int(j), e=int(A[i, j]))
    return H


nm, em = categorical_node_match("label", None), categorical_edge_match("e", None)


def brute_neighbours(P, Q, L):
    if P == Q:
        return False
    HP, HQ = to_nx(P), to_nx(Q)
    labels, A = _parts(P)
    for v in HP.nodes:  # substitution
        for a in range(L):
            if a != labels[v]:
                l2 = labels.copy(); l2[v] = a
                if canonical(l2, A) == Q:
                    return True
    for v in HP.nodes:  # node swap
        Pv = HP.subgraph([u for u in HP if u != v])
        if len(Pv) == 0 or not nx.is_weakly_connected(Pv):
            continue
        for w in HQ.nodes:
            if nx.is_isomorphic(Pv, HQ.subgraph([u for u in HQ if u != w]), node_match=nm, edge_match=em):
                return True
    return False


# 1. ESU vs brute force
for _ in range(5):
    G = nx.gnp_random_graph(12, 0.25, seed=int(rng.integers(1e9)))
    nbrs = {u: set(G[u]) for u in G}
    for k in (2, 3, 4):
        esu = sorted(tuple(sorted(U)) for U in _esu(nbrs, k))
        bf = sorted(U for U in combinations(G.nodes, k) if nx.is_connected(G.subgraph(U)))
        assert esu == bf
print("ok  ESU enumeration == brute force")

# 2. local maxima vs brute force
for n, p, L, k, signed in [(40, 0.08, 2, 3, False), (40, 0.08, 3, 3, True), (30, 0.12, 2, 4, False)]:
    G = rand_graph(n, p, L)
    c, _ = count_fragments(G, k, edge_label="sign" if signed else None)
    fast = {key for key, _ in local_maxima(c)}
    bf = {P for P in c if all(c[P] > c[Q] for Q in c if brute_neighbours(P, Q, L))}
    assert fast == bf, (n, k, signed)
    print(f"ok  n={n} k={k} L={L} signed={signed}  n_frag={len(c)} n_max={len(fast)}")

# 3. sequences as paths: equals 1D Huddinge local maxima from kmer_nd
for k in (3, 4, 5):
    seqs = [rng.integers(0, 4, 150) for _ in range(4)]
    G = nx.DiGraph(); off = 0
    for s in seqs:
        for i, a in enumerate(s):
            G.add_node(off + i, label=int(a))
            if i: G.add_edge(off + i - 1, off + i)
        off += len(s)
    c, label_list = count_fragments(G, k)
    g_max = set()
    for key, _ in local_maxima(c):
        H = to_nx(key)
        order = list(nx.topological_sort(H))
        g_max.add(tuple(label_list[H.nodes[u]["label"]] for u in order))
    kc = kmer_nd.count_patches(seqs, (k,))
    k_max = {tuple(p.tolist()) for p, _ in kmer_nd.local_maxima(kc, (k,))}
    assert g_max == k_max, k
    print(f"ok  paths k={k}: graph maxima == 1D Huddinge maxima ({len(g_max)})")

# 4. planted feed-forward loop with labels (0 -> 1 -> 2, 0 -> 2)
#    raw counts favour fragments built from common sub-fragments, so score = enrichment
#    over degree-preserving randomized graphs (labels fixed)
from autoseed_graph.graph_motifs import randomized
G = rand_graph(300, 0.01, 3)
for t in range(40):
    a, b, c_ = 300 + 3 * t, 301 + 3 * t, 302 + 3 * t  # fresh node ids
    for u, l in [(a, 0), (b, 1), (c_, 2)]:
        G.add_node(u, label=l)
    G.add_edges_from([(a, b), (b, c_), (a, c_)])
    G.add_edge(a, int(rng.integers(300)))  # attach to background
counts, _ = count_fragments(G, 3)
bg = Counter()
for r in range(10):
    bg.update(count_fragments(randomized(G, seed=r), 3)[0])
ffl = canonical([0, 1, 2], [[0, 1, 1], [0, 0, 1], [0, 0, 0]])
top = [k for k, _ in local_maxima(kmer_nd.enrichment(counts, bg))]
assert ffl in top, "FFL not a local maximum"
print(f"ok  planted labelled FFL (count {counts[ffl]}) is an enrichment local maximum (rank {top.index(ffl) + 1} of {len(top)})")
