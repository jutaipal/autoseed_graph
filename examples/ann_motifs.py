"""Ground-truth test: motifs in trained sparse MLPs computing y = (a XOR b) AND (c OR d).

Expected structure: a,b feed shared hidden units (XOR); c,d feed shared units (OR);
little a/b-with-c/d mixing in layer 1. Networks: 4-8-4-1 tanh MLP, L1 penalty,
magnitude pruning; only nets that still solve the task after pruning are kept.
Graph: disjoint union of nets; node label = input identity (a,b,c,d) or layer
(h1,h2,y); edge label = weight sign. Null: degree-preserving swaps within
(source layer, target layer, sign).
"""
import sys
from itertools import product
import numpy as np
import networkx as nx
import autoseed_graph
from autoseed_graph.graph_motifs import grow, randomized, fragment_arrays

X = np.array(list(product([0, 1], repeat=4)), float)
Y = ((X[:, 0] != X[:, 1]) & ((X[:, 2] + X[:, 3]) > 0)).astype(float)[:, None]
Xs = 2 * X - 1  # +-1 inputs
SIZES = [4, 8, 4, 1]


def forward(W, b, x):
    hs = [x]
    for l in range(3):
        z = hs[-1] @ W[l] + b[l]
        hs.append(np.tanh(z) if l < 2 else 1 / (1 + np.exp(-z)))
    return hs


def train(seed, steps=6000, lr=0.03, l1=3e-3):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, 1 / np.sqrt(SIZES[l]), (SIZES[l], SIZES[l + 1])) for l in range(3)]
    b = [np.zeros(SIZES[l + 1]) for l in range(3)]
    params = W + b
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        hs = forward(W, b, Xs)
        d = (hs[3] - Y) / len(Y)  # BCE gradient wrt logit
        gW, gb = [None] * 3, [None] * 3
        for l in (2, 1, 0):
            gW[l] = hs[l].T @ d + l1 * np.sign(W[l])
            gb[l] = d.sum(0)
            if l:
                d = (d @ W[l].T) * (1 - hs[l] ** 2)
        for i, (p, g) in enumerate(zip(params, gW + gb)):  # Adam
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def prune(W, b, rel=0.1):
    Wp = [w * (np.abs(w) > rel * np.abs(w).max()) for w in W]
    ok = np.array_equal(forward(Wp, b, Xs)[3] > 0.5, Y > 0.5)
    return Wp, ok


def to_graph(nets):
    G = nx.DiGraph()
    names = [["a", "b", "c", "d"], ["h1"] * 8, ["h2"] * 4, ["y"]]
    for n, Wp in enumerate(nets):
        node = lambda l, i: (n, l, i)
        for l in range(4):
            for i in range(SIZES[l]):
                G.add_node(node(l, i), label=names[l][i], layer=l)
        for l in range(3):
            for i, j in zip(*np.nonzero(Wp[l])):
                G.add_edge(node(l, i), node(l + 1, j), sign=int(np.sign(Wp[l][i, j])))
    for u in [u for u in G if G.degree(u) == 0]:
        G.remove_node(u)  # dead units after pruning
    return G


def describe(key, labels):
    lab, A = fragment_arrays(key)
    names = [f"{'ABCDEFGH'[i]}={labels[l]}" for i, l in enumerate(lab)]
    edges = [f"{'ABCDEFGH'[i]}{'+' if A[i, j] > 0 else '-'}>{'ABCDEFGH'[j]}" for i, j in zip(*np.nonzero(A))]
    return " ".join(names) + " | " + " ".join(edges)


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    nets = []
    for s in range(n_train):
        Wp, ok = prune(*train(s))
        if ok:
            nets.append(Wp)
    print(f"{len(nets)}/{n_train} nets solve the task after pruning")
    G = to_graph(nets)
    print(f"graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    # input-pair convergence in layer 1 (direct ground-truth readout)
    for p, q in [("a", "b"), ("c", "d"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")]:
        shared = sum(1 for h in G if G.nodes[h]["layer"] == 1 and
                     {G.nodes[u]["label"] for u in G.predecessors(h)} >= {p, q})
        print(f"  hidden-1 units fed by both {p},{q}: {shared}")
    grp = lambda u, v, dat: (G.nodes[u]["layer"], G.nodes[v]["layer"], dat["sign"])
    nulls = [randomized(G, seed=s, group=grp) for s in range(20)]
    res, labels = (autoseed_graph.fastmotifs or autoseed_graph.graph_motifs).grow(G, nulls, 3, int(sys.argv[2]) if len(sys.argv) > 2 else 6,
                       edge_label="sign", min_count=5)
    for k, rows in res.items():
        print(f"\nk={k}: {len(rows)} local maxima")
        for key, s, o, e in rows[:6]:
            print(f"  {s:6.2f}  obs {o:4d}  exp {e:6.1f}  {describe(key, labels)}")
