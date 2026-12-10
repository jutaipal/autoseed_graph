"""C/OpenMP version must give identical results to the Python reference."""
import time
import numpy as np, networkx as nx
from autoseed_graph import graph_motifs as py
from autoseed_graph import fastmotifs as fm

rng = np.random.default_rng(7)


def rand_graph(n, p, L, seed):
    G = nx.gnp_random_graph(n, p, seed=seed, directed=True)
    for u in G: G.nodes[u]["label"] = f"L{int(rng.integers(L))}"
    for e in G.edges: G.edges[e]["sign"] = int(rng.choice([-1, 1]))
    G.add_edge(0, 0, sign=1)  # self-loop must be ignored
    return G


# canonical form: C replica == Python, on random labelled signed patterns (incl. symmetric ones)
n_checked = 0
for k in range(1, 9):
    for L in (1, 2, 5):
        for dens in (0.0, 0.2, 0.5, 0.9):
            for _ in range(60 if k < 7 else 15):
                lab = rng.integers(L, size=k).tolist()
                A = (rng.random((k, k)) < dens) * rng.choice([1, -1, 3], (k, k)); np.fill_diagonal(A, 0)
                assert fm.canonical_c(lab, A) == py.canonical(lab, A), (k, lab, A.tolist())
                n_checked += 1
# vertex-transitive cases (directed cycles, complete graphs) hit the largest cells
for k in range(2, 9):
    cyc = np.roll(np.eye(k, dtype=int), 1, axis=1)
    for A in (cyc, cyc + cyc.T, np.ones((k, k), int) - np.eye(k, dtype=int)):
        assert fm.canonical_c([0] * k, A) == py.canonical([0] * k, A); n_checked += 1
print(f"ok  C canonical == Python canonical on {n_checked} patterns (k=1..8)")

# count_fragments
for n, p, L, k, el in [(60, 0.06, 3, 2, None), (60, 0.06, 3, 3, "sign"), (50, 0.08, 2, 4, None),
                       (40, 0.1, 2, 5, "sign"), (30, 0.12, 2, 6, None)]:
    G = rand_graph(n, p, L, int(rng.integers(1e9)))
    a, la = py.count_fragments(G, k, edge_label=el)
    for th in (1, 4):
        b, lb = fm.count_fragments(G, k, edge_label=el, threads=th)
        assert a == b and la == lb, (n, k, el, th)
    print(f"ok  count_fragments n={n} k={k} edge_label={el}: {len(a)} types, {sum(a.values())} sets")

# grow (planted motif, signed and unsigned)
for el in (None, "sign"):
    G = rand_graph(300, 0.008, 3, 11)
    lab = ["L0", "L1", "L1", "L2", "L2", "L0"]; E = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5), (1, 2)]
    for t in range(25):
        ids = list(range(1000 + 6 * t, 1006 + 6 * t))
        for i, l in zip(ids, lab): G.add_node(i, label=l)
        G.add_edges_from(((ids[a], ids[b], {"sign": 1}) for a, b in E))
        G.add_edge(ids[0], int(rng.integers(300)), sign=-1)
    nulls = [py.randomized(G, seed=s, group=(lambda u, v, d: d["sign"]) if el else None) for s in range(6)]
    t0 = time.time(); a, la = py.grow(G, nulls, 3, 6, edge_label=el, min_count=4); t1 = time.time()
    b, lb = fm.grow(G, nulls, 3, 6, edge_label=el, min_count=4); t2 = time.time()
    assert a == b and la == lb, el
    print(f"ok  grow k=3..6 edge_label={el}: identical ({sum(len(v) for v in a.values())} maxima); "
          f"python {t1 - t0:.1f}s, C {t2 - t1:.1f}s")

# hash-partitioned counting is exact
G = rand_graph(50, 0.08, 3, 5)
a, _ = fm.count_fragments(G, 4, edge_label="sign")
for parts in (2, 7):
    b, _ = fm.count_fragments(G, 4, edge_label="sign", n_parts=parts)
    assert a == b
print("ok  n_parts=2,7 give identical counts")
