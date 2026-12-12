"""Minimum-image support: C == Python reference (independent brute-force orbits), hand-checked cases,
and grow with support='mni' identical in C and Python."""
import numpy as np, networkx as nx
from autoseed_graph import graph_motifs as py
from autoseed_graph import fastmotifs as fm

# hand-checked: star with hub h -> 50 leaves: 1225 node sets of the fan-out, but MNI support = 1 (one hub)
G = nx.DiGraph([("h", f"x{i}") for i in range(50)])
nx.set_node_attributes(G, "a", "label")
c, _ = fm.count_fragments(G, 3); m, _ = fm.count_fragments(G, 3, support="mni")
assert list(c.values()) == [1225] and list(m.values()) == [1], (c, m)
# directed 3-cycle: all 3 nodes in one orbit -> support = 3 distinct nodes from 1 occurrence
G = nx.DiGraph([(0, 1), (1, 2), (2, 0)]); nx.set_node_attributes(G, "a", "label")
assert list(fm.count_fragments(G, 3, support="mni")[0].values()) == [3]
# two disjoint FFLs a->b->c, a->c: 3 orbits, 2 distinct nodes each -> support 2
G = nx.DiGraph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]); nx.set_node_attributes(G, "a", "label")
assert list(fm.count_fragments(G, 3, support="mni")[0].values()) == [2]
print("ok  hand-checked MNI cases (star 1225 sets -> support 1; 3-cycle -> 3; two FFLs -> 2)")

rng = np.random.default_rng(11)
for n, p, L, k, el in [(60, 0.06, 2, 3, None), (50, 0.07, 3, 3, "s"), (40, 0.09, 2, 4, "s"), (30, 0.12, 2, 5, None)]:
    G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)), directed=True)
    for u in G: G.nodes[u]["label"] = int(rng.integers(L))
    for e in G.edges: G.edges[e]["s"] = int(rng.choice([-1, 1]))
    a, _ = py.count_fragments(G, k, edge_label=el, support="mni")
    for th in (1, 2):
        b, _ = fm.count_fragments(G, k, edge_label=el, support="mni", threads=th)
        assert a == b, (n, k, el)
    print(f"ok  MNI support C == Python, n={n} k={k} edge_label={el}: {len(a)} types")

G = nx.gnp_random_graph(200, 0.02, seed=4, directed=True)
for u in G: G.nodes[u]["label"] = int(rng.integers(3))
for e in G.edges: G.edges[e]["s"] = int(rng.choice([-1, 1]))
nulls = [py.randomized(G, seed=s, group=lambda u, v, d: d["s"]) for s in range(4)]
for score in ("ratio", "excess"):
    a, _ = py.grow(G, nulls, 3, 5, edge_label="s", min_count=3, score=score, support="mni")
    b, _ = fm.grow(G, nulls, 3, 5, edge_label="s", min_count=3, score=score, support="mni")
    assert {k: sorted(v) for k, v in a.items()} == {k: sorted(v) for k, v in b.items()}, score
    print(f"ok  grow k=3..5 support=mni score={score}: C == Python ({sum(len(v) for v in a.values())} maxima)")
