"""Seed growing: (1) counts at k+1 equal full enumeration for the generated fragments;
(2) a planted 6-node labelled motif is grown from 3-node seeds."""
import numpy as np, networkx as nx
from autoseed_graph.graph_motifs import grow, randomized, count_fragments, canonical, _prep, _enumerate, _extend

rng = np.random.default_rng(3)
# (1) extension counts == full enumeration
G = nx.gnp_random_graph(60, 0.06, seed=1, directed=True)
for u in G: G.nodes[u]["label"] = int(rng.integers(2))
labs = sorted({G.nodes[u]["label"] for u in G}, key=str)
d = _prep(G, "label", None, labs)
o3 = _enumerate(d, 3)
seeds = dict(list(o3.items())[:5])
child = _extend(d, seeds)
full, _ = count_fragments(G, 4)
assert all(len(s) == full[key] for key, s in child.items())
print(f"ok  extension counts exact ({len(child)} fragments)")

# (2) planted motif: 6 nodes, labels 0..2, specific wiring
motif_lab = [0, 1, 1, 2, 2, 0]
motif_edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5), (1, 2)]
G = nx.gnp_random_graph(400, 0.006, seed=2, directed=True)
for u in G: G.nodes[u]["label"] = int(rng.integers(3))
nxt = 400
for t in range(30):
    ids = list(range(nxt, nxt + 6)); nxt += 6
    for i, l in zip(ids, motif_lab): G.add_node(i, label=l)
    G.add_edges_from((ids[a], ids[b]) for a, b in motif_edges)
    G.add_edge(ids[0], int(rng.integers(400)))
nulls = [randomized(G, seed=s) for s in range(10)]
res, _ = grow(G, nulls, 3, 6, min_count=5)
A = np.zeros((6, 6), int)
for a, b in motif_edges: A[a, b] = 1
target = canonical(motif_lab, A)
for k in res: print(f"  k={k}: {len(res[k])} maxima, top obs/exp {res[k][0][2]}/{res[k][0][3]:.1f}" if res[k] else f"  k={k}: none")
top6 = [key for key, *_ in res.get(6, [])]
assert target in top6, "planted motif not found"
print(f"ok  planted 6-node motif grown from 3-node seeds (rank {top6.index(target)+1} of {len(top6)})")
