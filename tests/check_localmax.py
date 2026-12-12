"""C local maxima == Python local maxima (same maxima, scores and order), including ties."""
import time
import numpy as np, networkx as nx
from autoseed_graph import graph_motifs as py
from autoseed_graph import fastmotifs as fm

rng = np.random.default_rng(12)
for n, p, L, k, el in [(80, 0.05, 2, 3, None), (60, 0.06, 3, 3, "s"), (40, 0.09, 2, 4, "s"), (30, 0.12, 2, 5, None)]:
    G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)), directed=True)
    for u in G: G.nodes[u]["label"] = int(rng.integers(L))
    for e in G.edges: G.edges[e]["s"] = int(rng.choice([-1, 1]))
    c, _ = fm.count_fragments(G, k, edge_label=el)
    for trial in range(20):
        if trial % 2:   # integer scores with many ties
            sc = {key: float(rng.integers(0, 4)) for key in c}
        else:
            sc = {key: float(x) for key, x in zip(c, rng.random(len(c)))}
        for ms in (-np.inf, 0.5):
            assert fm.local_maxima(sc, ms) == py.local_maxima(sc, ms), (n, k, trial)
    print(f"ok  C local maxima == Python, k={k}: {len(c)} fragment types, 40 score sets (ties included)")
# mixed sizes in one dict
G = nx.gnp_random_graph(50, 0.07, seed=3, directed=True)
for u in G: G.nodes[u]["label"] = int(rng.integers(2))
sc = {**{key: float(v) for key, v in fm.count_fragments(G, 3)[0].items()}, **{key: float(v) for key, v in fm.count_fragments(G, 4)[0].items()}}
assert fm.local_maxima(sc) == py.local_maxima(sc)
print("ok  mixed fragment sizes")
