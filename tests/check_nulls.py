"""Checks for score='excess', frozen edges and permuted_labels."""
from collections import Counter
import numpy as np, networkx as nx
from autoseed_graph import graph_motifs as py
from autoseed_graph import fastmotifs as fm

rng = np.random.default_rng(5)
G = nx.gnp_random_graph(300, 0.02, seed=3, directed=True)
for u in G: G.nodes[u]["label"] = f"T{u % 4}"
for e in G.edges: G.edges[e]["sign"] = 1 if G.nodes[e[0]]["label"] in ("T0", "T1") else -1

# excess score: C and Python grow identical; scores are obs - exp
nulls = [py.randomized(G, seed=s, group=lambda u, v, d: d["sign"]) for s in range(5)]
for z in (None, 2.0):
    a, _ = py.grow(G, nulls, 3, 4, edge_label="sign", min_count=3, score="excess", z_min=z)
    b, _ = fm.grow(G, nulls, 3, 4, edge_label="sign", min_count=3, score="excess", z_min=z)
    assert {k: sorted(v) for k, v in a.items()} == {k: sorted(v) for k, v in b.items()}
    for k, rows in a.items():
        for key, s, o, e in rows:
            assert abs(s - (o - e)) < 1e-9 and (z is None or (o - e) / np.sqrt(e + 1) >= z)
print("ok  excess score: C == Python, score = obs - exp, z filter applied")

# frozen edges stay; degrees kept
fr = set(list(G.edges)[:200])
H = py.randomized(G, seed=1, frozen=fr)
assert fr <= set(H.edges) and dict(G.in_degree()) == dict(H.in_degree()) and dict(G.out_degree()) == dict(H.out_degree())
assert len(set(H.edges) - set(G.edges)) > 0.5 * (G.number_of_edges() - 200)
print("ok  frozen edges kept, degrees kept, other edges rewired")

# permuted labels: wiring identical, label counts kept, type table within tol, strata respected
sign_of = {"T0": 1, "T1": 1, "T2": -1, "T3": -1}
for tol in (None, 0.0, 0.1):
    H = py.permuted_labels(G, seed=2, tol=tol, stratum=lambda u: u % 2, edge_attr=("sign", sign_of.get))
    assert set(H.edges) == set(G.edges)
    assert Counter(nx.get_node_attributes(H, "label").values()) == Counter(nx.get_node_attributes(G, "label").values())
    assert all(H.nodes[u]["label"] in {f"T{x}" for x in range(4) if x % 2 == u % 2} for u in H)  # stratum = parity, labels T0/T2 vs T1/T3
    M0 = Counter((G.nodes[a]["label"], G.nodes[b]["label"]) for a, b in G.edges)
    M = Counter((H.nodes[a]["label"], H.nodes[b]["label"]) for a, b in H.edges)
    err = sum(abs(M[k] - M0[k]) for k in set(M) | set(M0)) / G.number_of_edges()
    assert abs(err - H.graph["table_error"]) < 1e-9 and (tol is None or err <= tol + 1e-12)
    assert all(H.edges[e]["sign"] == sign_of[H.nodes[e[0]]["label"]] for e in H.edges)
    print(f"ok  permuted_labels tol={tol}: wiring same, labels/strata kept, table error {err:.3f}, swaps {H.graph['label_swaps_accepted']}")

# randomized_undirected: symmetric, per-label degrees kept, labels kept, edges rewired
from collections import Counter as _C
U = nx.gnm_random_graph(200, 600, seed=7)
D = nx.DiGraph()
for u in U: D.add_node(u, label=f"T{u % 3}")
for a, b in U.edges:
    lab = int(rng.integers(1, 4))
    D.add_edge(a, b, kind=lab); D.add_edge(b, a, kind=lab)
H = py.randomized_undirected(D, seed=3, group=lambda u, v, d: d["kind"])
assert all(H.has_edge(b, a) and H.edges[a, b]["kind"] == H.edges[b, a]["kind"] for a, b in H.edges)
deg = lambda X: _C((u, X.edges[u, v]["kind"]) for u, v in X.edges)
assert deg(H) == deg(D) and H.number_of_edges() == D.number_of_edges()
assert not any(a == b for a, b in H.edges)
changed = len({frozenset(e) for e in H.edges} - {frozenset(e) for e in D.edges})
assert changed > 0.5 * U.number_of_edges()
print(f"ok  randomized_undirected: symmetric, per-label degrees kept, {changed} of {U.number_of_edges()} edges rewired")
