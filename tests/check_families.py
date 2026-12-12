"""Repeated-unit (twin) families: C path == networkx reference; planted families recovered."""
import numpy as np, networkx as nx
import autoseed_graph as ag
from autoseed_graph import graph_motifs as py
from autoseed_graph import fastmotifs as fm

rng = np.random.default_rng(8)
# 1. identical to the reference on random signed graphs, all 3- and 4-node fragment types with twin roles
for n, p, k in [(60, 0.05, 3), (40, 0.08, 4)]:
    G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)), directed=True)
    for u in G: G.nodes[u]["label"] = int(rng.integers(2))
    for e in G.edges: G.edges[e]["s"] = int(rng.choice([-1, 1]))
    nulls = [fm.randomized(G, seed=s, group=lambda u, v, d: d["s"]) for s in range(2)]
    counts, _ = fm.count_fragments(G, k, edge_label="s")
    keys = [key for key in counts if py.twin_roles(key, "any")][:12]
    for key in keys:
        for att in ("all", "any"):
            a = py.twin_families(G, nulls, key, edge_label="s", n_max=8, attached=att)
            b = fm.twin_families(G, nulls, key, edge_label="s", n_max=8, attached=att)
            assert len(a) == len(b) and all(x["role"] == y["role"] and (x["observed"] == y["observed"]).all()
                                            and np.allclose(x["expected"], y["expected"]) for x, y in zip(a, b)), key
    print(f"ok  twin families C == reference, k={k}: {len(keys)} fragments")

# 2. a single TF with n targets is explained by its out-degree (kept by the nulls), so it is not enriched;
#    planted bi-fans (15 pairs of 'T' sharing 10 'g' targets) are: pairs sharing >= 10 targets
G = nx.DiGraph()
for i in range(200): G.add_node(f"T{i}", label="T")
for i in range(3000): G.add_node(f"g{i}", label="g")
for i in range(200):
    for j in rng.choice(3000, int(rng.integers(3, 15)), replace=False): G.add_edge(f"T{i}", f"g{j}", s=1)
for i in range(15):
    for j in rng.choice(3000, 10, replace=False):
        G.add_edge(f"T{2 * i}", f"g{j}", s=1); G.add_edge(f"T{2 * i + 1}", f"g{j}", s=1)
nulls = [fm.randomized(G, seed=s, group=lambda u, v, d: d["s"]) for s in range(10)]
labels = sorted({"T", "g"}); T, g = labels.index("T"), labels.index("g")
fan = py.canonical([T, g, g], [[0, 1, 1], [0, 0, 0], [0, 0, 0]])
sim = [x for x in fm.twin_families(G, nulls, fan, edge_label="s", n_max=20, attached="any") if len(x["role"]) == 2][0]
assert abs(sim["observed"][9] - sim["expected"][9]) <= 2, (sim["observed"][9], sim["expected"][9])
bifan = py.canonical([T, T, g], [[0, 0, 1], [0, 0, 1], [0, 0, 0]])
fam = fm.twin_families(G, nulls, bifan, edge_label="s", n_max=20)
f = [x for x in fam if len(x["core"]) == 2][0]    # core: the two TFs; role: their shared targets
assert f["observed"][9] >= 15 and f["expected"][9] < 1, (f["observed"][9], f["expected"][9])
print(f"ok  single TF with >= 10 targets: observed {sim['observed'][9]}, expected {sim['expected'][9]:.1f} (degree); "
      f"planted bi-fans, TF pairs sharing >= 10 targets: observed {f['observed'][9]}, expected {f['expected'][9]:.1f}")

# collapse_twins: operon-like twins merged, multiplicities and edges right
G = nx.DiGraph()
for t in ("A", "B", "C"): G.add_node(t, label="T")
for i in range(6): G.add_node(f"g{i}", label="g")
for i in range(3): G.add_edge("A", f"g{i}", s=1); G.add_edge("B", f"g{i}", s=1)   # g0-g2: twins (A+, B+)
for i in range(3, 6): G.add_edge("A", f"g{i}", s=-1)                               # g3-g5: twins (A-)
G.add_edge("C", "A", s=1); G.add_edge("C", "B", s=1)                                # A, B share C as regulator
Q, mem = ag.collapse_twins(G, edge_label="s")
assert sorted(len(v) for v in mem.values()) == [1, 1, 1, 3, 3], mem          # A, B differ (A also -> g3..g5)
assert Q.number_of_edges() == 5 and all(Q.nodes[u]["multiplicity"] == len(mem[u]) for u in Q)
H = nx.DiGraph([("X", "y1"), ("X", "y2"), ("Z", "X2"), ("X2", "y3")])            # y1,y2 twins; nothing else
nx.set_node_attributes(H, "n", "label")
Q2, m2 = ag.collapse_twins(H)
assert sorted(len(v) for v in m2.values()) == [1, 1, 1, 1, 2]
G3 = nx.DiGraph([("r", "a1"), ("r", "a2"), ("a1", "b1"), ("a2", "b2")])         # no twins: b1,b2 have different parents,
nx.set_node_attributes(G3, "n", "label")                                         # a1,a2 different children
Q3, m3 = ag.collapse_twins(G3)
assert Q3.number_of_nodes() == 5
G4 = nx.DiGraph([("r", "a1"), ("r", "a2"), ("a1", "b"), ("a2", "b")])           # a1,a2 twins -> merged in round 1
nx.set_node_attributes(G4, "n", "label")
Q4, m4 = ag.collapse_twins(G4)
assert Q4.number_of_nodes() == 3 and sorted(len(v) for v in m4.values()) == [1, 1, 2]
print("ok  collapse_twins: twins merged with multiplicities; non-twins kept")
