"""C null graphs: same invariants as the Python nulls, exact use in counting, and statistically
equivalent expected counts (C and Python nulls use different random numbers)."""
from collections import Counter
import numpy as np, networkx as nx
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

rng = np.random.default_rng(3)
G = nx.gnp_random_graph(400, 0.012, seed=5, directed=True)
for u in G: G.nodes[u]["label"] = f"L{u % 3}"
for e in G.edges: G.edges[e]["s"] = int(rng.choice([-1, 1]))
grp = lambda u, v, d: d["s"]


def degs(H):
    return (Counter((u, H.edges[u, v]["s"]) for u, v in H.edges), Counter((v, H.edges[u, v]["s"]) for u, v in H.edges))


# directed: degrees per group, frozen edges, attributes, no loops/duplicates
fz = set(list(G.edges)[:300])
H = fm.randomized(G, seed=1, group=grp, frozen=fz).to_networkx()
assert degs(H) == degs(G) and fz <= set(H.edges) and H.number_of_edges() == G.number_of_edges()
assert not any(a == b for a, b in H.edges) and len(set(H.edges) - set(G.edges)) > 0.5 * (G.number_of_edges() - 300)
print("ok  C randomized: degrees per group, frozen edges and attributes kept; rewired")

# undirected
U = nx.gnm_random_graph(300, 900, seed=2); D = nx.DiGraph()
for u in U: D.add_node(u, label=f"T{u % 3}")
for a, b in U.edges:
    k = int(rng.integers(1, 4)); D.add_edge(a, b, kind=k); D.add_edge(b, a, kind=k)
fzu = set(list(U.edges)[:100])
H = fm.randomized_undirected(D, seed=4, group=lambda u, v, d: d["kind"], frozen=fzu).to_networkx()
assert all(H.has_edge(b, a) and H.edges[a, b]["kind"] == H.edges[b, a]["kind"] for a, b in H.edges)
dk = lambda X: Counter((u, X.edges[u, v]["kind"]) for u, v in X.edges)
assert dk(H) == dk(D) and all(H.has_edge(a, b) for a, b in fzu) and not any(a == b for a, b in H.edges)
assert len({frozenset(e) for e in H.edges} - {frozenset(e) for e in D.edges}) > 0.5 * 800
print("ok  C randomized_undirected: symmetric, per-label degrees and frozen edges kept; rewired")

# reciprocal
R = nx.gnp_random_graph(400, 0.015, seed=6, directed=True)
for u in R: R.nodes[u]["label"] = "x"
def rstats(X):
    return ({u: sum(1 for v in X.successors(u) if X.has_edge(v, u)) for u in X},
            {u: sum(1 for v in X.successors(u) if not X.has_edge(v, u)) for u in X},
            {u: sum(1 for v in X.predecessors(u) if not X.has_edge(u, v)) for u in X})
H = fm.randomized_reciprocal(R, seed=7).to_networkx()
assert rstats(H) == rstats(R) and H.number_of_edges() == R.number_of_edges()
print("ok  C randomized_reciprocal: mutual partners and single in/out degrees kept")

# NullGraph used directly in counting == its networkx conversion
N = fm.randomized(G, seed=9, group=grp)
assert fm.count_fragments(N, 3, edge_label="s")[0] == fm.count_fragments(N.to_networkx(), 3, edge_label="s")[0]
assert fm.count_fragments(N, 3, edge_label="s", support="mni")[0] == \
    fm.count_fragments(N.to_networkx(), 3, edge_label="s", support="mni")[0]
nulls = [fm.randomized(G, seed=s, group=grp) for s in range(4)]
a, _ = fm.grow(G, nulls, 3, 4, edge_label="s", min_count=3)
b, _ = fm.grow(G, [x.to_networkx() for x in nulls], 3, 4, edge_label="s", min_count=3)
assert a == b
print("ok  NullGraph counted directly == counted after conversion (count_fragments, grow)")

# statistical equivalence: mean 3-node fragment counts over 40 C vs 40 Python nulls
n = 40
cs = [fm.count_fragments(fm.randomized(G, seed=s, group=grp), 3, edge_label="s")[0] for s in range(n)]
ps = [fm.count_fragments(ag.randomized(G, seed=s, group=grp), 3, edge_label="s")[0] for s in range(n)]
keys = [k for k in set().union(*cs, *ps) if sum(c.get(k, 0) for c in cs + ps) >= 40]
worst = 0.0
for k in keys:
    x = np.array([c.get(k, 0) for c in cs], float); y = np.array([c.get(k, 0) for c in ps], float)
    se = np.sqrt(x.var(ddof=1) / n + y.var(ddof=1) / n) + 1e-9
    worst = max(worst, abs(x.mean() - y.mean()) / se)
assert worst < 4.5, worst   # largest of ~700 normal deviates is typically 3.2-3.8
print(f"ok  C and Python nulls give equivalent expected counts ({len(keys)} fragment types, largest |z| {worst:.2f})")

# z_min applies to both scores: every reported maximum has (obs - exp) / sqrt(exp + 1) >= z_min
for score in ("ratio", "excess"):
    for impl in (fm, ag.graph_motifs):
        res, _ = impl.grow(G, nulls, 3, 4, edge_label="s", min_count=3, score=score, z_min=2.0)
        rows = [r for v in res.values() for r in v]
        assert all((o - x) / np.sqrt(x + 1) >= 2.0 for _, _, o, x in rows), (score, impl.__name__)
print("ok  z_min filters maxima for score='ratio' and score='excess' (C and Python)")
