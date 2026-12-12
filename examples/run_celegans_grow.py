"""C. elegans chemical connectome: neuron-class-labelled fragments grown from k0 to k_max,
scored against reciprocity-preserving nulls.
Usage: run_celegans_grow.py <folder with nodes.csv, edges.csv> k0 k_max n_null min_count [support: sets|mni]
Writes celegans_grow_local_maxima.csv in the current folder."""
import os, sys, time
import numpy as np, pandas as pd, networkx as nx
import autoseed_graph
from autoseed_graph.graph_motifs import grow, randomized_reciprocal, fragment_arrays
from celegans_classes import neuron_classes

data, k0, k_max, n_null, min_count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
support = sys.argv[6] if len(sys.argv) > 6 else "sets"
n = pd.read_csv(f"{data}/nodes.csv"); e = pd.read_csv(f"{data}/edges.csv")
n.columns = ["index", "node_type", "node_subtype", "name", "pos"]; e.columns = ["source", "target", "connectivity"]
cls = neuron_classes(zip(n["name"], n["node_type"]))
G = nx.DiGraph()
for r in n.itertuples():
    G.add_node(r.index, label=cls[r.name], name=r.name)
# file edges run post->pre (all 808 muscle-motor edges are muscle->motor; ASH-AVA only as AVA->ASH): reverse
G.add_edges_from((r.target, r.source) for r in e.itertuples() if r.source != r.target)

t = time.time()
nulls = [randomized_reciprocal(G, seed=s) for s in range(n_null)]
res, labels = (autoseed_graph.fastmotifs or autoseed_graph.graph_motifs).grow(G, nulls, k0, k_max, min_count=min_count, support=support)
print(f"done in {time.time() - t:.0f}s")

def describe(key):
    lab, A = fragment_arrays(key)
    L = "ABCDEFGH"
    return " ".join(f"{L[i]}={labels[l]}" for i, l in enumerate(lab)) + " | " + \
        " ".join(f"{L[i]}>{L[j]}" for i, j in zip(*np.nonzero(A)))

rows = [dict(k=k, enrichment=round(s, 1), observed=o, expected=round(x, 2), motif=describe(key))
        for k, lst in res.items() for key, s, o, x in lst]
out = pd.DataFrame(rows)
out.to_csv("celegans_grow_local_maxima.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 160)
for k in res:
    print(f"\nk={k}: {len(res[k])} local maxima")
    print(out[out.k == k].head(10).drop(columns="k").to_string(index=False))
