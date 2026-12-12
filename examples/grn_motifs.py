"""Local-maximum motifs in a signed TF -> gene network (see grn_build.py).
Nulls: degree-preserving swaps within sign groups (each node's in/out degree per sign kept).
Usage: grn_motifs.py <prefix> k_max n_null z_min out.csv [rounds] [score: excess|ratio] [null: plain|reciprocal] [support: sets|mni]"""
import sys, time
import numpy as np, pandas as pd, networkx as nx
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

prefix, k_max, n_null, z_min, out_csv = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 1
score = sys.argv[7] if len(sys.argv) > 7 else "excess"
null = sys.argv[8] if len(sys.argv) > 8 else "plain"
support = sys.argv[9] if len(sys.argv) > 9 else "sets"
n = pd.read_csv(f"{prefix}_nodes.csv"); e = pd.read_csv(f"{prefix}_edges.csv")
G = nx.DiGraph(); G.add_nodes_from((g, {"label": l}) for g, l in zip(n.gene, n.label))
G.add_edges_from((a, b, {"sign": int(s)}) for a, b, s in zip(e.source, e.target, e.sign))
S = {1: "+", -1: "-", 2: "?", 3: "±"}
L = "ABCDEFGHIJ"

def describe(key, labels):
    lab, A = ag.fragment_arrays(key)
    return " ".join(f"{L[i]}={labels[l]}" for i, l in enumerate(lab)) + " | " + \
        " ".join(f"{L[i]}{S[int(A[i, j])]}>{L[j]}" for i, j in zip(*np.nonzero(A)))

rows, kept, frozen = [], [], set()
for rnd in range(1, rounds + 1):
    t = time.time()
    if null == "plain":
        nulls = [ag.randomized(G, seed=s, group=lambda u, v, d: d["sign"], frozen=frozen) for s in range(n_null)]
    else:  # keeps mutual partners; signs reassigned from the real edges is not possible -> unsigned only
        nulls = [ag.randomized_reciprocal(G, seed=s) for s in range(n_null)]
    print(f"round {rnd}: nulls {time.time() - t:.0f}s", flush=True); t = time.time()
    res, labels = fm.grow(G, nulls, 3, k_max, edge_label="sign", min_count=10, score=score, z_min=z_min, support=support)
    print(f"  grow {time.time() - t:.0f}s: " + ", ".join(f"k={k}: {len(v)} maxima" for k, v in res.items()), flush=True)
    for k, lst in res.items():
        for key, s, o, x in lst:
            rows.append(dict(round=rnd, k=k, excess=round(s, 1), observed=o, expected=round(x, 1),
                             ratio=round((o + 1) / (x + 1), 2), z=round((o - x) / np.sqrt(x + 1), 1), motif=describe(key, labels)))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    if rnd < rounds and res.get(3):
        kept += [key for key, *_ in res[3]]
        occ = fm.occurrences(G, kept, 3, edge_label="sign")
        frozen = {(a, b) for U in occ for a in U for b in U if G.has_edge(a, b)}
        print(f"  kept {len(kept)} motifs, {len(frozen)} frozen edges", flush=True)
out = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_colwidth", 150)
for (rnd, k), d in out.groupby(["round", "k"]):
    print(f"\nround {rnd} k={k}: {len(d)} maxima")
    print(d.head(12).drop(columns=["round", "k"]).to_string(index=False))
