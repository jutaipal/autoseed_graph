"""Fly optic lobe (right, columnar types): grow motifs with excess score against
(a) spatial rewiring: target swaps only within (pre type, post type, sign, target spatial bin);
(b) label permutation: labels swapped between nearby neurons (same spatial bin), type table within tol.
Edge sign = presynaptic type's modal neurotransmitter (so it moves with the label in (b)).
Optional keep-features: edges of given motif occurrences are frozen in (a).
Usage: fly_nulls.py null(spatial|labels) bin_um n_null k_max z_min out.csv [max_rounds] [side] [support: sets|mni]
Keep-features rounds stop when no 3-node fragment passes z_min (or after max_rounds).
Data: DATA/ol_<side>_nodes.csv, DATA/ol_<side>_edges_syn5.csv (fly_build.py), FlyWire annotations.
"""
import os
import sys, time
import numpy as np, pandas as pd, networkx as nx
from autoseed_graph.graph_motifs import randomized, permuted_labels, fragment_arrays
from autoseed_graph import fastmotifs as fm

null, bin_um, n_null, k_max, z_min, out_csv = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 1
side = sys.argv[8] if len(sys.argv) > 8 else "right"
support = sys.argv[9] if len(sys.argv) > 9 else "sets"
DATA = os.environ.get("FLYWIRE_DATA", "data_fly")  # folder with the FlyWire files (see README)
nodes = pd.read_csv(f"{DATA}/ol_{side}_nodes.csv")
ann = pd.read_csv(f"{DATA}/ann/supplemental_files/Supplemental_file1_neuron_annotations.tsv", sep="\t",
                  usecols=["root_id", "pos_x", "pos_y", "pos_z"])
nodes = nodes.merge(ann, on="root_id")
pos = dict(zip(nodes.root_id, np.c_[nodes.pos_x * 0.004, nodes.pos_y * 0.004, nodes.pos_z * 0.04]))  # um
e = pd.read_csv(f"{DATA}/ol_{side}_edges_syn5.csv")
sign_nt = {"acetylcholine": 1, "gaba": -1, "glutamate": -1}
modal = nodes.groupby("cell_type").top_nt.agg(lambda s: s.mode().iat[0])
type_sign = {t: sign_nt.get(nt, 2) for t, nt in modal.items()}
G = nx.DiGraph()
for r in nodes.itertuples():
    G.add_node(r.root_id, label=r.cell_type)
G.add_edges_from((a, b, {"sign": type_sign[G.nodes[a]["label"]]}) for a, b in zip(e.pre_pt_root_id, e.post_pt_root_id))
sbin = lambda u: tuple((pos[u] // bin_um).astype(int))
per_bin = nodes.assign(b=[sbin(u) for u in nodes.root_id]).groupby(["cell_type", "b"]).size()
print(f"bin {bin_um} um: median {per_bin.median():.0f} same-type neurons per occupied bin", flush=True)

S = {1: "+", -1: "-", 2: "~"}
def describe(key, labels):
    lab, A = fragment_arrays(key); L = "ABCDEFGHIJ"
    return " ".join(f"{L[i]}={labels[l]}" for i, l in enumerate(lab)) + " | " + \
        " ".join(f"{L[i]}{S[int(A[i, j])]}>{L[j]}" for i, j in zip(*np.nonzero(A)))

def make_nulls(frozen):
    if null == "spatial":
        grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"], d["sign"], sbin(v))
        return [randomized(G, seed=s, group=grp, frozen=frozen) for s in range(n_null)]
    hs = [permuted_labels(G, seed=s, tol=0.1, stratum=sbin, edge_attr=("sign", type_sign.get)) for s in range(n_null)]
    print(f"  label nulls: {np.mean([h.graph['label_swaps_accepted'] for h in hs]):.0f} swaps, "
          f"table error {np.mean([h.graph['table_error'] for h in hs]):.3f}", flush=True)
    return hs

rows, kept, frozen = [], [], set()
for rnd in range(1, rounds + 1):
    t = time.time(); nulls = make_nulls(frozen)
    print(f"round {rnd}: {n_null} {null} nulls in {time.time() - t:.0f}s", flush=True)
    res, labels = fm.grow(G, nulls, 3, k_max, edge_label="sign", min_count=20, score="excess", z_min=z_min, support=support)
    print(f"  round {rnd}: {len(res.get(3, []))} new 3-node maxima", flush=True)
    if not res.get(3):
        print(f"converged: no 3-node fragment passes z >= {z_min}", flush=True)
        break
    for k, lst in res.items():
        for key, s, o, x in lst:
            rows.append(dict(round=rnd, k=k, excess=round(s, 1), observed=o, expected=round(x, 1),
                             z=round((o - x) / np.sqrt(x + 1), 1), motif=describe(key, labels)))
    out_partial = pd.DataFrame(rows); out_partial.to_csv(out_csv, index=False)
    if rnd < rounds:  # keep-features: freeze edges of all occurrences of this round's k=3 maxima
        new = [key for key, *_ in res[3]]
        kept += new
        occ = fm.occurrences(G, kept, 3, edge_label="sign")
        frozen = {(a, b) for U in occ for a in U for b in U if G.has_edge(a, b)}
        print(f"  kept {len(kept)} motifs, {len(occ)} occurrences, {len(frozen)} frozen edges", flush=True)
out = pd.DataFrame(rows); out.to_csv(out_csv, index=False)
if out.empty:
    sys.exit(0)
pd.set_option("display.width", 250, "display.max_colwidth", 150)
for (rnd, k), d in out.groupby(["round", "k"]):
    print(f"\nround {rnd} k={k}: {len(d)} maxima")
    print(d.head(10).drop(columns=["round", "k"]).to_string(index=False))
t4 = out[out.motif.str.contains("=T4")]
print(f"\nmaxima containing T4: {len(t4)}")
print(t4.head(10).to_string(index=False))
