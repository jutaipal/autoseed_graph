"""Mine local-maximum motifs in any labelled graph given as two CSV files.

Nodes CSV: one row per node, columns id and label (names set with --node-id, --node-label).
Edges CSV: columns source, target and optionally an edge-label column (--edge-label), e.g. sign,
interaction type, orientation or spacing class. Edge labels may be any values; they are coded 1..127.
--undirected: every edge is undirected (stored in both directions; e.g. TF-TF cooperative binding).

Null graphs keep every node's degree per edge label (directed: in and out degree separately, swaps
within edge-label groups; undirected: double edge swaps within edge-label groups). --null reciprocal
(directed, no edge labels) also keeps each node's number of mutual partners.
--rounds > 1: keep-features rounds; edges of all occurrences of the 3-node motifs found so far are
frozen in the nulls, so each round finds motifs given the previous ones.

Example (E. coli, see README):
  python mine_graph.py --nodes ecoli_nodes.csv --node-id gene --edges ecoli_edges.csv --edge-label sign \
      --k-max 4 --n-null 20 --support mni --score ratio --min-count 10 --z-min 3 --rounds 4 --out ecoli.csv
"""
import argparse
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

import autoseed_graph as ag

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--nodes", required=True); p.add_argument("--node-id", default="id"); p.add_argument("--node-label", default="label")
p.add_argument("--edges", required=True); p.add_argument("--source", default="source"); p.add_argument("--target", default="target")
p.add_argument("--edge-label", default=None, help="edge-label column (default: none, all edges equal)")
p.add_argument("--undirected", action="store_true", help="edges are undirected")
p.add_argument("--k0", type=int, default=3); p.add_argument("--k-max", type=int, default=4)
p.add_argument("--max-step", type=int, choices=[1, 2], default=1,
               help="maximum node-extension step in grow (2 also tests 2-node extensions to bridge unenriched intermediates)")
p.add_argument("--n-null", type=int, default=20); p.add_argument("--null", choices=["plain", "reciprocal"], default="plain")
p.add_argument("--score", choices=["ratio", "excess"], default="ratio")
p.add_argument("--support", choices=["mni", "sets"], default="mni")
p.add_argument("--min-count", type=int, default=10); p.add_argument("--z-min", type=float, default=3.0)
p.add_argument("--rounds", type=int, default=1); p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=0); p.add_argument("--out", default="motifs.csv")
p.add_argument("--families", choices=["none", "maxima", "all3"], default="none",
               help="repeated-unit families: for the motifs found (maxima) or for every 3-node motif with "
                    "support >= min-count (all3), count how many nodes fill each twin role per core, by family "
                    "size n, against fresh nulls (no frozen edges); written to <out>.families.csv")
p.add_argument("--family-n-max", type=int, default=50)
p.add_argument("--collapse-twins", action="store_true",
               help="merge structural twins first (same label, identical labelled neighbours, e.g. genes of one "
                    "operon); motifs and families are then counted on the collapsed graph")
p.add_argument("--group-labels", action="store_true",
               help="nulls also keep type-to-type wiring: swaps only within (source label, target label, edge label)")
p.add_argument("--shoulders", action="store_true",
               help="use calibrated exact-excess local maxima + multiplicative parallel-slope shoulder "
                    "detection (detects rare neighbours of abundant motifs without freezing them; "
                    "recommend --n-null >= 99)")
p.add_argument("--alpha", type=float, default=0.05,
               help="FWER significance level for --shoulders (default: 0.05)")
p.add_argument("--neighbourhood", choices=["autoseed", "edit"], default="autoseed",
               help="local-maximum neighbourhood for --shoulders (default: autoseed)")
a = p.parse_args()

fm = ag.fastmotifs or ag.graph_motifs
if ag.fastmotifs is None:
    print("note: C core not available, using the slower pure-Python version", file=sys.stderr)
    if a.rounds > 1:
        sys.exit("--rounds > 1 needs the C core (autoseed_graph.fastmotifs)")
nodes = pd.read_csv(a.nodes, dtype={a.node_id: str}); edges = pd.read_csv(a.edges, dtype={a.source: str, a.target: str})
label = dict(zip(nodes[a.node_id], nodes[a.node_label].astype(str)))
missing = (set(edges[a.source]) | set(edges[a.target])) - set(label)
if missing:
    print(f"note: {len(missing)} nodes in the edges file have no label; labelled 'unlabelled'", file=sys.stderr)
if a.edge_label:
    names = sorted(edges[a.edge_label].astype(str).unique())
    if len(names) > 127:
        sys.exit(f"at most 127 distinct edge labels, found {len(names)}")
    code = {v: i + 1 for i, v in enumerate(names)}
    elab = edges[a.edge_label].astype(str).map(code).to_numpy()
else:
    names, code, elab = ["edge"], {"edge": 1}, np.ones(len(edges), int)
name_of = {c: v for v, c in code.items()}

G = nx.DiGraph()
for u in list(nodes[a.node_id]) + sorted(missing):  # input order: reproducible nulls
    G.add_node(u, label=label.get(u, "unlabelled"))
loops = conflicts = 0
for s_, t_, e_ in zip(edges[a.source], edges[a.target], elab):
    if s_ == t_:
        loops += 1; continue
    pairs = [(s_, t_), (t_, s_)] if a.undirected else [(s_, t_)]
    for u, v in pairs:
        if G.has_edge(u, v) and G.edges[u, v]["e"] != int(e_):
            conflicts += 1
        G.add_edge(u, v, e=int(e_))
print(f"{G.number_of_nodes()} nodes, {G.number_of_edges() // (2 if a.undirected else 1)} "
      f"{'undirected' if a.undirected else 'directed'} edges, {len(set(label.values()))} node labels, "
      f"{len(names)} edge labels; self-loops dropped: {loops}; repeated edges with different labels "
      f"(last kept): {conflicts}")
if a.collapse_twins:
    n0 = G.number_of_nodes()
    G, members = ag.collapse_twins(G, edge_label="e")
    big = sorted(members.values(), key=len, reverse=True)[:3]
    print(f"collapsed twins: {n0} -> {G.number_of_nodes()} nodes; largest groups: "
          + "; ".join(f"{len(m)} ({', '.join(map(str, m[:4]))}{', ...' if len(m) > 4 else ''})" for m in big))
if a.group_labels and (a.undirected or a.null == "reciprocal"):
    sys.exit("--group-labels is available for directed graphs with --null plain")
if a.null == "reciprocal" and (a.undirected or len(names) > 1):
    sys.exit("--null reciprocal is for directed graphs without edge labels")

L = "ABCDEFGHIJ"
def describe(key, labels):
    lab, A = ag.fragment_arrays(key)
    parts = []
    for i, j in zip(*np.nonzero(A)):
        if a.undirected:
            if i < j:
                parts.append(f"{L[i]}-[{name_of[int(A[i, j])]}]-{L[j]}" if len(names) > 1 else f"{L[i]}-{L[j]}")
        else:
            parts.append(f"{L[i]}-[{name_of[int(A[i, j])]}]->{L[j]}" if len(names) > 1 else f"{L[i]}->{L[j]}")
    return " ".join(f"{L[i]}={labels[l]}" for i, l in enumerate(lab)) + " | " + " ".join(parts)

grp = (lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"], d["e"])) if a.group_labels else \
      (lambda u, v, d: d["e"])
rows, kept, frozen, found = [], [], set(), []
for rnd in range(1, a.rounds + 1):
    t = time.time()
    nl = ag.fastmotifs or ag.graph_motifs   # C null graphs when available (same rules, other random numbers)
    if a.undirected:
        nulls = [nl.randomized_undirected(G, seed=a.seed + s, group=grp, frozen=frozen) for s in range(a.n_null)]
    elif a.null == "reciprocal":
        if frozen:
            sys.exit("--rounds > 1 is not available with --null reciprocal")
        nulls = [nl.randomized_reciprocal(G, seed=a.seed + s) for s in range(a.n_null)]
    else:
        nulls = [nl.randomized(G, seed=a.seed + s, group=grp, frozen=frozen) for s in range(a.n_null)]
    t1 = time.time()
    kw = dict(edge_label="e", min_count=a.min_count, score=a.score, z_min=a.z_min,
              support=a.support, max_step=a.max_step)
    if fm is ag.fastmotifs:
        kw["threads"] = a.threads
    if a.shoulders:
        kw.update(shoulders=True, alpha=a.alpha, undirected=a.undirected,
                  neighbourhood=a.neighbourhood, return_details=True)
        res, labels, details = fm.grow(G, nulls, a.k0, a.k_max, **kw)
        print(f"round {rnd}: nulls {t1 - t:.0f}s, grow {time.time() - t1:.0f}s; "
              + ", ".join(
                  f"k={k}: {sum(1 for r in details[k]['selected'] if r['kind']=='peak')} peaks + "
                  f"{sum(1 for r in details[k]['selected'] if r['kind']=='shoulder')} shoulders"
                  for k in res),
              flush=True)
        for k, det in details.items():
            for r in det["selected"]:
                key, o, x = r["key"], r["observed"], r["expected"]
                found.append(key)
                rows.append(dict(
                    round=rnd, k=k, kind=r["kind"], score=round(r["residual"], 3),
                    observed=o, expected=round(x, 2), excess=round(r["excess"], 2),
                    predicted_skirt=round(r["predicted_skirt"], 2), residual=round(r["residual"], 2),
                    p=round(r["p"], 4), phi_trim=round(r["phi_trim"], 2), model_type=r["model_type"],
                    ratio=round((o + 1) / (x + 1), 2), z=round((o - x) / np.sqrt(x + 1), 1),
                    motif=describe(key, labels),
                ))
    else:
        res, labels = fm.grow(G, nulls, a.k0, a.k_max, **kw)
        print(f"round {rnd}: nulls {t1 - t:.0f}s, grow {time.time() - t1:.0f}s; "
              + ", ".join(f"k={k}: {len(v)} maxima" for k, v in res.items()), flush=True)
        for k, lst in res.items():
            for key, s_, o, x in lst:
                found.append(key)
                rows.append(dict(round=rnd, k=k, score=round(s_, 3), observed=o, expected=round(x, 2),
                                 ratio=round((o + 1) / (x + 1), 2), z=round((o - x) / np.sqrt(x + 1), 1),
                                 motif=describe(key, labels)))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    if rnd < a.rounds:
        new = [key for key, *_ in res.get(a.k0, [])]
        if not new:
            print("no new motifs; stopping"); break
        kept += new
        occ = ag.fastmotifs.occurrences(G, kept, a.k0, edge_label="e")
        frozen = {(u, v) for U in occ for u in U for v in U if G.has_edge(u, v)}
        print(f"  kept {len(kept)} motifs; {len(frozen)} edges frozen in the next nulls", flush=True)
out = pd.DataFrame(rows)
print(f"\nwrote {len(out)} motifs to {a.out}")

if a.families != "none":
    if ag.fastmotifs is None:
        sys.exit("--families needs the C core")
    if a.families == "all3":
        c3, labels3 = ag.fastmotifs.count_fragments(G, 3, edge_label="e", support=a.support, min_count=a.min_count)
        fkeys = list(c3)
    else:
        fkeys = list(dict.fromkeys(found))
    nl = ag.fastmotifs
    if a.undirected:
        fnulls = [nl.randomized_undirected(G, seed=a.seed + s, group=grp) for s in range(a.n_null)]
    elif a.null == "reciprocal":
        fnulls = [nl.randomized_reciprocal(G, seed=a.seed + s) for s in range(a.n_null)]
    else:
        fnulls = [nl.randomized(G, seed=a.seed + s, group=grp) for s in range(a.n_null)]
    t = time.time()
    fam = ag.fastmotifs.twin_families_many(G, fnulls, fkeys, edge_label="e", n_max=a.family_n_max, threads=a.threads)
    labels_all = sorted({G.nodes[u]["label"] for u in G.nodes}, key=str)
    frows = []
    for key, roles in fam.items():
        for r in roles:
            for n in range(len(r["role"]), a.family_n_max + 1):
                o, x = int(r["observed"][n - 1]), float(r["expected"][n - 1])
                if o < a.min_count:
                    break
                frows.append(dict(motif=describe(key, labels_all), core=" ".join(L[i] for i in r["core"]),
                                  repeated_role=L[r["role"][0]], n=n, observed=o, expected=round(x, 2),
                                  ratio=round((o + 1) / (x + 1), 2), z=round((o - x) / np.sqrt(x + 1), 1)))
    fo = pd.DataFrame(frows)
    fname = a.out.rsplit(".", 1)[0] + ".families.csv"
    fo.to_csv(fname, index=False)
    print(f"\nfamilies for {len(fkeys)} motifs in {time.time() - t:.0f}s: {len(fo)} rows (motif, role, size n) "
          f"with >= {a.min_count} cores, written to {fname}")
    if len(fo):
        best = fo[fo.z >= a.z_min].sort_values("ratio", ascending=False).drop_duplicates(["motif", "repeated_role"])
        pd.set_option("display.width", 250, "display.max_colwidth", 110)
        print("largest enrichment per family (z >= z-min): n = number of nodes in the repeated role")
        print(best.head(15).to_string(index=False))
if len(out):
    pd.set_option("display.width", 250, "display.max_colwidth", 140)
    print(out.head(20).to_string(index=False))
