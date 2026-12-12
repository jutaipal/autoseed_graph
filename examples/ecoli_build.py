"""E. coli K-12 TF -> gene network from RegulonDB (NetworkRegulatorGene; TF regulators only).
One node per TF (named by RegulonDB); a target gene that codes a TF is mapped to that TF (single-gene TF
preferred, so crp -> CRP), two-gene TFs (IHF: ihfA, ihfB) are one node. Edge sign: + 1, - -1, dual 3,
unknown 2; if two genes of one TF give different signs from the same regulator, the edge is dual.
Self-regulation is reported and removed. Node label: 'TF' or 'gene'.
RegulonDB is free for academic/noncommercial use (see its license header).
Usage: ecoli_build.py <NetworkRegulatorGene.tsv> <out prefix> [min confidence: W|S|C]"""
import sys
import pandas as pd

tsv, out = sys.argv[1], sys.argv[2]
order = {"?": 0, "W": 1, "S": 2, "C": 3}
min_conf = order[sys.argv[3]] if len(sys.argv) > 3 else 0
n = pd.read_csv(tsv, sep="\t", comment="#")
n.columns = ["regId", "reg", "regGenes", "tgtId", "tgt", "function", "conf"]
n = n[n.regId.str.contains("TFC") & (n.conf.map(order) >= min_conf)]
genes_of = {r: str(g).split(";") for r, g in n.drop_duplicates("reg")[["reg", "regGenes"]].itertuples(index=False)}
tf_of = {}
for r, gs in sorted(genes_of.items(), key=lambda x: len(x[1])):  # single-gene TFs first
    for g in gs:
        tf_of.setdefault(g, r)
code = {"+": 1, "-": -1, "-+": 3, "?": 2}
e = pd.DataFrame({"source": n.reg, "target": [tf_of.get(t, t) for t in n.tgt], "sign": n.function.map(code)})
e = e.groupby(["source", "target"]).sign.agg(lambda s: s.iat[0] if s.nunique() == 1 else 3).reset_index()
auto = e[e.source == e.target]
e = e[e.source != e.target]
tfs = set(genes_of)
nodes = sorted(set(e.source) | set(e.target))
pd.DataFrame({"gene": nodes, "label": ["TF" if x in tfs else "gene" for x in nodes]}).to_csv(f"{out}_nodes.csv", index=False)
e.to_csv(f"{out}_edges.csv", index=False)
print(f"{len(nodes)} nodes ({len(tfs & set(nodes))} TFs), {len(e)} edges; signs {e.sign.value_counts().to_dict()}; "
      f"TF->TF edges {int(e.target.isin(tfs).sum())}; autoregulation removed: {len(auto)} "
      f"({auto.sign.value_counts().to_dict()})")
