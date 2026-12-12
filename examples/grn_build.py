"""Human TF -> target gene network from CollecTRI (Mueller-Dott et al. 2023), labelled by TF structural
class (JASPAR 2026 CORE vertebrates via pyjaspar, TFClass classes).

Node label: TF class (12 most common classes by name, others 'TF other class'), 'TF no class' for
CollecTRI TFs without a JASPAR class (complexes AP1 -> bZIP, NFKB -> Rel homology), 'gene' for targets
that are not CollecTRI TFs. Edge label: +1 activation with evidence, -1 repression, 2 activation by
default (no evidence for the sign; CollecTRI sign_decision == 'default activation').
Usage: grn_build.py <collectri tsv> <out prefix>   -> <prefix>_nodes.csv, <prefix>_edges.csv
"""
import sys

import pandas as pd
from pyjaspar import jaspardb

tsv, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(tsv, sep="\t")
ms = jaspardb().fetch_motifs(collection="CORE", tax_group=["vertebrates"], all_versions=False)
cls = {}
for m in ms:
    if "::" not in m.name and m.tf_class:
        cls.setdefault(m.name.upper(), m.tf_class[0])
SHORT = {"C2H2 zinc finger factors": "C2H2-ZF", "Homeo domain factors": "Homeo",
         "Basic helix-loop-helix factors (bHLH)": "bHLH", "Nuclear receptors with C4 zinc fingers": "NR",
         "Basic leucine zipper factors (bZIP)": "bZIP", "Fork head/winged helix factors": "Forkhead/WH",
         "Tryptophan cluster factors": "Trp-cluster(ETS/IRF/MYB)", "High-mobility group (HMG) domain factors": "HMG",
         "Rel homology region (RHR) factors": "Rel", "T-Box factors": "T-box", "Paired box factors": "Paired",
         "SMAD/NF-1 DNA-binding domain factors": "SMAD/NF-1"}
cls.update({"AP1": "Basic leucine zipper factors (bZIP)", "NFKB": "Rel homology region (RHR) factors"})
tfs = set(d.source)
genes = sorted(set(d.source) | set(d.target))
lab = {g: (SHORT.get(cls[g], "TF other class") if g in cls else "TF no class") if g in tfs else "gene" for g in genes}
pd.DataFrame({"gene": genes, "label": [lab[g] for g in genes]}).to_csv(f"{out}_nodes.csv", index=False)
sign = [2 if s == "default activation" else int(w) for w, s in zip(d.weight, d.sign_decision)]
e = pd.DataFrame({"source": d.source, "target": d.target, "sign": sign})
e = e[e.source != e.target].drop_duplicates(["source", "target"])
e.to_csv(f"{out}_edges.csv", index=False)
print(f"{len(genes)} nodes ({len(tfs)} TFs), {len(e)} edges; signs {e.sign.value_counts().to_dict()}; "
      f"self-regulation removed: {int((d.source == d.target).sum())}")
print(pd.Series(lab).value_counts().to_string())
