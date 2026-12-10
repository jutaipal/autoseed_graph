"""Build the right optic lobe columnar network from FlyWire v783.

Nodes: neurons with super_class 'optic' on side `right` whose cell_type has >= MIN_PER_SIDE
cells on that side (columnar types). Edges: pre->post summed over neuropils, syn >= MIN_SYN.
Edge sign from presynaptic top_nt: acetylcholine +1; gaba, glutamate -1; other (modulatory) 2.
"""
import os
import sys
import pandas as pd

DATA = os.environ.get("FLYWIRE_DATA", "data_fly")  # folder with the FlyWire files (see README)
MIN_PER_SIDE, MIN_SYN, SIDE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
a = pd.read_csv(f"{DATA}/ann/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
                sep="\t", low_memory=False, usecols=["root_id", "super_class", "cell_type", "side", "top_nt"])
ol = a[(a.super_class == "optic") & (a.side == SIDE) & a.cell_type.notna()]
size = ol.cell_type.value_counts()
types = size[size >= MIN_PER_SIDE].index
nodes = ol[ol.cell_type.isin(types)].copy()
c = pd.read_feather(f"{DATA}/proofread_connections_783.feather", columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
ids = set(nodes.root_id)
c = c[c.pre_pt_root_id.isin(ids) & c.post_pt_root_id.isin(ids)]
e = c.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False).syn_count.sum()
e = e[(e.syn_count >= MIN_SYN) & (e.pre_pt_root_id != e.post_pt_root_id)]
nt = dict(zip(nodes.root_id, nodes.top_nt))
sign = {"acetylcholine": 1, "gaba": -1, "glutamate": -1}
e["sign"] = [sign.get(nt[p], 2) for p in e.pre_pt_root_id]
nodes.to_csv(f"{DATA}/ol_{SIDE}_nodes.csv", index=False)
e.to_csv(f"{DATA}/ol_{SIDE}_edges_syn{MIN_SYN}.csv", index=False)
deg = pd.concat([e.pre_pt_root_id, e.post_pt_root_id]).value_counts()
print(f"{len(types)} columnar types, {len(nodes)} neurons, {len(e)} edges (syn>={MIN_SYN}); "
      f"degree mean {deg.mean():.1f}, max {deg.max()}")
print("types:", " ".join(f"{t}({size[t]})" for t in types))
print("top_nt of types:", nodes.groupby("cell_type").top_nt.agg(lambda s: s.mode().iat[0]).to_dict())
