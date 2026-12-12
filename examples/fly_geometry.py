"""Where inputs land on T4 / T5 dendrites, in column units (right optic lobe, FlyWire v783).

Column centres: for T4 (medulla), centroid of each Mi1's synapses onto T4 cells; for T5 (lobula),
centroid of each Tm1's synapses onto T5 cells; columns and hexagonal (p, q) coordinates from
fly_columns.py. Each target cell's dendrite centre = mean position of all its input synapses in that
neuropil (geometry only). For each input connection, the vector from the target's centre to the
centroid of that connection's synapses is converted to lattice units (a along +p, b along +q) by least
squares on the local lattice vectors (centre of the target's nearest column to its +p and +q
neighbours). Visual axes (Zhao et al. 2022 convention, p and q taken as 90 degrees apart):
v (dorsal) = (a + b) / sqrt2, h (posterior) = (b - a) / sqrt2.
Writes DATA/ol_right_input_offsets.csv (one row per input connection) and prints per target subtype
and input type the synapse-weighted mean offset (h, v) with a bootstrap 95% interval over targets.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA = os.environ.get("FLYWIRE_DATA", "data_fly")
s = pd.read_parquet(f"{DATA}/ol_right_synapses.parquet")
cols = pd.read_csv(f"{DATA}/ol_right_columns.csv")
typ = dict(zip(cols.root_id, cols.cell_type))
colof = dict(zip(cols.root_id, cols.column))
pq = {int(c): (int(p), int(q)) for c, p, q in zip(cols.column, cols.p, cols.q) if c > 0}
s["pre_t"] = s.pre.map(typ); s["post_t"] = s.post.map(typ)
P = s[["x", "y", "z"]].to_numpy(float) / 1000.0  # um
s[["x", "y", "z"]] = P
rng = np.random.default_rng(0)
rows = []

for target, neuropil, ref in [("T4", "ME_R", "Mi1"), ("T5", "LO_R", "Tm1")]:
    sub = s[(s.neuropil == neuropil) & s.post_t.str.startswith(target)]
    # column centres from reference-type synapses onto the targets
    rc = sub[sub.pre_t == ref].groupby("pre")[["x", "y", "z"]].mean()
    rc["column"] = rc.index.map(colof)
    rc = rc[rc.column > 0].set_index("column")
    centre = {c: rc.loc[c, ["x", "y", "z"]].to_numpy() for c in rc.index}
    bypq = {pq[c]: c for c in centre}
    tree = cKDTree(np.stack([centre[c] for c in centre])); col_list = list(centre)
    # target dendrite centres
    tc = sub.groupby("post")[["x", "y", "z"]].mean()
    conn = sub.groupby(["pre", "post"]).agg(n=("x", "size"), x=("x", "mean"), y=("y", "mean"), z=("z", "mean")).reset_index()
    n_ok = 0
    for post, g in conn.groupby("post"):
        c0 = tc.loc[post].to_numpy()
        col = col_list[tree.query(c0)[1]]
        p, q = pq[col]
        if (p + 1, q) not in bypq or (p, q + 1) not in bypq:
            continue  # need both lattice neighbours (edge of the eye)
        ep = centre[bypq[(p + 1, q)]] - centre[col]; eq = centre[bypq[(p, q + 1)]] - centre[col]
        B = np.stack([ep, eq], 1)
        d = g[["x", "y", "z"]].to_numpy() - c0
        ab, *_ = np.linalg.lstsq(B, d.T, rcond=None)
        for (pre, n), (a, b) in zip(g[["pre", "n"]].itertuples(index=False), ab.T):
            rows.append(dict(target_type=typ[post], target=post, input_type=typ[pre], input=pre, synapses=n,
                             a=a, b=b, h=(b - a) / np.sqrt(2), v=(a + b) / np.sqrt(2)))
        n_ok += 1
    print(f"{target}: {len(centre)} column centres from {ref}, {n_ok} target cells with a full local lattice")

off = pd.DataFrame(rows)
off.to_csv(f"{DATA}/ol_right_input_offsets.csv", index=False)


def summary(g):
    """Synapse-weighted mean (h, v) per target cell, then mean over cells with bootstrap CI."""
    per = g.groupby("target").apply(lambda x: pd.Series({"h": np.average(x.h, weights=x.synapses),
                                                       "v": np.average(x.v, weights=x.synapses),
                                                       "syn": x.synapses.sum()}), include_groups=False)
    hv = per[["h", "v"]].to_numpy()
    boots = np.stack([hv[rng.integers(len(hv), size=len(hv))].mean(0) for _ in range(500)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.Series({"cells": len(per), "syn/cell": per.syn.median(), "h": hv[:, 0].mean(), "h_lo": lo[0], "h_hi": hi[0],
                      "v": hv[:, 1].mean(), "v_lo": lo[1], "v_hi": hi[1]})


inputs = {"T4": ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "T4a", "T4b", "T4c", "T4d"],
          "T5": ["Tm1", "Tm2", "Tm4", "Tm9", "T5a", "T5b", "T5c", "T5d"]}
pd.set_option("display.width", 200)
for target in ("T4", "T5"):
    t = off[off.target_type.str.startswith(target) & off.input_type.isin(inputs[target])]
    res = t.groupby(["target_type", "input_type"]).apply(summary, include_groups=False)
    res = res[res.cells >= 50]
    print(f"\n{target}: mean offset of input synapses from the dendrite centre, in columns "
          f"(h: + posterior, v: + dorsal; 95% CI over cells)")
    print(res.round(2).to_string())
