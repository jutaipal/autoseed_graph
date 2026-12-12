"""Column assignment for the right optic lobe columnar network, derived from connectivity.

Reference: the 796 Mi1 cells define the columns and their hexagonal (p, q) coordinates
(OpticLobe.jl, data/columns_Mi1.csv and data/RightEyeGrid.csv; Seung lab). Every other
columnar cell gets the column with which it shares the most synapses (both directions, all
synapse counts), with at most one cell per type per column (optimal one-to-one matching per
type, scipy linear_sum_assignment). Types are placed in order of their synapses with cells
already placed; then all types except Mi1 are re-assigned against all others until stable.
Usage: fly_columns.py <OpticLobe.jl data folder>   (FLYWIRE_DATA as in fly_build.py)
Writes DATA/ol_right_columns.csv: root_id, cell_type, column, p, q, score, second
(synapses with the assigned column and with the best other column).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix

DATA = os.environ.get("FLYWIRE_DATA", "data_fly")
olj = sys.argv[1]
nodes = pd.read_csv(f"{DATA}/ol_right_nodes.csv")[["root_id", "cell_type"]]
mi1 = pd.read_csv(f"{olj}/columns_Mi1.csv").iloc[:, 0].to_numpy()          # column i+1 -> Mi1 id
grid = pd.read_csv(f"{olj}/RightEyeGrid.csv")                               # rows p (reversed), cols q
pq = {}
for _, row in grid.iterrows():
    p = int(row.iloc[0])
    for q in grid.columns[1:]:
        v = row[q]
        if pd.notna(v) and str(v).strip() != "":
            pq[int(float(v))] = (p, int(q))
assert len(pq) == len(mi1) == 796, (len(pq), len(mi1))
ids = nodes.root_id.to_numpy()
idx = {u: i for i, u in enumerate(ids)}
missing = [u for u in mi1 if u not in idx]
print(f"Mi1 column cells in network: {len(mi1) - len(missing)} of {len(mi1)}")

c = pd.read_feather(f"{DATA}/proofread_connections_783.feather",
                    columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
c = c[c.pre_pt_root_id.isin(idx) & c.post_pt_root_id.isin(idx) & (c.pre_pt_root_id != c.post_pt_root_id)]
a = c.pre_pt_root_id.map(idx).to_numpy(); b = c.post_pt_root_id.map(idx).to_numpy()
n = len(ids)
W = coo_matrix((c.syn_count.to_numpy(float), (a, b)), shape=(n, n)).tocsr()
S = (W + W.T).tocsr()                                    # synapses in either direction
print(f"{len(c)} connection rows, {int(W.sum())} synapses among {n} cells")

ncol = 796
col = np.full(n, -1)                                     # column index 0..795
for i, u in enumerate(mi1):
    if u in idx:
        col[idx[u]] = i
types = nodes.cell_type.to_numpy()


def assign(t):
    """One-to-one assignment of cells of type t to columns by synapses with placed cells."""
    cells = np.flatnonzero(types == t)
    placed = np.flatnonzero((col >= 0) & (types != t))
    M = S[cells][:, placed].tocoo()
    score = np.zeros((len(cells), ncol))
    np.add.at(score, (M.row, col[placed][M.col]), M.data)
    r, k = linear_sum_assignment(score, maximize=True)
    new = np.full(len(cells), -1)
    ok = score[r, k] > 0
    new[r[ok]] = k[ok]
    sc = np.zeros(len(cells)); sc[r] = score[r, k]
    second = np.sort(score, axis=1)[:, -2] if score.shape[1] > 1 else np.zeros(len(cells))
    global last_second
    last_second = (cells, second)
    return cells, new, sc


score_of = np.zeros(n)
todo = [t for t in pd.unique(types) if t != "Mi1"]
while todo:  # greedy order: type most connected to placed cells first
    placed = col >= 0
    mass = {t: S[np.flatnonzero(types == t)][:, np.flatnonzero(placed)].sum() for t in todo}
    t = max(mass, key=mass.get)
    cells, new, sc = assign(t)
    col[cells] = new; score_of[cells] = sc
    todo.remove(t)
for it in range(5):  # refinement against all other types
    changed = 0
    for t in pd.unique(types):
        if t == "Mi1":
            continue
        cells, new, sc = assign(t)
        changed += int((col[cells] != new).sum())
        col[cells] = new; score_of[cells] = sc
    print(f"refinement pass {it + 1}: {changed} cells changed column")
    if changed == 0:
        break

out = nodes.copy()
out["column"] = np.where(col >= 0, col + 1, -1)
out["p"] = [pq[c_ + 1][0] if c_ >= 0 else np.nan for c_ in col]
out["q"] = [pq[c_ + 1][1] if c_ >= 0 else np.nan for c_ in col]
out["score"] = score_of
second_of = np.zeros(n)
for t in pd.unique(types):  # second-best column score per cell (Mi1: not applicable)
    if t == "Mi1":
        continue
    assign(t); cells, second = last_second; second_of[cells] = second
out["second"] = second_of
out.to_csv(f"{DATA}/ol_right_columns.csv", index=False)

# quality: synapses within the same column, and per type
both = (col[a] >= 0) & (col[b] >= 0)
same = both & (col[a] == col[b])
syn = c.syn_count.to_numpy()
print(f"assigned {int((col >= 0).sum())} of {n} cells; "
      f"synapses between assigned cells within one column: {syn[same].sum() / syn[both].sum():.1%}")
per = out.groupby("cell_type").agg(cells=("column", "size"), assigned=("column", lambda s: int((s > 0).sum())))
print(per.T.to_string())
