"""Extract synapses among the right optic lobe columnar cells from flywire_synapses_783.feather
(9.5 GB, streamed batch by batch). Keeps cleft_score >= 50. Writes DATA/ol_right_synapses.parquet:
pre, post, neuropil, x, y, z (postsynaptic position, nm)."""
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

DATA = os.environ.get("FLYWIRE_DATA", "data_fly")
ids = np.sort(pd.read_csv(f"{DATA}/ol_right_nodes.csv").root_id.to_numpy())
r = ipc.open_file(pa.memory_map(f"{DATA}/flywire_synapses_783.feather", "r"))
cols = ["pre_pt_root_id", "post_pt_root_id", "cleft_score", "neuropil",
        "post_pt_position_x", "post_pt_position_y", "post_pt_position_z"]
parts, t = [], time.time()
for i in range(r.num_record_batches):
    b = r.get_batch(i).select(cols)
    pre = b.column(0).to_numpy(); post = b.column(1).to_numpy()
    keep = np.isin(post, ids, assume_unique=False) & np.isin(pre, ids) & (b.column(2).to_numpy() >= 50)
    if keep.any():
        parts.append(b.filter(pa.array(keep)).to_pandas())
    if i % 200 == 0:
        print(f"batch {i}/{r.num_record_batches}, kept {sum(len(p) for p in parts)}, {time.time() - t:.0f}s", flush=True)
s = pd.concat(parts, ignore_index=True)
s.columns = ["pre", "post", "cleft_score", "neuropil", "x", "y", "z"]
s.drop(columns="cleft_score").to_parquet(f"{DATA}/ol_right_synapses.parquet", index=False)
print(f"{len(s)} synapses; by neuropil: {s.neuropil.value_counts().head(6).to_dict()}")
