"""Use the same pinned sources and orientation as connectome-extension."""
from hashlib import sha256
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

BASE = "https://raw.githubusercontent.com/"
WORM = BASE+"openworm/VarshneyEtAl2011/3c684013b636d356b133a9bda09fbe27b79b7cbb/"
FLY = BASE+"brain-networks/larval-drosophila-connectome/15e065f5c29f08c96ccd64ea8fe0f51510629009/Supplementary-Data-S1.zip"
SOURCES = {
    "ConnOrdered_040903.mat": (WORM+"ConnOrdered_040903.mat", "bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38"),
    "NeuronTypeOrdered_040903.mat": (WORM+"NeuronTypeOrdered_040903.mat", "5baec9fa9ffad32eec0429c962f5d3e1ebb2da35ce612f91499da1dad5c03c17"),
    "S1.zip": (FLY, "8c1f43809ed5d527ba61b154e377cc21da26383a75eda8aab85ce05607a72a4c"),
}


def acquire(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (url, digest) in SOURCES.items():
        path = folder/name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=90) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {name}")
        if not path.exists():
            path.write_bytes(data)


def load(folder, name):
    acquire(folder)
    if name in ("worm", "gap"):
        source = loadmat(folder/"ConnOrdered_040903.mat", simplify_cells=True)
        a = source["A_init_t_ordered" if name == "worm" else "Ag_t_ordered"].toarray()
        ids = source["Neuron_ordered"]
        labels = loadmat(folder/"NeuronTypeOrdered_040903.mat", simplify_cells=True)
        types = [s[2:] for s in labels["NeuronType_ordered"]]
        assert len(ids) == 279
        if name == "gap":
            np.testing.assert_array_equal(a, a.T)
    elif name in ("fly", "all"):
        with ZipFile(folder/"S1.zip") as z:
            def read(stem, **kw):
                with z.open("Supplementary-Data-S1/"+stem+".csv") as f:
                    return pd.read_csv(f, **kw)
            prefix = "ad" if name == "fly" else "all-all"
            table = read(prefix+"_connectivity_matrix", index_col=0)
            table.columns = table.columns.astype(int)
            assert table.columns.is_unique and set(table.columns) == set(table.index)
            ids = table.index.to_numpy()
            assert len(ids) == 2952
            a = table.loc[:, ids].to_numpy()
            ins = read("inputs", index_col=0).loc[ids]
            assert np.corrcoef(a.sum(0), ins.dendrite_input if name == "fly"
                               else ins.dendrite_input+ins.axon_input)[0,1] > .93
            annotation = read("annotations").melt(["celltype"], ["left_id","right_id"])
            annotation = annotation[annotation.value != "no pair"]
            annotation.index = annotation.value.astype(int)
            assert annotation.index.is_unique
            types = annotation.celltype.reindex(ids).fillna("unknown").to_numpy()
            assert np.sum(types == "unknown") == 346
    else:
        raise ValueError(name)
    if not np.array_equal(a, a.astype(np.uint8)):
        raise ValueError("requires integral synapse counts in [0,255]")
    w = a.astype(np.uint8)
    dropped = int(np.count_nonzero(np.diag(w)))
    np.fill_diagonal(w, 0)
    assert w.shape == (len(ids), len(ids)) and len(set(ids)) == len(ids)
    return w, ids, np.asarray(types), dropped
