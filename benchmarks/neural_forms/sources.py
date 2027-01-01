"""Locked inputs. No retraining and no distribution of original data."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

OPENWORM = ("openworm/VarshneyEtAl2011/"
            "3c684013b636d356b133a9bda09fbe27b79b7cbb/")
SAN = ("jutaipal/self-abstracting-networks/"
       "da18eb429d0d0584a29fe5ed7faace241a5eae88/connectome/run/models/")
SHA = {
    "ConnOrdered_040903.mat": "bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38",
    "NeuronTypeOrdered_040903.mat": "5baec9fa9ffad32eec0429c962f5d3e1ebb2da35ce612f91499da1dad5c03c17",
    "worm8101.npz": "33e596892854e306ba83d138a60759fa3e7fb78d5689b4702bf2b67cfd25746c",
    "worm8102.npz": "103ec9660cb2bdd0e7bc5f418a2c6ea4ac11495465c61c07e5904b57ea34dfbf",
    "worm8103.npz": "e12cbfff674f6db62cf8ff99d4070a0336686730493a0b46003ce5f58586f0ba",
    "worm8104.npz": "ed12eae67f45f24695ace1385a5cbe7cb2ba07b99211e2c85ea29c94f9be88d7",
    "worm8105.npz": "3750ac84ed306c71db2921944615126f879f08bdbe76af6f3af6c43ea7bc7d9f",
    "worm8106.npz": "25d58181cd8dccdf711851b359b4dd9eb91357aab3a49711120ba5fcf44c81b8",
}


def check(directory, fetch=False):
    if fetch:
        directory.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA.items():
        path = directory / name
        base = OPENWORM if name.endswith(".mat") else SAN
        if not path.exists() and fetch:
            with urlopen("https://raw.githubusercontent.com/" + base + name, timeout=60) as f:
                data = f.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"unexpected download for {name}")
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected data for {path}")


def top_edges(w, m):
    flat = np.abs(w).ravel()
    threshold = np.partition(flat, -m)[-m]
    mask = np.abs(w) >= threshold
    if mask.sum() != m or not threshold:
        raise ValueError("ambiguous top-m threshold")
    return np.where(mask, w, 0.)


def matrices(directory):
    check(directory)
    data = loadmat(directory / "ConnOrdered_040903.mat", simplify_cells=True)
    types = loadmat(directory / "NeuronTypeOrdered_040903.mat",
                    simplify_cells=True)["NeuronType_ordered"]
    names = data["Neuron_ordered"]
    lab = np.array([t[2:] for t in types])
    s, i = lab == "S", lab == "I"
    w = data["A_init_t_ordered"].toarray()[np.ix_(s, i)]
    assert w.shape == (76, 82) and np.array_equal(w, w.astype(int)) and w.min() == 0
    m = np.count_nonzero(w)
    yield "worm", w, names[s].tolist(), names[i].tolist()
    for seed in range(8101, 8107):
        with np.load(directory / f"worm{seed}.npz", allow_pickle=False) as f:
            bridge = f["bridge"]
            assert bridge.shape == w.shape and bridge.dtype == np.float32
            assert np.isfinite(bridge).all()
        yield str(seed), top_edges(bridge.astype(float), m), list(range(76)), list(range(82))


if __name__ == "__main__":
    import sys
    check(Path(sys.argv[1]), fetch=True)
