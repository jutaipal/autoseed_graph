"""Exact complete census with within-neuron conditional randomisation."""
import argparse
import ctypes as ct
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from connectivity import load

I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
U = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
L = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
lib = ct.CDLL(str(Path(__file__).resolve().with_name("blocks.so")))
lib.enumerate.argtypes = [ct.c_int, I, I, I, ct.c_int64]
lib.enumerate.restype = ct.c_int64
lib.shuffle.argtypes = [ct.c_int, I, I, I]
lib.scan.argtypes = [ct.c_int64, I, I, L]
lib.patterns.argtypes = [ct.c_int64, I, I, U]
lib.scan.restype = lib.shuffle.restype = lib.patterns.restype = None
NETWORKS = ("worm", "gap", "fly", "all")
CONTROLS = ("sender", "receiver", "sender_class", "receiver_class")


class Census:
    def __init__(self, mat):
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or np.diag(mat).any():
            raise ValueError("expected square loop-free matrix")
        if not np.array_equal(mat, mat.astype(np.uint8)):
            raise ValueError("invalid counts")
        csr = sparse.csr_matrix(mat)
        csr.sort_indices()
        self.s, self.t = csr.nonzero()
        self.w = csr.data.astype(np.int32)
        mask = csr.astype(np.int32)
        mask.data[:] = 1
        count = sparse.triu(mask@mask.T, 1).data.astype(np.int64)
        n = int((count*(count-1)//2).sum())
        self.blocks = np.empty((n,4), np.int32)
        if lib.enumerate(len(mat), csr.indptr, csr.indices, self.blocks, n) != n:
            raise ArithmeticError("C enumeration disagrees with sparse product")
        self.n = n

    def count(self, w=None):
        if w is None:
            w = self.w
        if w.shape != self.w.shape:
            raise ValueError("wrong edge vector")
        pair = np.empty(2, np.int64)
        lib.scan(self.n, self.blocks, w, pair)
        return pair

    def randomized(self, mode, labels, seed):
        k = CONTROLS.index(mode)
        index, partner = (self.s, self.t) if k%2 == 0 else (self.t, self.s)
        _, types = np.unique(labels, return_inverse=True)
        group = index if k < 2 else index*(1+types.max()) + types[partner]
        order = np.argsort(group, kind="stable").astype(np.int32)
        sorted_group = group[order]
        starts = np.r_[True, np.diff(sorted_group) != 0]
        stops = np.arange(1,len(order)+1, dtype=np.int32)
        low = np.maximum.accumulate(np.where(starts, stops-1, 0))
        rng = np.random.default_rng(seed)
        while True:
            picks = rng.integers(low, stops, dtype=np.int32)
            w = self.w.copy()
            lib.shuffle(len(w), order, picks, w)
            yield w

    def histogram(self):
        codes = np.empty(self.n, np.uint32)
        lib.patterns(self.n, self.blocks, self.w, codes)
        keys, first, counts = np.unique(codes, return_index=True, return_counts=True)
        weights = ((keys[:, None] >> np.array([24,16,8,0],np.uint32)) & 255).astype(np.uint8)
        np.testing.assert_array_equal(weights, self.w[self.blocks[first]])
        a,b,c,d = self.blocks[first].T
        nodes = np.stack((self.s[a], self.s[c], self.t[a], self.t[b]), axis=1)
        return weights, counts, nodes


def evaluate(weights, counts):
    m = weights.astype(float).reshape(-1,2,2)
    s = np.linalg.svd(m, compute_uv=False)
    e = s[:,1]/np.linalg.norm(s,axis=1)
    a,b,c,d = weights.astype(np.int64).T
    exact = a*d == b*c
    np.testing.assert_array_equal(e < 1e-14, exact)
    at_cut = (10000*(a*d-b*c)**2 == 99*(a*a+b*b+c*c+d*d)**2)
    if np.any(at_cut):
        raise ValueError("check boundary case separately")
    return [int(counts[e <= .1].sum()), int(counts[exact].sum())]


def describe(y, ref):
    upper = float((1+(ref>=y).sum())/(1+len(ref)))
    lower = float((1+(ref<=y).sum())/(1+len(ref)))
    return dict(mean=float(ref.mean()), q025_q975=np.quantile(ref,[.025,.975]).tolist(),
                fold=float(y/ref.mean()) if ref.mean() else None, upper=upper, lower=lower,
                upper_bonf4=min(1.,4*upper))


def run(folder, out, name, draws, modes):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    w,ids,types,loops = load(folder,name)
    c = Census(w)
    obs = c.count()
    weights, counts, nodes = c.histogram()
    np.testing.assert_array_equal(evaluate(weights,counts),obs)
    np.savez_compressed(out/f"{name}_patterns.npz", weights=weights, count=counts,
                        example_rows=nodes, node_ids=ids.astype(str))
    result = dict(name=name, nodes=len(ids), active_senders=int(np.any(w,1).sum()),
                  active_receivers=int(np.any(w,0).sum()), loops_removed=loops,
                  edges=len(c.w), total_weight=int(w.sum()), blocks=c.n,
                  distinct_patterns=len(weights), near=int(obs[0]), exact=int(obs[1]),
                  controls={})
    print(result,flush=True)
    timing = dict(census_s=time.perf_counter()-start)
    def save():
        (out/f"{name}.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        timing.update(total_s=time.perf_counter()-start,
                      linux_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (out/f"{name}_time.json").write_text(json.dumps(timing,indent=2,sort_keys=True)+"\n")
    save()
    for mode in (() if name == "gap" else modes):
        stamp=time.perf_counter()
        seed = [75201,NETWORKS.index(name),CONTROLS.index(mode)]
        generator = c.randomized(mode,types,seed)
        raw = np.empty((draws,2),np.int64)
        for j in range(draws):
            raw[j] = c.count(next(generator))
        np.savetxt(out/f"{name}_{mode}.tsv",raw,fmt="%d",delimiter="\t",header="near\texact",comments="")
        item = dict(seed=seed,draws=draws,near=describe(obs[0],raw[:,0]),
                    exact=describe(obs[1],raw[:,1]))
        timing[mode+"_s"] = time.perf_counter()-stamp
        result["controls"][mode] = item
        save()
        print(name,mode,round(timing[mode+"_s"],3),item,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("name", choices=NETWORKS)
    p.add_argument("--draws", type=int, default=999)
    p.add_argument("--modes", nargs="+", choices=CONTROLS, default=CONTROLS)
    args=p.parse_args()
    run(args.folder, args.out, args.name, args.draws, args.modes)
