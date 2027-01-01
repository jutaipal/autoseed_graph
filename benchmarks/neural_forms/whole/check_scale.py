"""Post hoc. Replay prefix of the same conditional draws and remove node scales."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from census import Census, CONTROLS, I, L, describe
from connectivity import load

lib = ct.CDLL(str(Path(__file__).resolve().with_name("scale.so")))
lib.check_scale.argtypes = [ct.c_int64,I,I,L]
lib.check_scale.restype = None


def scan(c,w):
    out = np.empty(3, np.int64)
    lib.check_scale(c.n,c.blocks,w,out)
    if not (out[1] <= out[2] <= out[0]):
        raise ArithmeticError("failed nesting")
    return out


def main(folder, out, name, draws=199):
    matrix, _, classes, _ = load(folder,name)
    c = Census(matrix)
    base = json.loads((out/f"{name}.json").read_text())
    actual = scan(c,c.w)
    np.testing.assert_array_equal(actual[:2], [base["near"],base["exact"]])
    result = dict(name=name,normalized=int(actual[2]),main_only=int(actual[0]-actual[2]),
                  draws=draws, controls={})
    for mode in CONTROLS:
        seed = base["controls"][mode]["seed"]
        random = c.randomized(mode,classes,seed)
        ref = np.array([scan(c,next(random)) for _ in range(draws)])
        orig = np.loadtxt(out/f"{name}_{mode}.tsv", skiprows=1, dtype=np.int64)
        np.testing.assert_array_equal(ref[:,:2],orig[:draws])
        np.savetxt(out/f"{name}_{mode}_scale.tsv",ref[:,2],fmt="%d",
                   header="normalized",comments="")
        result["controls"][mode] = dict(
            normalized=describe(actual[2],ref[:,2]),
            main_only=describe(actual[0]-actual[2],ref[:,0]-ref[:,2]))
    print(result,flush=True)
    (out/f"{name}_scale.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    for graph in ("worm","fly"):
        main(Path(sys.argv[1]),Path(sys.argv[2]),graph)
