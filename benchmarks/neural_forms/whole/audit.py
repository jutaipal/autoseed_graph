"""Compile a pooled component once, then bind it to every distinct weight table."""
import json
from pathlib import Path
import sys

import numpy as np
from san.hasa import compile_polynomial, decode_written, expand_polynomial
from census import NETWORKS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from writer import write_block


def factor():
    # Expand the four cross terms of the pivot contribution. The two
    # gain slots use the first row and the first column relative to w[1,1].
    polynomial = {(0,1,0,1,0,0):1, (1,0,0,1,1,0):1,
                  (0,1,1,0,0,1):1, (1,0,1,0,1,1):1}
    program = compile_polynomial(polynomial)
    decoded = decode_written(program.code,program.language)
    assert expand_polynomial(decoded) == polynomial
    assert program.ranks[(0,1,4)] == 1
    return decoded, dict(expression=decoded.to_math_expression(), code=program.code,
                         bits=program.chosen.bits, method=program.chosen.method)


def audit(path, name, graph):
    with np.load(path/f"{name}_patterns.npz") as f:
        weights, counts = f["weights"], f["count"]
        ids = f["node_ids"][f["example_rows"]]
    record = json.loads((path/f"{name}.json").read_text())
    assert counts.sum() == record["blocks"]
    a,b,c,d = weights.astype(np.int64).T
    det = a*d - b*c
    # d*(x1+b/d*x0)*(z1+c/d*z0) + (det/d)*x0*z0.
    # After clearing denominators, prove all coefficient identities.
    np.testing.assert_array_equal(np.stack([b*c+det,b*d,c*d,d*d],1),weights*d[:,None])
    exact = np.flatnonzero(det == 0)
    assert counts[exact].sum() == record["exact"]
    maxerr = 0.
    for k in range(0,len(weights),16384):
        sl = slice(k,k+16384)
        t = np.zeros((len(weights[sl]),6))
        t[:,4],t[:,5] = b[sl]/d[sl],c[sl]/d[sl]
        for i in range(4):
            t[:,:4]=0.
            t[:,i//2]=t[:,2+i%2]=1.
            pred = d[sl]*graph.eval_batch(t)
            if i == 0:
                pred += det[sl]/d[sl]
            maxerr = max(maxerr,float(np.abs(pred-weights[sl,i]).max()))
    assert maxerr < 1e-10
    # Bounded cross-check against the old unrestricted local compiler.
    rng = np.random.default_rng([75202, NETWORKS.index(name)])
    # Choose one strong exact example, ranked first by weakest contact.
    w = weights[exact]
    j = exact[np.lexsort((w.sum(1),w.min(1)))[-1]]
    index = np.unique(np.r_[j, rng.choice(exact,12,replace=False),
                           rng.choice(np.flatnonzero(det != 0),12,replace=False)])
    audited = []
    for i in index:
        r,g = write_block(tuple(map(int,weights[i])))
        assert r["rank"] == 1+int(det[i] != 0)
        audited.append(dict(index=int(i), nodes=ids[i].tolist(), **r))
    return dict(blocks=int(counts.sum()), n_patterns=len(weights), exact_patterns=len(exact),
                max_error=maxerr, example_index=int(j), sample=audited)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    graph, data = factor()
    for name in NETWORKS:
        result = data[name] = audit(path,name,graph)
        print(name,result["max_error"],result["exact_patterns"],
              next(v for v in result["sample"] if v["index"] == result["example_index"]))
    (path/"writer.json").write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
