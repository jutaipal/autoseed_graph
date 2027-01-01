"""Post hoc checks only. Original thresholds and primary results stay frozen."""
from pathlib import Path
import sys

import numpy as np

from pilot import EPS, dump, rectangles, residual
from sources import matrices, top_edges
from writer import write_block


def initial(directory, seed):
    # Replay only the first four draws of connectome/run/train.py at da18eb42.
    rng = np.random.default_rng(seed)

    def draw(m, n):
        return (rng.normal(size=(m, n)) / np.sqrt(m)).astype("f")

    draw(8, 76)
    early, bridge, higher = draw(76, 76), draw(76, 82), draw(82, 82)
    with np.load(directory / f"worm{seed}.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(early, f["initial1"])
        np.testing.assert_array_equal(higher, f["initial2"])
    return bridge.astype(float)


def audit(w):
    ids, i, j = rectangles(w)
    blocks = w[i, j]
    signs = np.sign(blocks)
    balanced = np.prod(signs, axis=1) == 1
    # Restrict pooling to a single gain and signs. More restrictive than SVD.
    gain = np.mean(np.abs(blocks), axis=1)
    err = np.linalg.norm(blocks - gain[:, None]*signs, axis=1)/np.linalg.norm(blocks, axis=1)
    approx = (err <= EPS) & balanced
    pooled = residual(blocks) <= EPS
    assert np.all(~approx | pooled)
    k = int(np.argmin(np.where(balanced, err, np.inf)))
    demo, g = write_block(tuple((gain[k]*signs[k]).tolist()))
    assert demo["rank"] == 1
    # Check decoded template on the two independent input and output bases.
    eye = np.eye(2)
    probes = np.c_[eye.repeat(2, axis=0), np.tile(eye, (2, 1))]
    pred = g.eval_batch(probes)
    np.testing.assert_array_equal(pred, gain[k]*signs[k])
    return dict(n=len(ids), near=int(pooled.sum()), even_negative=int(balanced.sum()),
                single_gain=int(approx.sum()), best=dict(ids=ids[k], weights=blocks[k],
                template=demo, relative_error=err[k]), ids=ids, residual=residual(blocks),
                signs=signs, gain=gain, gain_error=err)


def run(directory, out):
    raw, summary = {}, {}
    for name, trained, _, _ in matrices(directory):
        if name == "worm":
            continue
        w = initial(directory, int(name))
        before = top_edges(w, np.count_nonzero(trained))
        raw[name] = {"initial": audit(before), "trained": audit(trained)}
        summary[name] = {k: {p: v[p] for p in ("n", "near", "even_negative", "single_gain")}
                         for k, v in raw[name].items()}
        print(name, summary[name])
    dump(out / "sensitivity.json.gz", raw, True)
    dump(out / "sensitivity.json", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
