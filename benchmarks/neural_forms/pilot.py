"""Frozen, small local-operator screen. See PROTOCOL.md and README.md."""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import resource
import time

import numpy as np

from sources import matrices
from writer import recover, write_block

DRAWS = 999
EPS = 0.10


def metrics(pred, truth):
    e = np.abs(pred - truth)
    return dict(mae=e.mean(), rmse=np.sqrt(np.mean(e**2)), q99=np.quantile(e, .99),
                maximum=e.max(), frac_gt_01=np.mean(e > .1))


def toy():
    def relu_pair(x):
        return np.maximum(x @ [[2, -3], [2, -3]], 0.) @ [.5, 1/3]

    x = np.random.default_rng(74201).uniform(-1, 1, (96, 2))
    y = relu_pair(x)
    result = recover(x, y)
    linear = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    record = dict(x=x, y=y, linear=linear, expression=result.math_expression,
                  tier=result.graph.stage_tier, fit_max=result.hop1_max_err,
                  hop2=result.hop2_idempotent_err, shuffled=[], tests={})
    null = np.random.default_rng(74202)
    for _ in range(99):
        order = null.permutation(len(y))
        fit = recover(x, y[order])
        record["shuffled"].append([order, fit.math_expression, fit.graph.stage_tier,
                                   fit.hop1_max_err])
    record["null_fits"] = sum(a[-1] <= 1e-8 for a in record["shuffled"])
    for key, seed in [("iid", 74203), ("outside", 74204)]:
        rng = np.random.default_rng(seed)
        u = rng.uniform(-1, 1, (512, 2))
        if key == "outside":
            u = np.where(u < 0, -1, 1) * (1 + 3*np.abs(u))
        assert not np.any((u[:, None, :] == x).all(axis=2))
        truth = relu_pair(u)
        pred = result.graph.eval_batch(u)
        base = np.c_[u, np.ones(len(u))] @ linear
        record["tests"][key] = dict(seed=seed, data=np.c_[u, truth, pred, base],
                                    graph=metrics(pred, truth), affine=metrics(base, truth))
    return record


def rectangles(matrix):
    """A rectangle is uniquely specified by a pair of rows and columns."""
    mask = matrix != 0
    shared = np.triu(mask.astype(int) @ mask.T, 1)
    ids = np.asarray([(i, j, k, l) for i, j in zip(*np.where(shared >= 2))
                      for k, l in combinations(np.flatnonzero(mask[i] & mask[j]), 2)],
                     dtype=int).reshape(-1, 4)
    assert len(ids) == (shared*(shared-1)//2).sum()
    a, b, c, d = ids.T
    return ids, np.stack([a, a, b, b], axis=1), np.stack([c, d, c, d], axis=1)


def residual(w):
    """sigma_min / Frobenius norm via determinant, stable near rank one."""
    a, b, c, d = np.moveaxis(w, -1, 0)
    q = np.abs(a*d - b*c)/(a*a + b*b + c*c + d*d)
    return q / np.sqrt(.5 + np.sqrt(np.maximum(0., .25 - q*q)))


def homolog(a, b):
    return a[:-1] == b[:-1] and {a[-1], b[-1]} == {"L", "R"}


def counts(e, subset):
    out = [(e <= EPS).sum(-1), (e == 0.).sum(-1)]
    if subset is not None:
        out.extend([(e[..., subset] <= EPS).sum(-1), (e[..., subset] == 0.).sum(-1)])
    return np.stack(out, axis=-1)


def permute(matrix, rows, cols, axis, seed, subset, draws=DRAWS):
    """Independent whole-matrix draws. Reuse a permuted edge in every occurrence."""
    mask = matrix != 0
    # Contiguous groups in row-major (or transposed column-major) order.
    i, j = np.where(mask if axis == 0 else mask.T)
    u, v = (i, j) if axis == 0 else (j, i)
    values = matrix[u, v]
    index = np.full(mask.shape, -1, dtype=int)
    index[u, v] = np.arange(len(values))
    lookup = index[rows, cols]
    assert (lookup >= 0).all()
    rng = np.random.default_rng(seed)
    result = []
    for start in range(0, draws, 48):
        n = min(draws-start, 48)
        # Lexicographic by group, then a uniform random order within group.
        order = np.argsort(i + rng.random((n, len(i))), axis=1)
        assert np.all(i[order] == i)
        w = values[order][:, lookup]
        result.append(counts(residual(w), subset))
    return np.concatenate(result)


def summary(value, null):
    upper = (1 + int(np.sum(null >= value))) / (1 + len(null))
    return dict(mean=np.mean(null), q025_q975=np.quantile(null, [.025, .975]),
                p_upper=upper, p_bonf14=min(1., 14*upper))


def screen(name, matrix, sources, targets):
    ids, rows, cols = rectangles(matrix)
    if len(ids) == 0:
        raise ValueError("no full rectangles under the locked mask")
    weights = matrix[rows, cols]
    e = residual(weights)
    sv = np.linalg.svd(weights.reshape(-1, 2, 2), compute_uv=False)
    np.testing.assert_allclose(e, sv[:, 1]/np.linalg.norm(sv, axis=1), atol=1e-14)
    subset = None
    if name == "worm":
        subset = np.array([not (homolog(sources[a], sources[b]) or
                                homolog(targets[c], targets[d])) for a, b, c, d in ids])
    obs = counts(e, subset)
    draws, stats = {}, {}
    for axis, key in enumerate(("sender", "receiver")):
        seed = [74205, int(name) if name != "worm" else 0, axis]
        n = permute(matrix, rows, cols, axis, seed, subset)
        draws[key] = dict(seed=seed, counts=n)
        stats[key] = dict(primary=summary(obs[0], n[:, 0]),
                          means=n.mean(0), exact_upper=(1+int((n[:, 1]>=obs[1]).sum()))/(1+DRAWS))
    probes = np.random.default_rng(74206).uniform(-2, 2, size=(64, 4))
    catalog, lookup, blocks = [], {}, []
    maximum = 0.
    for pos, w in enumerate(weights):
        key = tuple(w.tolist())
        if key not in lookup:
            item, g = write_block(key)
            pred = g.eval_batch(probes)
            actual = ((probes[:, :2] @ w.reshape(2, 2))*probes[:, 2:]).sum(1)
            error = np.max(np.abs(pred - actual))
            np.testing.assert_allclose(pred, actual, rtol=1e-12, atol=1e-12)
            maximum = max(maximum, error)
            lookup[key] = len(catalog)
            catalog.append(dict(item, probe_max=error))
        blocks.append(lookup[key])
    exact = np.array([catalog[j]["rank"] == 1 for j in blocks])
    np.testing.assert_array_equal(exact, e == 0.)
    sizes = np.array([[catalog[j][k] for k in ("direct", "no_splits", "bits")]
                      for j in blocks])
    # Magnitudes only are a sensitivity analysis on the same locations.
    unsigned = int(np.sum(residual(np.abs(weights)) <= EPS))
    summary_row = dict(name=name, edges=int(np.count_nonzero(matrix)),
                       rectangles=len(ids), counts=obs, unsigned=unsigned,
                       filtered_n=None if subset is None else int(subset.sum()),
                       median=np.median(e), q99=np.quantile(e, .99), maximum=np.max(e),
                       direct_unsplit_writer_bits=sizes.sum(0),
                       split_wins=int((sizes[:, 2] < sizes[:, 1]).sum()),
                       unique_blocks=len(catalog), probe_max=maximum, controls=stats)
    return summary_row, dict(sources=sources, targets=targets, catalog=catalog,
                             edges=np.c_[np.nonzero(matrix)[0], np.nonzero(matrix)[1],
                                         matrix[matrix != 0]], ids=ids, block=blocks,
                             relative_error=e, nonhomolog=subset, draws=draws)


def convert(a):
    if isinstance(a, (np.ndarray, np.generic)):
        return a.tolist()
    raise TypeError(type(a))


def dump(path, data, compress=False):
    raw = (json.dumps(data, default=convert, allow_nan=False, sort_keys=True,
                      indent=None if compress else 2) + "\n").encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if compress else raw)


def run(directory, out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    t = toy()
    dump(out / "toy.json.gz", t, True)
    results = dict(toy={k: t[k] for k in ("expression", "tier", "fit_max", "hop2", "null_fits")},
                   networks=[])
    results["toy"]["tests"] = {k: {q: v[q] for q in ("affine", "graph")}
                               for k, v in t["tests"].items()}
    print(results["toy"], flush=True)
    times = {"toy": time.perf_counter() - started}
    for data in matrices(directory):
        stamp = time.perf_counter()
        row, record = screen(*data)
        results["networks"].append(row)
        times[row["name"]] = time.perf_counter() - stamp
        print(row["name"], row["rectangles"], row["counts"], row["unsigned"],
              row["controls"], flush=True)
        dump(out / (row["name"] + ".json.gz"), record, True)
        dump(out / "summary.json", results)
    times["total_s"] = time.perf_counter() - started
    times["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(out / "resources.json", times)
    print(times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)
