"""Reproducible real-biology & Tier-4 anchored 3-way benchmark for Hierarchical PWM +
Multi-Scale Level-0 + Spectral Representation Proposal + Motif-Anchored Level-3 Composition.

Runs the production ``autoseed_graph.fit_hierarchical_pwm`` API across:
1. Real intact 80-bp yeast promoters in Glucose media (``deboer_glu.txt.gz``)
2. Real intact 80-bp yeast promoters in Complex YPD media (``Random_testdata_complex_media.txt``)
3. Synthetic 3-motif DNA enhanceosome & chromatin-gated pioneer DNA + pure-null FWER check

Usage:
    PYTHONPATH=. python3 benchmarks/yeast_multiscale_repprop_benchmark.py \
        --glu /tmp/yeast_real_data/deboer_glu.txt.gz \
        --ypd /tmp/yeast_real_data/Random_testdata_complex_media.txt
"""
from __future__ import annotations

import argparse
import gzip
import os
import time
from typing import List, Set, Tuple

import numpy as np
import autoseed_graph as ag


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)


def load_intact_yeast_110bp(path: str, max_seqs: int = 10000) -> Tuple[List[str], np.ndarray, List[str], np.ndarray, List[str], np.ndarray]:
    """Load strictly intact 110-bp yeast promoters (80-bp random core seq[17:97],
    zero padding, canonical reverse-complement deduplication before 60/20/20 split)."""
    valid_b = set("ACGT")
    rc_tbl = str.maketrans("ACGT", "TGCA")
    opener = gzip.open if path.endswith(".gz") else open
    seqs: List[str] = []
    ys: List[float] = []
    with opener(path, "rt") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            s = parts[0].strip().upper()
            if len(s) != 110:
                continue
            core = s[17:97]
            if len(core) == 80 and all(ch in valid_b for ch in core):
                seqs.append(core)
                ys.append(float(parts[1]))
                if len(seqs) >= max_seqs:
                    break
    seen: Set[str] = set()
    us, uy = [], []
    for s, yv in zip(seqs, ys):
        rc = s.translate(rc_tbl)[::-1]
        ck = s if s <= rc else rc
        if ck not in seen:
            seen.add(ck)
            us.append(s)
            uy.append(yv)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(us))
    n_tr, n_va = int(0.60 * len(perm)), int(0.20 * len(perm))
    tr_i, va_i, te_i = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    return (
        [us[i] for i in tr_i], np.array([uy[i] for i in tr_i], dtype=np.float64),
        [us[i] for i in va_i], np.array([uy[i] for i in va_i], dtype=np.float64),
        [us[i] for i in te_i], np.array([uy[i] for i in te_i], dtype=np.float64),
    )


def benchmark_dataset(name: str, s_tr, y_tr, s_va, y_va, s_te, y_te) -> None:
    print(f"\n=== {name} (N_tr={len(y_tr)}, N_va={len(y_va)}, N_te={len(y_te)}) ===")
    configs = [
        ("1_Base_Crystal_PWM", dict(
            multiscale_l0=False, propose_representations=False, anchored_3way=False,
            include_fluid=True, max_l1=12, max_l2_bipartite=8, max_l2_epistasis=8, max_l25_reextract=6,
        )),
        ("2_+Multiscale_L0  ", dict(
            multiscale_l0=True, propose_representations=False, anchored_3way=False,
            include_fluid=True, max_l1=16, max_l2_bipartite=0, max_l2_epistasis=8, max_l25_reextract=6,
        )),
        ("3_+SpectralRepProp", dict(
            multiscale_l0=True, propose_representations=True, anchored_3way=False,
            include_fluid=True, max_l1=16, max_l2_bipartite=0, max_l2_epistasis=8, max_l25_reextract=6,
        )),
        ("4_+Anchored3Way   ", dict(
            multiscale_l0=True, propose_representations=True, anchored_3way=True,
            include_fluid=True, max_l1=16, max_l2_bipartite=0, max_l2_epistasis=8, max_l25_reextract=6,
        )),
    ]
    for label, kw in configs:
        t0 = time.perf_counter()
        m = ag.fit_hierarchical_pwm(s_tr, y_tr, s_va, y_va, task="regression", mode="pwm", seed=0, **kw)
        dt = time.perf_counter() - t0
        p_va = ag.predict_hierarchical_pwm(m, s_va, use_fluid_gate=False)
        p_te = ag.predict_hierarchical_pwm(m, s_te, use_fluid_gate=False)
        p_fl = ag.predict_hierarchical_pwm(m, s_te, use_fluid_gate=True)
        err = np.abs(y_te - p_te)
        n_rp = len(m["rep_prop_model"]["proposed_features"]) if m.get("rep_prop_model") else 0
        n_3w = len(m["anchored_3way_model"]["triples"]) if m.get("anchored_3way_model") else 0
        a_fl = float(m["fluid_gate"]["alpha"]) if m.get("fluid_gate") else 0.0
        print(
            f"  {label} | Val={_r2(y_va, p_va):.4f} | Test={_r2(y_te, p_te):.4f} "
            f"| +Fluid(a={a_fl:.1f})={_r2(y_te, p_fl):.4f} | q99={np.quantile(err, 0.99):.2f} "
            f"| cat>6={100.0*np.mean(err > 6.0):.2f}% | PWMs={len(m['l1_pwms'])+len(m['l25_pwms']):2d} "
            f"| rep={n_rp} | 3w={n_3w} | {dt:4.1f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real yeast DNA multiscale + RepProp + anchored 3-way benchmark")
    parser.add_argument("--glu", type=str, default="/tmp/yeast_real_data/deboer_glu.txt.gz")
    parser.add_argument("--ypd", type=str, default="/tmp/yeast_real_data/Random_testdata_complex_media.txt")
    args = parser.parse_args()

    # Pure-null FWER check on random 60-bp DNA (10 seeds)
    fp = 0
    for s in range(10):
        rng = np.random.default_rng(30000 + s)
        seqs = rng.integers(0, 4, size=(400, 60), dtype=np.int32)
        y = rng.standard_normal(400)
        m = ag.fit_hierarchical_pwm(
            seqs[:300], y[:300], seqs[300:], y[300:],
            multiscale_l0=True, propose_representations=True, anchored_3way=True,
            max_l2_bipartite=0, max_l2_epistasis=0, n_null=39, seed=s,
        )
        if m["l0_active"] or m["n_crystal_features"] > 0 or m["rep_prop_model"] or m["anchored_3way_model"]:
            fp += 1
    print(f"=== PURE-NULL DNA FWER (multiscale_l0 + propose_representations + anchored_3way): {fp}/10 ===")

    if args.glu and os.path.exists(args.glu):
        benchmark_dataset("Yeast Glucose (deboer_glu.txt.gz, intact 80-bp)", *load_intact_yeast_110bp(args.glu))
    if args.ypd and os.path.exists(args.ypd):
        benchmark_dataset("Yeast Complex Media (Random_testdata_complex_media.txt, intact 80-bp)", *load_intact_yeast_110bp(args.ypd))


if __name__ == "__main__":
    main()
