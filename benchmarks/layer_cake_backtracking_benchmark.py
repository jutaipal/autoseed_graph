"""Reproducible matched-budget benchmark for Layer-Cake selective structural backtracking
and principled representation proposal (``backtrack=True``, ``propose_representations=True``).

Evaluates three Layer-Cake tiers against standard alternatives (optional ``--baselines``:
LassoCV, RidgeCV, RandomForest, GradientBoosting, MLP) across:
- T0a / T0b / T0c: Pure-null FWER (N=400, N=60 LOO, and Spiked-X r=3 pure null)
- T1-T7: Backtracking boundary suite (additive, poisoned batches, shifted shortcut,
  rho=0.96 suppressor, stepping stone, sub-floor group, opposing pair, rare + 2-XOR)
- H1-H6: Structure invisible to 1D & low-order searches:
    H1: 3-way linear contrast hidden behind r=3 latent confounders
    H2: Sparse 4-feature rotated quadratic (u^T x)^2
    H3: Isotropic 5-feature radial energy ||x_S||_2^2
    H4: Regime-gated multi-feature linear sign(x_0)*(2 x_1 - 1.5 x_2 + 1.2 x_3)
    H5: Non-polynomial radial threshold I(||x_S||_2^2 > 4.5)
    H6: Pure uniform 3-way parity x_0*x_1*x_2 (honest SQ negative boundary)
- T8 (optional ``--yeast``): Real intact 80-bp yeast promoters (de Boer et al., glu)

Usage:
    PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py
    PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py --baselines --yeast /tmp/yeast_real_data/deboer_glu.txt.gz
"""
from __future__ import annotations

import argparse
import gzip
import math
import os
import time
import warnings
from typing import Callable, Dict, List, Set, Tuple

import numpy as np
import autoseed_graph as ag


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)


def _support_f1(pred_ids: Set[int], true_ids: Set[int]) -> float:
    if not true_ids:
        return 1.0 if not pred_ids else 0.0
    if not pred_ids:
        return 0.0
    tp = len(pred_ids & true_ids)
    prec = tp / len(pred_ids)
    rec = tp / len(true_ids)
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _predict_model(m: Dict[str, object], F: np.ndarray) -> np.ndarray:
    if "predict" in m and callable(m["predict"]):
        return m["predict"](F)
    ids = m["active_ids"]
    if not ids:
        return np.full(F.shape[0], float(m["bias"]), dtype=np.float64)
    return F[:, ids] @ m["weights"] + float(m["bias"])


# ---------------------------------------------------------------------------
# Backtracking Boundary Generators (T1 - T7)
# ---------------------------------------------------------------------------

def gen_t1_additive(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 400, 150, 300, 40
    F_tr, F_va, F_te = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M)), rng.standard_normal((N_te, M))
    fn = lambda F, n: 2.0 * F[:, 2] - 1.4 * F[:, 11] + 0.9 * F[:, 27] + 0.6 * rng.standard_normal(n)
    return F_tr, fn(F_tr, N_tr), F_va, fn(F_va, N_va), F_te, fn(F_te, N_te), {2, 11, 27}, set()


def gen_t2a_poisoned_coattail(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 300, 150, 300, 35
    F_tr, F_va, F_te = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M)), rng.standard_normal((N_te, M))
    e_tr, e_va, e_te = rng.standard_normal(N_tr), rng.standard_normal(N_va), rng.standard_normal(N_te)
    y_tr = 2.5 * F_tr[:, 0] + 1.1 * F_tr[:, 1] + 0.8 * e_tr
    y_va = 2.5 * F_va[:, 0] + 1.1 * F_va[:, 1] + 0.8 * e_va
    y_te = 2.5 * F_te[:, 0] + 1.1 * F_te[:, 1] + 0.8 * e_te
    for j in range(2, 7):
        F_tr[:, j] = 0.72 * (1.1 * F_tr[:, 1] + 0.8 * e_tr) + 0.75 * rng.standard_normal(N_tr)
        F_va[:, j] = -0.35 * (1.1 * F_va[:, 1] + 0.8 * e_va) + 1.0 * rng.standard_normal(N_va)
        F_te[:, j] = -0.35 * (1.1 * F_te[:, 1] + 0.8 * e_te) + 1.0 * rng.standard_normal(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1}, {2, 3, 4, 5, 6}


def gen_t2b_poisoned_rejected_layer(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 320, 150, 300, 35
    F_tr, F_va, F_te = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M)), rng.standard_normal((N_te, M))
    e_tr, e_va, e_te = rng.standard_normal(N_tr), rng.standard_normal(N_va), rng.standard_normal(N_te)
    r1_tr = 0.9 * F_tr[:, 1] + 0.9 * e_tr
    r1_va = 0.9 * F_va[:, 1] + 0.9 * e_va
    r1_te = 0.9 * F_te[:, 1] + 0.9 * e_te
    y_tr = 4.0 * F_tr[:, 0] + r1_tr
    y_va = 4.0 * F_va[:, 0] + r1_va
    y_te = 4.0 * F_te[:, 0] + r1_te
    for j in range(2, 7):
        F_tr[:, j] = 0.70 * r1_tr + 0.75 * rng.standard_normal(N_tr)
        F_va[:, j] = -0.55 * r1_va + 0.85 * rng.standard_normal(N_va)
        F_te[:, j] = -0.55 * r1_te + 0.85 * rng.standard_normal(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1}, {2, 3, 4, 5, 6}


def gen_t3_misleading_shortcut(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 350, 150, 300, 30

    def _mk(N: int, nu_sd: float):
        F = rng.standard_normal((N, M))
        F[:, 0] = 0.72 * (F[:, 1] + F[:, 2]) + 0.55 * nu_sd * rng.standard_normal(N)
        y = 2.0 * F[:, 1] + 2.0 * F[:, 2] + 0.35 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr, 1.0)
    F_va, y_va = _mk(N_va, 1.0)
    F_te, y_te = _mk(N_te, 4.0)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {1, 2}, {0}


def gen_t4_suppressor_pair_hard(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 300, 150, 300, 35
    rho = 0.96

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        z = rng.standard_normal(N)
        F[:, 1] = math.sqrt(rho) * z + math.sqrt(1.0 - rho) * rng.standard_normal(N)
        F[:, 2] = math.sqrt(rho) * z + math.sqrt(1.0 - rho) * rng.standard_normal(N)
        y = 3.0 * (F[:, 1] - F[:, 2]) + 0.35 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {1, 2}, set()


def gen_t5_stepping_stone_hard(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 300, 120, 300, 30
    rho = 0.90

    def _mk(N: int, z_scale: float = 1.0):
        F = rng.standard_normal((N, M))
        z = z_scale * rng.standard_normal(N)
        F[:, 1] = math.sqrt(rho) * z + math.sqrt(1.0 - rho) * rng.standard_normal(N)
        F[:, 2] = math.sqrt(rho) * z + math.sqrt(1.0 - rho) * rng.standard_normal(N)
        y = 2.6 * F[:, 1] - 2.4 * F[:, 2] + 0.30 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr, z_scale=1.0)
    F_va, y_va = _mk(N_va, z_scale=2.5)
    F_te, y_te = _mk(N_te, z_scale=2.5)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {1, 2}, set()


def gen_t6a_subfloor_shared_group(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 140, 100, 300, 40

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        z = rng.standard_normal(N)
        for j in range(6):
            F[:, j] = math.sqrt(0.60) * z + math.sqrt(0.40) * rng.standard_normal(N)
        y = 0.55 * z + 0.85 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, set(range(6)), set()


def gen_t6b_opposing_pair(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 350, 150, 300, 35

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        z = rng.standard_normal(N)
        F[:, 1] = math.sqrt(0.75) * z + math.sqrt(0.25) * rng.standard_normal(N)
        F[:, 2] = math.sqrt(0.75) * z + math.sqrt(0.25) * rng.standard_normal(N)
        y = 1.5 * F[:, 0] + 2.0 * F[:, 1] - 2.0 * F[:, 2] + 0.4 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1, 2}, set()


def gen_t7_rare_plus_xor(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 400, 150, 300, 25

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        F[:, 0] = (rng.random(N) < 0.04).astype(np.float64)
        F[:, 3] = rng.choice([-1.0, 1.0], size=N)
        F[:, 4] = rng.choice([-1.0, 1.0], size=N)
        y = 3.5 * F[:, 0] + 1.5 * (F[:, 3] * F[:, 4]) + 0.5 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 3, 4}, set()


# ---------------------------------------------------------------------------
# Invisible-Structure Generators (H1 - H6)
# ---------------------------------------------------------------------------

def gen_h1_multi_confounder_suppressor(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 400, 150, 300, 40
    L = rng.standard_normal((M, 3)) * 1.8

    def _mk(N: int):
        Z = rng.standard_normal((N, 3))
        E = rng.standard_normal((N, M)) * 0.45
        F = Z @ L.T + E
        y = 2.5 * (E[:, 1] - E[:, 2] + E[:, 3]) + 0.35 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {1, 2, 3}, set()


def gen_h2_rotated_quadratic(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 450, 150, 300, 35
    u = np.zeros(M)
    u[[0, 1, 2, 3]] = [0.5, 0.5, -0.5, -0.5]

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        y = ((F @ u) ** 2 - 1.0) * 1.8 + 0.40 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1, 2, 3}, set()


def gen_h3_radial_shell(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 450, 150, 300, 35
    S = [2, 5, 9, 14, 21]

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        y = (np.sum(F[:, S] ** 2, axis=1) - float(len(S))) + 0.50 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, set(S), set()


def gen_h4_regime_gated_linear(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 450, 150, 300, 35

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        gate = np.where(F[:, 0] >= 0.0, 1.0, -1.0)
        y = gate * (2.0 * F[:, 1] - 1.5 * F[:, 2] + 1.2 * F[:, 3]) + 0.45 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1, 2, 3}, set()


def gen_h5_radial_threshold(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 450, 150, 300, 35
    S = [1, 4, 8, 12]

    def _mk(N: int):
        F = rng.standard_normal((N, M))
        r2 = np.sum(F[:, S] ** 2, axis=1)
        y = 3.0 * (r2 > 4.5).astype(np.float64) + 0.40 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, set(S), set()


def gen_h6_pure_3way_parity(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 450, 150, 300, 25

    def _mk(N: int):
        F = rng.choice([-1.0, 1.0], size=(N, M))
        y = 2.0 * (F[:, 0] * F[:, 1] * F[:, 2]) + 0.40 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk(N_tr)
    F_va, y_va = _mk(N_va)
    F_te, y_te = _mk(N_te)
    return F_tr, y_tr, F_va, y_va, F_te, y_te, {0, 1, 2}, set()


def run_yeast_real_benchmark(yeast_path: str) -> None:
    if not os.path.exists(yeast_path):
        print(f"\n[T8 Yeast skipped: file not found at {yeast_path}]")
        return

    print(f"\n=== T8 REAL INTACT 80-bp YEAST PROMOTERS ({yeast_path}) ===")
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    rc_tbl = str.maketrans("ACGT", "TGCA")
    seqs: List[str] = []
    ys: List[float] = []
    with gzip.open(yeast_path, "rt") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            s_full = parts[0].strip().upper()
            if len(s_full) != 110:
                continue
            core = s_full[17:97]
            if len(core) != 80 or any(c not in b2i for c in core):
                continue
            seqs.append(core)
            ys.append(float(parts[1]))
            if len(seqs) >= 8500:
                break

    seen: Set[str] = set()
    uniq_s, uniq_y = [], []
    for s, yv in zip(seqs, ys):
        rc = s.translate(rc_tbl)[::-1]
        ck = s if s <= rc else rc
        if ck in seen:
            continue
        seen.add(ck)
        uniq_s.append(s)
        uniq_y.append(yv)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(uniq_s))
    n_tr, n_va = int(0.60 * len(perm)), int(0.20 * len(perm))
    tr_idx, va_idx, te_idx = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    k = 6
    canon_map = np.zeros(4 ** k, dtype=np.int32)
    c_id = 0
    seen_k: Dict[int, int] = {}
    for code in range(4 ** k):
        rc_code = 0
        tmp = code
        for _ in range(k):
            rc_code = (rc_code << 2) | (3 - (tmp & 3))
            tmp >>= 2
        ck = min(code, rc_code)
        if ck not in seen_k:
            seen_k[ck] = c_id
            c_id += 1
        canon_map[code] = seen_k[ck]
    M = c_id

    def _encode(idx_arr):
        X = np.zeros((len(idx_arr), M), dtype=np.float64)
        for row_i, si in enumerate(idx_arr):
            s = uniq_s[si]
            code = 0
            for pos, ch in enumerate(s):
                code = ((code << 2) | b2i[ch]) & ((1 << (2 * k)) - 1)
                if pos >= k - 1:
                    X[row_i, canon_map[code]] += 1.0
        return X

    X_tr, y_tr = _encode(tr_idx), np.array([uniq_y[i] for i in tr_idx], dtype=np.float64)
    X_va, y_va = _encode(va_idx), np.array([uniq_y[i] for i in va_idx], dtype=np.float64)
    X_te, y_te = _encode(te_idx), np.array([uniq_y[i] for i in te_idx], dtype=np.float64)
    print(f"Loaded N_tr={len(y_tr)}, N_va={len(y_va)}, N_te={len(y_te)}, M={M} canonical 6-mers")

    for max_l in (10, 25):
        print(f"  -- max_layers={max_l}, per_layer_k=8 --")
        for label, kwargs in [
            ("Forward_Base", dict(backtrack=False)),
            ("BT_Clean    ", dict(backtrack=True, propose_representations=False)),
            ("BT+RepProp  ", dict(backtrack=True, propose_representations=True)),
        ]:
            t0 = time.perf_counter()
            m = ag.layer_cake_fit_gaussian(X_tr, y_tr, X_va, y_va, max_layers=max_l, per_layer_k=8, seed=0, **kwargs)
            dt = time.perf_counter() - t0
            p_va = _predict_model(m, X_va)
            p_te = _predict_model(m, X_te)
            err = np.abs(y_te - p_te)
            keff = m.get("effective_dof", len(m["active_ids"]))
            print(
                f"    {label} | Val R2={_r2(y_va, p_va):.4f} | Test R2={_r2(y_te, p_te):.4f} "
                f"| q99={np.quantile(err, 0.99):.2f} | cat>6={100.0*np.mean(err > 6.0):.2f}% "
                f"| k_eff={keff} | {dt:.2f}s | props={len(m.get('proposed_features', []))}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-Cake backtracking & representation proposal benchmark")
    parser.add_argument("--yeast", type=str, default="", help="Optional path to deboer_glu.txt.gz for T8")
    parser.add_argument("--baselines", action="store_true", help="Also run sklearn baselines (LassoCV, RidgeCV, RF, GBR, MLP)")
    parser.add_argument("--null-seeds", type=int, default=30, help="Seeds for T0 pure-null FWER check")
    parser.add_argument("--task-seeds", type=int, default=5, help="Seeds per benchmark task")
    args = parser.parse_args()

    lc_configs: List[Tuple[str, Callable]] = [
        ("Forward", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(F, y, Fv, yv, backtrack=False, seed=s)),
        ("BT_Clean", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(F, y, Fv, yv, backtrack=True, propose_representations=False, seed=s)),
        ("BT+RepProp", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(F, y, Fv, yv, backtrack=True, propose_representations=True, seed=s)),
    ]

    print(f"=== PURE NULL FWER ({args.null_seeds} seeds each) ===")
    for cname, fn in lc_configs:
        parts = []
        for label, N, M in [("N400", 400, 40), ("N60", 60, 25)]:
            fps = 0
            t0 = time.perf_counter()
            for s in range(args.null_seeds):
                rng = np.random.default_rng(9000 + s)
                F_tr = rng.standard_normal((N, M))
                y_tr = rng.standard_normal(N)
                F_va = rng.standard_normal((N // 2, M)) if N >= 200 else None
                y_va = rng.standard_normal(N // 2) if N >= 200 else None
                m = fn(F_tr, y_tr, F_va, y_va, s)
                if m["active_ids"] or m.get("proposed_features"):
                    fps += 1
            ms = 1000.0 * (time.perf_counter() - t0) / float(args.null_seeds)
            parts.append(f"{label}={fps:2d}/{args.null_seeds} ({ms:4.1f}ms)")
        print(f"  {cname:<12} | " + " | ".join(parts))

    # Spiked-X pure null check
    fp_sp = 0
    for s in range(args.null_seeds):
        rng = np.random.default_rng(9500 + s)
        L = rng.standard_normal((35, 3)) * 1.8
        F_tr = rng.standard_normal((300, 3)) @ L.T + 0.5 * rng.standard_normal((300, 35))
        F_va = rng.standard_normal((150, 3)) @ L.T + 0.5 * rng.standard_normal((150, 35))
        m = ag.layer_cake_fit_gaussian(F_tr, rng.standard_normal(300), F_va, rng.standard_normal(150), backtrack=True, propose_representations=True, seed=s)
        if m["active_ids"] or m.get("proposed_features"):
            fp_sp += 1
    print(f"  Spiked-X Pure Null (r=3 confounders, y indep X): BT+RepProp = {fp_sp}/{args.null_seeds}")

    tasks = [
        ("T1_Additive", gen_t1_additive),
        ("T2a_Poison", gen_t2a_poisoned_coattail),
        ("T2b_Rejected", gen_t2b_poisoned_rejected_layer),
        ("T3_Shortcut", gen_t3_misleading_shortcut),
        ("T4_Suppr96", gen_t4_suppressor_pair_hard),
        ("T5_StepStone", gen_t5_stepping_stone_hard),
        ("T6a_Subfloor", gen_t6a_subfloor_shared_group),
        ("T6b_Opposing", gen_t6b_opposing_pair),
        ("T7_RareXOR", gen_t7_rare_plus_xor),
        ("H1_MultiConf", gen_h1_multi_confounder_suppressor),
        ("H2_RotQuad", gen_h2_rotated_quadratic),
        ("H3_RadialShl", gen_h3_radial_shell),
        ("H4_RegimeGt", gen_h4_regime_gated_linear),
        ("H5_RadThresh", gen_h5_radial_threshold),
        ("H6_3WayXOR", gen_h6_pure_3way_parity),
    ]

    method_names = [c[0] for c in lc_configs]
    if args.baselines:
        warnings.filterwarnings("ignore")
        from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        method_names += ["LassoCV", "RidgeCV", "RF", "GBR", "MLP"]

    def _run(mname, F_tr, y_tr, F_va, y_va, F_te, y_te, true_ids, seed):
        t0 = time.perf_counter()
        if mname in ("Forward", "BT_Clean", "BT+RepProp"):
            fn = dict(lc_configs)[mname]
            m = fn(F_tr, y_tr, F_va, y_va, seed)
            yhat = _predict_model(m, F_te)
            supp = set(m.get("support_ids", m["active_ids"]))
            keff = int(m.get("effective_dof", len(m["active_ids"])))
        elif mname == "LassoCV":
            sc = StandardScaler().fit(F_tr)
            est = LassoCV(cv=5, random_state=seed, max_iter=2000).fit(sc.transform(F_tr), y_tr)
            yhat = est.predict(sc.transform(F_te))
            nz = np.where(np.abs(est.coef_) > 1e-3)[0]
            supp, keff = set(int(i) for i in nz), len(nz)
        elif mname == "RidgeCV":
            sc = StandardScaler().fit(F_tr)
            est = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(sc.transform(F_tr), y_tr)
            yhat = est.predict(sc.transform(F_te))
            supp, keff = set(range(F_tr.shape[1])), F_tr.shape[1]
        elif mname == "RF":
            est = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=seed, n_jobs=2).fit(F_tr, y_tr)
            yhat = est.predict(F_te)
            supp = set(int(i) for i in np.where(est.feature_importances_ > 0.04)[0])
            keff = sum(t.tree_.node_count for t in est.estimators_)
        elif mname == "GBR":
            est = GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=seed).fit(F_tr, y_tr)
            yhat = est.predict(F_te)
            supp = set(int(i) for i in np.where(est.feature_importances_ > 0.04)[0])
            keff = sum(t[0].tree_.node_count for t in est.estimators_)
        elif mname == "MLP":
            sc = StandardScaler().fit(F_tr)
            X_all, y_all = np.vstack([F_tr, F_va]), np.concatenate([y_tr, y_va])
            est = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed).fit(sc.transform(X_all), y_all)
            yhat = est.predict(sc.transform(F_te))
            supp = set()
            keff = sum(c.size for c in est.coefs_) + sum(bi.size for bi in est.intercepts_)
        ms = 1000.0 * (time.perf_counter() - t0)
        return _r2(y_te, yhat), _support_f1(supp, true_ids), keff, ms

    print(f"\n=== BENCHMARK SUITE (mean over {args.task_seeds} seeds: Test R2 / Support F1 / k_eff) ===")
    hdr = f"{'Task':<13} | " + " | ".join(f"{m:<18}" for m in method_names)
    print(hdr)
    print("-" * len(hdr))
    for tname, gfn in tasks:
        cells = []
        for mname in method_names:
            r2s, f1s, ks = [], [], []
            for s in range(1, args.task_seeds + 1):
                F_tr, y_tr, F_va, y_va, F_te, y_te, true_ids, _ = gfn(100 * s + 7)
                r2v, f1v, kv, _ = _run(mname, F_tr, y_tr, F_va, y_va, F_te, y_te, true_ids, s)
                r2s.append(r2v); f1s.append(f1v); ks.append(kv)
            k_str = f"{int(round(np.mean(ks))):>4d}" if np.mean(ks) < 9999 else " >9k"
            cells.append(f"{np.mean(r2s):+.2f} F{np.mean(f1s):.2f} k{k_str}")
        print(f"{tname:<13} | " + " | ".join(f"{c:<18}" for c in cells))

    if args.yeast:
        run_yeast_real_benchmark(args.yeast)


if __name__ == "__main__":
    main()
