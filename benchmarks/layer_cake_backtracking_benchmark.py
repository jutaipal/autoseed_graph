"""Reproducible matched-budget benchmark for Layer-Cake selective structural backtracking.

Evaluates the production ``autoseed_graph.layer_cake_fit_gaussian`` API across:
- T0a / T0b: Pure-null empirical FWER calibration (30 seeds at N=400 and N=60)
- T1: Clean additive baseline (no-regression check)
- T2a: Poisoned batch riding coattails of a strong feature
- T2b: Poisoned batch causing an entire layer to fail validation (hiding 1 genuine feature)
- T3: Misleading Layer-1 shortcut that breaks under test distribution shift
- T4: High-correlation linear suppressor pair (rho=0.96, individually sub-floor)
- T5: Temporarily Val-negative stepping stone enabling a joint bridge
- T6a: Low-SNR correlated sub-floor group (honest trade-off / negative-result check)
- T6b: Correlated opposing pair (distinct discovery must not be prematurely merged)
- T7: Rare mechanism (4% prevalence) + pure pairwise XOR invisible to linear marginals
- T8 (optional ``--yeast``): Real intact 80-bp yeast promoters (de Boer et al., glu)

Usage:
    PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py
    PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py --yeast /tmp/yeast_real_data/deboer_glu.txt.gz
"""
from __future__ import annotations

import argparse
import gzip
import math
import os
import time
from typing import Callable, Dict, List, Set, Tuple

import numpy as np
import autoseed_graph as ag


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)


def _predict_model(m: Dict[str, object], F: np.ndarray) -> np.ndarray:
    if "predict" in m and callable(m["predict"]):
        return m["predict"](F)
    ids = m["active_ids"]
    if not ids:
        return np.full(F.shape[0], float(m["bias"]), dtype=np.float64)
    return F[:, ids] @ m["weights"] + float(m["bias"])


# ---------------------------------------------------------------------------
# Progressive Counterexample Generators (strict zero-leakage Train / Val / Test)
# ---------------------------------------------------------------------------

def gen_t1_additive(seed: int):
    rng = np.random.default_rng(seed)
    N_tr, N_va, N_te, M = 400, 150, 300, 40
    F_tr, F_va, F_te = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M)), rng.standard_normal((N_te, M))
    fn = lambda F, n: 2.0 * F[:, 2] - 1.4 * F[:, 11] + 0.9 * F[:, 27] + 0.6 * rng.standard_normal(n)
    return F_tr, fn(F_tr, N_tr), F_va, fn(F_va, N_va), F_te, fn(F_te, N_te), {2, 11, 27}, set()


def gen_t2a_poisoned_coattail(seed: int):
    """5 shifted impostors ride in on Layer 1 alongside strong genuine feature F[:, 0]."""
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
    """Layer 1 picks F[:, 0]; Layer 2 mixes genuine F[:, 1] with 5 shifted residual impostors
    so the whole Layer-2 batch fails Val unless sub-batch salvage rescues F[:, 1]."""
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
    """Shortcut x0 = 0.72*(x1 + x2) + 0.55*nu wins Layer 1, then breaks under Test shift."""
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
    """High-correlation suppressor pair (rho=0.96): y = 3.0*(x1 - x2) + 0.35*eps."""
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
    """Temporarily Val-negative stepping stone: x1 alone hurts Val (shifted latent z variance),
    while bridging x1 -> x2 cancels z and lifts Val/Test R^2 > 0.90."""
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
    """6 weak correlated features sharing latent z (honest negative/trade-off test)."""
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
    """Correlated pair with opposing causal signs (+2*x1 - 2*x2): must stay distinct."""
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
    """Rare binary feature (4% prevalence) + pure XOR x3*x4 invisible to linear marginals."""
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


def run_yeast_real_benchmark(yeast_path: str) -> None:
    """Real intact 80-bp yeast promoters (canonical 6-mers, M=2,080, zero padding, zero RC leak)."""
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

    # Deduplicate canonical (seq, rc) before splitting to guarantee zero RC leakage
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

    # Canonical 6-mer encoding (2,080 canonical 6-mers)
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

    for label, kwargs in [
        ("Forward Baseline (max_l=10,k=8)", dict(max_layers=10, per_layer_k=8, backtrack=False, seed=0)),
        ("Backtrack (linear+consol)      ", dict(max_layers=10, per_layer_k=8, backtrack=True, consolidate=True, seed=0)),
    ]:
        t0 = time.perf_counter()
        m = ag.layer_cake_fit_gaussian(X_tr, y_tr, X_va, y_va, **kwargs)
        dt = time.perf_counter() - t0
        p_va = _predict_model(m, X_va)
        p_te = _predict_model(m, X_te)
        err = np.abs(y_te - p_te)
        print(
            f"  {label} | Val R2={_r2(y_va, p_va):.4f} | Test R2={_r2(y_te, p_te):.4f} "
            f"| q99={np.quantile(err, 0.99):.2f} | cat>6={100.0*np.mean(err > 6.0):.2f}% "
            f"| k={len(m['active_ids'])} | solves={m.get('n_solves', '-')} | {dt:.2f}s "
            f"| events={m.get('reconsideration_events', [])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-Cake selective backtracking benchmark")
    parser.add_argument("--yeast", type=str, default="", help="Optional path to deboer_glu.txt.gz for T8")
    parser.add_argument("--null-seeds", type=int, default=30, help="Seeds for T0a/T0b pure-null FWER check")
    parser.add_argument("--task-seeds", type=int, default=5, help="Seeds per counterexample T1-T7")
    args = parser.parse_args()

    configs: List[Tuple[str, Callable]] = [
        ("Forward_Base", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(F, y, Fv, yv, backtrack=False, seed=s)),
        ("BT_Linear", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(
            F, y, Fv, yv, backtrack=True, consolidate=False, allow_interactions=False, seed=s)),
        ("BT_Lin+Consol", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(
            F, y, Fv, yv, backtrack=True, consolidate=True, allow_interactions=False, seed=s)),
        ("BT_+Interact", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(
            F, y, Fv, yv, backtrack=True, consolidate=True, allow_interactions=True, seed=s)),
        ("SoftFloor_EB", lambda F, y, Fv, yv, s: ag.layer_cake_fit_gaussian(
            F, y, Fv, yv, soft_floor=True, seed=s)),
    ]

    tasks = [
        ("T1_Additive", gen_t1_additive),
        ("T2a_PoisonCoattail", gen_t2a_poisoned_coattail),
        ("T2b_PoisonRejected", gen_t2b_poisoned_rejected_layer),
        ("T3_ShortcutShift", gen_t3_misleading_shortcut),
        ("T4_Suppressor96", gen_t4_suppressor_pair_hard),
        ("T5_SteppingStone", gen_t5_stepping_stone_hard),
        ("T6a_SubfloorGroup", gen_t6a_subfloor_shared_group),
        ("T6b_OpposingPair", gen_t6b_opposing_pair),
        ("T7_RarePlusXOR", gen_t7_rare_plus_xor),
    ]

    print(f"=== PURE NULL FWER ({args.null_seeds} seeds each; SoftFloor_EB omitted as dense shrinkage) ===")
    for cname, fn in configs[:4]:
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
                if len(m["active_ids"]) > 0 or len(m.get("interaction_pairs", [])) > 0:
                    fps += 1
            ms = 1000.0 * (time.perf_counter() - t0) / float(args.null_seeds)
            parts.append(f"{label}={fps:2d}/{args.null_seeds} ({ms:4.1f}ms)")
        print(f"  {cname:<15} | " + " | ".join(parts))

    print(f"\n=== PROGRESSIVE COUNTEREXAMPLE SUITE (mean over {args.task_seeds} seeds: Test R2 / traps / ms) ===")
    hdr = f"{'Task':<20} | " + " | ".join(f"{c[0]:<18}" for c in configs)
    print(hdr)
    print("-" * len(hdr))
    for tname, gfn in tasks:
        cells = []
        for cname, fn in configs:
            r2s, traps, mss = [], [], []
            for s in range(1, args.task_seeds + 1):
                F_tr, y_tr, F_va, y_va, F_te, y_te, true_ids, trap_ids = gfn(100 * s + 7)
                t0 = time.perf_counter()
                m = fn(F_tr, y_tr, F_va, y_va, s)
                mss.append(1000.0 * (time.perf_counter() - t0))
                yhat = _predict_model(m, F_te)
                r2s.append(_r2(y_te, yhat))
                traps.append(len(set(m["active_ids"]) & trap_ids))
            cells.append(f"{np.mean(r2s):+.3f} t={np.mean(traps):.1f} {np.mean(mss):4.1f}m")
        print(f"{tname:<20} | " + " | ".join(f"{c:<18}" for c in cells))

    if args.yeast:
        run_yeast_real_benchmark(args.yeast)


if __name__ == "__main__":
    main()
