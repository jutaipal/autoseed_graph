"""Domain-independent Layer-Cake CMI peeling, Joint Back-Solve, and 1-bit Crystal/Fluid gating.

Replaces ad-hoc monolithic feature concatenation, per-block L2 normalization, arbitrary fixed
pruning ratios, and forced fixed-count residual birth with a clean information-theoretic loop:

1. ``cmi_screen_binary`` / ``cmi_screen_multiclass`` compute the exact 1-step Fisher Conditional
   Mutual Information ``N * I(Y; phi_m | P^(l-1))`` in bits for every inactive candidate feature
   given the current layer's predictive logits, and calibrate the search-wide sampling-error
   floor via a Rademacher wild bootstrap (preserving per-sample variance and cross-feature
   correlations under the exact null ``I(Y; phi | P) = 0``), plus a telescoping Kraft round
   tax ``log2(l * (l + 1))`` and explicit additive rule bit cost.
2. ``layer_cake_fit_binary`` runs iterative peeling ``Layer 1 -> Layer 2 -> ...`` with
   telescoping Kraft FWER conservation, optional **Joint Back-Solve** (re-solving all active
   layers together + explaining-away pruning of shrunk earlier features), and strict validation
   stopping when a candidate layer fails to improve held-out NLL by ``min_val_gain_bits``.
3. ``crystal_fluid_mdl_gate`` implements the 1-bit Val-MDL switch between a compact interpretable
   Crystal Layer-Cake model and a Crystal+Fluid blend.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _softmax(lg: np.ndarray) -> np.ndarray:
    mx = np.max(lg, axis=1, keepdims=True)
    ex = np.exp(lg - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _nll_bits_binary(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(np.logaddexp(0.0, logits) - y * logits)) / math.log(2.0)


def _nll_bits_multiclass(logits: np.ndarray, y: np.ndarray) -> float:
    mx = np.max(logits, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=1))
    return float(np.sum(lse - logits[np.arange(len(y)), y])) / math.log(2.0)


def _kraft_round_tax(layer: int, use_kraft_round_tax: bool) -> float:
    """Layer-1-free telescoping Kraft round tax conserving multi-layer FWER.

    - Layer 1 (`layer <= 1`): ``0.0`` bits — the permutation / conditional-score ``floor_bits``
      already calibrates Layer-1 FWER at ``alpha`` (and under the global null ``H_0``, Layer 2
      is never entered unless Layer 1 rejects), so charging ``+1.0`` bit on Layer 1 only
      starves small-N recall without improving global null FWER.
    - Layers ``l >= 2``: ``log2(l * (l - 1))`` bits (``1.0b`` at Layer 2, ``2.585b`` at Layer 3,
      ...), satisfying the exact telescoping Kraft sum ``sum_{l>=2} 1 / (l * (l - 1)) = 1``.
    """
    if not use_kraft_round_tax or layer <= 1:
        return 0.0
    return math.log2(float(layer * (layer - 1)))


def _combine_threshold(
    floor_bits: float,
    costs: np.ndarray,
    round_tax_bits: float,
    threshold_mode: str,
) -> np.ndarray:
    """Combine calibrated sampling floor, telescoping Kraft round tax, and rule description cost.

    - ``threshold_mode='max'`` (default): ``np.maximum(floor_bits + round_tax_bits, costs)``.
      Prevents double-counting M-way search multiplicity when ``rule_bits`` already encodes
      ``log2(M) + complexity`` alongside the M-wide permutation ``floor_bits``.
    - ``threshold_mode='additive'``: ``(floor_bits + round_tax_bits) + costs``.
      Strict two-part MDL requiring signal to pay rule description cost *on top of* the full
      search-wide sampling-error floor (recommended only for high-N strict MDL compression).
    """
    eff_floor = float(floor_bits) + float(round_tax_bits)
    if threshold_mode == "max":
        return np.maximum(eff_floor, costs)
    if threshold_mode == "additive":
        return eff_floor + costs
    raise ValueError(f"Unknown threshold_mode={threshold_mode!r}; expected 'max' or 'additive'.")


def cmi_screen_binary(
    logits: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    active_set: Set[int],
    rule_bits: Optional[np.ndarray] = None,
    n_null: int = 39,
    alpha: float = 0.05,
    round_tax_bits: float = 0.0,
    threshold_mode: str = "max",
    null_mode: str = "model_score",
    seed: int = 0,
) -> Dict[str, object]:
    """Exact 1-step Fisher CMI (bits) + search-calibrated sampling-error floor (binary).

    Parameters
    ----------
    null_mode : {'model_score', 'rademacher', 'permutation'}, default 'model_score'
        - ``'model_score'`` (default): exact conditional null under ``H_0: Y_i ~ Bernoulli(p_i)``.
          Uses exact label permutation when ``p`` is constant (e.g. Layer 1, preserving exact
          ``n_pos``) and exact conditional Bernoulli(p_i) draws on later layers. Fixes the
          small-``n_pos`` Rademacher self-censorship bug where rare-positive residual leverage
          ``(1 - p_0)^2 >> p_0(1 - p_0)`` inflates ``floor_bits`` above even a perfect signal.
        - ``'rademacher'``: wild-bootstrap sign flips on observed residuals ``r * sgn``
          (exact when ``p_i ~ 0.5``, overly conservative when ``n_pos < 20`` and ``p_0 << 0.5``).
        - ``'permutation'``: always permute ``y`` (exact for constant ``p``).
    """
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if F.ndim != 2:
        raise ValueError(f"F must be 2D (N, M), got shape {F.shape}")
    N, M = F.shape
    if M == 0:
        empty = np.zeros(0, dtype=np.float64)
        return dict(
            cmi_bits=empty, net_bits=empty, floor_bits=0.0,
            round_tax_bits=float(round_tax_bits), threshold_bits=empty, null_mode=null_mode,
        )
    p = _sigmoid(np.asarray(logits, dtype=np.float64))
    r = y - p
    v = p * (1.0 - p)
    v_sum = float(np.sum(v)) + 1e-12
    # Intercept-orthogonal Rao score features F_eff = F - E_v[F]
    f_mean = (v @ F) / v_sum
    F_eff = F - f_mean[None, :]
    g = r @ F_eff
    fish = (v @ (F_eff * F_eff)) + 1e-8
    cmi_bits = np.where(fish > 1e-6, (g * g) / (2.0 * fish) / math.log(2.0), 0.0)

    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    p_const = bool(np.ptp(p) < 1e-9)
    for k in range(len(null_max)):
        if null_mode == "model_score":
            if p_const:
                r_null = rng.permutation(y) - p
            else:
                y_star = (rng.random(N) < p).astype(np.float64)
                r_null = y_star - p
            gn = r_null @ F_eff
        elif null_mode == "permutation":
            gn = (rng.permutation(y) - p) @ F_eff
        elif null_mode == "rademacher":
            sgn = rng.choice(np.array([-1.0, 1.0]), size=N)
            gn = (r * sgn) @ F_eff
        else:
            raise ValueError(f"Unknown null_mode={null_mode!r}; expected 'model_score', 'rademacher', or 'permutation'.")
        cn = np.where(fish > 1e-6, (gn * gn) / (2.0 * fish) / math.log(2.0), 0.0)
        if active_set:
            cn[list(active_set)] = 0.0
        null_max[k] = float(np.max(cn)) if M > 0 else 0.0
    null_sorted = np.sort(null_max)
    q_idx = min(len(null_sorted) - 1, max(0, int(math.ceil((len(null_sorted) + 1) * (1.0 - alpha))) - 1))
    floor_bits = float(null_sorted[q_idx])

    costs = np.zeros(M, dtype=np.float64) if rule_bits is None else np.asarray(rule_bits, dtype=np.float64)
    threshold = _combine_threshold(floor_bits, costs, round_tax_bits, threshold_mode)
    net_bits = cmi_bits - threshold
    if active_set:
        idx = list(active_set)
        net_bits[idx] = -1e18
        cmi_bits[idx] = 0.0
    return dict(
        cmi_bits=cmi_bits,
        net_bits=net_bits,
        floor_bits=floor_bits,
        round_tax_bits=float(round_tax_bits),
        threshold_bits=threshold,
        null_mode=null_mode,
    )


def _sample_categorical_rows(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((p.shape[0], 1))
    return np.clip(np.sum(u > cdf, axis=1), 0, p.shape[1] - 1).astype(np.int64)


def cmi_screen_multiclass(
    logits: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    active_set: Set[int],
    rule_bits: Optional[np.ndarray] = None,
    n_null: int = 39,
    alpha: float = 0.05,
    round_tax_bits: float = 0.0,
    threshold_mode: str = "max",
    null_mode: str = "model_score",
    seed: int = 0,
) -> Dict[str, object]:
    """Exact 1-step pooled multiclass Fisher CMI (bits) + calibrated sampling-error floor.

    Supports BOTH:
    - ``F`` of shape ``(N, M, C)`` (class-specific feature tensor, e.g. music rules), and
    - ``F`` of shape ``(N, M)`` (shared feature matrix across all ``C`` classes, pooling
      Fisher information across all classes via the exact multinomial Moore-Penrose identity
      ``sum_c g_{mc}^2 / sum_i p_{ic} F_{eff,im}^2 / (2 ln 2)``, reducing identically to
      ``cmi_screen_binary`` when ``C == 2``).

    Defaults to ``null_mode='model_score'`` (exact permutation when ``p`` is constant, exact
    conditional ``Categorical(p_i)`` draws otherwise) to avoid rare-class Rademacher leverage.
    """
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    p = _softmax(np.asarray(logits, dtype=np.float64))
    N, C = p.shape
    ar = np.arange(N)
    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    p_const = bool(np.max(np.ptp(p, axis=0)) < 1e-9)

    if F.ndim == 3:
        _, M, _ = F.shape
        if M == 0:
            empty = np.zeros(0, dtype=np.float64)
            return dict(
                cmi_bits=empty, net_bits=empty, floor_bits=0.0,
                round_tax_bits=float(round_tax_bits), threshold_bits=empty, null_mode=null_mode,
            )
        ef = np.einsum("nc,nmc->nm", p, F)
        ef2 = np.einsum("nc,nmc->nm", p, F * F)
        s_mat = F[ar, :, y] - ef
        g = np.sum(s_mat, axis=0)
        fish = np.sum(np.maximum(ef2 - ef * ef, 0.0), axis=0) + 1e-8
        cmi_bits = np.where(fish > 1e-6, (g * g) / (2.0 * fish) / math.log(2.0), 0.0)

        for k in range(len(null_max)):
            if null_mode == "model_score":
                y_star = rng.permutation(y) if p_const else _sample_categorical_rows(p, rng)
                gn = np.sum(F[ar, :, y_star] - ef, axis=0)
            elif null_mode == "permutation":
                y_star = rng.permutation(y)
                gn = np.sum(F[ar, :, y_star] - ef, axis=0)
            elif null_mode == "rademacher":
                sgn = rng.choice(np.array([-1.0, 1.0]), size=(N, 1))
                gn = np.sum(s_mat * sgn, axis=0)
            else:
                raise ValueError(f"Unknown null_mode={null_mode!r}")
            cn = np.where(fish > 1e-6, (gn * gn) / (2.0 * fish) / math.log(2.0), 0.0)
            if active_set:
                cn[list(active_set)] = 0.0
            null_max[k] = float(np.max(cn)) if M > 0 else 0.0
    elif F.ndim == 2:
        _, M = F.shape
        if M == 0:
            empty = np.zeros(0, dtype=np.float64)
            return dict(
                cmi_bits=empty, net_bits=empty, floor_bits=0.0,
                round_tax_bits=float(round_tax_bits), threshold_bits=empty, null_mode=null_mode,
            )
        # Center F per-column (nuisance-adjusted for class intercepts b_c)
        F_eff = F - np.mean(F, axis=0, keepdims=True)
        F2 = F_eff * F_eff
        Y_oh = np.zeros((N, C), dtype=np.float64)
        Y_oh[ar, y] = 1.0
        R = Y_oh - p  # (N, C)
        G = F_eff.T @ R  # (M, C)
        D = F2.T @ p + 1e-8  # (M, C): exact Moore-Penrose multinomial denominator
        cmi_bits = np.sum(np.where(D > 1e-6, (G * G) / D, 0.0), axis=1) / (2.0 * math.log(2.0))

        for k in range(len(null_max)):
            if null_mode == "model_score":
                y_star = rng.permutation(y) if p_const else _sample_categorical_rows(p, rng)
                Y_s = np.zeros((N, C), dtype=np.float64)
                Y_s[ar, y_star] = 1.0
                Gn = F_eff.T @ (Y_s - p)
            elif null_mode == "permutation":
                y_star = rng.permutation(y)
                Y_s = np.zeros((N, C), dtype=np.float64)
                Y_s[ar, y_star] = 1.0
                Gn = F_eff.T @ (Y_s - p)
            elif null_mode == "rademacher":
                sgn = rng.choice(np.array([-1.0, 1.0]), size=(N, 1))
                Gn = F_eff.T @ (R * sgn)
            else:
                raise ValueError(f"Unknown null_mode={null_mode!r}")
            cn = np.sum(np.where(D > 1e-6, (Gn * Gn) / D, 0.0), axis=1) / (2.0 * math.log(2.0))
            if active_set:
                cn[list(active_set)] = 0.0
            null_max[k] = float(np.max(cn)) if M > 0 else 0.0
    else:
        raise ValueError(f"F must have shape (N, M) or (N, M, C), got {F.shape}")

    null_sorted = np.sort(null_max)
    q_idx = min(len(null_sorted) - 1, max(0, int(math.ceil((len(null_sorted) + 1) * (1.0 - alpha))) - 1))
    floor_bits = float(null_sorted[q_idx])

    costs = np.zeros(M, dtype=np.float64) if rule_bits is None else np.asarray(rule_bits, dtype=np.float64)
    threshold = _combine_threshold(floor_bits, costs, round_tax_bits, threshold_mode)
    net_bits = cmi_bits - threshold
    if active_set:
        idx = list(active_set)
        net_bits[idx] = -1e18
        cmi_bits[idx] = 0.0
    return dict(
        cmi_bits=cmi_bits,
        net_bits=net_bits,
        floor_bits=floor_bits,
        round_tax_bits=float(round_tax_bits),
        threshold_bits=threshold,
        null_mode=null_mode,
    )


def _solve_binary_logistic(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: Sequence[int],
    l2_reg: float = 0.02,
    frozen_prefix: int = 0,
    prev_w: Optional[np.ndarray] = None,
    prev_b: float = 0.0,
) -> Tuple[np.ndarray, float]:
    N = len(y_tr)
    if frozen_prefix > 0 and prev_w is not None:
        base_lg = F_tr[:, active_ids[:frozen_prefix]] @ prev_w + prev_b
        X = F_tr[:, active_ids[frozen_prefix:]]
        fit_bias = False
    else:
        base_lg = np.zeros(N, dtype=np.float64)
        X = F_tr[:, active_ids]
        fit_bias = True
    K = X.shape[1]

    def fg(params):
        w, b = (params[:-1], params[-1]) if fit_bias else (params, 0.0)
        lg = base_lg + X @ w + b
        p = _sigmoid(lg)
        loss = float(np.mean(np.logaddexp(0.0, lg) - y_tr * lg)) + 0.5 * l2_reg * float(np.sum(w * w))
        diff = (p - y_tr) / float(N)
        gw = X.T @ diff + l2_reg * w
        if fit_bias:
            return loss, np.concatenate([gw, np.array([float(np.sum(diff))])])
        return loss, gw

    x0 = np.zeros(K + (1 if fit_bias else 0), dtype=np.float64)
    opt = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
    if fit_bias:
        return opt.x[:-1], float(opt.x[-1])
    return np.concatenate([prev_w, opt.x]), float(prev_b)


def _loo_bits_binary_logistic(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: Sequence[int],
    w: np.ndarray,
    b: float,
    l2_reg: float,
) -> float:
    """Fast 1-step Newton / Pregibon (1981) approximate LOO NLL in bits for L2 logistic regression.

    Avoids sample starvation when ``N < 150`` and ``F_va is None``: uses exact LOO intercept logits
    for ``K == 0`` and Sherman-Morrison hat-diagonal leverage ``h_ii = v_i * (x_i^T H^{-1} x_i)``
    for ``K >= 1`` (formulated via ``q_i = x_i^T H^{-1} x_i`` without dividing by ``v_i``).
    """
    N = len(y_tr)
    if N <= 2:
        return _nll_bits_binary(np.full(N, float(b)), y_tr)
    if len(active_ids) == 0:
        n_pos = float(np.sum(y_tr))
        p_loo = np.clip((n_pos - y_tr) / float(N - 1), 1e-6, 1.0 - 1e-6)
        return _nll_bits_binary(np.log(p_loo / (1.0 - p_loo)), y_tr)
    X = F_tr[:, active_ids]
    K = X.shape[1]
    eta = X @ w + float(b)
    p = _sigmoid(eta)
    v = p * (1.0 - p)
    X_aug = np.column_stack([np.ones(N, dtype=np.float64), X])
    reg = np.zeros(K + 1, dtype=np.float64)
    reg[1:] = float(N) * float(l2_reg)
    H = (X_aug.T * v[None, :]) @ X_aug + np.diag(reg + 1e-6)
    try:
        Z = np.linalg.solve(H, X_aug.T)  # (K+1, N)
    except np.linalg.LinAlgError:
        Z = np.linalg.pinv(H) @ X_aug.T
    q = np.sum(X_aug * Z.T, axis=1)  # x_i^T H^{-1} x_i >= 0
    h = np.clip(v * q, 0.0, 1.0 - 1e-4)
    eta_loo = np.clip(eta - ((y_tr - p) * q) / (1.0 - h), -30.0, 30.0)
    return _nll_bits_binary(eta_loo, y_tr)


def _kfold_bits_binary_logistic(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: Sequence[int],
    l2_reg: float,
    n_folds: int = 5,
    seed: int = 0,
) -> float:
    """Stratified K-fold cross-validated binary NLL in bits (exact out-of-fold evaluation)."""
    N = len(y_tr)
    K_fold = min(max(2, int(n_folds)), N)
    rng = np.random.default_rng(seed)
    pos_idx = rng.permutation(np.where(y_tr > 0.5)[0])
    neg_idx = rng.permutation(np.where(y_tr <= 0.5)[0])
    fold_ids = np.zeros(N, dtype=np.int64)
    for k_i, idx in enumerate(pos_idx):
        fold_ids[idx] = k_i % K_fold
    for k_i, idx in enumerate(neg_idx):
        fold_ids[idx] = k_i % K_fold
    oof_lg = np.zeros(N, dtype=np.float64)
    for fk in range(K_fold):
        va_m = fold_ids == fk
        tr_m = ~va_m
        if not np.any(va_m) or not np.any(tr_m):
            continue
        if len(active_ids) == 0:
            p0 = float(np.clip(np.mean(y_tr[tr_m]), 1e-6, 1.0 - 1e-6))
            oof_lg[va_m] = math.log(p0 / (1.0 - p0))
        else:
            wk, bk = _solve_binary_logistic(F_tr[tr_m], y_tr[tr_m], active_ids, l2_reg=l2_reg)
            oof_lg[va_m] = F_tr[va_m][:, active_ids] @ wk + bk
    return _nll_bits_binary(oof_lg, y_tr)


def _loo_bits_gaussian_ridge(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: Sequence[int],
    l2_reg: float,
) -> float:
    """Exact analytical PRESS / Leave-One-Out Gaussian NLL in bits via hat-matrix diagonal.

    For Ridge regression with unpenalized intercept (``Xc = X - mean(X)``, ``1 ⊥ Xc``),
    uses the exact primal identity ``h_ii = 1/N + x_{c,i}^T (Xc^T Xc + N*l2*I)^{-1} x_{c,i}``
    when ``K <= N``, and the exact Woodbury dual identity ``G = Xc Xc^T + N*l2*I_N``,
    ``h_ii = 1/N + 1 - N*l2*(G^{-1})_{ii}`` when ``K > N`` (sub-millisecond even at ``M=638, N=44``).
    """
    N = len(y_tr)
    if N <= 2:
        return _nll_bits_gaussian(np.full(N, float(np.mean(y_tr))), y_tr)
    y_mu = float(np.mean(y_tr))
    if len(active_ids) == 0:
        r_loo = (y_tr - y_mu) * (float(N) / float(N - 1))
        mse_loo = max(float(np.mean(r_loo * r_loo)), 1e-12)
        return 0.5 * float(N) * math.log2(mse_loo)
    X = F_tr[:, active_ids]
    K = X.shape[1]
    x_mu = np.mean(X, axis=0)
    Xc = X - x_mu
    yc = y_tr - y_mu
    lam = float(N) * float(l2_reg)
    if K > N and lam > 1e-12:
        G = (Xc @ Xc.T) + lam * np.eye(N, dtype=np.float64)
        try:
            G_inv = np.linalg.inv(G)
        except np.linalg.LinAlgError:
            G_inv = np.linalg.pinv(G)
        resid = lam * (G_inv @ yc)
        h = np.clip((1.0 / float(N)) + 1.0 - lam * np.diag(G_inv), 0.0, 1.0 - 1e-4)
    else:
        A = (Xc.T @ Xc) + lam * np.eye(K, dtype=np.float64)
        try:
            w = np.linalg.solve(A, Xc.T @ yc)
            Z = np.linalg.solve(A, Xc.T)  # (K, N)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(A)
            w = A_inv @ (Xc.T @ yc)
            Z = A_inv @ Xc.T
        resid = yc - Xc @ w
        h = np.clip((1.0 / float(N)) + np.sum(Xc * Z.T, axis=1), 0.0, 1.0 - 1e-4)
    r_loo = resid / (1.0 - h)
    mse_loo = max(float(np.mean(r_loo * r_loo)), 1e-12)
    return 0.5 * float(N) * math.log2(mse_loo)


def _hypersphere_compress_readout_binary(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: List[int],
    w: np.ndarray,
    b: float,
    l2_reg: float,
    F_va: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    alpha: float,
    val_mode_used: str = "none",
) -> Tuple[List[int], np.ndarray, float, int]:
    """Post-Layer-Cake conformal hypersphere compression of readout weights (binary logistic)."""
    if len(active_ids) < 2:
        return active_ids, w, b, 0
    X = F_tr[:, active_ids]
    N, K = X.shape
    p = _sigmoid(X @ w + b)
    v = p * (1.0 - p)
    H = (X.T * v[None, :]) @ X + (float(N) * l2_reg + 1e-6) * np.eye(K)
    try:
        se = np.sqrt(np.maximum(np.diag(np.linalg.inv(H)), 1e-12))
    except np.linalg.LinAlgError:
        return active_ids, w, b, 0
    comp = compress_feature_hypersphere(w, se=se, alpha=alpha, mode="l1_soft")
    keep = [j for j in range(K) if comp["nonzero_mask"][j]]
    n_zeroed = K - len(keep)
    if n_zeroed == 0 or not keep:
        return active_ids, w, b, 0
    cand_ids = [active_ids[j] for j in keep]
    cand_w, cand_b = _solve_binary_logistic(F_tr, y_tr, cand_ids, l2_reg=l2_reg)
    if F_va is not None and y_va is not None:
        orig_bits = _nll_bits_binary(F_va[:, active_ids] @ w + b, y_va)
        new_bits = _nll_bits_binary(F_va[:, cand_ids] @ cand_w + cand_b, y_va)
        # Accept iff Two-Part Val MDL improves (each deleted weight saves >= 2 bits)
        if new_bits > orig_bits + 2.0 * float(n_zeroed):
            return active_ids, w, b, 0
    elif val_mode_used == "loo":
        orig_bits = _loo_bits_binary_logistic(F_tr, y_tr, active_ids, w, b, l2_reg)
        new_bits = _loo_bits_binary_logistic(F_tr, y_tr, cand_ids, cand_w, cand_b, l2_reg)
        if new_bits > orig_bits + 2.0 * float(n_zeroed):
            return active_ids, w, b, 0
    return cand_ids, cand_w, cand_b, n_zeroed


def _hypersphere_compress_readout_gaussian(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: List[int],
    w: np.ndarray,
    b: float,
    l2_reg: float,
    F_va: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    alpha: float,
    val_mode_used: str = "none",
) -> Tuple[List[int], np.ndarray, float, int]:
    """Post-Layer-Cake conformal hypersphere compression of readout weights (Gaussian ridge)."""
    if len(active_ids) < 2:
        return active_ids, w, b, 0
    X = F_tr[:, active_ids]
    N, K = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    resid = y_tr - (X @ w + b)
    sig2 = max(float(np.mean(resid * resid)), 1e-12)
    H = (Xc.T @ Xc) + (float(N) * l2_reg + 1e-6) * np.eye(K)
    try:
        se = np.sqrt(np.maximum(sig2 * np.diag(np.linalg.inv(H)), 1e-12))
    except np.linalg.LinAlgError:
        return active_ids, w, b, 0
    comp = compress_feature_hypersphere(w, se=se, alpha=alpha, mode="l1_soft")
    keep = [j for j in range(K) if comp["nonzero_mask"][j]]
    n_zeroed = K - len(keep)
    if n_zeroed == 0 or not keep:
        return active_ids, w, b, 0
    cand_ids = [active_ids[j] for j in keep]
    cand_w, cand_b = _solve_gaussian_ridge(F_tr, y_tr, cand_ids, l2_reg=l2_reg)
    if F_va is not None and y_va is not None:
        yv = np.asarray(y_va, dtype=np.float64)
        Xv = np.asarray(F_va, dtype=np.float64)
        orig_bits = _nll_bits_gaussian(Xv[:, active_ids] @ w + b, yv)
        new_bits = _nll_bits_gaussian(Xv[:, cand_ids] @ cand_w + cand_b, yv)
        if new_bits > orig_bits + 2.0 * float(n_zeroed):
            return active_ids, w, b, 0
    elif val_mode_used == "loo":
        orig_bits = _loo_bits_gaussian_ridge(F_tr, y_tr, active_ids, l2_reg)
        new_bits = _loo_bits_gaussian_ridge(F_tr, y_tr, cand_ids, l2_reg)
        if new_bits > orig_bits + 2.0 * float(n_zeroed):
            return active_ids, w, b, 0
    return cand_ids, cand_w, cand_b, n_zeroed


def _fit_soft_floor_binary(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    rule_bits: Optional[np.ndarray],
    l2_reg: float,
    n_null: int,
    alpha: float,
    threshold_mode: str,
    null_mode: str,
    val_mode_used: str,
    soft_floor_temp: float,
    soft_floor_min_prob: float,
    seed: int,
) -> Dict[str, object]:
    """Empirical-Bayes soft-floor shrinkage for binary classification (small-N / shifted regimes).

    Replaces the hard 0/1 CMI selection cliff with smooth posterior prior-variance weights
    ``pi_m = sigmoid((cmi_bits_m - gamma * threshold_m) / soft_floor_temp)``, scaling
    standardized features by ``sqrt(pi_m)`` (effective per-feature L2 penalty ``l2 / pi_m``)
    and selecting ``(gamma, l2)`` via hold-out or analytical Newton-LOO validation.
    """
    N_tr, M = F_tr.shape
    p0 = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
    b0 = math.log(p0 / (1.0 - p0))
    scr = cmi_screen_binary(
        np.full(N_tr, b0, dtype=np.float64), F_tr, y_tr, set(), rule_bits=rule_bits,
        n_null=n_null, alpha=alpha, round_tax_bits=0.0,
        threshold_mode=threshold_mode, null_mode=null_mode, seed=seed + 97,
    )
    cmi = scr["cmi_bits"]
    thr = scr["threshold_bits"]
    temp = max(float(soft_floor_temp), 0.25)
    # Cap logistic candidate pool at top 256 by CMI for speed when M >> N
    top_ids = np.argsort(-cmi)[:min(M, 256)]
    if float(soft_floor_min_prob) > 0.0:
        pi_check = _sigmoid((cmi[top_ids] - 0.35 * thr[top_ids]) / temp)
        top_ids = top_ids[pi_check >= float(soft_floor_min_prob)]
    cand_ids = [int(i) for i in top_ids]
    if not cand_ids:
        return dict(
            active_ids=[], weights=np.zeros(0, dtype=np.float64), bias=float(b0),
            n_layers=0, n_hypersphere_zeroed=0, stop_reason="soft_floor_below_min_prob",
            val_mode_used=val_mode_used, soft_probs=_sigmoid(scr["net_bits"] / temp), history=[],
        )
    X_sub = F_tr[:, cand_ids]
    mu = np.mean(X_sub, axis=0)
    sd = np.std(X_sub, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X_sub - mu[None, :]) / sd[None, :]
    cmi_sub = cmi[cand_ids]
    thr_sub = thr[cand_ids]
    all_idx = list(range(len(cand_ids)))

    use_tuning = val_mode_used in ("holdout", "loo", "kfold")
    gamma_grid = (0.35, 0.70, 1.0) if use_tuning else (0.70,)
    l2_grid = sorted({max(float(l2_reg), 0.05), 0.05, 0.2, 0.5, 1.5, 5.0}) if use_tuning else [max(float(l2_reg), 0.1)]
    best_bits = math.inf
    best_pack = None
    for gamma in gamma_grid:
        pi_sub = _sigmoid((cmi_sub - gamma * thr_sub) / temp)
        scale_sub = np.sqrt(np.maximum(pi_sub, 1e-4))
        X_eb = Xs * scale_sub[None, :]
        for l2_c in l2_grid:
            w_eb, b_eb = _solve_binary_logistic(X_eb, y_tr, all_idx, l2_reg=l2_c)
            if val_mode_used == "holdout" and F_va is not None and y_va is not None:
                w_raw = w_eb * (scale_sub / sd)
                b_raw = b_eb - float(np.dot(mu, w_raw))
                vb = _nll_bits_binary(F_va[:, cand_ids] @ w_raw + b_raw, y_va)
            elif val_mode_used == "loo":
                vb = _loo_bits_binary_logistic(X_eb, y_tr, all_idx, w_eb, b_eb, l2_c)
            elif val_mode_used == "kfold":
                vb = _kfold_bits_binary_logistic(X_eb, y_tr, all_idx, l2_c, seed=seed)
            else:
                vb = _nll_bits_binary(X_eb @ w_eb + b_eb, y_tr)
            if vb < best_bits:
                best_bits = vb
                best_pack = (gamma, l2_c, scale_sub, w_eb, b_eb)

    best_gamma, best_l2, best_scale, best_w_eb, best_b_eb = best_pack
    w_out = best_w_eb * (best_scale / sd)
    b_out = float(best_b_eb) - float(np.dot(mu, w_out))
    pi_full = _sigmoid((cmi - best_gamma * thr) / temp)
    top_id = int(cand_ids[int(np.argmax(cmi_sub))])
    return dict(
        active_ids=cand_ids,
        weights=w_out,
        bias=float(b_out),
        n_layers=1,
        n_hypersphere_zeroed=0,
        stop_reason="soft_floor_eb_fit",
        val_mode_used=val_mode_used,
        soft_probs=pi_full,
        selected_l2_reg=best_l2,
        selected_center_frac=best_gamma,
        history=[dict(
            layer=1,
            n_active=len(cand_ids),
            n_pruned=0,
            floor_bits=round(float(scr["floor_bits"]), 3),
            round_tax_bits=0.0,
            top_cmi_bits=round(float(cmi[top_id]), 3),
            val_bits=round(best_bits, 2) if math.isfinite(best_bits) else None,
        )],
    )


def _fit_soft_floor_gaussian(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    rule_bits: Optional[np.ndarray],
    l2_reg: float,
    n_null: int,
    alpha: float,
    threshold_mode: str,
    val_mode_used: str,
    soft_floor_temp: float,
    soft_floor_min_prob: float,
    seed: int,
) -> Dict[str, object]:
    """Empirical-Bayes soft-floor shrinkage for Gaussian regression (small-N / shifted regimes).

    Eliminates the hard 0/1 feature-selection cliff under distribution shift by weighting
    standardized features smoothly by ``sqrt(pi_m)`` where
    ``pi_m = sigmoid((cmi_bits_m - gamma * threshold_m) / temp)`` (effective per-feature Ridge
    penalty ``l2 / pi_m``), selecting ``(gamma, l2)`` via exact analytical PRESS LOO (Woodbury
    dual fast path when ``M > N``) or held-out validation.
    """
    N_tr, M = F_tr.shape
    b0 = float(np.mean(y_tr))
    scr = cmi_screen_gaussian(
        np.full(N_tr, b0, dtype=np.float64), F_tr, y_tr, set(), rule_bits=rule_bits,
        n_null=n_null, alpha=alpha, round_tax_bits=0.0,
        threshold_mode=threshold_mode, seed=seed + 97,
    )
    cmi = scr["cmi_bits"]
    thr = scr["threshold_bits"]
    temp = max(float(soft_floor_temp), 0.25)
    if float(soft_floor_min_prob) > 0.0:
        pi_check = _sigmoid((cmi - 0.35 * thr) / temp)
        cand_ids = [int(i) for i in np.where(pi_check >= float(soft_floor_min_prob))[0]]
    else:
        cand_ids = list(range(M))
    if not cand_ids:
        return dict(
            active_ids=[], weights=np.zeros(0, dtype=np.float64), bias=float(b0),
            n_layers=0, n_hypersphere_zeroed=0, stop_reason="soft_floor_below_min_prob",
            val_mode_used=val_mode_used, soft_probs=_sigmoid(scr["net_bits"] / temp), history=[],
        )
    X_sub = F_tr[:, cand_ids]
    mu = np.mean(X_sub, axis=0)
    sd = np.std(X_sub, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X_sub - mu[None, :]) / sd[None, :]
    cmi_sub = cmi[cand_ids]
    thr_sub = thr[cand_ids]
    all_idx = list(range(len(cand_ids)))

    use_tuning = val_mode_used in ("holdout", "loo")
    gamma_grid = (0.35, 0.70, 1.0) if use_tuning else (0.70,)
    l2_grid = sorted({max(float(l2_reg), 0.05), 0.05, 0.2, 0.5, 1.5, 5.0, 15.0}) if use_tuning else [max(float(l2_reg), 0.1)]
    best_bits = math.inf
    best_pack = None
    for gamma in gamma_grid:
        pi_sub = _sigmoid((cmi_sub - gamma * thr_sub) / temp)
        scale_sub = np.sqrt(np.maximum(pi_sub, 1e-4))
        X_eb = Xs * scale_sub[None, :]
        for l2_c in l2_grid:
            if val_mode_used == "loo":
                vb = _loo_bits_gaussian_ridge(X_eb, y_tr, all_idx, l2_c)
                w_eb = b_eb = None
            else:
                w_eb, b_eb = _solve_gaussian_ridge(X_eb, y_tr, all_idx, l2_reg=l2_c)
                if val_mode_used == "holdout" and F_va is not None and y_va is not None:
                    w_raw = w_eb * (scale_sub / sd)
                    b_raw = b_eb - float(np.dot(mu, w_raw))
                    vb = _nll_bits_gaussian(np.asarray(F_va, dtype=np.float64)[:, cand_ids] @ w_raw + b_raw, np.asarray(y_va, dtype=np.float64))
                else:
                    vb = _nll_bits_gaussian(X_eb @ w_eb + b_eb, y_tr)
            if vb < best_bits:
                best_bits = vb
                best_pack = (gamma, l2_c, scale_sub, X_eb, w_eb, b_eb)

    best_gamma, best_l2, best_scale, best_X_eb, best_w_eb, best_b_eb = best_pack
    if best_w_eb is None:
        best_w_eb, best_b_eb = _solve_gaussian_ridge(best_X_eb, y_tr, all_idx, l2_reg=best_l2)
    w_out = best_w_eb * (best_scale / sd)
    b_out = float(best_b_eb) - float(np.dot(mu, w_out))
    pi_full = _sigmoid((cmi - best_gamma * thr) / temp)
    top_id = int(cand_ids[int(np.argmax(cmi_sub))])
    return dict(
        active_ids=cand_ids,
        weights=w_out,
        bias=float(b_out),
        n_layers=1,
        n_hypersphere_zeroed=0,
        stop_reason="soft_floor_eb_fit",
        val_mode_used=val_mode_used,
        soft_probs=pi_full,
        selected_l2_reg=best_l2,
        selected_center_frac=best_gamma,
        history=[dict(
            layer=1,
            n_active=len(cand_ids),
            n_pruned=0,
            floor_bits=round(float(scr["floor_bits"]), 3),
            round_tax_bits=0.0,
            top_cmi_bits=round(float(cmi[top_id]), 3),
            val_bits=round(best_bits, 2) if math.isfinite(best_bits) else None,
        )],
    )


def layer_cake_fit_binary(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: Optional[np.ndarray] = None,
    y_va: Optional[np.ndarray] = None,
    rule_bits: Optional[np.ndarray] = None,
    max_layers: int = 12,
    per_layer_k: int = 8,
    joint_solve: bool = True,
    prune_tol: float = 0.015,
    max_corr: float = 0.85,
    l2_reg: float = 0.02,
    min_val_gain_bits: float = 0.0,
    val_tol_bits: Optional[float] = None,
    n_null: int = 39,
    alpha: float = 0.05,
    use_kraft_round_tax: bool = True,
    threshold_mode: str = "max",
    null_mode: str = "model_score",
    val_mode: str = "auto",
    soft_floor: bool = False,
    soft_floor_temp: float = 2.0,
    soft_floor_min_prob: float = 0.0,
    hypersphere_compress: bool = True,
    seed: int = 0,
) -> Dict[str, object]:
    """Fits a clean Layer-Cake CMI model for binary classification/detection.

    Recommended settings by regime:
    - **High-N strict FWER discovery (N >= 300):** ``alpha=0.05``, ``threshold_mode='max'``
      (or ``'additive'`` for strict two-part MDL), ``use_kraft_round_tax=True`` (``0.0`` bits
      at Layer 1, ``log2(l*(l-1))`` for ``l >= 2``), ``soft_floor=False``, held-out ``F_va``.
    - **Small-N / distribution-shifted prediction (N < 150):** omit ``F_va`` and keep
      ``val_mode='auto'`` (triggers analytical Newton-LOO validation automatically with zero
      sample starvation), ``threshold_mode='max'``, and optionally ``soft_floor=True``
      (Empirical-Bayes ``sigmoid((cmi - threshold) / temp)`` shrinkage eliminating hard 0/1
      feature churn across folds).

    Parameters
    ----------
    val_mode : {'auto', 'loo', 'kfold', 'none'}, default 'auto'
        - ``'auto'``: uses ``F_va/y_va`` if supplied; otherwise automatically uses 1-step Newton
          approximate LOO when ``N_tr < 150`` (avoiding small-N hold-out starvation) and skips
          internal validation when ``N_tr >= 150``.
        - ``'loo'``: always gate layers with analytical Newton-LOO when ``F_va`` is None.
        - ``'kfold'``: stratified 5-fold CV NLL gate when ``F_va`` is None.
        - ``'none'``: disable internal validation gate when ``F_va`` is None.
    soft_floor : bool, default False
        If True, replaces the hard 0/1 CMI cutoff with Empirical-Bayes smooth shrinkage
        ``pi_m = sigmoid((cmi_bits_m - threshold_m) / soft_floor_temp)`` to prevent fold-to-fold
        feature churn in small-N or distribution-shifted prediction benchmarks.
    """
    if val_tol_bits is not None:
        min_val_gain_bits = float(val_tol_bits)
    if min_val_gain_bits < 0.0:
        raise ValueError(f"min_val_gain_bits must be >= 0.0, got {min_val_gain_bits}")
    if val_mode not in ("auto", "loo", "kfold", "none"):
        raise ValueError(f"Unknown val_mode={val_mode!r}; expected 'auto', 'loo', 'kfold', or 'none'.")

    F_tr = np.asarray(F_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    N_tr, M = F_tr.shape
    p0 = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
    b0 = math.log(p0 / (1.0 - p0))

    if F_va is not None and y_va is not None:
        val_mode_used = "holdout"
    elif val_mode == "auto":
        val_mode_used = "loo" if N_tr < 150 else "none"
    else:
        val_mode_used = val_mode

    if soft_floor:
        return _fit_soft_floor_binary(
            F_tr, y_tr, F_va, y_va, rule_bits, l2_reg, n_null, alpha,
            threshold_mode, null_mode, val_mode_used, soft_floor_temp, soft_floor_min_prob, seed,
        )

    active_ids: List[int] = []
    w = np.zeros(0, dtype=np.float64)
    b = b0
    lg_tr = np.full(N_tr, b0, dtype=np.float64)
    if val_mode_used == "holdout":
        best_va_bits = _nll_bits_binary(np.full(len(y_va), b0), y_va)
    elif val_mode_used == "loo":
        best_va_bits = _loo_bits_binary_logistic(F_tr, y_tr, [], w, b0, l2_reg)
    elif val_mode_used == "kfold":
        best_va_bits = _kfold_bits_binary_logistic(F_tr, y_tr, [], l2_reg, seed=seed)
    else:
        best_va_bits = math.inf

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        round_tax = _kraft_round_tax(layer, use_kraft_round_tax)
        scr = cmi_screen_binary(
            lg_tr, F_tr, y_tr, set(active_ids), rule_bits=rule_bits,
            n_null=n_null, alpha=alpha, round_tax_bits=round_tax,
            threshold_mode=threshold_mode, null_mode=null_mode, seed=seed + 97 * layer,
        )
        net = scr["net_bits"]
        order = np.argsort(-net)
        picked: List[int] = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids or net[idx] <= 0.0:
                break
            if picked and max_corr < 1.0:
                x_cand = F_tr[:, idx]
                x_cand = x_cand - x_cand.mean()
                n_c = float(np.linalg.norm(x_cand)) + 1e-12
                P = F_tr[:, picked] - F_tr[:, picked].mean(axis=0, keepdims=True)
                n_p = np.linalg.norm(P, axis=0) + 1e-12
                if float(np.max(np.abs((P.T @ x_cand) / (n_p * n_c)))) > max_corr:
                    continue
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if not picked:
            stop_reason = f"cmi_sampling_floor_at_layer_{layer}"
            break

        prev_n = len(active_ids)
        cand_ids = active_ids + picked
        cand_w, cand_b = _solve_binary_logistic(
            F_tr, y_tr, cand_ids, l2_reg=l2_reg,
            frozen_prefix=(0 if joint_solve else prev_n),
            prev_w=(None if joint_solve else w),
            prev_b=b,
        )

        n_pruned = 0
        if joint_solve and prune_tol > 0.0 and len(cand_ids) > per_layer_k:
            keep = [j for j in range(len(cand_ids)) if abs(cand_w[j]) >= prune_tol]
            n_pruned = len(cand_ids) - len(keep)
            if n_pruned > 0 and keep:
                cand_ids = [cand_ids[j] for j in keep]
                cand_w, cand_b = _solve_binary_logistic(F_tr, y_tr, cand_ids, l2_reg=l2_reg)

        va_bits = math.inf
        if val_mode_used != "none":
            if val_mode_used == "holdout":
                lg_va_c = F_va[:, cand_ids] @ cand_w + cand_b
                va_bits = _nll_bits_binary(lg_va_c, y_va)
            elif val_mode_used == "loo":
                va_bits = _loo_bits_binary_logistic(F_tr, y_tr, cand_ids, cand_w, cand_b, l2_reg)
            else:
                va_bits = _kfold_bits_binary_logistic(F_tr, y_tr, cand_ids, l2_reg, seed=seed + layer)
            # Strict improvement gate:
            # at min_val_gain_bits == 0.0, require strict improvement (va_bits < best_va_bits);
            # at min_val_gain_bits > 0.0, require va_bits <= best_va_bits - min_val_gain_bits.
            no_gain = (va_bits >= best_va_bits) if min_val_gain_bits == 0.0 else (va_bits > best_va_bits - min_val_gain_bits)
            if no_gain:
                stop_reason = f"val_sampling_floor_at_layer_{layer}"
                break
            best_va_bits = va_bits

        active_ids, w, b = cand_ids, cand_w, cand_b
        lg_tr = F_tr[:, active_ids] @ w + b
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            floor_bits=round(float(scr["floor_bits"]), 3),
            round_tax_bits=round(float(round_tax), 3),
            top_cmi_bits=round(float(scr["cmi_bits"][picked[0]]), 3),
            val_bits=round(va_bits, 2) if math.isfinite(va_bits) else None,
        ))

    n_hs_zeroed = 0
    if hypersphere_compress and joint_solve and len(active_ids) >= 2:
        active_ids, w, b, n_hs_zeroed = _hypersphere_compress_readout_binary(
            F_tr, y_tr, active_ids, w, b, l2_reg, F_va, y_va, alpha, val_mode_used=val_mode_used,
        )

    return dict(
        active_ids=active_ids,
        weights=w,
        bias=float(b),
        n_layers=len(history),
        n_hypersphere_zeroed=int(n_hs_zeroed),
        val_mode_used=val_mode_used,
        stop_reason=stop_reason,
        history=history,
    )


def _solve_multiclass_softmax(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    active_ids: Sequence[int],
    l2_reg: float = 0.02,
    frozen_prefix: int = 0,
    prev_W: Optional[np.ndarray] = None,
    prev_b: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    N = len(y_tr)
    C = int(n_classes)
    ar = np.arange(N)
    if frozen_prefix > 0 and prev_W is not None and prev_b is not None:
        base_lg = F_tr[:, active_ids[:frozen_prefix]] @ prev_W + prev_b[None, :]
        X = F_tr[:, active_ids[frozen_prefix:]]
        fit_bias = False
    else:
        base_lg = np.zeros((N, C), dtype=np.float64)
        X = F_tr[:, active_ids]
        fit_bias = True
    K = X.shape[1]

    def fg(params):
        if fit_bias:
            W = params[:K * C].reshape(K, C)
            b = params[K * C:]
            lg = base_lg + X @ W + b[None, :]
        else:
            W = params.reshape(K, C)
            lg = base_lg + X @ W
        mx = np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        p = ex / sum_ex
        lse = mx[:, 0] + np.log(sum_ex[:, 0])
        loss = float(np.mean(lse - lg[ar, y_tr])) + 0.5 * l2_reg * float(np.sum(W * W))
        diff = p
        diff[ar, y_tr] -= 1.0
        diff /= float(N)
        gW = X.T @ diff + l2_reg * W
        if fit_bias:
            gb = np.sum(diff, axis=0)
            return loss, np.concatenate([gW.ravel(), gb])
        return loss, gW.ravel()

    x0 = np.zeros(K * C + (C if fit_bias else 0), dtype=np.float64)
    opt = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 80})
    if fit_bias:
        return opt.x[:K * C].reshape(K, C), opt.x[K * C:]
    return np.vstack([prev_W, opt.x.reshape(K, C)]), prev_b.copy()


def layer_cake_fit_multiclass(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: Optional[int] = None,
    F_va: Optional[np.ndarray] = None,
    y_va: Optional[np.ndarray] = None,
    rule_bits: Optional[np.ndarray] = None,
    max_layers: int = 12,
    per_layer_k: int = 8,
    joint_solve: bool = True,
    prune_tol: float = 0.015,
    max_corr: float = 0.85,
    l2_reg: float = 0.02,
    min_val_gain_bits: float = 0.0,
    n_null: int = 39,
    alpha: float = 0.05,
    use_kraft_round_tax: bool = True,
    threshold_mode: str = "max",
    null_mode: str = "model_score",
    seed: int = 0,
) -> Dict[str, object]:
    """Pooled multiclass softmax Layer-Cake CMI model for shared features ``F_tr: (N, M)``.

    Pools Fisher information across all ``C`` classes in ``cmi_screen_multiclass`` (avoiding
    rare-class OvR underpowering) with calibrated conditional score null (``null_mode='model_score'``),
    telescoping Kraft round tax, Joint Softmax Back-Solve, explaining-away pruning, and strict
    validation NLL stopping.
    """
    if min_val_gain_bits < 0.0:
        raise ValueError(f"min_val_gain_bits must be >= 0.0, got {min_val_gain_bits}")

    F_tr = np.asarray(F_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    N_tr, M = F_tr.shape
    C = int(n_classes) if n_classes is not None else int(np.max(y_tr)) + 1
    counts = np.bincount(y_tr, minlength=C).astype(np.float64)
    p0 = np.clip((counts + 0.5) / (N_tr + 0.5 * C), 1e-6, 1.0)
    b0 = np.log(p0)
    b0 -= np.mean(b0)

    active_ids: List[int] = []
    W = np.zeros((0, C), dtype=np.float64)
    b = b0.copy()
    lg_tr = np.broadcast_to(b[None, :], (N_tr, C)).copy()
    best_va_bits = (
        _nll_bits_multiclass(np.broadcast_to(b[None, :], (len(y_va), C)), np.asarray(y_va, dtype=np.int64))
        if (F_va is not None and y_va is not None)
        else math.inf
    )

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        round_tax = _kraft_round_tax(layer, use_kraft_round_tax)
        scr = cmi_screen_multiclass(
            lg_tr, F_tr, y_tr, set(active_ids), rule_bits=rule_bits,
            n_null=n_null, alpha=alpha, round_tax_bits=round_tax,
            threshold_mode=threshold_mode, null_mode=null_mode, seed=seed + 97 * layer,
        )
        net = scr["net_bits"]
        order = np.argsort(-net)
        picked: List[int] = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids or net[idx] <= 0.0:
                break
            if picked and max_corr < 1.0:
                x_cand = F_tr[:, idx] - F_tr[:, idx].mean()
                n_c = float(np.linalg.norm(x_cand)) + 1e-12
                P = F_tr[:, picked] - F_tr[:, picked].mean(axis=0, keepdims=True)
                n_p = np.linalg.norm(P, axis=0) + 1e-12
                if float(np.max(np.abs((P.T @ x_cand) / (n_p * n_c)))) > max_corr:
                    continue
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if not picked:
            stop_reason = f"cmi_sampling_floor_at_layer_{layer}"
            break

        prev_n = len(active_ids)
        cand_ids = active_ids + picked
        cand_W, cand_b = _solve_multiclass_softmax(
            F_tr, y_tr, C, cand_ids, l2_reg=l2_reg,
            frozen_prefix=(0 if joint_solve else prev_n),
            prev_W=(None if joint_solve else W),
            prev_b=(None if joint_solve else b),
        )

        n_pruned = 0
        if joint_solve and prune_tol > 0.0 and len(cand_ids) > per_layer_k:
            max_abs = np.max(np.abs(cand_W), axis=1)
            keep = [j for j in range(len(cand_ids)) if max_abs[j] >= prune_tol]
            n_pruned = len(cand_ids) - len(keep)
            if n_pruned > 0 and keep:
                cand_ids = [cand_ids[j] for j in keep]
                cand_W, cand_b = _solve_multiclass_softmax(F_tr, y_tr, C, cand_ids, l2_reg=l2_reg)

        va_bits = math.inf
        if F_va is not None and y_va is not None:
            lg_va_c = F_va[:, cand_ids] @ cand_W + cand_b[None, :]
            va_bits = _nll_bits_multiclass(lg_va_c, np.asarray(y_va, dtype=np.int64))
            no_gain = (va_bits >= best_va_bits) if min_val_gain_bits == 0.0 else (va_bits > best_va_bits - min_val_gain_bits)
            if no_gain:
                stop_reason = f"val_sampling_floor_at_layer_{layer}"
                break
            best_va_bits = va_bits

        active_ids, W, b = cand_ids, cand_W, cand_b
        lg_tr = F_tr[:, active_ids] @ W + b[None, :]
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            floor_bits=round(float(scr["floor_bits"]), 3),
            round_tax_bits=round(float(round_tax), 3),
            top_cmi_bits=round(float(scr["cmi_bits"][picked[0]]), 3),
            val_bits=round(va_bits, 2) if math.isfinite(va_bits) else None,
        ))

    return dict(
        active_ids=active_ids,
        weights=W,
        bias=b,
        n_classes=C,
        n_layers=len(history),
        stop_reason=stop_reason,
        history=history,
    )


def _nll_bits_gaussian(preds: np.ndarray, y: np.ndarray) -> float:
    """Gaussian negative log-likelihood in bits (up to additive constant 0.5*N*log2(2*pi*e))."""
    mse = max(float(np.mean((y - preds) ** 2)), 1e-12)
    return 0.5 * float(len(y)) * math.log2(mse)


def cmi_screen_gaussian(
    preds: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    active_set: Set[int],
    rule_bits: Optional[np.ndarray] = None,
    n_null: int = 39,
    alpha: float = 0.05,
    round_tax_bits: float = 0.0,
    threshold_mode: str = "max",
    seed: int = 0,
) -> Dict[str, object]:
    """Exact Gaussian CMI (bits) + exact residual-permutation conformal floor for regression.

    For residual ``r = y - preds`` and column-centered feature ``f_m``, the exact 1-DOF
    Gaussian conditional mutual information in bits is
        ``N * I(Y; f_m | preds) = (N / (2 ln 2)) * log(1 / (1 - corr(r, f_m)^2))``.
    Calibrates the search-wide sampling-error floor via exact permutation of the residual
    vector (exact finite-sample exchangeability under ``I(r; F) = 0``).
    """
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if F.ndim != 2:
        raise ValueError(f"F must be 2D (N, M), got shape {F.shape}")
    N, M = F.shape
    if M == 0:
        empty = np.zeros(0, dtype=np.float64)
        return dict(
            cmi_bits=empty, net_bits=empty, floor_bits=0.0,
            round_tax_bits=float(round_tax_bits), threshold_bits=empty, null_mode="permutation",
        )
    r = y - np.asarray(preds, dtype=np.float64)
    rc = r - float(np.mean(r))
    r_ss = float(np.dot(rc, rc))
    if r_ss <= 1e-12:
        zeros = np.zeros(M, dtype=np.float64)
        net = np.full(M, -1e18, dtype=np.float64)
        return dict(
            cmi_bits=zeros, net_bits=net, floor_bits=0.0,
            round_tax_bits=float(round_tax_bits), threshold_bits=zeros, null_mode="permutation",
        )

    Fc = F - np.mean(F, axis=0, keepdims=True)
    f_ss = np.sum(Fc * Fc, axis=0)
    valid = f_ss > 1e-12
    denom = np.sqrt(np.where(valid, f_ss * r_ss, 1.0))

    def _cmi_from_r(rv: np.ndarray) -> np.ndarray:
        corr2 = np.where(valid, ((rv @ Fc) / denom) ** 2, 0.0)
        corr2 = np.clip(corr2, 0.0, 1.0 - 1e-12)
        return -0.5 * float(N) * np.log(1.0 - corr2) / math.log(2.0)

    cmi_bits = _cmi_from_r(rc)
    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    for k_idx in range(len(null_max)):
        rp = rc[rng.permutation(N)]
        cn = _cmi_from_r(rp)
        if active_set:
            cn[list(active_set)] = 0.0
        null_max[k_idx] = float(np.max(cn)) if M > 0 else 0.0

    null_sorted = np.sort(null_max)
    q_idx = min(len(null_sorted) - 1, max(0, int(math.ceil((len(null_sorted) + 1) * (1.0 - alpha))) - 1))
    floor_bits = float(null_sorted[q_idx])

    costs = np.zeros(M, dtype=np.float64) if rule_bits is None else np.asarray(rule_bits, dtype=np.float64)
    if threshold_mode == "additive":
        threshold = floor_bits + float(round_tax_bits) + costs
    elif threshold_mode == "max":
        threshold = np.maximum(floor_bits + float(round_tax_bits), costs)
    else:
        raise ValueError(f"threshold_mode must be 'additive' or 'max', got {threshold_mode!r}")

    net_bits = cmi_bits - threshold
    if active_set:
        idx = list(active_set)
        net_bits[idx] = -1e18
        cmi_bits[idx] = 0.0
    return dict(
        cmi_bits=cmi_bits, net_bits=net_bits, floor_bits=floor_bits,
        round_tax_bits=float(round_tax_bits), threshold_bits=threshold, null_mode="permutation",
    )


def _solve_gaussian_ridge(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    active_ids: Sequence[int],
    l2_reg: float = 0.02,
    frozen_prefix: int = 0,
    prev_w: Optional[np.ndarray] = None,
    prev_b: float = 0.0,
) -> Tuple[np.ndarray, float]:
    N = len(y_tr)
    if frozen_prefix > 0 and prev_w is not None:
        base = F_tr[:, active_ids[:frozen_prefix]] @ prev_w + prev_b
        X = F_tr[:, active_ids[frozen_prefix:]]
        y_res = y_tr - base
        K = X.shape[1]
        A = (X.T @ X) / float(N) + float(l2_reg) * np.eye(K, dtype=np.float64)
        w_new = np.linalg.solve(A, (X.T @ y_res) / float(N))
        return np.concatenate([prev_w, w_new]), float(prev_b)

    X = F_tr[:, active_ids]
    K = X.shape[1]
    x_mu = np.mean(X, axis=0)
    y_mu = float(np.mean(y_tr))
    Xc = X - x_mu
    yc = y_tr - y_mu
    lam = float(N) * float(l2_reg)
    if K > N and lam > 1e-12:
        G = (Xc @ Xc.T) + lam * np.eye(N, dtype=np.float64)
        w = Xc.T @ np.linalg.solve(G, yc)
    else:
        A = (Xc.T @ Xc) + lam * np.eye(K, dtype=np.float64)
        w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mu - float(np.dot(x_mu, w))
    return w, float(b)


def layer_cake_fit_gaussian(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: Optional[np.ndarray] = None,
    y_va: Optional[np.ndarray] = None,
    rule_bits: Optional[np.ndarray] = None,
    max_layers: int = 12,
    per_layer_k: int = 8,
    joint_solve: bool = True,
    prune_tol: float = 0.01,
    max_corr: float = 0.85,
    l2_reg: float = 0.02,
    min_val_gain_bits: float = 0.0,
    use_kraft_round_tax: bool = True,
    threshold_mode: str = "max",
    val_mode: str = "auto",
    soft_floor: bool = False,
    soft_floor_temp: float = 2.0,
    soft_floor_min_prob: float = 0.0,
    n_null: int = 39,
    alpha: float = 0.05,
    hypersphere_compress: bool = True,
    seed: int = 0,
) -> Dict[str, object]:
    """Clean Layer-Cake CMI peeling for continuous Gaussian regression.

    Recommended settings by regime:
    - **High-N strict FWER discovery (N >= 300):** ``alpha=0.05``, ``threshold_mode='max'``
      (or ``'additive'`` for strict two-part MDL), ``use_kraft_round_tax=True`` (``0.0`` bits
      at Layer 1, ``log2(l*(l-1))`` for ``l >= 2``), ``soft_floor=False``, held-out ``F_va``.
    - **Small-N / distribution-shifted prediction (N < 150):** omit ``F_va`` and keep
      ``val_mode='auto'`` (automatically activates exact analytical hat-matrix PRESS LOO
      validation using 100% of ``N`` for CMI screening!), ``threshold_mode='max'``, and
      optionally ``soft_floor=True`` (Empirical-Bayes ``sigmoid((cmi - threshold) / temp)``
      shrinkage preventing hard 0/1 feature churn across shifted folds).

    Parameters
    ----------
    val_mode : {'auto', 'loo', 'none'}, default 'auto'
        - ``'auto'``: uses ``F_va/y_va`` if supplied; otherwise automatically uses exact
          analytical hat-matrix PRESS LOO when ``N_tr < 150`` and skips internal validation
          when ``N_tr >= 150``.
        - ``'loo'``: always gate layers with exact analytical PRESS LOO when ``F_va`` is None.
        - ``'none'``: disable internal validation gate when ``F_va`` is None.
    soft_floor : bool, default False
        If True, replaces the hard 0/1 CMI selection cliff with Empirical-Bayes smooth shrinkage
        ``pi_m = sigmoid((cmi_bits_m - threshold_m) / soft_floor_temp)`` tuned via LOO/Val.
    """
    if min_val_gain_bits < 0.0:
        raise ValueError(f"min_val_gain_bits must be >= 0.0, got {min_val_gain_bits}")
    if val_mode not in ("auto", "loo", "none"):
        raise ValueError(f"Unknown val_mode={val_mode!r}; expected 'auto', 'loo', or 'none'.")

    F_tr = np.asarray(F_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    N_tr, M = F_tr.shape
    b0 = float(np.mean(y_tr))

    if F_va is not None and y_va is not None:
        val_mode_used = "holdout"
    elif val_mode == "auto":
        val_mode_used = "loo" if N_tr < 150 else "none"
    else:
        val_mode_used = val_mode

    if soft_floor:
        return _fit_soft_floor_gaussian(
            F_tr, y_tr, F_va, y_va, rule_bits, l2_reg, n_null, alpha,
            threshold_mode, val_mode_used, soft_floor_temp, soft_floor_min_prob, seed,
        )

    active_ids: List[int] = []
    w = np.zeros(0, dtype=np.float64)
    b = b0
    pred_tr = np.full(N_tr, b0, dtype=np.float64)
    if val_mode_used == "holdout":
        best_va_bits = _nll_bits_gaussian(np.full(len(y_va), b0), np.asarray(y_va, dtype=np.float64))
    elif val_mode_used == "loo":
        best_va_bits = _loo_bits_gaussian_ridge(F_tr, y_tr, [], l2_reg)
    else:
        best_va_bits = math.inf

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        round_tax = _kraft_round_tax(layer, use_kraft_round_tax)
        scr = cmi_screen_gaussian(
            pred_tr, F_tr, y_tr, set(active_ids), rule_bits=rule_bits,
            n_null=n_null, alpha=alpha, round_tax_bits=round_tax,
            threshold_mode=threshold_mode, seed=seed + 97 * layer,
        )
        net = scr["net_bits"]
        order = np.argsort(-net)
        picked: List[int] = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids or net[idx] <= 0.0:
                break
            if picked and max_corr < 1.0:
                x_cand = F_tr[:, idx] - float(np.mean(F_tr[:, idx]))
                n_c = float(np.linalg.norm(x_cand)) + 1e-12
                P = F_tr[:, picked] - np.mean(F_tr[:, picked], axis=0, keepdims=True)
                n_p = np.linalg.norm(P, axis=0) + 1e-12
                if float(np.max(np.abs((P.T @ x_cand) / (n_p * n_c)))) > max_corr:
                    continue
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if not picked:
            stop_reason = f"cmi_sampling_floor_at_layer_{layer}"
            break

        prev_n = len(active_ids)
        cand_ids = active_ids + picked
        cand_w, cand_b = _solve_gaussian_ridge(
            F_tr, y_tr, cand_ids, l2_reg=l2_reg,
            frozen_prefix=(0 if joint_solve else prev_n),
            prev_w=(None if joint_solve else w),
            prev_b=b,
        )

        n_pruned = 0
        if joint_solve and prune_tol > 0.0 and len(cand_ids) > per_layer_k:
            col_sd = np.std(F_tr[:, cand_ids], axis=0)
            eff_w = np.abs(cand_w) * np.where(col_sd > 1e-8, col_sd, 1.0)
            y_sd = max(float(np.std(y_tr)), 1e-8)
            keep = [j for j in range(len(cand_ids)) if eff_w[j] >= prune_tol * y_sd]
            n_pruned = len(cand_ids) - len(keep)
            if n_pruned > 0 and keep:
                cand_ids = [cand_ids[j] for j in keep]
                cand_w, cand_b = _solve_gaussian_ridge(F_tr, y_tr, cand_ids, l2_reg=l2_reg)

        va_bits = math.inf
        if val_mode_used != "none":
            if val_mode_used == "holdout":
                pred_va_c = np.asarray(F_va, dtype=np.float64)[:, cand_ids] @ cand_w + cand_b
                va_bits = _nll_bits_gaussian(pred_va_c, np.asarray(y_va, dtype=np.float64))
            else:
                va_bits = _loo_bits_gaussian_ridge(F_tr, y_tr, cand_ids, l2_reg)
            no_gain = (va_bits >= best_va_bits) if min_val_gain_bits == 0.0 else (va_bits > best_va_bits - min_val_gain_bits)
            if no_gain:
                stop_reason = f"val_sampling_floor_at_layer_{layer}"
                break
            best_va_bits = va_bits

        active_ids, w, b = cand_ids, cand_w, cand_b
        pred_tr = F_tr[:, active_ids] @ w + b
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            floor_bits=round(float(scr["floor_bits"]), 3),
            round_tax_bits=round(float(round_tax), 3),
            top_cmi_bits=round(float(scr["cmi_bits"][picked[0]]), 3),
            val_bits=round(va_bits, 2) if math.isfinite(va_bits) else None,
        ))

    n_hs_zeroed = 0
    if hypersphere_compress and joint_solve and len(active_ids) >= 2:
        active_ids, w, b, n_hs_zeroed = _hypersphere_compress_readout_gaussian(
            F_tr, y_tr, active_ids, w, b, l2_reg, F_va, y_va, alpha, val_mode_used=val_mode_used,
        )

    return dict(
        active_ids=active_ids,
        weights=w,
        bias=float(b),
        n_layers=len(history),
        n_hypersphere_zeroed=int(n_hs_zeroed),
        val_mode_used=val_mode_used,
        stop_reason=stop_reason,
        history=history,
    )


def crystal_fluid_mdl_gate(
    crystal_val_logits: np.ndarray,
    fluid_val_logits: np.ndarray,
    y_val: np.ndarray,
    multiclass: bool = False,
    regression: bool = False,
    switch_overhead_bits: float = 1.0,
    alpha_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, object]:
    """1-bit Val-MDL Crystal vs. Crystal+Fluid switch (plus 4-bit quantized blend alpha).

    Supports binary log-loss (default), multiclass softmax (`multiclass=True`), and
    continuous Gaussian regression (`regression=True`). Activates Fluid blend iff validation
    MDL improves by strictly more than ``switch_overhead_bits + alpha_code_bits`` (5 bits total).
    """
    if regression:
        nll_fn = _nll_bits_gaussian
    elif multiclass:
        nll_fn = _nll_bits_multiclass
    else:
        nll_fn = _nll_bits_binary
    crys_bits = nll_fn(crystal_val_logits, y_val)
    best_bits = crys_bits
    best_alpha = 0.0
    for a in alpha_grid:
        blend = (1.0 - float(a)) * crystal_val_logits + float(a) * fluid_val_logits
        b = nll_fn(blend, y_val)
        if b < best_bits:
            best_bits = b
            best_alpha = float(a)
    alpha_bits = math.ceil(math.log2(max(2, len(alpha_grid))))
    net_gain = (crys_bits - best_bits) - (switch_overhead_bits + alpha_bits)
    use_fluid = bool(net_gain > 0.0 and best_alpha > 0.0)
    return dict(
        use_fluid=use_fluid,
        alpha=best_alpha if use_fluid else 0.0,
        crystal_val_bits=round(crys_bits, 2),
        blend_val_bits=round(best_bits, 2),
        net_val_mdl_gain_bits=round(net_gain, 2),
    )


def hypersphere_denoise_1edit(
    obs_counts: np.ndarray,
    null_counts: np.ndarray,
    is_separate_peak: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Conformal soft-thresholded 1-edit hypersphere subtraction ("pushing out noise").

    Unlike raw mean-hypersphere subtraction ``max(0, obs - mean(null))`` — which leaks
    rectified ``+sqrt(B_1)`` noise fluctuations in low-dimensional dense spaces — this
    operator subtracts the Feature-Keeper mean PLUS the exact conformal ``(1 - alpha)``
    upper noise-shell radius across the 1-edit hypersphere:
        ``denoised_m = max(0, (obs_m - bg_m) - tau_m)``.
    Any neighbor flagged in ``is_separate_peak`` (colliding separate local maximum) is
    also zeroed out so distinct motifs in crowded low-D spaces are never merged.
    """
    obs = np.asarray(obs_counts, dtype=np.float64).ravel()
    nulls = np.asarray(null_counts, dtype=np.float64)
    if nulls.ndim != 2 or nulls.shape[1] != len(obs):
        raise ValueError(f"null_counts must have shape (R, {len(obs)}), got {nulls.shape}")
    R, M = nulls.shape
    if M == 0:
        z = np.zeros(0, dtype=np.float64)
        return dict(
            denoised_counts=z, surviving_ids=[], tau_shell=z,
            n_zeroed=0, raw_mean_leaked_mass=0.0, denoised_mass=0.0,
        )

    bg_mean = np.mean(nulls, axis=0)
    bg_sd = np.maximum(np.std(nulls, axis=0), 1e-6)
    excess = obs - bg_mean

    # Standardized conformal max across the 1-edit hypersphere (handles heterogeneous bg rates)
    null_z = (nulls - bg_mean[None, :]) / bg_sd[None, :]
    null_max_z = np.max(null_z, axis=1)
    s_z = np.sort(null_max_z)
    q_idx = min(R - 1, max(0, int(math.ceil((R + 1) * (1.0 - alpha))) - 1))
    z_tau = max(0.0, float(s_z[q_idx]))
    tau_shell = z_tau * bg_sd

    denoised = np.maximum(0.0, excess - tau_shell)
    if is_separate_peak is not None:
        sep = np.asarray(is_separate_peak, dtype=bool).ravel()
        if len(sep) != M:
            raise ValueError(f"is_separate_peak length {len(sep)} != {M}")
        denoised = np.where(sep, 0.0, denoised)

    surviving = [int(i) for i in np.where(denoised > 0.0)[0]]
    raw_clamped = np.maximum(0.0, excess)
    return dict(
        denoised_counts=denoised,
        surviving_ids=surviving,
        tau_shell=tau_shell,
        z_tau=round(z_tau, 4),
        n_zeroed=int(M - len(surviving)),
        raw_mean_leaked_mass=round(float(np.sum(raw_clamped)), 4),
        denoised_mass=round(float(np.sum(denoised)), 4),
    )


def compress_feature_hypersphere(
    values: np.ndarray,
    null_values: Optional[np.ndarray] = None,
    se: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    mode: str = "l1_soft",
) -> Dict[str, object]:
    """Universal conformal hypersphere noise-push-out compressor for any extracted feature
    tensor (PWM log-odds matrix, Layer-Cake weight vector, or prototype deviation vector).

    - ``mode='l1_soft'`` (default): coordinate-wise soft-thresholding
      ``sign(v_i) * max(0, |v_i| - tau_i)`` — pushes noise flanks/weights to exact ``0.0``.
    - ``mode='l2_ball'``: isotropic L2-hypersphere block shrinkage
      ``max(0, 1 - tau / ||v||_2) * v``.
    """
    arr = np.asarray(values, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.ravel()
    D = len(flat)
    if D == 0:
        return dict(compressed=arr.copy(), nonzero_mask=np.zeros(orig_shape, dtype=bool),
                    n_zeroed=0, compression_ratio=1.0, tau=0.0)

    if null_values is not None:
        nv = np.asarray(null_values, dtype=np.float64).reshape(-1, D)
        R = nv.shape[0]
        q_idx = min(R - 1, max(0, int(math.ceil((R + 1) * (1.0 - alpha))) - 1))
        if mode == "l2_ball":
            norms = np.sort(np.linalg.norm(nv, axis=1))
            tau = float(norms[q_idx])
            v_norm = float(np.linalg.norm(flat))
            scale = max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0 else 0.0
            comp = flat * scale
        elif mode == "l1_soft":
            sd = np.maximum(np.std(nv, axis=0), 1e-8)
            max_abs_z = np.sort(np.max(np.abs(nv) / sd[None, :], axis=1))
            z_tau = float(max_abs_z[q_idx])
            tau_vec = z_tau * sd
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'l1_soft' or 'l2_ball'")
    elif se is not None:
        se_flat = np.asarray(se, dtype=np.float64).ravel()
        if len(se_flat) == 1:
            se_flat = np.full(D, float(se_flat[0]), dtype=np.float64)
        z_univ = math.sqrt(2.0 * math.log(max(2.0, float(D)) / max(alpha, 1e-6)))
        if mode == "l2_ball":
            tau = z_univ * float(np.linalg.norm(se_flat)) / math.sqrt(float(D))
            v_norm = float(np.linalg.norm(flat))
            scale = max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0 else 0.0
            comp = flat * scale
        elif mode == "l1_soft":
            tau_vec = z_univ * se_flat
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'l1_soft' or 'l2_ball'")
    else:
        raise ValueError("Must provide either `null_values` or `se` to calibrate the noise hypersphere.")

    comp_arr = comp.reshape(orig_shape)
    nz = np.abs(comp_arr) > 0.0
    n_zeroed = int(D - np.sum(nz))
    return dict(
        compressed=comp_arr,
        nonzero_mask=nz,
        n_zeroed=n_zeroed,
        n_nonzero=int(np.sum(nz)),
        compression_ratio=round(float(np.sum(nz)) / float(D), 4),
        tau=round(float(tau), 4),
    )
