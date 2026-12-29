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


def _combine_threshold(
    floor_bits: float,
    costs: np.ndarray,
    round_tax_bits: float,
    threshold_mode: str,
) -> np.ndarray:
    """Combine Rademacher sampling floor, telescoping Kraft round tax, and rule description cost.

    - ``threshold_mode='additive'`` (default): ``(floor_bits + round_tax_bits) + costs``.
      Requires signal to exceed the calibrated noise floor *and* pay the rule bit cost.
    - ``threshold_mode='max'``: ``np.maximum(floor_bits + round_tax_bits, costs)``.
      Use only when ``rule_bits`` already subsumes the search-wide multiplicity floor.
    """
    eff_floor = float(floor_bits) + float(round_tax_bits)
    if threshold_mode == "additive":
        return eff_floor + costs
    if threshold_mode == "max":
        return np.maximum(eff_floor, costs)
    raise ValueError(f"Unknown threshold_mode={threshold_mode!r}; expected 'additive' or 'max'.")


def cmi_screen_binary(
    logits: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    active_set: Set[int],
    rule_bits: Optional[np.ndarray] = None,
    n_null: int = 39,
    alpha: float = 0.05,
    round_tax_bits: float = 0.0,
    threshold_mode: str = "additive",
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
    threshold_mode: str = "additive",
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
    return cand_ids, cand_w, cand_b, n_zeroed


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
    threshold_mode: str = "additive",
    null_mode: str = "model_score",
    hypersphere_compress: bool = True,
    seed: int = 0,
) -> Dict[str, object]:
    """Fits a clean Layer-Cake CMI model for binary classification/detection with:
    - Calibrated conditional score null (``null_mode='model_score'`` by default, avoiding
      small-``n_pos`` Rademacher leverage self-censorship) + telescoping Kraft round tax
      ``log2(layer * (layer + 1))`` conserving multi-round FWER (``sum_l 1/(l*(l+1)) = 1``),
    - Explicit additive threshold ``floor_bits + round_tax_bits + rule_bits`` (or ``'max'``),
    - Joint Back-Solve + explaining-away pruning, and
    - Strict validation stopping: rejects any layer that fails to improve held-out NLL by
      ``min_val_gain_bits`` (``val_tol_bits`` is accepted as a backwards-compatible alias).
    """
    if val_tol_bits is not None:
        min_val_gain_bits = float(val_tol_bits)
    if min_val_gain_bits < 0.0:
        raise ValueError(f"min_val_gain_bits must be >= 0.0, got {min_val_gain_bits}")

    F_tr = np.asarray(F_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    N_tr, M = F_tr.shape
    p0 = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
    b0 = math.log(p0 / (1.0 - p0))

    active_ids: List[int] = []
    w = np.zeros(0, dtype=np.float64)
    b = b0
    lg_tr = np.full(N_tr, b0, dtype=np.float64)
    best_va_bits = (
        _nll_bits_binary(np.full(len(y_va), b0), y_va)
        if (F_va is not None and y_va is not None)
        else math.inf
    )

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        round_tax = math.log2(layer * (layer + 1)) if use_kraft_round_tax else 0.0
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
        if F_va is not None and y_va is not None:
            lg_va_c = F_va[:, cand_ids] @ cand_w + cand_b
            va_bits = _nll_bits_binary(lg_va_c, y_va)
            # Strict improvement gate (fixed inverted sign!):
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
            F_tr, y_tr, active_ids, w, b, l2_reg, F_va, y_va, alpha,
        )

    return dict(
        active_ids=active_ids,
        weights=w,
        bias=float(b),
        n_layers=len(history),
        n_hypersphere_zeroed=int(n_hs_zeroed),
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
    threshold_mode: str = "additive",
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
        round_tax = math.log2(layer * (layer + 1)) if use_kraft_round_tax else 0.0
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
    threshold_mode: str = "additive",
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
    A = (Xc.T @ Xc) / float(N) + float(l2_reg) * np.eye(K, dtype=np.float64)
    w = np.linalg.solve(A, (Xc.T @ yc) / float(N))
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
    threshold_mode: str = "additive",
    n_null: int = 39,
    alpha: float = 0.05,
    hypersphere_compress: bool = True,
    seed: int = 0,
) -> Dict[str, object]:
    """Clean Layer-Cake CMI peeling for continuous Gaussian regression with exact residual-permutation
    conformal floor, telescoping Kraft round tax, Joint Ridge Back-Solve, and explaining-away pruning."""
    F_tr = np.asarray(F_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    N_tr, M = F_tr.shape
    b0 = float(np.mean(y_tr))

    active_ids: List[int] = []
    w = np.zeros(0, dtype=np.float64)
    b = b0
    pred_tr = np.full(N_tr, b0, dtype=np.float64)
    best_va_bits = _nll_bits_gaussian(np.full(len(y_va), b0), np.asarray(y_va, dtype=np.float64)) if F_va is not None else math.inf

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        round_tax = math.log2(float(layer * (layer + 1))) if use_kraft_round_tax else 0.0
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
        if F_va is not None and y_va is not None:
            pred_va_c = np.asarray(F_va, dtype=np.float64)[:, cand_ids] @ cand_w + cand_b
            va_bits = _nll_bits_gaussian(pred_va_c, np.asarray(y_va, dtype=np.float64))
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
            F_tr, y_tr, active_ids, w, b, l2_reg, F_va, y_va, alpha,
        )

    return dict(
        active_ids=active_ids,
        weights=w,
        bias=float(b),
        n_layers=len(history),
        n_hypersphere_zeroed=int(n_hs_zeroed),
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
