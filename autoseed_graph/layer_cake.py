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
    seed: int = 0,
) -> Dict[str, object]:
    """Exact 1-step Fisher CMI (bits) + Rademacher wild-bootstrap sampling-error floor (binary)."""
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N, M = F.shape
    p = _sigmoid(np.asarray(logits, dtype=np.float64))
    r = y - p
    v = p * (1.0 - p)
    g = r @ F
    fish = (v @ (F * F)) + 1e-8
    cmi_bits = np.where(fish > 1e-6, (g * g) / (2.0 * fish) / math.log(2.0), 0.0)

    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    for k in range(len(null_max)):
        sgn = rng.choice(np.array([-1.0, 1.0]), size=N)
        gn = (r * sgn) @ F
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
    )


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
    seed: int = 0,
) -> Dict[str, object]:
    """Exact 1-step Fisher CMI (bits) + Rademacher wild-bootstrap floor (multiclass F: (N, M, C))."""
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    N, M, _ = F.shape
    ar = np.arange(N)
    p = _softmax(np.asarray(logits, dtype=np.float64))

    ef = np.einsum("nc,nmc->nm", p, F)
    ef2 = np.einsum("nc,nmc->nm", p, F * F)
    s_mat = F[ar, :, y] - ef
    g = np.sum(s_mat, axis=0)
    fish = np.sum(np.maximum(ef2 - ef * ef, 0.0), axis=0) + 1e-8
    cmi_bits = np.where(fish > 1e-6, (g * g) / (2.0 * fish) / math.log(2.0), 0.0)

    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    for k in range(len(null_max)):
        sgn = rng.choice(np.array([-1.0, 1.0]), size=(N, 1))
        gn = np.sum(s_mat * sgn, axis=0)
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
    seed: int = 0,
) -> Dict[str, object]:
    """Fits a clean Layer-Cake CMI model for binary classification/detection with:
    - Rademacher sampling-error floor + telescoping Kraft round tax ``log2(layer * (layer + 1))``
      conserving multi-round FWER across adaptive layers (``sum_l 1/(l*(l+1)) = 1``),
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

    return dict(
        active_ids=active_ids,
        weights=w,
        bias=float(b),
        n_layers=len(history),
        stop_reason=stop_reason,
        history=history,
    )


def crystal_fluid_mdl_gate(
    crystal_val_logits: np.ndarray,
    fluid_val_logits: np.ndarray,
    y_val: np.ndarray,
    multiclass: bool = False,
    switch_overhead_bits: float = 1.0,
    alpha_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, object]:
    """1-bit Val-MDL Crystal vs. Crystal+Fluid switch (plus 4-bit quantized blend alpha).

    Activates Fluid blend iff validation log-loss improves by strictly more than
    `switch_overhead_bits + alpha_code_bits` (5 bits total).
    """
    nll_fn = _nll_bits_multiclass if multiclass else _nll_bits_binary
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
