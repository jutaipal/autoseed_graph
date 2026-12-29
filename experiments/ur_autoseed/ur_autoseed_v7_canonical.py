#!/usr/bin/env python3
"""Ur-Autoseed v7 (Canonical): Clean Unified Library Architecture (ZERO Rube Goldberg!).

Directly composes the two canonical `autoseed_graph` library modules:
  1. `autoseed_graph.dyadic` — Hybrid Exchangeable Geometric Discovery:
     * `k=2` uses SE(2) Fiber-Permutation (`ag.permute_fibers`, 9 fiber-shell channels)
       where angular specificity dominates (14 raw / 4 het-sig vs 6 radial).
     * `k=3` uses Purely Radial dyadic shells (`ag.permuted_labels`, 3 radial shells)
       eliminating the 3^3 = 27x triangle bin-splitting penalty (10 het-sig vs 3 fiber).
     Both satisfy exact null exchangeability (`WormholeTheory.lean`) and exact Rot90 invariance (`r = 1.000`).
  2. `autoseed_graph.layer_cake` — Conformal Rademacher CMI Layer-Cake + Joint Back-Solve
     + Diversity Screen (`max_corr=0.85`) + Explaining-Away Pruning + 1-Bit Crystal/Fluid Val-MDL Gate.
  3. Val-Gated Proximal Prediction-Guided Shifting:
     Between Layer-Cake peels, gently shifts continuous `(mus, log_sigs, edge_mus_fiber, edge_mus_rad)`
     with proximal anchoring and strict Val-NLL checkpointing — fixing v6's blind 18-epoch Train
     over-shift (`cat85` 0.008 -> 0.072) so shifting can ONLY help and never overfit.

Zero Rube Goldberg gadgets: NO `super_proj` neural layer, NO craters, NO per-block `F.normalize`,
NO arbitrary 25% pruning, NO monolithic block soup.

Evaluated on the EXACT SAME locked zero-homology Oxford-IIIT Pet split (`Train=2480`, `Val=600`
unseen furry breeds, `Test=600` incl. `100` unseen Sphynx + `Rot90` OOD).
"""
import json
import math
import os
import sys
import time
import warnings

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from autoseed_graph.layer_cake import (
    _solve_binary_logistic,
    cmi_screen_binary,
    crystal_fluid_mdl_gate,
    layer_cake_fit_binary,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ur_autoseed_v4_pure_geom_rootsift import (
    DEVICE, SEED, OUT_DIR, eval_probs, load_exact_same_split,
    measure_rot90_invariance, set_seed, sigmoid,
)
from ur_autoseed_v6_fiber_layer_cake import (
    INIT_FIBER_EDGES, CenteredCurveletFiberFrontend,
)

warnings.filterwarnings("ignore")

INIT_RADIAL_EDGES = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)


def discover_hybrid_dyadic_pools(coords, labels_list, thetas_list, r0, seed=SEED):
    """Canonical hybrid geometric discovery using `autoseed_graph.dyadic`:
      - k=2: SE(2) Fiber-Permutation (`ag.permute_fibers`, 9 fiber-shell labels 1..9)
      - k=3: Purely Radial (`ag.permuted_labels`, 3 pure radial shell labels 1..3)
    Also returns observed keys for matched random controls on the exact same graphs.
    """
    G_fiber = [
        ag.dyadic_shell_graph(
            coords, labs, shells=(1.0, 2.0, 4.0), r0=r0, k_per_shell=2,
            band=0.45, frames=th, angle_bins=3, axial=True,
        )
        for labs, th in zip(labels_list, thetas_list)
    ]
    G_radial = [
        ag.dyadic_shell_graph(
            coords, labs, shells=(1.0, 2.0, 4.0), r0=r0, k_per_shell=2, band=0.45,
        )
        for labs in labels_list
    ]

    r_k2 = ag.screen_dyadic_motifs(
        G_fiber, k=2, n_null=39, alpha=0.05, min_count=4,
        local_edge_labels=(1, 2, 3), strata_cuts=(16,), seed=seed,
    )
    r_k3 = ag.screen_dyadic_motifs(
        G_radial, k=3, n_null=39, alpha=0.05, min_count=4,
        local_edge_labels=(1,), strata_cuts=(16,), seed=seed,
    )

    def _collect_pool(res, local_edges, cap):
        het_sig = [x["key"] for x in res["selected_non_homotypic"]]
        peaks = [
            x["key"] for x in sorted(res["peaks"], key=lambda z: -z["excess"])
            if x["excess"] > 0 and not ag.is_homotypic_local(x["key"], local_edge_labels=local_edges)
        ]
        sh = [
            x["key"] for x in sorted(res["shoulders"], key=lambda z: -z["residual"])
            if x["residual"] > 0 and not ag.is_homotypic_local(x["key"], local_edge_labels=local_edges)
        ]
        return list(dict.fromkeys(het_sig + peaks[:cap] + sh[:25]))[:cap]

    as_k2 = _collect_pool(r_k2, (1, 2, 3), cap=64)
    as_k3 = _collect_pool(r_k3, (1,), cap=64)

    def _observed_keys(graphs, k):
        U = nx.DiGraph()
        offset = 0
        for G in graphs:
            for u, d in G.nodes(data=True):
                U.add_node(u + offset, label=d["label"])
            for u, v, d in G.edges(data=True):
                U.add_edge(u + offset, v + offset, shell=d["shell"])
            offset += G.number_of_nodes()
        c, _ = fm.count_fragments(U, k=k, label="label", edge_label="shell", min_count=4)
        return list(c.keys())

    obs_k2 = _observed_keys(G_fiber, 2)
    obs_k3 = _observed_keys(G_radial, 3)

    diag = {
        "k2_fiber_SE2": {
            "null_mode": r_k2["null_mode"],
            "raw_sig": len(r_k2["selected"]),
            "homotypic": r_k2["n_homotypic_filtered"],
            "het_gapped_sig": len(r_k2["selected_non_homotypic"]),
            "pool_size": len(as_k2),
        },
        "k3_pure_radial": {
            "null_mode": r_k3["null_mode"],
            "raw_sig": len(r_k3["selected"]),
            "homotypic": r_k3["n_homotypic_filtered"],
            "het_gapped_sig": len(r_k3["selected_non_homotypic"]),
            "pool_size": len(as_k3),
        },
    }
    return diag, (as_k2, as_k3), (obs_k2, obs_k3)


class CanonicalHybridCrystalModule(nn.Module):
    """Clean differentiable alphabet with hybrid geometry:
      - k=1: prototype peak mean + max (2*V)
      - k=2: 9-channel SE(2) fiber-shell Soft Graph-PWM
      - k=3: 3-channel Purely Radial dyadic Soft Graph-PWM (NO 27x angular bin-splitting!)
      - Separate Fluid tensor: 1st-order L1 continuous Fisher Vector (V*D)
    Exact Rot90 invariance (r = 1.000), zero Rube Goldberg layers.
    """
    def __init__(self, init_mus, init_log_sigs, keys_k2, keys_k3):
        super().__init__()
        V, D = init_mus.shape
        self.V, self.D = V, D
        self.register_buffer("init_mus_buf", torch.from_numpy(init_mus.astype(np.float32)))
        self.register_buffer("init_efiber_buf", torch.from_numpy(INIT_FIBER_EDGES.copy()))
        self.register_buffer("init_erad_buf", torch.from_numpy(INIT_RADIAL_EDGES.copy()))

        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))

        self.edge_mus_fiber = nn.Parameter(torch.from_numpy(INIT_FIBER_EDGES.copy()))
        self.edge_log_sigs_fiber = nn.Parameter(torch.full((9, 2), math.log(0.40), dtype=torch.float32))

        self.edge_mus_rad = nn.Parameter(torch.from_numpy(INIT_RADIAL_EDGES.copy()))
        self.edge_log_sigs_rad = nn.Parameter(torch.full((3, 1), math.log(0.42), dtype=torch.float32))

        self.n_k2 = len(keys_k2)
        self.n_k3 = len(keys_k3)
        self.register_buffer("k2_c0", torch.tensor([k[0][0] for k in keys_k2], dtype=torch.long))
        self.register_buffer("k2_c1", torch.tensor([k[0][1] for k in keys_k2], dtype=torch.long))
        self.register_buffer("k2_e01", torch.tensor([k[1][1] for k in keys_k2], dtype=torch.long))
        self.register_buffer("k2_e10", torch.tensor([k[1][2] for k in keys_k2], dtype=torch.long))

        self.register_buffer("k3_c0", torch.tensor([k[0][0] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_c1", torch.tensor([k[0][1] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_c2", torch.tensor([k[0][2] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e01", torch.tensor([k[1][1] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e02", torch.tensor([k[1][2] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e10", torch.tensor([k[1][3] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e12", torch.tensor([k[1][5] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e20", torch.tensor([k[1][6] for k in keys_k3], dtype=torch.long))
        self.register_buffer("k3_e21", torch.tensor([k[1][7] for k in keys_k3], dtype=torch.long))

    def compute_crystal_and_fluid(self, X_desc, pair_geom, reach_t):
        B, K, D = X_desc.shape
        sigs = torch.exp(self.log_sigs.clamp(-1.3, 1.3))
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)
        ndiff = diff / sigs.unsqueeze(0).unsqueeze(0)
        log_k = -0.5 * (ndiff * ndiff).sum(dim=-1)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)
        peak = torch.exp((log_k / D).clamp(-10.0, 0.0))

        eye_off = (1.0 - torch.eye(K, device=X_desc.device))[None, :, :, None].expand(B, K, K, 1)

        # k=2: 9-channel SE(2) fiber-shell RBF tensor W_fib
        ed_f = pair_geom.unsqueeze(3) - self.edge_mus_fiber[None, None, None, :, :]
        ei_f = torch.exp(-2.0 * self.edge_log_sigs_fiber.clamp(-1.4, 1.0))[None, None, None, :, :]
        W_f = torch.exp(-0.5 * (ed_f * ed_f * ei_f).sum(dim=-1)) * reach_t[None, :, :, None]
        Wf_all = torch.cat([eye_off, W_f], dim=-1)
        Wf_T = Wf_all.transpose(1, 2)

        # k=3: 3-channel Purely Radial dyadic RBF tensor W_rad (log2(r/r0) only)
        log_r = pair_geom[..., 0:1]  # (B, K, K, 1)
        ed_r = log_r.unsqueeze(3) - self.edge_mus_rad[None, None, None, :, :]
        ei_r = torch.exp(-2.0 * self.edge_log_sigs_rad.clamp(-1.4, 1.0))[None, None, None, :, :]
        W_r = torch.exp(-0.5 * (ed_r * ed_r * ei_r).sum(dim=-1)) * reach_t[None, :, :, None]
        Wr_all = torch.cat([eye_off, W_r], dim=-1)
        Wr_T = Wr_all.transpose(1, 2)

        f_k1p = torch.cat([peak.mean(dim=1), peak.max(dim=1).values], dim=1)  # (B, 2*V)

        A_k2 = Wf_all[:, :, :, self.k2_e01] * Wf_T[:, :, :, self.k2_e10]
        sc_k2 = torch.einsum("bim,bijm,bjm->bm", gamma[:, :, self.k2_c0], A_k2, gamma[:, :, self.k2_c1]) / float(K)
        f_k2 = torch.sqrt(sc_k2.clamp(min=0.0) + 1e-6)

        k3_chunks = []
        for s in range(0, self.n_k3, 32):
            e = min(s + 32, self.n_k3)
            A01 = Wr_all[:, :, :, self.k3_e01[s:e]] * Wr_T[:, :, :, self.k3_e10[s:e]]
            A12 = Wr_all[:, :, :, self.k3_e12[s:e]] * Wr_T[:, :, :, self.k3_e21[s:e]]
            A02 = Wr_all[:, :, :, self.k3_e02[s:e]] * Wr_T[:, :, :, self.k3_e20[s:e]]
            g0 = gamma[:, :, self.k3_c0[s:e]]
            g1 = gamma[:, :, self.k3_c1[s:e]]
            g2 = gamma[:, :, self.k3_c2[s:e]]
            P01 = (g0[:, :, None, :] * A01 * g1[:, None, :, :]).permute(0, 3, 1, 2)
            P12 = (A12 * g2[:, None, :, :]).permute(0, 3, 1, 2)
            sc = (torch.matmul(P01, P12) * A02.permute(0, 3, 1, 2)).sum(dim=(2, 3)) / float(K * K)
            k3_chunks.append(sc)
        f_k3 = torch.sqrt(torch.cat(k3_chunks, dim=1).clamp(min=0.0) + 1e-6)

        crystal = torch.cat([f_k1p, f_k2, f_k3], dim=1)

        res1 = (gamma.unsqueeze(-1) * diff).mean(dim=1).reshape(B, -1)
        fluid = torch.sign(res1) * torch.sqrt(res1.abs() + 1e-6)
        return crystal, fluid


@torch.no_grad()
def extract_crystal_fluid(mod, D_arr, P_arr, reach_t, batch=128):
    mod.eval()
    cs, fs = [], []
    for i in range(0, len(D_arr), batch):
        xd = torch.from_numpy(D_arr[i:i+batch]).to(DEVICE)
        pg = torch.from_numpy(P_arr[i:i+batch]).to(DEVICE)
        c, f = mod.compute_crystal_and_fluid(xd, pg, reach_t)
        cs.append(c.cpu().numpy())
        fs.append(f.cpu().numpy())
    return np.concatenate(cs, axis=0).astype(np.float64), np.concatenate(fs, axis=0).astype(np.float64)


def val_gated_proximal_shift(
    mod, active_ids, w_init, b_init, mean_tr, std_tr,
    D_tr, P_tr, y_tr, D_va, P_va, y_va, reach_t,
    l2_reg=0.08, steps=12, eval_every=3, lr=5e-3, anchor_lam=0.15,
):
    """Prediction-Guided Shifting with proximal anchoring AND strict Val-NLL checkpointing:
    Can ONLY accept an alphabet shift if it strictly improves held-out Val NLL after convex re-solve!
    """
    best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
    C_tr0, _ = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
    C_va0, _ = extract_crystal_fluid(mod, D_va, P_va, reach_t)
    sc0 = StandardScaler().fit(C_tr0)
    C_tr0_s, C_va0_s = sc0.transform(C_tr0), sc0.transform(C_va0)
    best_w, best_b = w_init.copy(), float(b_init)
    best_va_nll = float(log_loss(y_va, np.clip(sigmoid(C_va0_s[:, active_ids] @ best_w + best_b), 1e-6, 1 - 1e-6)))
    improved = False

    w_param = nn.Parameter(torch.tensor(w_init, dtype=torch.float32, device=DEVICE))
    b_param = nn.Parameter(torch.tensor(b_init, dtype=torch.float32, device=DEVICE))
    idx_t = torch.tensor(active_ids, dtype=torch.long, device=DEVICE)
    mu_t = torch.tensor(mean_tr[active_ids], dtype=torch.float32, device=DEVICE)
    sd_t = torch.tensor(std_tr[active_ids], dtype=torch.float32, device=DEVICE)

    alpha_params = [
        mod.mus, mod.log_sigs,
        mod.edge_mus_fiber, mod.edge_log_sigs_fiber,
        mod.edge_mus_rad, mod.edge_log_sigs_rad,
    ]
    opt = torch.optim.AdamW([
        {"params": [w_param, b_param], "lr": lr * 1.5, "weight_decay": 0.0},
        {"params": alpha_params, "lr": lr, "weight_decay": 1e-4},
    ])

    N = len(y_tr)
    rng = np.random.default_rng(SEED + 31 * len(active_ids))
    for ep in range(1, steps + 1):
        mod.train()
        perm = rng.permutation(N)
        for s in range(0, N, 256):
            bi = perm[s:s+256]
            xb = torch.from_numpy(D_tr[bi]).to(DEVICE)
            pb = torch.from_numpy(P_tr[bi]).to(DEVICE)
            yb = torch.from_numpy(y_tr[bi].astype(np.float32)).to(DEVICE)
            opt.zero_grad()
            c_all, _ = mod.compute_crystal_and_fluid(xb, pb, reach_t)
            c_act = (c_all[:, idx_t] - mu_t[None, :]) / sd_t[None, :]
            lg = c_act @ w_param + b_param
            loss = (
                F.binary_cross_entropy_with_logits(lg, yb)
                + 0.5 * l2_reg * (w_param * w_param).sum()
                + anchor_lam * ((mod.mus - mod.init_mus_buf) ** 2).mean()
                + anchor_lam * ((mod.edge_mus_fiber - mod.init_efiber_buf) ** 2).mean()
                + anchor_lam * ((mod.edge_mus_rad - mod.init_erad_buf) ** 2).mean()
            )
            loss.backward()
            opt.step()

        if ep % eval_every == 0:
            C_tr_c, _ = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
            C_va_c, _ = extract_crystal_fluid(mod, D_va, P_va, reach_t)
            sc_c = StandardScaler().fit(C_tr_c)
            w_c, b_c = _solve_binary_logistic(sc_c.transform(C_tr_c), y_tr, active_ids, l2_reg=l2_reg)
            va_nll_c = float(log_loss(
                y_va, np.clip(sigmoid(sc_c.transform(C_va_c)[:, active_ids] @ w_c + b_c), 1e-6, 1 - 1e-6)
            ))
            if va_nll_c < best_va_nll - 2e-4:
                best_va_nll = va_nll_c
                best_w, best_b = w_c.copy(), float(b_c)
                best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
                improved = True

    mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    mod.eval()
    return best_w, best_b, best_va_nll, improved


def run_canonical_layer_cake(
    tag, init_mus, init_log_sigs, keys_k2, keys_k3,
    D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
    interleave_shift=False, max_layers=8, per_layer_k=6, max_corr=0.85, l2_reg=0.08,
):
    set_seed(SEED)
    mod = CanonicalHybridCrystalModule(init_mus, init_log_sigs, keys_k2, keys_k3).to(DEVICE)

    if not interleave_shift:
        # Directly call the canonical `autoseed_graph.layer_cake.layer_cake_fit_binary`!
        C_tr_r, FL_tr = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
        C_va_r, FL_va = extract_crystal_fluid(mod, D_va, P_va, reach_t)
        C_te_r, FL_te = extract_crystal_fluid(mod, D_te, P_te, reach_t)
        C_rot_r, FL_rot = extract_crystal_fluid(mod, D_rot, P_rot, reach_t)
        sc = StandardScaler().fit(C_tr_r)
        C_tr, C_va, C_te, C_rot = sc.transform(C_tr_r), sc.transform(C_va_r), sc.transform(C_te_r), sc.transform(C_rot_r)

        fit = layer_cake_fit_binary(
            C_tr, y_tr, F_va=C_va, y_va=y_va,
            max_layers=max_layers, per_layer_k=per_layer_k,
            joint_solve=True, prune_tol=0.015, max_corr=max_corr,
            l2_reg=l2_reg, val_tol_bits=0.5, n_null=39, alpha=0.05, seed=SEED,
        )
        active_ids, w, b = fit["active_ids"], fit["weights"], fit["bias"]
        history, stop_reason = fit["history"], fit["stop_reason"]
        shifts_accepted = 0
    else:
        # Interleaved Layer-Cake using exact `cmi_screen_binary` + Val-Gated Proximal Shifting!
        p0 = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
        b = math.log(p0 / (1.0 - p0))
        active_ids = []
        w = np.zeros(0, dtype=np.float64)
        best_va_nll = float(log_loss(y_va, sigmoid(np.full(len(y_va), b))))
        best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
        best_pack = (list(active_ids), w.copy(), float(b))
        history = []
        stop_reason = "max_layers_reached"
        shifts_accepted = 0

        for layer in range(1, max_layers + 1):
            C_tr_r, _ = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
            C_va_r, _ = extract_crystal_fluid(mod, D_va, P_va, reach_t)
            sc = StandardScaler().fit(C_tr_r)
            C_tr, C_va = sc.transform(C_tr_r), sc.transform(C_va_r)

            lg_tr = (C_tr[:, active_ids] @ w + b) if active_ids else np.full(len(y_tr), b)
            kraft_tax = np.full(C_tr.shape[1], math.log2(float(layer * (layer + 1))), dtype=np.float64)
            scr = cmi_screen_binary(
                lg_tr, C_tr, y_tr, set(active_ids),
                rule_bits=None, n_null=39, alpha=0.05, seed=SEED + 97 * layer,
            )
            total_floor = float(scr["floor_bits"]) + float(kraft_tax[0])
            net = scr["cmi_bits"] - total_floor
            if active_ids:
                net[active_ids] = -1e18

            picked = []
            for idx in np.argsort(-net):
                idx = int(idx)
                if idx in active_ids or net[idx] <= 0.0:
                    break
                if picked and max_corr < 1.0:
                    xc = C_tr[:, idx]
                    xc = xc - xc.mean()
                    nc = float(np.linalg.norm(xc)) + 1e-12
                    P = C_tr[:, picked] - C_tr[:, picked].mean(axis=0, keepdims=True)
                    np_ = np.linalg.norm(P, axis=0) + 1e-12
                    if float(np.max(np.abs((P.T @ xc) / (np_ * nc)))) > max_corr:
                        continue
                picked.append(idx)
                if len(picked) >= per_layer_k:
                    break

            if not picked:
                stop_reason = f"cmi_sampling_floor_at_layer_{layer}"
                break

            cand_ids = active_ids + picked
            cand_w, cand_b = _solve_binary_logistic(C_tr, y_tr, cand_ids, l2_reg=l2_reg)

            n_pruned = 0
            if len(cand_ids) > per_layer_k:
                keep = [j for j in range(len(cand_ids)) if abs(cand_w[j]) >= 0.015]
                n_pruned = len(cand_ids) - len(keep)
                if n_pruned > 0 and len(keep) >= 4:
                    cand_ids = [cand_ids[j] for j in keep]
                    cand_w, cand_b = _solve_binary_logistic(C_tr, y_tr, cand_ids, l2_reg=l2_reg)

            # Val-Gated Proximal Shift (strictly guaranteed not to worsen Val NLL!)
            cand_w, cand_b, va_nll, shifted = val_gated_proximal_shift(
                mod, cand_ids, cand_w, cand_b, sc.mean_, sc.scale_,
                D_tr, P_tr, y_tr, D_va, P_va, y_va, reach_t,
                l2_reg=l2_reg, steps=12, eval_every=3, lr=5e-3, anchor_lam=0.15,
            )
            if shifted:
                shifts_accepted += 1

            C_tr_r2, _ = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
            C_va_r2, _ = extract_crystal_fluid(mod, D_va, P_va, reach_t)
            sc2 = StandardScaler().fit(C_tr_r2)
            z_va_c = sc2.transform(C_va_r2)[:, cand_ids] @ cand_w + cand_b
            va_auc = float(roc_auc_score(y_va, sigmoid(z_va_c)))

            history.append({
                "layer": layer,
                "n_active": len(cand_ids),
                "n_pruned": n_pruned,
                "shifted": bool(shifted),
                "top_cmi_bits": round(float(scr["cmi_bits"][picked[0]]), 2),
                "floor_bits": round(total_floor, 2),
                "val_auc": round(va_auc, 4),
                "val_nll": round(va_nll, 4),
            })

            if va_nll < best_va_nll - 1e-4:
                best_va_nll = va_nll
                active_ids, w, b = cand_ids, cand_w, cand_b
                best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
                best_pack = (list(active_ids), w.copy(), float(b))
            else:
                stop_reason = f"val_mdl_floor_at_layer_{layer}"
                break

        mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        active_ids, w, b = best_pack
        C_tr_r, FL_tr = extract_crystal_fluid(mod, D_tr, P_tr, reach_t)
        C_va_r, FL_va = extract_crystal_fluid(mod, D_va, P_va, reach_t)
        C_te_r, FL_te = extract_crystal_fluid(mod, D_te, P_te, reach_t)
        C_rot_r, FL_rot = extract_crystal_fluid(mod, D_rot, P_rot, reach_t)
        sc = StandardScaler().fit(C_tr_r)
        C_tr, C_va, C_te, C_rot = sc.transform(C_tr_r), sc.transform(C_va_r), sc.transform(C_te_r), sc.transform(C_rot_r)

    z_tr = C_tr[:, active_ids] @ w + b
    z_va = C_va[:, active_ids] @ w + b
    z_te = C_te[:, active_ids] @ w + b
    z_rot = C_rot[:, active_ids] @ w + b

    n_k1p = 2 * mod.V
    fams = {
        "k1_peaks": sum(1 for i in active_ids if i < n_k1p),
        "k2_fiber": sum(1 for i in active_ids if n_k1p <= i < n_k1p + mod.n_k2),
        "k3_radial": sum(1 for i in active_ids if i >= n_k1p + mod.n_k2),
    }

    metrics = {
        "n_layers": len(history),
        "shifts_accepted": shifts_accepted,
        "stop_reason": stop_reason,
        "n_readout_params": int(len(active_ids) + 1),
        "selected_families": fams,
        "val": eval_probs(y_va, sigmoid(z_va)),
        "test_clean": eval_probs(y_te, sigmoid(z_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(z_rot)),
        "rot90_logit_r": round(float(np.corrcoef(z_te, z_rot)[0, 1]), 4),
        "layer_history": history,
    }
    print(
        f"  {tag:44s} (L={metrics['n_layers']}, sh={shifts_accepted}, p={metrics['n_readout_params']:3d}, {fams}) | "
        f"Val={metrics['val']['auc']:.4f} (nll={metrics['val']['nll']:.4f}) | "
        f"Test={metrics['test_clean']['auc']:.4f} (Sph={metrics['test_clean']['sphynx_recall']:.3f}, cat85={metrics['test_clean']['cat85']:.3f}) | "
        f"Rot90={metrics['test_rot90']['auc']:.4f} (r={metrics['rot90_logit_r']:.3f}) [{stop_reason}]"
    )
    return metrics, (z_tr, z_va, z_te, z_rot), (FL_tr, FL_va, FL_te, FL_rot)


def evaluate_1bit_crystal_fluid(tag, z_crys_tuple, FL_tuple, y_tr, y_va, y_te, br_te):
    """Uses `autoseed_graph.layer_cake.crystal_fluid_mdl_gate` (1-bit switch + 4-bit quantized
    blend alpha, charging full 5-bit header on Val!) between sparse Crystal and dense L2 Fluid."""
    z_tr_c, z_va_c, z_te_c, z_rot_c = z_crys_tuple
    FL_tr, FL_va, FL_te, FL_rot = FL_tuple

    sc_f = StandardScaler().fit(FL_tr)
    X_tr, X_va, X_te, X_rot = sc_f.transform(FL_tr), sc_f.transform(FL_va), sc_f.transform(FL_te), sc_f.transform(FL_rot)

    best_c, best_va_nl, best_lr = None, 1e9, None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        lr = LogisticRegression(C=C, max_iter=1000).fit(X_tr, y_tr)
        nl = float(log_loss(y_va, lr.predict_proba(X_va)[:, 1]))
        if nl < best_va_nl:
            best_va_nl, best_c, best_lr = nl, C, lr

    zf_va = best_lr.decision_function(X_va)
    zf_te = best_lr.decision_function(X_te)
    zf_rot = best_lr.decision_function(X_rot)

    gate = crystal_fluid_mdl_gate(z_va_c, zf_va, y_va, multiclass=False, switch_overhead_bits=1.0)
    a = float(gate["alpha"])
    zh_va = (1.0 - a) * z_va_c + a * zf_va
    zh_te = (1.0 - a) * z_te_c + a * zf_te
    zh_rot = (1.0 - a) * z_rot_c + a * zf_rot

    fluid_only = {
        "best_C": best_c,
        "n_readout_params": int(X_tr.shape[1] + 1),
        "val": eval_probs(y_va, sigmoid(zf_va)),
        "test_clean": eval_probs(y_te, sigmoid(zf_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(zf_rot)),
        "rot90_logit_r": round(float(np.corrcoef(zf_te, zf_rot)[0, 1]), 4),
    }
    hybrid = {
        "best_C": best_c,
        "gate": gate,
        "n_fluid_params": int(X_tr.shape[1] + 1),
        "val": eval_probs(y_va, sigmoid(zh_va)),
        "test_clean": eval_probs(y_te, sigmoid(zh_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(zh_rot)),
        "rot90_logit_r": round(float(np.corrcoef(zh_te, zh_rot)[0, 1]), 4),
    }
    print(
        f"  {tag + ' (Fluid-Only)':44s} (C={best_c:<5}) | Val={fluid_only['val']['auc']:.4f} | "
        f"Test={fluid_only['test_clean']['auc']:.4f} (Sph={fluid_only['test_clean']['sphynx_recall']:.3f}, cat85={fluid_only['test_clean']['cat85']:.3f}) | "
        f"Rot90={fluid_only['test_rot90']['auc']:.4f} (r={fluid_only['rot90_logit_r']:.3f})"
    )
    print(
        f"  {tag + ' (1-Bit Crystal+Fluid)':44s} (on={gate['use_fluid']}, a={a:.1f}, dB={gate['net_val_mdl_gain_bits']:+5.1f}b) | "
        f"Val={hybrid['val']['auc']:.4f} | Test={hybrid['test_clean']['auc']:.4f} "
        f"(Sph={hybrid['test_clean']['sphynx_recall']:.3f}, cat85={hybrid['test_clean']['cat85']:.3f}) | "
        f"Rot90={hybrid['test_rot90']['auc']:.4f} (r={hybrid['rot90_logit_r']:.3f})"
    )
    return fluid_only, hybrid


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | UR-AUTOSEED v7 CANONICAL (`autoseed_graph.dyadic` Hybrid k=2 Fiber + k=3 Radial + `autoseed_graph.layer_cake`)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = CenteredCurveletFiberFrontend(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    D_tr, th_tr, P_tr, coords, r0, reach = fe.extract(X_tr, grid_n=8)
    D_va, th_va, P_va, _, _, _ = fe.extract(X_va, grid_n=8)
    D_te, th_te, P_te, _, _, _ = fe.extract(X_te, grid_n=8)
    D_rot, th_rot, P_rot, _, _, _ = fe.extract(X_rot, grid_n=8)

    N_tr, K, D_dim = D_tr.shape
    sc = StandardScaler().fit(D_tr.reshape(-1, D_dim))
    D_tr = sc.transform(D_tr.reshape(-1, D_dim)).reshape(N_tr, K, D_dim).astype(np.float32)
    D_va = sc.transform(D_va.reshape(-1, D_dim)).reshape(len(D_va), K, D_dim).astype(np.float32)
    D_te = sc.transform(D_te.reshape(-1, D_dim)).reshape(len(D_te), K, D_dim).astype(np.float32)
    D_rot = sc.transform(D_rot.reshape(-1, D_dim)).reshape(len(D_rot), K, D_dim).astype(np.float32)
    rot90_cos = measure_rot90_invariance(D_te, D_rot, grid_n=8)
    reach_t = torch.from_numpy(reach).to(DEVICE)

    V = 12
    rng = np.random.default_rng(SEED)
    flat_tr = D_tr.reshape(-1, D_dim)
    sub = flat_tr[rng.choice(len(flat_tr), size=45000, replace=False)]
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-2, random_state=SEED).fit(sub)
    init_mus = gmm.means_.astype(np.float32)
    init_log_sigs = (0.5 * np.log(gmm.covariances_ + 1e-4)).astype(np.float32)
    print(f"1. Centered Curvelet+Color+Fiber (29D, Rot90 cos={rot90_cos:.4f}) + GMM(V={V}) done in {time.time()-t1:.1f}s")

    print("2. Canonical Hybrid Exchangeable Discovery (k=2 SE(2) Fiber + k=3 Pure Radial)...")
    t2 = time.time()
    disc_idx = rng.choice(N_tr, size=180, replace=False)
    disc_labs = [gmm.predict(D_tr[i]) for i in disc_idx]
    disc_ths = [th_tr[i] for i in disc_idx]
    diag, (as_k2, as_k3), (obs_k2, obs_k3) = discover_hybrid_dyadic_pools(coords, disc_labs, disc_ths, r0=r0, seed=SEED)
    print(f"   k=2 SE(2) Fiber : {diag['k2_fiber_SE2']}")
    print(f"   k=3 Pure Radial : {diag['k3_pure_radial']}  (finished in {time.time()-t2:.1f}s)")

    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [obs_k2[i] for i in rng_ctrl.choice(len(obs_k2), size=len(as_k2), replace=False)]
    rand_k3 = [obs_k3[i] for i in rng_ctrl.choice(len(obs_k3), size=len(as_k3), replace=False)]

    print("\n3. CANONICAL UR-AUTOSEED v7 ABLATIONS (Zero Rube Goldberg)...")
    results = {}

    # 3a. Pure Frozen Hybrid k=2+k=3 ONLY vs Matched Random
    for tag_k, k2_u, k3_u in [
        ("V7_M1_Frozen_HybridAutoseed_k2k3", as_k2, as_k3),
        ("V7_R1_Frozen_RandomHybrid_k2k3", rand_k2, rand_k3),
    ]:
        mod_f = CanonicalHybridCrystalModule(init_mus, init_log_sigs, k2_u, k3_u).to(DEVICE)
        C_tr_r, _ = extract_crystal_fluid(mod_f, D_tr, P_tr, reach_t)
        C_va_r, _ = extract_crystal_fluid(mod_f, D_va, P_va, reach_t)
        C_te_r, _ = extract_crystal_fluid(mod_f, D_te, P_te, reach_t)
        C_rot_r, _ = extract_crystal_fluid(mod_f, D_rot, P_rot, reach_t)
        sl = slice(2 * V, C_tr_r.shape[1])
        sc_k = StandardScaler().fit(C_tr_r[:, sl])
        X_tr_k, X_va_k, X_te_k, X_rot_k = sc_k.transform(C_tr_r[:, sl]), sc_k.transform(C_va_r[:, sl]), sc_k.transform(C_te_r[:, sl]), sc_k.transform(C_rot_r[:, sl])
        w_k, b_k = _solve_binary_logistic(X_tr_k, y_tr, list(range(X_tr_k.shape[1])), l2_reg=0.1)
        z_va_k, z_te_k, z_rot_k = X_va_k @ w_k + b_k, X_te_k @ w_k + b_k, X_rot_k @ w_k + b_k
        results[tag_k] = {
            "n_readout_params": int(len(w_k) + 1),
            "val": eval_probs(y_va, sigmoid(z_va_k)),
            "test_clean": eval_probs(y_te, sigmoid(z_te_k), br_te),
            "test_rot90": eval_probs(y_te, sigmoid(z_rot_k)),
            "rot90_logit_r": round(float(np.corrcoef(z_te_k, z_rot_k)[0, 1]), 4),
        }
        m = results[tag_k]
        print(
            f"  {tag_k:44s} (p={m['n_readout_params']:3d}) | Val={m['val']['auc']:.4f} | "
            f"Test={m['test_clean']['auc']:.4f} (Sph={m['test_clean']['sphynx_recall']:.3f}, cat85={m['test_clean']['cat85']:.3f}) | "
            f"Rot90={m['test_rot90']['auc']:.4f} (r={m['rot90_logit_r']:.3f})"
        )

    # 3b. Frozen Canonical Layer-Cake (`autoseed_graph.layer_cake.layer_cake_fit_binary`)
    results["V7_M2_Frozen_LayerCake"], z_m2, fl_m2 = run_canonical_layer_cake(
        "V7_M2_Frozen_LayerCake", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_shift=False,
    )
    results["V7_R2_Frozen_Random_LayerCake"], z_r2, fl_r2 = run_canonical_layer_cake(
        "V7_R2_Frozen_Random_LayerCake", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_shift=False,
    )

    # 3c. Val-Gated Interleaved Prediction-Guided Layer-Cake vs Matched Random
    results["V7_M3_Interleaved_ValGated_LayerCake"], z_m3, fl_m3 = run_canonical_layer_cake(
        "V7_M3_Interleaved_ValGated_LayerCake", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_shift=True,
    )
    results["V7_R3_Interleaved_Random_Ctrl"], z_r3, fl_r3 = run_canonical_layer_cake(
        "V7_R3_Interleaved_Random_Ctrl", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_shift=True,
    )

    # 4. Canonical 1-Bit Crystal + Fluid Val-MDL Switch (`autoseed_graph.layer_cake.crystal_fluid_mdl_gate`)
    print("\n4. CANONICAL 1-BIT CRYSTAL + FLUID VAL-MDL GATE (`crystal_fluid_mdl_gate`)...")
    results["V7_M4f_Fluid_Only"], results["V7_M4f_1Bit_FrozenCrysPlusFluid"] = evaluate_1bit_crystal_fluid(
        "V7_M4f_Frozen", z_m2, fl_m2, y_tr, y_va, y_te, br_te,
    )
    results["V7_M4i_Fluid_Only"], results["V7_M4i_1Bit_InterleavedCrysPlusFluid"] = evaluate_1bit_crystal_fluid(
        "V7_M4i_Interleaved", z_m3, fl_m3, y_tr, y_va, y_te, br_te,
    )
    _, results["V7_R4_1Bit_RandomCrysPlusFluid"] = evaluate_1bit_crystal_fluid(
        "V7_R4_Random", z_r3, fl_r3, y_tr, y_va, y_te, br_te,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "frontend": {"dim": 29, "rot90_node_cosine_invariance": round(rot90_cos, 4), "V_prototypes": V},
        "hybrid_discovery": diag,
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v7_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved canonical v7 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
