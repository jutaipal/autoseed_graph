#!/usr/bin/env python3
"""Ur-Autoseed v4b: Clean Separation of Purely-Geometric Discovery vs. SIM(2) Angular Readout
+ Unwhitened Signal-Preserving RootSIFT-Curvelet Descriptors + Proximal Prototype Anchoring.

Directly tests the 3 surgical diagnoses from v4:
  1. Purely-geometric fixed edges (`shell in {1, 2, 3}` via `ag.screen_dyadic_motifs`) stay
     STRICTLY inside discovery so `permuted_labels` null exchangeability is exact (which gave
     v4 a 3.25x jump in k=3 FWER-sig discovery and +9.7 Test AUC frozen win over random!).
  2. Restore SIM(2) pairwise relative orientation (`|dtheta|, dphi`) inside the differentiable
     READOUT (via 3-angle-binned macro dyadic shells + angular edge modulation), using our
     exact 36-bin continuous canonical angle theta_k so Rot90 invariance stays r >= 0.999!
  3. Fix v4's breed overfitting: replace `whiten=True` PCA (which amplified noisy rotated-SIFT
     tail components) with variance-preserving `whiten=False` PCA (D=32, balancing Curvelet+Color
     and RootSIFT), compact 1st-order L1 FV, and a gentle proximal anchor on prototype shifts
     (`lambda_anchor * ||mus - init_mus||^2`) plus a Val-tuned L2-logistic readout check.

Evaluated on the EXACT SAME locked zero-homology Oxford-IIIT Pet split against matched-size
random purely-geometric dyadic controls, v3, v4, 2012 IFV+SPM, and 241k E2E CNN.
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import autoseed_graph as ag

# Reuse the exact verified split, Rot90-exact frontend, and purely-geometric discovery from v4!
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ur_autoseed_v4_pure_geom_rootsift import (
    DEVICE, SEED, OUT_DIR, set_seed, load_exact_same_split,
    CanonicalRootSIFTCurveletFrontend, measure_rot90_invariance,
    discover_pure_geom_dyadic, residual_birth_pure_geom,
    sigmoid, eval_probs,
)

warnings.filterwarnings("ignore")


def fit_unwhitened_balanced_nodes(sift_tr, curv_tr, splits_list, n_sift_pca=20):
    """Signal-preserving (whiten=False!) fusion of canonical Curvelet+Color (29D) and
    canonical RootSIFT (104D -> top 20 unwhitened PCs), standardized strictly on Train."""
    N_tr, K, D_s = sift_tr.shape
    D_c = curv_tr.shape[-1]

    # Top 20 unwhitened PCs of RootSIFT (keeps high-SNR geometric shapes, drops noisy tail!)
    sc_s = StandardScaler().fit(sift_tr.reshape(-1, D_s))
    pca_s = PCA(n_components=n_sift_pca, whiten=False, random_state=SEED).fit(sc_s.transform(sift_tr.reshape(-1, D_s)))

    # Keep all 29D Curvelet+Color standardized, and compress joint (29 + 20 = 49D) -> 32D unwhitened
    sc_c = StandardScaler().fit(curv_tr.reshape(-1, D_c))

    def _raw_comb(sf, cv):
        s_p = pca_s.transform(sc_s.transform(sf.reshape(-1, D_s)))
        s_p = s_p / (math.sqrt(float(n_sift_pca)) * 1.15)
        c_n = sc_c.transform(cv.reshape(-1, D_c)) / math.sqrt(float(D_c))
        return np.concatenate([c_n, 0.85 * s_p], axis=1)

    X_tr_comb = _raw_comb(sift_tr, curv_tr)
    pca_all = PCA(n_components=32, whiten=False, random_state=SEED).fit(X_tr_comb)
    # Standardize global scalar scale (NOT per-component whitening!) so total variance is ~1 per dim
    scale_global = float(np.std(pca_all.transform(X_tr_comb))) + 1e-6

    out = []
    for sf, cv in splits_list:
        n_im = len(sf)
        Z = (pca_all.transform(_raw_comb(sf, cv)) / scale_global).reshape(n_im, K, 32).astype(np.float32)
        out.append(Z)
    return out, float(pca_s.explained_variance_ratio_.sum()), float(pca_all.explained_variance_ratio_.sum())


def compute_sim2_pair_geom(coords, thetas, r0):
    """Exact Rot90-invariant SIM(2) pairwise relative geometry [log2(r/r0), |dtheta|/(pi/2), dphi/(pi/2)].
    Using the 36-bin continuous canonical angle theta in [0, 2pi), both |dtheta| (folded to [0, pi])
    and bearing difference (phi_ij - theta_i) mod pi are mathematically Rot90-exact!"""
    N, K = thetas.shape
    diff = coords[None, :, :] - coords[:, None, :]  # (K, K, 2)
    dist = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12).astype(np.float32)
    log_r = np.log2(np.maximum(dist, 1.0) / r0).astype(np.float32)
    phi_ij = (np.arctan2(diff[..., 1], diff[..., 0]) % (2.0 * math.pi)).astype(np.float32)

    # Signed angular difference folded to [0, pi]
    dth = np.abs(thetas[:, None, :] - thetas[:, :, None]) % (2.0 * math.pi)
    dth = np.minimum(dth, 2.0 * math.pi - dth)  # [0, pi]
    dphi = (phi_ij[None, :, :] - thetas[:, :, None]) % (2.0 * math.pi)
    dphi = np.minimum(dphi, 2.0 * math.pi - dphi)  # [0, pi]

    return np.stack([
        np.broadcast_to(log_r[None, :, :], (N, K, K)),
        (dth / math.pi).astype(np.float32),
        (dphi / math.pi).astype(np.float32),
    ], axis=-1).astype(np.float32)


class UrAutoseedV4b(nn.Module):
    """Ur-Autoseed v4b:
      - Discovery edges are PURELY GEOMETRIC (shell in {1, 2, 3}) -> exact null exchangeability!
      - Readout scores discovered k=2 and k=3 motifs 1-to-1 on the 3 learnable dyadic radial shells
        PLUS angularly-resolved SIM(2) macro-constellations (Shell 1/2/4 x {aligned, ortho, anti-aligned}
        via `|dtheta|` and `dphi`) in the recursive L2->L3 layer!
      - Compact 1st-order L1 Soft FV (V=14, D=32 -> 476D) + Anti-Motif Craters.
    """
    def __init__(self, init_mus, init_log_sigs, keys_k2, keys_k3,
                 include_l1=False, include_recursive=False, include_craters=False,
                 init_shell_mus=None):
        super().__init__()
        V, D = init_mus.shape
        self.V, self.D = V, D
        self.include_l1 = include_l1
        self.include_recursive = include_recursive
        self.include_craters = include_craters

        self.register_buffer("init_mus_buf", torch.from_numpy(init_mus.astype(np.float32)))
        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        s_init = np.array([0.0, 1.0, 2.0], dtype=np.float32) if init_shell_mus is None else init_shell_mus.astype(np.float32)
        self.shell_mus = nn.Parameter(torch.from_numpy(s_init))
        self.shell_log_sigs = nn.Parameter(torch.full((3,), math.log(0.42), dtype=torch.float32))

        self.n_k2 = len(keys_k2)
        self.n_k3 = len(keys_k3)
        if self.n_k2 > 0:
            self.register_buffer("k2_c0", torch.tensor([k[0][0] for k in keys_k2], dtype=torch.long))
            self.register_buffer("k2_c1", torch.tensor([k[0][1] for k in keys_k2], dtype=torch.long))
            self.register_buffer("k2_e01", torch.tensor([k[1][1] for k in keys_k2], dtype=torch.long))
            self.register_buffer("k2_e10", torch.tensor([k[1][2] for k in keys_k2], dtype=torch.long))
        if self.n_k3 > 0:
            self.register_buffer("k3_c0", torch.tensor([k[0][0] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_c1", torch.tensor([k[0][1] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_c2", torch.tensor([k[0][2] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e01", torch.tensor([k[1][1] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e02", torch.tensor([k[1][2] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e10", torch.tensor([k[1][3] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e12", torch.tensor([k[1][5] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e20", torch.tensor([k[1][6] for k in keys_k3], dtype=torch.long))
            self.register_buffer("k3_e21", torch.tensor([k[1][7] for k in keys_k3], dtype=torch.long))

        # Angular SIM(2) modulation inside recursive macro-constellations (Shell 1, 2, 4 x 2 angle modes:
        # parallel/co-linear vs orthogonal/converging -> R*R*6 = 384D with R=8!)
        self.R_super = 8
        if include_recursive and self.n_k2 > 0:
            self.super_proj = nn.Linear(self.n_k2 + V, self.R_super, bias=True)
            rec_dim = self.R_super * 2 + self.R_super * self.R_super * 6
        else:
            self.super_proj = None
            rec_dim = 0

        # Compact 1st-order L1 Soft FV: mean + max + 1st-order mean residual (NO noisy 2nd-order!)
        l1_dim = (V * 2 + V * D) if include_l1 else 0
        crater_dim = (V + self.n_k2) if include_craters else 0
        total_dim = l1_dim + self.n_k2 + self.n_k3 + rec_dim + crater_dim

        self.k2_slice = (l1_dim, l1_dim + self.n_k2)
        self.k3_slice = (l1_dim + self.n_k2, l1_dim + self.n_k2 + self.n_k3)

        self.head = nn.Linear(total_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def extract_features(self, X_desc, rel_geom, reach_t):
        B, K, D = X_desc.shape
        sigs = torch.exp(self.log_sigs.clamp(-1.2, 1.2))
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)
        norm_diff = diff / sigs.unsqueeze(0).unsqueeze(0)
        log_k = -0.5 * (norm_diff * norm_diff).sum(dim=-1)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)
        peak_act = torch.exp((log_k / D).clamp(-10.0, 0.0))

        # Purely geometric 3-shell radial tensor W_e: (K, K, 3)
        log_r = rel_geom[0, :, :, 0]  # (K, K) identical across batch
        sdiff = log_r.unsqueeze(-1) - self.shell_mus[None, None, :]
        s_inv = torch.exp(-2.0 * self.shell_log_sigs.clamp(-1.5, 1.0))[None, None, :]
        W_e = torch.exp(-0.5 * sdiff * sdiff * s_inv) * reach_t.unsqueeze(-1)
        eye_off = (1.0 - torch.eye(K, device=X_desc.device)).unsqueeze(-1)
        W_all = torch.cat([eye_off, W_e], dim=-1)
        W_all_T = W_all.transpose(0, 1)

        parts = []
        if self.include_l1:
            l1_mean = peak_act.mean(dim=1)
            l1_max = peak_act.max(dim=1).values
            res1 = (gamma.unsqueeze(-1) * diff).mean(dim=1).reshape(B, -1)
            f_l1 = torch.cat([l1_mean, l1_max, res1], dim=1)
            f_l1 = torch.sign(f_l1) * torch.sqrt(f_l1.abs() + 1e-6)
            parts.append(F.normalize(f_l1, dim=1))

        node_k2_act = None
        f_k2_raw = None
        if self.n_k2 > 0:
            A_k2 = W_all[:, :, self.k2_e01] * W_all_T[:, :, self.k2_e10]
            g0 = gamma[:, :, self.k2_c0]
            g1 = gamma[:, :, self.k2_c1]
            node_k2_act = torch.einsum("bim,ijm,bjm->bim", g0, A_k2, g1)
            f_k2_raw = node_k2_act.sum(dim=1) / float(K)
            f_k2 = torch.sqrt(f_k2_raw.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k2, dim=1))

        if self.n_k3 > 0:
            k3_chunks = []
            for s in range(0, self.n_k3, 32):
                e = min(s + 32, self.n_k3)
                A01 = (W_all[:, :, self.k3_e01[s:e]] * W_all_T[:, :, self.k3_e10[s:e]]).permute(2, 0, 1)
                A12 = (W_all[:, :, self.k3_e12[s:e]] * W_all_T[:, :, self.k3_e21[s:e]]).permute(2, 0, 1)
                A02 = (W_all[:, :, self.k3_e02[s:e]] * W_all_T[:, :, self.k3_e20[s:e]]).permute(2, 0, 1)
                g0 = gamma[:, :, self.k3_c0[s:e]].permute(0, 2, 1)
                g1 = gamma[:, :, self.k3_c1[s:e]].permute(0, 2, 1)
                g2 = gamma[:, :, self.k3_c2[s:e]].permute(0, 2, 1)
                P01 = g0.unsqueeze(3) * A01.unsqueeze(0) * g1.unsqueeze(2)
                P12 = A12.unsqueeze(0) * g2.unsqueeze(2)
                T02 = torch.matmul(P01, P12)
                sc = (T02 * A02.unsqueeze(0)).sum(dim=(2, 3)) / float(K * K)
                k3_chunks.append(sc)
            f_k3 = torch.cat(k3_chunks, dim=1)
            f_k3 = torch.sqrt(f_k3.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k3, dim=1))

        # SIM(2) Angular-Aware Recursive Macro-Constellations (3 dyadic shells x 2 angular modes!)
        if self.super_proj is not None and node_k2_act is not None:
            sup_in = torch.cat([torch.sqrt(node_k2_act.clamp(min=0.0) + 1e-6), gamma], dim=-1)
            sup_logits = self.super_proj(sup_in)  # (B, K, R)
            sup_gamma = torch.softmax(sup_logits, dim=-1)
            sup_max = torch.sigmoid(sup_logits).max(dim=1).values
            sup_lse = torch.logsumexp(sup_logits, dim=1) / math.log(float(K))
            st = sup_gamma.transpose(1, 2)  # (B, R, K)

            # Angular filters from exact SIM(2) dtheta in [0, 1]:
            # aligned (cos^2(pi*dth/2)) vs perpendicular/converging (sin^2(pi*dth/2))
            dth_rad = rel_geom[..., 1] * math.pi  # [0, pi]
            w_par = (torch.cos(dth_rad) ** 2)     # peaks at 0 and pi (parallel/anti-parallel!)
            w_ort = (torch.sin(dth_rad) ** 2)     # peaks at pi/2 (orthogonal / corner / ear-angle!)

            macro_list = [sup_max, sup_lse]
            for sh in range(3):
                W_sh = W_e[:, :, sh].unsqueeze(0)  # (1, K, K)
                m_p = torch.bmm(torch.bmm(st, W_sh * w_par), sup_gamma).reshape(B, -1) / float(K)
                m_o = torch.bmm(torch.bmm(st, W_sh * w_ort), sup_gamma).reshape(B, -1) / float(K)
                macro_list.append(torch.sqrt(m_p.clamp(min=0.0) + 1e-6))
                macro_list.append(torch.sqrt(m_o.clamp(min=0.0) + 1e-6))
            parts.append(F.normalize(torch.cat(macro_list, dim=1), dim=1))

        if self.include_craters:
            crater_v = 1.0 - peak_act.max(dim=1).values
            crater_k2 = torch.exp(-5.0 * f_k2_raw.clamp(min=0.0)) if f_k2_raw is not None else torch.zeros((B, 0), device=X_desc.device)
            parts.append(F.normalize(torch.cat([crater_v, crater_k2], dim=1), dim=1))

        return torch.cat(parts, dim=1)

    def forward(self, X_desc, rel_geom, reach_t):
        return self.head(self.extract_features(X_desc, rel_geom, reach_t)).squeeze(-1)


def predict_v4b(model, X_d, rel_g, reach_t, batch=128, return_feats=False):
    model.eval()
    outs, feats = [], []
    with torch.no_grad():
        for i in range(0, len(X_d), batch):
            xd = torch.from_numpy(X_d[i:i+batch]).to(DEVICE)
            rg = torch.from_numpy(rel_g[i:i+batch]).to(DEVICE)
            f = model.extract_features(xd, rg, reach_t)
            outs.append(model.head(f).squeeze(-1).cpu().numpy())
            if return_feats:
                feats.append(f.cpu().numpy())
    z = np.concatenate(outs, axis=0)
    if return_feats:
        return z, np.concatenate(feats, axis=0)
    return z


def fit_v4b_model(tag, init_mus, init_log_sigs, keys_k2, keys_k3,
                  D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
                  include_l1=False, include_recursive=False, include_craters=False,
                  move_centers=False, init_shell_mus=None, epochs=45, wd_head=3.5e-2,
                  anchor_lam=2.5e-2, seed=SEED):
    set_seed(seed)
    model = UrAutoseedV4b(
        init_mus, init_log_sigs, keys_k2, keys_k3,
        include_l1=include_l1, include_recursive=include_recursive,
        include_craters=include_craters, init_shell_mus=init_shell_mus,
    ).to(DEVICE)

    head_params = list(model.head.parameters()) + (list(model.super_proj.parameters()) if model.super_proj is not None else [])
    if not move_centers:
        for p in (model.mus, model.log_sigs, model.shell_mus, model.shell_log_sigs):
            p.requires_grad = False
        params = [{"params": head_params, "lr": 2.5e-2, "weight_decay": wd_head}]
    else:
        params = [
            {"params": head_params, "lr": 2.0e-2, "weight_decay": wd_head},
            {"params": [model.mus, model.log_sigs, model.shell_mus, model.shell_log_sigs],
             "lr": 1.0e-2, "weight_decay": 1e-4},
        ]

    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(D_tr), torch.from_numpy(R_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=128, shuffle=True,
    )
    best_nll, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        for xb, rb, yb in dl:
            xb, rb, yb = xb.to(DEVICE), rb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb, rb, reach_t), yb)
            if move_centers and anchor_lam > 0.0:
                loss = loss + anchor_lam * ((model.mus - model.init_mus_buf) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
        z_va = predict_v4b(model, D_va, R_va, reach_t)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        if nl < best_nll:
            best_nll = nl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    z_tr = predict_v4b(model, D_tr, R_tr, reach_t)
    z_va = predict_v4b(model, D_va, R_va, reach_t)
    z_te = predict_v4b(model, D_te, R_te, reach_t)
    z_rot = predict_v4b(model, D_rot, R_rot, reach_t)

    metrics = {
        "n_readout_params": int(model.head.weight.numel() + 1),
        "val": eval_probs(y_va, sigmoid(z_va)),
        "test_clean": eval_probs(y_te, sigmoid(z_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(z_rot)),
        "rot90_logit_r": round(float(np.corrcoef(z_te, z_rot)[0, 1]), 4),
    }
    print(f"  {tag:48s} (p={metrics['n_readout_params']:4d}) | Val={metrics['val']['auc']:.4f} | "
          f"Test={metrics['test_clean']['auc']:.4f} (Sph={metrics['test_clean']['sphynx_recall']:.3f}, cat85={metrics['test_clean']['cat85']:.3f}) | "
          f"Rot90={metrics['test_rot90']['auc']:.4f} (r={metrics['rot90_logit_r']:.3f})")
    return model, metrics, z_tr


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | UR-AUTOSEED v4b (Pure-Geom Discovery + SIM(2) Angular Macro Readout + Unwhitened RootSIFT-Curvelet)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = CanonicalRootSIFTCurveletFrontend(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    s_tr, c_tr, th_tr, coords, dist_mat, log_r, reach, r0 = fe.extract(X_tr, grid_n=8)
    s_va, c_va, th_va, _, _, _, _, _ = fe.extract(X_va, grid_n=8)
    s_te, c_te, th_te, _, _, _, _, _ = fe.extract(X_te, grid_n=8)
    s_rot, c_rot, th_rot, _, _, _, _, _ = fe.extract(X_rot, grid_n=8)

    (D_tr, D_va, D_te, D_rot), v_sift, v_all = fit_unwhitened_balanced_nodes(
        s_tr, c_tr, [(s_tr, c_tr), (s_va, c_va), (s_te, c_te), (s_rot, c_rot)], n_sift_pca=20,
    )
    R_tr = compute_sim2_pair_geom(coords, th_tr, r0)
    R_va = compute_sim2_pair_geom(coords, th_va, r0)
    R_te = compute_sim2_pair_geom(coords, th_te, r0)
    R_rot = compute_sim2_pair_geom(coords, th_rot, r0)
    rot90_cos = measure_rot90_invariance(D_te, D_rot, grid_n=8)
    reach_t = torch.from_numpy(reach).to(DEVICE)

    V = 14
    rng = np.random.default_rng(SEED)
    flat_tr = D_tr.reshape(-1, D_tr.shape[-1])
    sub = flat_tr[rng.choice(len(flat_tr), size=50000, replace=False)]
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-2, random_state=SEED).fit(sub)
    init_mus = gmm.means_.astype(np.float32)
    init_log_sigs = (0.5 * np.log(gmm.covariances_ + 1e-4)).astype(np.float32)
    print(f"1. Unwhitened RootSIFT(20PC,var={v_sift:.3f})+Curvelet(29D)->32D(var={v_all:.3f}, Rot90 cos={rot90_cos:.4f}) "
          f"+ GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Purely-Geometric Dyadic Discovery via `autoseed_graph.dyadic`
    t2 = time.time()
    disc_idx = rng.choice(len(D_tr), size=180, replace=False)
    disc_labels = [gmm.predict(D_tr[i]) for i in disc_idx]
    d2 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=2, n_null=39, min_count=4, seed=SEED)
    d3 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=3, n_null=39, min_count=4, seed=SEED)
    print(f"2. Pure-Geom Discovery ({time.time()-t2:.1f}s): "
          f"k=2 raw_sig={d2['n_raw_sig']} (het/gap_sig={d2['n_het_sig']}, sel={len(d2['selected'])}) | "
          f"k=3 raw_sig={d3['n_raw_sig']} (het/gap_sig={d3['n_het_sig']}, sel={len(d3['selected'])})")

    as_k2, as_k3 = d2["selected"], d3["selected"]
    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(as_k2), replace=False)]
    rand_k3 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(as_k3), replace=False)]

    # 3. Round 1 Sparse L2+L3 (Frozen & Anchored Pred-Guided vs Matched Random)
    print("\n3. ROUND 1: Sparse Pure-Geom Dyadic L2+L3 (Frozen & Anchored Pred-Guided vs Matched Random)...")
    results = {}
    _, results["V4b_M1_Frozen_PureGeom_L2L3"], _ = fit_v4b_model(
        "V4b_M1_Frozen_PureGeom_L2L3", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=False, epochs=45,
    )
    m_r1, results["V4b_M2_Anchored_PureGeom_L2L3"], z_tr_r1 = fit_v4b_model(
        "V4b_M2_Anchored_PureGeom_L2L3", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=True, anchor_lam=3.0e-2, epochs=45,
    )
    _, results["V4b_M3a_Frozen_RandomCtrl_L2L3"], _ = fit_v4b_model(
        "V4b_M3a_Frozen_RandomCtrl_L2L3", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=False, epochs=45,
    )
    _, results["V4b_M3b_Anchored_RandomCtrl_L2L3"], _ = fit_v4b_model(
        "V4b_M3b_Anchored_RandomCtrl_L2L3", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=True, anchor_lam=3.0e-2, epochs=45,
    )

    # 4. Round 2 Rewiring + Full v4b (Pure-Geom L2+L3 + SIM(2) Angular Macro + Craters + Compact L1)
    print("\n4. ROUND 2: Residual Rewiring + Full Ur-Autoseed v4b (SIM(2) Angular Readout) vs Matched Control...")
    moved_mus = m_r1.mus.detach().cpu().numpy()
    moved_sigs = np.exp(m_r1.log_sigs.detach().cpu().numpy())
    moved_shells = m_r1.shell_mus.detach().cpu().numpy()

    def _pred_moved(D_i):
        diff = D_i[:, None, :] - moved_mus[None, :, :]
        return np.argmin(((diff / (moved_sigs[None, :, :] + 1e-4)) ** 2).sum(axis=-1), axis=1)

    res_tr = y_tr.astype(np.float32) - sigmoid(z_tr_r1)
    rewire_idx = np.concatenate([np.argsort(res_tr)[-220:], np.argsort(res_tr)[:220]])
    labels_moved = [_pred_moved(D_tr[i]) for i in rewire_idx]
    res_sub = res_tr[rewire_idx]

    w_head = m_r1.head.weight.detach().cpu().numpy()[0]
    w_k2 = np.abs(w_head[m_r1.k2_slice[0]:m_r1.k2_slice[1]])
    w_k3 = np.abs(w_head[m_r1.k3_slice[0]:m_r1.k3_slice[1]])
    keep_k2_n = max(12, int(round(0.75 * len(as_k2))))
    keep_k3_n = max(12, int(round(0.75 * len(as_k3))))
    kept_k2 = [as_k2[i] for i in np.argsort(w_k2)[-keep_k2_n:]]
    kept_k3 = [as_k3[i] for i in np.argsort(w_k3)[-keep_k3_n:]]
    born_k2 = residual_birth_pure_geom(coords, labels_moved, res_sub, r0=r0, k=2, existing_keys=kept_k2,
                                       n_birth=len(as_k2) - len(kept_k2) + 8)
    born_k3 = residual_birth_pure_geom(coords, labels_moved, res_sub, r0=r0, k=3, existing_keys=kept_k3,
                                       n_birth=len(as_k3) - len(kept_k3) + 8)
    rewired_k2, rewired_k3 = kept_k2 + born_k2, kept_k3 + born_k3
    print(f"   Rewired pure-geom motifs: k2={len(kept_k2)}+{len(born_k2)}={len(rewired_k2)} | "
          f"k3={len(kept_k3)}+{len(born_k3)}={len(rewired_k3)}")

    m_full, results["V4b_M5_Full_UrAutoseed_v4b_SIM2Angular"], _ = fit_v4b_model(
        "V4b_M5_Full_UrAutoseed_v4b_SIM2Angular", moved_mus, m_r1.log_sigs.detach().cpu().numpy(),
        rewired_k2, rewired_k3, D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=True, include_recursive=True, include_craters=True,
        move_centers=True, init_shell_mus=moved_shells, anchor_lam=4.0e-2, wd_head=4.0e-2, epochs=50,
    )

    # Spring.lean Convex L2-Logistic Readout on the extracted v4b features (C tuned strictly on Val!)
    _, F_tr = predict_v4b(m_full, D_tr, R_tr, reach_t, return_feats=True)
    _, F_va = predict_v4b(m_full, D_va, R_va, reach_t, return_feats=True)
    _, F_te = predict_v4b(m_full, D_te, R_te, reach_t, return_feats=True)
    _, F_rot = predict_v4b(m_full, D_rot, R_rot, reach_t, return_feats=True)
    best_c, best_nl_lr, best_lr = None, 1e9, None
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        lr = LogisticRegression(C=C, max_iter=1000).fit(F_tr, y_tr)
        nl = float(log_loss(y_va, lr.predict_proba(F_va)[:, 1]))
        if nl < best_nl_lr:
            best_nl_lr, best_c, best_lr = nl, C, lr
    p_va_lr = best_lr.predict_proba(F_va)[:, 1]
    p_te_lr = best_lr.predict_proba(F_te)[:, 1]
    p_rot_lr = best_lr.predict_proba(F_rot)[:, 1]
    z_te_lr = best_lr.decision_function(F_te)
    z_rot_lr = best_lr.decision_function(F_rot)
    results["V4b_M5_ConvexL2_Readout"] = {
        "best_C": best_c,
        "n_readout_params": int(F_tr.shape[1] + 1),
        "val": eval_probs(y_va, p_va_lr),
        "test_clean": eval_probs(y_te, p_te_lr, br_te),
        "test_rot90": eval_probs(y_te, p_rot_lr),
        "rot90_logit_r": round(float(np.corrcoef(z_te_lr, z_rot_lr)[0, 1]), 4),
    }
    mlr = results["V4b_M5_ConvexL2_Readout"]
    print(f"  {'V4b_M5_ConvexL2_Readout (C=' + str(best_c) + ')':48s} (p={mlr['n_readout_params']:4d}) | Val={mlr['val']['auc']:.4f} | "
          f"Test={mlr['test_clean']['auc']:.4f} (Sph={mlr['test_clean']['sphynx_recall']:.3f}, cat85={mlr['test_clean']['cat85']:.3f}) | "
          f"Rot90={mlr['test_rot90']['auc']:.4f} (r={mlr['rot90_logit_r']:.3f})")

    # Matched-size Random Full Control (exact same architecture + motif count!)
    rand_k2_m5 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(rewired_k2), replace=False)]
    rand_k3_m5 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(rewired_k3), replace=False)]
    _, results["V4b_M6_Full_RandomCtrl_SIM2Angular"], _ = fit_v4b_model(
        "V4b_M6_Full_RandomCtrl_SIM2Angular", init_mus, init_log_sigs,
        rand_k2_m5, rand_k3_m5, D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=True, include_recursive=True, include_craters=True,
        move_centers=True, anchor_lam=4.0e-2, wd_head=4.0e-2, epochs=50,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "frontend": {
            "sift_pca20_var": round(v_sift, 4),
            "joint_32d_var": round(v_all, 4),
            "rot90_node_cosine_invariance": round(rot90_cos, 4),
            "V_prototypes": V,
        },
        "pure_geom_dyadic_discovery": {
            "k=2": {k: v for k, v in d2.items() if isinstance(v, int)},
            "k=3": {k: v for k, v in d3.items() if isinstance(v, int)},
            "round2_rewired_k2": {"kept": len(kept_k2), "born": len(born_k2)},
            "round2_rewired_k3": {"kept": len(kept_k3), "born": len(born_k3)},
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v4b_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v4b results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
