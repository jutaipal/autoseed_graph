#!/usr/bin/env python3
"""Ur-Autoseed v6: Fiber-Permutation SE(2) Exchangeability + Interleaved Alphabet-Adaptive
CMI Layer-Cake + Honest 1-Bit Crystal/Fluid Hybrid (ZERO Rube Goldberg Gadgets!).

Directly implements and tests ALL FOUR missing theoretical pieces identified across v1-v5,
Exp 7A/7B Layer-Cake (san-music-kolmogorov), WormholeTheory.lean, and PingPongAndFluidCrystal.lean:
  1. Gap 4 — Fiber-Permutation SE(2) Exchangeability (`autoseed_graph.dyadic.permute_fibers`):
     Keeps base manifold geometry (coords, dyadic shells) fixed while permuting each node's
     fiber `(label_i, frame_i)` jointly and recomputing SE(2)-invariant edge angles -> BOTH
     exact null exchangeability AND full angular shape completeness!
     Head-to-head discovery diagnostic on 180 Train images vs Leaky Frozen-Edge (v3) & Radial-Only (v4).
  2. Gap 1 — Clean CMI Layer-Cake + Joint Back-Solve (NO monolithic soup, NO `F.normalize` noise
     blow-up, NO `super_proj` neural layer, NO craters, NO arbitrary 25% pruning):
     Peels layers in exact Fisher/Rao CMI bits `g^2 / (2 h ln 2)` calibrated against the
     Rademacher wild-bootstrap + telescoping Kraft sampling-error floor, with joint back-solve
     and explaining-away pruning.
  3. Gap 2 — Interleaved Alphabet-Adaptive Layer-Cake (Breaking Exp 7B's Frozen Layer-2 Wall!):
     Between Layer l and Layer l+1, gently adapts the continuous alphabet (`mus, log_sigs, edge_mus`)
     with a proximal anchor along the current residual so Layer l+1 sees sharper atomic features!
  4. Gap 3 — Honest 1-Bit Crystal + Fluid Phase-Boundary Hybrid:
     Keeps sparse Crystal (Layer-Cake k=1_peaks + k=2 + k=3) cleanly separated from dense Fluid
     (L2 shrinkage on continuous 1st-order L1 residual), gated by held-out Val MDL bits (> 1 bit),
     with matched random Crystal and Fluid-only ablations.

Evaluated on the EXACT SAME locked zero-homology Oxford-IIIT Pet split (Train=2480, Val=600
unseen furry breeds, Test=600 incl. 100 unseen Sphynx + Rot90 OOD).
"""
import json
import math
import os
import sys
import time
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ur_autoseed_v4_pure_geom_rootsift import (
    DEVICE, SEED, OUT_DIR, set_seed, load_exact_same_split,
    measure_rot90_invariance, sigmoid, eval_probs,
)

warnings.filterwarnings("ignore")


# 9 SE(2) Dyadic-Fiber Edge Centers matching `dyadic_shell_graph(..., frames=..., angle_bins=3, axial=True)`:
# Shell 1 (log2 r = 0.0) x {parallel dth=0.0, angled dth=0.5, ortho dth=1.0} -> edge IDs 1, 2, 3
# Shell 2 (log2 r = 1.0) x {parallel, angled, ortho}                         -> edge IDs 4, 5, 6
# Shell 4 (log2 r = 2.0) x {parallel, angled, ortho}                         -> edge IDs 7, 8, 9
INIT_FIBER_EDGES = np.array([
    [0.0, 0.16], [0.0, 0.50], [0.0, 0.84],
    [1.0, 0.16], [1.0, 0.50], [1.0, 0.84],
    [2.0, 0.16], [2.0, 0.50], [2.0, 0.84],
], dtype=np.float32)


class CenteredCurveletFiberFrontend(nn.Module):
    """v3's proven jitter-free 29D canonical Curvelet+OpponentColor frontend upgraded onto the
    EXACT centered 8x8 grid [11.5..115.5] with bilinear sampling and smooth m=2 complex-harmonic
    orientation frames theta_i in [0, pi) -> Rot90 node cosine ~0.999+!"""
    def __init__(self, sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45):
        super().__init__()
        self.sigmas = sigmas
        self.L = L
        self.re_kernels = nn.ParameterList()
        self.im_kernels = nn.ParameterList()
        self.ksizes = []
        for s in sigmas:
            ksize = min(int(math.ceil(2.8 * s / aspect)) * 2 + 1, 27)
            self.ksizes.append(ksize)
            half = ksize // 2
            yy, xx = torch.meshgrid(
                torch.arange(-half, half + 1, dtype=torch.float32),
                torch.arange(-half, half + 1, dtype=torch.float32),
                indexing="ij",
            )
            xi = 2.2 / s
            re_l, im_l = [], []
            for l in range(L):
                th = l * math.pi / L
                xr = xx * math.cos(th) + yy * math.sin(th)
                yr = -xx * math.sin(th) + yy * math.cos(th)
                env = torch.exp(-(xr**2 + (aspect * yr)**2) / (2.0 * s**2))
                cr = env * torch.cos(xi * xr)
                ci = env * torch.sin(xi * xr)
                cr = cr - (cr.sum() / env.sum()) * env
                nrm = torch.sqrt((cr**2 + ci**2).sum() + 1e-12)
                re_l.append(cr / nrm)
                im_l.append(ci / nrm)
            self.re_kernels.append(nn.Parameter(torch.stack(re_l)[:, None, :, :], requires_grad=False))
            self.im_kernels.append(nn.Parameter(torch.stack(im_l)[:, None, :, :], requires_grad=False))

        # Isotropic 11x11 Gaussian pooling kernel (exact Rot90 symmetry!)
        py, px = torch.meshgrid(
            torch.arange(-5, 6, dtype=torch.float32),
            torch.arange(-5, 6, dtype=torch.float32),
            indexing="ij",
        )
        p11 = torch.exp(-(px * px + py * py) / (2.0 * 3.0 * 3.0))
        p11 = p11 / p11.sum()
        self.register_buffer("pool11", p11[None, None, :, :])

        angles = torch.arange(L, dtype=torch.float32) * (math.pi / L)
        self.register_buffer("cos2a", torch.cos(2.0 * angles))
        self.register_buffer("sin2a", torch.sin(2.0 * angles))

    def _samp(self, fmap, grid):
        s = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return s.squeeze(-1).permute(0, 2, 1)  # (B, K, C)

    def _iso_pool(self, fmap):
        C = fmap.shape[1]
        fp = F.pad(fmap, (5, 5, 5, 5), mode="reflect")
        return F.conv2d(fp, self.pool11.expand(C, 1, 11, 11), groups=C)

    @torch.no_grad()
    def extract(self, X_rgb, grid_n=8, batch=64):
        N, H, W, _ = X_rgb.shape
        K = grid_n * grid_n
        coords_1d = np.linspace(11.5, H - 1.0 - 11.5, grid_n, dtype=np.float32)
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        coords = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
        cx_t = torch.from_numpy(coords[:, 0]).to(DEVICE)
        cy_t = torch.from_numpy(coords[:, 1]).to(DEVICE)
        rad_norm = np.sqrt(((coords[:, 0] - (H - 1.0) / 2.0) ** 2 + (coords[:, 1] - (W - 1.0) / 2.0) ** 2)) / (H / 2.0)

        diff = coords[None, :, :] - coords[:, None, :]
        dist_mat = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12).astype(np.float32)
        r0 = float(coords_1d[1] - coords_1d[0])
        log_r = np.log2(np.maximum(dist_mat, 1.0) / r0).astype(np.float32)
        reach = np.exp(-np.maximum(0.0, dist_mat - 4.5 * r0) ** 2 / (2.0 * r0 * r0))
        reach[dist_mat > 6.0 * r0] = 0.0
        np.fill_diagonal(reach, 0.0)

        ctr_grid = torch.stack([
            (cx_t / ((W - 1.0) * 0.5)) - 1.0,
            (cy_t / ((H - 1.0) * 0.5)) - 1.0,
        ], dim=-1).reshape(1, K, 1, 2)

        all_descs, all_thetas = [], []
        for start in range(0, N, batch):
            xb = torch.from_numpy(X_rgb[start:start+batch]).to(DEVICE)
            B_cur = xb.shape[0]
            R, G, B_c = xb[..., 0], xb[..., 1], xb[..., 2]
            Lum = (0.299 * R + 0.587 * G + 0.114 * B_c)[:, None, :, :]
            RG = ((R - G) / math.sqrt(2.0))[:, None, :, :]
            BY = ((R + G - 2.0 * B_c) / math.sqrt(6.0))[:, None, :, :]
            opp = torch.cat([Lum, RG, BY], dim=1)
            cg = ctr_grid.expand(B_cur, -1, -1, -1)

            o_r1 = F.avg_pool2d(F.pad(opp, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
            o_r2 = F.avg_pool2d(F.pad(opp, (5, 5, 5, 5), mode="reflect"), 11, stride=1)
            o_r3 = F.avg_pool2d(F.pad(opp, (10, 10, 10, 10), mode="reflect"), 21, stride=1)
            l_m = self._iso_pool(Lum)
            l_sq = self._iso_pool(Lum * Lum)
            l_var = (l_sq - l_m * l_m).clamp(min=0.0).sqrt()

            scale_mags = []
            for j in range(len(self.sigmas)):
                pad = self.ksizes[j] // 2
                lp = F.pad(Lum, (pad, pad, pad, pad), mode="reflect")
                re = F.conv2d(lp, self.re_kernels[j])
                im = F.conv2d(lp, self.im_kernels[j])
                mag = torch.sqrt(re * re + im * im + 1e-8)
                scale_mags.append(self._samp(self._iso_pool(mag), cg))  # (B, K, L)

            # Smooth continuous axial orientation frame theta_i in [0, pi) via m=2 harmonic of mid+coarse curvelets!
            m_comb = scale_mags[1] + scale_mags[2]  # (B, K, L)
            c2 = (m_comb * self.cos2a[None, None, :]).sum(dim=-1)
            s2 = (m_comb * self.sin2a[None, None, :]).sum(dim=-1)
            theta_cont = (0.5 * torch.atan2(s2, c2)) % math.pi  # (B, K) exact Rot90 equivariant!

            # Dominant bin for mirror-symmetric profile canonicalization
            dom_ang = m_comb.argmax(dim=-1).cpu().numpy()
            m_nps = [m.cpu().numpy() for m in scale_mags]
            o1_g = self._samp(o_r1, cg).cpu().numpy()
            o2_g = self._samp(o_r2, cg).cpu().numpy()
            o3_g = self._samp(o_r3, cg).cpu().numpy()
            lv_g = self._samp(l_var, cg)[..., 0].cpu().numpy()

            descs_b = np.zeros((B_cur, K, 29), dtype=np.float32)
            for bi in range(B_cur):
                for ki in range(K):
                    a = int(dom_ang[bi, ki])
                    profs, energies = [], []
                    for mj in m_nps:
                        v = np.roll(mj[bi, ki], -a)
                        sp = np.array([v[0], 0.5*(v[1]+v[7]), 0.5*(v[2]+v[6]), 0.5*(v[3]+v[5]), v[4]], dtype=np.float32)
                        s_tot = float(sp.sum()) + 1e-6
                        profs.append(sp / s_tot)
                        energies.append(math.log(s_tot + 1e-3))
                    c1, c2_v, c3 = o1_g[bi, ki], o2_g[bi, ki], o3_g[bi, ki]
                    descs_b[bi, ki] = np.concatenate([
                        profs[0], profs[1], profs[2],
                        np.array(energies, dtype=np.float32),
                        c1, c1 - c2_v, c2_v - c3,
                        np.array([lv_g[bi, ki], rad_norm[ki]], dtype=np.float32),
                    ])
            all_descs.append(descs_b)
            all_thetas.append(theta_cont.cpu().numpy())

        descs = np.concatenate(all_descs, axis=0)
        thetas = np.concatenate(all_thetas, axis=0)  # (N, K) in [0, pi)

        # Pairwise SE(2)-invariant [log2(r/r0), |dtheta|/(pi/2)] matching fiber edge labels 1..9!
        dth = np.abs(thetas[:, None, :] - thetas[:, :, None]) % math.pi
        dth = np.minimum(dth, math.pi - dth) / (0.5 * math.pi)  # [0, 1]
        pair_geom = np.stack([
            np.broadcast_to(log_r[None, :, :], (N, K, K)),
            dth.astype(np.float32),
        ], axis=-1).astype(np.float32)

        return descs, thetas, pair_geom, coords, r0, reach.astype(np.float32)


def run_three_way_null_diagnostic(coords, labels_list, thetas_list, r0, seed=SEED):
    """Direct head-to-head proof of Gap 4 on the exact same 180 Train images:
      A) Leaky Frozen-Edge (`permuted_labels` with dtheta frozen on edges)
      B) Purely Radial (`permuted_labels` with shell in {1,2,3} only)
      C) Fiber-Permutation SE(2) Exchangeable (`ag.permute_fibers` permuting (label, theta) jointly!)
    """
    # Build fiber-labeled graphs (has _frame -> screen_dyadic_motifs uses permute_fibers!)
    G_fiber = [
        ag.dyadic_shell_graph(coords, labs, shells=(1.0, 2.0, 4.0), r0=r0, k_per_shell=2,
                              band=0.45, frames=th, angle_bins=3, axial=True)
        for labs, th in zip(labels_list, thetas_list)
    ]
    # Build leaky frozen-edge graphs (exact same observed edges 1..9, but strip _frame so permuted_labels freezes edges!)
    G_leaky = []
    for G in G_fiber:
        H = nx.DiGraph()
        for u, d in G.nodes(data=True):
            H.add_node(u, label=d["label"])
        for u, v, d in G.edges(data=True):
            H.add_edge(u, v, shell=d["shell"])
        G_leaky.append(H)
    # Build purely radial graphs (shell in {1,2,3} only)
    G_radial = [
        ag.dyadic_shell_graph(coords, labs, shells=(1.0, 2.0, 4.0), r0=r0, k_per_shell=2, band=0.45)
        for labs in labels_list
    ]

    diag = {}
    fiber_res = {}
    for k in (2, 3):
        r_leaky = ag.screen_dyadic_motifs(G_leaky, k=k, n_null=39, alpha=0.05, min_count=4,
                                          local_edge_labels=(1, 2, 3), strata_cuts=(16,), seed=seed)
        r_radial = ag.screen_dyadic_motifs(G_radial, k=k, n_null=39, alpha=0.05, min_count=4,
                                           local_edge_labels=(1,), strata_cuts=(16,), seed=seed)
        r_fiber = ag.screen_dyadic_motifs(G_fiber, k=k, n_null=39, alpha=0.05, min_count=4,
                                          strata_cuts=(16,), seed=seed)
        diag[f"k={k}"] = {
            "leaky_frozen_edge": {
                "raw_sig": len(r_leaky["selected"]),
                "homotypic": r_leaky["n_homotypic_filtered"],
                "het_gapped_sig": len(r_leaky["selected_non_homotypic"]),
            },
            "purely_radial": {
                "raw_sig": len(r_radial["selected"]),
                "homotypic": r_radial["n_homotypic_filtered"],
                "het_gapped_sig": len(r_radial["selected_non_homotypic"]),
            },
            "fiber_permutation_SE2": {
                "raw_sig": len(r_fiber["selected"]),
                "homotypic": r_fiber["n_homotypic_filtered"],
                "het_gapped_sig": len(r_fiber["selected_non_homotypic"]),
                "null_mode": r_fiber["null_mode"],
            },
        }
        fiber_res[k] = r_fiber

    # Extract observed keys for Fiber graphs (to sample matched random controls cleanly)
    obs_keys = {}
    U = nx.DiGraph()
    offset = 0
    for G in G_fiber:
        for u, d in G.nodes(data=True):
            U.add_node(u + offset, label=d["label"])
        for u, v, d in G.edges(data=True):
            U.add_edge(u + offset, v + offset, shell=d["shell"])
        offset += G.number_of_nodes()
    for k in (2, 3):
        c, _ = fm.count_fragments(U, k=k, label="label", edge_label="shell", min_count=4)
        obs_keys[k] = list(c.keys())

    # Assemble clean top Fiber-Exchangeable motif pools (FWER-sig first, then top positive excess peaks/shoulders)
    pools = {}
    for k, cap in ((2, 60), (3, 45)):
        r = fiber_res[k]
        het_sig = [x["key"] for x in r["selected_non_homotypic"]]
        peaks = [x["key"] for x in sorted(r["peaks"], key=lambda z: -z["excess"])
                 if x["excess"] > 0 and not ag.is_homotypic_local(x["key"], local_edge_labels=(1, 2, 3))]
        sh = [x["key"] for x in sorted(r["shoulders"], key=lambda z: -z["residual"])
              if x["residual"] > 0 and not ag.is_homotypic_local(x["key"], local_edge_labels=(1, 2, 3))]
        pools[k] = list(dict.fromkeys(het_sig + peaks[:cap] + sh[:20]))[:cap]
    return diag, pools, obs_keys


class CrystalAlphabetModule(nn.Module):
    """Differentiable continuous alphabet (V prototypes + 9 SE(2) fiber-shell edge centers)
    producing ONLY clean Crystal features (k=1 peak mean/max + k=2 & k=3 Soft Graph-PWM)
    and separately the raw continuous L1 Fluid residual tensor.
    ZERO Rube Goldberg gadgets (NO super_proj NN, NO craters, NO per-block F.normalize!)."""
    def __init__(self, init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3):
        super().__init__()
        V, D = init_mus.shape
        self.V, self.D = V, D
        self.register_buffer("init_mus_buf", torch.from_numpy(init_mus.astype(np.float32)))
        self.register_buffer("init_edge_buf", torch.from_numpy(init_edge_c.astype(np.float32)))

        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        self.edge_mus = nn.Parameter(torch.from_numpy(init_edge_c.astype(np.float32)))
        self.edge_log_sigs = nn.Parameter(torch.full((len(init_edge_c), 2), math.log(0.40), dtype=torch.float32))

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

        # 9-channel SE(2) fiber-shell RBF tensor W_e: (B, K, K, 9)
        ediff = pair_geom.unsqueeze(3) - self.edge_mus[None, None, None, :, :]
        e_inv = torch.exp(-2.0 * self.edge_log_sigs.clamp(-1.4, 1.0))[None, None, None, :, :]
        W_e = torch.exp(-0.5 * (ediff * ediff * e_inv).sum(dim=-1)) * reach_t[None, :, :, None]
        eye_off = (1.0 - torch.eye(K, device=X_desc.device))[None, :, :, None].expand(B, K, K, 1)
        W_all = torch.cat([eye_off, W_e], dim=-1)
        W_all_T = W_all.transpose(1, 2)

        # Pure Crystal: k=1 prototype peaks (2*V) + k=2 & k=3 Soft Graph-PWM (NO block L2 norm!)
        f_k1p = torch.cat([peak.mean(dim=1), peak.max(dim=1).values], dim=1)  # (B, 2*V)

        A_k2 = W_all[:, :, :, self.k2_e01] * W_all_T[:, :, :, self.k2_e10]
        g0 = gamma[:, :, self.k2_c0]
        g1 = gamma[:, :, self.k2_c1]
        sc_k2 = torch.einsum("bim,bijm,bjm->bm", g0, A_k2, g1) / float(K)
        f_k2 = torch.sqrt(sc_k2.clamp(min=0.0) + 1e-6)

        k3_chunks = []
        for s in range(0, self.n_k3, 32):
            e = min(s + 32, self.n_k3)
            A01 = W_all[:, :, :, self.k3_e01[s:e]] * W_all_T[:, :, :, self.k3_e10[s:e]]
            A12 = W_all[:, :, :, self.k3_e12[s:e]] * W_all_T[:, :, :, self.k3_e21[s:e]]
            A02 = W_all[:, :, :, self.k3_e02[s:e]] * W_all_T[:, :, :, self.k3_e20[s:e]]
            g0 = gamma[:, :, self.k3_c0[s:e]]
            g1 = gamma[:, :, self.k3_c1[s:e]]
            g2 = gamma[:, :, self.k3_c2[s:e]]
            P01 = (g0[:, :, None, :] * A01 * g1[:, None, :, :]).permute(0, 3, 1, 2)
            P12 = (A12 * g2[:, None, :, :]).permute(0, 3, 1, 2)
            sc = (torch.matmul(P01, P12) * A02.permute(0, 3, 1, 2)).sum(dim=(2, 3)) / float(K * K)
            k3_chunks.append(sc)
        f_k3 = torch.sqrt(torch.cat(k3_chunks, dim=1).clamp(min=0.0) + 1e-6)

        crystal = torch.cat([f_k1p, f_k2, f_k3], dim=1)

        # Separate Dense Fluid residual: 1st-order L1 continuous Fisher Vector (V * D)
        res1 = (gamma.unsqueeze(-1) * diff).mean(dim=1).reshape(B, -1)
        fluid = torch.sign(res1) * torch.sqrt(res1.abs() + 1e-6)
        return crystal, fluid


@torch.no_grad()
def extract_all_features(mod, D_arr, P_arr, reach_t, batch=128):
    mod.eval()
    cs, fs = [], []
    for i in range(0, len(D_arr), batch):
        xd = torch.from_numpy(D_arr[i:i+batch]).to(DEVICE)
        pg = torch.from_numpy(P_arr[i:i+batch]).to(DEVICE)
        c, f = mod.compute_crystal_and_fluid(xd, pg, reach_t)
        cs.append(c.cpu().numpy())
        fs.append(f.cpu().numpy())
    return np.concatenate(cs, axis=0).astype(np.float64), np.concatenate(fs, axis=0).astype(np.float64)


def score_cmi_with_rademacher_kraft_floor(logits, F_std, y, active_set, layer_idx, rng, n_null=32):
    """Exact 1-step Fisher/Rao CMI bits + Rademacher wild-bootstrap max-null + telescoping Kraft surcharge."""
    N, M = F_std.shape
    p = sigmoid(logits)
    r = y - p
    v = p * (1.0 - p)
    g = r @ F_std
    fish = (v @ (F_std * F_std)) + 1e-6
    cmi_bits = (g * g) / (2.0 * fish) / math.log(2.0)

    null_max = []
    for _ in range(n_null):
        sgn = rng.choice(np.array([-1.0, 1.0]), size=N)
        gn = (r * sgn) @ F_std
        cn = (gn * gn) / (2.0 * fish) / math.log(2.0)
        for idx in active_set:
            cn[idx] = 0.0
        null_max.append(float(np.max(cn)))
    # Search-calibrated sampling floor + telescoping Kraft round tax log2(l*(l+1))
    base_floor = float(np.quantile(null_max, 0.95))
    kraft_tax = math.log2(float(layer_idx * (layer_idx + 1)))
    total_floor = base_floor + kraft_tax

    net = cmi_bits - total_floor
    for idx in active_set:
        net[idx] = -1e18
        cmi_bits[idx] = 0.0
    return net, total_floor, base_floor, cmi_bits


def convex_joint_solve(F_tr, y_tr, active_ids, l2_reg=0.025):
    """Convex unfactorized L-BFGS logistic back-solve across all active Crystal layers."""
    N = len(y_tr)
    X = F_tr[:, active_ids]
    K = X.shape[1]

    def fg(params):
        w, b = params[:-1], params[-1]
        lg = X @ w + b
        p = sigmoid(lg)
        loss = float(np.mean(np.logaddexp(0.0, lg) - y_tr * lg)) + 0.5 * l2_reg * float(np.sum(w * w))
        diff = (p - y_tr) / float(N)
        gw = X.T @ diff + l2_reg * w
        gb = np.array([float(np.sum(diff))])
        return loss, np.concatenate([gw, gb])

    opt = minimize(fg, np.zeros(K + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    return opt.x[:-1], float(opt.x[-1])


def gentle_alphabet_step(mod, active_ids, w_init, b_init, mean_tr, std_tr,
                         D_tr, P_tr, y_tr, reach_t, steps=18, lr=1.2e-2, anchor_lam=3.5e-2, l2_reg=2.5e-2):
    """Interleaved Gap-2 step: jointly refine continuous alphabet (mus, log_sigs, edge_mus)
    and active Crystal weights along the current residual with proximal anchoring!"""
    mod.train()
    w_param = nn.Parameter(torch.tensor(w_init, dtype=torch.float32, device=DEVICE))
    b_param = nn.Parameter(torch.tensor(b_init, dtype=torch.float32, device=DEVICE))
    idx_t = torch.tensor(active_ids, dtype=torch.long, device=DEVICE)
    mu_t = torch.tensor(mean_tr[active_ids], dtype=torch.float32, device=DEVICE)
    sd_t = torch.tensor(std_tr[active_ids], dtype=torch.float32, device=DEVICE)

    opt = torch.optim.AdamW([
        {"params": [w_param, b_param], "lr": lr * 1.5, "weight_decay": 0.0},
        {"params": [mod.mus, mod.log_sigs, mod.edge_mus, mod.edge_log_sigs], "lr": lr, "weight_decay": 1e-4},
    ])
    N = len(y_tr)
    rng = np.random.default_rng(SEED + len(active_ids))
    for ep in range(steps):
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
            loss = (F.binary_cross_entropy_with_logits(lg, yb)
                    + 0.5 * l2_reg * (w_param * w_param).sum()
                    + anchor_lam * ((mod.mus - mod.init_mus_buf) ** 2).mean()
                    + anchor_lam * ((mod.edge_mus - mod.init_edge_buf) ** 2).mean())
            loss.backward()
            opt.step()
    mod.eval()


def run_layer_cake(tag, init_mus, init_log_sigs, keys_k2, keys_k3,
                   D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
                   interleave_alphabet=False, max_layers=6, per_layer_k=12, l2_reg=0.025):
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    mod = CrystalAlphabetModule(init_mus, init_log_sigs, INIT_FIBER_EDGES, keys_k2, keys_k3).to(DEVICE)

    p0 = float(np.mean(y_tr))
    b = math.log(p0 / (1.0 - p0))
    active_ids = []
    w = np.zeros(0, dtype=np.float64)
    best_va_nll = float(log_loss(y_va, sigmoid(np.full(len(y_va), b))))
    best_state = None
    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        C_tr_raw, _ = extract_all_features(mod, D_tr, P_tr, reach_t)
        C_va_raw, _ = extract_all_features(mod, D_va, P_va, reach_t)
        sc = StandardScaler().fit(C_tr_raw)
        C_tr = sc.transform(C_tr_raw)
        C_va = sc.transform(C_va_raw)

        lg_tr = (C_tr[:, active_ids] @ w + b) if active_ids else np.full(len(y_tr), b)
        net, total_floor, base_floor, raw_cmi = score_cmi_with_rademacher_kraft_floor(
            lg_tr, C_tr, y_tr, set(active_ids), layer_idx=layer, rng=rng,
        )
        top_cmi = float(np.max(raw_cmi))
        clearing = [int(i) for i in np.argsort(-net) if net[i] > 0.0][:per_layer_k]

        if not clearing:
            stop_reason = f"cmi_sampling_floor_at_layer_{layer}"
            break

        cand_active = active_ids + clearing
        w_new, b_new = convex_joint_solve(C_tr, y_tr, cand_active, l2_reg=l2_reg)

        # Explaining-away pruning (drop obsolete early proxies whose joint weight collapsed!)
        keep_mask = np.abs(w_new) >= 0.015
        n_pruned = int(np.sum(~keep_mask))
        if n_pruned > 0 and np.sum(keep_mask) >= 4:
            cand_active = [cand_active[i] for i in range(len(cand_active)) if keep_mask[i]]
            w_new, b_new = convex_joint_solve(C_tr, y_tr, cand_active, l2_reg=l2_reg)

        # Optional Gap-2 Interleaved Alphabet Refinement (shift continuous atoms on GPU, then re-solve!)
        if interleave_alphabet:
            gentle_alphabet_step(
                mod, cand_active, w_new, b_new, sc.mean_, sc.scale_,
                D_tr, P_tr, y_tr, reach_t, steps=18, lr=1.2e-2, anchor_lam=3.5e-2, l2_reg=l2_reg,
            )
            C_tr_raw, _ = extract_all_features(mod, D_tr, P_tr, reach_t)
            C_va_raw, _ = extract_all_features(mod, D_va, P_va, reach_t)
            sc = StandardScaler().fit(C_tr_raw)
            C_tr, C_va = sc.transform(C_tr_raw), sc.transform(C_va_raw)
            w_new, b_new = convex_joint_solve(C_tr, y_tr, cand_active, l2_reg=l2_reg)

        z_va = C_va[:, cand_active] @ w_new + b_new
        va_nll = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        va_auc = float(roc_auc_score(y_va, sigmoid(z_va)))

        history.append({
            "layer": layer,
            "n_added": len(clearing),
            "n_pruned": n_pruned,
            "n_active": len(cand_active),
            "top_cmi_bits": round(top_cmi, 2),
            "sampling_floor_bits": round(total_floor, 2),
            "val_auc": round(va_auc, 4),
            "val_nll": round(va_nll, 4),
        })

        if va_nll < best_va_nll - 1e-4:
            best_va_nll = va_nll
            active_ids, w, b = cand_active, w_new, b_new
            best_state = {
                "mod": {k: v.cpu().clone() for k, v in mod.state_dict().items()},
                "active_ids": list(active_ids),
                "w": w.copy(),
                "b": float(b),
            }
        else:
            stop_reason = f"val_mdl_floor_at_layer_{layer}"
            break

    # Restore best Layer-Cake checkpoint and evaluate once on locked Test + Rot90
    if best_state is not None:
        mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state["mod"].items()})
        active_ids, w, b = best_state["active_ids"], best_state["w"], best_state["b"]

    C_tr_raw, FL_tr = extract_all_features(mod, D_tr, P_tr, reach_t)
    C_va_raw, FL_va = extract_all_features(mod, D_va, P_va, reach_t)
    C_te_raw, FL_te = extract_all_features(mod, D_te, P_te, reach_t)
    C_rot_raw, FL_rot = extract_all_features(mod, D_rot, P_rot, reach_t)

    sc = StandardScaler().fit(C_tr_raw)
    C_tr, C_va, C_te, C_rot = sc.transform(C_tr_raw), sc.transform(C_va_raw), sc.transform(C_te_raw), sc.transform(C_rot_raw)
    z_tr = C_tr[:, active_ids] @ w + b
    z_va = C_va[:, active_ids] @ w + b
    z_te = C_te[:, active_ids] @ w + b
    z_rot = C_rot[:, active_ids] @ w + b

    # Count selected feature breakdown (k1_peaks vs k2 vs k3)
    n_k1p = 2 * mod.V
    fams = {
        "k1_peaks": sum(1 for i in active_ids if i < n_k1p),
        "k2_fiber": sum(1 for i in active_ids if n_k1p <= i < n_k1p + mod.n_k2),
        "k3_fiber": sum(1 for i in active_ids if i >= n_k1p + mod.n_k2),
    }

    metrics = {
        "n_layers": len(history),
        "stop_reason": stop_reason,
        "n_readout_params": int(len(active_ids) + 1),
        "selected_families": fams,
        "val": eval_probs(y_va, sigmoid(z_va)),
        "test_clean": eval_probs(y_te, sigmoid(z_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(z_rot)),
        "rot90_logit_r": round(float(np.corrcoef(z_te, z_rot)[0, 1]), 4),
        "layer_history": history,
    }
    print(f"  {tag:44s} (L={metrics['n_layers']}, p={metrics['n_readout_params']:3d}, {fams}) | "
          f"Val={metrics['val']['auc']:.4f} | Test={metrics['test_clean']['auc']:.4f} "
          f"(Sph={metrics['test_clean']['sphynx_recall']:.3f}, cat85={metrics['test_clean']['cat85']:.3f}) | "
          f"Rot90={metrics['test_rot90']['auc']:.4f} (r={metrics['rot90_logit_r']:.3f}) [{stop_reason}]")
    return metrics, (z_tr, z_va, z_te, z_rot), (FL_tr, FL_va, FL_te, FL_rot)


def fit_1bit_fluid_on_crystal(tag, z_crys_tuple, FL_tuple, y_tr, y_va, y_te, br_te):
    """Gap-3 Honest 1-Bit Crystal + Fluid Hybrid:
    Fits ONE dense L2-shrinkage Fluid layer on the continuous L1 residual (with C & blend alpha
    chosen strictly on Val), gated by exact held-out Val MDL bit gain > 1.0 bit!"""
    z_tr_c, z_va_c, z_te_c, z_rot_c = z_crys_tuple
    FL_tr, FL_va, FL_te, FL_rot = FL_tuple

    sc_f = StandardScaler().fit(FL_tr)
    X_tr = sc_f.transform(FL_tr)
    X_va = sc_f.transform(FL_va)
    X_te = sc_f.transform(FL_te)
    X_rot = sc_f.transform(FL_rot)

    # Fit Fluid-only logistic (L2 shrinkage) with C tuned strictly on Val
    best_c, best_va_nl_fl, best_lr = None, 1e9, None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        lr = LogisticRegression(C=C, max_iter=1000).fit(X_tr, y_tr)
        nl = float(log_loss(y_va, lr.predict_proba(X_va)[:, 1]))
        if nl < best_va_nl_fl:
            best_va_nl_fl, best_c, best_lr = nl, C, lr

    zf_va = best_lr.decision_function(X_va)
    zf_te = best_lr.decision_function(X_te)
    zf_rot = best_lr.decision_function(X_rot)

    # Joint 2-parameter convex calibration (alpha * z_crystal + beta * z_fluid + b) fit on Val?
    # Better: fit residual Fluid directly on Train with Crystal logit as FIXED offset (ZERO Val leakage!)
    def _fit_offset_fluid(C_val):
        l2 = 1.0 / (2.0 * C_val * len(y_tr))
        D_f = X_tr.shape[1]
        def fg(params):
            w_f, b_f = params[:-1], params[-1]
            lg = z_tr_c + X_tr @ w_f + b_f
            p = sigmoid(lg)
            loss = float(np.mean(np.logaddexp(0.0, lg) - y_tr * lg)) + 0.5 * l2 * float(np.sum(w_f * w_f))
            diff = (p - y_tr) / float(len(y_tr))
            return loss, np.concatenate([X_tr.T @ diff + l2 * w_f, [float(np.sum(diff))]])
        opt = minimize(fg, np.zeros(D_f + 1), jac=True, method="L-BFGS-B", options={"maxiter": 80})
        return opt.x[:-1], float(opt.x[-1])

    best_hyb_c, best_hyb_nl, best_wf, best_bf = None, 1e9, None, 0.0
    for C in [0.003, 0.01, 0.03, 0.1, 0.3]:
        wf, bf = _fit_offset_fluid(C)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va_c + X_va @ wf + bf), 1e-6, 1 - 1e-6)))
        if nl < best_hyb_nl:
            best_hyb_nl, best_hyb_c, best_wf, best_bf = nl, C, wf, bf

    crys_va_nl = float(log_loss(y_va, np.clip(sigmoid(z_va_c), 1e-6, 1 - 1e-6)))
    val_mdl_gain_bits = float((crys_va_nl - best_hyb_nl) * len(y_va) / math.log(2.0))
    use_fluid = val_mdl_gain_bits > 1.0  # exact 1-bit switch!

    if use_fluid:
        zh_va = z_va_c + X_va @ best_wf + best_bf
        zh_te = z_te_c + X_te @ best_wf + best_bf
        zh_rot = z_rot_c + X_rot @ best_wf + best_bf
    else:
        zh_va, zh_te, zh_rot = z_va_c, z_te_c, z_rot_c

    fluid_only = {
        "best_C": best_c,
        "n_readout_params": int(X_tr.shape[1] + 1),
        "val": eval_probs(y_va, sigmoid(zf_va)),
        "test_clean": eval_probs(y_te, sigmoid(zf_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(zf_rot)),
        "rot90_logit_r": round(float(np.corrcoef(zf_te, zf_rot)[0, 1]), 4),
    }
    hybrid = {
        "best_C": best_hyb_c,
        "val_mdl_gain_bits": round(val_mdl_gain_bits, 2),
        "fluid_switch_on": bool(use_fluid),
        "n_fluid_params": int(X_tr.shape[1] + 1),
        "val": eval_probs(y_va, sigmoid(zh_va)),
        "test_clean": eval_probs(y_te, sigmoid(zh_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(zh_rot)),
        "rot90_logit_r": round(float(np.corrcoef(zh_te, zh_rot)[0, 1]), 4),
    }
    print(f"  {tag + ' (Fluid-Only)':44s} (C={best_c:<5}) | Val={fluid_only['val']['auc']:.4f} | "
          f"Test={fluid_only['test_clean']['auc']:.4f} (Sph={fluid_only['test_clean']['sphynx_recall']:.3f}, cat85={fluid_only['test_clean']['cat85']:.3f}) | "
          f"Rot90={fluid_only['test_rot90']['auc']:.4f} (r={fluid_only['rot90_logit_r']:.3f})")
    print(f"  {tag + ' (1-Bit Crystal+Fluid)':44s} (dB={val_mdl_gain_bits:+5.1f}b) | Val={hybrid['val']['auc']:.4f} | "
          f"Test={hybrid['test_clean']['auc']:.4f} (Sph={hybrid['test_clean']['sphynx_recall']:.3f}, cat85={hybrid['test_clean']['cat85']:.3f}) | "
          f"Rot90={hybrid['test_rot90']['auc']:.4f} (r={hybrid['rot90_logit_r']:.3f})")
    return fluid_only, hybrid


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | UR-AUTOSEED v6 (Fiber-Permutation SE(2) Exchangeability + Interleaved CMI Layer-Cake + 1-Bit Crystal/Fluid)")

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
    print(f"1. Centered Curvelet+Color+Fiber (29D, Rot90 node cos={rot90_cos:.4f}) + GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Direct 3-Way Null Diagnostic (Gap 4 proof on 180 real Train images!)
    print("2. Running 3-Way Spatial Null Diagnostic (Leaky Frozen-Edge vs Purely Radial vs SE(2) Fiber-Permutation)...")
    t2 = time.time()
    disc_idx = rng.choice(N_tr, size=180, replace=False)
    disc_labs = [gmm.predict(D_tr[i]) for i in disc_idx]
    disc_ths = [th_tr[i] for i in disc_idx]
    null_diag, fiber_pools, obs_keys = run_three_way_null_diagnostic(coords, disc_labs, disc_ths, r0=r0, seed=SEED)
    for kk, info in null_diag.items():
        print(f"   {kk}: Leaky={info['leaky_frozen_edge']['het_gapped_sig']:2d} het-sig (raw={info['leaky_frozen_edge']['raw_sig']:2d}) | "
              f"Radial={info['purely_radial']['het_gapped_sig']:2d} het-sig (raw={info['purely_radial']['raw_sig']:2d}) | "
              f"SE(2) Fiber={info['fiber_permutation_SE2']['het_gapped_sig']:2d} het-sig (raw={info['fiber_permutation_SE2']['raw_sig']:2d})")
    print(f"   3-way discovery diagnostic finished in {time.time()-t2:.1f}s")

    as_k2, as_k3 = fiber_pools[2], fiber_pools[3]
    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [obs_keys[2][i] for i in rng_ctrl.choice(len(obs_keys[2]), size=len(as_k2), replace=False)]
    rand_k3 = [obs_keys[3][i] for i in rng_ctrl.choice(len(obs_keys[3]), size=len(as_k3), replace=False)]

    # 3. Clean Ablation Suite (Zero Rube Goldberg Gadgets!)
    print("\n3. PURE FIBER-EXCHANGEABLE AUTOSEED & INTERLEAVED CMI LAYER-CAKE ABLATIONS...")
    results = {}

    # 3a. Pure Frozen Fiber-Autoseed k=2,3 ONLY vs Matched Random (direct test of Gap 4!)
    for tag_k, k2_use, k3_use in [
        ("V6_M1_Frozen_FiberAutoseed_k2k3", as_k2, as_k3),
        ("V6_R1_Frozen_RandomFiber_k2k3", rand_k2, rand_k3),
    ]:
        mod_f = CrystalAlphabetModule(init_mus, init_log_sigs, INIT_FIBER_EDGES, k2_use, k3_use).to(DEVICE)
        C_tr_r, _ = extract_all_features(mod_f, D_tr, P_tr, reach_t)
        C_va_r, _ = extract_all_features(mod_f, D_va, P_va, reach_t)
        C_te_r, _ = extract_all_features(mod_f, D_te, P_te, reach_t)
        C_rot_r, _ = extract_all_features(mod_f, D_rot, P_rot, reach_t)
        # Drop k1_peaks (0..2*V-1) -> strictly k=2 + k=3 only!
        sl = slice(2 * V, C_tr_r.shape[1])
        sc_k = StandardScaler().fit(C_tr_r[:, sl])
        X_tr_k, X_va_k, X_te_k, X_rot_k = sc_k.transform(C_tr_r[:, sl]), sc_k.transform(C_va_r[:, sl]), sc_k.transform(C_te_r[:, sl]), sc_k.transform(C_rot_r[:, sl])
        w_k, b_k = convex_joint_solve(X_tr_k, y_tr, list(range(X_tr_k.shape[1])), l2_reg=0.05)
        z_va_k, z_te_k, z_rot_k = X_va_k @ w_k + b_k, X_te_k @ w_k + b_k, X_rot_k @ w_k + b_k
        results[tag_k] = {
            "n_readout_params": int(len(w_k) + 1),
            "val": eval_probs(y_va, sigmoid(z_va_k)),
            "test_clean": eval_probs(y_te, sigmoid(z_te_k), br_te),
            "test_rot90": eval_probs(y_te, sigmoid(z_rot_k)),
            "rot90_logit_r": round(float(np.corrcoef(z_te_k, z_rot_k)[0, 1]), 4),
        }
        m = results[tag_k]
        print(f"  {tag_k:44s} (p={m['n_readout_params']:3d}) | Val={m['val']['auc']:.4f} | "
              f"Test={m['test_clean']['auc']:.4f} (Sph={m['test_clean']['sphynx_recall']:.3f}, cat85={m['test_clean']['cat85']:.3f}) | "
              f"Rot90={m['test_rot90']['auc']:.4f} (r={m['rot90_logit_r']:.3f})")

    # 3b. Frozen-Alphabet CMI Layer-Cake (Exp 7B reproduction on pure Crystal pool)
    results["V6_M2_Frozen_LayerCake_CMI"], z_m2, fl_m2 = run_layer_cake(
        "V6_M2_Frozen_LayerCake_CMI", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_alphabet=False, max_layers=6, per_layer_k=12,
    )

    # 3c. Interleaved Alphabet-Adaptive CMI Layer-Cake (Gap 2!) vs Matched Random Control!
    results["V6_M3_Interleaved_LayerCake_CMI"], z_m3, fl_m3 = run_layer_cake(
        "V6_M3_Interleaved_LayerCake_CMI", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_alphabet=True, max_layers=6, per_layer_k=12,
    )
    results["V6_R3_Interleaved_Random_Ctrl"], z_r3, fl_r3 = run_layer_cake(
        "V6_R3_Interleaved_Random_Ctrl", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, P_tr, y_tr, D_va, P_va, y_va, D_te, P_te, y_te, br_te, D_rot, P_rot, reach_t,
        interleave_alphabet=True, max_layers=6, per_layer_k=12,
    )

    # 3d. Honest 1-Bit Crystal + Fluid Phase-Boundary Hybrid (Gap 3!) + Fluid-Only + Random-Crystal+Fluid
    print("\n4. HONEST 1-BIT CRYSTAL + FLUID PHASE-BOUNDARY ROUTING (Gap 3)...")
    results["V6_M4_Fluid_Only_Interleaved"], results["V6_M4_1Bit_CrystalPlusFluid"] = fit_1bit_fluid_on_crystal(
        "V6_M4_Autoseed", z_m3, fl_m3, y_tr, y_va, y_te, br_te,
    )
    results["V6_M4f_Fluid_Only_Frozen"], results["V6_M4f_1Bit_FrozenCrysPlusFluid"] = fit_1bit_fluid_on_crystal(
        "V6_M4f_Frozen", z_m2, fl_m2, y_tr, y_va, y_te, br_te,
    )
    _, results["V6_R4_1Bit_RandomCrystalPlusFluid"] = fit_1bit_fluid_on_crystal(
        "V6_R4_Random", z_r3, fl_r3, y_tr, y_va, y_te, br_te,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "frontend": {"dim": 29, "rot90_node_cosine_invariance": round(rot90_cos, 4), "V_prototypes": V},
        "three_way_null_diagnostic": null_diag,
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v6_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v6 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
