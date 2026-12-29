#!/usr/bin/env python3
"""True Combined Prediction-Guided Ur-Autoseed:
Actual `autoseed_graph` C-Core Spatial-Null Peak+Shoulder Discovery + Differentiable Soft Graph-PWM
+ Joint Prediction-Guided Shifting of Discovered Peaks, Shoulders, & SIM(2) Relation Centers!

Directly compares (on the EXACT SAME strict zero-homology Oxford-IIIT Pet split:
Train=2480, Val=600 unseen furry, Test=600 w/ 100 unseen hairless Sphynx + Rot90 OOD):
  [A] Frozen `autoseed_graph` Ur-Autoseed (sparse FWER-sig k=2 & k=3 peaks+shoulders from
      `permuted_labels` spatial null, scored via Soft Graph-PWM — NO prediction shifting)
  [B] Prediction-Guided `autoseed_graph` Ur-Autoseed (EXACT SAME sparse `autoseed_graph` motifs,
      now jointly moving prototype centers mu_v, scales sigma_v, and SIM(2) edge centers e_c!)
  [C1/C2] Matched-Size Unfiltered/Random Graph-Motif Control (same dim as [A]/[B], drawn from
      random observed motifs instead of `autoseed_graph` peaks+shoulders — Frozen & Pred-Guided!)
  [D1/D2] Full Ur-Autoseed (L1 Soft Curvelet + sparse `autoseed_graph` L2+L3 — Frozen & Pred-Guided)
  [E1/E2] Matched-Size Random-Motif + L1 Control (Frozen & Pred-Guided)

Cleanly tests TWO questions independently:
  Q1: Does Prediction-Guided shifting actually improve true `autoseed_graph` constellations?
  Q2: Does `autoseed_graph` peak+shoulder seeding beat matched-size random/unfiltered graph motifs?
"""
import io
import json
import math
import os
import sys
import time
import warnings
from collections import Counter

import networkx as nx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from autoseed_graph.shoulders import StreamingNullStats, screen_motifs

warnings.filterwarnings("ignore")

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-ur-autoseed/experiments/ur_autoseed"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20261229


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_exact_same_split(size=128):
    tbl = pq.read_table(PET_PARQUET, columns=["image", "image_id", "label_cat_dog"])
    ids = tbl["image_id"].to_pylist()
    is_dog = tbl["label_cat_dog"].to_pylist()
    img_col = tbl["image"].to_pylist()

    breeds = ["_".join(iid.split("_")[:-1]) for iid in ids]
    cat_breeds = sorted({b for b, d in zip(breeds, is_dog) if d == 0})
    dog_breeds = sorted({b for b, d in zip(breeds, is_dog) if d == 1})

    rng = np.random.default_rng(42)
    other_cats = [b for b in cat_breeds if b != "Sphynx"]
    rng.shuffle(other_cats)
    dogs_shuf = list(dog_breeds)
    rng.shuffle(dogs_shuf)

    test_breeds = {"Sphynx", other_cats[0]} | set(dogs_shuf[:4])
    val_breeds = set(other_cats[1:3]) | set(dogs_shuf[4:8])
    train_breeds = (set(cat_breeds) | set(dog_breeds)) - test_breeds - val_breeds

    def decode(idx):
        im = Image.open(io.BytesIO(img_col[idx]["bytes"])).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    splits = {"train": [], "val": [], "test": []}
    for i, (b, d) in enumerate(zip(breeds, is_dog)):
        y = 1 - int(d)
        if b in train_breeds:
            splits["train"].append((i, y, b))
        elif b in val_breeds:
            splits["val"].append((i, y, b))
        else:
            splits["test"].append((i, y, b))

    def mat(items):
        return (np.stack([decode(i) for i, _, _ in items], axis=0),
                np.array([y for _, y, _ in items], dtype=np.int64),
                [b for _, _, b in items])

    X_tr, y_tr, br_tr = mat(splits["train"])
    X_va, y_va, br_va = mat(splits["val"])
    X_te, y_te, br_te = mat(splits["test"])
    X_rot = np.rot90(X_te, k=1, axes=(1, 2)).copy()
    return (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot


class DenseCurveletGridFrontend(nn.Module):
    """Dense 8x8 (= 64 node) multi-scale Curvelet + Ring-DoG + OpponentColor SIM(2) graph frontend."""
    def __init__(self, sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45):
        super().__init__()
        self.sigmas = sigmas
        self.L = L
        self.re_kernels = nn.ParameterList()
        self.im_kernels = nn.ParameterList()
        self.ksizes = []
        for s in sigmas:
            ksize = int(math.ceil(2.8 * s / aspect)) * 2 + 1
            ksize = min(ksize, 27)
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

    @torch.no_grad()
    def extract_dense_grid(self, X_rgb, grid_n=8, batch=64):
        N, H, W, _ = X_rgb.shape
        K = grid_n * grid_n
        coords_1d = np.linspace(12.0, H - 12.0, grid_n, dtype=np.float32)
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        coords = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
        ys_i = np.round(coords[:, 1]).astype(np.int64)
        xs_i = np.round(coords[:, 0]).astype(np.int64)
        rad_norm = np.sqrt(((coords[:, 0] - H / 2.0) ** 2 + (coords[:, 1] - W / 2.0) ** 2)) / (H / 2.0)

        diff = coords[None, :, :] - coords[:, None, :]
        dist_mat = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12).astype(np.float32)
        phi_mat = (np.arctan2(diff[..., 1], diff[..., 0]) % math.pi).astype(np.float32)

        all_descs, all_thetas = [], []
        for start in range(0, N, batch):
            xb = torch.from_numpy(X_rgb[start:start+batch]).to(DEVICE)
            R, G, B = xb[..., 0], xb[..., 1], xb[..., 2]
            Lum = (0.299 * R + 0.587 * G + 0.114 * B)[:, None, :, :]
            RG = ((R - G) / math.sqrt(2.0))[:, None, :, :]
            BY = ((R + G - 2.0 * B) / math.sqrt(6.0))[:, None, :, :]
            opp = torch.cat([Lum, RG, BY], dim=1)
            o_r1 = F.avg_pool2d(opp, 5, stride=1, padding=2)
            o_r2 = F.avg_pool2d(opp, 11, stride=1, padding=5)
            o_r3 = F.avg_pool2d(opp, 21, stride=1, padding=10)
            l_var = (F.avg_pool2d(Lum * Lum, 13, stride=1, padding=6)
                     - F.avg_pool2d(Lum, 13, stride=1, padding=6) ** 2).clamp(min=0.0).sqrt()

            scale_mags = []
            for j in range(len(self.sigmas)):
                pad = self.ksizes[j] // 2
                re = F.conv2d(Lum, self.re_kernels[j], padding=pad)
                im = F.conv2d(Lum, self.im_kernels[j], padding=pad)
                mag = torch.sqrt(re * re + im * im + 1e-8)
                scale_mags.append(F.avg_pool2d(mag, 9, stride=1, padding=4))

            dom_ang = (scale_mags[1] + scale_mags[2]).argmax(dim=1)
            ang_g = dom_ang[:, ys_i, xs_i].cpu().numpy()
            thetas_g = (ang_g.astype(np.float32) * (math.pi / self.L))

            m_nps = [m[:, :, ys_i, xs_i].cpu().numpy() for m in scale_mags]
            o1_g = o_r1[:, :, ys_i, xs_i].cpu().numpy()
            o2_g = o_r2[:, :, ys_i, xs_i].cpu().numpy()
            o3_g = o_r3[:, :, ys_i, xs_i].cpu().numpy()
            lv_g = l_var[:, 0, ys_i, xs_i].cpu().numpy()

            B_cur = len(ang_g)
            descs_b = np.zeros((B_cur, K, 29), dtype=np.float32)
            for bi in range(B_cur):
                for ki in range(K):
                    a = int(ang_g[bi, ki])
                    profs, energies = [], []
                    for mj in m_nps:
                        v = np.roll(mj[bi, :, ki], -a)
                        sp = np.array([v[0], 0.5*(v[1]+v[7]), 0.5*(v[2]+v[6]), 0.5*(v[3]+v[5]), v[4]], dtype=np.float32)
                        s_tot = float(sp.sum()) + 1e-6
                        profs.append(sp / s_tot)
                        energies.append(math.log(s_tot + 1e-3))
                    c1, c2, c3 = o1_g[bi, :, ki], o2_g[bi, :, ki], o3_g[bi, :, ki]
                    descs_b[bi, ki] = np.concatenate([
                        profs[0], profs[1], profs[2],
                        np.array(energies, dtype=np.float32),
                        c1, c1 - c2, c2 - c3,
                        np.array([lv_g[bi, ki], rad_norm[ki]], dtype=np.float32),
                    ])
            all_descs.append(descs_b)
            all_thetas.append(thetas_g)

        descs = np.concatenate(all_descs, axis=0)
        thetas = np.concatenate(all_thetas, axis=0)

        dth = np.abs(thetas[:, None, :] - thetas[:, :, None]) % math.pi
        dth = np.minimum(dth, math.pi - dth)
        dphi = np.abs(phi_mat[None, :, :] - thetas[:, :, None]) % math.pi
        dphi = np.minimum(dphi, math.pi - dphi)

        reach = np.exp(-np.maximum(0.0, dist_mat - 36.0) ** 2 / (2.0 * 10.0 ** 2))
        reach[dist_mat > 52.0] = 0.0
        np.fill_diagonal(reach, 0.0)

        rel_geom = np.stack([
            np.broadcast_to(dist_mat[None, :, :] / 40.0, (N, K, K)),
            dth / (math.pi / 2.0),
            dphi / (math.pi / 2.0),
        ], axis=-1).astype(np.float32)
        return descs, rel_geom, reach.astype(np.float32), dist_mat


def build_discrete_dense_graph(node_labels, rel_geom_i, dist_mat, edge_centers, k_near=4):
    """Builds the MAP discrete graph on the 8x8 grid for `autoseed_graph` discovery.
    Edge labels 1..E_ch correspond 1-to-1 to the E_ch smooth SIM(2) RBF edge centers!"""
    K = len(node_labels)
    G = nx.DiGraph()
    for i in range(K):
        G.add_node(i, label=int(node_labels[i]))
    # Pairwise nearest edge center for each active grid neighbor (4 nearest + 1 mid-range diagonal)
    for i in range(K):
        d_row = dist_mat[i].copy()
        d_row[i] = 1e9
        order = np.argsort(d_row)
        nbrs = list(order[:k_near])
        mid_cands = [int(j) for j in order[k_near:] if 28.0 <= d_row[j] <= 42.0]
        if mid_cands:
            nbrs.append(mid_cands[0])
        for j in nbrs:
            j = int(j)
            rg = rel_geom_i[i, j]  # (3,)
            el = 1 + int(np.argmin(((edge_centers - rg[None, :]) ** 2).sum(axis=-1)))
            G.add_edge(i, j, elabel=el)
    return G


def discover_dense_spatial_null_autoseed(graphs, k, n_null=29, min_count=4, seed=SEED):
    """Runs ACTUAL `autoseed_graph` C core (`fastmotifs` + `permuted_labels` spatial null +
    calibrated `shoulders`) on the Dense 8x8 image graphs (ZERO labels!)."""
    U_obs = nx.DiGraph()
    offset = 0
    for img_id, G in enumerate(graphs):
        for n, data in G.nodes(data=True):
            U_obs.add_node(n + offset, label=data["label"], img_id=img_id)
        for u, v, data in G.edges(data=True):
            U_obs.add_edge(u + offset, v + offset, elabel=data["elabel"])
        offset += G.number_of_nodes()

    obs_c, _ = fm.count_fragments(U_obs, k=k, label="label", edge_label="elabel", min_count=min_count)
    st = StreamingNullStats(n_null, strata_cuts=(16,))
    st.add_row(0, obs_c)
    stratum_fn = lambda u: U_obs.nodes[u]["img_id"]
    for r in range(1, n_null + 1):
        G_null = ag.permuted_labels(
            U_obs, swaps_per_node=3, tol=None, seed=seed + 100 * k + r,
            label="label", stratum=stratum_fn,
        )
        nc, _ = fm.count_fragments(G_null, k=k, label="label", edge_label="elabel", min_count=1)
        st.add_row(r, nc)
    stats = st.finalize()
    res = screen_motifs(
        obs_c, stats=stats, alpha=0.05, min_count=min_count,
        include_shoulders=True, neighbourhood="autoseed",
    )
    sig_peaks = [r["key"] for r in res["peaks"] if r["significant"]]
    sig_shoulders = [r["key"] for r in res["shoulders"] if r["significant"]]
    selected = [r["key"] for r in res["selected"]]
    all_obs_keys = list(obs_c.keys())
    return {
        "observed_keys": len(obs_c),
        "n_sig_peaks": len(sig_peaks),
        "n_sig_shoulders": len(sig_shoulders),
        "selected": selected,
        "all_obs_keys": all_obs_keys,
    }


class TrueSparseUrAutoseedModel(nn.Module):
    """Differentiable Soft Graph-PWM model initialized EXCLUSIVELY from a sparse list of
    `autoseed_graph`-discovered k=2 and k=3 motifs (peaks + shoulders), optionally with L1!
    Every single k=2 dyad and k=3 triad is a genuine motif key from `autoseed_graph`,
    and its continuous prototype centers (mus, log_sigs) & SIM(2) edge centers (edge_mus,
    edge_log_sigs) can be held FROZEN or moved JOINTLY via Prediction-Guided residual descent!"""
    def __init__(self, init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3, include_l1=False):
        super().__init__()
        V, D = init_mus.shape
        E_ch = init_edge_c.shape[0]
        self.V = V
        self.D = D
        self.E_ch = E_ch
        self.include_l1 = include_l1

        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        self.edge_mus = nn.Parameter(torch.from_numpy(init_edge_c.astype(np.float32)))
        self.edge_log_sigs = nn.Parameter(torch.full((E_ch, 3), math.log(0.38), dtype=torch.float32))

        # Store sparse k=2 and k=3 motif specs as integer buffers for fast vectorized GPU ops!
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

        l1_dim = (V * 2 + V * D) if include_l1 else 0
        total_dim = l1_dim + self.n_k2 + self.n_k3
        self.head = nn.Linear(total_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, X_desc, rel_geom, reach):
        B, K, D = X_desc.shape
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)  # (B, K, V, D)
        inv_var = torch.exp(-2.0 * self.log_sigs.clamp(-1.5, 1.5)).unsqueeze(0).unsqueeze(0)
        log_k = -0.5 * (diff * diff * inv_var).sum(dim=-1)               # (B, K, V)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)              # (B, K, V)
        peak_act = torch.exp((log_k / D).clamp(-10.0, 0.0))

        # Soft SIM(2) edge channels W: (B, K, K, E_ch + 1) where index 0 = unconstrained reach mask (for absent edge=0!)
        ediff = rel_geom.unsqueeze(3) - self.edge_mus[None, None, None, :, :]
        e_inv = torch.exp(-2.0 * self.edge_log_sigs.clamp(-1.5, 1.0))[None, None, None, :, :]
        W_e = torch.exp(-0.5 * (ediff * ediff * e_inv).sum(dim=-1)) * reach[None, :, :, None]  # (B, K, K, E_ch)
        eye_off = (1.0 - torch.eye(K, device=X_desc.device))[None, :, :, None].expand(B, K, K, 1)
        W_all = torch.cat([eye_off, W_e], dim=-1)  # index 0 = no edge constraint (off-diag 1), 1..E_ch = smooth RBF edge!
        W_all_T = W_all.transpose(1, 2)

        parts = []
        if self.include_l1:
            l1_mean = peak_act.mean(dim=1)
            l1_max = peak_act.max(dim=1).values
            res1 = (gamma.unsqueeze(-1) * diff).mean(dim=1).reshape(B, -1)
            f_l1 = torch.cat([l1_mean, l1_max, res1], dim=1)
            f_l1 = torch.sign(f_l1) * torch.sqrt(f_l1.abs() + 1e-6)
            parts.append(F.normalize(f_l1, dim=1))

        if self.n_k2 > 0:
            # Precompute all V*V*E_ch*E_ch? No, sparse vectorized lookup over M2 motifs!
            # For each pair (e01, e10), compute B x K x K edge match matrix
            # Gather: W_all[:, :, :, k2_e01] * W_all_T[:, :, :, k2_e10] -> (B, K, K, M2)
            A_k2 = W_all[:, :, :, self.k2_e01] * W_all_T[:, :, :, self.k2_e10]  # (B, K, K, M2)
            g0 = gamma[:, :, self.k2_c0]  # (B, K, M2)
            g1 = gamma[:, :, self.k2_c1]  # (B, K, M2)
            f_k2 = torch.einsum("bim,bijm,bjm->bm", g0, A_k2, g1) / float(K)
            f_k2 = torch.sqrt(f_k2.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k2, dim=1))

        if self.n_k3 > 0:
            # Exact vectorized matrix-trace contraction for ALL M3 sparse k=3 constellations!
            # Chunk M3 in small groups of 32 to keep GPU VRAM tiny and fast
            k3_chunks = []
            for s in range(0, self.n_k3, 32):
                e = min(s + 32, self.n_k3)
                A01 = W_all[:, :, :, self.k3_e01[s:e]] * W_all_T[:, :, :, self.k3_e10[s:e]]  # (B, K, K, m)
                A12 = W_all[:, :, :, self.k3_e12[s:e]] * W_all_T[:, :, :, self.k3_e21[s:e]]  # (B, K, K, m)
                A02 = W_all[:, :, :, self.k3_e02[s:e]] * W_all_T[:, :, :, self.k3_e20[s:e]]  # (B, K, K, m)
                g0 = gamma[:, :, self.k3_c0[s:e]]  # (B, K, m)
                g1 = gamma[:, :, self.k3_c1[s:e]]  # (B, K, m)
                g2 = gamma[:, :, self.k3_c2[s:e]]  # (B, K, m)
                # P01[b, m, i, j] = g0[b, i, m] * A01[b, i, j, m] * g1[b, j, m]
                P01 = (g0[:, :, None, :] * A01 * g1[:, None, :, :]).permute(0, 3, 1, 2)  # (B, m, K, K)
                P12 = (A12 * g2[:, None, :, :]).permute(0, 3, 1, 2)                      # (B, m, K, K)
                T02 = torch.matmul(P01, P12)                                             # (B, m, K, K)
                sc = (T02 * A02.permute(0, 3, 1, 2)).sum(dim=(2, 3)) / float(K * K)      # (B, m)
                k3_chunks.append(sc)
            f_k3 = torch.cat(k3_chunks, dim=1)
            f_k3 = torch.sqrt(f_k3.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k3, dim=1))

        feats = torch.cat(parts, dim=1)
        return self.head(feats).squeeze(-1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def eval_probs(y, p, breeds=None):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    wrong = ((p >= 0.5).astype(int) != y)
    conf = np.maximum(p, 1.0 - p)
    out = {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "acc": round(float(accuracy_score(y, (p >= 0.5).astype(int))), 4),
        "nll": round(float(log_loss(y, p, labels=[0, 1])), 4),
        "cat85": round(float(np.mean(wrong & (conf >= 0.85))), 4),
    }
    if breeds is not None:
        sm = np.array([b == "Sphynx" for b in breeds])
        if sm.sum() > 0:
            out["sphynx_recall"] = round(float(np.mean(p[sm] >= 0.5)), 4)
            out["sphynx_cat85"] = round(float(np.mean(p[sm] <= 0.15)), 4)
    return out


def predict_model(model, X_d, rel_g, reach_t, batch=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_d), batch):
            xd = torch.from_numpy(X_d[i:i+batch]).to(DEVICE)
            rg = torch.from_numpy(rel_g[i:i+batch]).to(DEVICE)
            outs.append(model(xd, rg, reach_t).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_and_eval(tag, init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3, include_l1,
                   D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
                   move_centers=False, epochs=40):
    set_seed(SEED)
    model = TrueSparseUrAutoseedModel(init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3, include_l1).to(DEVICE)
    if not move_centers:
        for p in (model.mus, model.log_sigs, model.edge_mus, model.edge_log_sigs):
            p.requires_grad = False
        params = [{"params": model.head.parameters(), "lr": 3e-2, "weight_decay": 1e-2}]
    else:
        params = [
            {"params": model.head.parameters(), "lr": 3e-2, "weight_decay": 1e-2},
            {"params": [model.mus, model.log_sigs, model.edge_mus, model.edge_log_sigs],
             "lr": 2e-2, "weight_decay": 1e-4},
        ]
    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(D_tr), torch.from_numpy(R_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=64, shuffle=True,
    )
    best_nll, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        for xb, rb, yb in dl:
            xb, rb, yb = xb.to(DEVICE), rb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb, rb, reach_t), yb)
            loss.backward()
            opt.step()
        sched.step()
        z_va = predict_model(model, D_va, R_va, reach_t)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        if nl < best_nll:
            best_nll = nl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    z_va = predict_model(model, D_va, R_va, reach_t)
    z_te = predict_model(model, D_te, R_te, reach_t)
    z_rot = predict_model(model, D_rot, R_rot, reach_t)
    shift_mu = float(np.mean(np.linalg.norm(model.mus.detach().cpu().numpy() - init_mus, axis=1)))
    shift_e = float(np.mean(np.linalg.norm(model.edge_mus.detach().cpu().numpy() - init_edge_c, axis=1)))
    out = {
        "n_readout_params": int(model.head.weight.numel() + 1),
        "n_total_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "val": eval_probs(y_va, sigmoid(z_va)),
        "test_clean": eval_probs(y_te, sigmoid(z_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(z_rot)),
        "rot90_logit_r": round(float(np.corrcoef(z_te, z_rot)[0, 1]), 4),
        "mean_mu_shift_L2": round(shift_mu, 4),
        "mean_edge_shift_L2": round(shift_e, 4),
    }
    print(f"  {tag:44s} (p={out['n_readout_params']:4d}) | Val={out['val']['auc']:.4f} | "
          f"Test={out['test_clean']['auc']:.4f} (Sph={out['test_clean']['sphynx_recall']:.3f}, cat85={out['test_clean']['cat85']:.3f}) | "
          f"Rot90={out['test_rot90']['auc']:.4f} (r={out['rot90_logit_r']:.3f})")
    return out


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | TRUE COMBINED Prediction-Guided Ur-Autoseed (Real `autoseed_graph` C Core)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = DenseCurveletGridFrontend(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    D_tr, R_tr, reach, dist_mat = fe.extract_dense_grid(X_tr, grid_n=8)
    D_va, R_va, _, _ = fe.extract_dense_grid(X_va, grid_n=8)
    D_te, R_te, _, _ = fe.extract_dense_grid(X_te, grid_n=8)
    D_rot, R_rot, _, _ = fe.extract_dense_grid(X_rot, grid_n=8)
    reach_t = torch.from_numpy(reach).to(DEVICE)

    N_tr, K, D_dim = D_tr.shape
    sc = StandardScaler().fit(D_tr.reshape(-1, D_dim))
    D_tr = sc.transform(D_tr.reshape(-1, D_dim)).reshape(N_tr, K, D_dim).astype(np.float32)
    D_va = sc.transform(D_va.reshape(-1, D_dim)).reshape(len(D_va), K, D_dim).astype(np.float32)
    D_te = sc.transform(D_te.reshape(-1, D_dim)).reshape(len(D_te), K, D_dim).astype(np.float32)
    D_rot = sc.transform(D_rot.reshape(-1, D_dim)).reshape(len(D_rot), K, D_dim).astype(np.float32)

    V = 12
    rng = np.random.default_rng(SEED)
    flat_tr = D_tr.reshape(-1, D_dim)
    sub = flat_tr[rng.choice(len(flat_tr), size=45000, replace=False)]
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-2, random_state=SEED).fit(sub)
    init_mus = gmm.means_.astype(np.float32)
    init_log_sigs = (0.5 * np.log(gmm.covariances_ + 1e-4)).astype(np.float32)
    init_edge_c = np.array([
        [0.45, 0.0, 0.25], [0.45, 0.5, 0.50], [0.45, 1.0, 0.75],
        [0.95, 0.0, 0.25], [0.95, 0.5, 0.50], [0.95, 1.0, 0.75],
    ], dtype=np.float32)
    print(f"1. Dense 8x8 frontend + GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Build MAP discrete 8x8 graphs on 220 Train images and run ACTUAL `autoseed_graph` C core!
    print("2. Running ACTUAL `autoseed_graph` C core (`permuted_labels` spatial null + calibrated shoulders) on Dense 8x8 graphs...")
    t2 = time.time()
    disc_idx = rng.choice(N_tr, size=180, replace=False)
    disc_graphs = []
    for i in disc_idx:
        labs = gmm.predict(D_tr[i])
        disc_graphs.append(build_discrete_dense_graph(labs, R_tr[i], dist_mat, init_edge_c, k_near=4))

    d2 = discover_dense_spatial_null_autoseed(disc_graphs, k=2, n_null=39, min_count=4, seed=SEED)
    d3 = discover_dense_spatial_null_autoseed(disc_graphs, k=3, n_null=39, min_count=4, seed=SEED)
    print(f"   k=2: observed={d2['observed_keys']:5d} -> FWER-sig: {d2['n_sig_peaks']} PEAKS + {d2['n_sig_shoulders']} SHOULDERS = {len(d2['selected'])}")
    print(f"   k=3: observed={d3['observed_keys']:5d} -> FWER-sig: {d3['n_sig_peaks']} PEAKS + {d3['n_sig_shoulders']} SHOULDERS = {len(d3['selected'])} ({time.time()-t2:.1f}s)")

    as_k2 = d2["selected"]
    as_k3 = d3["selected"]
    # Matched-size random observed motif control (exact same M2 and M3 counts!)
    rng_ctrl = np.random.default_rng(SEED + 777)
    rand_k2 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(as_k2), replace=False)]
    rand_k3 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(as_k3), replace=False)]

    # 3. Head-to-head: Frozen vs Prediction-Guided AND `autoseed_graph` Seeds vs Matched-Size Random Seeds!
    print("\n3. Running head-to-head GPU experiments (Frozen vs Prediction-Guided; Autoseed Seeds vs Random Seeds)...")
    results = {}
    configs = [
        ("A_Frozen_AutoseedGraph_Sparse_L2L3",       as_k2,   as_k3,   False, False),
        ("B_PredGuided_AutoseedGraph_Sparse_L2L3",   as_k2,   as_k3,   False, True),
        ("C1_Frozen_RandomMotifs_Ctrl_L2L3",         rand_k2, rand_k3, False, False),
        ("C2_PredGuided_RandomMotifs_Ctrl_L2L3",     rand_k2, rand_k3, False, True),
        ("D1_Frozen_AutoseedGraph_Full_L1L2L3",      as_k2,   as_k3,   True,  False),
        ("D2_PredGuided_AutoseedGraph_Full_L1L2L3",  as_k2,   as_k3,   True,  True),
        ("E1_Frozen_RandomMotifs_Full_L1L2L3",       rand_k2, rand_k3, True,  False),
        ("E2_PredGuided_RandomMotifs_Full_L1L2L3",   rand_k2, rand_k3, True,  True),
    ]
    for tag, k2_list, k3_list, inc_l1, move_c in configs:
        results[tag] = train_and_eval(
            tag, init_mus, init_log_sigs, init_edge_c, k2_list, k3_list, inc_l1,
            D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
            move_centers=move_c, epochs=40,
        )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "autoseed_graph_dense_discovery": {
            "k=2": {k: v for k, v in d2.items() if isinstance(v, int)},
            "k=3": {k: v for k, v in d3.items() if isinstance(v, int)},
            "n_selected_k2": len(as_k2),
            "n_selected_k3": len(as_k3),
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "true_prediction_guided_ur_autoseed_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete combined results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
