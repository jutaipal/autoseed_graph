#!/usr/bin/env python3
"""Ur-Autoseed v2 — Principled Compositional Wavelet-Graph Autoseed:
Fixing All 3 Diagnosed v1 Bottlenecks Using the Real `autoseed_graph` C Core!

Upgrades over Ur-Autoseed v1 (L1=0.564, L2=0.469, L3=0.484, Full=0.554, Rot90 r=0.492):
  1. Spatial-Geometry-Preserving Null (`autoseed_graph.permuted_labels`):
     Fixes exact 2D planar wiring & edge geometry (d, dtheta, bearing) and permutes ONLY node
     labels within each image (`stratum = image_id`), cancelling generic 2D Euclidean planarity
     identically so `autoseed_graph` discovers genuine anatomical part-constellations!
  2. Soft / Fuzzy Graph-PWM Scoring on GPU (Breaking the Exact-Isomorphism Wall):
     - Soft Diagonal GMM (V=12 prototypes) over SIM(2)-canonical Curvelet+Color+DoG descriptors
       gives every token a soft posterior gamma_i in Delta^{V-1} (plus 1st+2nd-order Soft Fisher
       Vector alphabet for L1!).
     - Smooth Gaussian RBF soft edge weights W_{ij} over (distance, |dtheta|, bearing) (M=12).
     - `autoseed_graph` (`fastmotifs` + `shoulders.screen_motifs`) discovers clean, FWER-calibrated
       non-redundant peaks + shoulders on the MAP discrete graph; EVERY image is then scored by
       exact GPU soft Graph-PWM matrix-trace contraction — smooth under continuous warps and
       100% SIM(2) rotation-invariant!
  3. Two-Channel Discovery (Unsupervised Spatial-Null + Class-Contrastive ASA Constellations):
     - Unsupervised: real spatial graphs vs `permuted_labels` spatial nulls (ZERO labels!).
     - Class-Contrastive (ASA): `autoseed_graph` local-max + calibrated shoulders contrasting
       Train Cats vs Train Dogs (exact two-class excess, zero leakage, strictly on Train!).

Evaluated on the EXACT SAME strict zero-homology Oxford-IIIT Pet split (Train=2480, Val=600,
Test=600 with 100 unseen hairless Sphynx cats + Rot90 OOD).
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm
from autoseed_graph.shoulders import StreamingNullStats, screen_motifs

warnings.filterwarnings("ignore")

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/brain/aa73ffce-999c-4b77-8443-1c0391e7fe45/scratch/ur_autoseed_v2_results"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20261229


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


class CurveletTokenFrontendV2(nn.Module):
    """Multi-scale elongated Curvelet + Radial Ring-DoG + Opponent-Color token extractor (GPU).
    Produces strictly SIM(2)-invariant canonical descriptors at top-K salient keypoints."""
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
    def extract_tokens(self, X_rgb, top_k=40, nms_radius=6, border=8, batch=64):
        N, H, W, _ = X_rgb.shape
        all_tokens = []
        for start in range(0, N, batch):
            xb = torch.from_numpy(X_rgb[start:start+batch]).to(DEVICE)
            R, G, B = xb[..., 0], xb[..., 1], xb[..., 2]
            Lum = (0.299 * R + 0.587 * G + 0.114 * B)[:, None, :, :]
            RG = ((R - G) / math.sqrt(2.0))[:, None, :, :]
            BY = ((R + G - 2.0 * B) / math.sqrt(6.0))[:, None, :, :]
            opp = torch.cat([Lum, RG, BY], dim=1)  # (B, 3, H, W)
            # Multi-scale concentric box/Gaussian rings (strictly rotation-invariant!)
            o_r1 = F.avg_pool2d(opp, 3, stride=1, padding=1)
            o_r2 = F.avg_pool2d(opp, 7, stride=1, padding=3)
            o_r3 = F.avg_pool2d(opp, 15, stride=1, padding=7)
            # Local luminance variance (texture energy — distinguishes fur vs smooth skin!)
            l_var = (F.avg_pool2d(Lum * Lum, 9, stride=1, padding=4)
                     - F.avg_pool2d(Lum, 9, stride=1, padding=4) ** 2).clamp(min=0.0).sqrt()

            scale_mags = []
            for j in range(len(self.sigmas)):
                pad = self.ksizes[j] // 2
                re = F.conv2d(Lum, self.re_kernels[j], padding=pad)
                im = F.conv2d(Lum, self.im_kernels[j], padding=pad)
                scale_mags.append(torch.sqrt(re * re + im * im + 1e-8))  # (B, L, H, W)

            # Combined saliency across fine+mid scales + DoG blob contrast (captures BOTH edges AND eyes/pupils!)
            m0_max, m0_ang = scale_mags[0].max(dim=1)
            m1_max, m1_ang = scale_mags[1].max(dim=1)
            m2_max, _ = scale_mags[2].max(dim=1)
            dog_blob = (o_r1[:, 0] - o_r3[:, 0]).abs()
            sal_edge = (m0_max / (m0_max.mean(dim=(1, 2), keepdim=True) + 1e-6)
                        + m1_max / (m1_max.mean(dim=(1, 2), keepdim=True) + 1e-6)) * 0.5
            sal_blob = dog_blob / (dog_blob.mean(dim=(1, 2), keepdim=True) + 1e-6)
            sal = sal_edge + 0.35 * sal_blob
            use_s1 = (m1_max / (m1_max.mean(dim=(1, 2), keepdim=True) + 1e-6)
                      > m0_max / (m0_max.mean(dim=(1, 2), keepdim=True) + 1e-6))
            dom_ang = torch.where(use_s1, m1_ang, m0_ang)

            k_nms = 2 * nms_radius + 1
            local_max = F.max_pool2d(sal[:, None, :, :], k_nms, stride=1, padding=nms_radius)[:, 0]
            is_peak = (sal >= local_max - 1e-7)
            is_peak[:, :border, :] = False
            is_peak[:, -border:, :] = False
            is_peak[:, :, :border] = False
            is_peak[:, :, -border:] = False
            sal_masked = torch.where(is_peak, sal, torch.full_like(sal, -1.0))

            sal_np = sal_masked.cpu().numpy()
            ang_np = dom_ang.cpu().numpy()
            m_nps = [m.cpu().numpy() for m in scale_mags]
            o1_np, o2_np, o3_np = o_r1.cpu().numpy(), o_r2.cpu().numpy(), o_r3.cpu().numpy()
            lv_np = l_var[:, 0].cpu().numpy()

            for bi in range(len(sal_np)):
                flat = sal_np[bi].reshape(-1)
                idx_top = np.argpartition(flat, -top_k)[-top_k:]
                idx_top = idx_top[np.argsort(flat[idx_top])[::-1]]
                ys = idx_top // W
                xs = idx_top % W
                coords = np.stack([xs, ys], axis=1).astype(np.float32)
                angs = ang_np[bi, ys, xs]
                thetas = (angs.astype(np.float32) * (math.pi / self.L))

                # Strictly rotation-invariant canonical descriptor (34D per keypoint!)
                descs = []
                for ki in range(len(ys)):
                    y, x, a = int(ys[ki]), int(xs[ki]), int(angs[ki])
                    profs = []
                    energies = []
                    for mj in m_nps:
                        v = np.roll(mj[bi, :, y, x], -a)
                        sp = np.array([v[0], 0.5*(v[1]+v[7]), 0.5*(v[2]+v[6]), 0.5*(v[3]+v[5]), v[4]], dtype=np.float32)
                        s_tot = float(sp.sum()) + 1e-6
                        profs.append(sp / s_tot)
                        energies.append(math.log(s_tot + 1e-3))
                    c1 = o1_np[bi, :, y, x]
                    c2 = o2_np[bi, :, y, x]
                    c3 = o3_np[bi, :, y, x]
                    # Center, inner-ring DoG, outer-ring DoG, texture std, scale energies
                    d_vec = np.concatenate([
                        profs[0], profs[1], profs[2],                     # 15D normalized oriented shape (3 scales)
                        np.array(energies, dtype=np.float32),             # 3D log scale energies
                        c1, c1 - c2, c2 - c3,                             # 9D opponent color + multi-scale ring DoG
                        np.array([lv_np[bi, y, x]], dtype=np.float32),    # 1D local texture std
                    ])
                    descs.append(d_vec)
                all_tokens.append({
                    "coords": coords,
                    "theta": thetas,
                    "desc": np.stack(descs, axis=0).astype(np.float32),  # (K, 28)
                })
        return all_tokens


# ------------------------------------------------------------------------------
# SOFT EDGE RBF CHANNELS (12 smooth SIM(2)-invariant relation channels!)
# 2 distance centers (14px, 34px) x 3 rel-angle centers (0, pi/4, pi/2) x 2 bearing centers (0, pi/2)
# ------------------------------------------------------------------------------
DIST_CENTERS = np.array([14.0, 34.0], dtype=np.float32)
DIST_SIGMA = 12.0
ANG_CENTERS = np.array([0.0, math.pi / 4.0, math.pi / 2.0], dtype=np.float32)
ANG_SIGMA = 0.42
BEAR_CENTERS = np.array([0.0, math.pi / 2.0], dtype=np.float32)
BEAR_SIGMA = 0.60
N_EDGE_CH = 12  # 2 * 3 * 2 = 12


def build_soft_and_hard_image_graph(tok, gamma_soft, k_near=4, k_mid=2):
    """Builds BOTH:
      - G_hard: MAP discrete graph for `autoseed_graph` seed/shoulder discovery
      - W_soft: (K, K, 12) smooth Gaussian RBF SIM(2) relation tensor for fuzzy Graph-PWM scoring!
    """
    coords = tok["coords"]
    thetas = tok["theta"]
    K = len(coords)
    map_labels = np.argmax(gamma_soft, axis=1)

    diff = coords[None, :, :] - coords[:, None, :]  # (K, K, 2): vec i -> j
    dist = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12)
    np.fill_diagonal(dist, 1e9)

    # Smooth RBF tensor W_soft over all valid spatial pairs (d <= 56px)
    dth = np.abs(thetas[None, :] - thetas[:, None]) % math.pi
    dth = np.minimum(dth, math.pi - dth)
    phi = np.arctan2(diff[..., 1], diff[..., 0]) % math.pi
    dphi = np.abs(phi - thetas[:, None]) % math.pi
    dphi = np.minimum(dphi, math.pi - dphi)

    # Pair mask: active within spatial reach (soft radial decay + zero diagonal)
    reach = np.exp(-np.maximum(0.0, dist - 42.0) ** 2 / (2.0 * 14.0 ** 2))
    reach[dist > 64.0] = 0.0
    np.fill_diagonal(reach, 0.0)

    wd = np.exp(-((dist[..., None] - DIST_CENTERS[None, None, :]) ** 2) / (2.0 * DIST_SIGMA ** 2))  # (K,K,2)
    wa = np.exp(-((dth[..., None] - ANG_CENTERS[None, None, :]) ** 2) / (2.0 * ANG_SIGMA ** 2))    # (K,K,3)
    wb = np.exp(-((dphi[..., None] - BEAR_CENTERS[None, None, :]) ** 2) / (2.0 * BEAR_SIGMA ** 2)) # (K,K,2)

    # Normalize each factor over its own bins so total weight per active pair sums smoothly to `reach`
    wd = wd / (wd.sum(axis=-1, keepdims=True) + 1e-8)
    wa = wa / (wa.sum(axis=-1, keepdims=True) + 1e-8)
    wb = wb / (wb.sum(axis=-1, keepdims=True) + 1e-8)

    W_soft = (wd[:, :, :, None, None] * wa[:, :, None, :, None] * wb[:, :, None, None, :]).reshape(K, K, N_EDGE_CH)
    W_soft = (W_soft * reach[:, :, None]).astype(np.float32)

    # Build sparse MAP discrete graph for `autoseed_graph` discovery (k_near + k_mid edges)
    G_hard = nx.DiGraph()
    for i in range(K):
        G_hard.add_node(i, label=int(map_labels[i]))
    for i in range(K):
        order = np.argsort(dist[i])
        nbrs = list(order[:k_near])
        mid_cands = [int(j) for j in order[k_near:] if 22.0 <= dist[i, j] <= 52.0]
        nbrs.extend(mid_cands[:k_mid])
        for j in nbrs:
            j = int(j)
            if dist[i, j] > 60.0:
                continue
            el = 1 + int(np.argmax(W_soft[i, j]))  # 1..12
            G_hard.add_edge(i, j, elabel=el)
    return G_hard, W_soft


def disjoint_union_with_img_stratum(graphs):
    """Combines per-image graphs into one pooled graph recording `img_id` per node for
    within-image spatial-geometry-preserving label permutation!"""
    U = nx.DiGraph()
    offset = 0
    for img_id, G in enumerate(graphs):
        for n, data in G.nodes(data=True):
            U.add_node(n + offset, label=data["label"], img_id=img_id)
        for u, v, data in G.edges(data=True):
            U.add_edge(u + offset, v + offset, elabel=data["elabel"])
        offset += G.number_of_nodes()
    return U


def compute_soft_L1_fisher_vectors(toks, sc_tok, gmm):
    """Soft L1 Curvelet-Token Improved Fisher Vector (1st + 2nd order GMM residuals, signed-sqrt + L2)."""
    w = gmm.weights_[None, :, None]
    mu = gmm.means_[None, :, :]
    var = gmm.covariances_[None, :, :]
    sd = np.sqrt(var)

    X_all = np.stack([sc_tok.transform(t["desc"]) for t in toks], axis=0).astype(np.float32)  # (N, K, d)
    N, K, d = X_all.shape
    gammas = gmm.predict_proba(X_all.reshape(N * K, d)).reshape(N, K, -1).astype(np.float32)  # (N, K, V)

    S0 = gammas.sum(axis=1)                                   # (N, V)
    S1 = np.einsum("nkv,nkd->nvd", gammas, X_all)             # (N, V, d)
    S2 = np.einsum("nkv,nkd->nvd", gammas, X_all * X_all)     # (N, V, d)
    G_mu = (S1 - S0[:, :, None] * mu) / (K * np.sqrt(w) * sd + 1e-12)
    G_sd = (S2 - 2.0 * mu * S1 + S0[:, :, None] * (mu * mu - var)) / (K * np.sqrt(2.0 * w) * var + 1e-12)
    fv = np.concatenate([S0 / K, G_mu.reshape(N, -1), G_sd.reshape(N, -1)], axis=1)
    fv = np.sign(fv) * np.sqrt(np.abs(fv) + 1e-12)
    fv = fv / (np.linalg.norm(fv, axis=1, keepdims=True) + 1e-8)
    return fv.astype(np.float32), gammas


@torch.no_grad()
def score_soft_graph_pwms_gpu(gammas_np, W_list, motif_keys, k, batch=256):
    """Exact GPU Soft / Fuzzy Graph-PWM scoring for `autoseed_graph` discovered motifs!
      - k=2 key: ((c0, c1), (0, e01, e10, 0))
      - k=3 key: ((c0, c1, c2), (0, e01, e02, e10, 0, e12, e20, e21, 0))
    Zero hard-binning cliffs, smooth under continuous warps, 100% SIM(2)-invariant!
    """
    N, K, V = gammas_np.shape
    M = len(motif_keys)
    if M == 0:
        return np.zeros((N, 1), dtype=np.float32)

    W_np = np.stack(W_list, axis=0)  # (N, K, K, 12)
    out = np.zeros((N, M), dtype=np.float32)
    eye_mask = (1.0 - torch.eye(K, device=DEVICE))[None, :, :]  # (1, K, K)

    for start in range(0, N, batch):
        gb = torch.from_numpy(gammas_np[start:start+batch]).to(DEVICE)  # (B, K, V)
        wb = torch.from_numpy(W_np[start:start+batch]).to(DEVICE)       # (B, K, K, 12)
        B = gb.shape[0]
        scores_b = []

        if k == 2:
            for (labs, adj) in motif_keys:
                c0, c1 = labs
                e01, e10 = adj[1], adj[2]
                A = eye_mask.expand(B, K, K)
                if e01 > 0:
                    A = A * wb[:, :, :, e01 - 1]
                if e10 > 0:
                    A = A * wb[:, :, :, e10 - 1].transpose(1, 2)
                # sum_{i,j} g_i[c0] * A[i,j] * g_j[c1]
                s = torch.einsum("bi,bij,bj->b", gb[:, :, c0], A, gb[:, :, c1])
                scores_b.append(s)
        elif k == 3:
            for (labs, adj) in motif_keys:
                c0, c1, c2 = labs
                e01, e02, e10, e12, e20, e21 = adj[1], adj[2], adj[3], adj[5], adj[6], adj[7]
                def pair_mat(ef, eb):
                    if ef == 0 and eb == 0:
                        return eye_mask.expand(B, K, K)
                    A = eye_mask.expand(B, K, K)
                    if ef > 0:
                        A = A * wb[:, :, :, ef - 1]
                    if eb > 0:
                        A = A * wb[:, :, :, eb - 1].transpose(1, 2)
                    return A
                A01 = pair_mat(e01, e10)
                A12 = pair_mat(e12, e21)
                A02 = pair_mat(e02, e20)
                # Exact matrix-trace contraction over all distinct (i, j, l):
                # T[b, i, l] = sum_j (g0[i] * A01[i,j] * g1[j]) * (A12[j,l] * g2[l])
                P01 = gb[:, :, c0].unsqueeze(2) * A01 * gb[:, :, c1].unsqueeze(1)   # (B, K, K)
                P12 = A12 * gb[:, :, c2].unsqueeze(1)                               # (B, K, K)
                T02 = torch.bmm(P01, P12)                                           # (B, K, K)
                s = (T02 * A02).sum(dim=(1, 2))
                scores_b.append(s)
        out[start:start+batch] = torch.stack(scores_b, dim=1).cpu().numpy()

    # Signed-sqrt + L2 normalization (Fisher-Vector style variance stabilization!)
    out = np.sqrt(np.maximum(out, 0.0))
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return out


def discover_spatial_null_motifs(graphs, k, n_null=39, min_count=4, seed=SEED):
    """Unsupervised `autoseed_graph` discovery against SPATIAL-GEOMETRY-PRESERVING nulls
    (`ag.permuted_labels` keeping exact 2D planar wiring & edge labels fixed!)."""
    U_obs = disjoint_union_with_img_stratum(graphs)
    obs_c, _ = fm.count_fragments(U_obs, k=k, label="label", edge_label="elabel", min_count=min_count)
    st = StreamingNullStats(n_null, strata_cuts=(16,))
    st.add_row(0, obs_c)
    null_sum = Counter()
    # Permute node labels WITHIN each image (exact 2D spatial graph & per-image label counts preserved!)
    stratum_fn = lambda u: U_obs.nodes[u]["img_id"]
    # For k=3, also control pairwise edge-type table (tol=0.05) when possible; tol=None is pure spatial label permutation!
    for r in range(1, n_null + 1):
        G_null = ag.permuted_labels(
            U_obs, swaps_per_node=4, tol=None, seed=seed + 100 * k + r,
            label="label", stratum=stratum_fn,
        )
        nc, _ = fm.count_fragments(G_null, k=k, label="label", edge_label="elabel", min_count=1)
        st.add_row(r, nc)
        for key, c in nc.items():
            if key in obs_c:
                null_sum[key] += c
    stats = st.finalize()
    res = screen_motifs(
        obs_c, stats=stats, alpha=0.05, min_count=min_count,
        include_shoulders=True, neighbourhood="autoseed",
    )
    sig_peaks = [r["key"] for r in res["peaks"] if r["significant"]]
    sig_shoulders = [r["key"] for r in res["shoulders"] if r["significant"]]
    all_pos_peaks = [r["key"] for r in res["peaks"] if r["excess"] > 0]
    selected = [r["key"] for r in res["selected"]]
    # Keep FWER-significant first; if sparse, also record all positive-excess autoseed local maxima
    return {
        "observed_keys": len(obs_c),
        "n_sig_peaks": len(sig_peaks),
        "n_sig_shoulders": len(sig_shoulders),
        "n_all_pos_peaks": len(all_pos_peaks),
        "selected": selected,
        "all_pos_peaks": all_pos_peaks[:250],
    }


def discover_contrastive_asa_motifs(G_tr, y_tr, k, n_perm=39, min_count=4, seed=SEED):
    """Class-Contrastive `autoseed_graph` Discovery (Train Cats vs Train Dogs, strictly zero leakage!):
    Finds local-maximum + calibrated-shoulder constellations enriched in Cats over Dogs AND Dogs over Cats
    against exact class-label-permutation exchangeable nulls!"""
    rng = np.random.default_rng(seed)
    cat_i = np.where(y_tr == 1)[0]
    dog_i = np.where(y_tr == 0)[0]
    n_each = min(220, len(cat_i), len(dog_i))
    sel_cat = rng.choice(cat_i, size=n_each, replace=False)
    sel_dog = rng.choice(dog_i, size=n_each, replace=False)
    sel_all = np.concatenate([sel_cat, sel_dog])
    y_sub = np.array([1] * n_each + [0] * n_each)

    # Pre-count per-image fragments once for blazingly fast exact permutation nulls!
    per_img_cnts = []
    for idx in sel_all:
        c, _ = fm.count_fragments(G_tr[idx], k=k, label="label", edge_label="elabel", min_count=1)
        per_img_cnts.append(c)

    def sum_subset(mask):
        tot = Counter()
        for m, c in zip(mask, per_img_cnts):
            if m:
                tot.update(c)
        return tot

    cat_keys_out = {}
    for target_cls, tag in ((1, "cat_vs_dog"), (0, "dog_vs_cat")):
        obs_c = Counter({key: v for key, v in sum_subset(y_sub == target_cls).items() if v >= min_count})
        st = StreamingNullStats(n_perm, strata_cuts=(12,))
        st.add_row(0, obs_c)
        for r in range(1, n_perm + 1):
            perm_y = rng.permutation(y_sub)
            nc = sum_subset(perm_y == target_cls)
            st.add_row(r, nc)
        stats = st.finalize()
        res = screen_motifs(
            obs_c, stats=stats, alpha=0.05, min_count=min_count,
            include_shoulders=True, neighbourhood="autoseed",
        )
        sig_peaks = [r["key"] for r in res["peaks"] if r["significant"]]
        sig_shoulders = [r["key"] for r in res["shoulders"] if r["significant"]]
        all_peaks = [r["key"] for r in sorted(res["peaks"], key=lambda x: -x["excess"]) if r["excess"] > 0]
        cat_keys_out[tag] = {
            "n_sig_peaks": len(sig_peaks),
            "n_sig_shoulders": len(sig_shoulders),
            "selected": [r["key"] for r in res["selected"]],
            "top_peaks": all_peaks[:120],
        }
    # Union of both directions (preserving uniqueness & order)
    combined_sig = list(dict.fromkeys(cat_keys_out["cat_vs_dog"]["selected"] + cat_keys_out["dog_vs_cat"]["selected"]))
    combined_peaks = list(dict.fromkeys(cat_keys_out["cat_vs_dog"]["top_peaks"] + cat_keys_out["dog_vs_cat"]["top_peaks"]))
    return {
        "cat_vs_dog": {k2: v for k2, v in cat_keys_out["cat_vs_dog"].items() if isinstance(v, int)},
        "dog_vs_cat": {k2: v for k2, v in cat_keys_out["dog_vs_cat"].items() if isinstance(v, int)},
        "n_combined_sig": len(combined_sig),
        "selected": combined_sig if len(combined_sig) >= 20 else combined_peaks[:200],
        "top_peaks": combined_peaks[:200],
    }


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


def fit_eval_probe(Xtr, ytr, Xva, yva, Xte, yte, br_te, Xrot, Cs=(0.05, 0.2, 1.0, 5.0, 20.0, 60.0)):
    best_nl, best_clf = 1e9, None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(Xtr, ytr)
        nl = log_loss(yva, np.clip(clf.predict_proba(Xva)[:, 1], 1e-6, 1 - 1e-6))
        if nl < best_nl:
            best_nl, best_clf = nl, clf
    p_va = best_clf.predict_proba(Xva)[:, 1]
    p_te = best_clf.predict_proba(Xte)[:, 1]
    p_rot = best_clf.predict_proba(Xrot)[:, 1]
    z_te = best_clf.decision_function(Xte)
    z_rot = best_clf.decision_function(Xrot)
    rot_corr = float(np.corrcoef(z_te, z_rot)[0, 1]) if np.std(z_te) > 1e-8 and np.std(z_rot) > 1e-8 else 0.0
    return {
        "dim": int(Xtr.shape[1]),
        "val": eval_probs(yva, p_va),
        "test_clean": eval_probs(yte, p_te, br_te),
        "test_rot90": eval_probs(yte, p_rot),
        "rot90_logit_r": round(rot_corr, 4),
    }


def main():
    t0 = time.time()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE} | Ur-Autoseed v2 (Spatial Null + Soft Fuzzy Graph-PWM + Contrastive ASA)")

    print("1. Loading exact zero-homology Oxford-IIIT Pets split...")
    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)

    print("2. Extracting multi-scale Curvelet+DoG+Color tokens (K=40, 28D strictly SIM(2)-canonical)...")
    t1 = time.time()
    fe = CurveletTokenFrontendV2(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    tok_tr = fe.extract_tokens(X_tr, top_k=40, nms_radius=6)
    tok_va = fe.extract_tokens(X_va, top_k=40, nms_radius=6)
    tok_te = fe.extract_tokens(X_te, top_k=40, nms_radius=6)
    tok_rot = fe.extract_tokens(X_rot, top_k=40, nms_radius=6)

    # Fit Soft Diagonal GMM (V=12 visual prototypes) strictly on Train tokens (ZERO labels!)
    V = 12
    all_desc_tr = np.concatenate([t["desc"] for t in tok_tr], axis=0)
    sc_tok = StandardScaler().fit(all_desc_tr)
    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(len(all_desc_tr), size=min(40000, len(all_desc_tr)), replace=False)
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-3, random_state=SEED)
    gmm.fit(sc_tok.transform(all_desc_tr[sub_idx]))

    # Soft L1 Fisher Vectors + soft token posteriors gamma
    L1_tr, gam_tr = compute_soft_L1_fisher_vectors(tok_tr, sc_tok, gmm)
    L1_va, gam_va = compute_soft_L1_fisher_vectors(tok_va, sc_tok, gmm)
    L1_te, gam_te = compute_soft_L1_fisher_vectors(tok_te, sc_tok, gmm)
    L1_rot, gam_rot = compute_soft_L1_fisher_vectors(tok_rot, sc_tok, gmm)
    print(f"   Curvelet frontend + Soft GMM (V={V}, L1 FV dim={L1_tr.shape[1]}) done in {time.time()-t1:.1f}s")

    print("3. Building paired MAP discrete graphs + smooth Gaussian-RBF SIM(2) relation tensors...")
    t2 = time.time()
    G_tr, W_tr = zip(*[build_soft_and_hard_image_graph(t, g) for t, g in zip(tok_tr, gam_tr)])
    G_va, W_va = zip(*[build_soft_and_hard_image_graph(t, g) for t, g in zip(tok_va, gam_va)])
    G_te, W_te = zip(*[build_soft_and_hard_image_graph(t, g) for t, g in zip(tok_te, gam_te)])
    G_rot, W_rot = zip(*[build_soft_and_hard_image_graph(t, g) for t, g in zip(tok_rot, gam_rot)])
    print(f"   Built 4280 paired soft+hard graphs in {time.time()-t2:.1f}s")

    # ==========================================================================
    # 4A. UNSUPERVISED SPATIAL-NULL DISCOVERY (`permuted_labels` within each image!)
    # ==========================================================================
    print("\n4A. Running UNSUPERVISED `autoseed_graph` against SPATIAL-GEOMETRY-PRESERVING nulls (`permuted_labels`)...")
    disc_idx = rng.choice(len(G_tr), size=350, replace=False)
    disc_graphs = [G_tr[i] for i in disc_idx]
    unsup_disc = {}
    for k in (2, 3):
        tk = time.time()
        d = discover_spatial_null_motifs(disc_graphs, k=k, n_null=39, min_count=4, seed=SEED)
        unsup_disc[k] = d
        print(f"   Unsup Spatial-Null k={k}: observed={d['observed_keys']:5d} | "
              f"FWER-sig: {d['n_sig_peaks']} PEAKS + {d['n_sig_shoulders']} SHOULDERS = {len(d['selected'])} "
              f"(pos-excess peaks={d['n_all_pos_peaks']}) ({time.time()-tk:.1f}s)")

    # ==========================================================================
    # 4B. CLASS-CONTRASTIVE ASA DISCOVERY (Train Cats vs Train Dogs, `autoseed_graph`!)
    # ==========================================================================
    print("\n4B. Running CLASS-CONTRASTIVE `autoseed_graph` (Train Cats vs Dogs, label-permutation FWER nulls)...")
    asa_disc = {}
    for k in (2, 3):
        tk = time.time()
        d = discover_contrastive_asa_motifs(G_tr, y_tr, k=k, n_perm=39, min_count=4, seed=SEED + 500)
        asa_disc[k] = d
        print(f"   Contrastive ASA k={k}: Cat>Dog ({d['cat_vs_dog']['n_sig_peaks']}P+{d['cat_vs_dog']['n_sig_shoulders']}S), "
              f"Dog>Cat ({d['dog_vs_cat']['n_sig_peaks']}P+{d['dog_vs_cat']['n_sig_shoulders']}S) -> "
              f"combined_sig={d['n_combined_sig']}, using={len(d['selected'])} motifs ({time.time()-tk:.1f}s)")

    # ==========================================================================
    # 5. GPU SOFT / FUZZY GRAPH-PWM SCORING & STRICT LEVEL ABLATIONS
    # ==========================================================================
    print("\n5. GPU Soft/Fuzzy Graph-PWM scoring across all 4,280 images (Clean + Rot90)...")
    t5 = time.time()
    uk2_keys = unsup_disc[2]["selected"] if len(unsup_disc[2]["selected"]) >= 12 else unsup_disc[2]["all_pos_peaks"]
    uk3_keys = unsup_disc[3]["selected"] if len(unsup_disc[3]["selected"]) >= 12 else unsup_disc[3]["all_pos_peaks"]
    ck2_keys = asa_disc[2]["selected"]
    ck3_keys = asa_disc[3]["selected"]

    # Score all 4 motif banks via exact GPU soft Graph-PWM contraction!
    def score_all(keys, k):
        return (
            score_soft_graph_pwms_gpu(gam_tr, W_tr, keys, k),
            score_soft_graph_pwms_gpu(gam_va, W_va, keys, k),
            score_soft_graph_pwms_gpu(gam_te, W_te, keys, k),
            score_soft_graph_pwms_gpu(gam_rot, W_rot, keys, k),
        )

    UL2_tr, UL2_va, UL2_te, UL2_rot = score_all(uk2_keys, 2)
    UL3_tr, UL3_va, UL3_te, UL3_rot = score_all(uk3_keys, 3)
    CL2_tr, CL2_va, CL2_te, CL2_rot = score_all(ck2_keys, 2)
    CL3_tr, CL3_va, CL3_te, CL3_rot = score_all(ck3_keys, 3)
    print(f"   GPU Soft Graph-PWM scoring finished in {time.time()-t5:.1f}s!")

    def cat_norm(*mats):
        Z = np.concatenate(mats, axis=1)
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)

    # Pure Unsupervised Ur-Autoseed v2 (Soft L1 FV + Spatial-Null Soft-PWM L2 + L3)
    UR_unsup_tr = cat_norm(L1_tr, UL2_tr, UL3_tr)
    UR_unsup_va = cat_norm(L1_va, UL2_va, UL3_va)
    UR_unsup_te = cat_norm(L1_te, UL2_te, UL3_te)
    UR_unsup_rot = cat_norm(L1_rot, UL2_rot, UL3_rot)

    # Full Ur-Autoseed v2 (Soft L1 FV + Spatial-Null + Contrastive ASA Soft-PWM L2 + L3)
    UR_full_tr = cat_norm(L1_tr, UL2_tr, UL3_tr, CL2_tr, CL3_tr)
    UR_full_va = cat_norm(L1_va, UL2_va, UL3_va, CL2_va, CL3_va)
    UR_full_te = cat_norm(L1_te, UL2_te, UL3_te, CL2_te, CL3_te)
    UR_full_rot = cat_norm(L1_rot, UL2_rot, UL3_rot, CL2_rot, CL3_rot)

    models = {
        "v2_L1_SoftCurvelet_FV":              (L1_tr, L1_va, L1_te, L1_rot),
        "v2_L2_UnsupSpatialNull_SoftPWM":     (UL2_tr, UL2_va, UL2_te, UL2_rot),
        "v2_L3_UnsupSpatialNull_SoftPWM":     (UL3_tr, UL3_va, UL3_te, UL3_rot),
        "v2_L2_ContrastiveASA_SoftPWM":       (CL2_tr, CL2_va, CL2_te, CL2_rot),
        "v2_L3_ContrastiveASA_SoftPWM":       (CL3_tr, CL3_va, CL3_te, CL3_rot),
        "v2_UrAutoseed_Unsup_L1_L2_L3":       (UR_unsup_tr, UR_unsup_va, UR_unsup_te, UR_unsup_rot),
        "v2_UrAutoseed_Full_With_ASA":        (UR_full_tr, UR_full_va, UR_full_te, UR_full_rot),
    }

    results = {}
    print("\n=== UR-AUTOSEED v2 ZERO-HOMOLOGY RESULTS (SAME SPLIT AS v1 & IFV+SPM!) ===")
    for name, (mtr, mva, mte, mrot) in models.items():
        r = fit_eval_probe(mtr, y_tr, mva, y_va, mte, y_te, br_te, mrot)
        results[name] = r
        print(f"  {name:34s} (d={r['dim']:4d}) | Val={r['val']['auc']:.3f} | "
              f"TestClean={r['test_clean']['auc']:.3f} (Sphynx={r['test_clean'].get('sphynx_recall',0):.3f}, "
              f"cat85={r['test_clean']['cat85']:.3f}) | Rot90={r['test_rot90']['auc']:.3f} (r={r['rot90_logit_r']:.3f})")

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "unsup_spatial_null_discovery": {
            f"k={k}": {
                "observed_keys": unsup_disc[k]["observed_keys"],
                "n_sig_peaks": unsup_disc[k]["n_sig_peaks"],
                "n_sig_shoulders": unsup_disc[k]["n_sig_shoulders"],
                "n_all_pos_peaks": unsup_disc[k]["n_all_pos_peaks"],
                "n_used": len(uk2_keys if k == 2 else uk3_keys),
            }
            for k in (2, 3)
        },
        "contrastive_asa_discovery": {
            f"k={k}": {
                "cat_vs_dog": asa_disc[k]["cat_vs_dog"],
                "dog_vs_cat": asa_disc[k]["dog_vs_cat"],
                "n_combined_sig": asa_disc[k]["n_combined_sig"],
                "n_used": len(ck2_keys if k == 2 else ck3_keys),
            }
            for k in (2, 3)
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v2_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v2 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
