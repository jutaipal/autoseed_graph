#!/usr/bin/env python3
"""Improved Ur-Autoseed (v3 — Dyadic Gapped Shells + Homophily-Fixed Spatial Null
+ Residual Structural Rewiring + Recursive Compositional Nesting + Anti-Motif Craters).

Incorporates ALL 5 principled upgrades from our v2 control diagnosis AND thread 6e1a1c83's
gapped k-mer / isometric log-polar dyadic expansion findings:
  1. Dyadic Log-Polar Gapped Skip Edges (r in {1-hop ~15px, 2-hop ~30px, 4-hop ~58px}):
     Isometric in log-polar scale-space (log r, theta) with O(1) bit overhead per shell,
     enabling discovery of gapped/occluded constellations (e.g., ear-skip-ear, eye-skip-eye)
     with strictly ADDITIVE / SOFT Graph-PWM readout (never exclusive gapped tiling).
  2. Homophily-Controlling Spatial Null:
     Uses `autoseed_graph.permuted_labels` (fixed 2D geometry) + excludes trivial 1-hop
     homotypic smoothness repeats (c0 == c1 at r=1) so `autoseed_graph` focuses on genuine
     heterotypic part boundaries & long-range gapped constellations!
  3. Two-Round Prediction-Guided Structural Rewiring (Expand -> Shift -> Prune & Residual Birth):
     Round 1: Continuous joint prediction-guided shifting of (mus, log_sigs, dyadic edge_mus).
     Round 2: Prunes weakest 25% of motifs and births new non-redundant (autoseed local-max)
     residual-correlated dyadic k=2 & k=3 constellations directly from Train residuals r = y - y_hat!
  4. Recursive Compositional Nesting (Level-1 Curvelets -> Localized Level-2 Dyad Super-Parts
     via competitive max/LSE pooling -> Nested Level-3 Macro Relations across dyadic shells).
  5. Explicit Negative / Anti-Motif Crater Channels (min/absence features alongside peaks).

Evaluated on the EXACT SAME strict zero-homology Oxford-IIIT Pet split (Train=2480, Val=600
unseen furry breeds, Test=600 w/ 100 unseen hairless Sphynx + Rot90 OOD) against matched-size
random dyadic-gapped controls!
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


class DenseCurveletDyadicFrontend(nn.Module):
    """Dense 8x8 (= 64 node) SIM(2)-canonical Curvelet+DoG+Color frontend with DYADIC LOG-POLAR
    radial geometry: [log2(dist / 15.0), |dtheta|/(pi/2), dphi/(pi/2)] so dyadic shells
    r in {15px, 30px, 60px} sit at exact isometric unit spacing {0.0, 1.0, 2.0}!"""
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
    def extract(self, X_rgb, grid_n=8, batch=64):
        N, H, W, _ = X_rgb.shape
        K = grid_n * grid_n
        coords_1d = np.linspace(12.0, H - 12.0, grid_n, dtype=np.float32)  # step ~ 14.86px!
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

        # Log-polar isometric radial coordinate: log2(dist / 15.0) -> shells {15, 30, 60} sit at {0, 1, 2}!
        log_r = np.log2(np.maximum(dist_mat, 1.0) / 15.0).astype(np.float32)
        dth = np.abs(thetas[:, None, :] - thetas[:, :, None]) % math.pi
        dth = np.minimum(dth, math.pi - dth)
        dphi = np.abs(phi_mat[None, :, :] - thetas[:, :, None]) % math.pi
        dphi = np.minimum(dphi, math.pi - dphi)

        # Full dyadic reach covering all 3 shells (15px, 30px, 60px -> up to ~85px!)
        reach = np.exp(-np.maximum(0.0, dist_mat - 68.0) ** 2 / (2.0 * 14.0 ** 2))
        reach[dist_mat > 88.0] = 0.0
        np.fill_diagonal(reach, 0.0)

        rel_geom = np.stack([
            np.broadcast_to(log_r[None, :, :], (N, K, K)),
            dth / (math.pi / 2.0),
            dphi / (math.pi / 2.0),
        ], axis=-1).astype(np.float32)
        return descs, rel_geom, reach.astype(np.float32), dist_mat


# 9 Dyadic Log-Polar Edge Channels:
# 3 isometric dyadic shells (r1=15px -> log2=0.0, r2=30px -> log2=1.0, r4=60px -> log2=2.0)
# x 3 relative orientations (parallel=0.0, angled=0.5, orthogonal=1.0)
# Edge IDs 1..3 = Shell-1 (1-hop), 4..6 = Shell-2 (2-hop gapped!), 7..9 = Shell-4 (4-hop gapped!)
INIT_DYADIC_EDGES = np.array([
    [0.0, 0.0, 0.35], [0.0, 0.5, 0.50], [0.0, 1.0, 0.65],  # Shell 1 (~15px, 1-hop)
    [1.0, 0.0, 0.35], [1.0, 0.5, 0.50], [1.0, 1.0, 0.65],  # Shell 2 (~30px, 2-hop gapped!)
    [2.0, 0.0, 0.35], [2.0, 0.5, 0.50], [2.0, 1.0, 0.65],  # Shell 4 (~60px, 4-hop gapped!)
], dtype=np.float32)


def build_dyadic_gapped_discrete_graph(node_labels, rel_geom_i, dist_mat, edge_centers):
    """Builds the multi-hop DYADIC GAPPED discrete graph on the 8x8 grid for `autoseed_graph`!
    Connects each node i to:
      - 2 nearest 1-hop neighbors (Shell 1: d in [10, 22] px)
      - 2 gapped 2-hop neighbors  (Shell 2: d in [24, 38] px — skips 1 cell!)
      - 2 gapped 4-hop neighbors  (Shell 4: d in [48, 72] px — skips 3 cells, e.g. ear-skip-ear!)
    Total ~6 typed dyadic edges/node -> ~380 edges/image, keeping `k=2, k=3` discovery fast & rich!"""
    K = len(node_labels)
    G = nx.DiGraph()
    for i in range(K):
        G.add_node(i, label=int(node_labels[i]))

    shells = [
        (10.0, 22.0, 2),   # Shell 1 (1-hop)
        (25.0, 38.0, 2),   # Shell 2 (2-hop gapped)
        (48.0, 72.0, 2),   # Shell 4 (4-hop gapped)
    ]
    for i in range(K):
        d_row = dist_mat[i]
        for lo, hi, take in shells:
            cands = np.where((d_row >= lo) & (d_row <= hi))[0]
            if len(cands) == 0:
                continue
            # Deterministic angularly spread selection (maximize bearing diversity across the shell!)
            # Sort by bearing so picking evenly spaced indices guarantees opposite/orthogonal directions!
            order = cands[np.argsort(rel_geom_i[i, cands, 2])]
            step = max(1, len(order) // take)
            chosen = order[::step][:take]
            for j in chosen:
                j = int(j)
                rg = rel_geom_i[i, j]
                el = 1 + int(np.argmin(((edge_centers - rg[None, :]) ** 2).sum(axis=-1)))
                G.add_edge(i, j, elabel=el)
    return G


def is_trivial_homotypic_1hop(key):
    """Detects trivial 1-hop smoothness repeats (all nodes have the SAME label AND all active
    edges are in 1-hop Shell-1: edge IDs 1..3). Excluding these breaks the homophily trap!"""
    labs, adj = key
    if len(set(labs)) > 1:
        return False  # heterotypic -> ALWAYS KEEP!
    active_edges = [e for e in adj if e > 0]
    if any(e >= 4 for e in active_edges):
        return False  # contains a 2-hop or 4-hop gapped skip edge -> KEEP (long-range symmetry like ear-skip-ear!)
    return True


def discover_homophily_fixed_dyadic_autoseed(graphs, k, n_null=39, min_count=4, seed=SEED):
    """Runs ACTUAL `autoseed_graph` C core (`permuted_labels` spatial null + calibrated shoulders)
    on the DYADIC GAPPED 8x8 graphs, separating homotypic 1-hop smoothness from genuine
    heterotypic + gapped constellations!"""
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
        # For k=3, keep tol=0.05 pairwise type-pair control? Check speed: tol=None is 5x faster and we filter homotypic 1-hop explicitly!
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

    sig_all = [r["key"] for r in res["selected"]]
    # Homophily-filtered: keep FWER-sig heterotypic + gapped motifs FIRST, then supplement with
    # top positive-excess heterotypic/gapped local maxima (so diverse cross-type slots are well-populated!)
    het_sig = [key for key in sig_all if not is_trivial_homotypic_1hop(key)]
    all_peaks_sorted = sorted(
        [r for r in res["peaks"] if r["excess"] > 0 and not is_trivial_homotypic_1hop(r["key"])],
        key=lambda r: -r["excess"],
    )
    all_shoulders_sorted = sorted(
        [r for r in res["shoulders"] if r["residual"] > 0 and not is_trivial_homotypic_1hop(r["key"])],
        key=lambda r: -r["residual"],
    )
    het_pool = list(dict.fromkeys(
        het_sig
        + [r["key"] for r in all_peaks_sorted[:30]]
        + [r["key"] for r in all_shoulders_sorted[:15]]
    ))
    all_obs_het = [key for key in obs_c.keys() if not is_trivial_homotypic_1hop(key)]
    # Count how many of raw FWER-sig were trivial 1-hop homotypic smoothness!
    n_homotypic_dropped = sum(1 for key in sig_all if is_trivial_homotypic_1hop(key))
    n_gapped_in_pool = sum(1 for key in het_pool if any(e >= 4 for e in key[1]))
    return {
        "observed_keys": len(obs_c),
        "n_raw_sig": len(sig_all),
        "n_homotypic_1hop_in_raw_sig": n_homotypic_dropped,
        "n_het_sig": len(het_sig),
        "n_gapped_in_selected": n_gapped_in_pool,
        "selected": het_pool[:40],
        "all_obs_keys": list(obs_c.keys()),
        "all_obs_het_keys": all_obs_het,
    }


def residual_birth_dyadic_motifs(G_tr_list, residuals_tr, k, existing_keys, n_birth=12, min_count=6):
    """Round-2 Residual Structural Rewiring (Prediction-Guided Birth of New Dyadic Motifs!):
    Finds new heterotypic / gapped k-node constellations on Train whose per-image counts have
    the strongest signed correlation with the remaining Train prediction residual r = y - y_hat,
    deduplicated by `autoseed_graph` local-maximum neighbourhood (no 1-edit collateral twins)!"""
    # Split Train into high-positive-residual (missed cats) and high-negative-residual (missed dogs)
    pos_idx = np.argsort(residuals_tr)[-180:]
    neg_idx = np.argsort(residuals_tr)[:180]

    def count_subset(indices):
        tot = Counter()
        for idx in indices:
            c, _ = fm.count_fragments(G_tr_list[idx], k=k, label="label", edge_label="elabel", min_count=1)
            tot.update(c)
        return tot

    c_pos = count_subset(pos_idx)
    c_neg = count_subset(neg_idx)
    existing_set = set(existing_keys)

    # Signed residual contrast: excess in missed-cats vs missed-dogs (and vice versa!)
    pos_excess = {key: (c_pos[key] - c_neg.get(key, 0))
                  for key in c_pos if c_pos[key] >= min_count and key not in existing_set and not is_trivial_homotypic_1hop(key)
                  and c_pos[key] > c_neg.get(key, 0)}
    neg_excess = {key: (c_neg[key] - c_pos.get(key, 0))
                  for key in c_neg if c_neg[key] >= min_count and key not in existing_set and not is_trivial_homotypic_1hop(key)
                  and c_neg[key] > c_pos.get(key, 0)}

    # Apply REAL `autoseed_graph` local_maxima deduplication so newly born motifs are NOT 1-edit shadows!
    peaks_pos = ag.local_maxima(pos_excess) if pos_excess else []
    peaks_neg = ag.local_maxima(neg_excess) if neg_excess else []

    top_pos = [key for key, _ in sorted(peaks_pos, key=lambda kv: -kv[1])[:n_birth // 2]]
    top_neg = [key for key, _ in sorted(peaks_neg, key=lambda kv: -kv[1])[:n_birth - len(top_pos)]]
    born = list(dict.fromkeys(top_pos + top_neg))
    return born


class ImprovedUrAutoseedV3(nn.Module):
    """Ur-Autoseed v3:
      - Soft/Fuzzy Graph-PWM over sparse dyadic-gapped k=2 & k=3 constellations (additive readout!)
      - Optional Recursive Compositional Nesting (localized L2 dyad super-parts -> nested L3 via
        competitive max/LSE pooling — avoiding Lean 4 avg-pooling erasure!)
      - Optional Anti-Motif Crater channels (soft absence/min activation alongside positive peaks!)
      - Optional L1 Soft Curvelet Fisher Vector + low-decay direct linear head (Spring.lean safe!).
    """
    def __init__(self, init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3,
                 include_l1=False, include_recursive=False, include_craters=False):
        super().__init__()
        V, D = init_mus.shape
        E_ch = init_edge_c.shape[0]
        self.V = V
        self.D = D
        self.E_ch = E_ch
        self.include_l1 = include_l1
        self.include_recursive = include_recursive
        self.include_craters = include_craters

        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        self.edge_mus = nn.Parameter(torch.from_numpy(init_edge_c.astype(np.float32)))
        self.edge_log_sigs = nn.Parameter(torch.full((E_ch, 3), math.log(0.42), dtype=torch.float32))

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

        # Recursive Level-2 super-part projection (compresses localized node-level k=2 activations
        # into R=8 super-parts, then scores macro dyadic pairs across Shell-2 & Shell-4 -> R*R*2 = 128D!)
        self.R_super = 8
        if include_recursive and self.n_k2 > 0:
            self.super_proj = nn.Linear(self.n_k2, self.R_super, bias=True)
            rec_dim = self.R_super * 2 + self.R_super * self.R_super * 2
        else:
            self.super_proj = None
            rec_dim = 0

        l1_dim = (V * 2 + V * D) if include_l1 else 0
        crater_dim = (V + self.n_k2) if include_craters else 0
        total_dim = l1_dim + self.n_k2 + self.n_k3 + rec_dim + crater_dim

        # Record slice indices for motif pruning in Round 2!
        self.k2_slice = (l1_dim, l1_dim + self.n_k2)
        self.k3_slice = (l1_dim + self.n_k2, l1_dim + self.n_k2 + self.n_k3)

        self.head = nn.Linear(total_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, X_desc, rel_geom, reach):
        B, K, D = X_desc.shape
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)  # (B, K, V, D)
        inv_var = torch.exp(-2.0 * self.log_sigs.clamp(-1.5, 1.5)).unsqueeze(0).unsqueeze(0)
        log_k = -0.5 * (diff * diff * inv_var).sum(dim=-1)               # (B, K, V)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)              # (B, K, V)
        peak_act = torch.exp((log_k / D).clamp(-10.0, 0.0))              # (B, K, V)

        # Smooth Dyadic Log-Polar Edge Tensor W_e: (B, K, K, 9)
        ediff = rel_geom.unsqueeze(3) - self.edge_mus[None, None, None, :, :]
        e_inv = torch.exp(-2.0 * self.edge_log_sigs.clamp(-1.5, 1.2))[None, None, None, :, :]
        W_e = torch.exp(-0.5 * (ediff * ediff * e_inv).sum(dim=-1)) * reach[None, :, :, None]
        eye_off = (1.0 - torch.eye(K, device=X_desc.device))[None, :, :, None].expand(B, K, K, 1)
        W_all = torch.cat([eye_off, W_e], dim=-1)
        W_all_T = W_all.transpose(1, 2)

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
            A_k2 = W_all[:, :, :, self.k2_e01] * W_all_T[:, :, :, self.k2_e10]  # (B, K, K, M2)
            g0 = gamma[:, :, self.k2_c0]                                         # (B, K, M2)
            g1 = gamma[:, :, self.k2_c1]                                         # (B, K, M2)
            # Node-localized L2 activation: at each node i, how strongly does motif m anchor at i?
            node_k2_act = torch.einsum("bim,bijm,bjm->bim", g0, A_k2, g1)        # (B, K, M2)
            f_k2_raw = node_k2_act.sum(dim=1) / float(K)                         # (B, M2)
            f_k2 = torch.sqrt(f_k2_raw.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k2, dim=1))

        if self.n_k3 > 0:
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
                T02 = torch.matmul(P01, P12)
                sc = (T02 * A02.permute(0, 3, 1, 2)).sum(dim=(2, 3)) / float(K * K)
                k3_chunks.append(sc)
            f_k3 = torch.cat(k3_chunks, dim=1)
            f_k3 = torch.sqrt(f_k3.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k3, dim=1))

        # Upgrade 4: Recursive Compositional Nesting (Localized L2 super-parts -> Macro Shell-2 & Shell-4!)
        if self.super_proj is not None and node_k2_act is not None:
            # Competitive log-sum-exp / softmax over R super-parts per grid node (no avg-pooling erasure!)
            sup_logits = self.super_proj(torch.sqrt(node_k2_act.clamp(min=0.0) + 1e-6))  # (B, K, R)
            sup_gamma = torch.softmax(sup_logits, dim=-1)
            sup_max = torch.sigmoid(sup_logits).max(dim=1).values                        # (B, R)
            sup_lse = torch.logsumexp(sup_logits, dim=1) / math.log(float(K))            # (B, R)
            # Macro gapped shells: Shell-2 (edge idx 3..5 in W_e) & Shell-4 (edge idx 6..8 in W_e)
            W_sh2 = W_e[:, :, :, 3:6].sum(dim=-1)  # (B, K, K)
            W_sh4 = W_e[:, :, :, 6:9].sum(dim=-1)  # (B, K, K)
            st = sup_gamma.transpose(1, 2)         # (B, R, K)
            m_sh2 = torch.bmm(torch.bmm(st, W_sh2), sup_gamma).reshape(B, -1) / float(K)
            m_sh4 = torch.bmm(torch.bmm(st, W_sh4), sup_gamma).reshape(B, -1) / float(K)
            f_rec = torch.cat([sup_max, sup_lse, torch.sqrt(m_sh2.clamp(min=0.0)+1e-6), torch.sqrt(m_sh4.clamp(min=0.0)+1e-6)], dim=1)
            parts.append(F.normalize(f_rec, dim=1))

        # Upgrade 5: Anti-Motif / Absence Craters (soft absence of prototypes & k=2 motifs!)
        if self.include_craters:
            # Absence crater: 1 - max_i peak_act[i, v] (fires strongly when an expected part is ABSENT!)
            crater_v = 1.0 - peak_act.max(dim=1).values  # (B, V)
            crater_k2 = torch.exp(-5.0 * f_k2_raw.clamp(min=0.0)) if f_k2_raw is not None else torch.zeros((B, 0), device=X_desc.device)
            f_crat = torch.cat([crater_v, crater_k2], dim=1)
            parts.append(F.normalize(f_crat, dim=1))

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


def fit_v3_model(tag, init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3,
                 D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
                 include_l1=False, include_recursive=False, include_craters=False,
                 move_centers=False, epochs=40, seed=SEED):
    set_seed(seed)
    model = ImprovedUrAutoseedV3(
        init_mus, init_log_sigs, init_edge_c, keys_k2, keys_k3,
        include_l1=include_l1, include_recursive=include_recursive, include_craters=include_craters,
    ).to(DEVICE)

    head_params = list(model.head.parameters()) + (list(model.super_proj.parameters()) if model.super_proj is not None else [])
    if not move_centers:
        for p in (model.mus, model.log_sigs, model.edge_mus, model.edge_log_sigs):
            p.requires_grad = False
        params = [{"params": head_params, "lr": 2.5e-2, "weight_decay": 1.5e-2}]
    else:
        params = [
            {"params": head_params, "lr": 2.5e-2, "weight_decay": 1.5e-2},
            {"params": [model.mus, model.log_sigs, model.edge_mus, model.edge_log_sigs],
             "lr": 1.8e-2, "weight_decay": 1e-4},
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
            loss.backward()
            opt.step()
        sched.step()
        z_va = predict_model(model, D_va, R_va, reach_t)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        if nl < best_nll:
            best_nll = nl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    z_tr = predict_model(model, D_tr, R_tr, reach_t)
    z_va = predict_model(model, D_va, R_va, reach_t)
    z_te = predict_model(model, D_te, R_te, reach_t)
    z_rot = predict_model(model, D_rot, R_rot, reach_t)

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
    print(f"Device: {DEVICE} | IMPROVED UR-AUTOSEED v3 (Dyadic Gapped Shells + Homophily Fix + Residual Rewiring + Recursion + Craters)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = DenseCurveletDyadicFrontend(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    D_tr, R_tr, reach, dist_mat = fe.extract(X_tr, grid_n=8)
    D_va, R_va, _, _ = fe.extract(X_va, grid_n=8)
    D_te, R_te, _, _ = fe.extract(X_te, grid_n=8)
    D_rot, R_rot, _, _ = fe.extract(X_rot, grid_n=8)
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
    print(f"1. Dense 8x8 Dyadic Log-Polar frontend + GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Build DYADIC GAPPED discrete 8x8 graphs on 180 Train images + run ACTUAL `autoseed_graph`!
    print("2. Running ACTUAL `autoseed_graph` (`permuted_labels` spatial null + homophily filter) on DYADIC GAPPED graphs...")
    t2 = time.time()
    disc_idx = rng.choice(N_tr, size=180, replace=False)
    disc_graphs = []
    for i in disc_idx:
        labs = gmm.predict(D_tr[i])
        disc_graphs.append(build_dyadic_gapped_discrete_graph(labs, R_tr[i], dist_mat, INIT_DYADIC_EDGES))

    d2 = discover_homophily_fixed_dyadic_autoseed(disc_graphs, k=2, n_null=39, min_count=4, seed=SEED)
    d3 = discover_homophily_fixed_dyadic_autoseed(disc_graphs, k=3, n_null=39, min_count=4, seed=SEED)
    print(f"   k=2: obs={d2['observed_keys']:5d} | raw FWER-sig={d2['n_raw_sig']} (trivial 1-hop homotypic={d2['n_homotypic_1hop_in_raw_sig']}!) "
          f"-> het/gapped pool={len(d2['selected'])} (gapped={d2['n_gapped_in_selected']})")
    print(f"   k=3: obs={d3['observed_keys']:5d} | raw FWER-sig={d3['n_raw_sig']} (trivial 1-hop homotypic={d3['n_homotypic_1hop_in_raw_sig']}!) "
          f"-> het/gapped pool={len(d3['selected'])} (gapped={d3['n_gapped_in_selected']}) ({time.time()-t2:.1f}s)")

    as_k2 = d2["selected"]
    as_k3 = d3["selected"]

    # Matched-size random dyadic-gapped control (exact same M2 and M3 counts!)
    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(as_k2), replace=False)]
    rand_k3 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(as_k3), replace=False)]

    # 3. Round 1 Ablations (Frozen vs Pred-Guided; Dyadic Homophily-Fixed Autoseed vs Matched Random!)
    print("\n3. ROUND 1: Dyadic Gapped + Homophily-Fixed `autoseed_graph` vs. Matched Random Controls...")
    results = {}

    _, results["M1_Frozen_DyadicHet_Autoseed_L2L3"], _ = fit_v3_model(
        "M1_Frozen_DyadicHet_Autoseed_L2L3", init_mus, init_log_sigs, INIT_DYADIC_EDGES, as_k2, as_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=False, epochs=40,
    )
    m_as_r1, results["M2_PredGuided_DyadicHet_Autoseed_L2L3"], z_tr_r1 = fit_v3_model(
        "M2_PredGuided_DyadicHet_Autoseed_L2L3", init_mus, init_log_sigs, INIT_DYADIC_EDGES, as_k2, as_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=True, epochs=40,
    )
    _, results["M3a_Frozen_RandomDyadic_Ctrl_L2L3"], _ = fit_v3_model(
        "M3a_Frozen_RandomDyadic_Ctrl_L2L3", init_mus, init_log_sigs, INIT_DYADIC_EDGES, rand_k2, rand_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=False, epochs=40,
    )
    _, results["M3b_PredGuided_RandomDyadic_Ctrl_L2L3"], _ = fit_v3_model(
        "M3b_PredGuided_RandomDyadic_Ctrl_L2L3", init_mus, init_log_sigs, INIT_DYADIC_EDGES, rand_k2, rand_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, move_centers=True, epochs=40,
    )

    # 4. ROUND 2: PREDICTION-GUIDED STRUCTURAL REWIRING (PRUNE WEAKEST 25% + RESIDUAL BIRTH VIA `autoseed_graph`!)
    print("\n4. ROUND 2: Structural Rewiring — Prune weakest 25% + Residual Birth on moved prototypes/edges...")
    t4 = time.time()
    # Re-encode Train graphs using the MOVED prototypes & MOVED dyadic edge centers from Round 1!
    moved_mus = m_as_r1.mus.detach().cpu().numpy()
    moved_sigs = np.exp(m_as_r1.log_sigs.detach().cpu().numpy())
    moved_edges = m_as_r1.edge_mus.detach().cpu().numpy()

    def predict_moved_labels(D_i):
        # MAP label under moved prototypes
        diff = D_i[:, None, :] - moved_mus[None, :, :]
        d2_m = ((diff / (moved_sigs[None, :, :] + 1e-4)) ** 2).sum(axis=-1)
        return np.argmin(d2_m, axis=1)

    # Build moved discrete graphs on a 500-image stratified Train sample for fast residual birth
    res_tr = y_tr.astype(np.float32) - sigmoid(z_tr_r1)
    # Pick top 220 missed cats (highest positive residual) + top 220 missed dogs (lowest negative residual)
    rewire_idx = np.concatenate([np.argsort(res_tr)[-220:], np.argsort(res_tr)[:220]])
    G_tr_moved = [build_dyadic_gapped_discrete_graph(predict_moved_labels(D_tr[i]), R_tr[i], dist_mat, moved_edges)
                  for i in rewire_idx]
    res_sub = res_tr[rewire_idx]

    # Prune bottom 25% of k2 and k3 motifs by |head weight|
    w_head = m_as_r1.head.weight.detach().cpu().numpy()[0]
    w_k2 = np.abs(w_head[m_as_r1.k2_slice[0]:m_as_r1.k2_slice[1]])
    w_k3 = np.abs(w_head[m_as_r1.k3_slice[0]:m_as_r1.k3_slice[1]])
    keep_k2_n = max(10, int(round(0.75 * len(as_k2))))
    keep_k3_n = max(10, int(round(0.75 * len(as_k3))))
    kept_k2 = [as_k2[i] for i in np.argsort(w_k2)[-keep_k2_n:]]
    kept_k3 = [as_k3[i] for i in np.argsort(w_k3)[-keep_k3_n:]]

    n_birth_k2 = len(as_k2) - len(kept_k2) + 8
    n_birth_k3 = len(as_k3) - len(kept_k3) + 8
    born_k2 = residual_birth_dyadic_motifs(G_tr_moved, res_sub, k=2, existing_keys=kept_k2, n_birth=n_birth_k2)
    born_k3 = residual_birth_dyadic_motifs(G_tr_moved, res_sub, k=3, existing_keys=kept_k3, n_birth=n_birth_k3)
    rewired_k2 = kept_k2 + born_k2
    rewired_k3 = kept_k3 + born_k3
    print(f"   Rewired motifs: k2={len(kept_k2)} kept + {len(born_k2)} residual-born = {len(rewired_k2)} | "
          f"k3={len(kept_k3)} kept + {len(born_k3)} residual-born = {len(rewired_k3)} ({time.time()-t4:.1f}s)")

    # Round-2 Rewired Sparse L2+L3 (same compact scale, now structurally rewired!)
    _, results["M4_Round2_Rewired_Autoseed_L2L3"], _ = fit_v3_model(
        "M4_Round2_Rewired_Autoseed_L2L3", moved_mus, m_as_r1.log_sigs.detach().cpu().numpy(), moved_edges,
        rewired_k2, rewired_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=False, include_recursive=False, include_craters=False, move_centers=True, epochs=40,
    )

    # Full Improved Ur-Autoseed v3: Rewired Dyadic Gapped L2+L3 + Recursive L2->L3 + Anti-Motif Craters + L1!
    _, results["M5_Full_UrAutoseed_v3_Rec_Craters_L1"], _ = fit_v3_model(
        "M5_Full_UrAutoseed_v3_Rec_Craters_L1", moved_mus, m_as_r1.log_sigs.detach().cpu().numpy(), moved_edges,
        rewired_k2, rewired_k3,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=True, include_recursive=True, include_craters=True, move_centers=True, epochs=45,
    )

    # Matched-size Random Dyadic Full Control (same L1 + Rec + Craters + same motif count as M5!)
    rand_k2_m5 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(rewired_k2), replace=False)]
    rand_k3_m5 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(rewired_k3), replace=False)]
    _, results["M6_Full_RandomDyadic_Ctrl_Rec_Craters_L1"], _ = fit_v3_model(
        "M6_Full_RandomDyadic_Ctrl_Rec_Craters_L1", init_mus, init_log_sigs, INIT_DYADIC_EDGES,
        rand_k2_m5, rand_k3_m5,
        D_tr, R_tr, y_tr, D_va, R_va, y_va, D_te, R_te, y_te, br_te, D_rot, R_rot, reach_t,
        include_l1=True, include_recursive=True, include_craters=True, move_centers=True, epochs=45,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "dyadic_autoseed_discovery": {
            "k=2": {k: v for k, v in d2.items() if isinstance(v, int)},
            "k=3": {k: v for k, v in d3.items() if isinstance(v, int)},
            "round2_rewired_k2": {"kept": len(kept_k2), "born": len(born_k2)},
            "round2_rewired_k3": {"kept": len(kept_k3), "born": len(born_k3)},
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v3_dyadic_gapped_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v3 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
