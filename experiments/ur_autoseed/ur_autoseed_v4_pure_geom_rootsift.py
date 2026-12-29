#!/usr/bin/env python3
"""Ur-Autoseed v4: Purely-Geometric Dyadic Shells (Zero Fixed-Edge Content Leakage)
+ Canonical SIM(2)-Aligned Local RootSIFT-Curvelet-Color Node Descriptors.

Directly integrates TWO cross-domain breakthroughs:
  1. Purely-Geometric Fixed-Edge Dyadic Discovery (via `autoseed_graph.dyadic`):
     Following peer thread 6e1a1c83's music discovery, placing content (like pairwise
     orientation dtheta) onto FIXED graph edges accidentally freezes content inside the
     `permuted_labels` spatial null. Using `ag.dyadic_shell_graph` with purely geometric
     shell IDs `shell in {1, 2, 3}` (1-hop ~15px, 2-hop ~30px, 4-hop ~60px) restores exact
     null exchangeability, sharpens statistical power (V=16 x E=3 = 768 dyad types vs v3's
     V=12 x E=9 = 1,296), and gives 1-to-1 correspondence between discovered `autoseed_graph`
     motifs and the differentiable radial-shell soft Graph-PWM!
  2. Canonical Rotation-Aligned Local RootSIFT + Curvelet + OpponentColor Node Descriptors:
     Replaces v3's 29D spatially-pooled orientation histograms (blind to local asymmetric
     corners, ear tips, snouts) with exact SIM(2)-canonical local RootSIFT (fine 3x3x8=72D
     + coarse 2x2x8=32D rotated to each node's continuous 36-bin parabolic gradient peak on a
     perfectly centered 8x8 grid [11.5..115.5]) + Curvelet + OpponentColor, PCA-whitened
     strictly on Train to 48D (with 1st+2nd order L1 Soft Fisher Vector in the Full model).

Evaluated on the EXACT SAME locked zero-homology Oxford-IIIT Pet split (Train=2480, Val=600
unseen furry breeds, Test=600 w/ 100 unseen hairless Sphynx + Rot90 OOD) against matched-size
random purely-geometric dyadic controls, Ur-Autoseed v3, 2012 IFV+SPM, and 241k E2E CNN.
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
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# Use the freshly merged `autoseed_graph.dyadic` from this repo (or main)!
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm

warnings.filterwarnings("ignore")

PET_PARQUET = "/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/oxford_pets_train.parquet"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20261229


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_exact_same_split(size=128):
    """Exact same locked zero-homology Oxford-IIIT Pet split used across v1/v2/v3 & 2012 IFV+SPM."""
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


class CanonicalRootSIFTCurveletFrontend(nn.Module):
    """Exact SIM(2)-canonical Dense 8x8 frontend on centered coordinates [11.5..115.5]:
      - Fine canonical local RootSIFT:   3x3 spatial cells x 8 rel-orientations = 72D (~18x18 patch)
      - Coarse canonical local RootSIFT: 2x2 spatial cells x 8 rel-orientations = 32D (~30x30 patch)
      - Canonical Curvelet + OpponentColor + Variance + Radial distance         = 29D
    Total = 133D raw node descriptor, mathematically Rot90-exact!"""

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

        # Isotropic Gaussian smoothing kernel (sigma=1.0, 5x5) for clean gradients
        g1 = torch.exp(-0.5 * (torch.arange(-2, 3, dtype=torch.float32) ** 2))
        g2 = (g1[:, None] * g1[None, :])
        g2 = g2 / g2.sum()
        self.register_buffer("gauss5", g2[None, None, :, :])

        # Circular Gaussian weights for 36-bin canonical orientation estimation (17x17 window, sigma=5.5)
        oy, ox = torch.meshgrid(
            torch.arange(-8, 9, dtype=torch.float32),
            torch.arange(-8, 9, dtype=torch.float32),
            indexing="ij",
        )
        ow = torch.exp(-(ox * ox + oy * oy) / (2.0 * 5.5 * 5.5))
        self.register_buffer("ori_off_x", ox.reshape(-1))
        self.register_buffer("ori_off_y", oy.reshape(-1))
        self.register_buffer("ori_w", ow.reshape(-1))

        # Precompute canonical rotated patch sample offsets & spatial sub-cell weights:
        # Fine: 9x9 points over [-8.8, +8.8] -> 3x3 soft spatial cells (sigma_cell = 3.2)
        self._register_patch_grid("fine", n_pts=9, half_span=8.8, n_cells=3, cell_sig=3.2, env_sig=6.8)
        # Coarse: 9x9 points over [-15.2, +15.2] -> 2x2 soft spatial cells (sigma_cell = 6.5)
        self._register_patch_grid("coarse", n_pts=9, half_span=15.2, n_cells=2, cell_sig=6.5, env_sig=12.0)

    def _register_patch_grid(self, prefix, n_pts, half_span, n_cells, cell_sig, env_sig):
        u = torch.linspace(-half_span, half_span, n_pts, dtype=torch.float32)
        py, px = torch.meshgrid(u, u, indexing="ij")
        px_f, py_f = px.reshape(-1), py.reshape(-1)  # (P,)
        env = torch.exp(-(px_f * px_f + py_f * py_f) / (2.0 * env_sig * env_sig))  # (P,)

        centers = torch.linspace(-half_span * (1.0 - 1.0 / n_cells),
                                 half_span * (1.0 - 1.0 / n_cells), n_cells, dtype=torch.float32)
        cy, cx = torch.meshgrid(centers, centers, indexing="ij")
        cx_f, cy_f = cx.reshape(-1), cy.reshape(-1)  # (C,)
        d2 = (px_f[:, None] - cx_f[None, :]) ** 2 + (py_f[:, None] - cy_f[None, :]) ** 2
        w_cell = torch.exp(-d2 / (2.0 * cell_sig * cell_sig)) * env[:, None]  # (P, C)
        w_cell = w_cell / (w_cell.sum(dim=0, keepdim=True) + 1e-8)
        self.register_buffer(f"{prefix}_px", px_f)
        self.register_buffer(f"{prefix}_py", py_f)
        self.register_buffer(f"{prefix}_wcell", w_cell)  # (P, C)

    def _extract_canonical_rootsift(self, grad_feat, cx, cy, theta, prefix, H, W):
        """Sample rotated patch at (cx, cy) oriented by theta and pool into C x 8 RootSIFT."""
        B, K = theta.shape
        px = getattr(self, f"{prefix}_px")       # (P,)
        py = getattr(self, f"{prefix}_py")       # (P,)
        wcell = getattr(self, f"{prefix}_wcell") # (P, C)
        P, C = wcell.shape

        ct = torch.cos(theta).unsqueeze(-1)  # (B, K, 1)
        st = torch.sin(theta).unsqueeze(-1)  # (B, K, 1)
        # Rotated sample offsets in image pixel coordinates
        rx = cx[None, :, None] + ct * px[None, None, :] - st * py[None, None, :]
        ry = cy[None, :, None] + st * px[None, None, :] + ct * py[None, None, :]

        # Normalize to align_corners=True grid_sample coordinates in [-1, 1]
        gx_n = (rx / ((W - 1.0) * 0.5)) - 1.0
        gy_n = (ry / ((H - 1.0) * 0.5)) - 1.0
        grid = torch.stack([gx_n, gy_n], dim=-1).reshape(B, K * P, 1, 2)

        # grad_feat: (B, 3, H, W) = [mag, cos(phi), sin(phi)]
        samp = F.grid_sample(grad_feat, grid, mode="bilinear", padding_mode="border", align_corners=True)
        samp = samp.squeeze(-1).permute(0, 2, 1).reshape(B, K, P, 3)
        mag = samp[..., 0].clamp(min=0.0)
        g_cos = samp[..., 1]
        g_sin = samp[..., 2]

        # Exact trigonometric rotation of gradient direction by -theta
        rel_cos = g_cos * ct + g_sin * st
        rel_sin = g_sin * ct - g_cos * st
        rel_ang = torch.atan2(rel_sin, rel_cos) % (2.0 * math.pi)  # [0, 2pi)

        # Soft linear binning into 8 orientation bins
        bf = rel_ang * (8.0 / (2.0 * math.pi))  # [0, 8)
        b0 = torch.floor(bf).long() % 8
        b1 = (b0 + 1) % 8
        f1 = bf - torch.floor(bf)
        f0 = 1.0 - f1

        hist = torch.zeros((B, K, C, 8), device=grad_feat.device, dtype=torch.float32)
        # Weighted contribution per (B, K, P, C)
        mw = mag.unsqueeze(-1) * wcell[None, None, :, :]  # (B, K, P, C)
        w0 = mw * f0.unsqueeze(-1)
        w1 = mw * f1.unsqueeze(-1)
        # Scatter-add across 8 bins
        for b in range(8):
            m0 = (b0 == b).float().unsqueeze(-1)
            m1 = (b1 == b).float().unsqueeze(-1)
            hist[..., b] = (w0 * m0 + w1 * m1).sum(dim=2)

        flat = hist.reshape(B, K, C * 8)
        # Standard SIFT clip-renorm + RootSIFT Hellinger transform
        flat = flat / (flat.sum(dim=-1, keepdim=True) + 1e-6)
        flat = flat.clamp(max=0.22)
        flat = flat / (flat.sum(dim=-1, keepdim=True) + 1e-6)
        return torch.sqrt(flat + 1e-8)

    @torch.no_grad()
    def extract(self, X_rgb, grid_n=8, batch=64):
        N, H, W, _ = X_rgb.shape
        K = grid_n * grid_n
        # EXACTLY centered 8x8 grid: 11.5 + 115.5 = 127.0 = H - 1 (exact Rot90 symmetry!)
        coords_1d = np.linspace(11.5, H - 1.0 - 11.5, grid_n, dtype=np.float32)
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        coords = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)  # (64, 2) in [x, y]
        cx_t = torch.from_numpy(coords[:, 0]).to(DEVICE)
        cy_t = torch.from_numpy(coords[:, 1]).to(DEVICE)
        rad_norm = np.sqrt(((coords[:, 0] - (H - 1.0) / 2.0) ** 2 + (coords[:, 1] - (W - 1.0) / 2.0) ** 2)) / (H / 2.0)

        diff = coords[None, :, :] - coords[:, None, :]
        dist_mat = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12).astype(np.float32)
        r0 = float(coords_1d[1] - coords_1d[0])  # ~14.857px
        log_r = np.log2(np.maximum(dist_mat, 1.0) / r0).astype(np.float32)
        reach = np.exp(-np.maximum(0.0, dist_mat - 4.5 * r0) ** 2 / (2.0 * (1.0 * r0) ** 2))
        reach[dist_mat > 6.0 * r0] = 0.0
        np.fill_diagonal(reach, 0.0)

        # Sampling grid for 36-bin canonical orientation at each of the K=64 centers
        ori_rx = cx_t[:, None] + self.ori_off_x[None, :]  # (K, 289)
        ori_ry = cy_t[:, None] + self.ori_off_y[None, :]
        ori_grid_base = torch.stack([
            (ori_rx / ((W - 1.0) * 0.5)) - 1.0,
            (ori_ry / ((H - 1.0) * 0.5)) - 1.0,
        ], dim=-1).reshape(1, K * len(self.ori_off_x), 1, 2)

        # Sampling grid for bilinear curvelet/color readout at exact fractional (11.5..115.5) centers
        ctr_grid_base = torch.stack([
            (cx_t / ((W - 1.0) * 0.5)) - 1.0,
            (cy_t / ((H - 1.0) * 0.5)) - 1.0,
        ], dim=-1).reshape(1, K, 1, 2)

        all_sift, all_curv, all_thetas = [], [], []
        for start in range(0, N, batch):
            xb = torch.from_numpy(X_rgb[start:start+batch]).to(DEVICE)
            B_cur = xb.shape[0]
            R, G, B_c = xb[..., 0], xb[..., 1], xb[..., 2]
            Lum = (0.299 * R + 0.587 * G + 0.114 * B_c)[:, None, :, :]
            RG = ((R - G) / math.sqrt(2.0))[:, None, :, :]
            BY = ((R + G - 2.0 * B_c) / math.sqrt(6.0))[:, None, :, :]
            opp = torch.cat([Lum, RG, BY], dim=1)

            # 1. Exact isotropic Gaussian-smoothed gradients for RootSIFT
            lum_sm = F.conv2d(F.pad(Lum, (2, 2, 2, 2), mode="reflect"), self.gauss5)
            lum_p = F.pad(lum_sm, (1, 1, 1, 1), mode="reflect")
            gx_im = 0.5 * (lum_p[:, :, 1:-1, 2:] - lum_p[:, :, 1:-1, :-2])
            gy_im = 0.5 * (lum_p[:, :, 2:, 1:-1] - lum_p[:, :, :-2, 1:-1])
            gmag = torch.sqrt(gx_im * gx_im + gy_im * gy_im + 1e-10)
            gcos = gx_im / (gmag + 1e-8)
            gsin = gy_im / (gmag + 1e-8)
            grad_feat = torch.cat([gmag, gcos, gsin], dim=1)  # (B, 3, H, W)

            # 2. Exact 36-bin continuous canonical orientation theta_k in [0, 2pi)
            og = ori_grid_base.expand(B_cur, -1, -1, -1)
            osamp = F.grid_sample(grad_feat, og, mode="bilinear", padding_mode="border", align_corners=True)
            osamp = osamp.squeeze(-1).permute(0, 2, 1).reshape(B_cur, K, -1, 3)
            om = osamp[..., 0].clamp(min=0.0) * self.ori_w[None, None, :]
            oang = torch.atan2(osamp[..., 2], osamp[..., 1]) % (2.0 * math.pi)
            obf = oang * (36.0 / (2.0 * math.pi))
            ob0 = torch.floor(obf).long() % 36
            ob1 = (ob0 + 1) % 36
            of1 = obf - torch.floor(obf)
            of0 = 1.0 - of1
            ohist = torch.zeros((B_cur, K, 36), device=DEVICE, dtype=torch.float32)
            ohist.scatter_add_(2, ob0, om * of0)
            ohist.scatter_add_(2, ob1, om * of1)
            # Cyclic 3-tap smoothing [0.25, 0.5, 0.25] x2 for noise stability
            for _ in range(2):
                ohist = 0.5 * ohist + 0.25 * torch.roll(ohist, 1, dims=-1) + 0.25 * torch.roll(ohist, -1, dims=-1)
            pk = ohist.argmax(dim=-1)  # (B, K)
            pk_l = (pk - 1) % 36
            pk_r = (pk + 1) % 36
            vl = ohist.gather(2, pk_l.unsqueeze(-1)).squeeze(-1)
            vc = ohist.gather(2, pk.unsqueeze(-1)).squeeze(-1)
            vr = ohist.gather(2, pk_r.unsqueeze(-1)).squeeze(-1)
            denom = (vl - 2.0 * vc + vr)
            delta = torch.where(denom.abs() > 1e-8, 0.5 * (vl - vr) / denom, torch.zeros_like(vc)).clamp(-0.5, 0.5)
            theta = ((pk.float() + delta) % 36.0) * (2.0 * math.pi / 36.0)  # (B, K)

            # 3. Canonical Fine (72D) + Coarse (32D) RootSIFT
            rs_fine = self._extract_canonical_rootsift(grad_feat, cx_t, cy_t, theta, "fine", H, W)
            rs_coarse = self._extract_canonical_rootsift(grad_feat, cx_t, cy_t, theta, "coarse", H, W)
            sift_b = torch.cat([rs_fine, rs_coarse], dim=-1).cpu().numpy()  # (B, K, 104)

            # 4. Canonical Curvelet + Multi-scale OpponentColor (29D) sampled bilinearly at exact centers
            o_r1 = F.avg_pool2d(opp, 5, stride=1, padding=2)
            o_r2 = F.avg_pool2d(opp, 11, stride=1, padding=5)
            o_r3 = F.avg_pool2d(opp, 21, stride=1, padding=10)
            l_var = (F.avg_pool2d(Lum * Lum, 13, stride=1, padding=6)
                     - F.avg_pool2d(Lum, 13, stride=1, padding=6) ** 2).clamp(min=0.0).sqrt()

            cg = ctr_grid_base.expand(B_cur, -1, -1, -1)
            def _samp_ctr(feat_map):
                s = F.grid_sample(feat_map, cg, mode="bilinear", padding_mode="border", align_corners=True)
                return s.squeeze(-1).permute(0, 2, 1).cpu().numpy()  # (B, K, C)

            scale_mags = []
            for j in range(len(self.sigmas)):
                pad = self.ksizes[j] // 2
                re = F.conv2d(Lum, self.re_kernels[j], padding=pad)
                im = F.conv2d(Lum, self.im_kernels[j], padding=pad)
                mag = torch.sqrt(re * re + im * im + 1e-8)
                scale_mags.append(_samp_ctr(F.avg_pool2d(mag, 9, stride=1, padding=4)))  # (B, K, L)

            dom_ang = (scale_mags[1] + scale_mags[2]).argmax(axis=-1)  # (B, K)
            o1_g = _samp_ctr(o_r1)
            o2_g = _samp_ctr(o_r2)
            o3_g = _samp_ctr(o_r3)
            lv_g = _samp_ctr(l_var)[..., 0]

            curv_b = np.zeros((B_cur, K, 29), dtype=np.float32)
            for bi in range(B_cur):
                for ki in range(K):
                    a = int(dom_ang[bi, ki])
                    profs, energies = [], []
                    for mj in scale_mags:
                        v = np.roll(mj[bi, ki], -a)
                        sp = np.array([v[0], 0.5*(v[1]+v[7]), 0.5*(v[2]+v[6]), 0.5*(v[3]+v[5]), v[4]], dtype=np.float32)
                        s_tot = float(sp.sum()) + 1e-6
                        profs.append(sp / s_tot)
                        energies.append(math.log(s_tot + 1e-3))
                    c1, c2, c3 = o1_g[bi, ki], o2_g[bi, ki], o3_g[bi, ki]
                    curv_b[bi, ki] = np.concatenate([
                        profs[0], profs[1], profs[2],
                        np.array(energies, dtype=np.float32),
                        c1, c1 - c2, c2 - c3,
                        np.array([lv_g[bi, ki], rad_norm[ki]], dtype=np.float32),
                    ])

            all_sift.append(sift_b)
            all_curv.append(curv_b)
            all_thetas.append(theta.cpu().numpy())

        sift_all = np.concatenate(all_sift, axis=0)
        curv_all = np.concatenate(all_curv, axis=0)
        thetas_all = np.concatenate(all_thetas, axis=0)
        return sift_all, curv_all, thetas_all, coords, dist_mat, log_r, reach.astype(np.float32), r0


def fit_pca_whitened_nodes(sift_tr, curv_tr, splits_list, n_components=48):
    """Strictly fit block-balanced StandardScaler + whitened PCA on Train ONLY."""
    N_tr, K, D_s = sift_tr.shape
    D_c = curv_tr.shape[-1]
    sc_s = StandardScaler().fit(sift_tr.reshape(-1, D_s))
    sc_c = StandardScaler().fit(curv_tr.reshape(-1, D_c))

    def _combine(sf, cv):
        s_n = sc_s.transform(sf.reshape(-1, D_s)) / math.sqrt(float(D_s))
        c_n = sc_c.transform(cv.reshape(-1, D_c)) / math.sqrt(float(D_c))
        # Slight preference to RootSIFT (1.25x) + balanced Curvelet/Color (1.0x)
        return np.concatenate([1.25 * s_n, 1.0 * c_n], axis=1)

    X_comb_tr = _combine(sift_tr, curv_tr)
    pca = PCA(n_components=n_components, whiten=True, random_state=SEED).fit(X_comb_tr)

    out = []
    for sf, cv in splits_list:
        n_im = len(sf)
        Z = pca.transform(_combine(sf, cv)).reshape(n_im, K, n_components).astype(np.float32)
        out.append(Z)
    return out, float(pca.explained_variance_ratio_.sum())


def measure_rot90_invariance(D_te, D_rot, grid_n=8):
    """Verify exact Rot90 invariance of canonical RootSIFT+Curvelet node descriptors!
    Under np.rot90(img, k=1), pixel (r, c) moves to (H-1-c, r), so grid cell (gr, gc)
    moves to (grid_n - 1 - gc, gr)."""
    N, K, D = D_te.shape
    D_te_g = D_te.reshape(N, grid_n, grid_n, D)
    D_rot_g = D_rot.reshape(N, grid_n, grid_n, D)
    D_te_expected = np.rot90(D_te_g, k=1, axes=(1, 2)).reshape(-1, D)
    D_rot_flat = D_rot_g.reshape(-1, D)
    num = (D_te_expected * D_rot_flat).sum(axis=1)
    den = np.linalg.norm(D_te_expected, axis=1) * np.linalg.norm(D_rot_flat, axis=1) + 1e-8
    return float(np.mean(num / den))


def discover_pure_geom_dyadic(coords, labels_list, r0, k, n_null=39, min_count=4, seed=SEED):
    """Run `autoseed_graph.dyadic` with PURELY GEOMETRIC fixed edges (shell in {1, 2, 3})!
    Zero orientation/content leakage onto fixed edges -> exact `permuted_labels` null!"""
    graphs = [
        ag.dyadic_shell_graph(coords, labs, shells=(1.0, 2.0, 4.0), r0=r0, k_per_shell=2,
                              band=0.45, label_attr="label", edge_label="shell")
        for labs in labels_list
    ]
    res = ag.screen_dyadic_motifs(
        graphs, k=k, n_null=n_null, alpha=0.05, min_count=min_count,
        local_edge_labels=(1,), strata_cuts=(16,),
        label="label", edge_label="shell", swaps_per_node=3, seed=seed,
    )
    het_sig = [r["key"] for r in res["selected_non_homotypic"]]
    # Supplement with top positive-excess non-homotypic peaks & shoulders if needed, up to 48 motifs
    extra_peaks = [
        r["key"] for r in sorted(res["peaks"], key=lambda r: -r["excess"])
        if r["excess"] > 0 and not ag.is_homotypic_local(r["key"], local_edge_labels=(1,))
    ]
    extra_sh = [
        r["key"] for r in sorted(res["shoulders"], key=lambda r: -r["residual"])
        if r["residual"] > 0 and not ag.is_homotypic_local(r["key"], local_edge_labels=(1,))
    ]
    pool = list(dict.fromkeys(het_sig + extra_peaks[:40] + extra_sh[:16]))[:48]

    # Collect observed keys directly for matched random control
    U = nx.DiGraph()
    offset = 0
    for G in graphs:
        for u, d in G.nodes(data=True):
            U.add_node(u + offset, label=d["label"])
        for u, v, d in G.edges(data=True):
            U.add_edge(u + offset, v + offset, shell=d["shell"])
        offset += G.number_of_nodes()
    obs_c, _ = fm.count_fragments(U, k=k, label="label", edge_label="shell", min_count=min_count)

    n_gapped_sig = sum(1 for key in het_sig if any(e >= 2 for e in key[1]))
    n_gapped_pool = sum(1 for key in pool if any(e >= 2 for e in key[1]))
    return {
        "observed_keys": len(obs_c),
        "n_raw_sig": len(res["selected"]),
        "n_homotypic_1hop_in_raw_sig": res["n_homotypic_filtered"],
        "n_het_sig": len(het_sig),
        "n_gapped_in_het_sig": n_gapped_sig,
        "n_gapped_in_selected": n_gapped_pool,
        "selected": pool,
        "all_obs_keys": list(obs_c.keys()),
    }


def residual_birth_pure_geom(coords, labels_sub, residuals_sub, r0, k, existing_keys, n_birth=14, min_count=6):
    """Round-2 Residual Structural Rewiring on purely-geometric dyadic graphs with
    `autoseed_graph.local_maxima` deduplication!"""
    pos_idx = np.argsort(residuals_sub)[-180:]
    neg_idx = np.argsort(residuals_sub)[:180]

    def _count_sub(indices):
        tot = Counter()
        for idx in indices:
            G = ag.dyadic_shell_graph(coords, labels_sub[idx], shells=(1.0, 2.0, 4.0), r0=r0,
                                      k_per_shell=2, band=0.45, label_attr="label", edge_label="shell")
            c, _ = fm.count_fragments(G, k=k, label="label", edge_label="shell", min_count=1)
            tot.update(c)
        return tot

    c_pos = _count_sub(pos_idx)
    c_neg = _count_sub(neg_idx)
    existing_set = set(existing_keys)

    pos_ex = {key: (c_pos[key] - c_neg.get(key, 0))
              for key in c_pos if c_pos[key] >= min_count and key not in existing_set
              and not ag.is_homotypic_local(key, local_edge_labels=(1,))
              and c_pos[key] > c_neg.get(key, 0)}
    neg_ex = {key: (c_neg[key] - c_pos.get(key, 0))
              for key in c_neg if c_neg[key] >= min_count and key not in existing_set
              and not ag.is_homotypic_local(key, local_edge_labels=(1,))
              and c_neg[key] > c_pos.get(key, 0)}

    peaks_pos = ag.local_maxima(pos_ex) if pos_ex else []
    peaks_neg = ag.local_maxima(neg_ex) if neg_ex else []
    top_pos = [key for key, _ in sorted(peaks_pos, key=lambda kv: -kv[1])[:n_birth // 2]]
    top_neg = [key for key, _ in sorted(peaks_neg, key=lambda kv: -kv[1])[:n_birth - len(top_pos)]]
    return list(dict.fromkeys(top_pos + top_neg))


class PureGeomUrAutoseedV4(nn.Module):
    """Ur-Autoseed v4:
      - Exact 1-to-1 purely geometric dyadic shells (log2(r/r0) in {0.0, 1.0, 2.0}) -> 100% O(2) invariant!
      - Additive Soft Graph-PWM for sparse k=2 and k=3 motifs discovered by `autoseed_graph.dyadic`
      - Optional Recursive Compositional Nesting (localized L2 super-parts -> Macro Shell-2 & Shell-4)
      - Optional Anti-Motif Craters
      - Optional Canonical SIM(2) RootSIFT-Curvelet L1 Soft Fisher Vector (1st + 2nd order!).
    """
    def __init__(self, init_mus, init_log_sigs, keys_k2, keys_k3,
                 include_l1=False, include_recursive=False, include_craters=False,
                 init_shell_mus=None):
        super().__init__()
        V, D = init_mus.shape
        self.V = V
        self.D = D
        self.include_l1 = include_l1
        self.include_recursive = include_recursive
        self.include_craters = include_craters

        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        s_init = np.array([0.0, 1.0, 2.0], dtype=np.float32) if init_shell_mus is None else init_shell_mus.astype(np.float32)
        self.shell_mus = nn.Parameter(torch.from_numpy(s_init))
        self.shell_log_sigs = nn.Parameter(torch.full((3,), math.log(0.40), dtype=torch.float32))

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

        self.R_super = 10
        if include_recursive and self.n_k2 > 0:
            self.super_proj = nn.Linear(self.n_k2, self.R_super, bias=True)
            rec_dim = self.R_super * 2 + self.R_super * self.R_super * 2
        else:
            self.super_proj = None
            rec_dim = 0

        # L1 Soft Fisher Vector: mean + max + 1st-order mean residual + 2nd-order variance residual!
        l1_dim = (V * 2 + V * D * 2) if include_l1 else 0
        crater_dim = (V + self.n_k2) if include_craters else 0
        total_dim = l1_dim + self.n_k2 + self.n_k3 + rec_dim + crater_dim

        self.k2_slice = (l1_dim, l1_dim + self.n_k2)
        self.k3_slice = (l1_dim + self.n_k2, l1_dim + self.n_k2 + self.n_k3)

        self.head = nn.Linear(total_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, X_desc, log_r_t, reach_t):
        B, K, D = X_desc.shape
        sigs = torch.exp(self.log_sigs.clamp(-1.5, 1.5))
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)        # (B, K, V, D)
        norm_diff = diff / sigs.unsqueeze(0).unsqueeze(0)                      # (B, K, V, D)
        log_k = -0.5 * (norm_diff * norm_diff).sum(dim=-1)                     # (B, K, V)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)                    # (B, K, V)
        peak_act = torch.exp((log_k / D).clamp(-10.0, 0.0))                    # (B, K, V)

        # Purely-Geometric 3-Shell Radial Tensor W_e: (K, K, 3) -> shared across batch!
        sdiff = log_r_t.unsqueeze(-1) - self.shell_mus[None, None, :]          # (K, K, 3)
        s_inv = torch.exp(-2.0 * self.shell_log_sigs.clamp(-1.5, 1.0))[None, None, :]
        W_e = torch.exp(-0.5 * sdiff * sdiff * s_inv) * reach_t.unsqueeze(-1)  # (K, K, 3)
        eye_off = (1.0 - torch.eye(K, device=X_desc.device)).unsqueeze(-1)     # (K, K, 1)
        W_all = torch.cat([eye_off, W_e], dim=-1)                              # (K, K, 4)
        W_all_T = W_all.transpose(0, 1)                                        # (K, K, 4)

        parts = []
        if self.include_l1:
            l1_mean = peak_act.mean(dim=1)
            l1_max = peak_act.max(dim=1).values
            g_u = gamma.unsqueeze(-1)
            res1 = (g_u * norm_diff).mean(dim=1).reshape(B, -1)
            res2 = (g_u * (norm_diff * norm_diff - 1.0)).mean(dim=1).reshape(B, -1) * 0.5
            f_l1 = torch.cat([l1_mean, l1_max, res1, res2], dim=1)
            f_l1 = torch.sign(f_l1) * torch.sqrt(f_l1.abs() + 1e-6)
            parts.append(F.normalize(f_l1, dim=1))

        node_k2_act = None
        f_k2_raw = None
        if self.n_k2 > 0:
            A_k2 = W_all[:, :, self.k2_e01] * W_all_T[:, :, self.k2_e10]       # (K, K, M2)
            g0 = gamma[:, :, self.k2_c0]                                       # (B, K, M2)
            g1 = gamma[:, :, self.k2_c1]                                       # (B, K, M2)
            # Fast contraction: (B, K, M2)
            node_k2_act = torch.einsum("bim,ijm,bjm->bim", g0, A_k2, g1)
            f_k2_raw = node_k2_act.sum(dim=1) / float(K)
            f_k2 = torch.sqrt(f_k2_raw.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k2, dim=1))

        if self.n_k3 > 0:
            k3_chunks = []
            for s in range(0, self.n_k3, 32):
                e = min(s + 32, self.n_k3)
                A01 = (W_all[:, :, self.k3_e01[s:e]] * W_all_T[:, :, self.k3_e10[s:e]]).permute(2, 0, 1)  # (m, K, K)
                A12 = (W_all[:, :, self.k3_e12[s:e]] * W_all_T[:, :, self.k3_e21[s:e]]).permute(2, 0, 1)
                A02 = (W_all[:, :, self.k3_e02[s:e]] * W_all_T[:, :, self.k3_e20[s:e]]).permute(2, 0, 1)
                g0 = gamma[:, :, self.k3_c0[s:e]].permute(0, 2, 1)  # (B, m, K)
                g1 = gamma[:, :, self.k3_c1[s:e]].permute(0, 2, 1)
                g2 = gamma[:, :, self.k3_c2[s:e]].permute(0, 2, 1)
                P01 = g0.unsqueeze(3) * A01.unsqueeze(0) * g1.unsqueeze(2)     # (B, m, K, K)
                P12 = A12.unsqueeze(0) * g2.unsqueeze(2)                       # (B, m, K, K)
                T02 = torch.matmul(P01, P12)
                sc = (T02 * A02.unsqueeze(0)).sum(dim=(2, 3)) / float(K * K)
                k3_chunks.append(sc)
            f_k3 = torch.cat(k3_chunks, dim=1)
            f_k3 = torch.sqrt(f_k3.clamp(min=0.0) + 1e-6)
            parts.append(F.normalize(f_k3, dim=1))

        if self.super_proj is not None and node_k2_act is not None:
            sup_logits = self.super_proj(torch.sqrt(node_k2_act.clamp(min=0.0) + 1e-6))  # (B, K, R)
            sup_gamma = torch.softmax(sup_logits, dim=-1)
            sup_max = torch.sigmoid(sup_logits).max(dim=1).values
            sup_lse = torch.logsumexp(sup_logits, dim=1) / math.log(float(K))
            st = sup_gamma.transpose(1, 2)  # (B, R, K)
            W_sh2 = W_e[:, :, 1].unsqueeze(0).expand(B, -1, -1)
            W_sh4 = W_e[:, :, 2].unsqueeze(0).expand(B, -1, -1)
            m_sh2 = torch.bmm(torch.bmm(st, W_sh2), sup_gamma).reshape(B, -1) / float(K)
            m_sh4 = torch.bmm(torch.bmm(st, W_sh4), sup_gamma).reshape(B, -1) / float(K)
            f_rec = torch.cat([
                sup_max, sup_lse,
                torch.sqrt(m_sh2.clamp(min=0.0) + 1e-6),
                torch.sqrt(m_sh4.clamp(min=0.0) + 1e-6),
            ], dim=1)
            parts.append(F.normalize(f_rec, dim=1))

        if self.include_craters:
            crater_v = 1.0 - peak_act.max(dim=1).values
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


def predict_model(model, X_d, log_r_t, reach_t, batch=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_d), batch):
            xd = torch.from_numpy(X_d[i:i+batch]).to(DEVICE)
            outs.append(model(xd, log_r_t, reach_t).cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_v4_model(tag, init_mus, init_log_sigs, keys_k2, keys_k3,
                 D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
                 include_l1=False, include_recursive=False, include_craters=False,
                 move_centers=False, init_shell_mus=None, epochs=45, wd_head=2.0e-2, seed=SEED):
    set_seed(seed)
    model = PureGeomUrAutoseedV4(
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
            {"params": head_params, "lr": 2.2e-2, "weight_decay": wd_head},
            {"params": [model.mus, model.log_sigs, model.shell_mus, model.shell_log_sigs],
             "lr": 1.2e-2, "weight_decay": 1e-4},
        ]

    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(D_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=128, shuffle=True,
    )
    best_nll, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb, log_r_t, reach_t), yb)
            loss.backward()
            opt.step()
        sched.step()
        z_va = predict_model(model, D_va, log_r_t, reach_t)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        if nl < best_nll:
            best_nll = nl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    z_tr = predict_model(model, D_tr, log_r_t, reach_t)
    z_va = predict_model(model, D_va, log_r_t, reach_t)
    z_te = predict_model(model, D_te, log_r_t, reach_t)
    z_rot = predict_model(model, D_rot, log_r_t, reach_t)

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
    print(f"Device: {DEVICE} | UR-AUTOSEED v4 (Purely-Geometric Dyadic `autoseed_graph.dyadic` + Canonical RootSIFT-Curvelet)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = CanonicalRootSIFTCurveletFrontend(sigmas=(1.5, 3.2, 6.0), L=8, aspect=0.45).to(DEVICE)
    s_tr, c_tr, th_tr, coords, dist_mat, log_r, reach, r0 = fe.extract(X_tr, grid_n=8)
    s_va, c_va, _, _, _, _, _, _ = fe.extract(X_va, grid_n=8)
    s_te, c_te, _, _, _, _, _, _ = fe.extract(X_te, grid_n=8)
    s_rot, c_rot, _, _, _, _, _, _ = fe.extract(X_rot, grid_n=8)

    (D_tr, D_va, D_te, D_rot), pca_var = fit_pca_whitened_nodes(
        s_tr, c_tr, [(s_tr, c_tr), (s_va, c_va), (s_te, c_te), (s_rot, c_rot)], n_components=48,
    )
    rot90_cos = measure_rot90_invariance(D_te, D_rot, grid_n=8)
    log_r_t = torch.from_numpy(log_r).to(DEVICE)
    reach_t = torch.from_numpy(reach).to(DEVICE)

    V = 16
    rng = np.random.default_rng(SEED)
    flat_tr = D_tr.reshape(-1, D_tr.shape[-1])
    sub = flat_tr[rng.choice(len(flat_tr), size=50000, replace=False)]
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-2, random_state=SEED).fit(sub)
    init_mus = gmm.means_.astype(np.float32)
    init_log_sigs = (0.5 * np.log(gmm.covariances_ + 1e-4)).astype(np.float32)
    print(f"1. Canonical RootSIFT+Curvelet (133D -> PCA48, var={pca_var:.3f}, Rot90 node cos={rot90_cos:.4f}) "
          f"+ GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Purely-Geometric Dyadic Discovery via `autoseed_graph.dyadic`!
    print("2. Running `autoseed_graph.screen_dyadic_motifs` with PURELY GEOMETRIC fixed edges (shell in {1,2,3})...")
    t2 = time.time()
    disc_idx = rng.choice(len(D_tr), size=180, replace=False)
    disc_labels = [gmm.predict(D_tr[i]) for i in disc_idx]

    d2 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=2, n_null=39, min_count=4, seed=SEED)
    d3 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=3, n_null=39, min_count=4, seed=SEED)
    print(f"   k=2: obs={d2['observed_keys']:5d} | raw FWER-sig={d2['n_raw_sig']:3d} "
          f"(homotypic 1-hop={d2['n_homotypic_1hop_in_raw_sig']:2d}, het/gapped FWER-sig={d2['n_het_sig']:3d}, gapped_sig={d2['n_gapped_in_het_sig']:3d}) "
          f"-> selected={len(d2['selected'])} (gapped={d2['n_gapped_in_selected']})")
    print(f"   k=3: obs={d3['observed_keys']:5d} | raw FWER-sig={d3['n_raw_sig']:3d} "
          f"(homotypic 1-hop={d3['n_homotypic_1hop_in_raw_sig']:2d}, het/gapped FWER-sig={d3['n_het_sig']:3d}, gapped_sig={d3['n_gapped_in_het_sig']:3d}) "
          f"-> selected={len(d3['selected'])} (gapped={d3['n_gapped_in_selected']}) ({time.time()-t2:.1f}s)")

    as_k2, as_k3 = d2["selected"], d3["selected"]
    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(as_k2), replace=False)]
    rand_k3 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(as_k3), replace=False)]

    # 3. Round 1 Ablations: Purely-Geometric Sparse L2+L3 vs Matched Random Controls
    print("\n3. ROUND 1: Purely-Geometric Dyadic `autoseed_graph` (L2+L3) vs Matched Random Controls...")
    results = {}

    _, results["V4_M1_Frozen_PureGeom_Autoseed_L2L3"], _ = fit_v4_model(
        "V4_M1_Frozen_PureGeom_Autoseed_L2L3", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=False, move_centers=False, epochs=45,
    )
    m_r1, results["V4_M2_PredGuided_PureGeom_Autoseed_L2L3"], z_tr_r1 = fit_v4_model(
        "V4_M2_PredGuided_PureGeom_Autoseed_L2L3", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=False, move_centers=True, epochs=45,
    )
    _, results["V4_M3a_Frozen_RandomPureGeom_Ctrl_L2L3"], _ = fit_v4_model(
        "V4_M3a_Frozen_RandomPureGeom_Ctrl_L2L3", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=False, move_centers=False, epochs=45,
    )
    _, results["V4_M3b_PredGuided_RandomPureGeom_Ctrl_L2L3"], _ = fit_v4_model(
        "V4_M3b_PredGuided_RandomPureGeom_Ctrl_L2L3", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=False, move_centers=True, epochs=45,
    )

    # 4. Round 2: Structural Rewiring (Prune weakest 25% + Residual Birth via `autoseed_graph.local_maxima`)
    print("\n4. ROUND 2: Structural Rewiring on Moved Prototypes + Full Ur-Autoseed v4 vs Matched Control...")
    t4 = time.time()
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
    rewired_k2 = kept_k2 + born_k2
    rewired_k3 = kept_k3 + born_k3
    print(f"   Rewired pure-geom motifs: k2={len(kept_k2)}+{len(born_k2)}={len(rewired_k2)} | "
          f"k3={len(kept_k3)}+{len(born_k3)}={len(rewired_k3)} ({time.time()-t4:.1f}s)")

    _, results["V4_M4_Round2_Rewired_PureGeom_L2L3"], _ = fit_v4_model(
        "V4_M4_Round2_Rewired_PureGeom_L2L3", moved_mus, m_r1.log_sigs.detach().cpu().numpy(),
        rewired_k2, rewired_k3, D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=False, move_centers=True, init_shell_mus=moved_shells, epochs=45,
    )

    # Full Ur-Autoseed v4 (Rewired Pure-Geom Dyadic L2+L3 + Recursive + Craters + L1 RootSIFT-Curvelet FV)
    _, results["V4_M5_Full_UrAutoseed_v4_RootSIFT_PureGeom"], _ = fit_v4_model(
        "V4_M5_Full_UrAutoseed_v4_RootSIFT_PureGeom", moved_mus, m_r1.log_sigs.detach().cpu().numpy(),
        rewired_k2, rewired_k3, D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=True, include_recursive=True, include_craters=True,
        move_centers=True, init_shell_mus=moved_shells, epochs=50, wd_head=3.0e-2,
    )

    # Matched-size Random Pure-Geom Full Control (exact same L1 + Rec + Craters + motif counts!)
    rand_k2_m5 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(rewired_k2), replace=False)]
    rand_k3_m5 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(rewired_k3), replace=False)]
    _, results["V4_M6_Full_RandomPureGeom_Ctrl"], _ = fit_v4_model(
        "V4_M6_Full_RandomPureGeom_Ctrl", init_mus, init_log_sigs,
        rand_k2_m5, rand_k3_m5, D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=True, include_recursive=True, include_craters=True,
        move_centers=True, epochs=50, wd_head=3.0e-2,
    )

    # Also test Frozen L1 RootSIFT-Curvelet FV alone (clean ablation to see how much L2+L3+Rec+Craters adds on top of L1!)
    _, results["V4_M7_Ablation_L1_RootSIFT_FV_Only"], _ = fit_v4_model(
        "V4_M7_Ablation_L1_RootSIFT_FV_Only", init_mus, init_log_sigs,
        [], [], D_tr, y_tr, D_va, y_va, D_te, y_te, br_te, D_rot, log_r_t, reach_t,
        include_l1=True, include_recursive=False, include_craters=False,
        move_centers=True, epochs=50, wd_head=3.0e-2,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "frontend": {
            "raw_dim": 133,
            "pca_dim": 48,
            "pca_explained_var": round(pca_var, 4),
            "rot90_node_cosine_invariance": round(rot90_cos, 4),
            "V_prototypes": V,
            "r0_px": round(r0, 3),
        },
        "pure_geom_dyadic_discovery": {
            "k=2": {k: v for k, v in d2.items() if isinstance(v, int)},
            "k=3": {k: v for k, v in d3.items() if isinstance(v, int)},
            "round2_rewired_k2": {"kept": len(kept_k2), "born": len(born_k2)},
            "round2_rewired_k3": {"kept": len(kept_k3), "born": len(born_k3)},
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v4_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v4 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
