#!/usr/bin/env python3
"""Ur-Autoseed v5: Stripped-Down Pure Autoseed with Unified Steerable Circular-Harmonic Wavelets.

Directly answers: "Are we still Autoseed, or a Rube Goldberg stitch-up?"
Strips away ALL v3/v4 add-on gadgets:
  - NO `super_proj` neural layer / recursive projection
  - NO anti-motif craters
  - NO Round-2 residual-birth rewiring heuristic
  - NO stitched Curvelet + noisy patch-rotated RootSIFT frontends

Instead, uses ONLY THREE canonical Autoseed components:
  1. Unified Steerable Circular-Harmonic Wavelet Alphabet (orders m = 0, 1, 2, 3 across 3 dyadic
     scales on Opponent Color): exact O(2)-invariant magnitudes + within-scale & cross-scale
     bispectrum phase couplings (zero patch rotation, zero noisy argmax, Rot90 r ~ 1.000).
  2. Pure `autoseed_graph.screen_dyadic_motifs` Discovery (`shell in {1, 2, 3}`, purely geometric
     fixed edges -> exact `permuted_labels` spatial null + calibrated shoulders + homophily filter).
  3. Exact Soft Graph-PWM Scoring for k=1 (monomers), k=2 (dyadic dimers), and k=3 (dyadic trimers),
     with smooth complex-phasor SIM(2) edge couplings (bar alignment Re(v_i v_j^*), contour
     collinearity Re(v_i e_ij^{*2}), and dipole enclosure Re(u_i u_j^*)), plus optional continuous
     PWM refinement (the exact continuous analogue of multinomial PWM refinement in DNA Autoseed).

Strict ablation ladder on the EXACT SAME locked zero-homology Oxford-IIIT Pet split
(Train=2480, Val=600 unseen furry breeds, Test=600 incl. 100 unseen Sphynx + Rot90 OOD)
with matched-size random controls at every level!
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ur_autoseed_v4_pure_geom_rootsift import (
    DEVICE, SEED, OUT_DIR, set_seed, load_exact_same_split,
    measure_rot90_invariance, discover_pure_geom_dyadic,
    sigmoid, eval_probs,
)

warnings.filterwarnings("ignore")


class SteerableCircularHarmonicFrontend(nn.Module):
    """ONE unified mathematical filter family: 2D Complex Circular-Harmonic Wavelets
       psi_{j,m}(r, phi) = (r / sigma_j)^m * exp(-r^2 / (2 sigma_j^2)) * exp(i m phi)
    for dyadic scales sigma_j in (1.6, 3.4, 6.8) and angular orders m in {0, 1, 2, 3}.

    Produces:
      - Exact O(2)-invariant local node descriptors (67D): magnitudes, scale-normalized order
        ratios, within-scale bispectrum invariants (corners/tips/ridges/T-junctions),
        cross-scale phase couplings, and m=0/m=1 Opponent Color.
      - Exact O(2)-invariant smooth pairwise SIM(2) edge couplings between grid nodes i and j
        directly from complex m=1 and m=2 phasors (ZERO argmax angles, ZERO branch cuts!).
    """
    def __init__(self, sigmas=(1.6, 3.4, 6.8)):
        super().__init__()
        self.sigmas = sigmas
        self.ksizes = []
        self.gauss_k = nn.ParameterList()
        self.dog_k = nn.ParameterList()
        self.harm_re = nn.ParameterList()
        self.harm_im = nn.ParameterList()

        for s in sigmas:
            ksize = min(int(math.ceil(3.0 * s)) * 2 + 1, 29)
            self.ksizes.append(ksize)
            half = ksize // 2
            yy, xx = torch.meshgrid(
                torch.arange(-half, half + 1, dtype=torch.float32),
                torch.arange(-half, half + 1, dtype=torch.float32),
                indexing="ij",
            )
            r2 = xx * xx + yy * yy
            r = torch.sqrt(r2 + 1e-12)
            phi = torch.atan2(yy, xx)

            # m = 0 Gaussian low-pass & zero-mean DoG
            g1 = torch.exp(-r2 / (2.0 * s * s))
            g1 = g1 / g1.sum()
            g2 = torch.exp(-r2 / (2.0 * (1.75 * s) ** 2))
            g2 = g2 / g2.sum()
            dog = g1 - g2
            dog = dog / (torch.sqrt((dog * dog).sum()) + 1e-12)
            self.gauss_k.append(nn.Parameter(g1[None, None, :, :], requires_grad=False))
            self.dog_k.append(nn.Parameter(dog[None, None, :, :], requires_grad=False))

            # m = 1, 2, 3 complex circular harmonics
            re_m, im_m = [], []
            for m in (1, 2, 3):
                rad = ((r / s) ** m) * torch.exp(-r2 / (2.0 * s * s))
                kr = rad * torch.cos(m * phi)
                ki = rad * torch.sin(m * phi)
                nrm = torch.sqrt((kr * kr + ki * ki).sum() + 1e-12)
                re_m.append(kr / nrm)
                im_m.append(ki / nrm)
            self.harm_re.append(nn.Parameter(torch.stack(re_m)[:, None, :, :], requires_grad=False))
            self.harm_im.append(nn.Parameter(torch.stack(im_m)[:, None, :, :], requires_grad=False))

        # Smooth isotropic pooling kernel (sigma=3.8, 15x15) for dense 8x8 cell readout
        py, px = torch.meshgrid(
            torch.arange(-7, 8, dtype=torch.float32),
            torch.arange(-7, 8, dtype=torch.float32),
            indexing="ij",
        )
        pool = torch.exp(-(px * px + py * py) / (2.0 * 3.8 * 3.8))
        pool = pool / pool.sum()
        self.register_buffer("pool15", pool[None, None, :, :])

    def _pool_sample(self, feat_map, grid):
        B, C, H, W = feat_map.shape
        # Exact isotropic Gaussian spatial pooling before bilinear sampling at centered 8x8 grid
        fp = F.pad(feat_map, (7, 7, 7, 7), mode="reflect")
        sm = F.conv2d(fp, self.pool15.expand(C, 1, 15, 15), groups=C)
        s = F.grid_sample(sm, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return s.squeeze(-1).permute(0, 2, 1)  # (B, K, C)

    @torch.no_grad()
    def extract(self, X_rgb, grid_n=8, batch=64):
        N, H, W, _ = X_rgb.shape
        K = grid_n * grid_n
        # Perfectly centered 8x8 grid: 11.5 + 115.5 = 127.0 = H - 1 (exact Rot90 symmetry!)
        coords_1d = np.linspace(11.5, H - 1.0 - 11.5, grid_n, dtype=np.float32)
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        coords = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)  # (K, 2) [x, y]
        cx_t = torch.from_numpy(coords[:, 0]).to(DEVICE)
        cy_t = torch.from_numpy(coords[:, 1]).to(DEVICE)
        rad_norm = np.sqrt(((coords[:, 0] - (H - 1.0) / 2.0) ** 2 + (coords[:, 1] - (W - 1.0) / 2.0) ** 2)) / (H / 2.0)
        rad_t = torch.from_numpy(rad_norm.astype(np.float32)).to(DEVICE)

        diff = coords[None, :, :] - coords[:, None, :]  # (K, K, 2): vec i -> j
        dist_mat = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12).astype(np.float32)
        r0 = float(coords_1d[1] - coords_1d[0])  # ~14.857px
        log_r = np.log2(np.maximum(dist_mat, 1.0) / r0).astype(np.float32)
        reach = np.exp(-np.maximum(0.0, dist_mat - 4.5 * r0) ** 2 / (2.0 * r0 * r0))
        reach[dist_mat > 6.0 * r0] = 0.0
        np.fill_diagonal(reach, 0.0)

        # Unit displacement phasor e_{ij} = (dx + i dy) / r and e_{ij}^2 for exact O(2) edge invariants!
        ex = diff[..., 0] / dist_mat
        ey = diff[..., 1] / dist_mat
        e2x = ex * ex - ey * ey
        e2y = 2.0 * ex * ey

        ctr_grid = torch.stack([
            (cx_t / ((W - 1.0) * 0.5)) - 1.0,
            (cy_t / ((H - 1.0) * 0.5)) - 1.0,
        ], dim=-1).reshape(1, K, 1, 2)

        all_descs, all_u1, all_v2 = [], [], []
        eps = 1e-6

        for start in range(0, N, batch):
            xb = torch.from_numpy(X_rgb[start:start+batch]).to(DEVICE)
            B_cur = xb.shape[0]
            R, G, B_c = xb[..., 0], xb[..., 1], xb[..., 2]
            Lum = (0.299 * R + 0.587 * G + 0.114 * B_c)[:, None, :, :]
            RG = ((R - G) / math.sqrt(2.0))[:, None, :, :]
            BY = ((R + G - 2.0 * B_c) / math.sqrt(6.0))[:, None, :, :]
            opp = torch.cat([Lum, RG, BY], dim=1)  # (B, 3, H, W)
            cg = ctr_grid.expand(B_cur, -1, -1, -1)

            # Compute complex harmonics c_{j, m} across 3 dyadic scales
            mags_list, ratios_list, bisp_list = [], [], []
            unit_re_scales, unit_im_scales = [], []
            color_scales = []
            color_grad_feats = []

            for j in range(len(self.sigmas)):
                pad = self.ksizes[j] // 2
                # m = 0 opponent color low-pass (3 channels) & luminance DoG (1 channel)
                opp_p = F.pad(opp, (pad, pad, pad, pad), mode="reflect")
                opp_lp = F.conv2d(opp_p, self.gauss_k[j].expand(3, 1, self.ksizes[j], self.ksizes[j]), groups=3)
                color_scales.append(self._pool_sample(opp_lp, cg))  # (B, K, 3)

                lum_p = F.pad(Lum, (pad, pad, pad, pad), mode="reflect")
                c0 = F.conv2d(lum_p, self.dog_k[j])  # (B, 1, H, W)
                cre = F.conv2d(lum_p, self.harm_re[j])  # (B, 3, H, W) for m=1,2,3
                cim = F.conv2d(lum_p, self.harm_im[j])  # (B, 3, H, W)

                # Local magnitudes |c_{j, m}| for m=0,1,2,3 pooled isotropically over cell
                m0 = c0.abs()
                m123 = torch.sqrt(cre * cre + cim * cim + 1e-10)
                m_all = torch.cat([m0, m123], dim=1)  # (B, 4, H, W)
                m_cell = self._pool_sample(m_all, cg)  # (B, K, 4)
                mags_list.append(torch.log(m_cell + 1e-3))
                ratios_list.append(m_cell / (m_cell.sum(dim=-1, keepdim=True) + 1e-5))

                # Complex coherent cell phasors (exact SO(2) equivariant!)
                cre_cell = self._pool_sample(cre, cg)  # (B, K, 3) -> m=1,2,3
                cim_cell = self._pool_sample(cim, cg)  # (B, K, 3)
                cmag = torch.sqrt(cre_cell * cre_cell + cim_cell * cim_cell + 1e-10)
                ur = cre_cell / (cmag + 1e-5)  # unit phasors (B, K, 3)
                ui = cim_cell / (cmag + 1e-5)
                unit_re_scales.append(ur)
                unit_im_scales.append(ui)

                # Within-scale EXACT O(2)-invariant bispectrum couplings!
                # Complex multiply helper: (a+ib)*(c+id) = (ac-bd) + i(ad+bc)
                u1r, u1i = ur[..., 0], ui[..., 0]
                u2r, u2i = ur[..., 1], ui[..., 1]
                u3r, u3i = ur[..., 2], ui[..., 2]

                # 1) u1^2 * conj(u2)  [step-edge vs symmetric ridge]
                s12r = u1r * u1r - u1i * u1i
                s12i = 2.0 * u1r * u1i
                b1_re = s12r * u2r + s12i * u2i
                b1_im = (s12i * u2r - s12r * u2i).abs()

                # 2) u1^3 * conj(u3)  [3-way corner / ear-tip sharpness]
                s13r = s12r * u1r - s12i * u1i
                s13i = s12r * u1i + s12i * u1r
                b2_re = s13r * u3r + s13i * u3i
                b2_im = (s13i * u3r - s13r * u3i).abs()

                # 3) u1 * u2 * conj(u3)  [asymmetric T/Y junction]
                p12r = u1r * u2r - u1i * u2i
                p12i = u1r * u2i + u1i * u2r
                b3_re = p12r * u3r + p12i * u3i
                b3_im = (p12i * u3r - p12r * u3i).abs()

                bisp_list.append(torch.stack([b1_re, b1_im, b2_re, b2_im, b3_re, b3_im], dim=-1))

                # Mid-scale chromatic dipole magnitude |c_{1,1}^{RG, BY}| (color boundaries!)
                if j == 1:
                    rg_p = F.pad(RG, (pad, pad, pad, pad), mode="reflect")
                    by_p = F.pad(BY, (pad, pad, pad, pad), mode="reflect")
                    k1r = self.harm_re[j][0:1]
                    k1i = self.harm_im[j][0:1]
                    rg_m = torch.sqrt(F.conv2d(rg_p, k1r) ** 2 + F.conv2d(rg_p, k1i) ** 2 + 1e-10)
                    by_m = torch.sqrt(F.conv2d(by_p, k1r) ** 2 + F.conv2d(by_p, k1i) ** 2 + 1e-10)
                    color_grad_feats.append(torch.log(self._pool_sample(torch.cat([rg_m, by_m], dim=1), cg) + 1e-3))

            # Cross-scale EXACT O(2)-invariant phase couplings: u_{j,m} * conj(u_{j+1,m})
            xsc_list = []
            for j in (0, 1):
                xr = unit_re_scales[j] * unit_re_scales[j + 1] + unit_im_scales[j] * unit_im_scales[j + 1]
                xi = (unit_im_scales[j] * unit_re_scales[j + 1] - unit_re_scales[j] * unit_im_scales[j + 1]).abs()
                xsc_list.append(torch.cat([xr, xi], dim=-1))  # (B, K, 6)

            # Local luminance std (exact isotropic via pool15)
            l_mean = self._pool_sample(Lum, cg)[..., 0]
            l_sq = self._pool_sample(Lum * Lum, cg)[..., 0]
            l_std = torch.sqrt((l_sq - l_mean * l_mean).clamp(min=0.0) + 1e-8).unsqueeze(-1)
            rad_b = rad_t[None, :, None].expand(B_cur, -1, 1)

            c0_s, c1_s, c2_s = color_scales[0], color_scales[1], color_scales[2]
            desc_b = torch.cat(
                mags_list + ratios_list + bisp_list + xsc_list + [
                    c0_s, c0_s - c1_s, c1_s - c2_s,
                    color_grad_feats[0], l_std, rad_b,
                ],
                dim=-1,
            )  # 12 + 12 + 18 + 12 + 9 + 2 + 1 + 1 = 67D!

            # Coherent multi-scale m=1 (dipole) & m=2 (ridge/bar) unit phasors for smooth SIM(2) edges!
            u1_r = unit_re_scales[1][..., 0] + unit_re_scales[2][..., 0]
            u1_i = unit_im_scales[1][..., 0] + unit_im_scales[2][..., 0]
            u1_n = torch.sqrt(u1_r * u1_r + u1_i * u1_i + 1e-8)
            v2_r = unit_re_scales[1][..., 1] + unit_re_scales[2][..., 1]
            v2_i = unit_im_scales[1][..., 1] + unit_im_scales[2][..., 1]
            v2_n = torch.sqrt(v2_r * v2_r + v2_i * v2_i + 1e-8)

            all_descs.append(desc_b.cpu().numpy())
            all_u1.append(torch.stack([u1_r / u1_n, u1_i / u1_n], dim=-1).cpu().numpy())
            all_v2.append(torch.stack([v2_r / v2_n, v2_i / v2_n], dim=-1).cpu().numpy())

        descs = np.concatenate(all_descs, axis=0).astype(np.float32)  # (N, K, 67)
        u1 = np.concatenate(all_u1, axis=0).astype(np.float32)        # (N, K, 2)
        v2 = np.concatenate(all_v2, axis=0).astype(np.float32)        # (N, K, 2)

        # Compute EXACT O(2)-invariant smooth pairwise edge couplings (N, K, K, 3):
        # ch0: bar alignment    Re(v2_i * conj(v2_j)) = cos(2(th_i - th_j)) in [-1, 1]
        # ch1: contour collinear Re(v2_i * conj(e_ij^2)) = cos(2(th_i - phi_ij)) in [-1, 1]
        # ch2: dipole enclosure Re(u1_i * conj(u1_j)) = cos(psi_i - psi_j) in [-1, 1]
        bar_align = u1[:, :, 0:1] * 0.0 + (v2[:, :, None, 0] * v2[:, None, :, 0] + v2[:, :, None, 1] * v2[:, None, :, 1])
        collin = v2[:, :, None, 0] * e2x[None, :, :] + v2[:, :, None, 1] * e2y[None, :, :]
        dip_enc = u1[:, :, None, 0] * u1[:, None, :, 0] + u1[:, :, None, 1] * u1[:, None, :, 1]
        edge_phase = np.stack([bar_align, collin, dip_enc], axis=-1).astype(np.float32)

        return descs, edge_phase, coords, dist_mat, log_r, reach.astype(np.float32), r0


class PureSteerableAutoseed(nn.Module):
    """Stripped-down, 100% Pure Autoseed (ZERO neural layers, ZERO craters, ZERO Round-2 hacks):
      - Optional k=1 Monomer Soft-PWM (mean + max + 1st-order score)
      - Discovered k=2 Dyadic Dimer Soft Graph-PWM (pure radial OR 3-channel phase-coherent SIM(2))
      - Discovered k=3 Dyadic Trimer Soft Graph-PWM (exact soft matrix-trace contraction)
      - Direct convex/linear readout (`nn.Linear`, zero hidden layers!).
    """
    def __init__(self, init_mus, init_log_sigs, keys_k2, keys_k3,
                 include_k1=False, sim2_phase_k2=True):
        super().__init__()
        V, D = init_mus.shape
        self.V, self.D = V, D
        self.include_k1 = include_k1
        self.sim2_phase_k2 = sim2_phase_k2

        self.register_buffer("init_mus_buf", torch.from_numpy(init_mus.astype(np.float32)))
        self.mus = nn.Parameter(torch.from_numpy(init_mus.astype(np.float32)))
        self.log_sigs = nn.Parameter(torch.from_numpy(init_log_sigs.astype(np.float32)))
        self.shell_mus = nn.Parameter(torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32))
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

        k1_dim = (V * 2 + V * D) if include_k1 else 0
        # For each discovered k=2 dyadic motif:
        #   radial only -> 1 score/motif
        #   SIM(2) phase-resolved -> 4 exact linear projections (radial, bar-align, collinear, dipole-enclosure)!
        k2_dim = self.n_k2 * (4 if sim2_phase_k2 else 1)
        k3_dim = self.n_k3
        total_dim = k1_dim + k2_dim + k3_dim
        self.head = nn.Linear(total_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, X_desc, edge_phase, log_r_t, reach_t):
        B, K, D = X_desc.shape
        sigs = torch.exp(self.log_sigs.clamp(-1.2, 1.2))
        diff = X_desc.unsqueeze(2) - self.mus.unsqueeze(0).unsqueeze(0)
        norm_diff = diff / sigs.unsqueeze(0).unsqueeze(0)
        log_k = -0.5 * (norm_diff * norm_diff).sum(dim=-1)
        gamma = torch.softmax(log_k / math.sqrt(D), dim=-1)
        peak_act = torch.exp((log_k / D).clamp(-10.0, 0.0))

        # Purely-geometric 3-shell radial tensor W_e: (K, K, 3)
        sdiff = log_r_t.unsqueeze(-1) - self.shell_mus[None, None, :]
        s_inv = torch.exp(-2.0 * self.shell_log_sigs.clamp(-1.5, 1.0))[None, None, :]
        W_e = torch.exp(-0.5 * sdiff * sdiff * s_inv) * reach_t.unsqueeze(-1)
        eye_off = (1.0 - torch.eye(K, device=X_desc.device)).unsqueeze(-1)
        W_all = torch.cat([eye_off, W_e], dim=-1)
        W_all_T = W_all.transpose(0, 1)

        parts = []
        if self.include_k1:
            k1_mean = peak_act.mean(dim=1)
            k1_max = peak_act.max(dim=1).values
            res1 = (gamma.unsqueeze(-1) * diff).mean(dim=1).reshape(B, -1)
            f_k1 = torch.cat([k1_mean, k1_max, res1], dim=1)
            f_k1 = torch.sign(f_k1) * torch.sqrt(f_k1.abs() + 1e-6)
            parts.append(F.normalize(f_k1, dim=1))

        if self.n_k2 > 0:
            A_k2 = W_all[:, :, self.k2_e01] * W_all_T[:, :, self.k2_e10]  # (K, K, M2)
            g0 = gamma[:, :, self.k2_c0]                                  # (B, K, M2)
            g1 = gamma[:, :, self.k2_c1]                                  # (B, K, M2)
            # Base radial soft Graph-PWM score
            sc_rad = torch.einsum("bim,ijm,bjm->bm", g0, A_k2, g1) / float(K)
            f_rad = torch.sqrt(sc_rad.clamp(min=0.0) + 1e-6)
            if not self.sim2_phase_k2:
                parts.append(F.normalize(f_rad, dim=1))
            else:
                # Exact smooth steerable SIM(2) phase-modulated Graph-PWM over the SAME discovered pairs!
                # Each term is signed in [-1, 1] -> sign*sqrt(|x|) normalization!
                sc_p0 = torch.einsum("bim,ijm,bij,bjm->bm", g0, A_k2, edge_phase[..., 0], g1) / float(K)
                sc_p1 = torch.einsum("bim,ijm,bij,bjm->bm", g0, A_k2, edge_phase[..., 1], g1) / float(K)
                sc_p2 = torch.einsum("bim,ijm,bij,bjm->bm", g0, A_k2, edge_phase[..., 2], g1) / float(K)
                f_ph = torch.cat([sc_p0, sc_p1, sc_p2], dim=1)
                f_ph = torch.sign(f_ph) * torch.sqrt(f_ph.abs() + 1e-6)
                parts.append(F.normalize(torch.cat([f_rad, f_ph], dim=1), dim=1))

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

        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def predict_v5(model, X_d, E_ph, log_r_t, reach_t, batch=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_d), batch):
            xd = torch.from_numpy(X_d[i:i+batch]).to(DEVICE)
            ep = torch.from_numpy(E_ph[i:i+batch]).to(DEVICE)
            outs.append(model(xd, ep, log_r_t, reach_t).cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_v5(tag, init_mus, init_log_sigs, keys_k2, keys_k3,
           D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
           log_r_t, reach_t, include_k1=False, sim2_phase_k2=True,
           refine_pwm=False, epochs=45, wd_head=2.5e-2, anchor_lam=2.0e-2, seed=SEED):
    set_seed(seed)
    model = PureSteerableAutoseed(
        init_mus, init_log_sigs, keys_k2, keys_k3,
        include_k1=include_k1, sim2_phase_k2=sim2_phase_k2,
    ).to(DEVICE)

    if not refine_pwm:
        for p in (model.mus, model.log_sigs, model.shell_mus, model.shell_log_sigs):
            p.requires_grad = False
        params = [{"params": list(model.head.parameters()), "lr": 3.0e-2, "weight_decay": wd_head}]
    else:
        params = [
            {"params": list(model.head.parameters()), "lr": 2.2e-2, "weight_decay": wd_head},
            {"params": [model.mus, model.log_sigs, model.shell_mus, model.shell_log_sigs],
             "lr": 1.2e-2, "weight_decay": 1e-4},
        ]

    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(D_tr), torch.from_numpy(E_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=128, shuffle=True,
    )
    best_nll, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        for xb, eb, yb in dl:
            xb, eb, yb = xb.to(DEVICE), eb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb, eb, log_r_t, reach_t), yb)
            if refine_pwm and anchor_lam > 0.0:
                loss = loss + anchor_lam * ((model.mus - model.init_mus_buf) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
        z_va = predict_v5(model, D_va, E_va, log_r_t, reach_t)
        nl = float(log_loss(y_va, np.clip(sigmoid(z_va), 1e-6, 1 - 1e-6)))
        if nl < best_nll:
            best_nll = nl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    z_va = predict_v5(model, D_va, E_va, log_r_t, reach_t)
    z_te = predict_v5(model, D_te, E_te, log_r_t, reach_t)
    z_rot = predict_v5(model, D_rot, E_rot, log_r_t, reach_t)
    metrics = {
        "n_readout_params": int(model.head.weight.numel() + 1),
        "val": eval_probs(y_va, sigmoid(z_va)),
        "test_clean": eval_probs(y_te, sigmoid(z_te), br_te),
        "test_rot90": eval_probs(y_te, sigmoid(z_rot)),
        "rot90_logit_r": round(float(np.corrcoef(z_te, z_rot)[0, 1]), 4),
    }
    print(f"  {tag:46s} (p={metrics['n_readout_params']:4d}) | Val={metrics['val']['auc']:.4f} | "
          f"Test={metrics['test_clean']['auc']:.4f} (Sph={metrics['test_clean']['sphynx_recall']:.3f}, cat85={metrics['test_clean']['cat85']:.3f}) | "
          f"Rot90={metrics['test_rot90']['auc']:.4f} (r={metrics['rot90_logit_r']:.3f})")
    return metrics


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | UR-AUTOSEED v5 (STRIPPED-DOWN PURE AUTOSEED + Unified Steerable Circular Harmonics)")

    (X_tr, y_tr, br_tr), (X_va, y_va, br_va), (X_te, y_te, br_te), X_rot = load_exact_same_split(128)
    t1 = time.time()
    fe = SteerableCircularHarmonicFrontend(sigmas=(1.6, 3.4, 6.8)).to(DEVICE)
    raw_tr, E_tr, coords, dist_mat, log_r, reach, r0 = fe.extract(X_tr, grid_n=8)
    raw_va, E_va, _, _, _, _, _ = fe.extract(X_va, grid_n=8)
    raw_te, E_te, _, _, _, _, _ = fe.extract(X_te, grid_n=8)
    raw_rot, E_rot, _, _, _, _, _ = fe.extract(X_rot, grid_n=8)

    # Strictly Train-fitted StandardScaler + Variance-Preserving PCA (67D -> 36D, whiten=False!)
    D_raw = raw_tr.shape[-1]
    sc = StandardScaler().fit(raw_tr.reshape(-1, D_raw))
    pca = PCA(n_components=36, whiten=False, random_state=SEED).fit(sc.transform(raw_tr.reshape(-1, D_raw)))
    g_std = float(np.std(pca.transform(sc.transform(raw_tr.reshape(-1, D_raw))))) + 1e-6

    def _xform(arr):
        n_im, K_n, _ = arr.shape
        return (pca.transform(sc.transform(arr.reshape(-1, D_raw))) / g_std).reshape(n_im, K_n, 36).astype(np.float32)

    D_tr, D_va, D_te, D_rot = _xform(raw_tr), _xform(raw_va), _xform(raw_te), _xform(raw_rot)
    rot90_cos = measure_rot90_invariance(D_te, D_rot, grid_n=8)
    log_r_t = torch.from_numpy(log_r).to(DEVICE)
    reach_t = torch.from_numpy(reach).to(DEVICE)

    V = 16
    rng = np.random.default_rng(SEED)
    flat_tr = D_tr.reshape(-1, 36)
    sub = flat_tr[rng.choice(len(flat_tr), size=50000, replace=False)]
    gmm = GaussianMixture(n_components=V, covariance_type="diag", max_iter=80, reg_covar=1e-2, random_state=SEED).fit(sub)
    init_mus = gmm.means_.astype(np.float32)
    init_log_sigs = (0.5 * np.log(gmm.covariances_ + 1e-4)).astype(np.float32)
    print(f"1. Unified Steerable Circular Harmonics (67D -> PCA36 var={pca.explained_variance_ratio_.sum():.3f}, "
          f"Rot90 node cos={rot90_cos:.4f}) + GMM(V={V}) done in {time.time()-t1:.1f}s")

    # 2. Purely-Geometric Dyadic Discovery via `autoseed_graph.screen_dyadic_motifs`
    t2 = time.time()
    disc_idx = rng.choice(len(D_tr), size=180, replace=False)
    disc_labels = [gmm.predict(D_tr[i]) for i in disc_idx]
    d2 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=2, n_null=39, min_count=4, seed=SEED)
    d3 = discover_pure_geom_dyadic(coords, disc_labels, r0=r0, k=3, n_null=39, min_count=4, seed=SEED)
    print(f"2. Pure `autoseed_graph.screen_dyadic_motifs` ({time.time()-t2:.1f}s):")
    print(f"   k=2: obs={d2['observed_keys']:5d} | raw_sig={d2['n_raw_sig']:2d} "
          f"(homotypic={d2['n_homotypic_1hop_in_raw_sig']:2d}, het/gap_sig={d2['n_het_sig']:2d}) -> sel={len(d2['selected'])}")
    print(f"   k=3: obs={d3['observed_keys']:5d} | raw_sig={d3['n_raw_sig']:2d} "
          f"(homotypic={d3['n_homotypic_1hop_in_raw_sig']:2d}, het/gap_sig={d3['n_het_sig']:2d}) -> sel={len(d3['selected'])}")

    as_k2, as_k3 = d2["selected"], d3["selected"]
    rng_ctrl = np.random.default_rng(SEED + 999)
    rand_k2 = [d2["all_obs_keys"][i] for i in rng_ctrl.choice(len(d2["all_obs_keys"]), size=len(as_k2), replace=False)]
    rand_k3 = [d3["all_obs_keys"][i] for i in rng_ctrl.choice(len(d3["all_obs_keys"]), size=len(as_k3), replace=False)]

    # 3. Brutally Honest Ablation Ladder (Zero Rube Goldberg Gadgets!)
    print("\n3. STRIPPED-DOWN PURE AUTOSEED ABLATION LADDER (No NN, No Craters, No Round-2 Rewiring)...")
    results = {}

    results["V5_A0_Monomers_k1_Only_Frozen"] = fit_v5(
        "V5_A0_Monomers_k1_Only_Frozen", init_mus, init_log_sigs, [], [],
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=True, sim2_phase_k2=False, refine_pwm=False,
    )
    results["V5_A0b_Monomers_k1_Only_Refined"] = fit_v5(
        "V5_A0b_Monomers_k1_Only_Refined", init_mus, init_log_sigs, [], [],
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=True, sim2_phase_k2=False, refine_pwm=True,
    )

    # Pure k=2+k=3 Autoseed ONLY (NO k=1!) — Radial vs SIM(2) Phase, Frozen vs PWM-Refined, vs Matched Random!
    results["V5_A1_PureFrozen_Autoseed_k2k3_Radial"] = fit_v5(
        "V5_A1_PureFrozen_Autoseed_k2k3_Radial", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=False, refine_pwm=False,
    )
    results["V5_R1_PureFrozen_Random_k2k3_Radial"] = fit_v5(
        "V5_R1_PureFrozen_Random_k2k3_Radial", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=False, refine_pwm=False,
    )

    results["V5_A2_PureFrozen_Autoseed_k2k3_SIM2"] = fit_v5(
        "V5_A2_PureFrozen_Autoseed_k2k3_SIM2", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=True, refine_pwm=False,
    )
    results["V5_R2_PureFrozen_Random_k2k3_SIM2"] = fit_v5(
        "V5_R2_PureFrozen_Random_k2k3_SIM2", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=True, refine_pwm=False,
    )

    results["V5_A3_RefinedPWM_Autoseed_k2k3_SIM2"] = fit_v5(
        "V5_A3_RefinedPWM_Autoseed_k2k3_SIM2", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=True, refine_pwm=True,
    )
    results["V5_R3_RefinedPWM_Random_k2k3_SIM2"] = fit_v5(
        "V5_R3_RefinedPWM_Random_k2k3_SIM2", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=False, sim2_phase_k2=True, refine_pwm=True,
    )

    # Complete Clean Autoseed (k=1 + k=2 + k=3 ONLY, no extra gadgets!) vs Matched Random!
    results["V5_A4_CleanFull_Autoseed_k1k2k3_Frozen"] = fit_v5(
        "V5_A4_CleanFull_Autoseed_k1k2k3_Frozen", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=True, sim2_phase_k2=True, refine_pwm=False,
    )
    results["V5_A4b_CleanFull_Autoseed_k1k2k3_Refined"] = fit_v5(
        "V5_A4b_CleanFull_Autoseed_k1k2k3_Refined", init_mus, init_log_sigs, as_k2, as_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=True, sim2_phase_k2=True, refine_pwm=True,
    )
    results["V5_R4b_CleanFull_Random_k1k2k3_Refined"] = fit_v5(
        "V5_R4b_CleanFull_Random_k1k2k3_Refined", init_mus, init_log_sigs, rand_k2, rand_k3,
        D_tr, E_tr, y_tr, D_va, E_va, y_va, D_te, E_te, y_te, br_te, D_rot, E_rot,
        log_r_t, reach_t, include_k1=True, sim2_phase_k2=True, refine_pwm=True,
    )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "frontend": {
            "family": "2D Complex Circular Harmonics m in {0,1,2,3} x 3 dyadic scales + OpponentColor",
            "raw_dim": D_raw,
            "pca_dim": 36,
            "pca_explained_var": round(float(pca.explained_variance_ratio_.sum()), 4),
            "rot90_node_cosine_invariance": round(rot90_cos, 4),
            "V_prototypes": V,
        },
        "pure_geom_dyadic_discovery": {
            "k=2": {k: v for k, v in d2.items() if isinstance(v, int)},
            "k=3": {k: v for k, v in d3.items() if isinstance(v, int)},
        },
        "models": results,
    }
    out_path = os.path.join(OUT_DIR, "ur_autoseed_v5_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete v5 results to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
