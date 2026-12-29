#!/usr/bin/env python3
"""Canonical Multi-Level Hierarchical Layer-Cake Autoseed Abstractor on Real Yeast Promoter DNA.

Empirically verifies `autoseed_graph/THEORY.md` Section 6 and `WormholeTheory.lean` Part 6
on intact 80-bp yeast promoters (`deboer_glu.txt.gz`, strictly `len(seq) == 110 -> seq[17:97]`,
ZERO padding artifacts, strict canonical reverse-complement SHA256 60:20:20 zero-leakage split).

Compares head-to-head:
  1. `Fluid_Contig6mer_Ridge`: standard 2,080 canonical 6-mer Ridge baseline.
  2. `MARGINAL_Control`: exact same multi-level abstractions discovered marginally on raw y
     WITHOUT subtracting prior models.
  3. `SUBTRACT_Hierarchical_Abstractor`:
     - Level 1 (M1): Conformal CMI Huddinge-local-max 6-mer shards -> 10-bp continuous PWMs
       -> Val-gated joint Boltzmann refinement. Subtract M1 -> r^(1).
     - Level 2 (M2, on r^(1)): Continuous Bipartite Gapped PWMs (dyadic 3+3 shards G1..G4 ->
       coupled 5-bp half-site PWMs catching Type-II obligate dimers) + 4-orientation x 4-dyadic-shell
       Level-1 PWM-PWM complexes (catching Type-I epistasis). Joint Back-Solve (M1, M2) ->
       recompute consistent G2 maps -> subtract M_{1..2} -> r^(2).
     - Level 2.5 (Re-Extract on r^(2)): Re-screen shards on variance-reduced r^(2) to pull
       newly unmasked PWMs -> Joint Back-Solve (strictly RC- & translation-invariant Crystal!).
     - Level 3 (M3, on r^(2.5)): Whole-promoter spatial zones + TSS strand polarity + 10-dim
       dinucleotide shape, tested BOTH under per-feature FWER and 1-bit Val-MDL Block Gate.
     - 1-Bit Crystal + Fluid Val-MDL Gate (`dB > 0` after 5-bit header).
  4. `Permuted_Label_Null`: exact same `SUBTRACT` pipeline on permuted Train labels
     (must auto-stop at L=0 with 0 PWMs selected).
"""
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

DATA_PATH = Path("/tmp/yeast_real_data/deboer_glu.txt.gz")
OUT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
ACGT = "ACGT"
ACGT_SET = set(ACGT)
RC_TRANS = str.maketrans("ACGT", "TGCA")
BASE_MAP = np.full(128, -1, dtype=np.int8)
for ch, idx in zip(ACGT, range(4)):
    BASE_MAP[ord(ch)] = idx

DYADIC_GAP_SHELLS = (
    ("G1_1", (1,)),
    ("G2_2_3", (2, 3)),
    ("G3_4_7", (4, 5, 6, 7)),
    ("G4_8_15", (8, 9, 10, 11, 12, 13, 14, 15)),
)


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def rc_str(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def canon_str(s: str) -> str:
    r = rc_str(s)
    return s if s <= r else r


def load_intact_real_yeast():
    """Strictly intact 110-bp constructs (17bp left + exact 80bp core + 13bp right):
    ZERO padding artifacts, verified zero canonical-RC overlap across Train/Val/Test."""
    tr_s, tr_y, va_s, va_y, te_s, te_y = [], [], [], [], [], []
    seen = set()
    with gzip.open(DATA_PATH, "rt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            seq, val = parts[0].upper(), float(parts[1])
            if len(seq) != 110:
                continue
            var80 = seq[17:97]
            if len(var80) != 80 or not set(var80).issubset(ACGT_SET):
                continue
            c = canon_str(var80)
            if c in seen:
                continue
            seen.add(c)
            b = int(hashlib.sha256(c.encode("ascii")).hexdigest(), 16) % 10
            if b < 6:
                tr_s.append(var80); tr_y.append(val)
            elif b < 8:
                va_s.append(var80); va_y.append(val)
            else:
                te_s.append(var80); te_y.append(val)

    assert set(map(canon_str, tr_s)).isdisjoint(set(map(canon_str, va_s)))
    assert set(map(canon_str, tr_s)).isdisjoint(set(map(canon_str, te_s)))
    assert set(map(canon_str, va_s)).isdisjoint(set(map(canon_str, te_s)))
    return (
        tr_s, np.array(tr_y, dtype=np.float64),
        va_s, np.array(va_y, dtype=np.float64),
        te_s, np.array(te_y, dtype=np.float64),
    )


def seqs_to_ints_and_oh(seqs):
    N, L = len(seqs), len(seqs[0])
    ints = np.zeros((N, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        ints[i] = BASE_MAP[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
    oh = np.zeros((N, 4, L), dtype=np.float32)
    oh[np.arange(N)[:, None], ints, np.arange(L)[None, :]] = 1.0
    return ints, oh


def build_canon_6mer_table():
    canon_map = np.zeros(4096, dtype=np.int32)
    canon_seqs = []
    id_of = {}
    for x in range(4096):
        s = "".join(ACGT[(x >> (2 * (5 - j))) & 3] for j in range(6))
        c = canon_str(s)
        if c not in id_of:
            id_of[c] = len(canon_seqs)
            canon_seqs.append(c)
        canon_map[x] = id_of[c]
    nbrs = [set() for _ in range(len(canon_seqs))]
    for i, s in enumerate(canon_seqs):
        for pos in range(6):
            for ch in ACGT:
                if ch != s[pos]:
                    nbrs[i].add(id_of[canon_str(s[:pos] + ch + s[pos + 1:])])
        for ch in ACGT:
            nbrs[i].add(id_of[canon_str(s[1:] + ch)])
            nbrs[i].add(id_of[canon_str(ch + s[:-1])])
        nbrs[i].discard(i)
    return canon_map, canon_seqs, nbrs


def build_canonical_pair_table():
    rc3 = np.zeros(64, dtype=np.int32)
    for x in range(64):
        b0, b1, b2 = (x >> 4) & 3, (x >> 2) & 3, x & 3
        rc3[x] = ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
    canon_map = np.zeros(4096, dtype=np.int32)
    pair_names = []
    id_of = {}
    def dec3(v):
        return ACGT[(v >> 4) & 3] + ACGT[(v >> 2) & 3] + ACGT[v & 3]
    for a in range(64):
        for b in range(64):
            code = (a << 6) | b
            key = min(code, (int(rc3[b]) << 6) | int(rc3[a]))
            if key not in id_of:
                id_of[key] = len(pair_names)
                pair_names.append(f"{dec3(key >> 6)}..{dec3(key & 63)}")
            canon_map[code] = id_of[key]
    return canon_map, pair_names


def encode_6mer_counts(ints, canon_map):
    N, L = ints.shape
    M = int(canon_map.max()) + 1
    codes = np.zeros((N, L - 5), dtype=np.int32)
    for j in range(6):
        codes = (codes << 2) | ints[:, j:L - 5 + j].astype(np.int32)
    cids = canon_map[codes]
    X = np.zeros((N, M), dtype=np.float32)
    np.add.at(X, (np.repeat(np.arange(N), L - 5), cids.ravel()), 1.0)
    return np.sqrt(X).astype(np.float64)


def extract_gapped_33_shards(ints, canon_map):
    N, L = ints.shape
    n_canon = int(canon_map.max()) + 1
    tri = (ints[:, :-2].astype(np.int32) << 4) | (ints[:, 1:-1].astype(np.int32) << 2) | ints[:, 2:].astype(np.int32)
    L3 = tri.shape[1]
    blocks = []
    for _, gaps in DYADIC_GAP_SHELLS:
        rows, cols = [], []
        for g in gaps:
            step = 3 + g
            if step >= L3:
                continue
            cids = canon_map[(tri[:, :-step] << 6) | tri[:, step:]]
            rows.append(np.repeat(np.arange(N, dtype=np.int32), cids.shape[1]))
            cols.append(cids.ravel())
        r_all = np.concatenate(rows)
        c_all = np.concatenate(cols)
        M = csr_matrix((np.ones(len(r_all), dtype=np.float32), (r_all, c_all)), shape=(N, n_canon))
        M.sum_duplicates()
        M.data = np.sqrt(M.data)
        blocks.append(M.toarray().astype(np.float64))
    return np.hstack(blocks)


def gaussian_cmi_model_score(resid, X_std, active_set, n_null=39, alpha=0.05, round_tax=0.0, seed=0):
    """Exact 1-step Gaussian Fisher CMI in bits + conformal permutation null (exact under H0)."""
    N, M = X_std.shape
    if M == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, 0.0, z
    r = resid - np.mean(resid)
    sig2 = float(np.mean(r * r)) + 1e-12
    g = r @ X_std
    denom = sig2 * float(N)
    cmi_bits = (g * g) / (2.0 * denom * math.log(2.0))

    rng = np.random.default_rng(seed)
    null_max = np.zeros(n_null, dtype=np.float64)
    for k in range(n_null):
        gn = rng.permutation(r) @ X_std
        cn = (gn * gn) / (2.0 * denom * math.log(2.0))
        if active_set:
            cn[list(active_set)] = 0.0
        null_max[k] = float(np.max(cn))
    ns = np.sort(null_max)
    q_idx = min(len(ns) - 1, max(0, int(math.ceil((len(ns) + 1) * (1.0 - alpha))) - 1))
    floor_bits = float(ns[q_idx])
    net = cmi_bits - (floor_bits + round_tax)
    if active_set:
        idx = list(active_set)
        net[idx] = -1e18
        cmi_bits[idx] = 0.0
    return cmi_bits, net, floor_bits, g


def grow_10bp_pwm_from_shard(shard_seq, sign_dir, tr_ints, resid):
    W = 10
    s_fwd = np.array([BASE_MAP[ord(c)] for c in shard_seq], dtype=np.int64)
    s_rev = np.array([BASE_MAP[ord(c)] for c in rc_str(shard_seq)], dtype=np.int64)
    w_seq = np.maximum(0.0, sign_dir * resid)
    if w_seq.sum() < 1e-6:
        w_seq = np.ones(len(tr_ints), dtype=np.float64)

    counts = np.full((4, W), 0.25, dtype=np.float64)
    for j in range(6):
        counts[s_fwd[j], 2 + j] += 3.0

    win = sliding_window_view(tr_ints, window_shape=W, axis=1)
    core = win[:, :, 2:8]
    mm_fwd = np.sum(core != s_fwd[None, None, :], axis=-1)
    mm_rev = np.sum(core != s_rev[None, None, :], axis=-1)
    hf = ((mm_fwd == 0).astype(np.float64) + 0.35 * (mm_fwd == 1).astype(np.float64)) * w_seq[:, None]
    hr = ((mm_rev == 0).astype(np.float64) + 0.35 * (mm_rev == 1).astype(np.float64)) * w_seq[:, None]

    nz_n, nz_p = np.where(hf > 0)
    if len(nz_n) > 0:
        sub = win[nz_n, nz_p]
        wh = hf[nz_n, nz_p]
        for j in range(W):
            np.add.at(counts[:, j], sub[:, j], wh)
    nz_n, nz_p = np.where(hr > 0)
    if len(nz_n) > 0:
        sub = 3 - win[nz_n, nz_p][:, ::-1]
        wh = hr[nz_n, nz_p]
        for j in range(W):
            np.add.at(counts[:, j], sub[:, j], wh)

    probs = counts / counts.sum(axis=0, keepdims=True)
    lo = np.log(probs / 0.25)
    lo -= lo.mean(axis=0, keepdims=True)
    return lo.astype(np.float32)


def grow_bipartite_pwm_from_gapped_shard(pair_name, shell_idx, sign_dir, tr_ints, resid):
    left3, right3 = pair_name.split("..")
    gaps = DYADIC_GAP_SHELLS[shell_idx][1]
    W = 5
    l_f = np.array([BASE_MAP[ord(c)] for c in left3], dtype=np.int64)
    r_f = np.array([BASE_MAP[ord(c)] for c in right3], dtype=np.int64)
    l_rc = np.array([BASE_MAP[ord(c)] for c in rc_str(right3)], dtype=np.int64)
    r_rc = np.array([BASE_MAP[ord(c)] for c in rc_str(left3)], dtype=np.int64)

    w_seq = np.maximum(0.0, sign_dir * resid)
    if w_seq.sum() < 1e-6:
        w_seq = np.ones(len(tr_ints), dtype=np.float64)

    cnt_L = np.full((4, W), 0.25, dtype=np.float64)
    cnt_R = np.full((4, W), 0.25, dtype=np.float64)
    for j in range(3):
        cnt_L[l_f[j], 1 + j] += 3.0
        cnt_R[r_f[j], 1 + j] += 3.0

    win = sliding_window_view(tr_ints, window_shape=W, axis=1)
    core = win[:, :, 1:4]
    m_lf = np.all(core == l_f[None, None, :], axis=-1)
    m_rf = np.all(core == r_f[None, None, :], axis=-1)
    m_lrc = np.all(core == l_rc[None, None, :], axis=-1)
    m_rrc = np.all(core == r_rc[None, None, :], axis=-1)
    L5 = win.shape[1]

    for g in gaps:
        step = 3 + g
        if step >= L5:
            continue
        hf = (m_lf[:, :-step] & m_rf[:, step:]).astype(np.float64) * w_seq[:, None]
        nz_n, nz_p = np.where(hf > 0)
        if len(nz_n) > 0:
            wh, wl, wr = hf[nz_n, nz_p], win[nz_n, nz_p], win[nz_n, nz_p + step]
            for j in range(W):
                np.add.at(cnt_L[:, j], wl[:, j], wh)
                np.add.at(cnt_R[:, j], wr[:, j], wh)
        hr = (m_lrc[:, :-step] & m_rrc[:, step:]).astype(np.float64) * w_seq[:, None]
        nz_n, nz_p = np.where(hr > 0)
        if len(nz_n) > 0:
            wh = hr[nz_n, nz_p]
            wl_rc = 3 - win[nz_n, nz_p + step][:, ::-1]
            wr_rc = 3 - win[nz_n, nz_p][:, ::-1]
            for j in range(W):
                np.add.at(cnt_L[:, j], wl_rc[:, j], wh)
                np.add.at(cnt_R[:, j], wr_rc[:, j], wh)

    def to_lo(cnt):
        p = cnt / cnt.sum(axis=0, keepdims=True)
        lo = np.log(p / 0.25)
        lo -= lo.mean(axis=0, keepdims=True)
        return lo.astype(np.float32)

    return to_lo(cnt_L), to_lo(cnt_R)


class Level1PWMBank(nn.Module):
    def __init__(self, init_pwms):
        super().__init__()
        arr = np.asarray(init_pwms, dtype=np.float32)
        self.register_buffer("init_buf", torch.from_numpy(arr.copy()))
        self.pwms = nn.Parameter(torch.from_numpy(arr.copy()))
        self.log_beta = nn.Parameter(torch.zeros(len(arr), dtype=torch.float32))
        self.thresh = nn.Parameter(torch.full((len(arr),), 2.5, dtype=torch.float32))
        self.w_lse = nn.Parameter(torch.zeros(len(arr), dtype=torch.float32))
        self.w_max = nn.Parameter(torch.zeros(len(arr), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def scan_strands(self, x_oh):
        P = self.pwms - self.pwms.mean(dim=1, keepdim=True)
        return F.conv1d(x_oh, P), F.conv1d(x_oh, torch.flip(P, dims=[1, 2]))

    def features(self, x_oh):
        sf, sr = self.scan_strands(x_oh)
        both = torch.cat([sf, sr], dim=2)
        beta = torch.exp(self.log_beta.clamp(-0.7, 1.2))[None, :, None]
        act = F.softplus(beta * (both - self.thresh[None, :, None]))
        return torch.log1p(act.sum(dim=2)), act.max(dim=2).values

    def forward(self, x_oh):
        fo, fm = self.features(x_oh)
        return (fo * self.w_lse[None, :] + fm * self.w_max[None, :]).sum(dim=1) + self.bias


class BipartiteGappedPWMBank(nn.Module):
    def __init__(self, init_L, init_R, shell_ids):
        super().__init__()
        aL = np.asarray(init_L, dtype=np.float32)
        aR = np.asarray(init_R, dtype=np.float32)
        self.K = len(aL)
        self.shell_ids = list(shell_ids)
        self.register_buffer("init_L", torch.from_numpy(aL.copy()))
        self.register_buffer("init_R", torch.from_numpy(aR.copy()))
        self.pwm_L = nn.Parameter(torch.from_numpy(aL.copy()))
        self.pwm_R = nn.Parameter(torch.from_numpy(aR.copy()))
        self.log_beta = nn.Parameter(torch.full((self.K,), math.log(0.9), dtype=torch.float32))
        self.thresh = nn.Parameter(torch.full((self.K,), 3.0, dtype=torch.float32))
        self.w_occ = nn.Parameter(torch.zeros(self.K, dtype=torch.float32))
        self.w_max = nn.Parameter(torch.zeros(self.K, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def features(self, x_oh):
        PL = self.pwm_L - self.pwm_L.mean(dim=1, keepdim=True)
        PR = self.pwm_R - self.pwm_R.mean(dim=1, keepdim=True)
        sL, sR = F.conv1d(x_oh, PL), F.conv1d(x_oh, PR)
        sL_rc, sR_rc = F.conv1d(x_oh, torch.flip(PL, dims=[1, 2])), F.conv1d(x_oh, torch.flip(PR, dims=[1, 2]))
        beta = torch.exp(self.log_beta.clamp(-0.7, 1.2))
        fo_l, fm_l = [], []
        for k in range(self.K):
            gaps = DYADIC_GAP_SHELLS[self.shell_ids[k]][1]
            occ_k, max_k = 0.0, None
            bk, tk = beta[k], self.thresh[k]
            for g in gaps:
                step = 3 + g
                ef = sL[:, k, :-step] + sR[:, k, step:]
                er = sR_rc[:, k, :-step] + sL_rc[:, k, step:]
                act = F.softplus(bk * (torch.cat([ef, er], dim=1) - tk))
                occ_k = occ_k + act.sum(dim=1)
                mk = act.max(dim=1).values
                max_k = mk if max_k is None else torch.maximum(max_k, mk)
            fo_l.append(torch.log1p(occ_k / float(len(gaps))))
            fm_l.append(max_k)
        return torch.stack(fo_l, dim=1), torch.stack(fm_l, dim=1)

    def forward(self, x_oh):
        fo, fm = self.features(x_oh)
        return (fo * self.w_occ[None, :] + fm * self.w_max[None, :]).sum(dim=1) + self.bias


@torch.no_grad()
def extract_l1_features_and_maps(mod, oh_arr, batch=512):
    mod.eval()
    fl, fwl, rvl = [], [], []
    for i in range(0, len(oh_arr), batch):
        xb = torch.from_numpy(oh_arr[i:i + batch]).to(DEVICE)
        sf, sr = mod.scan_strands(xb)
        fo, fm = mod.features(xb)
        fl.append(torch.cat([fo, fm], dim=1).cpu().numpy())
        beta = torch.exp(mod.log_beta.clamp(-0.7, 1.2))[None, :, None]
        th = mod.thresh[None, :, None]
        fwl.append(F.softplus(beta * (sf - th)).cpu().numpy())
        rvl.append(F.softplus(beta * (sr - th)).cpu().numpy())
    return (
        np.concatenate(fl, axis=0).astype(np.float64),
        np.concatenate(fwl, axis=0).astype(np.float32),
        np.concatenate(rvl, axis=0).astype(np.float32),
    )


@torch.no_grad()
def extract_bipartite_features(mod, oh_arr, batch=512):
    if mod is None or mod.K == 0:
        return np.zeros((len(oh_arr), 0), dtype=np.float64)
    mod.eval()
    out = []
    for i in range(0, len(oh_arr), batch):
        xb = torch.from_numpy(oh_arr[i:i + batch]).to(DEVICE)
        fo, fm = mod.features(xb)
        out.append(torch.cat([fo, fm], dim=1).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def extract_level2_oriented_spaced_grammar(fwd_maps, rev_maps, shells=(
    ("D1_1_3", (1, 2, 3)),
    ("D2_4_7", (4, 5, 6, 7)),
    ("D3_8_15", (8, 9, 10, 11, 12, 13, 14, 15)),
    ("D4_16_31", tuple(range(16, 32))),
)):
    N, K, L = fwd_maps.shape
    F_t = torch.from_numpy(fwd_maps).to(DEVICE)
    R_t = torch.from_numpy(rev_maps).to(DEVICE)
    feats, names = [], []
    for sname, gaps in shells:
        C_ff = torch.zeros((N, K, K), device=DEVICE)
        C_rr = torch.zeros((N, K, K), device=DEVICE)
        C_fr = torch.zeros((N, K, K), device=DEVICE)
        C_rf = torch.zeros((N, K, K), device=DEVICE)
        for d in gaps:
            if d >= L:
                continue
            C_ff += torch.einsum("nax,nbx->nab", F_t[:, :, :-d], F_t[:, :, d:])
            C_rr += torch.einsum("nax,nbx->nab", R_t[:, :, :-d], R_t[:, :, d:])
            C_fr += torch.einsum("nax,nbx->nab", F_t[:, :, :-d], R_t[:, :, d:])
            C_rf += torch.einsum("nax,nbx->nab", R_t[:, :, :-d], F_t[:, :, d:])
        D_ab = (C_ff + C_rr.transpose(1, 2)).cpu().numpy()
        I_ab = (C_fr + C_fr.transpose(1, 2)).cpu().numpy()
        E_ab = (C_rf + C_rf.transpose(1, 2)).cpu().numpy()
        for a in range(K):
            for b in range(K):
                feats.append(np.log1p(np.maximum(0.0, D_ab[:, a, b])))
                names.append(f"{sname}:M{a}->M{b}")
                if a <= b:
                    feats.append(np.log1p(np.maximum(0.0, I_ab[:, a, b])))
                    names.append(f"{sname}:M{a}-><-M{b}")
                    feats.append(np.log1p(np.maximum(0.0, E_ab[:, a, b])))
                    names.append(f"{sname}:<-M{a}M{b}->")
    return np.stack(feats, axis=1).astype(np.float64), names


def extract_level3_promoter_architecture(fwd_maps, rev_maps, ints):
    N, K, L = fwd_maps.shape
    z1, z2 = L // 3, (2 * L) // 3
    feats = []
    for z_sl in (slice(0, z1), slice(z1, z2), slice(z2, L)):
        feats.append(np.log1p(fwd_maps[:, :, z_sl].sum(axis=2)))
        feats.append(np.log1p(rev_maps[:, :, z_sl].sum(axis=2)))
    feats.append(np.log1p(fwd_maps.sum(axis=2)) - np.log1p(rev_maps.sum(axis=2)))

    di_map = {}
    di_ids = np.zeros(16, dtype=np.int32)
    for a in range(4):
        for b in range(4):
            s = ACGT[a] + ACGT[b]
            c = min(s, rc_str(s))
            if c not in di_map:
                di_map[c] = len(di_map)
            di_ids[a * 4 + b] = di_map[c]
    di_codes = di_ids[(ints[:, :-1] * 4 + ints[:, 1:]).astype(np.int32)]
    di_f = np.zeros((N, 10), dtype=np.float64)
    np.add.at(di_f, (np.repeat(np.arange(N), di_codes.shape[1]), di_codes.ravel()), 1.0 / float(di_codes.shape[1]))
    feats.append(di_f)
    return np.hstack(feats).astype(np.float64)


def solve_ridge(X_tr, y_tr, X_va, y_va, alphas=(1.0, 5.0, 20.0, 80.0, 300.0)):
    best_a, best_mse, best_m = None, 1e18, None
    for a in alphas:
        m = Ridge(alpha=a).fit(X_tr, y_tr)
        mse = float(np.mean((y_va - m.predict(X_va)) ** 2))
        if mse < best_mse:
            best_mse, best_a, best_m = mse, a, m
    return best_m, best_a, best_mse


def r2_r(y, pred):
    mse = float(np.mean((y - pred) ** 2))
    r2 = 1.0 - mse / (float(np.var(y)) + 1e-12)
    r = float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0
    return r2, r, mse


def val_gated_l1_refine(init_pwms, oh_tr, y_tr, oh_va, y_va, epochs=24, lr=2.5e-2, anchor=0.03):
    set_seed(SEED + len(init_pwms))
    mod = Level1PWMBank(init_pwms).to(DEVICE)
    mod.bias.data.fill_(float(np.mean(y_tr)))
    opt = torch.optim.AdamW([
        {"params": [mod.pwms], "lr": lr, "weight_decay": 1e-4},
        {"params": [mod.log_beta, mod.thresh, mod.w_lse, mod.w_max, mod.bias], "lr": lr * 1.5, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_va_t = torch.from_numpy(oh_va).to(DEVICE)
    y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(DEVICE)

    F0_tr, _, _ = extract_l1_features_and_maps(mod, oh_tr)
    F0_va, _, _ = extract_l1_features_and_maps(mod, oh_va)
    _, _, best_va_mse = solve_ridge(F0_tr, y_tr, F0_va, y_va)
    best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
    rng = np.random.default_rng(SEED + 17 * len(init_pwms))
    N = len(y_tr)
    for ep in range(1, epochs + 1):
        mod.train()
        perm = rng.permutation(N)
        for s in range(0, N, 256):
            bi = perm[s:s + 256]
            xb = torch.from_numpy(oh_tr[bi]).to(DEVICE)
            yb = torch.from_numpy(y_tr[bi].astype(np.float32)).to(DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(mod(xb), yb) + anchor * ((mod.pwms - mod.init_buf) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 4 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vmse = float(F.mse_loss(mod(x_va_t), y_va_t).item())
            if vmse < best_va_mse - 1e-4:
                best_va_mse = vmse
                best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    mod.eval()
    F_tr, _, _ = extract_l1_features_and_maps(mod, oh_tr)
    F_va, _, _ = extract_l1_features_and_maps(mod, oh_va)
    rd, _, ridge_va_mse = solve_ridge(F_tr, y_tr, F_va, y_va)
    return mod, rd, ridge_va_mse


def refine_bipartite_on_residual(init_L, init_R, shell_ids, oh_tr, res_tr, oh_va, res_va, epochs=22, lr=2e-2, anchor=0.04):
    if not init_L:
        return None
    set_seed(SEED + 500 + len(init_L))
    mod = BipartiteGappedPWMBank(init_L, init_R, shell_ids).to(DEVICE)
    mod.bias.data.fill_(float(np.mean(res_tr)))
    opt = torch.optim.AdamW([
        {"params": [mod.pwm_L, mod.pwm_R], "lr": lr, "weight_decay": 1e-4},
        {"params": [mod.log_beta, mod.thresh, mod.w_occ, mod.w_max, mod.bias], "lr": lr * 1.5, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_va_t = torch.from_numpy(oh_va).to(DEVICE)
    y_va_t = torch.from_numpy(res_va.astype(np.float32)).to(DEVICE)

    F0_tr = extract_bipartite_features(mod, oh_tr)
    F0_va = extract_bipartite_features(mod, oh_va)
    _, _, best_va_mse = solve_ridge(F0_tr, res_tr, F0_va, res_va)
    best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
    rng = np.random.default_rng(SEED + 77)
    N = len(res_tr)
    for ep in range(1, epochs + 1):
        mod.train()
        perm = rng.permutation(N)
        for s in range(0, N, 256):
            bi = perm[s:s + 256]
            xb = torch.from_numpy(oh_tr[bi]).to(DEVICE)
            yb = torch.from_numpy(res_tr[bi].astype(np.float32)).to(DEVICE)
            opt.zero_grad()
            loss = (
                F.mse_loss(mod(xb), yb)
                + anchor * ((mod.pwm_L - mod.init_L) ** 2).mean()
                + anchor * ((mod.pwm_R - mod.init_R) ** 2).mean()
            )
            loss.backward()
            opt.step()
        sched.step()
        if ep % 4 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vmse = float(F.mse_loss(mod(x_va_t), y_va_t).item())
            if vmse < best_va_mse - 1e-4:
                best_va_mse = vmse
                best_state = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    mod.eval()
    return mod


def joint_refine_l1_and_l2(mod_l1, mod_l2, extra_tr, extra_va, oh_tr, y_tr, oh_va, y_va, epochs=18, lr=1.2e-2, anchor=0.05):
    set_seed(SEED + 900)
    ex_dim = extra_tr.shape[1]
    w_ex = nn.Parameter(torch.zeros(ex_dim, dtype=torch.float32, device=DEVICE))
    F1_tr, _, _ = extract_l1_features_and_maps(mod_l1, oh_tr)
    F1_va, _, _ = extract_l1_features_and_maps(mod_l1, oh_va)
    F2_tr = extract_bipartite_features(mod_l2, oh_tr)
    F2_va = extract_bipartite_features(mod_l2, oh_va)
    rd0, _, best_va_mse = solve_ridge(np.hstack([F1_tr, F2_tr, extra_tr]), y_tr,
                                      np.hstack([F1_va, F2_va, extra_va]), y_va, alphas=(5.0, 20.0, 80.0, 300.0))

    K1 = mod_l1.pwms.shape[0]
    K2 = 0 if mod_l2 is None else mod_l2.K
    with torch.no_grad():
        mod_l1.w_lse.copy_(torch.tensor(rd0.coef_[:K1], dtype=torch.float32, device=DEVICE))
        mod_l1.w_max.copy_(torch.tensor(rd0.coef_[K1:2 * K1], dtype=torch.float32, device=DEVICE))
        if K2 > 0:
            mod_l2.w_occ.copy_(torch.tensor(rd0.coef_[2 * K1:2 * K1 + K2], dtype=torch.float32, device=DEVICE))
            mod_l2.w_max.copy_(torch.tensor(rd0.coef_[2 * K1 + K2:2 * K1 + 2 * K2], dtype=torch.float32, device=DEVICE))
            mod_l2.bias.zero_()
        if ex_dim > 0:
            w_ex.copy_(torch.tensor(rd0.coef_[2 * K1 + 2 * K2:], dtype=torch.float32, device=DEVICE))
        mod_l1.bias.fill_(float(rd0.intercept_))

    best_s1 = {k: v.cpu().clone() for k, v in mod_l1.state_dict().items()}
    best_s2 = None if mod_l2 is None else {k: v.cpu().clone() for k, v in mod_l2.state_dict().items()}

    pwm_params = [mod_l1.pwms] + ([mod_l2.pwm_L, mod_l2.pwm_R] if mod_l2 is not None else [])
    head_params = [mod_l1.log_beta, mod_l1.thresh, mod_l1.w_lse, mod_l1.w_max, mod_l1.bias, w_ex]
    if mod_l2 is not None:
        head_params += [mod_l2.log_beta, mod_l2.thresh, mod_l2.w_occ, mod_l2.w_max]
    opt = torch.optim.AdamW([
        {"params": pwm_params, "lr": lr, "weight_decay": 1e-4},
        {"params": head_params, "lr": lr * 1.5, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(SEED + 901)
    N = len(y_tr)
    for ep in range(1, epochs + 1):
        mod_l1.train()
        if mod_l2 is not None:
            mod_l2.train()
        perm = rng.permutation(N)
        for s in range(0, N, 256):
            bi = perm[s:s + 256]
            xb = torch.from_numpy(oh_tr[bi]).to(DEVICE)
            eb = torch.from_numpy(extra_tr[bi].astype(np.float32)).to(DEVICE)
            yb = torch.from_numpy(y_tr[bi].astype(np.float32)).to(DEVICE)
            opt.zero_grad()
            pred = mod_l1(xb) + (mod_l2(xb) if mod_l2 is not None else 0.0) + (eb @ w_ex if ex_dim > 0 else 0.0)
            loss = F.mse_loss(pred, yb) + anchor * ((mod_l1.pwms - mod_l1.init_buf) ** 2).mean()
            if mod_l2 is not None:
                loss = loss + anchor * ((mod_l2.pwm_L - mod_l2.init_L) ** 2).mean() + anchor * ((mod_l2.pwm_R - mod_l2.init_R) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 6 == 0 or ep == epochs:
            F1_tr_c, _, _ = extract_l1_features_and_maps(mod_l1, oh_tr)
            F1_va_c, _, _ = extract_l1_features_and_maps(mod_l1, oh_va)
            F2_tr_c = extract_bipartite_features(mod_l2, oh_tr)
            F2_va_c = extract_bipartite_features(mod_l2, oh_va)
            _, _, vmse = solve_ridge(np.hstack([F1_tr_c, F2_tr_c, extra_tr]), y_tr,
                                     np.hstack([F1_va_c, F2_va_c, extra_va]), y_va, alphas=(5.0, 20.0, 80.0, 300.0))
            if vmse < best_va_mse - 1e-4:
                best_va_mse = vmse
                best_s1 = {k: v.cpu().clone() for k, v in mod_l1.state_dict().items()}
                if mod_l2 is not None:
                    best_s2 = {k: v.cpu().clone() for k, v in mod_l2.state_dict().items()}

    mod_l1.load_state_dict({k: v.to(DEVICE) for k, v in best_s1.items()})
    mod_l1.eval()
    if mod_l2 is not None and best_s2 is not None:
        mod_l2.load_state_dict({k: v.to(DEVICE) for k, v in best_s2.items()})
        mod_l2.eval()
    return mod_l1, mod_l2


def pick_huddinge_local_max(cmi, net, nbrs, used, k_max):
    picked, blocked = [], set(used)
    for idx in np.argsort(-net):
        idx = int(idx)
        if net[idx] <= 0.0:
            break
        if idx in blocked:
            continue
        if any(cmi[nb] > cmi[idx] for nb in nbrs[idx] if nb not in used):
            continue
        picked.append(idx)
        blocked.add(idx); blocked.update(nbrs[idx])
        if len(picked) >= k_max:
            break
    return picked


def pick_decorrelated(net, X_std, used, k_max, max_corr=0.80):
    N = X_std.shape[0]
    picked = []
    for idx in np.argsort(-net):
        idx = int(idx)
        if net[idx] <= 0.0:
            break
        if idx in used:
            continue
        if picked:
            xc = X_std[:, idx]
            P = X_std[:, picked]
            if float(np.max(np.abs((P.T @ xc) / float(N)))) > max_corr:
                continue
        picked.append(idx)
        if len(picked) >= k_max:
            break
    return picked


def gaussian_1bit_block_gate(base_va, base_te, cand_va, cand_te, y_va, y_te, header_bits=5.0):
    """Exact Gaussian 1-bit Val-MDL block gate (with 4-bit quantized blend alpha)."""
    base_mse = float(np.mean((y_va - base_va) ** 2))
    best_a, best_mse = 0.0, base_mse
    for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        bm = float(np.mean((y_va - ((1.0 - a) * base_va + a * cand_va)) ** 2))
        if bm < best_mse:
            best_mse, best_a = bm, a
    gain_bits = 0.5 * len(y_va) * math.log2(base_mse / best_mse) - header_bits
    on = bool(gain_bits > 0.0 and best_a > 0.0)
    bv = (1.0 - best_a) * base_va + best_a * cand_va if on else base_va
    bt = (1.0 - best_a) * base_te + best_a * cand_te if on else base_te
    vr2, vr, _ = r2_r(y_va, bv)
    tr2, tr, _ = r2_r(y_te, bt)
    return dict(on=on, alpha=(best_a if on else 0.0), net_val_mdl_gain_bits=round(gain_bits, 2),
                val_r2=round(vr2, 4), val_r=round(vr, 4), test_r2=round(tr2, 4), test_r=round(tr, 4)), bv, bt


def run_hierarchical_pipeline(mode, tr_ints, tr_oh, tr_y, va_ints, va_oh, va_y, te_ints, te_oh, te_y,
                              X6_tr_s, Xg_tr_s, canon_seqs, nbrs, pair_names, verbose=True):
    n_pair = len(pair_names)
    out = {"mode": mode}

    # --- LEVEL 1: Continuous 10-bp Monomer PWMs ---
    used6, pwms_l1, l1_seeds = set(), [], []
    pred1_tr = np.full(len(tr_y), float(np.mean(tr_y)), dtype=np.float64)
    best_va1_mse = float(np.mean((va_y - np.mean(tr_y)) ** 2))
    mod_l1, rd_l1 = None, None
    for l in range(1, 7):
        res = (tr_y - pred1_tr) if mode == "subtract" else (tr_y - np.mean(tr_y))
        cmi, net, _, g = gaussian_cmi_model_score(res, X6_tr_s, used6, n_null=39, alpha=0.05, round_tax=math.log2(l * (l + 1)), seed=SEED + 97 * l)
        picked = pick_huddinge_local_max(cmi, net, nbrs, used6, k_max=4)
        if not picked:
            break
        new_p = []
        for idx in picked:
            new_p.append(grow_10bp_pwm_from_shard(canon_seqs[idx], 1.0 if g[idx] >= 0 else -1.0, tr_ints, res))
            used6.add(idx); used6.update(nbrs[idx])
        mod_c, rd_c, vmse = val_gated_l1_refine(pwms_l1 + new_p, tr_oh, tr_y, va_oh, va_y)
        if vmse < best_va1_mse - 2e-4:
            best_va1_mse = vmse
            mod_l1, rd_l1 = mod_c, rd_c
            pwms_l1 = [p.copy() for p in mod_l1.pwms.detach().cpu().numpy()]
            l1_seeds.extend([canon_seqs[i] for i in picked])
            F1_tr_tmp, _, _ = extract_l1_features_and_maps(mod_l1, tr_oh)
            pred1_tr = rd_l1.predict(F1_tr_tmp)
            if mode == "marginal" and len(pwms_l1) >= 12:
                break
        else:
            break

    if mod_l1 is None:
        out["stopped_at_L0"] = True
        return out, None, None

    F1_tr, fwd_tr, rev_tr = extract_l1_features_and_maps(mod_l1, tr_oh)
    F1_va, fwd_va, rev_va = extract_l1_features_and_maps(mod_l1, va_oh)
    F1_te, fwd_te, rev_te = extract_l1_features_and_maps(mod_l1, te_oh)
    p1_tr, p1_va, p1_te = rd_l1.predict(F1_tr), rd_l1.predict(F1_va), rd_l1.predict(F1_te)
    vr2, vr, _ = r2_r(va_y, p1_va); tr2, tr, _ = r2_r(te_y, p1_te)
    out["level1"] = dict(n_pwms=len(l1_seeds), seeds=l1_seeds, val_r2=round(vr2, 4), test_r2=round(tr2, 4), test_r=round(tr, 4))
    if verbose:
        print(f"  [{mode:8s} L1: {len(l1_seeds):2d} Monomer PWMs] Val R2={vr2:.4f} | Test R2={tr2:.4f} (r={tr:.4f})")

    # --- LEVEL 2: Bipartite Gapped PWMs + Oriented Spaced PWM-PWM Grammar ---
    res1_tr = (tr_y - p1_tr) if mode == "subtract" else (tr_y - np.mean(tr_y))
    res1_va = (va_y - p1_va) if mode == "subtract" else (va_y - np.mean(tr_y))

    _, net_g, _, g_g = gaussian_cmi_model_score(res1_tr, Xg_tr_s, set(), n_null=39, alpha=0.05, round_tax=1.0, seed=SEED + 211)
    picked_g = pick_decorrelated(net_g, Xg_tr_s, set(), k_max=10, max_corr=0.75)
    init_L, init_R, sh_ids, bip_names = [], [], [], []
    for idx in picked_g:
        s_idx, p_idx = divmod(idx, n_pair)
        pL, pR = grow_bipartite_pwm_from_gapped_shard(pair_names[p_idx], s_idx, 1.0 if g_g[idx] >= 0 else -1.0, tr_ints, res1_tr)
        init_L.append(pL); init_R.append(pR); sh_ids.append(s_idx)
        bip_names.append(f"{DYADIC_GAP_SHELLS[s_idx][0]}:{pair_names[p_idx]}")
    mod_l2 = refine_bipartite_on_residual(init_L, init_R, sh_ids, tr_oh, res1_tr, va_oh, res1_va)

    G2_tr, g2_names = extract_level2_oriented_spaced_grammar(fwd_tr, rev_tr)
    G2_va, _ = extract_level2_oriented_spaced_grammar(fwd_va, rev_va)
    mu2, sd2 = G2_tr.mean(axis=0), G2_tr.std(axis=0) + 1e-8
    G2_tr_s, G2_va_s = (G2_tr - mu2) / sd2, (G2_va - mu2) / sd2
    _, net_o, _, _ = gaussian_cmi_model_score(res1_tr, G2_tr_s, set(), n_null=39, alpha=0.05, round_tax=1.0, seed=SEED + 313)
    picked_o = pick_decorrelated(net_o, G2_tr_s, set(), k_max=10, max_corr=0.80)
    picked_o_names = [g2_names[i] for i in picked_o]

    # Joint Back-Solve (M1, M2), then RECOMPUTE G2 consistently from refined mod_l1 (Bug #2 fix!)
    mod_l1, mod_l2 = joint_refine_l1_and_l2(
        mod_l1, mod_l2, G2_tr_s[:, picked_o], G2_va_s[:, picked_o], tr_oh, tr_y, va_oh, va_y,
    )
    F1_tr, fwd_tr, rev_tr = extract_l1_features_and_maps(mod_l1, tr_oh)
    F1_va, fwd_va, rev_va = extract_l1_features_and_maps(mod_l1, va_oh)
    F1_te, fwd_te, rev_te = extract_l1_features_and_maps(mod_l1, te_oh)
    F2_tr = extract_bipartite_features(mod_l2, tr_oh)
    F2_va = extract_bipartite_features(mod_l2, va_oh)
    F2_te = extract_bipartite_features(mod_l2, te_oh)
    G2_tr_r, _ = extract_level2_oriented_spaced_grammar(fwd_tr, rev_tr)
    G2_va_r, _ = extract_level2_oriented_spaced_grammar(fwd_va, rev_va)
    G2_te_r, _ = extract_level2_oriented_spaced_grammar(fwd_te, rev_te)
    mu2r, sd2r = G2_tr_r.mean(axis=0), G2_tr_r.std(axis=0) + 1e-8
    Go_tr = ((G2_tr_r - mu2r) / sd2r)[:, picked_o]
    Go_va = ((G2_va_r - mu2r) / sd2r)[:, picked_o]
    Go_te = ((G2_te_r - mu2r) / sd2r)[:, picked_o]

    X12_tr = np.hstack([F1_tr, F2_tr, Go_tr])
    X12_va = np.hstack([F1_va, F2_va, Go_va])
    X12_te = np.hstack([F1_te, F2_te, Go_te])
    rd12, _, _ = solve_ridge(X12_tr, tr_y, X12_va, va_y, alphas=(5.0, 20.0, 80.0, 300.0))
    p12_tr, p12_va, p12_te = rd12.predict(X12_tr), rd12.predict(X12_va), rd12.predict(X12_te)
    vr2, vr, _ = r2_r(va_y, p12_va); tr2, tr, _ = r2_r(te_y, p12_te)
    out["level1_2"] = dict(
        n_bipartite=len(bip_names), bipartite_seeds=bip_names, n_oriented=len(picked_o),
        oriented_names=picked_o_names, n_features=int(X12_tr.shape[1]),
        val_r2=round(vr2, 4), test_r2=round(tr2, 4), test_r=round(tr, 4),
    )
    if verbose:
        print(f"  [{mode:8s} L1+2: +{len(bip_names)} Bip, +{len(picked_o)} Ori] Val R2={vr2:.4f} | Test R2={tr2:.4f} (r={tr:.4f}) | bip={bip_names[:5]}")

    # --- LEVEL 2.5: Residual Re-Extraction (strictly RC- & translation-symmetric!) ---
    res2_tr = (tr_y - p12_tr) if mode == "subtract" else (tr_y - np.mean(tr_y))
    cmi_re, net_re, _, g_re = gaussian_cmi_model_score(res2_tr, X6_tr_s, used6, n_null=39, alpha=0.05, round_tax=2.0, seed=SEED + 419)
    picked_re = pick_huddinge_local_max(cmi_re, net_re, nbrs, used6, k_max=6)
    re_seeds = [canon_seqs[i] for i in picked_re]
    if picked_re:
        re_pwms = [grow_10bp_pwm_from_shard(canon_seqs[idx], 1.0 if g_re[idx] >= 0 else -1.0, tr_ints, res2_tr) for idx in picked_re]
        all_p = [p.copy() for p in mod_l1.pwms.detach().cpu().numpy()] + re_pwms
        mod_l1_exp = Level1PWMBank(all_p).to(DEVICE)
        with torch.no_grad():
            Ko = mod_l1.pwms.shape[0]
            mod_l1_exp.log_beta[:Ko].copy_(mod_l1.log_beta)
            mod_l1_exp.thresh[:Ko].copy_(mod_l1.thresh)
        mod_l1, mod_l2 = joint_refine_l1_and_l2(mod_l1_exp, mod_l2, Go_tr, Go_va, tr_oh, tr_y, va_oh, va_y, epochs=20, lr=1.5e-2, anchor=0.05)
        F1_tr, fwd_tr, rev_tr = extract_l1_features_and_maps(mod_l1, tr_oh)
        F1_va, fwd_va, rev_va = extract_l1_features_and_maps(mod_l1, va_oh)
        F1_te, fwd_te, rev_te = extract_l1_features_and_maps(mod_l1, te_oh)
        F2_tr = extract_bipartite_features(mod_l2, tr_oh)
        F2_va = extract_bipartite_features(mod_l2, va_oh)
        F2_te = extract_bipartite_features(mod_l2, te_oh)
        # Recompute Go cleanly on original Ko PWMs (indices in picked_o refer to original Ko)
        G2_tr_r, _ = extract_level2_oriented_spaced_grammar(fwd_tr[:, :Ko], rev_tr[:, :Ko])
        G2_va_r, _ = extract_level2_oriented_spaced_grammar(fwd_va[:, :Ko], rev_va[:, :Ko])
        G2_te_r, _ = extract_level2_oriented_spaced_grammar(fwd_te[:, :Ko], rev_te[:, :Ko])
        mu2r, sd2r = G2_tr_r.mean(axis=0), G2_tr_r.std(axis=0) + 1e-8
        Go_tr = ((G2_tr_r - mu2r) / sd2r)[:, picked_o]
        Go_va = ((G2_va_r - mu2r) / sd2r)[:, picked_o]
        Go_te = ((G2_te_r - mu2r) / sd2r)[:, picked_o]
        X12_tr = np.hstack([F1_tr, F2_tr, Go_tr])
        X12_va = np.hstack([F1_va, F2_va, Go_va])
        X12_te = np.hstack([F1_te, F2_te, Go_te])
        rd12, _, _ = solve_ridge(X12_tr, tr_y, X12_va, va_y, alphas=(5.0, 20.0, 80.0, 300.0))
        p12_tr, p12_va, p12_te = rd12.predict(X12_tr), rd12.predict(X12_va), rd12.predict(X12_te)
    vr2, vr, _ = r2_r(va_y, p12_va); tr2, tr, _ = r2_r(te_y, p12_te)
    out["level2_5_rc_symm"] = dict(
        n_reextracted=len(re_seeds), reextracted_seeds=re_seeds, n_features=int(X12_tr.shape[1]),
        val_r2=round(vr2, 4), test_r2=round(tr2, 4), test_r=round(tr, 4),
    )
    if verbose:
        print(f"  [{mode:8s} L2.5 RC-Symm (+{len(re_seeds)} unmasked {re_seeds}, p={X12_tr.shape[1]})] Val R2={vr2:.4f} | Test R2={tr2:.4f} (r={tr:.4f})")

    # --- LEVEL 3: Whole-Promoter Architecture (Per-Feature FWER vs 1-Bit Block Gate!) ---
    L3_tr = extract_level3_promoter_architecture(fwd_tr, rev_tr, tr_ints)
    L3_va = extract_level3_promoter_architecture(fwd_va, rev_va, va_ints)
    L3_te = extract_level3_promoter_architecture(fwd_te, rev_te, te_ints)
    mu3, sd3 = L3_tr.mean(axis=0), L3_tr.std(axis=0) + 1e-8
    L3_tr_s, L3_va_s, L3_te_s = (L3_tr - mu3) / sd3, (L3_va - mu3) / sd3, (L3_te - mu3) / sd3

    # 3a. Per-feature FWER screen on residual
    res3_tr = (tr_y - p12_tr) if mode == "subtract" else (tr_y - np.mean(tr_y))
    _, net3, _, _ = gaussian_cmi_model_score(res3_tr, L3_tr_s, set(), n_null=39, alpha=0.05, round_tax=1.0, seed=SEED + 523)
    picked3 = pick_decorrelated(net3, L3_tr_s, set(), k_max=30, max_corr=0.90)
    X123f_tr = np.hstack([X12_tr, L3_tr_s[:, picked3]])
    X123f_va = np.hstack([X12_va, L3_va_s[:, picked3]])
    X123f_te = np.hstack([X12_te, L3_te_s[:, picked3]])
    rd123f, _, _ = solve_ridge(X123f_tr, tr_y, X123f_va, va_y, alphas=(5.0, 20.0, 80.0, 300.0))
    pf_va, pf_te = rd123f.predict(X123f_va), rd123f.predict(X123f_te)
    vr2, vr, _ = r2_r(va_y, pf_va); tr2, tr, _ = r2_r(te_y, pf_te)
    out["level3_fwer"] = dict(n_arch=len(picked3), n_features=int(X123f_tr.shape[1]),
                              val_r2=round(vr2, 4), test_r2=round(tr2, 4), test_r=round(tr, 4))

    # 3b. 1-Bit Val-MDL Block Gate over the smooth Level-3 architectural field (Theorem Part 6.5!)
    X123b_tr = np.hstack([X12_tr, L3_tr_s])
    X123b_va = np.hstack([X12_va, L3_va_s])
    X123b_te = np.hstack([X12_te, L3_te_s])
    rd123b, _, _ = solve_ridge(X123b_tr, tr_y, X123b_va, va_y, alphas=(20.0, 80.0, 300.0, 1000.0))
    pb_va_raw, pb_te_raw = rd123b.predict(X123b_va), rd123b.predict(X123b_te)
    blk_gate, pb_va, pb_te = gaussian_1bit_block_gate(p12_va, p12_te, pb_va_raw, pb_te_raw, va_y, te_y, header_bits=5.0)
    out["level3_block_gate"] = dict(n_arch_block=int(L3_tr.shape[1]), n_features=int(X123b_tr.shape[1]), **blk_gate)

    if verbose:
        print(f"  [{mode:8s} L3 FWER      (+{len(picked3):2d} Arch, p={X123f_tr.shape[1]:3d})] Val R2={out['level3_fwer']['val_r2']:.4f} | Test R2={out['level3_fwer']['test_r2']:.4f} (r={out['level3_fwer']['test_r']:.4f})")
        print(f"  [{mode:8s} L3 BlockGate (on={blk_gate['on']}, dB={blk_gate['net_val_mdl_gain_bits']:+6.1f}b, p={X123b_tr.shape[1]:3d})] Val R2={blk_gate['val_r2']:.4f} | Test R2={blk_gate['test_r2']:.4f} (r={blk_gate['test_r']:.4f})")

    return out, (p12_va, p12_te), (pb_va, pb_te)


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Device: {DEVICE} | CANONICAL DNA HIERARCHICAL ABSTRACTOR (INTACT 80-BP YEAST PROMOTERS, ZERO PADDING)")
    tr_s, tr_y, va_s, va_y, te_s, te_y = load_intact_real_yeast()
    tr_ints, tr_oh = seqs_to_ints_and_oh(tr_s)
    va_ints, va_oh = seqs_to_ints_and_oh(va_s)
    te_ints, te_oh = seqs_to_ints_and_oh(te_s)

    canon_map6, canon_seqs, nbrs = build_canon_6mer_table()
    X6_tr = encode_6mer_counts(tr_ints, canon_map6)
    X6_va = encode_6mer_counts(va_ints, canon_map6)
    X6_te = encode_6mer_counts(te_ints, canon_map6)
    mu6, sd6 = X6_tr.mean(axis=0), X6_tr.std(axis=0) + 1e-8
    X6_tr_s, X6_va_s, X6_te_s = (X6_tr - mu6) / sd6, (X6_va - mu6) / sd6, (X6_te - mu6) / sd6

    canon_map33, pair_names = build_canonical_pair_table()
    Xg_tr = extract_gapped_33_shards(tr_ints, canon_map33)
    mug, sdg = Xg_tr.mean(axis=0), Xg_tr.std(axis=0) + 1e-8
    Xg_tr_s = (Xg_tr - mug) / sdg

    # Baseline Fluid-Only 6-mer Ridge
    rd6, a6, _ = solve_ridge(X6_tr_s, tr_y, X6_va_s, va_y, alphas=(300.0, 1000.0, 3000.0, 10000.0))
    p6_va, p6_te = rd6.predict(X6_va_s), rd6.predict(X6_te_s)
    vr2, vr, _ = r2_r(va_y, p6_va); tr2, tr, _ = r2_r(te_y, p6_te)
    print(f"Intact 80-bp Yeast Split: Train={len(tr_s)}, Val={len(va_s)}, Test={len(te_s)} (ZERO padding, ZERO RC overlap)")
    print(f"  [Baseline 6-mer Ridge (2,080p, a={a6})] Val R2={vr2:.4f} | Test R2={tr2:.4f} (r={tr:.4f})\n")

    marg_res, _, _ = run_hierarchical_pipeline(
        "marginal", tr_ints, tr_oh, tr_y, va_ints, va_oh, va_y, te_ints, te_oh, te_y,
        X6_tr_s, Xg_tr_s, canon_seqs, nbrs, pair_names,
    )
    print()
    sub_res, (ss_va, ss_te), (sb_va, sb_te) = run_hierarchical_pipeline(
        "subtract", tr_ints, tr_oh, tr_y, va_ints, va_oh, va_y, te_ints, te_oh, te_y,
        X6_tr_s, Xg_tr_s, canon_seqs, nbrs, pair_names,
    )

    print("\n================ 1-BIT CRYSTAL + FLUID VAL-MDL GATE ================")
    g_sym, _, _ = gaussian_1bit_block_gate(ss_va, ss_te, p6_va, p6_te, va_y, te_y)
    g_blk, _, _ = gaussian_1bit_block_gate(sb_va, sb_te, p6_va, p6_te, va_y, te_y)
    print(f"  Subtract RC-Symm Crystal + 6-mer Fluid (on={g_sym['on']}, a={g_sym['alpha']:.1f}, dB={g_sym['net_val_mdl_gain_bits']:+6.1f}b) | Val R2={g_sym['val_r2']:.4f} | Test R2={g_sym['test_r2']:.4f} (r={g_sym['test_r']:.4f})")
    print(f"  Subtract Full-Arch Block + 6-mer Fluid (on={g_blk['on']}, a={g_blk['alpha']:.1f}, dB={g_blk['net_val_mdl_gain_bits']:+6.1f}b) | Val R2={g_blk['val_r2']:.4f} | Test R2={g_blk['test_r2']:.4f} (r={g_blk['test_r']:.4f})")

    # Permuted-label Null Control
    rng = np.random.default_rng(999)
    null_res, _, _ = run_hierarchical_pipeline(
        "subtract", tr_ints, tr_oh, rng.permutation(tr_y), va_ints, va_oh, va_y, te_ints, te_oh, te_y,
        X6_tr_s, Xg_tr_s, canon_seqs, nbrs, pair_names, verbose=False,
    )
    print(f"\n  [Permuted-Label Null Control] stopped_at_L0={null_res.get('stopped_at_L0', False)} (must be True!)")

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(DEVICE),
        "split": {"train": len(tr_s), "val": len(va_s), "test": len(te_s), "intact_length_bp": 80, "padding": "none"},
        "baseline_6mer_ridge": {"n_features": 2080, "alpha": a6, "val_r2": round(vr2, 4), "test_r2": round(tr2, 4), "test_r": round(tr, 4)},
        "marginal_control": marg_res,
        "subtract_hierarchical": sub_res,
        "fluid_hybrid_rc_symm": g_sym,
        "fluid_hybrid_full_arch_block": g_blk,
        "permuted_label_null": null_res,
    }
    out_path = OUT_DIR / "dna_hierarchical_abstractor_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved verified summary to {out_path} in {summary['runtime_sec']}s")


if __name__ == "__main__":
    main()
