"""Unrestricted End-to-End Neural Discriminators, Gradient Saliency, Multi-Scale Diagnostics,
Defective Controls, Bootstrap 95% CIs, and Statistical Power Calculations.

Neural critics (GPU PyTorch):
  1. `NeuralCriticCNN`        : Multi-scale 1D Dilated ResNet-CNN (micro + mesoscale patterns)
  2. `NeuralCriticBiGRUAttn`  : Bidirectional 2-layer GRU + Attention Pooling (sequential + long-range)
  3. `NeuralCriticHierHybrid` : Hybrid Local-Conv + Phrase-Window Attention + Global BiGRU

The neural network is strictly the CRITIC (never part of the final interpretable generator).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. TENSOR ENCODING OF RAW CANONICAL NOTE-EVENT SEQUENCES
# ==============================================================================
def passages_to_tensors(passages: List[dict]) -> Dict[str, torch.Tensor]:
    """Converts canonical passages into raw integer stream tensors (N, L) for neural critics."""
    iv   = np.stack([np.clip(p["iv"] + 12, 0, 24) for p in passages]).astype(np.int64)
    pc   = np.stack([np.clip(p["pc"], 0, 11) for p in passages]).astype(np.int64)
    dur  = np.stack([np.clip(p["dur_q"], 0, 6) for p in passages]).astype(np.int64)
    beat = np.stack([np.clip(p["beat_q"], 0, 3) for p in passages]).astype(np.int64)
    harm = np.stack([np.clip(p["harm"], 0, 5) for p in passages]).astype(np.int64)
    return {
        "iv": torch.from_numpy(iv),
        "pc": torch.from_numpy(pc),
        "dur": torch.from_numpy(dur),
        "beat": torch.from_numpy(beat),
        "harm": torch.from_numpy(harm),
    }


class MultiStreamEmbedder(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.e_iv   = nn.Embedding(25, 24)
        self.e_pc   = nn.Embedding(12, 12)
        self.e_dur  = nn.Embedding(7, 12)
        self.e_beat = nn.Embedding(4, 8)
        self.e_harm = nn.Embedding(6, 8)
        self.proj   = nn.Linear(64, d_model)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([
            self.e_iv(batch["iv"]),
            self.e_pc(batch["pc"]),
            self.e_dur(batch["dur"]),
            self.e_beat(batch["beat"]),
            self.e_harm(batch["harm"]),
        ], dim=-1)
        return self.proj(x)  # (B, L, d_model)


# ==============================================================================
# 2. THREE QUALITATIVELY DIFFERENT END-TO-END NEURAL DISCRIMINATORS
# ==============================================================================
class NeuralCriticCNN(nn.Module):
    """Critic Family 1: Multi-scale 1D Dilated Residual CNN (kernels 3,5,9 + dilations 1,2,4)."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.emb = MultiStreamEmbedder(d_model)
        self.b1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=4, dilation=2)
        self.b3 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=8, dilation=4)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.c2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_model * 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_from_emb(self, e: torch.Tensor) -> torch.Tensor:
        x = e.transpose(1, 2)  # (B, D, L)
        h = F.gelu(self.bn1(self.b1(x) + self.b2(x) + self.b3(x))) + x
        h = F.gelu(self.bn2(self.c2(h))) + h
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values, h.std(dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_from_emb(self.emb(batch))


class NeuralCriticBiGRUAttn(nn.Module):
    """Critic Family 2: Qualitatively different 2-layer Bidirectional GRU + Attention Pooling."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.emb = MultiStreamEmbedder(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.attn = nn.Linear(d_model * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_model * 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_from_emb(self, e: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(e)  # (B, L, 2D)
        w = torch.softmax(self.attn(h), dim=1)
        att_pool = (h * w).sum(dim=1)
        mean_pool = h.mean(dim=1)
        return self.head(torch.cat([att_pool, mean_pool], dim=-1)).squeeze(-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_from_emb(self.emb(batch))


class NeuralCriticHierHybrid(nn.Module):
    """Critic Family 3: Hierarchical Local-Conv + Phrase-Window Self-Attention + Global BiGRU."""
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.emb = MultiStreamEmbedder(d_model)
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Phrase-level self-attention across 16-note windows (8 phrases across L=128)
        self.phrase_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.15, batch_first=True)
        self.global_gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_model * 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_from_emb(self, e: torch.Tensor) -> torch.Tensor:
        loc = self.local_conv(e.transpose(1, 2)).transpose(1, 2) + e  # (B, L, D)
        B, L, D = loc.shape
        n_phr = max(1, L // 16)
        phr = loc[:, :n_phr * 16, :].view(B, n_phr, 16, D).mean(dim=2)  # (B, 8, D)
        phr_att, _ = self.phrase_attn(phr, phr, phr)
        phr_out = (phr_att + phr).mean(dim=1)
        g_out, _ = self.global_gru(loc)
        feat = torch.cat([loc.mean(dim=1), phr_out, g_out.mean(dim=1)], dim=-1)
        return self.head(feat).squeeze(-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_from_emb(self.emb(batch))


def make_critic(family: str, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if family == "cnn":
        return NeuralCriticCNN(64).to(DEVICE)
    elif family == "bigru_attn":
        return NeuralCriticBiGRUAttn(64).to(DEVICE)
    elif family == "hier_hybrid":
        return NeuralCriticHierHybrid(64).to(DEVICE)
    raise ValueError(f"Unknown critic family: {family}")


def train_neural_critic(
    family: str,
    real_train: List[dict],
    gen_train: List[dict],
    real_val: List[dict],
    gen_val: List[dict],
    epochs: int = 16,
    batch_size: int = 48,
    lr: float = 1.8e-3,
    seed: int = 42,
) -> Tuple[nn.Module, float]:
    """Trains an unrestricted end-to-end neural discriminator (Real=1 vs. Generated=0)
    with early stopping on Val AUROC."""
    model = make_critic(family, seed=seed)
    tr_all = real_train + gen_train
    y_tr = np.array([1.0] * len(real_train) + [0.0] * len(gen_train), dtype=np.float32)
    va_all = real_val + gen_val
    y_va = np.array([1.0] * len(real_val) + [0.0] * len(gen_val), dtype=np.float32)

    T_tr = passages_to_tensors(tr_all)
    T_va = passages_to_tensors(va_all)
    y_tr_t = torch.from_numpy(y_tr)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    rng = np.random.default_rng(seed)
    best_auc = 0.0
    best_state = None
    N = len(tr_all)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            b = {k: v[idx].to(DEVICE) for k, v in T_tr.items()}
            yb = y_tr_t[idx].to(DEVICE)
            opt.zero_grad()
            logits = model(b)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            bv = {k: v.to(DEVICE) for k, v in T_va.items()}
            pv = torch.sigmoid(model(bv)).cpu().numpy()
            auc = float(roc_auc_score(y_va, pv))
            if auc >= best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model, best_auc


def score_and_saliency(model: nn.Module, passages: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Returns per-passage `logit_D(real | x)` AND per-position input-gradient saliency `(N, L)`."""
    model.eval()
    T = passages_to_tensors(passages)
    logits_all, sal_all = [], []
    bs = 64
    for i in range(0, len(passages), bs):
        b = {k: v[i:i + bs].to(DEVICE) for k, v in T.items()}
        e = model.emb(b).detach().requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            out = model.forward_from_emb(e)
            out.sum().backward()
        sal = e.grad.detach().norm(dim=-1).cpu().numpy()  # (B, L)
        logits_all.append(out.detach().cpu().numpy())
        sal_all.append(sal)
    return np.concatenate(logits_all), np.concatenate(sal_all, axis=0)


# ==============================================================================
# 3. MULTI-SCALE INTERPRETABLE DIAGNOSTIC CRITIC (4 EXPLICIT SCALES!)
# ==============================================================================
def extract_multiscale_features(p: dict) -> Dict[str, np.ndarray]:
    """Extracts interpretable feature blocks at 4 distinct musical scales for multi-scale auditing."""
    iv = p["iv"].astype(np.float32)
    pc = p["pc"].astype(np.int32)
    dur = p["dur_q"].astype(np.int32)
    beat = p["beat_q"].astype(np.int32)
    harm = p["harm"].astype(np.int32)
    midi = p["midi"].astype(np.float32)
    L = len(iv)

    # Scale 1: Micro Intervals & Voice-Leading
    abs_iv = np.abs(iv[1:])
    leaps = np.where(abs_iv >= 5)[0]
    rev_after_leap = 0.0
    if len(leaps) > 0:
        valid_l = leaps[leaps + 1 < len(iv) - 1]
        if len(valid_l) > 0:
            rev_after_leap = float(np.mean((iv[valid_l + 1] * iv[valid_l + 2] < 0) & (np.abs(iv[valid_l + 2]) <= 2)))
    pc_hist = np.bincount(pc, minlength=12).astype(np.float32) / L
    # Leading-tone (11->0) resolution rate
    lt_idx = np.where(pc[:-1] == 11)[0]
    lt_res = float(np.mean(pc[lt_idx + 1] == 0)) if len(lt_idx) > 0 else 0.0
    s1_micro = np.array([
        float(np.mean(abs_iv)), float(np.std(iv[1:])),
        float(np.mean(abs_iv == 0)), float(np.mean((abs_iv >= 1) & (abs_iv <= 2))),
        float(np.mean(abs_iv == 1)), float(np.mean(abs_iv >= 5)),
        rev_after_leap, lt_res,
        float(pc_hist[0] + pc_hist[7]), float(pc_hist[1] + pc_hist[3] + pc_hist[6] + pc_hist[8] + pc_hist[10]),
    ], dtype=np.float32)

    # Scale 2: Rhythm & Meter Coupling
    dur_hist = np.bincount(dur, minlength=7).astype(np.float32) / L
    same_dur = float(np.mean(dur[1:] == dur[:-1]))
    db_long = float(np.mean(dur[beat == 0] >= 3)) if np.any(beat == 0) else 0.0
    wk_short = float(np.mean(dur[beat == 1] <= 1)) if np.any(beat == 1) else 0.0
    # Bar-to-bar density autocorrelation
    n_seg = L // 16
    seg_mean_dur = np.array([float(np.mean(dur[k*16:(k+1)*16])) for k in range(n_seg)], dtype=np.float32)
    dur_ac1 = float(np.corrcoef(seg_mean_dur[:-1], seg_mean_dur[1:])[0, 1]) if (n_seg > 2 and np.std(seg_mean_dur[:-1]) > 1e-5 and np.std(seg_mean_dur[1:]) > 1e-5) else 0.0
    if not np.isfinite(dur_ac1):
        dur_ac1 = 0.0
    s2_rhythm = np.concatenate([dur_hist, np.array([same_dur, db_long, wk_short, dur_ac1, float(np.std(seg_mean_dur))], dtype=np.float32)])

    # Scale 3: Harmony, Consonance & Cadence
    harm_hist = np.bincount(harm, minlength=6).astype(np.float32) / L
    # V -> I transition rate & V -> IV forbidden regression rate
    v_idx = np.where(harm[:-1] == 1)[0]
    v_to_i  = float(np.mean(harm[v_idx + 1] == 0)) if len(v_idx) > 0 else 0.0
    v_to_iv = float(np.mean(harm[v_idx + 1] == 2)) if len(v_idx) > 0 else 0.0
    # Strong-beat tonic/dominant chord-tone consonance
    chord_tones = {0: {0, 3, 4, 7}, 1: {7, 11, 2, 5}, 2: {5, 8, 9, 0}, 3: {2, 5, 8, 9, 0, 4}, 4: set(range(12)), 5: set(range(12))}
    cons_strong = float(np.mean([1.0 if int(pc[i]) in chord_tones[int(harm[i])] else 0.0 for i in range(L) if beat[i] in (0, 2)]) if np.any((beat == 0) | (beat == 2)) else 0.5)
    # Phrase-end cadence signature (positions near multiples of 32)
    cad_pos = [k for k in range(28, L, 32)]
    cad_tonic = float(np.mean([1.0 if harm[k] == 0 else 0.0 for k in cad_pos])) if cad_pos else 0.0
    cad_dur = float(np.mean([dur[k] for k in cad_pos])) if cad_pos else 0.0
    s3_harmony = np.concatenate([harm_hist, np.array([v_to_i, v_to_iv, cons_strong, cad_tonic, cad_dur], dtype=np.float32)])

    # Scale 4: Motif Recurrence, Phrase Arch & Global Form
    # Joint (iv, dur_q) 4-gram recurrence rate inside the same passage!
    j4 = [(int(iv[i]), int(dur[i]), int(iv[i+1]), int(dur[i+1]), int(iv[i+2]), int(dur[i+2])) for i in range(L - 3)]
    c4 = Counter(j4)
    motif_rec = float(sum(v - 1 for v in c4.values() if v > 1)) / max(len(j4), 1)
    # Pitch-only 4-gram recurrence (captures diatonic/rhythmic variations!)
    p4 = [tuple(int(x) for x in iv[i:i+4]) for i in range(L - 4)]
    cp4 = Counter(p4)
    pitch_rec = float(sum(v - 1 for v in cp4.values() if v > 1)) / max(len(p4), 1)
    # 4-phrase contour arch (mean pitch in quarters 1, 2, 3, 4 of each 32-note phrase)
    arch = []
    for ph0 in range(0, L - 31, 32):
        seg = midi[ph0:ph0 + 32]
        arch.append([float(np.mean(seg[q*8:(q+1)*8]) - np.mean(seg)) for q in range(4)])
    arch_m = np.mean(arch, axis=0) if arch else np.zeros(4)
    # Global pitch range & drift (|end - start|)
    p_range = float(np.max(midi) - np.min(midi)) / 12.0
    p_drift = float(abs(np.mean(midi[-16:]) - np.mean(midi[:16]))) / 12.0
    # Self-similarity at lag 16 and lag 32 (melodic autocorrelation)
    m_ctr = midi - np.mean(midi)
    denom = float(np.dot(m_ctr, m_ctr)) + 1e-6
    ac16 = float(np.dot(m_ctr[:-16], m_ctr[16:]) / denom)
    ac32 = float(np.dot(m_ctr[:-32], m_ctr[32:]) / denom)
    s4_form = np.array([motif_rec, pitch_rec, p_range, p_drift, ac16, ac32, arch_m[0], arch_m[1], arch_m[2], arch_m[3]], dtype=np.float32)

    return {
        "micro": np.nan_to_num(s1_micro, nan=0.0, posinf=0.0, neginf=0.0),
        "rhythm": np.nan_to_num(s2_rhythm, nan=0.0, posinf=0.0, neginf=0.0),
        "harmony": np.nan_to_num(s3_harmony, nan=0.0, posinf=0.0, neginf=0.0),
        "form": np.nan_to_num(s4_form, nan=0.0, posinf=0.0, neginf=0.0),
        "all": np.nan_to_num(np.concatenate([s1_micro, s2_rhythm, s3_harmony, s4_form]), nan=0.0, posinf=0.0, neginf=0.0),
    }


def eval_multiscale_tabular_critic(real_p: List[dict], gen_p: List[dict], seed: int = 42) -> Dict[str, dict]:
    """Fresh 5-fold CV multi-scale diagnostic critic reporting AUROC + Bootstrap 95% CI at EVERY scale."""
    R_f = [extract_multiscale_features(p) for p in real_p]
    G_f = [extract_multiscale_features(p) for p in gen_p]
    out = {}
    for sc_name in ("micro", "rhythm", "harmony", "form", "all"):
        X = np.vstack([np.stack([d[sc_name] for d in R_f]), np.stack([d[sc_name] for d in G_f])])
        y = np.array([1] * len(R_f) + [0] * len(G_f))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc.fit_transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        out[sc_name] = bootstrap_auc_ci(y, oof, seed=seed)
    return out


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 400, seed: int = 42) -> dict:
    """Computes AUROC, bootstrap 95% CI, and approximate statistical power to detect ΔAUROC=0.10."""
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    se = float(np.std(boots)) + 1e-6
    # Approximate two-sided power to detect a 0.10 AUROC shift at alpha=0.05 (z_crit = 1.96)
    z_eff = 0.10 / se
    power = float(0.5 * (1.0 + math.erf((z_eff - 1.96) / math.sqrt(2.0))))
    return dict(auc=round(auc, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), se=round(se, 4), power_d010=round(power, 3))


# ==============================================================================
# 4. DELIBERATELY DEFECTIVE GENERATORS (SENSITIVITY CONTROLS!)
# ==============================================================================
def make_defective_controls(real_passages: List[dict], seed: int = 777) -> Dict[str, List[dict]]:
    """Constructs 3 deliberately defective generators to prove fresh discriminators have high power."""
    rng = np.random.default_rng(seed)

    # Defective 1: Shuffled Rhythm (authentic melody + harmony, destroyed duration sequence)
    def1 = []
    for p in real_passages:
        q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        q["dur_q"] = rng.permutation(q["dur_q"])
        def1.append(q)

    # Defective 2: Destroyed Phrase/Bar Order (shuffles 16-note windows across random passages!)
    def2 = []
    L = len(real_passages[0]["iv"])
    for _ in range(len(real_passages)):
        chunks = []
        for s in range(0, L, 16):
            src = real_passages[int(rng.integers(0, len(real_passages)))]
            chunks.append({k: src[k][s:s + 16].copy() for k in ("iv", "pc", "midi", "dur_q", "beat_q", "harm", "bass_pc", "bar_idx")})
        merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        merged["composer"] = real_passages[0]["composer"]
        merged["work_id"] = "def2_shuffled_phrases"
        merged["movement_id"] = "def2"
        def2.append(merged)

    # Defective 3: Destroyed Harmony (authentic melody + rhythm, permuted harmonic progression)
    def3 = []
    for p in real_passages:
        q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        q["harm"] = rng.permutation(q["harm"])
        def3.append(q)

    return {"def1_shuffled_rhythm": def1, "def2_destroyed_phrases": def2, "def3_destroyed_harmony": def3}
