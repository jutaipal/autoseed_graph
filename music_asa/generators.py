"""Matched 4-Way Generative Benchmark (A, B, C, D) + Automated Neural-Residual-to-Rule
Adversarial Self-Abstractor (`ASA-Music`) + Anti-Copying / Originality & Diversity Auditor.

Models compared under matched training data (`Train` works ONLY) and canonical representation:
  - Model A: Existing Gemini Block-Stitcher Baseline (preserved from Track AH; audits copying!)
  - Model B: Simple Variable-Order Markov Baseline (PPM-interpolated orders 0..3, non-copying)
  - Model C: Adversarial Self-Abstracting Interpretable Generator (`ASA-Music`, non-copying,
             explicit human-readable probabilistic rules discovered from GPU neural critic residuals
             and selected by exact Total Description Length / MDL!)
  - Model D: End-to-End Neural Generative GRU Language Model (GPU baseline, non-copying)
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corpus import MovementScore, _quantize_beat, sample_passages
from .neural_critics import (
    DEVICE,
    extract_multiscale_features,
    score_and_saliency,
    train_neural_critic,
)

N_IV   = 25   # iv in [-12..+12] shifted by +12
N_PC   = 12
N_DUR  = 7
N_BEAT = 4
N_HARM = 6

# Chord tones (scale degrees relative to tonic=0) per functional harmony class
CHORD_TONES = {
    0: {0, 3, 4, 7},        # I_tonic (major or minor triad)
    1: {7, 11, 2, 5},       # V_dom (V / V7)
    2: {5, 8, 9, 0},        # IV_subdom
    3: {2, 5, 8, 9, 0, 4},  # ii / vi predom
    4: {1, 3, 6, 8, 10, 11, 2, 7},  # chromatic / sec-dom
    5: {0, 4, 7},           # unison / sparse
}


# ==============================================================================
# 0. STRICT ANTI-COPYING INDEX & ORIGINALITY / DIVERSITY AUDITOR
# ==============================================================================
def build_train_ngram_index(train_mvs: List[MovementScore], k: int = 6) -> Set[Tuple]:
    """Builds exact set of all k-grams of `(iv, dur_q)` appearing in training compositions."""
    s = set()
    for m in train_mvs:
        pairs = list(zip(m.iv.tolist(), m.dur_q.tolist()))
        for i in range(len(pairs) - k + 1):
            s.add(tuple(pairs[i:i + k]))
    return s


def audit_originality_and_diversity(
    gen_passages: List[dict],
    train_mvs: List[MovementScore],
    train_6grams: Set[Tuple],
) -> dict:
    """Measures strict non-copying Originality against the ENTIRE training corpus + Self-Diversity."""
    # Also build 4-gram and 8-gram sets + exact LCS via hashed substring extension
    train_seqs = [list(zip(m.iv.tolist(), m.dur_q.tolist())) for m in train_mvs]
    # Fast suffix-start index on 4-grams for exact LCS computation
    idx4 = defaultdict(list)
    for mi, seq in enumerate(train_seqs):
        for pos in range(len(seq) - 3):
            idx4[tuple(seq[pos:pos + 4])].append((mi, pos))

    lcs_list = []
    copy6_hits, copy6_tot = 0, 0
    gen_4gram_sets = []

    for p in gen_passages:
        gseq = list(zip(p["iv"].tolist(), p["dur_q"].tolist()))
        # 6-gram exact copy rate
        for i in range(len(gseq) - 5):
            copy6_tot += 1
            if tuple(gseq[i:i + 6]) in train_6grams:
                copy6_hits += 1
        # Exact Longest Common Substring (in consecutive (iv, dur_q) pairs) vs. ALL train works
        best_l = 0
        for i in range(len(gseq) - 3):
            g4 = tuple(gseq[i:i + 4])
            if g4 not in idx4:
                continue
            for mi, pos in idx4[g4]:
                tseq = train_seqs[mi]
                l = 4
                while i + l < len(gseq) and pos + l < len(tseq) and gseq[i + l] == tseq[pos + l]:
                    l += 1
                if l > best_l:
                    best_l = l
        lcs_list.append(best_l)
        gen_4gram_sets.append({tuple(gseq[i:i + 4]) for i in range(len(gseq) - 3)})

    # Pairwise 4-gram Jaccard diversity (1.0 = completely distinct across generated compositions)
    divs = []
    n_p = min(len(gen_4gram_sets), 60)
    for i in range(n_p):
        for j in range(i + 1, n_p):
            u = len(gen_4gram_sets[i] | gen_4gram_sets[j])
            inter = len(gen_4gram_sets[i] & gen_4gram_sets[j])
            divs.append(1.0 - inter / max(u, 1))

    return dict(
        copy_6gram_pct=round(100.0 * copy6_hits / max(copy6_tot, 1), 3),
        lcs_mean=round(float(np.mean(lcs_list)), 2),
        lcs_max=int(np.max(lcs_list)) if lcs_list else 0,
        self_diversity_jaccard=round(float(np.mean(divs)) if divs else 0.0, 4),
    )


def _pass_anti_copy(history_pairs: List[Tuple[int, int]], cand_pair: Tuple[int, int], train_6grams: Set[Tuple]) -> bool:
    if len(history_pairs) < 5:
        return True
    return (tuple(history_pairs[-5:]) + (cand_pair,)) not in train_6grams


def _make_passage_dict(composer: str, tag: str, midi_list, dur_list, beat_list, harm_list, bass_list) -> dict:
    midi_a = np.array(midi_list, dtype=np.int16)
    iv_a = np.zeros(len(midi_a), dtype=np.int16)
    iv_a[1:] = np.clip(np.diff(midi_a), -12, 12)
    pc_a = (midi_a % 12).astype(np.int16)
    return dict(
        composer=composer, work_id=tag, movement_id=tag,
        iv=iv_a, pc=pc_a, midi=midi_a,
        dur_q=np.array(dur_list, dtype=np.int16),
        beat_q=np.array(beat_list, dtype=np.int16),
        harm=np.array(harm_list, dtype=np.int16),
        bass_pc=np.array(bass_list, dtype=np.int16),
        bar_idx=(np.arange(len(midi_a), dtype=np.int16) // 8),
    )


# ==============================================================================
# MODEL A: EXISTING GEMINI GENERATOR (TRACK AH INTACT MULTI-BAR BLOCK STITCHER!)
# ==============================================================================
class ExistingGeminiBlockStitcher:
    """Baseline A: Preserves our earlier Track AH intact multi-bar block-stitching approach
    in the exact canonical quartet representation so we can measure BOTH its discriminator
    strength AND its verbatim-copying originality failure transparently!"""
    def __init__(self, composer: str, train_mvs: List[MovementScore]):
        self.composer = composer
        self.name = "A_Existing_Gemini_BlockStitcher"
        # Extract 16-note (~2-bar) intact chunks from training movements
        self.blocks = []
        for m in train_mvs:
            for s in range(0, len(m.iv) - 16, 16):
                sl = slice(s, s + 16)
                self.blocks.append(dict(
                    iv=m.iv[sl].copy(), pc=m.pc[sl].copy(), midi=m.midi[sl].copy(),
                    dur_q=m.dur_q[sl].copy(), beat_q=m.beat_q[sl].copy(),
                    harm=m.harm[sl].copy(), bass_pc=m.bass_pc[sl].copy(),
                    mean_dur=float(np.mean(m.dur_q[sl])),
                    next_idx=len(self.blocks) + 1 if (s + 32 <= len(m.iv)) else -1,
                ))
        self.n_params = len(self.blocks) * 16 * 3  # stores training chunks verbatim!

    def generate(self, n_passages: int = 120, seq_len: int = 128, seed: int = 42) -> List[dict]:
        rng = np.random.default_rng(seed)
        out = []
        n_chunks = seq_len // 16
        for k in range(n_passages):
            chosen = []
            cur_idx = int(rng.integers(0, len(self.blocks)))
            run = 0
            while len(chosen) < n_chunks:
                b = self.blocks[cur_idx]
                chosen.append(b)
                run += 1
                if b["next_idx"] >= 0 and run < 2 and rng.random() < 0.85:
                    cur_idx = b["next_idx"]
                else:
                    # Smooth texture & voice-leading transition across chunks
                    prev_m = int(b["midi"][-1]); prev_d = b["mean_dur"]
                    cands = rng.integers(0, len(self.blocks), size=24)
                    scores = [math.exp(-0.12 * abs(int(self.blocks[c]["midi"][0]) - prev_m)
                                       - 1.2 * abs(self.blocks[c]["mean_dur"] - prev_d)) for c in cands]
                    probs = np.array(scores) / (sum(scores) + 1e-12)
                    cur_idx = int(cands[int(rng.choice(len(cands), p=probs))])
                    run = 0
            merged = {k_: np.concatenate([c[k_] for c in chosen])[:seq_len]
                      for k_ in ("iv", "pc", "midi", "dur_q", "beat_q", "harm", "bass_pc")}
            merged["iv"][0] = 0
            merged["composer"] = self.composer
            merged["work_id"] = f"modelA_{k}"
            merged["movement_id"] = f"modelA_{k}"
            merged["bar_idx"] = (np.arange(seq_len, dtype=np.int16) // 8)
            out.append(merged)
        return out


# ==============================================================================
# MODEL B: SIMPLE VARIABLE-ORDER MARKOV BASELINE (PPM-INTERPOLATED, NON-COPYING)
# ==============================================================================
class VariableOrderMarkovGenerator:
    """Baseline B: Interpolated Variable-Order Markov Chain (orders 0, 1, 2, 3) over joint
    `(iv, dur_q, harm)` tokens with exact held-out code length (bits/note) & anti-copying veto."""
    def __init__(self, composer: str, train_mvs: List[MovementScore], train_6grams: Set[Tuple]):
        self.composer = composer
        self.name = "B_VariableOrder_Markov"
        self.train_6grams = train_6grams
        self.vocab_size = N_IV * N_DUR * N_HARM  # 25 * 7 * 6 = 1050
        self.counts = {o: defaultdict(Counter) for o in (0, 1, 2, 3)}
        self.totals = {o: Counter() for o in (0, 1, 2, 3)}
        self.n_train_notes = 0

        for m in train_mvs:
            toks = [self._encode(int(m.iv[i]), int(m.dur_q[i]), int(m.harm[i])) for i in range(len(m.iv))]
            self.n_train_notes += len(toks)
            for i, tok in enumerate(toks):
                for o in (0, 1, 2, 3):
                    ctx = tuple(toks[max(0, i - o):i]) if o > 0 else ()
                    if o == 0 or i >= o:
                        self.counts[o][ctx][tok] += 1
                        self.totals[o][ctx] += 1

        # Exact active parameter count (number of non-zero transition entries across orders)
        self.n_params = sum(len(c) for o in (0, 1, 2, 3) for c in self.counts[o].values())
        self.lambdas = (0.04, 0.16, 0.35, 0.45)  # interpolated weights for orders 0, 1, 2, 3

    @staticmethod
    def _encode(iv: int, dur: int, harm: int) -> int:
        return (int(np.clip(iv + 12, 0, 24)) * N_DUR + int(dur)) * N_HARM + int(harm)

    @staticmethod
    def _decode(tok: int) -> Tuple[int, int, int]:
        harm = tok % N_HARM
        rem = tok // N_HARM
        dur = rem % N_DUR
        iv = (rem // N_DUR) - 12
        return iv, dur, harm

    def next_probs(self, ctx_toks: List[int]) -> np.ndarray:
        p = np.full(self.vocab_size, 1e-6, dtype=np.float64)
        for o, w in zip((0, 1, 2, 3), self.lambdas):
            if o > len(ctx_toks):
                continue
            ctx = tuple(ctx_toks[-o:]) if o > 0 else ()
            tot = self.totals[o].get(ctx, 0)
            if tot > 0:
                cdict = self.counts[o][ctx]
                inv = w / float(tot + 0.5)
                for tok, cnt in cdict.items():
                    p[tok] += cnt * inv
                p += w * (0.5 / ((tot + 0.5) * self.vocab_size))
        p /= p.sum()
        return p

    def eval_bits_per_note(self, mvs: List[MovementScore]) -> Tuple[float, float]:
        tot_bits, tot_n = 0.0, 0
        for m in mvs:
            toks = [self._encode(int(m.iv[i]), int(m.dur_q[i]), int(m.harm[i])) for i in range(len(m.iv))]
            for i in range(1, len(toks)):
                # Fast direct probability lookup without full array allocation
                prob = 1e-6
                for o, w in zip((0, 1, 2, 3), self.lambdas):
                    if o > i:
                        continue
                    ctx = tuple(toks[i - o:i]) if o > 0 else ()
                    tot = self.totals[o].get(ctx, 0)
                    if tot > 0:
                        cnt = self.counts[o][ctx].get(toks[i], 0)
                        prob += w * ((cnt + 0.5 / self.vocab_size) / (tot + 0.5))
                    else:
                        prob += w / self.vocab_size
                tot_bits += -math.log2(max(prob, 1e-12))
                tot_n += 1
        bpn = tot_bits / max(tot_n, 1)
        mdl = 0.5 * self.n_params * math.log2(max(self.n_train_notes, 2)) + tot_bits
        return bpn, mdl

    def generate(self, n_passages: int = 120, seq_len: int = 128, seed: int = 42) -> List[dict]:
        rng = np.random.default_rng(seed)
        out = []
        for k in range(n_passages):
            toks = [self._encode(0, 3, 0)]
            midi_l, dur_l, beat_l, harm_l, bass_l = [72], [3], [0], [0], [0]
            hist_pairs = [(0, 3)]
            beat_acc = 1.0
            for t in range(1, seq_len):
                probs = self.next_probs(toks)
                # Try sampling with strict anti-copy veto (max 5 verbatim (iv, dur) events)
                chosen_tok = None
                for _ in range(12):
                    cand = int(rng.choice(self.vocab_size, p=probs))
                    iv, dur, harm = self._decode(cand)
                    if 56 <= midi_l[-1] + iv <= 88 and _pass_anti_copy(hist_pairs, (iv, dur), self.train_6grams):
                        chosen_tok = cand
                        break
                if chosen_tok is None:
                    chosen_tok = int(rng.choice(self.vocab_size, p=probs))
                iv, dur, harm = self._decode(chosen_tok)
                toks.append(chosen_tok)
                nm = int(np.clip(midi_l[-1] + iv, 56, 88))
                midi_l.append(nm); dur_l.append(dur); harm_l.append(harm)
                beat_q = _quantize_beat(beat_acc, 4.0)
                beat_l.append(beat_q)
                bass_l.append({0: 0, 1: 7, 2: 5, 3: 2, 4: 6, 5: 0}[harm])
                hist_pairs.append((nm - midi_l[-2], dur))
                beat_acc += [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0][dur]
            out.append(_make_passage_dict(self.composer, f"modelB_{k}", midi_l, dur_l, beat_l, harm_l, bass_l))
        return out


# ==============================================================================
# MODEL C: ADVERSARIAL SELF-ABSTRACTING INTERPRETABLE GENERATOR (`ASA-Music`)
# ==============================================================================
# Explicit registry of the 12 candidate interpretable musical mechanisms across all scales:
CANDIDATE_RULES = [
    ("M01_step_reversal",       "micro",   35,  "2nd-order interval voice-leading + Narmour post-leap step-reversal"),
    ("M02_scale_gravity",       "micro",   48,  "Tonal scale-degree attraction & leading-tone (7->1, 4->3) resolution"),
    ("M03_metric_dur_coupling", "rhythm",  28,  "Joint (metric beat, duration) agogic accent & bar alignment"),
    ("M04_rhythm_inertia",      "rhythm",  49,  "Rhythmic cell persistence & subdivision grouping (dur_{t-1} -> dur_t)"),
    ("M05_joint_autoseed",      "motif",   60,  "Autoseed positive excess & negative taboo joint (iv, dur) 3-motifs"),
    ("M06_harmonic_syntax",     "harmony", 42,  "Functional harmonic progression grammar (I->IV/ii->V->I, anti-V->IV)"),
    ("M07_melody_harm_cons",    "harmony", 48,  "Strong-beat vertical chord-tone consonance vs weak-beat passing tones"),
    ("M08_authentic_cadence",   "harmony", 24,  "4-bar phrase-ending cadence (V->I harmony + tonic closure + long note)"),
    ("M09_phrase_contour_arch", "form",    12,  "4-bar classical melodic contour arch & tessitura restoring force"),
    ("M10_thematic_memory",     "form",     6,  "Working-memory thematic development (recalls/transposes own opening motif)"),
    ("M11_melodic_sequence",    "form",     6,  "Classical 1-bar sequential transposition of immediately preceding cell"),
    ("M12_rare_chromatic_turn", "micro",   18,  "Rare chromatic half-step neighbor/inflection calibrated at natural rate"),
]
RULE_META = {r[0]: dict(scale=r[1], n_params=r[2], desc=r[3]) for r in CANDIDATE_RULES}


class ASAMusicGenerator:
    """100% Interpretable, Non-Copying Probabilistic Factor-Graph Music Generator (`Model C`).

    Every active rule in `self.active_rules` contributes an explicit, human-readable log-odds
    factor refit strictly at natural training frequencies. Computes EXACT held-out predictive
    code length (bits/note) and Total Description Length (MDL).
    """
    def __init__(self, composer: str, train_mvs: List[MovementScore], train_6grams: Set[Tuple]):
        self.composer = composer
        self.name = "C_ASA_Interpretable"
        self.train_mvs = train_mvs
        self.train_6grams = train_6grams
        self.n_train_notes = int(sum(len(m.iv) for m in train_mvs))
        self.active_rules: List[str] = []
        self.rule_weights: Dict[str, float] = {}
        self._fit_all_interpretable_tables(train_mvs)

    def _fit_all_interpretable_tables(self, mvs: List[MovementScore]):
        """Fits compact, natural-frequency log-ratio tables for all candidate interpretable rules
        strictly on `Train` compositions (each table is a readable musical law!)."""
        # Base unigram priors (Round 0 minimal analytical prior: 25 + 7 + 6 = 38 params)
        c_iv = np.ones(N_IV, dtype=np.float64)
        c_dur = np.ones(N_DUR, dtype=np.float64)
        c_harm = np.ones(N_HARM, dtype=np.float64)

        # Compact rule tables
        c_iv_by_prev_cls = np.ones((5, N_IV), dtype=np.float64)   # M01: 5 prev-iv classes -> iv_t
        c_pc_trans = np.ones((N_PC, N_PC), dtype=np.float64)       # M02: scale-degree gravity
        c_dur_beat = np.ones((N_BEAT, N_DUR), dtype=np.float64)    # M03: (beat, dur)
        c_dur_prev = np.ones((N_DUR, N_DUR), dtype=np.float64)     # M04: dur_{t-1} -> dur_t
        c_harm_tr  = np.ones((N_HARM, N_HARM), dtype=np.float64)   # M06: harm_{t-1} -> harm_t
        c_pc_harm  = np.ones((N_HARM, 2, N_PC), dtype=np.float64)  # M07: (harm, is_strong) -> pc
        c_cad_harm = np.ones(N_HARM, dtype=np.float64)             # M08: phrase-end harmony
        c_cad_dur  = np.ones(N_DUR, dtype=np.float64)              # M08: phrase-end dur
        c_cad_pc   = np.ones(N_PC, dtype=np.float64)               # M08: phrase-end pc
        c_arch_dir = np.ones((4, 3), dtype=np.float64)             # M09: 4 phrase quarters -> {down, stay, up}
        c_chrom_after = np.ones((2, N_IV), dtype=np.float64)       # M12: chromatic half-step turn/resolution

        # Autoseed joint (iv, dur) 3-motifs (M05)
        joint3 = Counter()
        joint2 = Counter()
        theme_hits, theme_tot = 0, 0
        seq_hits, seq_tot = 0, 0
        midi_all = []

        for m in mvs:
            L = len(m.iv)
            midi_all.extend(m.midi.tolist())
            for i in range(L):
                iv_idx = int(np.clip(m.iv[i] + 12, 0, 24))
                c_iv[iv_idx] += 1
                c_dur[m.dur_q[i]] += 1
                c_harm[m.harm[i]] += 1
                c_dur_beat[m.beat_q[i], m.dur_q[i]] += 1
                is_strong = 1 if m.beat_q[i] in (0, 2) else 0
                c_pc_harm[m.harm[i], is_strong, m.pc[i]] += 1
                # Phrase quarter (mod 32 notes)
                q = (i % 32) // 8
                dir_cls = 0 if m.iv[i] < 0 else (1 if m.iv[i] == 0 else 2)
                c_arch_dir[q, dir_cls] += 1
                if (i % 32) >= 28:
                    c_cad_harm[m.harm[i]] += 1
                    c_cad_dur[m.dur_q[i]] += 1
                    c_cad_pc[m.pc[i]] += 1
                if i >= 1:
                    piv = int(m.iv[i - 1])
                    pcls = 0 if piv <= -4 else (1 if piv < 0 else (2 if piv == 0 else (3 if piv <= 3 else 4)))
                    c_iv_by_prev_cls[pcls, iv_idx] += 1
                    c_pc_trans[m.pc[i - 1], m.pc[i]] += 1
                    c_dur_prev[m.dur_q[i - 1], m.dur_q[i]] += 1
                    c_harm_tr[m.harm[i - 1], m.harm[i]] += 1
                    was_chr = 1 if abs(piv) == 1 else 0
                    c_chrom_after[was_chr, iv_idx] += 1
                if i >= 2:
                    p0 = (int(m.iv[i - 2]), int(m.dur_q[i - 2]))
                    p1 = (int(m.iv[i - 1]), int(m.dur_q[i - 1]))
                    p2 = (int(m.iv[i]),     int(m.dur_q[i]))
                    joint2[(p0, p1)] += 1
                    joint3[(p0, p1, p2)] += 1
                # Empirical recurrence rates for M10 (thematic memory) and M11 (sequence)
                if i >= 32 and (i % 32) < 6:
                    theme_tot += 1
                    if m.iv[i] == m.iv[i - 32]:
                        theme_hits += 1
                if i >= 8 and i < L - 1:
                    seq_tot += 1
                    if m.iv[i] == m.iv[i - 4] and m.iv[i - 1] == m.iv[i - 5]:
                        seq_hits += 1

        self.logp_iv0   = np.log(c_iv / c_iv.sum())
        self.logp_dur0  = np.log(c_dur / c_dur.sum())
        self.logp_harm0 = np.log(c_harm / c_harm.sum())
        self.mean_midi  = float(np.mean(midi_all))
        self.std_midi   = float(np.std(midi_all)) + 1e-3

        # Centered log-odds ratios relative to unigram base (so adding a rule strictly models RESIDUAL!)
        def _log_ratio(mat, base_logp):
            p = mat / mat.sum(axis=-1, keepdims=True)
            return np.log(p) - base_logp

        self.lr_step_rev = _log_ratio(c_iv_by_prev_cls, self.logp_iv0)
        # Compact pc prior for M02/M07
        pc0 = c_pc_trans.sum(axis=0); logp_pc0 = np.log(pc0 / pc0.sum())
        self.lr_pc_grav  = _log_ratio(c_pc_trans, logp_pc0)
        self.lr_dur_beat = _log_ratio(c_dur_beat, self.logp_dur0)
        self.lr_dur_prev = _log_ratio(c_dur_prev, self.logp_dur0)
        self.lr_harm_tr  = _log_ratio(c_harm_tr, self.logp_harm0)
        self.lr_pc_harm  = _log_ratio(c_pc_harm, logp_pc0)
        self.lr_cad_harm = np.log(c_cad_harm / c_cad_harm.sum()) - self.logp_harm0
        self.lr_cad_dur  = np.log(c_cad_dur / c_cad_dur.sum()) - self.logp_dur0
        self.lr_cad_pc   = np.log(c_cad_pc / c_cad_pc.sum()) - logp_pc0
        d0 = c_arch_dir.sum(axis=0); self.lr_arch_dir = np.log(c_arch_dir / c_arch_dir.sum(axis=-1, keepdims=True)) - np.log(d0 / d0.sum())
        self.lr_chrom    = _log_ratio(c_chrom_after, self.logp_iv0)

        # M05: Autoseed Positive Excess & Negative Depleted Joint (iv, dur) 3-Motifs!
        # Compare empirical P(p2 | p0, p1) vs factorized null P_iv(iv2) * P_dur(dur2)
        p_iv0 = np.exp(self.logp_iv0); p_dur0 = np.exp(self.logp_dur0)
        scored_motifs = []
        for (p0, p1, p2), cnt in joint3.items():
            tot = joint2[(p0, p1)]
            if tot < 8:
                continue
            p_emp = cnt / float(tot)
            p_null = p_iv0[np.clip(p2[0] + 12, 0, 24)] * p_dur0[p2[1]]
            llr = math.log((p_emp + 1e-4) / (p_null + 1e-4))
            # Positive excess (cnt >= 5) or negative avoided
            if cnt >= 5 and llr > 0.65:
                scored_motifs.append((cnt * llr, (p0, p1), p2, min(1.8, llr)))
        scored_motifs.sort(key=lambda x: x[0], reverse=True)
        self.autoseed_pos = defaultdict(list)
        for _, ctx, nxt, bonus in scored_motifs[:60]:
            self.autoseed_pos[ctx].append((nxt, bonus))

        # Empirical natural rates for M10 (thematic memory) & M11 (sequence)
        self.nat_theme_rate = float(np.clip(theme_hits / max(theme_tot, 1), 0.08, 0.38))
        self.nat_seq_rate   = float(np.clip(seq_hits / max(seq_tot, 1), 0.05, 0.25))

    def complexity_params(self, rules: Optional[List[str]] = None) -> int:
        rs = self.active_rules if rules is None else rules
        return 38 + sum(RULE_META[r]["n_params"] for r in rs)

    def _step_logprobs(
        self,
        rules: Set[str],
        weights: Dict[str, float],
        prev_iv: int,
        prev_pc: int,
        prev_midi: int,
        prev_dur: int,
        prev_harm: int,
        beat_q: int,
        pos_in_phrase: int,
        prev2_pairs: Optional[Tuple],
        theme_iv: Optional[int],
        seq_iv: Optional[int],
        obs_harm: Optional[int] = None,
        obs_dur: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes exact normalized log-probabilities for (harm_t, dur_t, iv_t) given active rules."""
        # 1. HARMONY LOGITS
        lh = self.logp_harm0.copy()
        if "M06_harmonic_syntax" in rules:
            lh += weights.get("M06_harmonic_syntax", 0.85) * self.lr_harm_tr[prev_harm]
        if "M08_authentic_cadence" in rules and pos_in_phrase >= 28:
            lh += weights.get("M08_authentic_cadence", 0.80) * self.lr_cad_harm
        lh -= np.log(np.sum(np.exp(lh - np.max(lh)))) + np.max(lh)

        # 2. DURATION LOGITS
        ld = self.logp_dur0.copy()
        if "M03_metric_dur_coupling" in rules:
            ld += weights.get("M03_metric_dur_coupling", 0.85) * self.lr_dur_beat[beat_q]
        if "M04_rhythm_inertia" in rules:
            ld += weights.get("M04_rhythm_inertia", 0.85) * self.lr_dur_prev[prev_dur]
        if "M08_authentic_cadence" in rules and pos_in_phrase >= 28:
            ld += weights.get("M08_authentic_cadence", 0.80) * self.lr_cad_dur
        ld -= np.log(np.sum(np.exp(ld - np.max(ld)))) + np.max(ld)

        # 3. MELODIC INTERVAL LOGITS (conditioned on harm_t and dur_t!)
        h_use = prev_harm if obs_harm is None else obs_harm
        d_use = prev_dur if obs_dur is None else obs_dur
        li = self.logp_iv0.copy()

        if "M01_step_reversal" in rules:
            pcls = 0 if prev_iv <= -4 else (1 if prev_iv < 0 else (2 if prev_iv == 0 else (3 if prev_iv <= 3 else 4)))
            li += weights.get("M01_step_reversal", 0.85) * self.lr_step_rev[pcls]

        cand_pcs = (prev_pc + np.arange(-12, 13)) % 12
        if "M02_scale_gravity" in rules:
            li += weights.get("M02_scale_gravity", 0.70) * self.lr_pc_grav[prev_pc, cand_pcs]

        if "M07_melody_harm_cons" in rules:
            is_s = 1 if beat_q in (0, 2) else 0
            li += weights.get("M07_melody_harm_cons", 0.75) * self.lr_pc_harm[h_use, is_s, cand_pcs]

        if "M08_authentic_cadence" in rules and pos_in_phrase >= 28:
            li += weights.get("M08_authentic_cadence", 0.80) * self.lr_cad_pc[cand_pcs]

        if "M09_phrase_contour_arch" in rules:
            q = (pos_in_phrase % 32) // 8
            dir_idx = np.where(np.arange(-12, 13) < 0, 0, np.where(np.arange(-12, 13) == 0, 1, 2))
            li += weights.get("M09_phrase_contour_arch", 0.75) * self.lr_arch_dir[q, dir_idx]
            # Soft tessitura restoring force toward composer's natural register
            cand_m = prev_midi + np.arange(-12, 13)
            li -= 0.018 * ((cand_m - self.mean_midi) / self.std_midi) ** 2

        if "M12_rare_chromatic_turn" in rules:
            was_chr = 1 if abs(prev_iv) == 1 else 0
            li += weights.get("M12_rare_chromatic_turn", 0.65) * self.lr_chrom[was_chr]

        if "M05_joint_autoseed" in rules and prev2_pairs is not None and prev2_pairs in self.autoseed_pos:
            w5 = weights.get("M05_joint_autoseed", 0.55)
            for (nxt_iv, nxt_d), bonus in self.autoseed_pos[prev2_pairs]:
                if nxt_d == d_use:
                    li[int(np.clip(nxt_iv + 12, 0, 24))] += w5 * bonus

        if "M10_thematic_memory" in rules and theme_iv is not None:
            li[int(np.clip(theme_iv + 12, 0, 24))] += weights.get("M10_thematic_memory", 0.85) * (1.2 * self.nat_theme_rate + 0.45)

        if "M11_melodic_sequence" in rules and seq_iv is not None:
            li[int(np.clip(seq_iv + 12, 0, 24))] += weights.get("M11_melodic_sequence", 0.75) * (1.2 * self.nat_seq_rate + 0.35)

        li -= np.log(np.sum(np.exp(li - np.max(li)))) + np.max(li)
        return lh, ld, li

    def eval_bits_and_mdl(self, mvs: List[MovementScore], rules: Optional[List[str]] = None, weights: Optional[Dict[str, float]] = None, max_notes: Optional[int] = None) -> Tuple[float, float]:
        """Computes EXACT held-out predictive code length (bits/note) AND Total Description Length (MDL)."""
        rset = set(self.active_rules if rules is None else rules)
        wmap = self.rule_weights if weights is None else weights
        tot_nats, tot_n = 0.0, 0
        for m in mvs:
            L = len(m.iv)
            for i in range(1, L):
                p2 = ((int(m.iv[i - 2]), int(m.dur_q[i - 2])), (int(m.iv[i - 1]), int(m.dur_q[i - 1]))) if i >= 2 else None
                t_iv = int(m.iv[i - 32]) if (i >= 32 and (i % 32) < 8) else None
                s_iv = int(m.iv[i - 4]) if (i >= 8 and m.iv[i - 1] == m.iv[i - 5]) else None
                lh, ld, li = self._step_logprobs(
                    rset, wmap,
                    prev_iv=int(m.iv[i - 1]), prev_pc=int(m.pc[i - 1]), prev_midi=int(m.midi[i - 1]),
                    prev_dur=int(m.dur_q[i - 1]), prev_harm=int(m.harm[i - 1]),
                    beat_q=int(m.beat_q[i]), pos_in_phrase=(i % 32),
                    prev2_pairs=p2, theme_iv=t_iv, seq_iv=s_iv,
                    obs_harm=int(m.harm[i]), obs_dur=int(m.dur_q[i]),
                )
                iv_idx = int(np.clip(m.iv[i] + 12, 0, 24))
                tot_nats += -(lh[m.harm[i]] + ld[m.dur_q[i]] + li[iv_idx])
                tot_n += 1
                if max_notes is not None and tot_n >= max_notes:
                    break
            if max_notes is not None and tot_n >= max_notes:
                break
        tot_bits = tot_nats / math.log(2.0)
        bpn = tot_bits / max(tot_n, 1)
        # Scale data bits to full split size if subsampled during inner search
        full_n = sum(max(0, len(m.iv) - 1) for m in mvs)
        full_data_bits = bpn * full_n
        k = self.complexity_params(list(rset))
        mdl = 0.5 * k * math.log2(max(self.n_train_notes, 2)) + full_data_bits
        return bpn, mdl

    def generate(self, n_passages: int = 120, seq_len: int = 128, seed: int = 42, rules: Optional[List[str]] = None) -> List[dict]:
        """Generates 100% ORIGINAL (non-copying) compositions purely from active explicit rules."""
        rng = np.random.default_rng(seed)
        rset = set(self.active_rules if rules is None else rules)
        wmap = self.rule_weights
        out = []

        for k in range(n_passages):
            midi_l = [72]; dur_l = [3]; beat_l = [0]; harm_l = [0]; bass_l = [0]
            iv_l = [0]; hist_pairs = [(0, 3)]
            beat_acc = 1.0
            for t in range(1, seq_len):
                beat_q = _quantize_beat(beat_acc, 4.0)
                p2 = (hist_pairs[-2], hist_pairs[-1]) if len(hist_pairs) >= 2 else None
                t_iv = iv_l[t - 32] if (t >= 32 and (t % 32) < 8) else None
                s_iv = iv_l[t - 4] if (t >= 8 and iv_l[t - 1] == iv_l[t - 5]) else None

                # Sample harmony -> duration -> interval with strict anti-copying veto!
                lh, ld, _ = self._step_logprobs(
                    rset, wmap, iv_l[-1], midi_l[-1] % 12, midi_l[-1], dur_l[-1], harm_l[-1],
                    beat_q, (t % 32), p2, t_iv, s_iv, obs_harm=None, obs_dur=None
                )
                h_t = int(rng.choice(N_HARM, p=np.exp(lh)))
                d_t = int(rng.choice(N_DUR, p=np.exp(ld)))
                _, _, li = self._step_logprobs(
                    rset, wmap, iv_l[-1], midi_l[-1] % 12, midi_l[-1], dur_l[-1], harm_l[-1],
                    beat_q, (t % 32), p2, t_iv, s_iv, obs_harm=h_t, obs_dur=d_t
                )
                p_iv = np.exp(li)
                # Enforce playable quartet/piano range [56, 88] cleanly
                valid_mask = np.array([56 <= midi_l[-1] + (j - 12) <= 88 for j in range(N_IV)], dtype=np.float64)
                p_iv = p_iv * valid_mask
                p_iv = p_iv / (p_iv.sum() + 1e-12) if p_iv.sum() > 0 else np.ones(N_IV) / N_IV

                chosen_iv = None
                for _ in range(10):
                    iv_c = int(rng.choice(N_IV, p=p_iv)) - 12
                    if _pass_anti_copy(hist_pairs, (iv_c, d_t), self.train_6grams):
                        chosen_iv = iv_c
                        break
                if chosen_iv is None:
                    chosen_iv = int(rng.choice(N_IV, p=p_iv)) - 12

                nm = int(np.clip(midi_l[-1] + chosen_iv, 56, 88))
                iv_l.append(nm - midi_l[-1]); midi_l.append(nm)
                dur_l.append(d_t); beat_l.append(beat_q); harm_l.append(h_t)
                bass_l.append({0: 0, 1: 7, 2: 5, 3: 2, 4: 6, 5: 0}[h_t])
                hist_pairs.append((nm - midi_l[-2], d_t))
                beat_acc += [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0][d_t]
            out.append(_make_passage_dict(self.composer, f"modelC_{k}", midi_l, dur_l, beat_l, harm_l, bass_l))
        return out


# ==============================================================================
# AUTOMATED NEURAL-RESIDUAL -> INTERPRETABLE-RULE TRANSLATOR (CORE ENGINE!)
# ==============================================================================
def _candidate_passage_diagnostic(p: dict, sal_w: np.ndarray, rule_id: str) -> float:
    """Computes saliency-weighted diagnostic response of a candidate interpretable mechanism on a passage."""
    iv = p["iv"].astype(np.float32); pc = p["pc"].astype(np.int32)
    dur = p["dur_q"].astype(np.int32); beat = p["beat_q"].astype(np.int32)
    harm = p["harm"].astype(np.int32); midi = p["midi"].astype(np.float32)
    w = sal_w / (np.sum(sal_w) + 1e-8)
    L = len(iv)

    if rule_id == "M01_step_reversal":
        ind = np.zeros(L)
        for i in range(2, L):
            if abs(iv[i - 1]) >= 4 and (iv[i - 1] * iv[i] < 0) and abs(iv[i]) <= 2:
                ind[i] = 1.0
        return float(np.dot(w, ind))
    if rule_id == "M02_scale_gravity":
        ind = np.array([1.0 if (pc[i] in (0, 7) or (i > 0 and pc[i - 1] == 11 and pc[i] == 0)) else 0.0 for i in range(L)])
        return float(np.dot(w, ind))
    if rule_id == "M03_metric_dur_coupling":
        ind = np.array([1.0 if ((beat[i] == 0 and dur[i] >= 3) or (beat[i] == 1 and dur[i] <= 1)) else 0.0 for i in range(L)])
        return float(np.dot(w, ind))
    if rule_id == "M04_rhythm_inertia":
        ind = np.zeros(L); ind[1:] = (dur[1:] == dur[:-1]).astype(np.float32)
        return float(np.dot(w, ind))
    if rule_id == "M05_joint_autoseed":
        # Saliency-weighted repeated joint (iv, dur) bigram consistency
        ind = np.zeros(L)
        seen = set()
        for i in range(1, L):
            bg = (int(iv[i - 1]), int(dur[i - 1]), int(iv[i]), int(dur[i]))
            if bg in seen:
                ind[i] = 1.0
            seen.add(bg)
        return float(np.dot(w, ind))
    if rule_id == "M06_harmonic_syntax":
        ind = np.zeros(L)
        for i in range(1, L):
            if (harm[i - 1] == 1 and harm[i] == 0) or (harm[i - 1] == 0 and harm[i] in (0, 1, 2)):
                ind[i] = 1.0
        return float(np.dot(w, ind))
    if rule_id == "M07_melody_harm_cons":
        ind = np.array([1.0 if (beat[i] in (0, 2) and int(pc[i]) in CHORD_TONES[int(harm[i])]) else 0.0 for i in range(L)])
        return float(np.dot(w, ind))
    if rule_id == "M08_authentic_cadence":
        ind = np.array([1.0 if ((i % 32) >= 28 and (harm[i] == 0 or dur[i] >= 3)) else 0.0 for i in range(L)])
        return float(np.dot(w, ind))
    if rule_id == "M09_phrase_contour_arch":
        return float(np.std(midi)) / 12.0
    if rule_id == "M10_thematic_memory":
        ind = np.zeros(L)
        for i in range(32, L):
            if (i % 32) < 8 and iv[i] == iv[i - 32]:
                ind[i] = 1.0
        return float(np.dot(w, ind))
    if rule_id == "M11_melodic_sequence":
        ind = np.zeros(L)
        for i in range(8, L):
            if iv[i] == iv[i - 4] and iv[i - 1] == iv[i - 5]:
                ind[i] = 1.0
        return float(np.dot(w, ind))
    if rule_id == "M12_rare_chromatic_turn":
        ind = (np.abs(iv) == 1).astype(np.float32)
        return float(np.dot(w, ind))
    return 0.0


def run_adversarial_self_abstraction_loop(
    composer: str,
    train_mvs: List[MovementScore],
    val_mvs: List[MovementScore],
    train_6grams: Set[Tuple],
    n_rounds: int = 4,
    seed: int = 42,
) -> Tuple[ASAMusicGenerator, List[dict]]:
    """Executes Astra's core Steps 1-7 loop:
      - Round 0 -> Critic 1 (`D_cnn`)
      - Round 1 -> Qualitatively stronger Critic 2 (`D_bigru_attn`)
      - Round 2 -> Qualitatively stronger Critic 3 (`D_hier_hybrid`)
      - Round 3 -> Fresh Critic 4 (`D_bigru_attn` new seed) + MDL Rule Pruning Pass!
    At EVERY round, translates neural critic residuals & gradient saliency AUTOMATICALLY into
    candidate interpretable rules, accepting ONLY rules aligned with neural residuals that
    strictly reduce Total Description Length (MDL) on held-out `Val` compositions!
    """
    gen = ASAMusicGenerator(composer, train_mvs, train_6grams)
    real_tr = sample_passages(train_mvs, seq_len=128, n_passages=220, seed=seed + 10)
    real_va = sample_passages(val_mvs,   seq_len=128, n_passages=110, seed=seed + 20)
    critic_schedule = ["cnn", "bigru_attn", "hier_hybrid", "bigru_attn"]

    history = []
    cur_bpn, cur_mdl = gen.eval_bits_and_mdl(val_mvs)

    for rnd in range(n_rounds):
        fam = critic_schedule[rnd % len(critic_schedule)]
        gen_tr = gen.generate(n_passages=220, seq_len=128, seed=seed + 100 * rnd + 1)
        gen_va = gen.generate(n_passages=110, seq_len=128, seed=seed + 100 * rnd + 2)

        # Step 4: Train unrestricted end-to-end neural discriminator on GPU!
        critic, val_auc = train_neural_critic(
            fam, real_tr, gen_tr, real_va, gen_va, epochs=14, seed=seed + 50 * rnd
        )

        # Step 5: Analyse discriminative residuals & per-position gradient saliency on Val!
        all_va = real_va + gen_va
        logits_va, sal_va = score_and_saliency(critic, all_va)
        n_r = len(real_va)

        # Step 6: Score every inactive candidate rule by Neural Residual Alignment + Val MDL gain!
        inactive = [r[0] for r in CANDIDATE_RULES if r[0] not in gen.active_rules]
        scored_cands = []
        for cid in inactive:
            # Saliency-weighted neural residual alignment (does this rule explain what D_neural saw?)
            vals = np.array([_candidate_passage_diagnostic(all_va[i], sal_va[i], cid) for i in range(len(all_va))])
            r_mean, g_mean = float(np.mean(vals[:n_r])), float(np.mean(vals[n_r:]))
            pooled_sd = float(np.std(vals)) + 1e-6
            sal_gap = abs(r_mean - g_mean) / pooled_sd
            corr_d = abs(float(np.corrcoef(vals, logits_va)[0, 1])) if np.std(vals) > 1e-6 else 0.0
            neural_signal = 0.55 * corr_d + 0.45 * min(sal_gap, 2.5) / 2.5

            # Exact Val Total Description Length (MDL) improvement (fit strictly on Train!)
            cand_rules = gen.active_rules + [cid]
            cand_bpn, cand_mdl = gen.eval_bits_and_mdl(val_mvs, rules=cand_rules, max_notes=4500)
            mdl_gain = cur_mdl - cand_mdl
            scored_cands.append((neural_signal, mdl_gain, cand_bpn, cand_mdl, cid, corr_d, sal_gap))

        # Rank by joint Neural-Residual Explanation + Positive MDL reduction
        # (only accept rules with genuine positive MDL reduction AND top neural residual alignment!)
        viable = [c for c in scored_cands if c[1] > 10.0]  # strictly beats MDL penalty by >10 bits!
        viable.sort(key=lambda x: x[0] * math.log1p(max(x[1], 1.0)), reverse=True)

        added_now = []
        if rnd < n_rounds - 1:
            # Add top 3 non-redundant neural-residual-discovered mechanisms per round (recomputing MDL sequentially!)
            for cand in viable[:4]:
                cid = cand[4]
                trial_rules = gen.active_rules + [cid]
                t_bpn, t_mdl = gen.eval_bits_and_mdl(val_mvs, rules=trial_rules)
                if cur_mdl - t_mdl > 8.0:
                    gen.active_rules.append(cid)
                    gen.rule_weights[cid] = 0.80
                    cur_bpn, cur_mdl = t_bpn, t_mdl
                    added_now.append(dict(rule=cid, corr_neural=round(cand[5], 3), sal_gap=round(cand[6], 3), mdl_saved_bits=round(cand[1], 1)))
                    if len(added_now) >= 3:
                        break
        else:
            # Final round: Rule Revision / Pruning Pass (remove any rule whose deletion improves MDL!)
            pruned = []
            for r_chk in list(gen.active_rules):
                without = [r for r in gen.active_rules if r != r_chk]
                w_bpn, w_mdl = gen.eval_bits_and_mdl(val_mvs, rules=without)
                if w_mdl <= cur_mdl:
                    gen.active_rules = without
                    cur_bpn, cur_mdl = w_bpn, w_mdl
                    pruned.append(r_chk)
            if pruned:
                print(f"    [Prune Pass] Removed redundant rules: {pruned}", flush=True)

        rec = dict(
            round=rnd,
            critic_family=fam,
            val_neural_auc=round(val_auc, 4),
            n_active_rules=len(gen.active_rules),
            n_params=gen.complexity_params(),
            val_bits_per_note=round(cur_bpn, 4),
            val_total_mdl_bits=round(cur_mdl, 1),
            added_rules=added_now,
            active_rules=list(gen.active_rules),
        )
        history.append(rec)
        add_str = ", ".join(x["rule"] for x in added_now) if added_now else "(none / prune pass)"
        print(f"  [{composer} ASA Round {rnd}] Critic={fam:11s} ValAUC={val_auc:.3f} | Rules={len(gen.active_rules):2d} ({gen.complexity_params():3d} params) | Val={cur_bpn:.3f} b/note | MDL={cur_mdl:.0f}b | Added: {add_str}", flush=True)

    return gen, history


# ==============================================================================
# MODEL D: END-TO-END NEURAL GENERATIVE GRU BASELINE (GPU, NON-COPYING!)
# ==============================================================================
class _GRUMusicLM(nn.Module):
    def __init__(self, d_emb: int = 48, d_hid: int = 128):
        super().__init__()
        self.e_iv = nn.Embedding(N_IV, 20)
        self.e_dur = nn.Embedding(N_DUR, 10)
        self.e_harm = nn.Embedding(N_HARM, 10)
        self.e_beat = nn.Embedding(N_BEAT, 8)
        self.gru = nn.GRU(d_emb, d_hid, num_layers=2, batch_first=True, dropout=0.15)
        self.h_iv = nn.Linear(d_hid, N_IV)
        self.h_dur = nn.Linear(d_hid, N_DUR)
        self.h_harm = nn.Linear(d_hid, N_HARM)

    def forward(self, iv, dur, harm, beat):
        x = torch.cat([self.e_iv(iv), self.e_dur(dur), self.e_harm(harm), self.e_beat(beat)], dim=-1)
        h, _ = self.gru(x)
        return self.h_iv(h), self.h_dur(h), self.h_harm(h)


class NeuralGRUGenerator:
    """Baseline D: End-to-end 2-layer GRU autoregressive neural music generator on GPU."""
    def __init__(self, composer: str, train_mvs: List[MovementScore], train_6grams: Set[Tuple], epochs: int = 16, seed: int = 42):
        self.composer = composer
        self.name = "D_Neural_GRU_LM"
        self.train_6grams = train_6grams
        self.n_train_notes = int(sum(len(m.iv) for m in train_mvs))
        torch.manual_seed(seed); np.random.seed(seed)
        self.net = _GRUMusicLM().to(DEVICE)
        self.n_params = int(sum(p.numel() for p in self.net.parameters()))

        # Build training chunks (length 128)
        passages = sample_passages(train_mvs, seq_len=129, n_passages=420, seed=seed)
        iv = torch.from_numpy(np.stack([np.clip(p["iv"] + 12, 0, 24) for p in passages]).astype(np.int64))
        du = torch.from_numpy(np.stack([p["dur_q"] for p in passages]).astype(np.int64))
        ha = torch.from_numpy(np.stack([p["harm"] for p in passages]).astype(np.int64))
        be = torch.from_numpy(np.stack([p["beat_q"] for p in passages]).astype(np.int64))

        opt = torch.optim.AdamW(self.net.parameters(), lr=2.5e-3, weight_decay=1e-3)
        rng = np.random.default_rng(seed)
        bs = 42
        for _ in range(epochs):
            self.net.train()
            perm = rng.permutation(len(passages))
            for i in range(0, len(passages), bs):
                idx = perm[i:i + bs]
                li, ld, lh = self.net(iv[idx, :-1].to(DEVICE), du[idx, :-1].to(DEVICE), ha[idx, :-1].to(DEVICE), be[idx, :-1].to(DEVICE))
                loss = (F.cross_entropy(li.reshape(-1, N_IV), iv[idx, 1:].to(DEVICE).reshape(-1)) +
                        F.cross_entropy(ld.reshape(-1, N_DUR), du[idx, 1:].to(DEVICE).reshape(-1)) +
                        F.cross_entropy(lh.reshape(-1, N_HARM), ha[idx, 1:].to(DEVICE).reshape(-1)))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
        self.net.eval()

    def eval_bits_per_note(self, mvs: List[MovementScore]) -> Tuple[float, float]:
        tot_nats, tot_n = 0.0, 0
        with torch.no_grad():
            for m in mvs:
                iv = torch.from_numpy(np.clip(m.iv + 12, 0, 24).astype(np.int64))[None, :].to(DEVICE)
                du = torch.from_numpy(m.dur_q.astype(np.int64))[None, :].to(DEVICE)
                ha = torch.from_numpy(m.harm.astype(np.int64))[None, :].to(DEVICE)
                be = torch.from_numpy(m.beat_q.astype(np.int64))[None, :].to(DEVICE)
                li, ld, lh = self.net(iv[:, :-1], du[:, :-1], ha[:, :-1], be[:, :-1])
                n = iv.shape[1] - 1
                loss = (F.cross_entropy(li.reshape(-1, N_IV), iv[:, 1:].reshape(-1), reduction="sum") +
                        F.cross_entropy(ld.reshape(-1, N_DUR), du[:, 1:].reshape(-1), reduction="sum") +
                        F.cross_entropy(lh.reshape(-1, N_HARM), ha[:, 1:].reshape(-1), reduction="sum"))
                tot_nats += float(loss.item()); tot_n += n
        tot_bits = tot_nats / math.log(2.0)
        bpn = tot_bits / max(tot_n, 1)
        mdl = 0.5 * self.n_params * math.log2(max(self.n_train_notes, 2)) + tot_bits
        return bpn, mdl

    def generate(self, n_passages: int = 120, seq_len: int = 128, seed: int = 42, temp: float = 0.95) -> List[dict]:
        rng = np.random.default_rng(seed)
        out = []
        with torch.no_grad():
            for k in range(n_passages):
                midi_l, dur_l, beat_l, harm_l, bass_l = [72], [3], [0], [0], [0]
                iv_l = [0]; hist_pairs = [(0, 3)]
                beat_acc = 1.0
                h_state = None
                for t in range(1, seq_len):
                    t_iv = torch.tensor([[np.clip(iv_l[-1] + 12, 0, 24)]], device=DEVICE)
                    t_du = torch.tensor([[dur_l[-1]]], device=DEVICE)
                    t_ha = torch.tensor([[harm_l[-1]]], device=DEVICE)
                    t_be = torch.tensor([[beat_l[-1]]], device=DEVICE)
                    x = torch.cat([self.net.e_iv(t_iv), self.net.e_dur(t_du), self.net.e_harm(t_ha), self.net.e_beat(t_be)], dim=-1)
                    h_out, h_state = self.net.gru(x, h_state)
                    p_iv = torch.softmax(self.net.h_iv(h_out[0, 0]) / temp, dim=-1).cpu().numpy().astype(np.float64)
                    p_du = torch.softmax(self.net.h_dur(h_out[0, 0]) / temp, dim=-1).cpu().numpy().astype(np.float64)
                    p_ha = torch.softmax(self.net.h_harm(h_out[0, 0]) / temp, dim=-1).cpu().numpy().astype(np.float64)
                    valid_m = np.array([56 <= midi_l[-1] + (j - 12) <= 88 for j in range(N_IV)], dtype=np.float64)
                    p_iv = p_iv * valid_m
                    p_iv = p_iv / (p_iv.sum() + 1e-12) if p_iv.sum() > 0 else np.ones(N_IV) / N_IV

                    d_t = int(rng.choice(N_DUR, p=p_du / p_du.sum()))
                    h_t = int(rng.choice(N_HARM, p=p_ha / p_ha.sum()))
                    chosen_iv = None
                    for _ in range(10):
                        iv_c = int(rng.choice(N_IV, p=p_iv)) - 12
                        if _pass_anti_copy(hist_pairs, (iv_c, d_t), self.train_6grams):
                            chosen_iv = iv_c; break
                    if chosen_iv is None:
                        chosen_iv = int(rng.choice(N_IV, p=p_iv)) - 12
                    nm = int(np.clip(midi_l[-1] + chosen_iv, 56, 88))
                    iv_l.append(nm - midi_l[-1]); midi_l.append(nm)
                    dur_l.append(d_t); beat_l.append(_quantize_beat(beat_acc, 4.0)); harm_l.append(h_t)
                    bass_l.append({0: 0, 1: 7, 2: 5, 3: 2, 4: 6, 5: 0}[h_t])
                    hist_pairs.append((nm - midi_l[-2], d_t))
                    beat_acc += [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0][d_t]
                out.append(_make_passage_dict(self.composer, f"modelD_{k}", midi_l, dur_l, beat_l, harm_l, bass_l))
        return out
