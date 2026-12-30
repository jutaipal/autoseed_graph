"""Unified Multi-Level Hierarchical PWM Autoseed Abstractor (with explicit ``mode="kmer"`` option).

Implements the complete 4-stage Autoseed pipeline for 1D biological & symbolic sequences
(DNA/RNA with reverse-complement symmetry, or general discrete sequences of any alphabet size):

  Stage 1 (Quotient)    : Vectorized canonical k-mer & dyadic gapped (h+h) shard encoding.
  Stage 2 (Deconvolve)  : Exact conformal CMI screening (``autoseed_graph.layer_cake``) +
                          Huddinge distance-1 (1-edit + 1-shift) local-maximum deconvolution.
  Stage 3 (Abstract)    : Full continuous PWM lifting (default ``mode="pwm"``):
                            - Level 1: residual-weighted 1-mismatch + flank monomer PWMs scored
                              by exact Boltzmann log-sum-exp occupancy & peak affinity.
                            - Level 2a: continuous Bipartite Gapped PWMs (two coupled half-site
                              PWMs across dyadic gap shells) for Type-II / XOR epistasis.
                            - Level 2b: oriented dyadic PWM-PWM co-occupancy complexes
                              (4 strand orientations x dyadic shells) for Type-I epistasis.
                          Explicit option ``mode="kmer"`` reverts Stage 3 to exact deconvolved
                          discrete k-mer and gapped-shard counts within the same unified engine
                          (for ablations, speed checks, and exact-match baselines).
  Stage 4 (Peel & Solve): Model subtraction (``r^(1) = y - M_1``), Level-2 discovery on the
                          orthogonal residual, Level-2.5 residual re-extraction of unmasked
                          secondary motifs, Joint Back-Solve across all levels with
                          explaining-away pruning, and optional 1-bit Crystal/Fluid Val-MDL gate.

Policy note: Partial k-mer-only prototypes should NOT be left as separate parallel pipelines;
always use the full PWM engine (``mode="pwm"``) as default and expose ``mode="kmer"`` as an
explicit option when exact discrete features are needed.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from scipy.special import logsumexp

from .layer_cake import (
    _kraft_round_tax,
    _nll_bits_gaussian,
    _sigmoid,
    _solve_binary_logistic,
    _solve_gaussian_ridge,
    cmi_screen_binary,
    cmi_screen_gaussian,
    crystal_fluid_mdl_gate,
    layer_cake_fit_gaussian,
)

DNA_ALPHABET = "ACGT"
DEFAULT_GAP_SHELLS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("G1_1", (1,)),
    ("G2_2_3", (2, 3)),
    ("G3_4_7", (4, 5, 6, 7)),
    ("G4_8_15", (8, 9, 10, 11, 12, 13, 14, 15)),
)


# ---------------------------------------------------------------------------
# Stage 1: Vectorized Canonical Sequence & Dyadic Gapped Shard Encoding
# ---------------------------------------------------------------------------

def encode_sequences(
    seqs: Sequence,
    alphabet: Optional[str] = DNA_ALPHABET,
    alphabet_size: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Encode strings or integer sequences into a 2D int32 array ``(N, L)`` with values in ``0..A-1``."""
    if isinstance(seqs, np.ndarray) and np.issubdtype(seqs.dtype, np.integer):
        arr = np.asarray(seqs, dtype=np.int32)
        if arr.ndim != 2:
            raise ValueError(f"Integer sequence array must be 2D (N, L), got shape {arr.shape}")
        A = int(alphabet_size) if alphabet_size is not None else int(arr.max()) + 1
        return arr, A

    seq_list = list(seqs)
    if not seq_list:
        raise ValueError("seqs must be non-empty")
    if isinstance(seq_list[0], str):
        if alphabet is None:
            raise ValueError("alphabet string is required when seqs are strings")
        A = len(alphabet)
        lut = np.full(256, -1, dtype=np.int32)
        for idx, ch in enumerate(alphabet.upper()):
            lut[ord(ch)] = idx
            lut[ord(ch.lower())] = idx
        L = len(seq_list[0])
        out = np.empty((len(seq_list), L), dtype=np.int32)
        for i, s in enumerate(seq_list):
            if len(s) != L:
                raise ValueError(f"All sequences must have equal length {L}, got {len(s)} at index {i}")
            codes = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
            if np.any(codes < 0):
                raise ValueError(f"Sequence {i} contains symbol outside alphabet {alphabet!r}")
            out[i] = codes
        return out, A

    arr = np.asarray(seq_list, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"seqs must convert to 2D (N, L), got shape {arr.shape}")
    A = int(alphabet_size) if alphabet_size is not None else int(arr.max()) + 1
    return arr, A


def _build_canonical_table(k: int, alphabet_size: int, reverse_complement: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(canon_id_of_raw, rep_raw_of_canon)`` for k-mers over ``0..A-1``."""
    n_raw = int(alphabet_size ** k)
    if not reverse_complement:
        ids = np.arange(n_raw, dtype=np.int32)
        return ids, ids.copy()
    if alphabet_size != 4:
        raise ValueError("reverse_complement=True requires alphabet_size == 4 (ACGT)")
    # Vectorized reverse-complement of all 4^k codes
    codes = np.arange(n_raw, dtype=np.int32)
    rc = np.zeros_like(codes)
    tmp = codes.copy()
    for _ in range(k):
        base = tmp & 3
        rc = (rc << 2) | (3 - base)
        tmp >>= 2
    rep = np.minimum(codes, rc)
    uniq, inv = np.unique(rep, return_inverse=True)
    return inv.astype(np.int32), uniq.astype(np.int32)


def _decode_kmer(raw_code: int, k: int, alphabet_size: int) -> Tuple[int, ...]:
    out = [0] * k
    v = int(raw_code)
    for pos in range(k - 1, -1, -1):
        out[pos] = v % alphabet_size
        v //= alphabet_size
    return tuple(out)


def _encode_kmer_tuple(tup: Sequence[int], alphabet_size: int) -> int:
    v = 0
    for b in tup:
        v = v * alphabet_size + int(b)
    return v


def count_canonical_kmers(
    ints: np.ndarray,
    k: int,
    alphabet_size: int,
    canon_map: np.ndarray,
    n_canon: int,
) -> np.ndarray:
    """Fast vectorized per-sequence canonical k-mer count matrix ``(N, n_canon)``."""
    N, L = ints.shape
    if L < k:
        return np.zeros((N, n_canon), dtype=np.float32)
    powers = (alphabet_size ** np.arange(k - 1, -1, -1, dtype=np.int32))
    win = sliding_window_view(ints, k, axis=1)  # (N, L-k+1, k)
    raw = np.tensordot(win, powers, axes=([2], [0])).astype(np.int32)  # (N, L-k+1)
    cids = canon_map[raw]  # (N, W)
    W = cids.shape[1]
    counts = np.zeros((N, n_canon), dtype=np.float32)
    rows = np.repeat(np.arange(N, dtype=np.int32), W)
    np.add.at(counts, (rows, cids.ravel()), 1.0)
    return counts


def count_dyadic_gapped_shards(
    ints: np.ndarray,
    half_k: int,
    alphabet_size: int,
    gap_shells: Sequence[Tuple[str, Sequence[int]]],
    canon_map_pair: np.ndarray,
    n_canon_pair: int,
) -> np.ndarray:
    """Vectorized per-sequence canonical dyadic gapped ``(half_k + half_k)`` shard counts.

    Returns matrix of shape ``(N, len(gap_shells) * n_canon_pair)``.
    """
    N, L = ints.shape
    n_shells = len(gap_shells)
    out = np.zeros((N, n_shells * n_canon_pair), dtype=np.float32)
    if L < 2 * half_k + 1:
        return out
    powers = (alphabet_size ** np.arange(half_k - 1, -1, -1, dtype=np.int32))
    win = sliding_window_view(ints, half_k, axis=1)
    hcodes = np.tensordot(win, powers, axes=([2], [0])).astype(np.int32)  # (N, L-h+1)
    L_h = hcodes.shape[1]
    mult = int(alphabet_size ** half_k)

    for s_idx, (_, gaps) in enumerate(gap_shells):
        col_off = s_idx * n_canon_pair
        for g in gaps:
            step = half_k + int(g)
            if step >= L_h:
                continue
            pair_raw = hcodes[:, :-step] * mult + hcodes[:, step:]
            cids = canon_map_pair[pair_raw]
            W = cids.shape[1]
            rows = np.repeat(np.arange(N, dtype=np.int32), W)
            np.add.at(out, (rows, col_off + cids.ravel()), 1.0)
    return out


# ---------------------------------------------------------------------------
# Stage 2: Exact Huddinge Distance-1 (1-Edit + 1-Shift) Local-Max Deconvolution
# ---------------------------------------------------------------------------

def huddinge_local_maxima_1d(
    scores: np.ndarray,
    k: int,
    alphabet_size: int,
    canon_map: np.ndarray,
    rep_raw: np.ndarray,
    min_score: float = 0.0,
    allow_shifts: bool = True,
) -> List[int]:
    """Return canonical IDs whose score is a strict Huddinge-1 local maximum above ``min_score``.

    A candidate ``c`` is kept iff its score beats every 1-substitution neighbor (and every
    1-step shifted neighbor when ``allow_shifts=True``), breaking exact ties by smallest ID.
    """
    cand_ids = np.where(scores > min_score)[0]
    if len(cand_ids) == 0:
        return []
    # Sort descending by score so stronger peaks naturally dominate
    order = cand_ids[np.argsort(-scores[cand_ids])]
    peaks: List[int] = []

    for cid in order:
        cid = int(cid)
        sc = float(scores[cid])
        tup = _decode_kmer(int(rep_raw[cid]), k, alphabet_size)
        is_peak = True

        # 1-substitution neighbors
        for pos in range(k):
            orig = tup[pos]
            for b in range(alphabet_size):
                if b == orig:
                    continue
                nb = list(tup)
                nb[pos] = b
                nid = int(canon_map[_encode_kmer_tuple(nb, alphabet_size)])
                if nid != cid and (scores[nid] > sc or (scores[nid] == sc and nid < cid)):
                    is_peak = False
                    break
            if not is_peak:
                break

        # 1-step shift neighbors (left and right)
        if is_peak and allow_shifts and k >= 2:
            for b in range(alphabet_size):
                for nb in (tup[1:] + (b,), (b,) + tup[:-1]):
                    nid = int(canon_map[_encode_kmer_tuple(nb, alphabet_size)])
                    if nid != cid and (scores[nid] > sc or (scores[nid] == sc and nid < cid)):
                        is_peak = False
                        break
                if not is_peak:
                    break

        if is_peak:
            peaks.append(cid)
    return peaks


# ---------------------------------------------------------------------------
# Stage 3: Full Continuous Monomer & Bipartite Gapped PWM Lifting & Scoring
# ---------------------------------------------------------------------------

def _ints_to_onehot(ints: np.ndarray, alphabet_size: int) -> np.ndarray:
    N, L = ints.shape
    oh = np.zeros((N, L, alphabet_size), dtype=np.float32)
    oh[np.arange(N)[:, None], np.arange(L)[None, :], ints] = 1.0
    return oh


def _rc_pwm(pwm: np.ndarray) -> np.ndarray:
    """Exact reverse-complement of a ``(W, 4)`` DNA PWM."""
    return pwm[::-1, ::-1].copy()


def _bg_frequencies(ints: np.ndarray, alphabet_size: int) -> np.ndarray:
    cnt = np.bincount(ints.ravel(), minlength=alphabet_size).astype(np.float64)
    return np.maximum(cnt / max(cnt.sum(), 1.0), 1e-4)


def _count_space_hypersphere_log_odds(
    pfm_pos: np.ndarray,
    pfm_bg: Optional[np.ndarray],
    w2_pos: Optional[np.ndarray],
    w2_bg: Optional[np.ndarray],
    ratio_w: float,
    bg: np.ndarray,
    *,
    pseudocount: float = 1.0,
    bg_scale: float = 0.0,
    z_shell: float = 0.0,
    floor_frac: float = 0.15,
) -> np.ndarray:
    """Convert raw weighted counts to log-odds PWM with optional count-space
    matched-background hypersphere subtraction *before* ``log``.

    Subtracting the additive 0/1-mismatch background hypersphere ``B = bg_scale * ratio_w * pfm_bg``
    and gating out coordinates inside the calibrated noise shell ``exc <= z_shell * sd_diff``
    in count space:
      1. Eliminates F03 seed-conditioning and flank-composition background artifacts before ``log``;
      2. Keeps strong out-of-shell motif counts unbiased (avoiding post-log ``l1_soft`` shrinkage bias);
      3. Maps dead/pure-noise columns (zero surviving excess) to exact ``0.0`` log-odds via a
         background-proportional Dirichlet floor ``max(pc * A, floor_frac * col_exc) * bg``.
    """
    A = int(pfm_pos.shape[1])
    if bg_scale <= 0.0 and z_shell <= 0.0:
        pfm = pfm_pos + float(pseudocount)
        probs = pfm / np.sum(pfm, axis=1, keepdims=True)
        return np.clip(np.log(np.maximum(probs, 1e-4) / bg[None, :]), -4.0, 4.0).astype(np.float32)

    assert pfm_bg is not None and w2_pos is not None and w2_bg is not None
    scale_eff = float(bg_scale) * float(ratio_w)
    B_mat = scale_eff * pfm_bg
    sd_diff = np.sqrt(np.maximum(w2_pos + (scale_eff ** 2) * w2_bg, 1e-12))
    exc = pfm_pos - B_mat
    # Support-gated count-space push-out: exact 0 inside hit-rate noise shell, UNBIASED excess outside
    exc_clean = np.where(exc > float(z_shell) * sd_diff, exc, 0.0)
    col_exc_tot = np.sum(exc_clean, axis=1, keepdims=True)
    # Within-column background hypersphere check: if a surviving column (e.g. an uninformative
    # flank of a real motif) has counts indistinguishable from background composition
    # ``col_exc_tot * bg``, push the entire column to exact ``bg`` (0.0 log-odds) without
    # biasing any informative core column!
    if z_shell > 0.0:
        w2_col = np.sum(w2_pos, axis=1, keepdims=True)
        col_bg_exp = col_exc_tot * bg[None, :]
        col_bg_sd = np.sqrt(np.maximum(w2_col * bg[None, :] * (1.0 - bg[None, :]), 1e-12))
        col_is_noise = np.all(np.abs(exc_clean - col_bg_exp) <= float(z_shell) * col_bg_sd, axis=1, keepdims=True)
        exc_clean = np.where(col_is_noise, 0.0, exc_clean)
        col_exc_tot = np.sum(exc_clean, axis=1, keepdims=True)
    # Regularized bg-proportional floor:
    # - col_exc_tot == 0 -> probs == bg -> exact 0.0 log-odds
    # - col_exc_tot > 0  -> prevents depleted bases from saturating to the -4.0 hard clip
    floor_mass = np.maximum(float(pseudocount) * float(A), float(floor_frac) * col_exc_tot)
    pfm_clean = exc_clean + floor_mass * bg[None, :]
    probs = pfm_clean / np.sum(pfm_clean, axis=1, keepdims=True)
    pwm = np.clip(np.log(np.maximum(probs, 1e-4) / bg[None, :]), -4.0, 4.0)
    pwm = np.where(np.abs(pwm) < 1e-7, 0.0, pwm)
    return pwm.astype(np.float32)


def grow_monomer_pwm(
    ints: np.ndarray,
    residual: np.ndarray,
    seed_raw: int,
    k: int,
    alphabet_size: int,
    flank: int = 2,
    reverse_complement: bool = True,
    max_mismatch: int = 1,
    pseudocount: float = 1.0,
    bg_subtract_scale: float = 0.0,
    hypersphere_z: float = 0.0,
    return_counts: bool = False,
):
    """Lift a deconvolved seed k-mer into a continuous ``(k + 2*flank, A)`` log-odds PWM.

    Collects all 0/1-mismatch instances across both strands (if ``reverse_complement=True``),
    weighted by the positive side of the signed residual aligned with the seed's correlation.
    When ``bg_subtract_scale > 0`` or ``hypersphere_z > 0``, subtracts the matched empirical
    0/1-mismatch background hypersphere (collected identically on complementary ``r_signed <= mean``
    sequences) plus its calibrated noise shell **in count space before ``log``** (avoiding both
    unsubtracted background contamination and post-log soft-shrinkage bias).
    """
    N, L = ints.shape
    W = k + 2 * flank
    seed_tup = np.array(_decode_kmer(seed_raw, k, alphabet_size), dtype=np.int32)
    win = sliding_window_view(ints, k, axis=1)  # (N, L-k+1, k)
    mm_fwd = np.sum(win != seed_tup[None, None, :], axis=2)  # (N, L-k+1)

    # Determine direction of residual correlation on exact matches
    exact_cnt = np.sum(mm_fwd == 0, axis=1).astype(np.float64)
    if reverse_complement:
        rc_tup = 3 - seed_tup[::-1]
        mm_rev = np.sum(win != rc_tup[None, None, :], axis=2)
        exact_cnt = exact_cnt + np.sum(mm_rev == 0, axis=1).astype(np.float64)
    else:
        mm_rev = None

    sign = 1.0 if float(np.dot(residual, exact_cnt - exact_cnt.mean())) >= 0.0 else -1.0
    r_signed = sign * residual
    r_sd = float(np.std(r_signed))
    # Focus on strongly positive-residual sequences to avoid background 1-mismatch dilution
    thr = float(np.mean(r_signed)) + 0.35 * r_sd
    seq_w = np.maximum(r_signed - thr, 0.0)
    if float(seq_w.sum()) <= 1e-8:
        seq_w = np.maximum(r_signed - float(np.median(r_signed)), 0.0)
    if float(seq_w.sum()) <= 1e-8:
        seq_w = np.ones(N, dtype=np.float64)

    need_bg = bool(return_counts or bg_subtract_scale > 0.0 or hypersphere_z > 0.0)
    if need_bg:
        seq_w_bg = np.where(r_signed <= float(np.mean(r_signed)), 1.0, 0.0)
        if float(seq_w_bg.sum()) <= 1e-8:
            seq_w_bg = np.ones(N, dtype=np.float64)
        ratio_w = float(seq_w.sum()) / float(seq_w_bg.sum())
        pfm_bg = np.zeros((W, alphabet_size), dtype=np.float64)
        w2_pos = np.zeros((W, alphabet_size), dtype=np.float64)
        w2_bg = np.zeros((W, alphabet_size), dtype=np.float64)
    else:
        seq_w_bg = None
        ratio_w = 0.0
        pfm_bg = w2_pos = w2_bg = None

    pfm_pos = np.zeros((W, alphabet_size), dtype=np.float64)
    # Pad sequences with -1 so edge hits simply skip out-of-bounds flank cells
    padded = np.full((N, L + 2 * flank), -1, dtype=np.int32)
    padded[:, flank:flank + L] = ints

    def _accumulate(mm_mat, do_rc: bool):
        ii, pp = np.where(mm_mat <= max_mismatch)
        if len(ii) == 0:
            return
        # Exact biophysical weighting: 1.0 for exact core, 0.35 for 1-mismatch degenerate variants
        mm_w = np.where(mm_mat[ii, pp] == 0, 1.0, 0.35)
        hw_p = seq_w[ii] * mm_w
        if need_bg:
            hw_b = seq_w_bg[ii] * mm_w
            kp = hw_p > 0.0
            kb = hw_b > 0.0
            if not (np.any(kp) or np.any(kb)):
                return
            idx_mat = pp[:, None] + np.arange(W, dtype=np.int32)[None, :]
            patches = padded[ii[:, None], idx_mat]
            if do_rc:
                rev = patches[:, ::-1]
                patches = np.where(rev >= 0, 3 - rev, -1)
            for col in range(W):
                if np.any(kp):
                    vp = kp & (patches[:, col] >= 0)
                    if np.any(vp):
                        np.add.at(pfm_pos[col], patches[vp, col], hw_p[vp])
                        np.add.at(w2_pos[col], patches[vp, col], hw_p[vp] ** 2)
                if np.any(kb):
                    vb = kb & (patches[:, col] >= 0)
                    if np.any(vb):
                        np.add.at(pfm_bg[col], patches[vb, col], hw_b[vb])
                        np.add.at(w2_bg[col], patches[vb, col], hw_b[vb] ** 2)
        else:
            keep = hw_p > 0.0
            if not np.any(keep):
                return
            ii_k, pp_k, hw_k = ii[keep], pp[keep], hw_p[keep]
            idx_mat = pp_k[:, None] + np.arange(W, dtype=np.int32)[None, :]
            patches = padded[ii_k[:, None], idx_mat]
            if do_rc:
                rev = patches[:, ::-1]
                patches = np.where(rev >= 0, 3 - rev, -1)
            for col in range(W):
                valid = patches[:, col] >= 0
                if np.any(valid):
                    np.add.at(pfm_pos[col], patches[valid, col], hw_k[valid])

    _accumulate(mm_fwd, do_rc=False)
    if mm_rev is not None:
        _accumulate(mm_rev, do_rc=True)

    bg = _bg_frequencies(ints, alphabet_size)
    pwm = _count_space_hypersphere_log_odds(
        pfm_pos, pfm_bg, w2_pos, w2_bg, ratio_w, bg,
        pseudocount=pseudocount, bg_scale=bg_subtract_scale, z_shell=hypersphere_z,
    )
    if return_counts:
        counts = dict(
            pfm_pos=pfm_pos, pfm_bg=pfm_bg, w2_pos=w2_pos, w2_bg=w2_bg,
            ratio_w=float(ratio_w), bg=bg, pseudocount=float(pseudocount),
        )
        return pwm, counts
    return pwm


def score_monomer_pwm(
    oh: np.ndarray,
    pwm: np.ndarray,
    reverse_complement: bool = True,
    beta: float = 1.0,
    return_maps: bool = False,
):
    """Exact Fermi-Dirac biophysical occupancy (strict & soft chemical potentials) for a ``(W, A)`` PWM.

    Using chemical potentials anchored to the PWM's own consensus energy
    ``E_max = sum_u max_b PWM[u, b]`` (``mu_strict = E_max - 2.5``, ``mu_soft = E_max - 4.5``)
    suppresses background extreme-value noise to ~0 while capturing both high-affinity exact
    sites and 1-2 bp degenerate variants additively across the sequence.

    Returns ``(features (N, 2), [optional (E_fwd, E_rev)])``.
    """
    W, A = pwm.shape
    N, L, _ = oh.shape
    if L < W:
        feats = np.zeros((N, 2), dtype=np.float64)
        if return_maps:
            z = np.zeros((N, 1), dtype=np.float32)
            return feats, (z, z if reverse_complement else None)
        return feats

    # Vectorized exact cross-correlation: (N, L-W+1, A, W) . (W, A) -> (N, L-W+1)
    win = sliding_window_view(oh, W, axis=1)  # (N, L-W+1, A, W)
    E_fwd = np.einsum("nlac,ca->nl", win, pwm, optimize=True).astype(np.float32)
    if reverse_complement:
        pwm_rc = _rc_pwm(pwm)
        E_rev = np.einsum("nlac,ca->nl", win, pwm_rc, optimize=True).astype(np.float32)
        E_both = np.concatenate([E_fwd, E_rev], axis=1)
    else:
        E_rev = None
        E_both = E_fwd

    e_max = float(np.sum(np.max(pwm, axis=1)))
    eb = E_both.astype(np.float64) * float(beta)
    # Fermi-Dirac occupancy at strict (high-affinity + 1-bp degenerate) & soft (weak tail) potentials
    occ_strict = np.log1p(np.sum(_sigmoid(eb - (e_max * float(beta) - 2.5)), axis=1))
    occ_soft = np.log1p(np.sum(_sigmoid(eb - (e_max * float(beta) - 4.5)), axis=1))
    feats = np.column_stack([occ_strict, occ_soft])
    if return_maps:
        return feats, (E_fwd, E_rev)
    return feats


def grow_bipartite_pwm(
    ints: np.ndarray,
    residual: np.ndarray,
    pair_raw: int,
    half_k: int,
    gaps: Sequence[int],
    alphabet_size: int,
    flank_half: int = 1,
    reverse_complement: bool = True,
    pseudocount: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift a deconvolved dyadic gapped ``(half_k + half_k)`` shard into a pair of continuous
    half-site PWMs ``(W_left, W_right)`` of width ``half_k + 2*flank_half``."""
    N, L = ints.shape
    mult = int(alphabet_size ** half_k)
    left_raw = int(pair_raw) // mult
    right_raw = int(pair_raw) % mult
    l_tup = np.array(_decode_kmer(left_raw, half_k, alphabet_size), dtype=np.int32)
    r_tup = np.array(_decode_kmer(right_raw, half_k, alphabet_size), dtype=np.int32)

    win = sliding_window_view(ints, half_k, axis=1)  # (N, L-h+1, h)
    mm_l = np.sum(win != l_tup[None, None, :], axis=2)
    mm_r = np.sum(win != r_tup[None, None, :], axis=2)
    L_h = mm_l.shape[1]

    # Exact hit count for residual direction
    hit_cnt = np.zeros(N, dtype=np.float64)
    for g in gaps:
        step = half_k + int(g)
        if step < L_h:
            hit_cnt += np.sum((mm_l[:, :-step] == 0) & (mm_r[:, step:] == 0), axis=1)
    if reverse_complement:
        rc_l = 3 - r_tup[::-1]
        rc_r = 3 - l_tup[::-1]
        mm_l_rc = np.sum(win != rc_l[None, None, :], axis=2)
        mm_r_rc = np.sum(win != rc_r[None, None, :], axis=2)
        for g in gaps:
            step = half_k + int(g)
            if step < L_h:
                hit_cnt += np.sum((mm_l_rc[:, :-step] == 0) & (mm_r_rc[:, step:] == 0), axis=1)
    else:
        mm_l_rc = mm_r_rc = None

    sign = 1.0 if float(np.dot(residual, hit_cnt - hit_cnt.mean())) >= 0.0 else -1.0
    r_s = sign * residual
    thr = float(np.mean(r_s)) + 0.35 * float(np.std(r_s))
    seq_w = np.maximum(r_s - thr, 0.0)
    if float(seq_w.sum()) <= 1e-8:
        seq_w = np.maximum(r_s - float(np.median(r_s)), 0.0)
    if float(seq_w.sum()) <= 1e-8:
        seq_w = np.ones(N, dtype=np.float64)

    W_h = half_k + 2 * flank_half
    pfm_l = np.full((W_h, alphabet_size), float(pseudocount), dtype=np.float64)
    pfm_r = np.full((W_h, alphabet_size), float(pseudocount), dtype=np.float64)
    padded = np.full((N, L + 2 * flank_half), -1, dtype=np.int32)
    padded[:, flank_half:flank_half + L] = ints

    def _accum_pair(m_a, m_b, do_rc: bool):
        for g in gaps:
            step = half_k + int(g)
            if step >= L_h:
                continue
            tot_mm = m_a[:, :-step] + m_b[:, step:]
            ii, pp = np.where(tot_mm <= 1)
            if len(ii) == 0:
                continue
            hw = seq_w[ii] * np.where(tot_mm[ii, pp] == 0, 1.0, 0.25)
            keep = hw > 0.0
            if not np.any(keep):
                continue
            ii, pp, hw = ii[keep], pp[keep], hw[keep]
            idx_a = pp[:, None] + np.arange(W_h, dtype=np.int32)[None, :]
            idx_b = (pp + step)[:, None] + np.arange(W_h, dtype=np.int32)[None, :]
            pa = padded[ii[:, None], idx_a]
            pb = padded[ii[:, None], idx_b]
            if do_rc:
                # Reverse-complement swaps left & right half-sites and reverses each
                rb = pb[:, ::-1]
                ra = pa[:, ::-1]
                pa = np.where(rb >= 0, 3 - rb, -1)
                pb = np.where(ra >= 0, 3 - ra, -1)
            for col in range(W_h):
                va = pa[:, col] >= 0
                vb = pb[:, col] >= 0
                if np.any(va):
                    np.add.at(pfm_l[col], pa[va, col], hw[va])
                if np.any(vb):
                    np.add.at(pfm_r[col], pb[vb, col], hw[vb])

    _accum_pair(mm_l, mm_r, do_rc=False)
    if mm_l_rc is not None:
        _accum_pair(mm_l_rc, mm_r_rc, do_rc=True)

    bg = _bg_frequencies(ints, alphabet_size)
    out_pwms = []
    for pfm in (pfm_l, pfm_r):
        probs = pfm / np.sum(pfm, axis=1, keepdims=True)
        w = np.clip(np.log(np.maximum(probs, 1e-4) / bg[None, :]), -4.0, 4.0)
        out_pwms.append(w.astype(np.float32))
    return out_pwms[0], out_pwms[1]


def score_bipartite_pwm(
    oh: np.ndarray,
    pwm_l: np.ndarray,
    pwm_r: np.ndarray,
    half_k: int,
    gaps: Sequence[int],
    reverse_complement: bool = True,
    beta: float = 1.0,
) -> np.ndarray:
    """Exact Boltzmann log-sum-exp affinity of a continuous bipartite gapped PWM across ``gaps``."""
    W_h = pwm_l.shape[0]
    N, L, _ = oh.shape
    if L < W_h + half_k + 1:
        return np.zeros((N, 1), dtype=np.float64)
    win = sliding_window_view(oh, W_h, axis=1)  # (N, L_w, A, W_h)
    El = np.einsum("nlac,ca->nl", win, pwm_l, optimize=True).astype(np.float64)
    Er = np.einsum("nlac,ca->nl", win, pwm_r, optimize=True).astype(np.float64)
    L_w = El.shape[1]

    terms = []
    for g in gaps:
        step = half_k + int(g)
        if step < L_w:
            terms.append(El[:, :-step] + Er[:, step:])
    if reverse_complement:
        El_rc = np.einsum("nlac,ca->nl", win, _rc_pwm(pwm_r), optimize=True).astype(np.float64)
        Er_rc = np.einsum("nlac,ca->nl", win, _rc_pwm(pwm_l), optimize=True).astype(np.float64)
        for g in gaps:
            step = half_k + int(g)
            if step < L_w:
                terms.append(El_rc[:, :-step] + Er_rc[:, step:])

    if not terms:
        return np.zeros((N, 1), dtype=np.float64)
    all_e = np.concatenate(terms, axis=1) * float(beta)
    e_max_pair = float(np.sum(np.max(pwm_l, axis=1)) + np.sum(np.max(pwm_r, axis=1))) * float(beta)
    occ_pair = np.log1p(np.sum(_sigmoid(all_e - (e_max_pair - 3.0)), axis=1))
    return occ_pair[:, None]


def score_oriented_epistasis_bank(
    maps_list: Sequence[Tuple[np.ndarray, Optional[np.ndarray]]],
    gap_shells: Sequence[Tuple[str, Sequence[int]]],
    reverse_complement: bool = True,
    beta: float = 1.5,
) -> Tuple[np.ndarray, List[Tuple[int, int, str, int]]]:
    """Compute oriented dyadic co-occupancy interactions between Level-1 PWM spatial maps.

    Returns ``(F_epi (N, M_epi), specs [(a, b, orient_tag, shell_idx), ...])``.
    """
    n_m = len(maps_list)
    if n_m == 0:
        return np.zeros((0, 0), dtype=np.float64), []
    N, L_m = maps_list[0][0].shape

    # Smooth Boltzmann occupancy maps per motif & strand: exp(beta * (E - c)) clipped for stability
    occ_fwd = []
    occ_rev = []
    for ef, er in maps_list:
        ef_c = np.clip(beta * (ef.astype(np.float64) - 1.5), -15.0, 6.0)
        occ_fwd.append(np.exp(ef_c))
        if reverse_complement and er is not None:
            er_c = np.clip(beta * (er.astype(np.float64) - 1.5), -15.0, 6.0)
            occ_rev.append(np.exp(er_c))

    cols: List[np.ndarray] = []
    specs: List[Tuple[int, int, str, int]] = []
    for a in range(n_m):
        for b in range(a, n_m):
            orients = (
                [("FF", occ_fwd[a], occ_fwd[b]), ("FR", occ_fwd[a], occ_rev[b]),
                 ("RF", occ_rev[a], occ_fwd[b]), ("RR", occ_rev[a], occ_rev[b])]
                if reverse_complement else [("FF", occ_fwd[a], occ_fwd[b])]
            )
            for otag, ma, mb in orients:
                for s_idx, (_, gaps) in enumerate(gap_shells):
                    acc = np.zeros(N, dtype=np.float64)
                    for g in gaps:
                        step = int(g) + 4
                        if step < L_m:
                            acc += np.sum(ma[:, :-step] * mb[:, step:], axis=1)
                    cols.append(np.log1p(np.maximum(acc, 0.0)))
                    specs.append((a, b, otag, s_idx))

    if not cols:
        return np.zeros((N, 0), dtype=np.float64), []
    return np.column_stack(cols), specs


# ---------------------------------------------------------------------------
# Stage 4: Unified Multi-Level Hierarchical Abstractor (mode="pwm" | "kmer")
# ---------------------------------------------------------------------------

def _solve_ridge_std(X_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float = 1e-2) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X_tr - mu) / sd
    N, P = Xs.shape
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu
    A = (Xs.T @ Xs) / float(N) + float(l2_reg) * np.eye(P, dtype=np.float64)
    rhs = (Xs.T @ yc) / float(N)
    w = np.linalg.solve(A, rhs)
    return w, y_mu, mu, sd


def _fit_joint_head(X_tr: np.ndarray, y_tr: np.ndarray, task: str, l2_reg: float = 2e-2):
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X_tr - mu) / sd
    if task == "regression":
        w, b, _, _ = _solve_ridge_std(X_tr, y_tr, l2_reg=l2_reg)
        return w, b, mu, sd
    w, b = _solve_binary_logistic(Xs, y_tr, list(range(Xs.shape[1])), l2_reg=l2_reg)
    return w, float(b), mu, sd


def _predict_head(X: np.ndarray, head: Tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    w, b, mu, sd = head
    if X.shape[1] == 0:
        return np.full(X.shape[0], float(b), dtype=np.float64)
    return ((X - mu) / sd) @ w + float(b)


def _eval_val_loss(pred_va: np.ndarray, y_va: np.ndarray, task: str) -> float:
    if task == "regression":
        return float(np.mean((y_va - pred_va) ** 2))
    return float(np.mean(np.logaddexp(0.0, pred_va) - y_va * pred_va))


def _screen_residual(pred_tr: np.ndarray, F_cand: np.ndarray, y_tr: np.ndarray,
                     task: str, round_idx: int, n_null: int, alpha: float, seed: int) -> Dict[str, object]:
    round_tax = 0.0 if round_idx <= 0 else math.log2(float(round_idx * (round_idx + 1)))
    if task == "regression":
        return cmi_screen_gaussian(
            pred_tr, F_cand, y_tr, active_set=set(),
            n_null=n_null, alpha=alpha, round_tax_bits=round_tax, seed=seed,
        )
    return cmi_screen_binary(
        pred_tr, F_cand, y_tr, active_set=set(),
        n_null=n_null, alpha=alpha, round_tax_bits=round_tax, seed=seed,
    )


def _multiscale_level0_features(ints: np.ndarray, A: int, reverse_complement: bool) -> np.ndarray:
    """Alphabet-general coarse symbolic composition (k=1, k=1 squared, k=2, canonical k=3,
    and per-symbol homopolymer run lengths; plus A/T & C/G class runs when A == 4)."""
    N, L = ints.shape
    blocks: List[np.ndarray] = []
    f1 = np.column_stack([np.mean(ints == b, axis=1) for b in range(A)])
    blocks.append(f1)
    blocks.append(f1 * f1)
    if L >= 2:
        c2 = ints[:, :-1] * A + ints[:, 1:]
        blocks.append(np.column_stack([np.mean(c2 == d, axis=1) for d in range(A * A)]))
    if L >= 3 and A <= 6:
        canon3, rep3 = _build_canonical_table(3, A, reverse_complement and (A == 4))
        blocks.append(count_canonical_kmers(ints, 3, A, canon3, len(rep3)).astype(np.float64) / float(max(1, L - 2)))
    n_runs = A + (2 if A == 4 else 0)
    runs = np.zeros((N, n_runs), dtype=np.float64)
    for b in range(A):
        eq = (ints == b)
        cur = np.zeros(N, dtype=np.int32)
        mx = np.zeros(N, dtype=np.int32)
        for pos in range(L):
            cur = np.where(eq[:, pos], cur + 1, 0)
            mx = np.maximum(mx, cur)
        runs[:, b] = mx
    if A == 4:
        for idx_p, (b1, b2) in enumerate([(0, 3), (1, 2)]):
            eq = (ints == b1) | (ints == b2)
            cur = np.zeros(N, dtype=np.int32)
            mx = np.zeros(N, dtype=np.int32)
            for pos in range(L):
                cur = np.where(eq[:, pos], cur + 1, 0)
                mx = np.maximum(mx, cur)
            runs[:, A + idx_p] = mx
    blocks.append(runs)
    return np.hstack(blocks)


def _fit_anchored_3way_residual(
    S_tr: np.ndarray,
    r_tr: np.ndarray,
    S_va: Optional[np.ndarray],
    r_va: Optional[np.ndarray],
    max_anchors: int = 16,
    max_triples: int = 3,
    l2_reg: float = 0.02,
    n_null: int = 59,
    alpha: float = 0.05,
    seed: int = 0,
) -> Optional[Dict[str, object]]:
    """Level-3 Motif-Anchored 3-Way Compositional Proposer strictly over <= max_anchors
    already-discovered Level-0/1 representations (at most C(16, 3) = 560 triples), calibrated
    by exact residual permutation + 3.0b branch tax and gated by Val MDL."""
    N, P = S_tr.shape
    K = min(P, int(max_anchors))
    if K < 3 or N < 40:
        return None
    mu = np.mean(S_tr[:, :K], axis=0)
    sd_raw = np.std(S_tr[:, :K], axis=0)
    sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
    Z_tr = (S_tr[:, :K] - mu) / sd
    Z_va = ((S_va[:, :K] - mu) / sd) if (S_va is not None and r_va is not None) else None

    triples_all: List[Tuple[int, int, int]] = []
    cols_tr: List[np.ndarray] = []
    cols_va: List[np.ndarray] = []
    for i in range(K):
        for j in range(i + 1, K):
            zij_tr = Z_tr[:, i] * Z_tr[:, j]
            zij_va = (Z_va[:, i] * Z_va[:, j]) if Z_va is not None else None
            for l in range(j + 1, K):
                triples_all.append((i, j, l))
                cols_tr.append(zij_tr * Z_tr[:, l])
                if zij_va is not None and Z_va is not None:
                    cols_va.append(zij_va * Z_va[:, l])
    T_tr = np.column_stack(cols_tr)
    T_va = np.column_stack(cols_va) if cols_va else None

    scr = cmi_screen_gaussian(
        np.zeros(N, dtype=np.float64), T_tr, r_tr, set(),
        n_null=max(int(n_null), 59), alpha=alpha, round_tax_bits=3.0,
        threshold_mode="max", seed=seed,
    )
    net = scr["net_bits"]
    cands = [int(i) for i in np.argsort(-net) if net[i] > 0.0][:max_triples]
    if not cands:
        return None

    if T_va is not None and r_va is not None:
        best_va = _nll_bits_gaussian(np.zeros(len(r_va), dtype=np.float64), r_va)
        kept: List[int] = []
        w_t = np.zeros(0, dtype=np.float64)
        b_t = 0.0
        for idx in cands:
            trial = kept + [idx]
            wt, bt = _solve_gaussian_ridge(T_tr, r_tr, trial, l2_reg=l2_reg)
            vb = _nll_bits_gaussian(T_va[:, trial] @ wt + bt, r_va)
            req = 3.0 if not kept else 1.5
            if vb < best_va - req:
                kept, w_t, b_t, best_va = trial, wt, bt, vb
        if not kept:
            return None
    else:
        kept = cands
        w_t, b_t = _solve_gaussian_ridge(T_tr, r_tr, kept, l2_reg=l2_reg)

    return dict(
        k_anchors=K,
        mu=mu,
        sd=sd,
        triples=[triples_all[i] for i in kept],
        weights=w_t,
        bias=float(b_t),
    )


def _predict_anchored_3way(m3: Optional[Dict[str, object]], S_new: np.ndarray) -> np.ndarray:
    if m3 is None or not m3.get("triples"):
        return np.zeros(S_new.shape[0], dtype=np.float64)
    K = int(m3["k_anchors"])
    Zn = (S_new[:, :K] - m3["mu"]) / m3["sd"]
    cols = [Zn[:, a] * Zn[:, b] * Zn[:, c] for a, b, c in m3["triples"]]
    return np.column_stack(cols) @ m3["weights"] + float(m3["bias"])


def fit_hierarchical_pwm(
    seqs_tr: Sequence,
    y_tr: np.ndarray,
    seqs_va: Optional[Sequence] = None,
    y_va: Optional[np.ndarray] = None,
    *,
    mode: str = "pwm",
    task: str = "regression",
    alphabet: Optional[str] = DNA_ALPHABET,
    alphabet_size: Optional[int] = None,
    reverse_complement: bool = True,
    k: int = 6,
    flank: int = 2,
    half_k: int = 3,
    flank_half: int = 1,
    gap_shells: Sequence[Tuple[str, Sequence[int]]] = DEFAULT_GAP_SHELLS,
    max_l1: int = 12,
    max_l2_bipartite: int = 8,
    max_l2_epistasis: int = 8,
    max_l25_reextract: int = 6,
    subtract: bool = True,
    include_epistasis: bool = True,
    reextract: bool = True,
    include_fluid: bool = False,
    hypersphere_compress_pwms: bool = True,
    multiscale_l0: bool = False,
    propose_representations: bool = False,
    anchored_3way: bool = False,
    l2_reg: float = 2e-2,
    n_null: int = 39,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, object]:
    """Fit the unified multi-level Hierarchical PWM Autoseed Abstractor.

    Parameters
    ----------
    mode : ``"pwm"`` (default) or ``"kmer"``
        * ``"pwm"`` — Full continuous PWM approach: deconvolved Huddinge-1 seeds are lifted
          into continuous monomer PWMs (Level 1 / 2.5), continuous Bipartite Gapped PWMs
          (Level 2a), and oriented dyadic PWM-PWM epistasis complexes (Level 2b).
        * ``"kmer"`` — Explicit revert option: uses the exact deconvolved discrete k-mer and
          dyadic gapped-shard counts through the same CMI peeling, subtraction, and Joint
          Back-Solve pipeline (no PWM lifting).
    task : ``"regression"`` (Gaussian continuous target) or ``"binary"`` ({0, 1} classification).
    subtract : bool
        If True (default), subtract Level 1 before discovering Level 2 and subtract Level 1+2
        before Level-2.5 re-extraction. Set False for marginal (no-subtraction) ablations.
    include_fluid : bool
        If True and validation data is supplied, evaluate a dense Fluid Ridge/Logistic model
        on all canonical k-mers gated by the exact 1-bit Val-MDL switch (``crystal_fluid_mdl_gate``).
    """
    if mode not in ("pwm", "kmer"):
        raise ValueError(f"mode must be 'pwm' or 'kmer', got {mode!r}")
    if task not in ("regression", "binary"):
        raise ValueError(f"task must be 'regression' or 'binary', got {task!r}")

    y_tr = np.asarray(y_tr, dtype=np.float64)
    ints_tr, A = encode_sequences(seqs_tr, alphabet=alphabet, alphabet_size=alphabet_size)
    oh_tr = _ints_to_onehot(ints_tr, A) if mode == "pwm" else None
    has_val = seqs_va is not None and y_va is not None
    if has_val:
        y_va = np.asarray(y_va, dtype=np.float64)
        ints_va, _ = encode_sequences(seqs_va, alphabet=alphabet, alphabet_size=A)
        oh_va = _ints_to_onehot(ints_va, A) if mode == "pwm" else None
    else:
        ints_va = oh_va = None

    canon_k, rep_k = _build_canonical_table(k, A, reverse_complement)
    n_ck = len(rep_k)
    canon_pair, rep_pair = _build_canonical_table(2 * half_k, A, reverse_complement)
    n_cp = len(rep_pair)

    K_tr = count_canonical_kmers(ints_tr, k, A, canon_k, n_ck)
    K_va = count_canonical_kmers(ints_va, k, A, canon_k, n_ck) if has_val else None

    # Initial null prediction (intercept only)
    if task == "regression":
        pred0_tr = np.full(len(y_tr), float(np.mean(y_tr)), dtype=np.float64)
        pred0_va = np.full(len(y_va), float(np.mean(y_tr)), dtype=np.float64) if has_val else None
    else:
        p0 = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
        b0 = math.log(p0 / (1.0 - p0))
        pred0_tr = np.full(len(y_tr), b0, dtype=np.float64)
        pred0_va = np.full(len(y_va), b0, dtype=np.float64) if has_val else None

    def _residual_vec(pred_cur: np.ndarray) -> np.ndarray:
        return (y_tr - pred_cur) if task == "regression" else (y_tr - _sigmoid(pred_cur))

    X_tr_blocks: List[np.ndarray] = []
    X_va_blocks: List[np.ndarray] = []
    block_slices: Dict[str, Tuple[int, int]] = {}
    col_cursor = 0

    # --- Optional LEVEL 0: Multi-Scale Coarse Symbolic Composition (k=1,2,3 + homopolymer runs) ---
    # Gated by exact permutation CMI so pure-null data skips Level 0 cleanly (0 false positives!).
    # Uses strict 5-fold OOF predictions on train so Level-1 PWMs & Level-2b RepProp see zero leakage.
    l0_active = False
    l0_head = None
    L0_tr = L0_va = None
    p0_oof_tr = p0_va_l0 = None
    base_l1_tr = pred0_tr
    if multiscale_l0:
        L0_tr_cand = _multiscale_level0_features(ints_tr, A, reverse_complement)
        scr0 = _screen_residual(pred0_tr, L0_tr_cand, y_tr, task, round_idx=0, n_null=n_null, alpha=alpha, seed=seed + 5)
        if len(scr0["net_bits"]) > 0 and float(np.max(scr0["net_bits"])) > 0.0:
            l0_active = True
            L0_tr = L0_tr_cand
            L0_va = _multiscale_level0_features(ints_va, A, reverse_complement) if has_val else None
            l0_head = _fit_joint_head(L0_tr, y_tr, task, l2_reg=l2_reg)
            p0_va_l0 = _predict_head(L0_va, l0_head) if has_val else None
            # Strict 5-fold OOF Level-0 score on training set (zero in-sample shrinkage distortion)
            N_tr_len = len(y_tr)
            p0_oof_tr = np.zeros(N_tr_len, dtype=np.float64)
            n_folds = 5 if N_tr_len >= 25 else 2
            fold_idx = np.arange(N_tr_len) % n_folds
            for fi in range(n_folds):
                vm = (fold_idx == fi)
                hd_f = _fit_joint_head(L0_tr[~vm], y_tr[~vm], task, l2_reg=l2_reg)
                p0_oof_tr[vm] = _predict_head(L0_tr[vm], hd_f)
            X_tr_blocks.append(L0_tr)
            if has_val and L0_va is not None:
                X_va_blocks.append(L0_va)
            block_slices["level0_multiscale"] = (col_cursor, col_cursor + L0_tr.shape[1])
            col_cursor += L0_tr.shape[1]
            if subtract:
                base_l1_tr = p0_oof_tr

    # --- LEVEL 1: Monomer Shards -> Continuous Monomer PWMs (or exact k-mers if mode="kmer") ---
    scr1 = _screen_residual(base_l1_tr, K_tr, y_tr, task, round_idx=1, n_null=n_null, alpha=alpha, seed=seed + 11)
    l1_cids = huddinge_local_maxima_1d(
        scr1["net_bits"], k, A, canon_k, rep_k, min_score=0.0, allow_shifts=True,
    )[:max_l1]

    r0 = _residual_vec(base_l1_tr)
    l1_pwms: List[np.ndarray] = []
    l1_counts: List[Dict[str, object]] = []
    l1_maps_tr: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    l1_maps_va: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    collect_counts = bool(hypersphere_compress_pwms and mode == "pwm" and has_val)

    if l1_cids:
        if mode == "pwm":
            f_tr_list, f_va_list = [], []
            for cid in l1_cids:
                if collect_counts:
                    pwm, cnt_pkt = grow_monomer_pwm(
                        ints_tr, r0, int(rep_k[cid]), k, A, flank=flank,
                        reverse_complement=reverse_complement, return_counts=True,
                    )
                    l1_counts.append(cnt_pkt)
                else:
                    pwm = grow_monomer_pwm(
                        ints_tr, r0, int(rep_k[cid]), k, A, flank=flank,
                        reverse_complement=reverse_complement,
                    )
                l1_pwms.append(pwm)
                ftr, mtr = score_monomer_pwm(oh_tr, pwm, reverse_complement=reverse_complement, return_maps=True)
                f_tr_list.append(ftr)
                l1_maps_tr.append(mtr)
                if has_val:
                    fva, mva = score_monomer_pwm(oh_va, pwm, reverse_complement=reverse_complement, return_maps=True)
                    f_va_list.append(fva)
                    l1_maps_va.append(mva)
            B1_tr = np.hstack(f_tr_list)
            B1_va = np.hstack(f_va_list) if has_val else None
        else:
            B1_tr = K_tr[:, l1_cids].astype(np.float64)
            B1_va = K_va[:, l1_cids].astype(np.float64) if has_val else None

        X_tr_blocks.append(B1_tr)
        if has_val:
            X_va_blocks.append(B1_va)
        block_slices["level1"] = (col_cursor, col_cursor + B1_tr.shape[1])
        col_cursor += B1_tr.shape[1]

        X01_tr_fit = np.hstack(X_tr_blocks)
        head_l1 = _fit_joint_head(X01_tr_fit, y_tr, task, l2_reg=l2_reg)
        pred_l1_tr = _predict_head(X01_tr_fit, head_l1)
        pred_l1_va = _predict_head(np.hstack(X_va_blocks), head_l1) if has_val else None
    elif l0_active:
        head_l1 = l0_head
        pred_l1_tr = p0_oof_tr
        pred_l1_va = p0_va_l0
    else:
        head_l1 = (np.zeros(0), float(pred0_tr[0]), np.zeros(0), np.ones(0))
        pred_l1_tr, pred_l1_va = pred0_tr, pred0_va

    # --- LEVEL 2: Bipartite Gapped PWMs (Type-II XOR) + Oriented Epistasis (Type-I) on r^(1) ---
    base_l2_tr = pred_l1_tr if subtract else pred0_tr
    r1 = _residual_vec(base_l2_tr)
    l2_bipartite: List[Tuple[int, int, Optional[np.ndarray], Optional[np.ndarray]]] = []
    l2_epi_specs: List[Tuple[int, int, str, int]] = []

    if max_l2_bipartite > 0:
        G_tr = count_dyadic_gapped_shards(ints_tr, half_k, A, gap_shells, canon_pair, n_cp)
        G_va = count_dyadic_gapped_shards(ints_va, half_k, A, gap_shells, canon_pair, n_cp) if has_val else None
        scr2a = _screen_residual(base_l2_tr, G_tr, y_tr, task, round_idx=2, n_null=n_null, alpha=alpha, seed=seed + 23)
        # Deconvolve within each dyadic gap shell (1-substitution Huddinge maxima on 2*half_k core)
        bip_cands: List[Tuple[float, int, int]] = []
        for s_idx in range(len(gap_shells)):
            sl_net = scr2a["net_bits"][s_idx * n_cp:(s_idx + 1) * n_cp]
            pks = huddinge_local_maxima_1d(
                sl_net, 2 * half_k, A, canon_pair, rep_pair, min_score=0.0, allow_shifts=False,
            )
            for pcid in pks:
                bip_cands.append((float(sl_net[pcid]), s_idx, pcid))
        bip_cands.sort(key=lambda t: -t[0])
        bip_top = bip_cands[:max_l2_bipartite]

        if bip_top:
            b2a_tr_list, b2a_va_list = [], []
            for _, s_idx, pcid in bip_top:
                gaps = gap_shells[s_idx][1]
                if mode == "pwm":
                    wl, wr = grow_bipartite_pwm(
                        ints_tr, r1, int(rep_pair[pcid]), half_k, gaps, A,
                        flank_half=flank_half, reverse_complement=reverse_complement,
                    )
                    l2_bipartite.append((s_idx, pcid, wl, wr))
                    b2a_tr_list.append(score_bipartite_pwm(oh_tr, wl, wr, half_k, gaps, reverse_complement))
                    if has_val:
                        b2a_va_list.append(score_bipartite_pwm(oh_va, wl, wr, half_k, gaps, reverse_complement))
                else:
                    l2_bipartite.append((s_idx, pcid, None, None))
                    col_i = s_idx * n_cp + pcid
                    b2a_tr_list.append(G_tr[:, col_i:col_i + 1].astype(np.float64))
                    if has_val:
                        b2a_va_list.append(G_va[:, col_i:col_i + 1].astype(np.float64))
            B2a_tr = np.hstack(b2a_tr_list)
            X_tr_blocks.append(B2a_tr)
            if has_val:
                X_va_blocks.append(np.hstack(b2a_va_list))
            block_slices["level2_bipartite"] = (col_cursor, col_cursor + B2a_tr.shape[1])
            col_cursor += B2a_tr.shape[1]

    if include_epistasis and mode == "pwm" and l1_maps_tr and max_l2_epistasis > 0:
        E_tr_all, epi_specs_all = score_oriented_epistasis_bank(
            l1_maps_tr, gap_shells, reverse_complement=reverse_complement,
        )
        if E_tr_all.shape[1] > 0:
            scr2b = _screen_residual(base_l2_tr, E_tr_all, y_tr, task, round_idx=3, n_null=n_null, alpha=alpha, seed=seed + 37)
            net_e = scr2b["net_bits"]
            epi_idx = [int(i) for i in np.argsort(-net_e) if net_e[i] > 0.0][:max_l2_epistasis]
            if epi_idx:
                l2_epi_specs = [epi_specs_all[i] for i in epi_idx]
                X_tr_blocks.append(E_tr_all[:, epi_idx])
                if has_val:
                    E_va_all, _ = score_oriented_epistasis_bank(
                        l1_maps_va, gap_shells, reverse_complement=reverse_complement,
                    )
                    X_va_blocks.append(E_va_all[:, epi_idx])
                block_slices["level2_epistasis"] = (col_cursor, col_cursor + len(epi_idx))
                col_cursor += len(epi_idx)

    # Joint Back-Solve across Levels 1 + 2
    if X_tr_blocks:
        X12_tr = np.hstack(X_tr_blocks)
        head_l12 = _fit_joint_head(X12_tr, y_tr, task, l2_reg=l2_reg)
        pred_l12_tr = _predict_head(X12_tr, head_l12)
    else:
        head_l12 = head_l1
        pred_l12_tr = pred_l1_tr

    # --- LEVEL 2.5: Residual Re-Extraction of Unmasked Secondary Motifs on r^(2) ---
    l25_cids: List[int] = []
    l25_pwms: List[np.ndarray] = []
    l25_counts: List[Dict[str, object]] = []
    if reextract and max_l25_reextract > 0:
        base_l25_tr = pred_l12_tr if subtract else pred0_tr
        r2 = _residual_vec(base_l25_tr)
        scr25 = _screen_residual(base_l25_tr, K_tr, y_tr, task, round_idx=4, n_null=n_null, alpha=alpha, seed=seed + 53)
        net25 = scr25["net_bits"].copy()
        if l1_cids:
            net25[l1_cids] = -1e18
        l25_cids = huddinge_local_maxima_1d(
            net25, k, A, canon_k, rep_k, min_score=0.0, allow_shifts=True,
        )[:max_l25_reextract]
        if l25_cids:
            if mode == "pwm":
                f25_tr, f25_va = [], []
                for cid in l25_cids:
                    if collect_counts:
                        pwm, cnt_pkt = grow_monomer_pwm(
                            ints_tr, r2, int(rep_k[cid]), k, A, flank=flank,
                            reverse_complement=reverse_complement, return_counts=True,
                        )
                        l25_counts.append(cnt_pkt)
                    else:
                        pwm = grow_monomer_pwm(
                            ints_tr, r2, int(rep_k[cid]), k, A, flank=flank,
                            reverse_complement=reverse_complement,
                        )
                    l25_pwms.append(pwm)
                    f25_tr.append(score_monomer_pwm(oh_tr, pwm, reverse_complement=reverse_complement))
                    if has_val:
                        f25_va.append(score_monomer_pwm(oh_va, pwm, reverse_complement=reverse_complement))
                B25_tr = np.hstack(f25_tr)
                B25_va = np.hstack(f25_va) if has_val else None
            else:
                B25_tr = K_tr[:, l25_cids].astype(np.float64)
                B25_va = K_va[:, l25_cids].astype(np.float64) if has_val else None

            X_tr_blocks.append(B25_tr)
            if has_val:
                X_va_blocks.append(B25_va)
            block_slices["level25_reextract"] = (col_cursor, col_cursor + B25_tr.shape[1])
            col_cursor += B25_tr.shape[1]

    # Final Joint Back-Solve across ALL levels
    if X_tr_blocks:
        X_full_tr = np.hstack(X_tr_blocks)
        X_full_va = np.hstack(X_va_blocks) if has_val else None
        final_head = _fit_joint_head(X_full_tr, y_tr, task, l2_reg=l2_reg)
        pred_crys_va = _predict_head(X_full_va, final_head) if has_val else None
    else:
        X_full_tr = np.zeros((len(y_tr), 0), dtype=np.float64)
        final_head = head_l1
        pred_crys_va = pred0_va

    # Optional Count-Space Matched-Background Hypersphere Subtraction BEFORE log (Val-gated!)
    # Replaces post-log l1_soft shrinkage so strong core entries suffer zero systematic bias
    # while additive 0/1-mismatch background & flank noise are pushed out in count space.
    hypersphere_compression = None
    if hypersphere_compress_pwms and mode == "pwm" and has_val and (l1_counts or l25_counts):
        base_va_loss = _eval_val_loss(pred_crys_va, y_va, task)
        n_before = sum(int(np.sum(np.abs(p) > 1e-6)) for p in (l1_pwms + l25_pwms))
        n_total = sum(p.size for p in (l1_pwms + l25_pwms))
        cols_total = sum(int(p.shape[0]) for p in (l1_pwms + l25_pwms))
        best_pack = None
        best_va_loss = base_va_loss
        for bg_sc, z_sh in ((0.4, 1.0), (0.5, 1.5), (0.6, 1.5), (0.7, 2.0), (1.0, 2.0)):
            cand_l1 = [
                _count_space_hypersphere_log_odds(
                    c["pfm_pos"], c["pfm_bg"], c["w2_pos"], c["w2_bg"], c["ratio_w"], c["bg"],
                    pseudocount=c["pseudocount"], bg_scale=bg_sc, z_shell=z_sh,
                )
                for c in l1_counts
            ]
            cand_l25 = [
                _count_space_hypersphere_log_odds(
                    c["pfm_pos"], c["pfm_bg"], c["w2_pos"], c["w2_bg"], c["ratio_w"], c["bg"],
                    pseudocount=c["pseudocount"], bg_scale=bg_sc, z_shell=z_sh,
                )
                for c in l25_counts
            ]
            # Re-score monomer, dependent epistasis, and re-extracted blocks consistently
            tr_blks_c = list(X_tr_blocks)
            va_blks_c = list(X_va_blocks)
            b_idx = 0
            c_maps_tr, c_maps_va = [], []
            if "level0_multiscale" in block_slices:
                b_idx += 1
            if "level1" in block_slices:
                f1_tr_c, f1_va_c = [], []
                for p in cand_l1:
                    ft_tr, mp_tr = score_monomer_pwm(oh_tr, p, reverse_complement=reverse_complement, return_maps=True)
                    ft_va, mp_va = score_monomer_pwm(oh_va, p, reverse_complement=reverse_complement, return_maps=True)
                    f1_tr_c.append(ft_tr); c_maps_tr.append(mp_tr)
                    f1_va_c.append(ft_va); c_maps_va.append(mp_va)
                tr_blks_c[b_idx] = np.hstack(f1_tr_c)
                va_blks_c[b_idx] = np.hstack(f1_va_c)
                b_idx += 1
            if "level2_bipartite" in block_slices:
                b_idx += 1
            if "level2_epistasis" in block_slices:
                E_tr_c, epi_all_c = score_oriented_epistasis_bank(c_maps_tr, gap_shells, reverse_complement=reverse_complement)
                E_va_c, _ = score_oriented_epistasis_bank(c_maps_va, gap_shells, reverse_complement=reverse_complement)
                sp2c = {sp: i for i, sp in enumerate(epi_all_c)}
                ecols = [sp2c[sp] for sp in l2_epi_specs]
                tr_blks_c[b_idx] = E_tr_c[:, ecols]
                va_blks_c[b_idx] = E_va_c[:, ecols]
                b_idx += 1
            if "level25_reextract" in block_slices and cand_l25:
                f25_tr_c = [score_monomer_pwm(oh_tr, p, reverse_complement=reverse_complement) for p in cand_l25]
                f25_va_c = [score_monomer_pwm(oh_va, p, reverse_complement=reverse_complement) for p in cand_l25]
                tr_blks_c[b_idx] = np.hstack(f25_tr_c)
                va_blks_c[b_idx] = np.hstack(f25_va_c)
            Xtr_c = np.hstack(tr_blks_c)
            Xva_c = np.hstack(va_blks_c)
            hd_c = _fit_joint_head(Xtr_c, y_tr, task, l2_reg=l2_reg)
            pv_c = _predict_head(Xva_c, hd_c)
            vl_c = _eval_val_loss(pv_c, y_va, task)
            if vl_c < best_va_loss - 1e-5:
                best_va_loss = vl_c
                best_pack = (bg_sc, z_sh, cand_l1, cand_l25, hd_c, pv_c)

        if best_pack is not None:
            best_bg, best_z, l1_pwms, l25_pwms, final_head, pred_crys_va = best_pack
            # Re-score updated blocks so X_full_tr / X_full_va stay consistent for RepProp!
            b_idx = 0
            c_maps_tr, c_maps_va = [], []
            if "level0_multiscale" in block_slices:
                b_idx += 1
            if "level1" in block_slices:
                f1_tr_c, f1_va_c = [], []
                for p in l1_pwms:
                    ft_tr, mp_tr = score_monomer_pwm(oh_tr, p, reverse_complement=reverse_complement, return_maps=True)
                    ft_va, mp_va = score_monomer_pwm(oh_va, p, reverse_complement=reverse_complement, return_maps=True)
                    f1_tr_c.append(ft_tr); c_maps_tr.append(mp_tr)
                    f1_va_c.append(ft_va); c_maps_va.append(mp_va)
                X_tr_blocks[b_idx] = np.hstack(f1_tr_c)
                X_va_blocks[b_idx] = np.hstack(f1_va_c)
                b_idx += 1
            if "level2_bipartite" in block_slices:
                b_idx += 1
            if "level2_epistasis" in block_slices:
                E_tr_c, epi_all_c = score_oriented_epistasis_bank(c_maps_tr, gap_shells, reverse_complement=reverse_complement)
                E_va_c, _ = score_oriented_epistasis_bank(c_maps_va, gap_shells, reverse_complement=reverse_complement)
                sp2c = {sp: i for i, sp in enumerate(epi_all_c)}
                ecols = [sp2c[sp] for sp in l2_epi_specs]
                X_tr_blocks[b_idx] = E_tr_c[:, ecols]
                X_va_blocks[b_idx] = E_va_c[:, ecols]
                b_idx += 1
            if "level25_reextract" in block_slices and l25_pwms:
                X_tr_blocks[b_idx] = np.hstack([score_monomer_pwm(oh_tr, p, reverse_complement=reverse_complement) for p in l25_pwms])
                X_va_blocks[b_idx] = np.hstack([score_monomer_pwm(oh_va, p, reverse_complement=reverse_complement) for p in l25_pwms])
            X_full_tr = np.hstack(X_tr_blocks)
            X_full_va = np.hstack(X_va_blocks)
            n_after = sum(int(np.sum(np.abs(p) > 1e-6)) for p in (l1_pwms + l25_pwms))
            cols_zeroed = sum(int(np.sum(np.max(np.abs(p), axis=1) <= 1e-6)) for p in (l1_pwms + l25_pwms))
            hypersphere_compression = dict(
                applied=True,
                space="count",
                bg_scale=float(best_bg),
                hypersphere_z=float(best_z),
                cols_zeroed=int(cols_zeroed),
                cols_total=int(cols_total),
                entries_before=int(n_before),
                entries_after=int(n_after),
                entries_total=int(n_total),
                pct_zeroed=round(100.0 * (1.0 - float(n_after) / max(1, n_before)), 2),
                val_loss_before=round(base_va_loss, 5),
                val_loss_after=round(best_va_loss, 5),
            )
        else:
            hypersphere_compression = dict(
                applied=False, space="count", bg_scale=0.0, hypersphere_z=0.0,
                cols_zeroed=0, cols_total=int(cols_total), entries_before=int(n_before),
                entries_after=int(n_before), entries_total=int(n_total), pct_zeroed=0.0,
                val_loss_before=round(base_va_loss, 5), val_loss_after=round(base_va_loss, 5),
            )

    # --- Optional LEVEL 2b (Spectral Representation Proposal) & LEVEL 3 (Anchored 3-Way) ---
    # Builds a compact semantic anchor matrix S from [OOF Level-0 score, base/run anchors,
    # Level-1 & Level-2.5 PWM Boltzmann LSE scores] and discovers nonlinear saturation,
    # chromatin-gated TF regulation, TF-TF epistasis, and motif-anchored 3-way modules.
    rep_prop_model = None
    anchored_3way_model = None
    pred_crys_tr = _predict_head(X_full_tr, final_head) if X_full_tr.shape[1] > 0 else pred0_tr
    if (propose_representations or anchored_3way) and task == "regression" and X_full_tr.shape[1] > 0:
        anchor_tr_cols: List[np.ndarray] = []
        anchor_va_cols: List[np.ndarray] = []
        if l0_active and p0_oof_tr is not None and L0_tr is not None:
            anchor_tr_cols.append(p0_oof_tr.reshape(-1, 1))
            if has_val and p0_va_l0 is not None:
                anchor_va_cols.append(p0_va_l0.reshape(-1, 1))
            # Key coarse composition anchors: first 2 base freqs + last 2 run lengths
            c_idx = [0, 1, L0_tr.shape[1] - 2, L0_tr.shape[1] - 1]
            c_idx = [i for i in dict.fromkeys(c_idx) if 0 <= i < L0_tr.shape[1]]
            anchor_tr_cols.append(L0_tr[:, c_idx])
            if has_val and L0_va is not None:
                anchor_va_cols.append(L0_va[:, c_idx])
        if "level1" in block_slices:
            s1, e1 = block_slices["level1"]
            step1 = 2 if mode == "pwm" else 1
            anchor_tr_cols.append(X_full_tr[:, s1:e1:step1])
            if has_val and X_full_va is not None:
                anchor_va_cols.append(X_full_va[:, s1:e1:step1])
        if "level25_reextract" in block_slices:
            s25, e25 = block_slices["level25_reextract"]
            step25 = 2 if mode == "pwm" else 1
            anchor_tr_cols.append(X_full_tr[:, s25:e25:step25])
            if has_val and X_full_va is not None:
                anchor_va_cols.append(X_full_va[:, s25:e25:step25])

        if anchor_tr_cols:
            S_tr = np.hstack(anchor_tr_cols)
            S_va = np.hstack(anchor_va_cols) if (has_val and anchor_va_cols) else None
            if S_tr.shape[1] >= 2:
                if propose_representations:
                    r_tr_rp = y_tr - pred_crys_tr
                    r_va_rp = (y_va - pred_crys_va) if (has_val and pred_crys_va is not None) else None
                    m_rp = layer_cake_fit_gaussian(
                        S_tr, r_tr_rp, S_va, r_va_rp,
                        max_layers=8, per_layer_k=6, l2_reg=l2_reg,
                        backtrack=True, propose_representations=True,
                        n_null=n_null, alpha=alpha, seed=seed + 701,
                    )
                    if m_rp["active_ids"] or m_rp.get("proposed_features"):
                        rep_prop_model = m_rp
                        pred_crys_tr = pred_crys_tr + m_rp["predict"](S_tr)
                        if has_val and pred_crys_va is not None and S_va is not None:
                            pred_crys_va = pred_crys_va + m_rp["predict"](S_va)
                if anchored_3way and S_tr.shape[1] >= 3:
                    r_tr_3 = y_tr - pred_crys_tr
                    r_va_3 = (y_va - pred_crys_va) if (has_val and pred_crys_va is not None) else None
                    m3 = _fit_anchored_3way_residual(
                        S_tr, r_tr_3, S_va, r_va_3, max_anchors=16, max_triples=3,
                        l2_reg=l2_reg, n_null=max(n_null, 59), alpha=alpha, seed=seed + 809,
                    )
                    if m3 is not None:
                        anchored_3way_model = m3
                        pred_crys_tr = pred_crys_tr + _predict_anchored_3way(m3, S_tr)
                        if has_val and pred_crys_va is not None and S_va is not None:
                            pred_crys_va = pred_crys_va + _predict_anchored_3way(m3, S_va)

    # Optional 1-Bit Crystal + Fluid Val-MDL Gate (dense k-mer shrinkage Fluid!)
    fluid_head = None
    fluid_gate = None
    if include_fluid and has_val:
        fluid_head = _fit_joint_head(K_tr.astype(np.float64), y_tr, task, l2_reg=0.2)
        pred_fl_va = _predict_head(K_va.astype(np.float64), fluid_head)
        fluid_gate = crystal_fluid_mdl_gate(
            pred_crys_va, pred_fl_va, y_va,
            regression=(task == "regression"),
        )

    return dict(
        mode=mode,
        task=task,
        alphabet=alphabet,
        alphabet_size=A,
        reverse_complement=reverse_complement,
        k=k,
        flank=flank,
        half_k=half_k,
        flank_half=flank_half,
        gap_shells=tuple((name, tuple(g)) for name, g in gap_shells),
        canon_k=canon_k,
        rep_k=rep_k,
        canon_pair=canon_pair,
        rep_pair=rep_pair,
        l0_active=l0_active,
        l0_head=l0_head,
        l1_cids=l1_cids,
        l1_pwms=l1_pwms,
        l2_bipartite=l2_bipartite,
        l2_epi_specs=l2_epi_specs,
        l25_cids=l25_cids,
        l25_pwms=l25_pwms,
        block_slices=block_slices,
        n_crystal_features=int(X_full_tr.shape[1]),
        head=final_head,
        rep_prop_model=rep_prop_model,
        anchored_3way_model=anchored_3way_model,
        fluid_head=fluid_head,
        fluid_gate=fluid_gate,
        hypersphere_compression=hypersphere_compression,
    )


def transform_hierarchical_pwm(model: Dict[str, object], seqs: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Crystal feature matrix (and canonical k-mer matrix) for new sequences."""
    A = int(model["alphabet_size"])
    mode = str(model["mode"])
    rc = bool(model["reverse_complement"])
    k = int(model["k"])
    half_k = int(model["half_k"])
    gap_shells = model["gap_shells"]

    ints, _ = encode_sequences(seqs, alphabet=model["alphabet"], alphabet_size=A)
    oh = _ints_to_onehot(ints, A) if mode == "pwm" else None
    K_mat = count_canonical_kmers(ints, k, A, model["canon_k"], len(model["rep_k"]))

    blocks: List[np.ndarray] = []
    l1_maps: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []

    if model.get("l0_active"):
        blocks.append(_multiscale_level0_features(ints, A, rc))

    if model["l1_cids"]:
        if mode == "pwm":
            f1 = []
            for pwm in model["l1_pwms"]:
                ft, mp = score_monomer_pwm(oh, pwm, reverse_complement=rc, return_maps=True)
                f1.append(ft)
                l1_maps.append(mp)
            blocks.append(np.hstack(f1))
        else:
            blocks.append(K_mat[:, model["l1_cids"]].astype(np.float64))

    if model["l2_bipartite"]:
        if mode == "pwm":
            f2a = [
                score_bipartite_pwm(oh, wl, wr, half_k, gap_shells[s_idx][1], reverse_complement=rc)
                for s_idx, _, wl, wr in model["l2_bipartite"]
            ]
            blocks.append(np.hstack(f2a))
        else:
            G_mat = count_dyadic_gapped_shards(ints, half_k, A, gap_shells, model["canon_pair"], len(model["rep_pair"]))
            n_cp = len(model["rep_pair"])
            cols = [s_idx * n_cp + pcid for s_idx, pcid, _, _ in model["l2_bipartite"]]
            blocks.append(G_mat[:, cols].astype(np.float64))

    if model["l2_epi_specs"] and mode == "pwm" and l1_maps:
        E_all, epi_all = score_oriented_epistasis_bank(l1_maps, gap_shells, reverse_complement=rc)
        spec_to_col = {sp: i for i, sp in enumerate(epi_all)}
        cols = [spec_to_col[sp] for sp in model["l2_epi_specs"]]
        blocks.append(E_all[:, cols])

    if model["l25_cids"]:
        if mode == "pwm":
            blocks.append(np.hstack([
                score_monomer_pwm(oh, pwm, reverse_complement=rc) for pwm in model["l25_pwms"]
            ]))
        else:
            blocks.append(K_mat[:, model["l25_cids"]].astype(np.float64))

    X_crys = np.hstack(blocks) if blocks else np.zeros((len(ints), 0), dtype=np.float64)
    return X_crys, K_mat


def _build_anchor_matrix(model: Dict[str, object], X_crys: np.ndarray) -> Optional[np.ndarray]:
    bs = model.get("block_slices", {})
    mode = str(model["mode"])
    cols: List[np.ndarray] = []
    if model.get("l0_active") and model.get("l0_head") is not None and "level0_multiscale" in bs:
        s0, e0 = bs["level0_multiscale"]
        L0 = X_crys[:, s0:e0]
        p0 = _predict_head(L0, model["l0_head"])
        cols.append(p0.reshape(-1, 1))
        c_idx = [i for i in dict.fromkeys([0, 1, L0.shape[1] - 2, L0.shape[1] - 1]) if 0 <= i < L0.shape[1]]
        cols.append(L0[:, c_idx])
    if "level1" in bs:
        s1, e1 = bs["level1"]
        cols.append(X_crys[:, s1:e1:(2 if mode == "pwm" else 1)])
    if "level25_reextract" in bs:
        s25, e25 = bs["level25_reextract"]
        cols.append(X_crys[:, s25:e25:(2 if mode == "pwm" else 1)])
    return np.hstack(cols) if cols else None


def predict_hierarchical_pwm(model: Dict[str, object], seqs: Sequence, use_fluid_gate: bool = True) -> np.ndarray:
    """Predict continuous target (regression) or log-odds (binary) on new sequences."""
    X_crys, K_mat = transform_hierarchical_pwm(model, seqs)
    pred_c = _predict_head(X_crys, model["head"])
    m_rp = model.get("rep_prop_model")
    m3 = model.get("anchored_3way_model")
    if m_rp is not None or m3 is not None:
        S_new = _build_anchor_matrix(model, X_crys)
        if S_new is not None:
            if m_rp is not None:
                pred_c = pred_c + m_rp["predict"](S_new)
            if m3 is not None:
                pred_c = pred_c + _predict_anchored_3way(m3, S_new)
    fg = model.get("fluid_gate")
    if use_fluid_gate and fg is not None and fg.get("use_fluid") and model.get("fluid_head") is not None:
        a = float(fg["alpha"])
        pred_f = _predict_head(K_mat.astype(np.float64), model["fluid_head"])
        return (1.0 - a) * pred_c + a * pred_f
    return pred_c
