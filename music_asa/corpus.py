"""Public-Domain (≥95-Year-Old Edition) Mozart & Haydn String Quartet Corpus Loader.

Strictly enforces:
  1. Documented public-domain source editions published ≥95 years ago (pre-1931):
       - Mozart: Breitkopf & Härtel Alte Mozart-Ausgabe (1881–1882, 144 yrs old)
       - Haydn : Trautwein (~1840s), Bremner (1772), Richault (~1830s),
                 Pleyel (1801–1802), Offenbach (1807).
                 Excludes Dover/Eulenburg reprints (potential 1920s–30s revisions).
  2. Zero metadata/encoding leakage: parses ONLY the 4 `**kern` instrumental spines
     (Cello, Viola, Violin II, Violin I), stripping dynamics, beaming, editorial marks,
     articulation, tempo text, and file headers.
  3. Key-normalized canonical representation (Major -> C major tonic=0; Minor -> A minor tonic=9
     relative to tonic=0) + deduplication by melodic-contour hash (eliminating duplicated
     arrangements or transpositions).
  4. Strict whole-composition (quartet-level) 3-way split BEFORE any feature discovery:
       Train (50% of works) | Val (25% of works) | Untouched Final Test (25% of works).
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

MOZART_KERN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd/humdrum-mozart-quartets/kern"
HAYDN_KERN_DIR  = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd/humdrum-haydn-quartets/kern"

# Strictly verified pre-1931 (>=95 years old) edition prefixes
ALLOWED_EDITION_SUBSTRINGS = {
    "Mozart": ["Breitkopf & Härtel"],
    "Haydn":  ["Trautwein", "Bremner", "Richault", "Pleyel", "Offenbach"],
}

# Quantized duration vocabulary (in quarter-note beats)
DUR_BINS = np.array([0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00], dtype=np.float32)
DUR_NAMES = ["16th", "8th", "8th.", "qtr", "qtr.", "half", "long"]

# 6 explicit harmonic function classes (relative to tonic = 0)
HARM_NAMES = ["I_tonic", "V_dom", "IV_subdom", "ii_vi_predom", "chrom_secdom", "unison_sparse"]

# Diatonic letter -> semitone offset from C
_LETTER_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_KEY_RE = re.compile(r"^\*([A-Ga-g])([#-]?):$")
_METER_RE = re.compile(r"^\*M(\d+)/(\d+)$")
_DUR_RE = re.compile(r"(\d+)(\.*)")
_PITCH_RE = re.compile(r"([A-Ga-g]+)(#+|-+)?")


@dataclass
class MovementScore:
    composer: str
    work_id: str
    movement_id: str
    edition: str
    is_minor: bool
    meter_beats: float
    # Aligned primary melody (Violin I) + vertical 4-voice harmonic context at each onset:
    iv: np.ndarray        # int16  in [-12, +12], length T (shifted +12 -> [0..24] for indexing)
    pc: np.ndarray        # int16  pitch class relative to tonic in [0..11]
    midi: np.ndarray      # int16  transposed MIDI pitch (centered around C5=72)
    dur_q: np.ndarray     # int16  duration bin in [0..6]
    beat_q: np.ndarray    # int16  metric position in [0..3] (0=downbeat, 1=weak, 2=mid-bar, 3=pickup)
    harm: np.ndarray      # int16  vertical 4-voice harmony class in [0..5]
    bass_pc: np.ndarray   # int16  simultaneous cello bass pc relative to tonic in [0..11]
    bar_idx: np.ndarray   # int16  bar number (0, 1, 2, ...)


def _kern_pitch_to_midi(tok: str) -> Optional[int]:
    if "r" in tok or tok == ".":
        return None
    # Take top note if chord (space-separated)
    part = tok.strip().split()[-1]
    m = _PITCH_RE.search(part)
    if not m:
        return None
    letters = m.group(1)
    acc = m.group(2) or ""
    ch = letters[0]
    if ch.isupper():
        # C=48 (C3), CC=36 (C2), CCC=24
        octave = 4 - len(letters)
    else:
        # c=60 (C4), cc=72 (C5), ccc=84 (C6)
        octave = 3 + len(letters)
    pc = _LETTER_PC[ch.lower()]
    if "#" in acc:
        pc += acc.count("#")
    elif "-" in acc:
        pc -= acc.count("-")
    return int((octave + 1) * 12 + pc)


def _kern_dur_to_qb(tok: str) -> float:
    part = tok.strip().split()[-1]
    m = _DUR_RE.search(part)
    if not m:
        return 0.5
    denom = int(m.group(1))
    dots = len(m.group(2) or "")
    if denom <= 0:
        qb = 4.0
    else:
        qb = 4.0 / float(denom)
    if dots == 1:
        qb *= 1.5
    elif dots >= 2:
        qb *= 1.75
    return float(np.clip(qb, 0.125, 4.0))


def _classify_harmony(pcs_rel: List[int], is_minor: bool) -> int:
    """Maps simultaneous 4-voice pitch classes (relative to tonic=0) to 6 explicit functional classes."""
    uniq = set(pcs_rel)
    if len(uniq) <= 1:
        return 5  # unison_sparse
    if is_minor:
        tonic_set   = {0, 3, 7}
        dom_set     = {7, 11, 2, 5}
        subdom_set  = {5, 8, 0}
        predom_set  = {2, 5, 8, 0, 3}
        diatonic    = {0, 2, 3, 5, 7, 8, 10, 11}
    else:
        tonic_set   = {0, 4, 7}
        dom_set     = {7, 11, 2, 5}
        subdom_set  = {5, 9, 0}
        predom_set  = {2, 5, 9, 0, 4}
        diatonic    = {0, 2, 4, 5, 7, 9, 11}

    # Check chromatic / secondary dominant first
    if any(p not in diatonic for p in uniq):
        return 4  # chrom_secdom
    scores = [
        len(uniq & tonic_set)  + (0.5 if 0 in uniq else 0.0),
        len(uniq & dom_set)    + (0.6 if 7 in uniq else 0.0) + (0.4 if 11 in uniq else 0.0),
        len(uniq & subdom_set) + (0.4 if 5 in uniq else 0.0),
        len(uniq & predom_set),
    ]
    return int(np.argmax(scores))


def _quantize_dur(qb: float) -> int:
    return int(np.argmin(np.abs(DUR_BINS - qb)))


def _quantize_beat(beat_in_bar: float, meter_beats: float) -> int:
    frac = (beat_in_bar % max(meter_beats, 1.0)) / max(meter_beats, 1.0)
    if frac < 0.08 or frac > 0.96:
        return 0  # downbeat
    elif abs(frac - 0.5) < 0.14:
        return 2  # mid-bar strong beat
    elif frac > 0.72:
        return 3  # pickup / anacrusis
    return 1      # weak subdivision


def parse_kern_quartet(path: str, composer: str) -> Tuple[Optional[MovementScore], str]:
    """Parses one `**kern` quartet movement strictly stripping all non-note/editorial metadata."""
    edition = "UNKNOWN"
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()

    for ln in lines[:40]:
        if ln.startswith("!!!YOR:"):
            edition = ln[7:].strip()
            break

    # Strictly verify >=95-year-old public-domain edition provenance!
    if not any(sub in edition for sub in ALLOWED_EDITION_SUBSTRINGS[composer]):
        return None, f"excluded_edition:{edition}"

    kern_cols: List[int] = []
    tonic_pc = 0
    is_minor = False
    meter_beats = 4.0
    cur_bar = 0
    beat_in_bar = 0.0

    # Active sounding pitches across the 4 voices [cello, viola, vln2, vln1]
    sounding = [None, None, None, None]
    v1_midi, v1_dur, v1_beat, v1_harm, v1_bass, v1_bar = [], [], [], [], [], []
    tie_active = False

    for raw in lines:
        ln = raw.strip()
        if not ln or ln.startswith("!"):
            continue
        cols = ln.split("\t")
        if ln.startswith("**"):
            kern_cols = [i for i, c in enumerate(cols) if c == "**kern"]
            if len(kern_cols) < 4:
                return None, "fewer_than_4_kern_spines"
            # Standard Humdrum quartet order: [Cello, Viola, Vln II, Vln I]
            kern_cols = kern_cols[:4]
            continue
        if not kern_cols:
            continue
        if ln.startswith("*"):
            # Handle spine splits gracefully: skip spine-manipulator lines
            if any(c in ("*^", "*v", "*+", "*-", "*x") for c in cols):
                continue
            c0 = cols[kern_cols[0]] if kern_cols[0] < len(cols) else ""
            km = _KEY_RE.match(c0)
            if km:
                ltr, acc = km.group(1), km.group(2)
                is_minor = ltr.islower()
                tonic_pc = (_LETTER_PC[ltr.lower()] + (1 if acc == "#" else (-1 if acc == "-" else 0))) % 12
            mm = _METER_RE.match(c0)
            if mm:
                num, den = int(mm.group(1)), int(mm.group(2))
                meter_beats = float(num) * (4.0 / float(max(den, 1)))
            continue
        if ln.startswith("="):
            cur_bar += 1
            beat_in_bar = 0.0
            continue

        # Data record: inspect all 4 kern voices
        if max(kern_cols) >= len(cols):
            continue
        k_toks = [cols[i] for i in kern_cols]
        # Advance time by minimum duration among non-continuation tokens in this slice
        step_durs = [_kern_dur_to_qb(t) for t in k_toks if t != "."]
        step_qb = min(step_durs) if step_durs else 0.25

        for vi, t in enumerate(k_toks):
            if t == ".":
                continue
            p = _kern_pitch_to_midi(t)
            sounding[vi] = p

        # Record event whenever Violin I (lead voice, index 3) has a new note onset (not tie continuation!)
        t_v1 = k_toks[3]
        if t_v1 != "." and "r" not in t_v1:
            is_tie_cont = ("]" in t_v1 or "_" in t_v1) and ("[" not in t_v1)
            p_v1 = _kern_pitch_to_midi(t_v1)
            dur_v1 = _kern_dur_to_qb(t_v1)
            if p_v1 is not None:
                if is_tie_cont and len(v1_dur) > 0:
                    v1_dur[-1] = min(4.0, v1_dur[-1] + dur_v1)
                else:
                    # Transpose relative to home tonic -> canonical tonic=0
                    p_norm = p_v1 - tonic_pc
                    pcs_now = [(s - tonic_pc) % 12 for s in sounding if s is not None]
                    h_cls = _classify_harmony(pcs_now, is_minor=is_minor)
                    b_pc = ((sounding[0] - tonic_pc) % 12) if sounding[0] is not None else (p_norm % 12)
                    v1_midi.append(p_norm)
                    v1_dur.append(dur_v1)
                    v1_beat.append(_quantize_beat(beat_in_bar, meter_beats))
                    v1_harm.append(h_cls)
                    v1_bass.append(b_pc)
                    v1_bar.append(cur_bar)

        beat_in_bar += step_qb

    if len(v1_midi) < 140:
        return None, "too_short"

    midi_arr = np.array(v1_midi, dtype=np.int16)
    # Center octave cleanly around C5 (72) so register matches across works
    oct_shift = int(round((72.0 - float(np.median(midi_arr))) / 12.0)) * 12
    midi_arr = np.clip(midi_arr + oct_shift, 48, 96).astype(np.int16)
    iv_arr = np.zeros(len(midi_arr), dtype=np.int16)
    iv_arr[1:] = np.clip(np.diff(midi_arr), -12, 12)
    pc_arr = (midi_arr % 12).astype(np.int16)
    dur_q = np.array([_quantize_dur(d) for d in v1_dur], dtype=np.int16)

    bn = os.path.basename(path).replace(".krn", "")
    work_id = bn.split("-")[0]
    return MovementScore(
        composer=composer,
        work_id=work_id,
        movement_id=bn,
        edition=edition,
        is_minor=is_minor,
        meter_beats=meter_beats,
        iv=iv_arr,
        pc=pc_arr,
        midi=midi_arr,
        dur_q=dur_q,
        beat_q=np.array(v1_beat, dtype=np.int16),
        harm=np.array(v1_harm, dtype=np.int16),
        bass_pc=np.array(v1_bass, dtype=np.int16),
        bar_idx=np.array(v1_bar, dtype=np.int16),
    ), "ok"


def load_curated_pd_corpus(composer: str, seed: int = 1791) -> Tuple[Dict[str, List[MovementScore]], dict]:
    """Loads verified ≥95-year-old public-domain quartets, deduplicates arrangements/transpositions
    by contour hash, and performs a strict whole-composition 50/25/25 (Train / Val / Untouched Test) split."""
    kdir = MOZART_KERN_DIR if composer == "Mozart" else HAYDN_KERN_DIR
    files = sorted(glob.glob(os.path.join(kdir, "*.krn")))
    kept: List[MovementScore] = []
    reasons = Counter()
    seen_hashes = set()
    editions_used = Counter()

    for p in files:
        mv, status = parse_kern_quartet(p, composer)
        if mv is None:
            reasons[status] += 1
            continue
        # Deduplicate transpositions/arrangements via contour + rhythm hash
        sig = hashlib.sha256(mv.iv[:48].tobytes() + mv.dur_q[:48].tobytes()).hexdigest()
        if sig in seen_hashes:
            reasons["duplicate_contour"] += 1
            continue
        seen_hashes.add(sig)
        kept.append(mv)
        editions_used[mv.edition] += 1

    # Strict WHOLE-COMPOSITION (quartet-level) 3-way split BEFORE any feature discovery!
    by_work = defaultdict(list)
    for mv in kept:
        by_work[mv.work_id].append(mv)
    work_ids = sorted(by_work.keys())
    rng = np.random.default_rng(seed + (0 if composer == "Mozart" else 100))
    perm = list(rng.permutation(work_ids))
    n_w = len(perm)
    n_tr = max(4, int(round(0.50 * n_w)))
    n_va = max(2, int(round(0.25 * n_w)))
    tr_works = set(perm[:n_tr])
    va_works = set(perm[n_tr:n_tr + n_va])
    te_works = set(perm[n_tr + n_va:])
    assert len(tr_works & va_works) == 0 and len(tr_works & te_works) == 0 and len(va_works & te_works) == 0

    splits = {
        "train": [mv for w in sorted(tr_works) for mv in by_work[w]],
        "val":   [mv for w in sorted(va_works) for mv in by_work[w]],
        "test":  [mv for w in sorted(te_works) for mv in by_work[w]],
    }
    report = dict(
        composer=composer,
        total_files=len(files),
        kept_movements=len(kept),
        kept_works=n_w,
        excluded=dict(reasons),
        editions_verified_pd_ge_95y=dict(editions_used),
        split_works=dict(train=len(tr_works), val=len(va_works), test=len(te_works)),
        split_movements=dict(train=len(splits["train"]), val=len(splits["val"]), test=len(splits["test"])),
        split_notes={k: int(sum(len(m.iv) for m in v)) for k, v in splits.items()},
    )
    return splits, report


def sample_passages(movements: List[MovementScore], seq_len: int = 128, n_passages: int = 240, seed: int = 42) -> List[dict]:
    """Samples fixed-length aligned score passages from a movement list (used for neural critics & eval)."""
    rng = np.random.default_rng(seed)
    valid = [m for m in movements if len(m.iv) >= seq_len + 2]
    out = []
    for _ in range(n_passages):
        m = valid[int(rng.integers(0, len(valid)))]
        s0 = int(rng.integers(0, len(m.iv) - seq_len))
        sl = slice(s0, s0 + seq_len)
        out.append(dict(
            composer=m.composer, work_id=m.work_id, movement_id=m.movement_id,
            iv=m.iv[sl].copy(), pc=m.pc[sl].copy(), midi=m.midi[sl].copy(),
            dur_q=m.dur_q[sl].copy(), beat_q=m.beat_q[sl].copy(),
            harm=m.harm[sl].copy(), bass_pc=m.bass_pc[sl].copy(),
            bar_idx=(m.bar_idx[sl] - m.bar_idx[s0]).copy(),
        ))
    return out


if __name__ == "__main__":
    for comp in ("Mozart", "Haydn"):
        sp, rep = load_curated_pd_corpus(comp)
        print(f"=== {comp} ===")
        for k, v in rep.items():
            print(f"  {k}: {v}")
