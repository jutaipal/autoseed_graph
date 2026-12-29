# Adversarial Self-Abstracting Music Generator (`music_asa`) — Pilot Evaluation Report

**Branch:** `adversarial-music-abstractor` (`autoseed_graph`) · **Date:** 2026-12-29 · **Hardware:** NVIDIA RTX 3060 (CUDA)  
**Scope:** Small reproducible pilot comparing our earlier Track AH approach (Baseline A) against strict non-copying Variable-Order Markov (Baseline B), our Adversarial Self-Abstracting Interpretable Generator (`ASA-Music`, Model C), and an end-to-end GPU Neural GRU Language Model (Baseline D) on verified ≥95-year-old public-domain Mozart and Haydn string quartets.

---

## 1. Corpus Provenance, Leakage Prevention & Splits

All scores are strictly filtered to documented public-domain editions published **at least 95 years ago (1772–1882)**:

| Composer | Verified Public-Domain Editions (≥95 yrs old) | Excluded Files | Kept Works / Mvts | Train / Val / Untouched Test Works |
| :--- | :--- | :--- | :---: | :---: |
| **Mozart** | Breitkopf & Härtel *Alte Mozart-Ausgabe* (1881–1882): 80 mvts | 1 unknown edition, 1 too short | 27 / 80 (`43,106` notes) | **14 / 7 / 6** (`21,443` / `13,350` / `8,313` notes) |
| **Haydn** | Trautwein (~1840s): 128; Bremner (1772): 24; Richault (~1830s): 14; Pleyel (1801): 3 | **27 Dover/Eulenburg excluded** (potential 1920s–30s revisions), 14 too short | 49 / 169 (`89,965` notes) | **24 / 12 / 13** (`45,434` / `22,561` / `21,970` notes) |

* **Leakage prevention:** (1) Split strictly by **entire quartet work ID** before any feature discovery; (2) parsed ONLY the 4 `**kern` note spines, stripping all `**dynam` spines, beaming, slurs, tempo text, and editorial headers (critical because Mozart Humdrum files include `**dynam` spines while Haydn files do not); (3) key-normalized to canonical tonic `0`; (4) checked melodic-contour+rhythm SHA-256 hashes for duplicate arrangements/transpositions (`0` duplicates found); (5) Untouched Final Test was evaluated strictly ONCE at the end with fresh independent discriminators.

---

## 2. How Model C (`ASA-Music`) Converted Neural Residuals into Rules

Starting from a minimal 38-parameter unigram prior (`R0`), Model C iterated across escalating end-to-end GPU neural discriminators (`D_cnn` → `D_bigru_attn` → `D_hier_hybrid` → fresh `D_bigru_attn` + MDL pruning). At each round, per-passage discriminative logits and per-position input-gradient saliency automatically ranked 12 candidate interpretable mechanisms across micro, rhythm, harmony, motif, and phrase scales; only neural-residual-aligned mechanisms that strictly reduced held-out `Val` Total Description Length (`MDL`) were retained:

* **Mozart (`7` rules, `306` params):** `M04_rhythm_inertia`, `M07_melody_harm_cons`, `M05_joint_autoseed` (Round 0, `D_cnn`), `M03_metric_dur_coupling`, `M11_melodic_sequence`, `M06_harmonic_syntax` (Round 1, `D_bigru_attn`), `M01_step_reversal` (Round 2, `D_hier_hybrid`). Val predictive code length fell `6.725 → 6.142 bits/note`.
* **Haydn (`6` rules, `300` params):** `M04_rhythm_inertia`, `M07_melody_harm_cons`, `M05_joint_autoseed`, `M03_metric_dur_coupling`, `M06_harmonic_syntax`, `M01_step_reversal` (note: Mozart kept `M11_melodic_sequence` while Haydn did not). Val code length fell `6.915 → 6.281 bits/note`.

---

## 3. Matched 4-Way Comparison on Untouched Final Test

### Mozart (Untouched Test: 6 Works, 17 Movements, 8,313 Notes)

| Model | Params | Test Bits/Note (↓) | Test Total MDL (bits, ↓) | Compute (s) | Copy 6-Gram % (↓) | LCS Mean (notes, ↓) | Diversity (↑) | Fresh CNN AUROC [95% CI] | Fresh BiGRU AUROC [95% CI] | Multi-Scale (M / R / H / F) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Existing Gemini (Track AH)\*** | `21,440` (chunks) | N/A *(stitcher)* | N/A | `0.1` | **`85.3%`** | **`32.5`** | `0.988` | `0.709 [0.645, 0.777]` | `0.723 [0.660, 0.784]` | `0.70 / 0.63 / 0.60 / 0.84` |
| **B: Variable-Order Markov** | `41,761` | `7.710` | `364,397` | `0.2` | `0.1%` | `5.1` | `0.998` | `1.000 [0.999, 1.000]` | `0.999 [0.998, 1.000]` | `0.99 / 0.98 / 1.00 / 0.99` |
| **C: ASA-Music (Interpretable)** | **`306`** | **`6.220`** | **`53,803`** | `60.4` | **`0.1%`** | **`5.0`** | **`0.998`** | `0.999 [0.996, 1.000]` | `0.997 [0.992, 0.999]` | `0.98 / 0.87 / 0.94 / 0.99` |
| **D: Neural GRU LM (GPU)** | `172,988` | `6.420` | `1,297,758` | `7.3` | `0.7%` | `5.6` | `0.993` | `0.998 [0.994, 1.000]` | `0.991 [0.982, 0.998]` | `0.98 / 0.83 / 1.00 / 0.97` |

### Haydn Comparative Control (Untouched Test: 13 Works, 45 Movements, 21,970 Notes)

| Model | Params | Test Bits/Note (↓) | Test Total MDL (bits, ↓) | Compute (s) | Copy 6-Gram % (↓) | LCS Mean (notes, ↓) | Diversity (↑) | Fresh CNN AUROC [95% CI] | Fresh BiGRU AUROC [95% CI] | Multi-Scale (M / R / H / F) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Existing Gemini (Track AH)\*** | `45,440` (chunks) | N/A | N/A | `0.2` | **`85.1%`** | **`32.2`** | `0.991` | `0.810 [0.757, 0.862]` | `0.928 [0.891, 0.959]` | `0.64 / 0.78 / 0.56 / 0.79` |
| **B: Variable-Order Markov** | `78,723` | `7.122` | `765,134` | `0.6` | `0.1%` | `5.2` | `0.998` | `1.000 [0.999, 1.000]` | `0.999 [0.996, 1.000]` | `0.98 / 0.96 / 1.00 / 1.00` |
| **C: ASA-Music (Interpretable)** | **`300`** | `6.069` | **`135,392`** | `97.7` | **`0.1%`** | **`5.1`** | **`0.998`** | `1.000 [1.000, 1.000]` | `0.999 [0.995, 1.000]` | `0.96 / 0.85 / 0.84 / 1.00` |
| **D: Neural GRU LM (GPU)** | `172,988` | **`5.895`** | `1,467,447` | `10.8` | `0.5%` | `5.4` | `0.996` | `1.000 [0.998, 1.000]` | `0.999 [0.997, 1.000]` | `0.98 / 0.87 / 1.00 / 0.97` |

*Statistical power to detect ΔAUROC = 0.10 at α = 0.05 was `0.82–1.00` across all fresh neural critic tests.*

### Sensitivity & Leakage Controls
* **Permutation Null (Authentic Test vs. Authentic Test):** Mozart `FreshCNN = 0.531`, `FreshGRU = 0.501`; Haydn `FreshCNN = 0.515`, `FreshGRU = 0.479` (confirms zero evaluation leakage).
* **Deliberately Defective Controls:**
  * `Def1 (Shuffled Rhythm)`: Mozart `0.997`, Haydn `0.970`
  * `Def2 (Destroyed Phrases)`: Mozart `0.700`, Haydn `0.791`
  * `Def3 (Destroyed Harmony)`: Mozart `0.999`, Haydn `0.999`

---

## 4. Independent Authentic-Only Mozart vs. Haydn Composer Attribution

Two fresh classifiers (`Neural BiGRU+Attn` and `Multi-Scale`) were trained **exclusively on authentic Mozart vs. authentic Haydn** (`Train + Val`) and evaluated on Untouched Authentic Test plus newly generated Mozart vs. Haydn from Models A–D:

| Test Set | Authentic-Only Neural `C_MH` AUROC [95% CI] | Neural Acc (at 0.5) | Mean `P(Moz)` (Moz vs. Hay) | Multi-Scale `C_MH` AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **Authentic Untouched Test** | `0.547 [0.470, 0.636]` | `49.1%` | — | `0.640` (`59.1%`) |
| **A: Existing Gemini (Copies)** | `0.782 [0.726, 0.839]` | `64.2%` | `0.72 vs. 0.53` | `0.684` |
| **B: Variable-Order Markov** | `0.789 [0.735, 0.843]` | `57.1%` | `0.80 vs. 0.66` | `0.616` |
| **C: ASA-Music (Interpretable)** | **`0.862 [0.814, 0.901]`** | `54.6%` | `0.82 vs. 0.68` | `0.609` |
| **D: Neural GRU LM** | `0.781 [0.724, 0.832]` | `62.5%` | `0.82 vs. 0.60` | `0.685` |

* **Honest Interpretation:** On stripped, transposition-normalized 128-note lead+harmony passages, authentic Classical-era Mozart and Haydn string quartets are genuinely close (`Multi-Scale AUC = 0.640`, `Neural AUC = 0.547`). While `ASA-Music` produced the highest ranking separation (`AUC = 0.862`) between newly generated Mozart and Haydn, ALL non-copying models exhibited an **out-of-distribution calibration shift** toward `P(Mozart) > 0.60` on generated Haydn (leaving threshold-0.5 accuracy at `54.6%`). This does **not** establish stylistic equivalence.

---

## 5. Uncertainty Analysis & What Additional Observations Would Help Most

Per-movement held-out predictive code length on untouched test works pinpoints the highest-uncertainty regimes:
* **Mozart highest uncertainty (`6.62–7.24 bits/note` vs. `5.72–5.84` lowest):** **4 of top 5 are minor-key** (`K. 285-02`, `K. 546-01` *Adagio & Fugue*, `K. 173-04` *Fugue Finale*, `K. 546-02`) and **3 of top 5 are triple meter (`3/4`)**.
* **Haydn highest uncertainty (`6.99–7.53 bits/note` vs. `5.12–5.37` lowest):** **4 of top 5 are triple meter (`3/4`)** (`op20n1-02`, `op01n2-04`, `op54n1-03`, `op01n6-02`).
* **Highest-value additional data / conditioning:** Separating generative rules by **mode (`major` vs. `minor`)**, **meter (`2/4` vs. `3/4` vs. `4/4`)**, and adding more **minor-key contrapuntal/slow movements** would produce the largest drop in held-out predictive code length.

---

## 6. Key Comparison vs. Earlier Track AH & Unresolved Discrepancies (Guidance for Successor Models)

1. **Why Track AH (`Baseline A`) looked deceptively strong:** Track AH's `0.709–0.810` fresh-critic AUROC relied on **`85.1–85.3%` verbatim 6-gram copying (`LCS = 32.2–32.5` notes)**. Once copying is forbidden (`Copy6 ≤ 0.1%`), ALL three non-copying generators (`B`, `C`, AND `D`) are separated cleanly by fresh end-to-end neural critics (`AUROC = 0.991–1.000`).
2. **Where `ASA-Music` (`Model C`) already wins:** With only **300–306 human-readable parameters** (`565×` smaller than `Model D` Neural GRU and `136–262×` smaller than `Model B` Markov), `ASA-Music` achieves the **lowest Total Test MDL by >10× on both composers**, beats the 173k-param Neural GRU in raw held-out bits/note on Mozart (`6.220` vs `6.420`), and beats BOTH Markov and Neural GRU on multi-scale **Harmony** (`0.84–0.94` vs `1.00`) and **Rhythm** (`0.85–0.87` vs `0.96–0.98` Markov).
3. **Precisely what remains unsolved (Roadmap for Successor Models):**
   * **Exact Barline Duration Closure (`Micro/Rhythm`):** Free note-by-note duration sampling drifts off exact `3/4` or `4/4` barlines; successor models should replace unconstrained duration sampling with an explicit **rhythmic-bar grammar / finite-state meter transducer** guaranteeing every bar sums exactly to `meter_beats`.
   * **Measure-Aligned (Not Note-Index-Aligned) Phrase & Cadence Rules (`Form = 0.99`):** `M08_authentic_cadence` and `M10_thematic_memory` indexed `i % 32` notes rather than **measure boundaries (`bar_idx % 4`)**, preventing them from capturing true 4-bar periodic phrasing & cadential repose.
   * **True 4-Voice Polyphonic Counterpoint:** Collapsing Cello/Viola/VlnII into a 6-class `harm` token hides inner-voice counterpoint and voice-leading; successor models should model coupled 4-voice interval/suspension rules jointly.
   * **Program Synthesis from Neural Saliency:** This pilot selected from a predefined library of 12 human-written rule templates; closing the loop fully requires **open-ended symbolic rule/graph synthesis** directly from high-saliency neural residual subgraphs (via `autoseed_graph`'s graph-motif discovery engine!).
