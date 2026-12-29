# ASA-V2: Whole-Piece Hierarchical Q–A Grammar & Empirical Kolmogorov Structure Function `h_x(k)`

**Branch:** `adversarial-music-abstractor` (`autoseed_graph`) · **Date:** 2026-12-29

## 1. Physics Framework: Most Likely Model of Description Length `k` from Whole Observations
Given a whole observed trajectory/corpus `x`, statistical physics and algorithmic information theory unify model discovery via four tightly linked formalisms:
1. **Kolmogorov Structure Function `h_x(k)`** (Kolmogorov 1974; Vereshchagin & Vitányi 2004): `h_x(k) = min_{M: L(M) <= k} [-log2 P_M(x)]`. Each genuine structural law appears as a sharp knee where `-dh/dk > 1` (each bit of model complexity saves >1 bit of data surprise).
2. **Statistical Mechanics of Models & Bayesian Occam's Razor** (Balasubramanian 1997): `P(M_k | x) ∝ exp(-MDL(M_k, x))`, treating total description length as a free energy over model space.
3. **Computational Mechanics (`ε`-Machines) & Predictive Information Scaling** (Crutchfield & Young 1989; Bialek, Nemenman & Tishby 2001): Short-fragment local models have bounded excess entropy `E` (saturating within 1–2 bars), whereas whole Mozart/Haydn movements (`median 411–484 notes, 91–106 bars`) maintain strong bar-level cosine self-similarity out to **lag 4 (`0.355`), lag 8 (`0.340`), and lag 16 bars (`0.305`)**.
4. **Maximum Caliber** (Jaynes / Pressé / Frishman & Ronceray 2020): Places path-space constraints over whole trajectories (exact bar-summing meter, Q–A boundary cadences, and Exposition–Development–Recapitulation global key/theme return) rather than myopic note-to-note stepping.

## 2. Empirical Structure Function `h_x(k)` on Untouched Whole Movements

| Rung | `k` Params | Mozart Model Bits | Mozart Test `b/note` (↓) | Mozart `-dH/dk` | Haydn Test `b/note` (↓) | Haydn `-dH/dk` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `k0`: Unigram Prior | `38` | `273` | `8.0722` | — | `7.9654` | — | Notes only |
| `k1`: Pilot V1 Local Rules | `306` | `2,201` | `6.2201` | **`+7.97×`** | `6.0694` | **`+20.05×`** | Strong local syntax law |
| `k2`: +Mode & Meter Transducer | `366` | `2,633` | `6.1774` | `+0.82×` | **`6.0230`** | **`+2.19×`** | Real law (cuts Haydn MDL to `134,885b`) |
| `k3`: +Home-Key Chromatic Rule | `414` | `2,978` | `6.1964` | `-0.46×` | `6.0429` | `-1.17×` | **Honest Negative Result:** real Mozart modulates (`80.6%` home-key diatonic) |
| `k4`: +8-Bar Q–A Periods | `450` | `3,237` | `6.1830` | `+0.43×` | `6.0303` | `+0.99×` | Recovers Q–A cadence/parallelism signal |
| `k5`: +Whole-Piece Macro Form | `468` | `3,367` | **`6.1549`** | **`+1.80×`** | `6.0249` | `+0.86×` | **Lowest Mozart code length (`6.1549` vs 173k GRU `6.420`!)** |

## 3. Zero-Copy Multi-Scale Audit & Honest Trade-Offs (Mozart Untouched Test)

* **Originality (`0.1%` Copy6, `LCS = 4.8` notes):** Strictly non-copying throughout.
* **Form Critic Collapse:** Adding 8-bar Q–A periods + 24-bar Exposition–Development–Recapitulation form dropped **Mozart Whole-Piece Form AUROC from `0.99 → 0.53` (chance!)** and **Haydn Form AUROC from `1.00 → 0.71`**, while improving Mozart Micro voice-leading (`0.96 → 0.89`).
* **Honest Overdoing Diagnosis:** Hard-boosting Q–A cadences (`Q(V) = 98%`, `A(I) = 99%` vs. real Mozart's flexible `24.6% / 12.9%`) caused **Harmony AUROC** to spike back from `0.76 (k3)` to `0.99 (k5)` and kept fresh end-to-end neural critics at `0.992–0.999` — proving that Q–A cadences must be **quantified at Mozart's natural flexible cadence/modulation distribution** (rather than forced deterministically on every 4th/8th bar!) and combined with **local key-tracking modulation** (`k3` failed likelihood strictly because real Mozart modulates away from the opening key!).
