# Multi-Scale Level-0, Spectral Representation Proposal & Motif-Anchored Level-3 on Real Yeast DNA

> **Scope & framing:** Controlled empirical evaluation of connecting Layer-Cake representation
> proposal (`propose_representations=True`), coarse-to-fine multi-scale symbolic composition
> (`multiscale_l0=True`), and motif-anchored Level-3 composition (`anchored_3way=True`) inside
> `autoseed_graph.fit_hierarchical_pwm` on two independent real intact 80-bp yeast promoter
> datasets plus synthetic Tier-4 boundary tests. All results are reproducible via
> `PYTHONPATH=. python3 benchmarks/yeast_multiscale_repprop_benchmark.py`. Negative and neutral
> results are preserved prominently alongside gains.

---

## 1. Key Diagnostic Finding on Real Yeast DNA

Residual anatomy on intact 80-bp yeast promoters (`deboer_glu.txt.gz`) revealed why discrete
6-mer and baseline `k=6` Crystal PWM models hit a wall around `Test R² = 0.57–0.59` while
dense 2,080 6-mer Fluid models gained `+0.04–0.05`:

1. **Coarse-scale blindness:** Global sequence composition (1-mer / 1-mer², 2-mer stacking,
   canonical 3-mer bendability/roll, and homopolymer run lengths such as Poly-A/T tracts) is
   diluted across hundreds of individual 6-mers and thus invisible to fine-grained `k=6`
   local-maximum screening. Peeling an alphabet-general coarse **Level 0** first (gated by
   exact permutation CMI and subtracted via strict 5-fold out-of-fold predictions so Level 1
   sees zero in-sample leakage) immediately unmasks fine-scale TFs and adds `+0.09` to `+0.16`
   held-out Test $R^2$.
2. **Nonlinear chromatin saturation & pioneer-factor epistasis:** Applying spectral
   residual-Hessian representation proposal (`propose_representations=True`) over the compact
   semantic anchor set `[OOF Level-0 score, coarse base/run anchors, Level-1 PWM LSE scores]`
   automatically discovers:
   - Quadratic saturation of the Level-0 chromatin score (`quad_diag`, negative curvature),
   - Pioneer-factor chromatin-opening epistasis (`bilinear_pair [L0_chromatin, GGGTAA/Reb1]`,
     negative interaction — Reb1's nucleosome-displacing effect saturates in already-open
     chromatin), and
   - Synergistic TF-TF cooperativity (`bilinear_pair [CCACCG, GCCGCC]`),
   lifting held-out Test $R^2$ by another `+0.013` to `+0.019` with just `1–2` nonlinear terms.
3. **Domain-anchored Level-3 composition (`anchored_3way=True`):** Pure unstructured 3-way
   parity (`H6a_Unanchored3XOR`) remains an exact SQ barrier (`-0.007`, zero false discoveries).
   When Level-0/1 discovery anchors the candidate pool to $\le 16$ discovered representations
   ($\binom{16}{3} \le 560$ triples, calibrated by exact residual permutation + `3.0`b tax and
   Val MDL gain $> 3.0$b), 3-way enhanceosome synergy (`H6b_Anchored3TF`) jumps from
   `+0.228 → +0.962` (`0/30` anchored-null FWER).

---

## 2. Locked Real-Data Scoreboard (Intact 80-bp Yeast Promoters, Zero Padding, Zero RC Leak)

### 2.1 Yeast Glucose Media (`deboer_glu.txt.gz`, `N_tr=4,819, N_va=1,606, N_te=1,608`)

| Configuration (`fit_hierarchical_pwm`) | Val $R^2$ | Test $R^2$ | `+Fluid` Test $R^2$ ($\alpha$) | Test $q_{99}$ | Catastrophic $>6$ | PWMs | RepProp | 3-Way | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_Base_Crystal_PWM` | `0.6125` | `0.5739` | `0.6270` (`0.5`) | `7.46` | `2.99%` | `18` | `0` | `0` | `38.8 s` |
| `2_+Multiscale_L0` | `0.7020` | `0.6666` | `0.6740` (`0.2`) | `6.91` | `2.18%` | `8` | `0` | `0` | `5.6 s` |
| `3_+SpectralRepProp` | `0.7236` | `0.6797` | `0.6870` (`0.2`) | `6.86` | `2.18%` | `8` | `2` | `0` | `5.9 s` |
| `4_+Anchored3Way` | **`0.7276`** | **`0.6834`** | **`0.6903`** (`0.2`) | **`6.71`** | **`2.18%`** | `8` | `2` | `2` | `6.2 s` |

### 2.2 Independent Yeast Complex Media (`Random_testdata_complex_media.txt`, YPD, `N_tr=1,605, N_va=535, N_te=535`)

| Configuration (`fit_hierarchical_pwm`) | Val $R^2$ | Test $R^2$ | `+Fluid` Test $R^2$ ($\alpha$) | Test $q_{99}$ | Catastrophic $>6$ | PWMs | RepProp | 3-Way | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_Base_Crystal_PWM` | `0.5117` | `0.4548` | `0.5087` (`0.3`) | `7.44` | `5.98%` | `9` | `0` | `0` | `4.1 s` |
| `2_+Multiscale_L0` | `0.6194` | `0.6191` | `0.6234` (`0.2`) | **`6.54`** | **`1.68%`** | `1` | `0` | `0` | `1.2 s` |
| `3_+SpectralRepProp` | **`0.6446`** | **`0.6376`** | **`0.6434`** (`0.1`) | `6.82` | **`1.68%`** | `1` | `1` | `0` | `0.9 s` |
| `4_+Anchored3Way` | `0.6446` | `0.6376` | `0.6434` (`0.1`) | `6.82` | `1.68%` | `1` | `1` | `0` | `0.8 s` |

---

## 3. Tier-4 Anchored vs. Unanchored 3-Way Synthetic Boundary & Null FWER

- **Pure-null random 60-bp DNA FWER (`multiscale_l0 + propose_representations + anchored_3way`):** `1/10` (calibrated near $\alpha = 0.05$).
- **Anchored-null 3-way FWER (30 seeds, 6 linear main effects, 0 true 3-way):** **`0/30`**.
- **5-seed mean Test $R^2$ comparison:**

| Task | `BT+RepProp (2nd)` | `+Anchored3Way` | `RidgeCV` | `RF` | `GBR` | `MLP` |
|---|---:|---:|---:|---:|---:|---:|
| `H6a_Unanchored3XOR` | `-0.007` | `-0.007` | `-0.057` | `+0.135` | `-0.010` | `-0.081` |
| `H6b_Anchored3TF` | `+0.228` | **`+0.962`** | `+0.159` | `+0.964` | `+0.970` | `+0.155` |

---

## 4. Preserved Negative & Neutral Findings

1. **Positional 4-bin + strand-asymmetry PWM features (`Bucket C` in residual anatomy):** Adding 95 positional/strand bins on `deboer_glu` **hurt** validation (`0.6646 → 0.6570`) and slightly dropped Test (`0.6478 → 0.6465`) due to variance inflation on 80-bp random promoters; intentionally omitted.
2. **YPD `q99` trade-off with `SpectralRepProp`:** While `SpectralRepProp` lifts YPD Test $R^2$ by `+0.0185` (`0.6191 → 0.6376`) and keeps `cat>6` flat at `1.68%`, `q99` slightly widens (`6.54 → 6.82`) due to unbounded quadratic extrapolation on extreme GC tails.
3. **Modest / zero Level-3 gains on real yeast:** `anchored_3way=True` gives a modest `+0.0037` Test $R^2$ lift on Glucose (`0.6797 → 0.6834`, 2 triples) and cleanly stops at `0` triples on smaller YPD (`N_tr=1,605`). Most real promoter variance beyond additive PWMs sits in coarse multi-scale composition (`L0`) and 2nd-order saturation/pioneer-factor epistasis (`RepProp`), not 3-way parity.
4. **Unanchored 3-way parity (`H6a_Unanchored3XOR`):** Remains an honest SQ negative boundary (`-0.007`, `0` false discoveries) when no main-effect or domain-locality anchor exists.
