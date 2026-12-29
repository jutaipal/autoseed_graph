# Canonical DNA Multi-Level Hierarchical Layer-Cake Abstractor

Empirical verification of [`THEORY.md` Section 6](../../THEORY.md) and [`WormholeTheory.lean` Part 6](https://github.com/jutaipal/self-abstracting-networks/blob/music-kolmogorov-wormhole/adversarial_self_abstractor/particular/music_demo/proofs/WormholeTheory.lean) on **intact 80-bp real yeast promoters** (`deboer_glu.txt.gz`, strictly `len(seq) == 110 -> seq[17:97]`, zero padding, canonical reverse-complement SHA256 zero-leakage split: `Train=4,849 / Val=1,625 / Test=1,559`).

## Architecture (`dna_hierarchical_abstractor.py`)
1. **Level 1 ($M_1$):** Conformal `model_score` CMI Huddinge-local-max 6-mer shards $\to$ 10-bp continuous RC-symmetric PWMs (`grow_pwm` + Val-gated joint Boltzmann refinement). Subtract $M_1 \to r^{(1)}$.
2. **Level 2 ($M_2$, on $r^{(1)}$):**
   - *Type-II / obligate-dimer epistasis:* dyadic gapped `3+3` shards (`G1..G4`: `1, 2–3, 4–7, 8–15` bp) expanded into continuous **Bipartite Gapped PWMs** (coupled 5-bp half-site PWMs across each dyadic gap shell).
   - *Type-I epistasis:* **4 relative strand orientations $\times$ 4 dyadic spacing shells** over the Level-1 oriented PWM hit-graph.
   - Joint Back-Solve $(M_1, M_2)$ with consistent recomputation of Level-2 oriented maps, then subtract $M_{1..2} \to r^{(2)}$.
3. **Level 2.5 (Re-Extraction on $r^{(2)}$):** Re-screen shards on variance-reduced $r^{(2)}$ (strictly RC- & translation-invariant Crystal).
4. **Level 3 ($M_3$, on $r^{(2.5)}$):** Whole-promoter spatial zones (distal/mid/proximal to TSS) + strand polarity + 10-dim dinucleotide DNA-shape, evaluated under both per-feature FWER and a **1-Bit Val-MDL Block Gate**.
5. **1-Bit Crystal + Fluid Gate** & **Permuted-Label Null Control**.

## Verified Results (`dna_hierarchical_abstractor_summary.json`)

| Model (Exact Same Intact 80-bp `Test=1,559` Split) | Features | Val $R^2$ | Test $R^2$ (`r`) |
|---|---:|---:|---:|
| Baseline: Fluid-Only Contiguous 6-mer Ridge | 2,080 | 0.6455 | 0.6067 (0.7790) |
| `MARGINAL` Control L1+2 (No Subtraction) | 54 | 0.5942 | 0.5759 (0.7601) |
| `MARGINAL` Control L2.5 RC-Symm (No Subtraction) | 66 | 0.6155 | 0.5901 (0.7694) |
| **`SUBTRACT` Hierarchical L1+2 / L2.5 RC-Symm** | **48** | **0.6246** | **0.5962** (0.7726) |
| `SUBTRACT` Hierarchical L3 (Per-Feature FWER) | 61 | 0.6469 | 0.6205 (0.7882) |
| **`SUBTRACT` Hierarchical L3 (1-Bit Block Gate, `+111.4 b`)** | **142** | **0.6601** | **0.6326** (0.7957) |
| **`SUBTRACT` RC-Symm Crystal + 6-mer Fluid (`+139.3 b`, `a=0.6`)** | **48 + 2,080** | **0.6681** | **0.6341** (0.7974) |
| **`SUBTRACT` Full-Arch Block + 6-mer Fluid (`+88.5 b`, `a=0.4`)** | **142 + 2,080** | **0.6861** | **0.6544** (0.8097) |
| *Permuted-Label Null Control* | *0 PWMs* | *—* | **`stopped_at_L0 = True`** |

- Subtracting $M_1$ beats the matched `MARGINAL` control by **`+0.0304` Val $R^2$ / `+0.0203` Test $R^2$** at Level 1+2 (`0.5962` vs. `0.5759`) with fewer features (`48` vs. `54`), discovers canonical `G4_8_15:CGG..CCG` (`Gal4`-style zinc-cluster dimer), and still beats `MARGINAL` L2.5 (`0.5901`, `66` features).
- The 1-bit Level-3 Block Gate (`+111.4 b` Val MDL) lifts pure Crystal+Arch to `Test R² = 0.6326` (**`+0.0259` over 2,080-feature 6-mer Ridge**), and the 1-bit Crystal+Fluid hybrid hits **`Test R² = 0.6544 (r = 0.8097)`** (**`+0.0477` over 6-mer Ridge**).
