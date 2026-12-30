# Layer-Cake Selective Structural Backtracking & Representation Proposal: Evaluation Report

> **Scope & framing:** Controlled empirical evaluation of (1) audit fixes & simplifications to
> selective structural backtracking (`backtrack=True`) and (2) principled representation proposal
> (`propose_representations=True`) for structures invisible to individual features and low-order
> searches. All results are reproducible via
> `PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py --baselines --yeast /tmp/yeast_real_data/deboer_glu.txt.gz`.
> Negative and near-neutral results are preserved prominently alongside gains for independent evaluation.

---

## 1. Audit Investigation & Simplifications

1. **Multiple-group consolidation defect (reproduced and fixed):**
   - *Defect:* In Phase 3 consolidation, each subsequent candidate group rebuilt `other_idx` from
     individual untied active columns, silently untying all previously accepted groups while
     `tied_groups` still listed them (e.g., on a 2-group synthetic test, `tied_groups=[[1, 0, 2], [5, 3]]`
     had standardized weights `{1: 0.443, 0: 0.479, 2: 0.219, 5: -0.454, 3: -0.454}`).
     Separately, in `val_mode="loo"`, `_eval_val_gaussian` ignored tied weights and evaluated
     untied LOO on `F_tr_aug`.
   - *Fix:* Maintain `accepted_pos_groups` across iterations, construct `Z_tr_tie` from
     `[free_cols] + [proto(g) for g in accepted_pos_groups + [grp]]` so all accepted groups stay
     simultaneously tied, enforce clique-correlation (`all(C_act[m, j] >= 0.45)`), and evaluate
     exact LOO on `Z_tr_tie` in LOO mode (verified on the exact failing seed:
     `{1: 0.3747, 0: 0.3747, 2: 0.3747, 5: -0.4574, 3: -0.4574}`, `effective_dof = 2`).
2. **Redundancy of provisional lookahead & ad-hoc cluster rescue (confirmed and simplified):**
   - *Finding:* Ablating `max_lookahead=1` vs. `max_lookahead=0` across `T1–T6b` gave **identical**
     Test $R^2$ to 4 decimal places on every task (including `T5_SteppingStone`: `+0.9162` with
     `4.6` solves vs. `4.8` solves), because in linear regression a Val-negative stepping stone
     requires feature correlation, which 2-DOF suppressor-pair screening already resolves directly.
     Similarly, ad-hoc `_screen_cluster_prototypes_gaussian` (`group_rescue`) never fired on
     `T1–T8`.
   - *Simplification:* Removed provisional lookahead and ad-hoc `group_rescue` from Gaussian
     backtracking (reducing code complexity and solve overhead).

---

## 2. When Backtracking Is Sufficient vs. When a New Representation Must Be Proposed

| Regime | Example Tasks | Sufficient Mechanism | Why |
|---|---|---|---|
| **Well-conditioned additive** | `T1_Additive`, `T8_Yeast (L=10)` | Forward Layer-Cake (`backtrack=False`) | Marginals align with conditional signal; greedy peeling + Joint Back-Solve is already near-sufficient. |
| **Mis-ordered / corrupted linear span** | `T2a/T2b` (poisoned batches), `T3` (shifted shortcut), `T4` ($\rho=0.96$ suppressor), `T5` (stepping stone) | Selective Backtracking (`backtrack=True`) | Signal lives in the linear span of existing columns; sub-batch salvage, Val-gradient + unbiased-OLS backward eviction (with paired-$t$ outlier guard), and correlated 2-DOF pair screening suffice. |
| **Confounder-masked multi-way linear ($r \ge 2$)** | `H1_MultiConf` (3-way contrast behind 3 confounders) | Unsupervised Spiked-PC Representation (`propose_representations=True`) | 2-feature pairs cannot cancel $\ge 2$ confounders. Unsupervised Marchenko-Pastur spiked-PC projection $X_{\perp} = Z - Z V_r V_r^\top$ uses zero $y$-information (exact permutation FWER) and exposes the contrast. |
| **2nd-order nonlinear / subspace / regime-gated** | `T7` (2-XOR), `H2` (rotated quadratic), `H3` (radial energy), `H4` (regime-gated linear), `H5` (radial threshold), `T8_Yeast (L=25)` | Spectral Residual-Hessian Representation (`propose_representations=True`) | Every 1D linear marginal is $0$; linear backtracking has $R^2 = 0$. Residual Hessian $H_r = \frac{1}{N} Z^\top \text{diag}(\tilde{r}) Z$ calibrated by exact joint union-max permutation across `(diag, off, spec)` proposes compact `radial_norm`, `radial_step`, `bilinear_pair`, `quad_subspace`, or `regime_gate` features gated by Val/LOO MDL. |
| **Higher-order balanced parity ($k \ge 3$)** | `H6_3WayXOR` ($x_0 x_1 x_2$ on uniform $\pm 1$) | **Neither backtracking nor $O(NM^2)$ spectral proposals** | Exact SQ / 2nd-moment barrier ($I(y; x_j)=I(y; x_a, x_b)=0$, $H_r = 0$). Requires $O(M^3)$ combinatorial search or domain/graph locality priors. |

---

## 3. Five-Axis Matched-Budget Evaluation

### 3.1 False Discoveries (Pure-Null FWER, 30 seeds each)

| Solver | Null $N=400, M=40$ | Null $N=60, M=25$ (LOO) | Spiked-$X$ Null ($r=3, N=300$) |
|---|---:|---:|---:|
| `Forward` (`backtrack=False`) | `0/30` (1.6 ms) | `1/30` (0.7 ms) | — |
| `BT_Clean` (`backtrack=True`) | `0/30` (1.8 ms) | `1/30` (1.0 ms) | — |
| `BT+RepProp` (`propose_representations=True`) | **`0/30`** (11.0 ms) | **`1/30`** (4.5 ms) | **`0/30`** |

> **Calibration note:** An earlier prototype calibrated the 3 Hessian channels separately at `alpha=0.05`, causing `N=60` null FWER to drift to `4/30` (13.3%). Replacing separate thresholds with exact joint union-max standardized permutation across `(diag, off, spec)` at `alpha / 2` restored exact null calibration (`1/30` at $N=60$, `0/30` at $N=400$, `0/30` on spiked-$X$ null).

### 3.2 Predictive Performance, Structural Recovery & Description Length (5-seed mean: Test $R^2$ / Support F1 / $k_{\text{eff}}$)

| Task | `Forward` | `BT_Clean` | `BT+RepProp` | `LassoCV` | `RidgeCV` | `RF` | `GBR` | `MLP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2a_Poison` | `+0.65` F0.44 k7 | **`+0.91` F1.00 k2** | **`+0.91` F1.00 k2** | `+0.65` F0.28 k14 | `+0.65` F0.11 k35 | `+0.68` F0.75 k>9k | `+0.65` F0.69 k1681 | `+0.79` F0.00 k4417 |
| `T4_Suppr96` | `+0.15` F0.20 k0 | `+0.76` **F1.00 k2** | `+0.76` **F1.00 k2** | **`+0.83`** F0.15 k25 | `+0.82` F0.11 k35 | `+0.14` F0.68 k>9k | `+0.36` F0.83 k1659 | `-0.10` F0.00 k4417 |
| `T5_StepStone` | `+0.73` F0.80 k2 | `+0.92` **F1.00 k2** | `+0.92` **F1.00 k2** | **`+0.93`** F0.17 k22 | `+0.93` F0.12 k30 | `+0.42` F0.96 k>9k | `+0.48` F1.00 k1709 | `+0.23` F0.00 k4097 |
| `T6a_Subfloor` | **`+0.21` F0.98 k6** | `+0.19` F0.74 k4 | `+0.19` F0.74 k4 | `+0.17` F0.66 k6 | `+0.17` F0.26 k40 | `+0.13` F0.72 k>9k | `+0.02` F0.47 k1578 | `+0.05` F0.00 k4737 |
| `T7_RareXOR` | `+0.15` F0.50 k1 | `+0.15` F0.50 k1 | **`+0.92` F1.00 k3** | `+0.16` F0.39 k4 | `+0.14` F0.21 k25 | `+0.17` F0.28 k>9k | `+0.23` F0.38 k1697 | `+0.78` F0.00 k3777 |
| `H1_MultiConf` | `+0.01` F0.10 k0 | `+0.47` F0.56 k6 | `+0.72` **F0.59 k11** | **`+0.87`** F0.16 k36 | **`+0.87`** F0.14 k40 | `+0.04` F0.68 k>9k | `+0.07` F0.47 k1726 | `+0.22` F0.00 k4737 |
| `H2_RotQuad` | `-0.00` F0.00 k0 | `-0.00` F0.00 k0 | **`+0.97` F1.00 k11** | `-0.01` F0.16 k0 | `-0.02` F0.21 k35 | `+0.21` F0.94 k8438 | `+0.34` F0.96 k1646 | `+0.26` F0.00 k4417 |
| `H3_RadialShl` | `-0.01` F0.00 k0 | `-0.01` F0.00 k0 | **`+0.98` F1.00 k3** | `-0.01` F0.00 k0 | `-0.02` F0.25 k35 | `+0.58` F1.00 k>9k | `+0.81` F1.00 k1756 | `+0.05` F0.00 k4417 |
| `H4_RegimeGt` | `-0.00` F0.00 k0 | `-0.00` F0.00 k0 | **`+0.93` F1.00 k4** | `-0.00` F0.00 k0 | `-0.01` F0.21 k35 | `+0.13` F0.79 k>9k | `-0.05` F0.72 k1595 | `+0.02` F0.00 k4417 |
| `H5_RadThresh` | `-0.00` F0.00 k0 | `-0.00` F0.00 k0 | **`+0.80` F1.00 k2** | `-0.00` F0.05 k1 | `-0.01` F0.21 k35 | `+0.55` F1.00 k>9k | `+0.56` F1.00 k1694 | `-0.04` F0.00 k4417 |
| `H6_3WayXOR` | `-0.01` F0.00 k0 | `-0.01` F0.00 k0 | `-0.01` F0.00 k0 | `-0.01` F0.00 k2 | `-0.01` F0.21 k25 | **`+0.14`** F0.72 k>9k | `-0.01` F0.24 k1800 | `-0.08` F0.00 k3777 |

*Mean wall-clock cost per task:* `Forward` 1.2 ms, `BT_Clean` 2.8 ms, `RidgeCV` 2.6 ms, `BT+RepProp` ~20 ms, `MLP` 79 ms, `LassoCV` 85 ms, `RF` 363 ms, `GBR` 375 ms.

### 3.3 Real Biological Regression (`T8`: Intact 80-bp Yeast Promoters, `deboer_glu.txt.gz`, `N_tr=4,819, M=2,080` 6-mers)

| Budget | Solver | Val $R^2$ | Test $R^2$ | $k_{\text{eff}}$ | Wall Time | Proposed Representations |
|---|---|---:|---:|---:|---:|---|
| `max_layers=10` | `Forward` | `0.4615` | `0.4543` | `80` | `1.80 s` | `0` |
| `max_layers=10` | `BT_Clean` | `0.4652` | `0.4550` | `79` | `2.35 s` | `0` |
| `max_layers=10` | `BT+RepProp` | `0.4652` | `0.4550` | `79` | `2.30 s` | `0` (never triggered before stall) |
| `max_layers=25` (natural stall) | `Forward` | `0.4745` | `0.4635` | `82` | `2.17 s` | `0` (stopped at L12) |
| `max_layers=25` (natural stall) | `BT+RepProp` | **`0.4859`** | **`0.4688`** | `84` | `3.71 s` | `1` (`radial_step` over 8 6-mers, `+0.0053` Test $R^2$ for `+2` DOF) |

---

## 4. Preserved Negative & Trade-Off Findings

1. **`H6_3WayXOR` (honest SQ negative boundary):** `BT+RepProp` returns `-0.007` ($k_{\text{eff}}=0$, zero false discoveries), confirming that pure uniform 3-way parity is invisible to both backtracking and $O(NM^2)$ spectral proposals (while Lasso, Ridge, GBR, and MLP also fail at `-0.08..-0.01`, and only deep RF trees obtain `+0.14` with >9,000 nodes).
2. **`H1_MultiConf` vs. dense Ridge/Lasso:** Unsupervised PC residualization lifts Layer-Cake from `+0.01` (`Forward`) and `+0.47` (`BT_Clean`) to `+0.72` with much higher structural precision (`F1=0.59, k=11`), but still trails dense `RidgeCV`/`LassoCV` (`+0.87, k=36–40, F1=0.14–0.16`), because dense L2/L1 models can cancel the 3 shared confounders using all 40 features simultaneously whereas finite-sample PCA mixes small amounts of residual signal into the top-3 PCs.
3. **`T6a_SubfloorGroup`:** Hard discrete selection (`+0.19`) still slightly trails forward (`+0.21`) and `soft_floor=True` (`+0.21`).
4. **`T8` at `max_layers=10`:** Near-neutral before 1D peeling stalls (`0.4543 → 0.4550`, slightly wider tail `q99: 6.88 → 6.91`); representation proposal only helps after 1D linear peeling reaches its natural sampling floor (`L=25`: `0.4635 → 0.4688`).
