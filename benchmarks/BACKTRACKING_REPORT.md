# Selective Structural Backtracking in Layer-Cake: Experimental Evaluation

> **Scope & framing:** Controlled empirical evaluation of selective structural backtracking
> (`backtrack=True`) vs. the existing forward Layer-Cake + Joint Back-Solve solver
> (`backtrack=False`) in `autoseed_graph.layer_cake`. All results below are reproducible via
> `PYTHONPATH=. python3 benchmarks/layer_cake_backtracking_benchmark.py` (with optional
> `--yeast /tmp/yeast_real_data/deboer_glu.txt.gz`). Negative and near-neutral results are
> preserved alongside positive results for independent evaluation.

---

## 1. Research Question & Architecture

The forward Layer-Cake solver (`layer_cake_fit_gaussian` / `layer_cake_fit_binary`) performs
iterative residual CMI peeling with permutation/score null floors, Joint Back-Solve, and
validation-NLL early stopping. We tested whether **selective, cost-accounted structural
backtracking** improves held-out prediction when early greedy decisions exclude better models,
without degrading well-conditioned tasks or inflating pure-null FWER.

When `backtrack=True` (opt-in; default remains `False`), the solver adds four bounded
reconsideration mechanisms and separates **discovery** from **post-discovery consolidation**:

1. **Signal A — Sub-batch salvage on rejected layers:** When a candidate batch of size $k > 1$
   worsens validation NLL (e.g., genuine features batched with shifted impostors), individual
   candidates are evaluated sequentially and accepted only if they beat the Kraft selection tax
   $\log_2(k + 1)$ bits.
2. **Signal B — Economical adaptive-cost backward drop-one:** After accepting a layer, at most
   8 active features are probed: up to 6 flagged by an $O(N_{\text{va}} K)$ validation-gradient
   pre-filter ($w_j \cdot \partial L_{\text{va}}/\partial w_j > 0$, using hold-out or analytical
   PRESS LOO residuals) unioned with up to 6 weak conditional features ($|t_{\text{OLS}, j}| < 2.0$,
   computed from unbiased OLS rather than L2-shrunk Ridge so correlated shortcuts cannot hide
   behind Ridge weight-sharing). Eviction requires either:
   - **Active impostor:** drop improves validation NLL by more than $\log_2(n_{\text{probed}} + 1)$
     bits **and** passes a heteroscedasticity-robust paired-$t$ test across validation samples
     ($t_{\text{paired}} \ge \max(2.0, \sqrt{2 \ln(n_{\text{probed}} + 1)})$), preventing
     heavy-tail outliers from evicting strong real features; or
   - **Conditionally redundant shortcut:** $|t_{\text{OLS}, j}| < 2.0$ and drop strictly lowers
     validation NLL, unless a positively correlated same-sign active sibling ($r \ge 0.45$)
     improves validation more under weight tying than under dropping.
   Evicted IDs enter `evicted_ban` to prevent ping-pong re-entry.
3. **Signal C — Bounded provisional lookahead (`max_lookahead=1`):** When the top CMI candidate
   worsens immediate validation NLL, at most one provisional 1-step bridge is screened and
   accepted only if the joint pair beats validation NLL by $> 2.0$ bits.
4. **Signal D — Stall-only higher-order rescues:** Triggered only after 1D peeling stalls:
   - **D1 (High-correlation linear suppressor pairs):** 2-DOF orthonormal-projection CMI screen
     restricted to pairs with $|r_{ab}| \ge 0.45$ (top 48 pairs; linear suppression is
     mathematically impossible for orthogonal pairs), calibrated by exact permutation null plus
     `+2.0` bits branch tax (max 2 triggers).
   - **D2 (Sub-floor correlated cluster rescue):** Screens sign-aligned correlated inactive
     components (size $\ge 3$) with `+2.0` bits branch tax (max 1 trigger).
   - **D3 (Opt-in `allow_interactions=True`):** Budgeted pairwise product screen ($x_a x_b$) with
     `+2.5` bits branch tax (max 2 triggers). Kept `False` by default due to runtime and small-$N$
     FWER trade-offs documented below.
5. **Phase 3 — Post-discovery consolidation (`consolidate=True`):** After discovery finishes,
   positively correlated same-sign active features ($r \ge 0.45$) are tested for shared
   standardized weight tying and consolidated only when tying strictly lowers validation NLL.
   Distinct correlated features with opposing effects (`T6b`) are never merged.

---

## 2. Locked Matched-Budget Scoreboard

### 2.1 Statistical Cost of Adaptive Selection (Pure-Null FWER, 30 seeds each)

| Solver | Null $N=400, M=40$ (FP/30, mean ms) | Null $N=60, M=25$ LOO (FP/30, mean ms) |
|---|---:|---:|
| `Forward_Base` (`backtrack=False`) | `0/30` (1.9 ms) | `1/30` (0.7 ms) |
| `BT_Linear` (`backtrack=True, consolidate=False`) | `0/30` (1.7 ms) | `1/30` (1.0 ms) |
| `BT_Lin+Consol` (`backtrack=True, consolidate=True`) | `0/30` (2.2 ms) | `1/30` (1.0 ms) |
| `BT_+Interact` (`backtrack=True, allow_interactions=True`) | `0/30` (5.3 ms) | `2/30` (2.5 ms) |

Linear backtracking (`BT_Lin+Consol`) exhibits **zero observed FWER inflation** relative to
forward Layer-Cake (`0/30` at $N=400$, `1/30` at $N=60$) at `1.15–1.4×` wall time. Enabling
pairwise interactions (`allow_interactions=True`) increases null runtime `~2.8–3.6×` and nudges
small-$N$ empirical FWER from `1/30` (3.3%) to `2/30` (6.7%), justifying keeping
`allow_interactions=False` by default.

### 2.2 Progressive Counterexample Suite (5-seed mean: Test $R^2$ / traps kept / wall ms)

| Task | `Forward_Base` | `BT_Linear` | `BT_Lin+Consol` | `BT_+Interact` | `SoftFloor_EB` | Outcome |
|---|---:|---:|---:|---:|---:|---|
| `T1_Additive` | `+0.951` (t=0.0, 2.0ms) | `+0.951` (t=0.0, 3.0ms) | `+0.951` (t=0.0, 3.0ms) | `+0.951` (t=0.0, 6.7ms) | `+0.948` (t=0.0, 3.0ms) | No regression |
| `T2a_PoisonCoattail` | `+0.649` (t=5.0, 2.0ms) | **`+0.914`** (t=0.0, 4.5ms) | **`+0.914`** (t=0.0, 4.5ms) | `+0.914` (t=0.0, 7.8ms) | `+0.648` (t=5.0, 2.7ms) | **+0.265** (5/5 impostors evicted) |
| `T2b_PoisonRejected` | `+0.781` (t=4.6, 2.4ms) | **`+0.949`** (t=0.0, 4.5ms) | **`+0.949`** (t=0.0, 4.5ms) | `+0.949` (t=0.0, 8.0ms) | `+0.779` (t=5.0, 2.7ms) | **+0.168** (salvage + eviction) |
| `T3_ShortcutShift` | `+0.969` (t=1.0, 1.9ms) | **`+0.985`** (t=0.0, 2.8ms) | **`+0.985`** (t=0.0, 2.8ms) | `+0.985` (t=0.0, 6.5ms) | `+0.918` (t=1.0, 2.6ms) | **+0.016** (shortcut evicted 5/5) |
| `T4_Suppressor96` | `+0.153` (t=0.0, 1.2ms) | **`+0.760`** (t=0.0, 3.6ms) | **`+0.760`** (t=0.0, 3.6ms) | `+0.760` (t=0.0, 6.9ms) | `+0.341` (t=0.0, 2.6ms) | **+0.607** (high-corr 2-DOF pair) |
| `T5_SteppingStone` | `+0.732` (t=0.0, 2.3ms) | **`+0.916`** (t=0.0, 3.6ms) | **`+0.916`** (t=0.0, 3.5ms) | `+0.916` (t=0.0, 6.9ms) | `+0.677` (t=0.0, 2.3ms) | **+0.184** (1-step bridge) |
| `T6a_SubfloorGroup` | `+0.206` (t=0.0, 1.7ms) | `+0.183` (t=0.0, 3.9ms) | `+0.187` (t=0.0, 4.5ms) | `+0.187` (t=0.0, 5.9ms) | **`+0.208`** (t=0.0, 2.2ms) | **Negative (-0.019)** — see §3 |
| `T6b_OpposingPair` | `+0.959` (t=0.0, 2.1ms) | `+0.959` (t=0.0, 2.9ms) | `+0.959` (t=0.0, 2.9ms) | `+0.959` (t=0.0, 6.6ms) | `+0.942` (t=0.0, 2.6ms) | Distinct structure preserved |
| `T7_RarePlusXOR` | `+0.148` (t=0.0, 1.8ms) | `+0.148` (t=0.0, 2.2ms) | `+0.148` (t=0.0, 2.2ms) | **`+0.902`** (t=0.0, 10.7ms) | `+0.158` (t=0.0, 2.4ms) | **+0.754** (opt-in interactions) |

### 2.3 Real Biological Regression (`T8`: Intact 80-bp Yeast Promoters, `deboer_glu.txt.gz`)

Strictly intact 80-bp cores (`len == 110 -> seq[17:97]`), zero padding, canonical reverse-complement
deduplication before splitting (`N_tr=4,819`, `N_va=1,606`, `N_te=1,608`, `M=2,080` canonical 6-mers;
`max_layers=10, per_layer_k=8`):

| Solver | Val $R^2$ | Test $R^2$ | Test $q_{99}$ | Catastrophic $>6$ | Active $k$ | Wall Time | Reconsideration Events |
|---|---:|---:|---:|---:|---:|---:|---|
| `Forward_Base` | `0.4615` | `0.4543` | `6.88` | `3.73%` | `80` | `1.96 s` | `[]` |
| `BT_Lin+Consol` | `0.4652` | `0.4550` | `6.91` | `3.86%` | `79` | `2.29 s` | `['backward_evict(1161)']` |

---

## 3. Preserved Negative, Neutral & Failure-Mode Findings

1. **Negative result on `T6a_SubfloorGroup` (`+0.206 -> +0.187`):** When a weak latent factor is
   spread across 6 noisy correlated features at low SNR ($N_{\text{tr}}=140$), hard discrete
   selection plus backward reconsideration occasionally drops or fails to rescue weak copies,
   trailing both forward selection (`+0.206`) and Empirical-Bayes smooth shrinkage (`SoftFloor_EB`,
   `+0.208`). Consolidation recovers part of the gap (`+0.183 -> +0.187`), but `soft_floor=True`
   remains the stronger choice for low-SNR correlated weak-signal regimes.
2. **Near-neutral result on real yeast 6-mers (`T8`):** On large-$N$ well-conditioned additive
   6-mer regression, backtracking adds `+0.33 s` (`+17%` wall time), moves Test $R^2$ by
   `+0.0007` (`0.4543 -> 0.4550`), and slightly widens tail error (`q99: 6.88 -> 6.91`,
   `cat>6: 3.73% -> 3.86%`). Forward Layer-Cake + Joint Back-Solve is already near-sufficient on
   well-conditioned additive tasks.
3. **Two failure modes discovered during development and explicitly fixed:**
   - **Validation-hill-climbing & heavy-tail outlier eviction (caught on `T8`):** An earlier
     unconstrained backward-drop pass (testing all $K$ features with zero adaptive tax) overfit
     validation and dropped yeast Test $R^2$ from `0.4529 -> 0.4438`. Even with the
     $\log_2(n_{\text{probed}}+1)$ bit tax, heavy-tailed GC repeat 6-mers (`CCCCGG`, `CGCGCC`,
     training $|t| > 5$) still triggered raw Gaussian-NLL bit swings $> 3$ bits from 2–3 outlier
     sequences (`paired_t = +0.73`), causing Test $R^2$ to drop `0.4543 -> 0.4387`. Adding the
     heteroscedasticity-robust paired-$t$ validation guard eliminated these false evictions
     completely while keeping 100% impostor rejection on `T2a/T2b`.
   - **Ridge-shrinkage masking of redundant shortcuts (caught on `T3`):** Computing backward
     $t$-statistics from L2-shrunk Ridge weights inflated the completely redundant Layer-1
     shortcut's apparent $|t|$ to `4.1–6.5` (because Ridge prefers spreading weight across
     correlated proxies). Switching the conditional redundancy test to unbiased OLS partial
     $t$-statistics ($K < N_{\text{tr}} - 5$) restored 5/5 shortcut eviction on `T3`
     (`+0.969 -> +0.985`, traps `1.0 -> 0.0`).
4. **Interaction search trade-off (`T7` vs. `T0b`):** Pairwise multiplicative rescue lifts pure
   XOR from `+0.148 -> +0.902`, but costs `~3×` runtime and raises small-$N$ null false-positive
   rate (`1/30 -> 2/30`), so it is strictly opt-in (`allow_interactions=False`).
