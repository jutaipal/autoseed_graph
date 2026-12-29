# Theoretical Basis of Autoseed Feature Separation

> **Machine-checked proofs:** The 31 Lean 4 theorems referenced below (`0 sorry`, standard axioms only) and their numerical verification suite live in [`jutaipal/self-abstracting-networks` (`autoseed-math-lean4` branch)](https://github.com/jutaipal/self-abstracting-networks/tree/autoseed-math-lean4/lean4_autoseed).

---

## 1. Sparse Deconvolution & Collateral-Shift Removal

When a true causal motif $M^*$ occurs at excess rate $\lambda^*$ above a background null $P_0$, overlapping structure turns $M^*$ into a **point-spread function (PSF)** that leaks collateral enrichment into its neighbors:

* **1-step shifts (collateral overlap):** Every occurrence of $M^*$ automatically creates an occurrence of a 1-step shifted copy $w$ whenever the flanking base/node matches $w \setminus M^*$, giving $\mathbb{E}[O(w) - N(w)] = \lambda^* P_0(\text{flank})$ even though $w$ has **zero causal effect** ($Y \perp\!\!\!\perp w \mid M^*$).
* **1-edit mutants (multiplicative skirt):** Under additive binding energies or independent substitutions, 1-edit mutants inherit collateral enrichment decaying multiplicatively along each edited coordinate: $E(w) \approx C \prod_i r_i^{\mathbf{1}[w_i \neq M^*_i]}$ ($0 < r_i < 1$).

**Why exact excess counts (never ratios):** In background-corrected excess counts $E(w) = O(w) - \mathbb{E}[N(w)]$ (stored as the exact integer numerator $Z_0(w) = D \cdot O(w) - \sum_{r=1}^D N_r(w)$ in [`autoseed_graph/shoulders.py`](autoseed_graph/shoulders.py)), $M^*$ strictly dominates every 1-step shift (by $\sim 1/P_0(\text{flank}) > 1$) and every lower-affinity 1-edit mutant. Raw enrichment ratios $O(w)/\mathbb{E}[N(w)]$ can invert this order on rare flanking labels. Keeping strict **local maxima in `(1-edit + 1-shift)` excess space** therefore deconvolves the PSF in a single pass without masking/subtracting occurrences.

---

## 2. Why Collateral Shifted Features Actively Hurt Models

1. **False-positive noise & ridge dilution:** A 1-step shifted copy matches $M^*$ on true sites, *but* fires on $\sim 3\times$ more background loci where the dropped core element is wrong. Penalized learners (ridge / weight decay) split causal weight across $M^*$ and its shifts, diluting the true signal while injecting background variance (flank clutter).
2. **Causal / interventional failure:** Mutating the dropped edge of $M^*$ destroys the true motif while leaving the shifted copy intact—so a model using shifted copies misses causal mutations and predicts spurious effects on neutral flanking positions.
3. **Rare-mechanism masking & greedy-subtraction artifacts:** One abundant motif generates dozens of highly significant ($p \ll 10^{-10}$) shifted/mutant shadows that saturate top-$K$ screeners and fixed-width neural networks, while imperfect iterative subtraction leaves edge shadows or erases genuine overlapping secondary motifs.
4. **Weight-decay collapse of diluted rare features:** In multi-layer factorized heads ($u \cdot v \cdot w$) with L2 penalty $\ell$, the origin is a strict local minimum; diluting a rare feature's effective signal below $\ell$ collapses it to exact zero while abundant collateral shifts survive.

---

## 3. Formally Verified Guarantees (31 Lean 4 Theorems)

* **Local-extremum equivalence & plateaus (`Classification.lean`):** Strict 3-point local maxima/minima are algebraically equivalent to $|D| > |S|$ (`posPeak_iff_strictLocalMax`), with 3 boundary strata (`D = 0`, `D = ±|S| ≠ 0`) completing a 7-way partition (`classification_unique_exhaustive`) that formalizes plateau tie-breaking.
* **Multiplicative shoulder cancellation (`Classification.lean` & `shoulders.py`):** Naive additive curvature fails on single-motif flanks (`exponential_skirt_is_negShoulder`, `gaussian_tail_and_bell_paradox`). By contrast, the **2-edit multiplicative parallel-slope square** $f(0,0)f(1,1) - f(1,0)f(0,1)$ vanishes identically on every separable product skirt (`multiplicative_square_vanishes_on_product`), justifying the skirt predictor $\hat{a} = b \cdot c / d$ in [`shoulders.py`](autoseed_graph/shoulders.py) for isolating rare secondary motifs sitting 1–2 edits from dominant peaks without subtracting them.
* **Sharp identifiability floor & graph stability (`Identifiability.lean`, `Generalisation.lean`):** Under $K$-Lipschitz first derivative ($C^{1,1}$) and bounded noise $|\eta| \le \varepsilon$, barycentric curvature obeys the exact sharp bound $|D_{h_1,h_2}(b+\eta)| \le \frac{K h_1 h_2}{2} + 2\varepsilon$; deterministic separation is guaranteed iff $|D(s)| > K h^2 + 4\varepsilon$ and impossible at or below it (`impossibility_below_threshold`). Local curvature alone cannot distinguish center enrichment from neighbor depletion (`rejection_not_mechanism_identification`), requiring an explicit structural null. Normalized graph Laplacians preserve extremum signs and the $2\varepsilon$ noise bound (`graph_laplacian_noise_bound`), while stride-$m$ mean pooling can erase detectable fine-scale features (`recursive_avg_pooling_erases_detectable_feature`).
* **Exact finite-sample exchangeable FWER (`StatisticalCalibration.lean`):** Running the identical adaptive peak/shoulder pipeline on observed plus $R$ exchangeable null graphs guarantees $\text{FWER} \le \frac{\lfloor \alpha(R+1) \rfloor}{R+1} \le \alpha$ under arbitrary overlap and ties (`empPValue_rank_fwer_bound`), strictly requiring $R \ge \lceil 1/\alpha \rceil - 1$ (`min_replicates_required`) and permitting zero discoveries (`silent_fallback_destroys_fwer`).

---

## 4. Scope Boundaries

Autoseed separation loses identifiability or optimality when:
1. **No orthogonal flank / non-separable epistasis on a 1-edit shoulder:** A rare motif 1 edit from a dominant peak with no orthogonal flank (or strong multi-site epistasis) breaks the product-skirt square $b \cdot c / d$.
2. **Exact affinity plateaus:** Degenerate equal-affinity motifs have no strict local maximum and require connected-component tie-breaking.
3. **Dense continuous perceptual domains (e.g., natural images):** Objects undergoing continuous 3D pose, lighting, and texture warps do not decompose into sparse shift-invariant spikes above a phase-scrambled null; hard local-maximum pruning discards distributed signal there, so Autoseed features should act as compact, OOD-aware soft priors paired with richer joint models rather than standalone replacements.

---

## 5. Generalising to Continuous & Gapped Worlds (`autoseed_graph/dyadic.py`)

Cross-domain experiments (1D music quartets and 2D images) identify three structural upgrades needed when applying `autoseed_graph` beyond contiguous discrete alphabets:

1. **Isometric log-space dyadic shells:** Wiring multi-hop edges at dyadic radii ($r \in \{1, 2, 4, \dots\}$ in $\log_2$ distance or beat-time) exposes gapped/occluded constellations at $O(1)$ bits per shell while keeping fixed edges **purely geometric** (never placing node content onto fixed edges, which would freeze content inside `permuted_labels` nulls).
2. **Fiber-permutation $SE(d)$ exchangeability (`permute_fibers`):** In 1D sequences/music, a purely geometric lag $\log_2 \Delta t$ is both null-exchangeable and geometrically complete. In $d \ge 2$ Euclidean spaces (2D images, 3D proteins), purely radial shells drop relative orientation whereas freezing $\Delta\theta$ on fixed edges breaks null exchangeability. Keeping the base manifold geometry fixed (coordinates, dyadic shells) while permuting each node's fiber `(label, local_frame)` jointly and recomputing $SE(d)$-invariant edge angles restores **both** exact null exchangeability and full angular shape completeness.
3. **Homophily filtering:** On smooth spatial/temporal fields, `permuted_labels` is dominated by trivial 1-hop homotypic repeats ($c_0 = c_1$). Filtering local homotypic repeats (`filter_homotypic`) isolates heterotypic boundaries and long-range gapped constellations.
4. **Additive soft Graph-PWM scoring & CMI Layer-Cake / Fluid–Crystal boundary:** Evaluating discovered sparse seeds via exact soft matrix-trace contractions (`soft_graph_pwm_scores`) removes exact-isomorphism cliffs under continuous warps. Sequential conditional-mutual-information (CMI) peeling with joint back-solving resolves masked multi-layer structure down to the search-calibrated sampling floor, while the MDL Fluid-vs-Crystal phase boundary ($\Delta_{\text{vol}}(S^*; s, d) = \log_2 d + \log_2 \binom{d}{s}$) defines where sparse Autoseed peaks stop and dense continuous shrinkage takes over.

---

## 6. Hierarchical Layer-Cake Abstraction, Residual Unmasking & Epistasis (`autoseed_graph/layer_cake.py`)

Running a flat Layer-Cake inside one fixed discrete basis $\mathcal{B}_0$ (e.g., exact $k$-mers) is bounded by $\operatorname{span}(\mathcal{B}_0)$: degenerate motifs fragment across dozens of variants that individually fall below the sampling floor. A **Hierarchical Layer-Cake Abstractor** instead alternates **representation-lifting abstraction**, **model subtraction**, and **joint multi-level back-solve**:

$$\text{Level } d \text{ Discrete Shards} \xrightarrow[\text{conformal CMI floor}]{\text{Autoseed Huddinge max}} \text{Continuous Abstraction } M_d \xrightarrow{\text{subtract } r^{(d)} = y - M_{1..d}} \text{Level } (d+1) \text{ Oriented Dyadic Graph} \xrightarrow{\text{Joint Back-Solve}} \text{Compose } (M_1, \dots, M_L)$$

Five formal properties govern this loop (machine-checked in `WormholeTheory.lean` Part 6, alongside Parts 1–5):

1. **Residual Unmasking SNR Boost (`residual_unmasking_snr_boost`):** When $y = M_1 + g + \varepsilon$ with orthogonal components ($\sigma_y^2 = \sigma_1^2 + \sigma_{r^{(1)}}^2$, $\sigma_1^2 > 0$), subtracting the abstracted model $M_1$ raises the residual signal-to-noise ratio of any orthogonal higher-level or secondary feature $g$ strictly by the factor $\sigma_y^2 / \sigma_{r^{(1)}}^2 = (1 - R_1^2)^{-1} > 1$.
2. **Annihilation of Main-Effect Bleed-Through (`residual_projection_annihilates_bleedthrough`):** Writing any Level-2 candidate as $g = c \cdot m_1 + g_\perp$, projecting onto the residual $r^{(1)} \perp m_1$ satisfies $\langle r^{(1)}, g \rangle = \langle r^{(1)}, g_\perp \rangle$: marginal monomer echoes vanish identically, leaving only genuine non-additive interactions.
3. **Two Regimes of Epistasis (`type2_xor_zero_marginal_nonzero_pair`):**
   * *Type I (cooperative / antagonistic epistasis between active monomers):* spotted cleanly on Level 2 via oriented spaced Level-1 complexes (4 DNA strand orientations $\times$ dyadic spacing shells; 2D $SE(2)$ fiber pairs) once $M_1$ is subtracted.
   * *Type II (pure XOR / obligate heterodimers with strictly zero monomer main effects, $f_a = f_b = 0$):* invisible to Level-1 monomer screens, so Level 2 must also screen raw **dyadic gapped shards** directly on $r^{(1)}$ and expand them into continuous **Bipartite Gapped PWMs** (two coupled half-site PWMs across a dyadic gap shell).
4. **Small-$n_{\text{pos}}$ Rademacher Self-Censorship & Exact Conditional Nulls (`rademacher_rare_positive_leverage_ratio`):** Under binary imbalance ($0 < p_0 < \tfrac{1}{2}$), Rademacher residual sign-flips assign conditional variance $(1 - p_0)^2$ to positives vs. $p_0^2$ to negatives—exceeding true Fisher variance $p_0(1 - p_0)$ by $(1 - p_0)/p_0 > 1$. For $n_{\text{pos}} \le 5$, flipping the positive residuals aligns all signs with probability $2^{-(n_{\text{pos}}-1)} \ge 0.0625 > 0.05$, self-censoring even strong true features. Defaulting to `null_mode="model_score"` (exact label permutation when $p$ is constant; exact conditional $\text{Bernoulli}(p_i)$ / $\text{Categorical}(p_i)$ draws otherwise) with intercept-orthogonal Rao features $F_{\text{eff}} = F - \mathbb{E}_v[F]$, plus pooled multiclass CMI via the exact multinomial Moore-Penrose identity $\frac{1}{2\ln 2}\sum_c g_{mc}^2 / (\sum_i p_{ic} F_{\text{eff},im}^2)$ (`layer_cake_fit_multiclass`), restores both calibration and power.
5. **Per-Level Crystal + Fluid Block Gate (`block_mdl_gate_dominates_per_feature_on_collective_tail`):** Sharp sparse motifs clear per-feature conformal FWER thresholds individually, whereas smooth collective fields (weak degenerate tails, dense $k$-mer biophysics, or low-amplitude positional/architectural gradients across a promoter) consist of $K$ weak components each below the single-feature floor ($\delta < \tau$) whose collective gain still beats a 1-bit Val-MDL block switch ($K\delta > 1 + \text{header}$). Gating each smooth block with `crystal_fluid_mdl_gate` unifies both regimes without overfitting.
6. **Conformal Hypersphere Subtraction in Count Space ("Pushing Out Noise", `hypersphere_denoise_1edit`, `compress_feature_hypersphere`, `_count_space_hypersphere_log_odds`):** Raw mean-hypersphere subtraction $\max(0, O(w') - B_1)$ leaks rectified $+\sqrt{B_1}$ fluctuations in crowded low-dimensional spaces (`mean_subtraction_leaks_positive_noise`). Subtracting the matched additive background hypersphere **plus** its calibrated noise shell $\tau_{1-\alpha}$ **in raw count space before nonlinear transforms (`log`)** (`grow_monomer_pwm(..., bg_subtract_scale=..., hypersphere_z=...)`) eliminates both F03 seed-conditioning / flank-composition contamination and post-log `l1_soft` systematic shrinkage bias: pure-noise coordinates map to exact `0.0` log-odds (`conformal_soft_threshold_zeroes_noise_sphere`) while strong out-of-shell motif counts stay unbiased (`conformal_soft_threshold_preserves_strong_signal`). On linear readout heads (`layer_cake.py`), the same operator compresses Fisher-standardized weights to reduce Two-Part MDL (`hypersphere_compression_reduces_mdl_without_loss`).
