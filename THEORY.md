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
