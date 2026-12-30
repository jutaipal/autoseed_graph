# Changes

## v0.1.8 (2026-12-30)

- **Layer-Cake API parity across `layer_cake_fit_binary`, `layer_cake_fit_gaussian`, and
  `layer_cake_fit_multiclass` (`autoseed_graph.layer_cake`):**
  - **`confounder_cols` parity on `layer_cake_fit_gaussian`** (forward, `backtrack=True`, and
    `propose_representations=True`): locks protected confounders into Layer 0 with a near-zero
    L2 floor (`min(l2_reg, 1e-4)` across primal Ridge, exact weighted Woodbury dual LOO, and
    hypersphere compression), never evicts confounders during pruning, backward drop-one,
    multi-group consolidation, or hypersphere compression, masks confounders out of PC/Hessian
    representation proposals, returns `confounder_ids` and `discovered_ids`, and exposes
    `predict(F_new, include_confounders=True|False)` matching `layer_cake_fit_binary`.
  - **`propose_representations=True` parity on `layer_cake_fit_binary`**: adds stall-only
    unsupervised Marchenko-Pastur spiked-PC basis (`pc_factor`/`pc_resid`, zero $y$-leakage)
    and unified spectral residual-Hessian proposals on binary residuals
    $r = y - \sigma(\eta)$, calibrated by exact joint union-max permutation and gated by
    Val/LOO MDL (returning `proposed_features`, `support_ids`, `effective_dof`,
    `interaction_pairs`, `interaction_weights`, and updated `predict_logits(F_new, include_confounders=...)`),
    while keeping `allow_interactions=True` fully backward-compatible.
  - **Confounder L2-floor, LOO, hypersphere protection, and `predict_logits` parity across
    binary & multiclass**: `_loo_bits_binary_logistic`, `_kfold_bits_binary_logistic`,
    `_hypersphere_compress_readout_binary`, `_solve_multiclass_softmax`,
    `_loo_bits_multiclass_softmax`, and `_hypersphere_compress_readout_multiclass` now honor
    `unpenalized_prefix` (`min(l2_reg, 1e-4)`) and `protected_ids`; `layer_cake_fit_multiclass`
    also exposes `predict_logits(F_new, include_confounders=True|False)`.
  - **FWER & audit verification**: verified pure-null FWER on both binary and Gaussian across
    `backtrack=True`, `propose_representations=True`, and `soft_floor=True` (both holdout and
    small-$N$ LOO), plus multi-group consolidation.

## v0.1.6–v0.1.7 (2026-12-28–2026-12-30)

- Dyadic gapped shell graphs & soft Graph-PWM scoring (`autoseed_graph.dyadic`), Layer-Cake
  CMI peeling & 1-bit Crystal/Fluid MDL gate (`autoseed_graph.layer_cake`), conformal
  hypersphere noise-push-out compression (`hypersphere_denoise_1edit`,
  `compress_feature_hypersphere`), small-$N$ analytical PRESS/Newton-LOO & Empirical-Bayes
  `soft_floor=True` (with omnibus permutation null gate), selective structural backtracking
  with multi-group consolidation & Gaussian `propose_representations=True`, binary
  `confounder_cols` & `allow_interactions=True`, and unified Hierarchical PWM Abstractor
  (`autoseed_graph.hierarchical_pwm`).

## v0.1.5 (2026-12-27)

- **2-node seed extensions (`max_step=2` in `grow`, `--max-step 2` in `mine_graph.py`):**
  at level `k`, combines exact 1-node extensions of seeds from `k - 1` and 2-node extensions
  of seeds from `k - 2` in disjoint C passes (`extend_multi_count` / `extend_multi_collect`)
  sharing one MNI/count table, bridging unenriched `(k - 1)` intermediates (e.g. closed cycles
  or 2-node cooperative relays suppressed by a competing `(k - 1)` motif). Identical results
  in C and Python for both `"sets"` and `"mni"`, with `shoulders=False` and `shoulders=True`.
- **Larger motifs (`KMAX = 16`) & pruned C canonicaliser:**
  added exact dynamic sub-cell minimum pruning, exact row-by-row sub-cell-refined lower-bound
  pruning, and exact structural-twin quotient reduction to `canon()` in `src/fastmotifs.c`
  (preserving exact canonical forms and orbits); raised C core limit from 10 to 16 nodes and
  exposed OpenMP batch `fastmotifs.canonical_many`.
- **Memory-bounded streaming null calibration (`StreamingNullStats`):**
  `fastmotifs.grow(..., shoulders=True)` and `core_extensions` now stream observed and null
  counts one graph at a time into `StreamingNullStats` (dropping peak count-dict memory from
  $O(D \cdot M)$ to $O(M)$ for large `n_null`), and `shoulders.py` uses the pruned C
  canonicaliser up to `KMAX = 16`.
- **Graph-PWMs (`graph_pwm`, `graph_pwms`):**
  extracts AutoSeed-style probabilistic graph motifs (per-node label distributions, per-edge
  state distributions, obligatory bridge edges, and Shannon information content) from each
  seed and its 1-edit neighbourhood with exact Orbit-Stabilizer multiplicity correction,
  excluding other selected peaks and shoulders so distinct rare motifs are not merged into a
  dominant peak's degeneracy model.
- **Seed-centred local extensions (`core_extensions`):**
  locally extends a single discovered `k`-node seed by 1 node across observed and null graphs
  with `added_degree` / `is_dangling_leaf` annotations and optional `min_added_degree=2`
  filtering to remove 1-edge dangling-leaf shadows on small cores.

## v0.1.4 (2026-12-27)

- Multiplicative parallel-slope shoulder detection and stratified empirical-null calibration
  (`autoseed_graph.shoulders`: `screen_motifs`, `empirical_null_stats`, `edit_neighbours`,
  `parallel_squares`): finds genuine rare motifs adjacent to abundant peaks without freezing
  or subtracting previously discovered motifs, and with no candidate-count cap.
  - Local maxima use exact integer background-corrected excess counts
    $Z_{r,k} = (D + 1) H_{r,k} - T_k$ (never enrichment ratios) at fixed size $k$.
  - Non-peak positive-excess fragments are evaluated along commuting local graph-edit squares
    (single directed/undirected edge edits and single node-label substitutions): 2-edit uphill
    squares and 1-edit uphill peak flanks with Orbit-Stabilizer conservation, signed flank sums,
    and a leave-one-out flank guard ($\ge 3$ flanks).
  - Sampling variance of large predicted skirts under clustered/overlapping occurrences is
    controlled with a Bonferroni-gated quasi-Poisson one-sided $G$-test scaled by
    permutation-invariant leave-max-out empirical overdispersion $\hat{\phi}_{\text{trim}}$.
  - Both peaks and slope residuals are calibrated against the unified stratified empirical-null
    max-statistic $M_{g,r} = \max_{k \in g} Z_{r,k}$ (preserving finite-sample exchangeability
    and FWER control under global and composite nulls).
- `graph_motifs.grow` and `fastmotifs.grow`: optional `shoulders=True`, `alpha=0.05`,
  `undirected=False`, `neighbourhood="autoseed"|"edit"`, `return_details=False` (fully
  backwards-compatible when `shoulders=False`; symmetric counting in C and Python gives
  identical results for both `"sets"` and `"mni"`).
- `examples/mine_graph.py`: `--shoulders`, `--alpha`, `--neighbourhood`.
- Tests (`tests/check_shoulders.py`, `tests/test_all.py`): exact `empirical_null_stats` vs
  dense reference and row-permutation invariance, Orbit-Stabilizer conservation and commuting
  squares, synthetic FWER/shoulder suite (global null, delta peak, 10,000:1 sharp 1-edit,
  two-rival saddle, 1%/5% fuzzy skirts, overdispersed $\phi \approx 5$ skirts, >128 candidates),
  planted signed directed (coherent + incoherent FFL in one pass) and undirected multi-label
  graphs, C == Python equivalence for `grow(..., shoulders=True)`, and `mine_graph.py --shoulders`.

## v0.1.3 (2026-12-12)

- Repeated-unit families: `twin_families` / `twin_families_many` (C) and `graph_motifs.twin_families`
  (networkx reference, identical results): for a motif and a twin role connected to every core node,
  the number of cores with at least n nodes in that role, observed and expected, for every n.
  `twin_roles(key, attached=)`. Occurrences, orbits and counts in C (`row_orbits`, `twin_counts`).
- `collapse_twins`: merge structural twins (same label, identical labelled neighbours) into one node with
  a multiplicity.
- `fastmotifs.local_maxima`: local maxima with the neighbour-group canonical forms computed in C (about
  10x faster: 70,402 fragment types in 0.8 s instead of 8.4 s); identical results to
  `graph_motifs.local_maxima`, ties included; used by `fastmotifs.grow`.
- `mine_graph.py`: `--families all3|maxima`, `--family-n-max`, `--collapse-twins`, `--group-labels`
  (nulls keep type-to-type wiring).
- Tests: families C == reference, planted bi-fans recovered (single-TF fan-outs correctly explained by
  degree), twin collapsing, C local maxima == Python (ties, mixed sizes); test extras include pandas.
- README: families and twin collapsing, E. coli results with both.

## v0.1.2 (2026-12-12)

- `support="mni"` in `count_fragments` and `grow` (C and Python): minimum-image support, the minimum over
  a fragment's node orbits (positions equivalent under its automorphisms) of the number of distinct nodes
  taking that position. A hub or hub pair with many partners counts once instead of once per node set.
  C (orbits from the canonical form) = Python reference (brute-force orbits); tests in `check_mni.py`.
- Examples take a support argument (`grn_motifs.py`, `run_celegans_grow.py`, `fly_nulls.py`).
- `examples/mine_graph.py`: mine any labelled graph from two CSV files (nodes with labels; edges with an
  optional edge label such as orientation, spacing class or sign), directed or `--undirected`, with
  keep-features rounds. Tests run it on planted directed and undirected graphs.
- `randomized_undirected`: degree-preserving null for undirected edges, swaps within edge-label groups,
  optional frozen edges.
- README rewritten: mining your own graph (TF-TF), settings guide, gene regulatory (E. coli RegulonDB,
  human CollecTRI) and connectome examples with results.
- Null graphs in C: `fastmotifs.randomized`, `randomized_undirected`, `randomized_reciprocal` (same swap
  rules as the Python versions, xoshiro256** random numbers, about 20x faster) return `NullGraph` objects
  that `count_fragments`, `grow` and `occurrences` use directly (`.to_networkx()` converts; the Python
  `grow` accepts them too). Tests: invariants, exact use in counting, and expected counts statistically
  equivalent to the Python nulls (688 fragment types, largest |z| 3.4). `mine_graph.py` uses them.
- Fix: `z_min` was ignored with `score="ratio"`; it now filters with both scores, as documented. Results
  of ratio runs with `z_min` change: maxima below the threshold are no longer reported (README updated).

## v0.1.1 (2026-12-12)

- `fastmotifs.grow`: memory-bounded. Extensions are counted in C without being stored (each (k+1)-node
  set is counted once, from its smallest seed occurrence); only occurrences of the current seeds are kept.
  Same results as before (tests: C = Python up to 6 nodes; connectome examples unchanged). Human CollecTRI
  growth to 4 nodes: 0.36 GB peak, previously out of memory.
- Examples: `ecoli_build.py` (RegulonDB), `grn_build.py` / `grn_motifs.py` (CollecTRI, E. coli),
  `fly_columns.py`, `fly_synapses.py`, `fly_geometry.py` (T4/T5 input geometry).

## v0.1.0 (2026-12-10)

First release, experimental.

- `kmer_nd`: patches of any shape in d-dimensional symbol grids; Huddinge-1 local maxima (one
  substitution or one-cell shift), optional flip/axis-swap symmetry, enrichment over background.
- `graph_motifs`: connected induced k-node fragments of labelled, signed digraphs (ESU enumeration,
  exact canonical form); local maxima under one-relabel / one-node-swap neighbours (reduces to the
  Huddinge neighbourhood on sequences); `grow` from k0 to k_max with exact counts; scores `ratio` and
  `excess` (+ `z_min`); nulls `randomized` (grouped, frozen edges), `randomized_reciprocal`,
  `permuted_labels`; `fragment_arrays`.
- `fastmotifs`: C/OpenMP core giving identical results to `graph_motifs.count_fragments` / `grow`,
  plus `occurrences` and hash-partitioned counting (`n_parts`); built at install time, serial
  without OpenMP, optional (pure Python otherwise).
- Tests (pytest, about 1 min): brute-force checks of neighbours, enumeration, canonical forms,
  1D reduction, C = Python, null models, input validation.
- Examples: XOR/OR multilayer networks, C. elegans, FlyWire optic lobe.
