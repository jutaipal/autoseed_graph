# autoseed_graph

**An experimental generalisation of Autoseed (Nitta et al. 2015, eLife) from DNA sequences to
grids and graphs.** It may be useful for mining labelled graphs such as TF-TF interaction
networks, gene regulatory networks and connectomes, but it is research code: the definitions below
are design choices that are still being evaluated, and results depend strongly on the null model.

Lab-internal; licensing to be decided.

For the mathematical basis of why `(1-edit + 1-shift)` excess local maxima and multiplicative
parallel-slope shoulders separate causal motifs from collateral shifts (with links to the 31
Lean 4 formal proofs), see [THEORY.md](THEORY.md).

## Mission & Unifying Architecture

This package serves the overarching research mission documented in
[`self-abstracting-networks/MISSION.md`](https://github.com/jutaipal/self-abstracting-networks/blob/main/MISSION.md):
**turn biology into a quantitative, predictive hard science**—maximising held-out predictive
accuracy, 1-bp variant-effect calibration, rare/masked mechanism recovery, and sample efficiency
(**nothing is sacred except predictive performance**; every algorithm here is a testable,
replaceable component).

All modules in `autoseed_graph` are stages of one unified 4-stage discovery operator:
1. **Symmetry-quotiented representation** (`kmer_nd`, `graph_motifs.canonical`/`collapse_twins`,
   `dyadic.dyadic_shell_graph`).
2. **Exchangeable null calibration & PSF deconvolution** (`graph_motifs`/`fastmotifs` nulls,
   `shoulders.screen_motifs`, `dyadic.permute_fibers`/`filter_homotypic`).
3. **Full continuous/fuzzy PWM abstraction** (`shoulders.graph_pwm`, `pwm_grow.grow_pwm`,
   `dyadic.soft_graph_pwm_scores`, `hierarchical_pwm.fit_hierarchical_pwm`).
4. **Hierarchical residual CMI peeling, joint back-solve & 1-bit Crystal/Fluid gate**
   (`layer_cake`, `hierarchical_pwm`).

**Implementation standard (no partial k-mer-only shortcuts):** Partial k-mer-only prototypes should
not be left behind as separate parallel pipelines. Full continuous/fuzzy PWM abstraction
(`mode="pwm"`) is the canonical default across both sequence (`fit_hierarchical_pwm`) and graph
(`soft_graph_pwm_scores`) engines; reverting to exact discrete k-mers/subgraphs is always exposed
as an explicit option (`mode="kmer"` / `mode="exact"`, plus `subtract=True|False` and
`include_fluid=True|False`) inside the same unified implementation for ablations and baselines.

## The idea

Autoseed picks motif seeds from sequencing data as **local maxima** of k-mer counts. A k-mer is
kept only if it is more frequent (or more enriched) than every k-mer one step away, i.e. one base
substitution or a one-base shift (Huddinge distance 1). That removes the many near-copies of each
real motif without clustering or thresholds.

autoseed_graph keeps that rule and changes what a "k-mer" is:

| | fragment | one step away |
|---|---|---|
| sequence (Autoseed) | k-mer | one substitution, or a shift by one base |
| d-dimensional grid (`kmer_nd`) | a patch of any shape (boolean mask) | one cell changed, or a one-cell shift along any axis |
| labelled graph (`graph_motifs`) | a connected k-node subgraph with node labels (e.g. TF family) and edge labels (e.g. sign, orientation) | one node relabelled, or one node removed and another added (remaining part stays connected) |

On a sequence (a directed path) the graph rule gives exactly the Huddinge distance-1
neighbourhood; the tests check this against the grid code. Graphs may be directed, undirected
(each edge stored in both directions) or both, and edge direction is part of a fragment's identity.

Around this core:

- **Growing** (`grow`): local maxima at k nodes are extended by one node at a time, re-scored, and
  the local maxima at k+1 kept, like extending a seed. Counts are exact; at k > k0 the maxima are
  taken among the grown candidates only (greedy). Extensions are counted without being stored.
  Pass `max_step=2` to also test exact 2-node extensions from level `k - 2`, bridging unenriched
  `(k - 1)`-node intermediates such as cycles or 2-node relays.
- **Calibrated shoulders** (`shoulders=True`, `screen_motifs`): detects genuine rare motifs lying
  1–2 edits from abundant peaks without subtracting or freezing previously discovered motifs, and
  with no candidate-count cap. Local maxima use exact integer background-corrected excess counts
  (never enrichment ratios), calibrated with a stratified empirical-null max-statistic across the
  observed and null graphs (streamed one null graph at a time via `StreamingNullStats`). Non-peak
  positive-excess fragments are tested against local multiplicative parallel-slope skirt predictors
  along commuting edge and node-label edits (with Orbit-Stabilizer conservation, leave-one-out
  flank guard, and quasi-Poisson overdispersion scaling $\hat{\phi}_{\text{trim}}$). For example,
  on a signed regulatory graph with both a dominant coherent feed-forward loop and a rarer
  1-sign-edit incoherent feed-forward loop, `shoulders=True` recovers both in a single pass.
- **Graph-PWMs, vertical shard, fuzzy `grow_pwm` & motif families** (`graph_pwm`, `graph_pwms`,
  `grow_pwm`, `core_extensions`, `vertical_shard=True`, `motif_families`): builds AutoSeed-style
  probabilistic graph motifs (per-node label and per-edge state probabilities with Orbit-Stabilizer
  multiplicity correction and Shannon IC) from each seed's 1-edit neighbourhood while excluding
  other selected peaks and shoulders; `vertical_shard=True` in `grow(..., shoulders=True)`
  generalises `motifscan`'s parent-anchored shard rule to graphs, suppressing passive dangling-node
  carry-over from smaller selected motifs via parent-conditional excess
  $S_{\text{vert}}(M) = \min_P (C_0(M) - \hat{f}_0 C_0(P))$ and Bonferroni-calibrated
  binomial-thinning significance; `grow_pwm` breaks past the $k(k-1)$ exact-isomorphism
  fragmentation wall to discover large ($k = 7\text{–}25+$) asymmetric circuits by freezing the
  current instances' internal edges during exchangeable reciprocal-dyad null rewiring, pooling
  fuzzy $m$-mismatch attachments (requiring $\ge 2$ matched consensus edges) with stratified FWER
  calibration, and collapsing redundant parallel and clique twins; `motif_families` groups
  overlapping induced views of one physical module by neuron-set overlap; `core_extensions` locally
  extends a single seed with `added_degree` / `is_dangling_leaf` diagnostics (`min_added_degree=2`).
- **Repeated-unit families** (`twin_families`): many motifs come in variable sizes: two TFs sharing
  n targets (bi-fan), a feed-forward loop with n shared outputs, n TFs co-regulating the same genes.
  For a motif and one of its roles whose nodes are structural twins (same label, same edges to the
  rest) and which is connected to every other node (the core), the family counts, for every distinct
  core in the data, how many nodes fill that role, and compares the number of cores with at least n
  such nodes with the null graphs, for every n. A role tied to a single core node (one TF and its n
  targets) is not reported: it measures a node's degree, which the nulls keep.
- **Dyadic gapped graphs, soft Graph-PWM & unified graph Layer-Cake bridge** (`dyadic_shell_graph`,
  `permute_fibers`, `screen_dyadic_motifs`, `filter_homotypic`, `soft_graph_pwm_scores`,
  `fit_graph_layer_cake`, `predict_graph_layer_cake`): constructs isometric $\log_2$ dyadic-shell
  graphs (1D beat/bp lags or $d$-D radial/fiber shells) with exact `permuted_labels` or $SE(d)$
  fiber-permutation (`(label, frame)`) spatial null calibration, filters trivial 1-hop homotypic
  smoothness repeats, scores discovered `k = 2, 3` motifs via additive soft matrix-trace
  contractions (`mode="pwm"` default, with `mode="kmer"` / `"exact"` option), and wires them
  directly into `layer_cake` via `fit_graph_layer_cake` / `predict_graph_layer_cake`.
- **Layer-Cake CMI peeling & Crystal/Fluid MDL gate** (`cmi_screen_binary`, `cmi_screen_multiclass`,
  `cmi_screen_gaussian`, `layer_cake_fit_binary`, `layer_cake_fit_multiclass`,
  `layer_cake_fit_gaussian`, `crystal_fluid_mdl_gate`): iterative conditional mutual information
  peeling calibrated by exact conditional score/permutation floors (`n_null=39`), Layer-1-free
  telescoping Kraft round tax (`0.0` bits at Layer 1, $\log_2(\ell(\ell-1))$ for $\ell \ge 2$),
  non-double-counting `threshold_mode="max"` default (`"additive"` optional for strict two-part
  MDL), automatic small-$N$ analytical Leave-One-Out (hat-matrix PRESS / Newton-LOO) validation
  when `F_va=None` and `N < 150`, optional Empirical-Bayes `soft_floor=True` shrinkage for
  distribution-shifted regimes, Joint Back-Solve with explaining-away pruning, and a 1-bit
  Val-MDL switch between compact interpretable Crystal models and Crystal+Fluid blends.
- **Unified Hierarchical PWM Abstractor** (`fit_hierarchical_pwm`, `predict_hierarchical_pwm`,
  `transform_hierarchical_pwm`, `huddinge_local_maxima_1d`, `grow_monomer_pwm`, `score_monomer_pwm`,
  `grow_bipartite_pwm`, `score_bipartite_pwm`): end-to-end multi-level 1D sequence engine combining
  vectorized canonical $k$-mer & dyadic gapped shard encoding, Huddinge-1 deconvolution, full
  continuous monomer PWMs (Level 1), continuous bipartite gapped PWMs & oriented dyadic PWM–PWM
  epistasis on the Level-1 residual (Level 2), residual re-extraction (Level 2.5), Joint Back-Solve,
  and optional 1-bit Crystal/Fluid gating (`mode="pwm"` default; `mode="kmer"` explicit revert option).
- **Collapsing twins** (`collapse_twins`): nodes with the same label and identical labelled neighbours
  (genes of one operon, or all targets of a TF that have no other regulator) are merged into one node
  with a multiplicity before mining, so motifs describe distinct building blocks rather than copies.
- **Counting** (`support=`): `"sets"` counts node sets, which overlap: a hub with 1,000 targets gives
  about 500,000 fan-out sets. `"mni"` (minimum-image support) counts the smallest number of distinct
  nodes filling any one position of the fragment (positions that are symmetric count as one), so
  that hub counts once.
- **Scores** against null graphs: `score="ratio"`, (obs + 1)/(exp + 1), or `score="excess"`,
  obs - exp. With `z_min`, only fragments with (obs - exp)/sqrt(exp + 1) >= z_min are scored (both scores).
- **Null models** (all keep every node's degree). `autoseed_graph.fastmotifs` has C versions of the
  first three (same swap rules, about 20x faster, returned as `NullGraph` objects that the counting
  functions use directly; `.to_networkx()` converts); the Python versions are the reference.
  - `randomized(G, group=, frozen=)`: directed edge swaps (Maslov & Sneppen 2002), only within
    groups such as (edge label) or (source type, target type, sign, spatial bin).
  - `randomized_undirected(G, group=, frozen=)`: the same for undirected edges.
  - `randomized_reciprocal(G, group=, frozen=)`: directed, also keeps each node's number of
    mutual partners (per group, preserving both unidirectional and bidirectional cell-type-pair
    degrees while keeping asymmetric mutual-pair orientations intact).
  - `permuted_labels(G, tol=, stratum=)`: the same wiring with node labels swapped (within strata)
    while the type-to-type edge table stays within `tol`.
  - `frozen` edges never move. Freezing all occurrences of the motifs found so far gives the graph
    version of motifscan's *keep-features* control: the next round finds motifs given the previous ones.

Sequence-motif tools from the same line of work: [motifscan](https://github.com/jutaipal/motifscan).

## Install

```bash
pip install "git+https://github.com/jutaipal/autoseed_graph"   # numpy, networkx; builds the C core
```

For the examples and tests, clone the repository:

```bash
git clone https://github.com/jutaipal/autoseed_graph && cd autoseed_graph
pip install ".[test,examples]"     # + pytest, pandas, pyarrow, scipy, pyjaspar
cd tests && python -m pytest -q    # about 4 minutes on 2 cores
```

The C core (`autoseed_graph.fastmotifs`) is built at install time with OpenMP if available,
otherwise serially (same results). If no C compiler works, the package still installs and
`autoseed_graph.fastmotifs` is `None`; the pure-Python `autoseed_graph.graph_motifs` has the same
functions, only slower. Tested on Linux; a CI workflow for Linux and macOS is included.

## Mining your own graph, e.g. TF-TF interactions

`examples/mine_graph.py` takes two CSV files:

```
nodes.csv                      edges.csv
id,label                       source,target,orientation
TFAP2A,AP-2                    TFAP2A,SOX2,HT
SOX2,HMG                       SOX2,ETV1,HH
...                            ...
```

Node labels are what motifs are made of (e.g. TF family or structural class). The optional edge
label (any column, any values, at most 127 distinct) can carry interaction type, orientation,
spacing class or sign. Each pair of nodes holds one edge per direction; combine several properties
of one interaction into a single label value.

```bash
python examples/mine_graph.py --nodes nodes.csv --edges edges.csv --edge-label orientation \
    --undirected --k-max 4 --n-null 50 --support mni --score ratio --min-count 10 --z-min 3 \
    --rounds 3 --out tftf_motifs.csv
```

Output: one row per local maximum with round, size k, observed and expected support, ratio, z and
the motif, e.g. `A=Homeo B=bHLH C=bZIP | A-[HT]-B A-[HH]-C B-[HT]-C`. Letters are the motif's
nodes; `-[x]-` is an undirected edge with label x, `-[x]->` a directed one.

On a synthetic undirected graph (600 TFs in 8 families, 1,500 random interactions of 3 orientation
types, plus 25 planted bHLH-bZIP-Homeo triangles with fixed orientations), the planted triangle is
the top motif with its exact orientations (25 distinct instances, 0.05 expected); five weaker maxima
come from the random interactions (5-9 instances, z 3.2-3.8). The tests run the script on planted
directed and undirected graphs. The script uses the C null graphs when the C core is available.

### Choosing settings

| choice | recommendation |
|---|---|
| node labels | families or classes with enough members; with only two or three labels (e.g. TF / gene) the space of fragments is small, almost every fragment neighbours every other, and local-maximum filtering keeps only the single best one |
| `--support` | `mni` for networks with hubs (most biological networks); `sets` counts overlapping node sets |
| `--score` | `ratio` finds rare, strongly enriched motifs (good for regulatory networks); `excess` favours abundant ones and can pick ubiquitous fan-outs |
| `--n-null`, `--z-min` | many fragment types are tested, so a few pass z >= 3 by chance. In the synthetic test above, 20 nulls and z >= 3 give 5 spurious maxima, 50 nulls give 2 (z 3.0-3.1), and 50 nulls with z >= 4 give only the planted motif; but z >= 4 also removes the real, modest E. coli feed-forward loop (z about 4). Use 50+ nulls, z >= 4 for screening, and treat motifs near the threshold as candidates; replicate data (e.g. two experiments, or left and right brain) is the best check |
| `--rounds` | keep-features rounds: each round freezes the occurrences of the motifs found so far, so motifs that were neighbours of a stronger motif can appear |
| `--shoulders`, `--alpha` | calibrated exact-excess local maxima + multiplicative parallel-slope shoulder detection (`--alpha 0.05` default): detects rare 1–2-edit neighbours of abundant motifs in one pass without freezing them, with empirical FWER control; use `--n-null 99` or more (`199` recommended) so the stratified empirical max-statistic has resolution at `alpha = 0.05` |
| `--max-step` | `1` (default) or `2`: with `2`, `grow` also tests exact 2-node extensions from level `k - 2` to bridge unenriched `(k - 1)` intermediates |
| null model | degree-preserving within edge-label groups by default; `--group-labels` also keeps type-to-type wiring (e.g. TF -> TF vs TF -> gene), recommended when node types have different roles; `--null reciprocal` (directed, no edge labels) keeps mutual pairs |
| `--collapse-twins` | merge structural twins first; recommended for gene-level regulatory networks, where operon genes are exact copies of each other |
| `--families` | `all3`: repeated-unit families for every 3-node motif with enough support; `maxima`: for the local maxima found. Written to `<out>.families.csv` (motif, core, repeated role, size n, observed and expected cores) |

From Python:

```python
import networkx as nx
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm   # C core, same results as ag.graph_motifs

# G: networkx DiGraph, node attribute "label", optional integer edge attribute (here "sign")
nulls = [fm.randomized(G, seed=s, group=lambda u, v, d: d["sign"]) for s in range(50)]   # C null graphs
res, labels = fm.grow(G, nulls, 3, 4, edge_label="sign", min_count=10, score="ratio", z_min=3,
                      support="mni")
for key, score, observed, expected in res[3]:
    node_labels, A = ag.fragment_arrays(key)   # label codes (index into labels), A[i, j] = edge i -> j

# Calibrated excess maxima + multiplicative parallel-slope shoulders (no feature subtraction):
nulls = [fm.randomized(G, seed=s, group=lambda u, v, d: d["sign"]) for s in range(199)]
res, labels, details = fm.grow(G, nulls, 3, 5, edge_label="sign", min_count=5, support="mni",
                               shoulders=True, alpha=0.05, max_step=2, return_details=True)
for r in details[3]["selected"]:
    print(r["kind"], r["observed"], r["expected"], r["predicted_skirt"], r["residual"], r["p"])
pwms = ag.graph_pwms(details[3], label_list=labels)   # probabilistic Graph-PWMs (shoulders kept separate)
```

Grid version: `ag.kmer_nd.count_patches(arrays, shape, mask=...)` and
`ag.kmer_nd.local_maxima(counts, shape, mask=...)`.

### Layer-Cake Usage & Parameter Guide (`autoseed_graph.layer_cake`)

| Regime | Recommended settings | Why |
|---|---|---|
| **High-$N$ strict FWER discovery** ($N \ge 300$) | `alpha=0.05`, `threshold_mode="max"` (or `"additive"` for strict two-part MDL), `use_kraft_round_tax=True`, `soft_floor=False`, held-out `F_va` | Conserves global pure-null FWER ($\le \alpha$) with zero Layer-1 tax (`0.0` bits at $\ell=1$, $\log_2(\ell(\ell-1))$ for $\ell \ge 2$) and recovers sparse interpretable rules without double-counting $M$-way multiplicity. |
| **Small-$N$ / distribution-shifted prediction** ($N < 150$, e.g. LOSO folds $N_{\text{tr}} \approx 35\text{–}60$) | Pass `F_va=None` with `val_mode="auto"` (auto-enables exact analytical hat-matrix PRESS LOO / Newton-LOO), `threshold_mode="max"`, and **`soft_floor=True`** (`soft_floor_temp=2.0`, optionally `alpha=0.10..0.20`) | Avoids starving `cmi_bits = N * I` by carving out a tiny validation split; `soft_floor=True` replaces the hard 0/1 CMI cliff with smooth Empirical-Bayes prior-variance weights $\pi_m = \sigma((\text{cmi}_m - \gamma\cdot\text{threshold}_m)/T)$ (effective L2 penalty $\lambda / \pi_m$) tuned via analytical Woodbury LOO, eliminating fold-to-fold feature churn under distribution shift. |
| **Rare-class multiclass** ($n_{\text{pos}} < 20$ per class) | `layer_cake_fit_multiclass` (pooled Fisher Moore-Penrose) or `null_mode="model_score"` (default) | Prevents Rademacher rare-positive residual leverage $(1-p_0)^2 \gg p_0(1-p_0)$ from self-censoring true rare-class signals. |
| **Non-greedy linear structure** (poisoned batches, misleading shortcuts, high-correlation suppressors, stepping stones) | `backtrack=True` (default `False`; `consolidate=True`) | Enables cost-accounted sub-batch salvage, validation-gradient + unbiased-OLS backward drop-one (with paired-$t$ outlier guard), correlated 2-DOF suppressor-pair rescue, and joint multi-group post-discovery weight-tying consolidation with zero observed FWER inflation. |
| **Structure invisible to 1D & low-order searches** (multi-confounder linear suppressors, rotated quadratics, radial energy/shells, regime-gated interactions, 2-XOR) | `backtrack=True, propose_representations=True` (default `False`; supported on both `layer_cake_fit_gaussian` and `layer_cake_fit_binary`) | Adds stall-only unsupervised Marchenko-Pastur spiked-PC basis (`pc_factor`/`pc_resid`, zero $y$-leakage) and unified spectral residual-Hessian proposals calibrated by exact joint union-max permutation and gated by Val/LOO MDL (keeping `allow_interactions=True` backward-compatible on binary); see [benchmarks/BACKTRACKING_REPORT.md](benchmarks/BACKTRACKING_REPORT.md) (including baselines & negative boundaries). |
| **Domain / batch confounding** (single-class or offset-shifted training domains) | `confounder_cols=[...]` (supported across `layer_cake_fit_binary`, `layer_cake_fit_gaussian`, and `layer_cake_fit_multiclass`) + `predict(..., include_confounders=False)` / `predict_logits(..., include_confounders=False)` | Locks protected confounders into Layer 0 with a near-zero L2 floor (`min(l2_reg, 1e-4)`), never evicts them during pruning, backtracking, consolidation, or hypersphere compression, returns `confounder_ids` & `discovered_ids`, and lets unseen-domain inference drop confounder contributions cleanly. |
| **`threshold_mode="max"` vs. `"additive"`** | Default `"max"` = $\max(\text{floor} + \text{round\_tax},\; \text{rule\_bits})$; use `"additive"` = $(\text{floor} + \text{round\_tax}) + \text{rule\_bits}$ only when you explicitly want signal to pay description bits *on top of* the $M$-wide permutation floor. | The permutation floor already scales as $\sim \log_2 M$; adding `rule_bits` on top double-counts multiplicity in small-$N$ regimes. |

## Gene regulatory network examples (`examples/`)

### *E. coli* K-12, RegulonDB (validation)

Data: RegulonDB 14.5.1, file `NetworkRegulatorGene` (regulator, target gene, effect +/-/dual,
confidence), fetched from the RegulonDB web service (free for academic/noncommercial use):

```bash
curl -s -X POST https://regulondb.ccg.unam.mx/graphql -H "Content-Type: application/json" \
  -d '{"query":"query { getDataOfFile(fileName: \"NetworkRegulatorGene\") { content } }"}' \
  | python -c "import json,sys; print(json.load(sys.stdin)['data']['getDataOfFile']['content'])" \
  > NetworkRegulatorGene.tsv
python examples/ecoli_build.py NetworkRegulatorGene.tsv ecoli      # TF regulators only
python examples/mine_graph.py --nodes ecoli_nodes.csv --node-id gene --edges ecoli_edges.csv \
    --edge-label sign --k-max 4 --n-null 20 --support mni --score ratio --min-count 10 --z-min 3 \
    --rounds 4 --out ecoli_motifs.csv                               # about 1 min
```

2,753 genes (241 TFs), 6,398 signed edges; nodes labelled TF or gene; 145 autoregulatory edges are
removed (self-loops are not modelled). Results:

- Round 1: the coherent type-1 feed-forward loop (A+>B, A+>C, B+>C): 38 distinct instances, 19.8
  expected (z 4.0); at 4 nodes it grows into the multi-output feed-forward loop (A and B activating two
  shared targets), 32 vs 11.1. Also two TFs repressing each other and a shared target (10 vs 1.1).
- With `--z-min 3` the run stops after round 1. With `--z-min 2.5`, round 2 adds the incoherent type-1
  loop (B activates A and C, A represses C): 26 vs 14.9 (z 2.8).
- Unsigned, against nulls that keep mutual pairs, the feed-forward loop is 2.0x enriched (2,055 vs
  1,044 node sets), the classic result of Shen-Orr et al. 2002.

With twins collapsed, type-to-type wiring kept in the nulls, and families:

```bash
python examples/mine_graph.py --nodes ecoli_nodes.csv --node-id gene --edges ecoli_edges.csv \
    --edge-label sign --group-labels --collapse-twins --k-max 4 --n-null 50 --support mni --score ratio \
    --min-count 10 --z-min 3 --rounds 2 --families all3 --family-n-max 40 --out ecoli_motifs.csv  # ~1 min
```

- Collapsing merges 2,753 nodes into 1,222 (the largest group: 150 genes with identical regulators).
- Round 1: the coherent feed-forward loop, 38 vs 18.0 (z 4.6); at 4 nodes, two TFs (one repressing, one
  activating) regulating the same two TFs that form a cascade (17 vs 4.3). Round 2: the incoherent type-1
  loop, 26 vs 13.2 (z 3.4), now above z 3.
- Families: pairs of distinct genes activated by at least 4 shared TFs, 38 vs 1.1 (repressed by at least 4
  shared TFs, 19 vs 0.5): the dense overlapping regulons of Shen-Orr et al. 2002. Feed-forward loops
  B -> C repressed together by at least 3 TFs: 10 vs 0.3.
- Without collapsing, the top family is two genes activated by the same 5+ TFs (69 vs 0.1), mostly genes
  of one operon, which share every regulator.

### Human, CollecTRI

Data: CollecTRI (Mueller-Dott et al. 2023), 42,990 signed TF-gene interactions for 1,185 TFs
(here a Zenodo export, record 19656135, `collectri_human_20260418.tsv`; the current version is
distributed through decoupler/OmniPath). TFs are labelled by structural class from JASPAR 2026
(`pyjaspar`); half of the edges carry CollecTRI's default activation sign, which gets its own label.

```bash
python examples/grn_build.py collectri_human_20260418.tsv collectri
python examples/grn_motifs.py collectri 4 10 3 collectri_motifs.csv 3 ratio plain mni   # about 4 min
```

With minimum-image support the top motifs are mutual regulation between two TFs of the same
structural class plus a shared target (Homeo, C2H2 zinc finger, bZIP, bHLH): 10-23 distinct instances,
4-15x enriched. This could reflect paralogous TFs regulating each other, or curation bias: literature
curation favours well-studied TFs. The feed-forward loop is only weakly enriched here (1.1x).

## Connectome examples (`examples/`)

### Trained networks with a known answer

`ann_motifs.py`: 60 small multilayer networks (4-8-4-1, pruned) trained on
y = (a XOR b) AND (c OR d). Inputs are labelled a-d, hidden units by layer, edges by weight sign;
nulls swap edges within (layer pair, sign). Growing 3-node seeds to 6 nodes recovers the XOR
circuit: a and b each drive two first-layer units with opposite signs, both units feed one
second-layer unit, and that unit inhibits the output (12 occurrences, about 0 expected).
`python examples/ann_motifs.py 60 6` (about 15 s).

### *C. elegans* (Cook et al. 2019)

Data: [Netzschleuder `celegans_2019`](https://networks.skewed.de/net/celegans_2019), network
`hermaphrodite_chemical` (or `_corrected`), CSV. **In this CSV the edges run post- to
pre-synaptic** (all 808 muscle-motor-neuron edges go muscle -> motor neuron); the example reverses
them. Nodes are labelled by neuron class from cell names (`celegans_classes.py`, 122 classes); nulls
keep in/out degree and mutual partners.

```bash
python examples/run_celegans_grow.py <folder> 3 5 20 4        # node sets; about 5 s
python examples/run_celegans_grow.py <folder> 3 5 20 4 mni    # minimum-image support
```

- Counting node sets, the top maxima are the command circuits: AVA -> DA, VA (159 vs 1.0), PVC -> DB,
  VB (50 vs 0.15), and head circuits IL1 -> RMD -> muscle, IL2 -> RME -> muscle.
- With minimum-image support, the repeated ventral-cord unit VA ⇄ VD -> body-wall muscle comes first
  (12 distinct VA-VD pairs) and grows to 5 nodes; AVA, a single left/right pair, drops out.

### *Drosophila* optic lobe connectivity, FlyWire v783

Data, into one folder (set `FLYWIRE_DATA`): `proofread_connections_783.feather` (852 MB) from
[Zenodo record 10676866](https://zenodo.org/records/10676866) (Dorkenwald et al. 2024; neurotransmitters
Eckstein et al. 2024), and [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations)
cloned as `ann/` (Schlegel et al. 2024).

```bash
export FLYWIRE_DATA=/path/to/folder
python examples/fly_build.py 600 5 right      # 30 columnar types, edges >= 5 synapses
python examples/fly_nulls.py spatial 45 6 5 10 right.csv 15 right       # node sets, 15 rounds
python examples/fly_nulls.py spatial 45 6 5 10 right_mni.csv 1 right mni
python examples/fly_compare.py right.csv left.csv                        # after the same for left
```

22,799 neurons, 120,669 connections; edge sign from each type's usual neurotransmitter. Nulls swap
a neuron's partner only for a same-type neuron in the same 45 µm bin; keep-features rounds freeze
the motifs found so far.

- Left and right lobes replicate: 70 % of 3-neuron, 54 % of 4-neuron and 44 % of 5-neuron maxima are
  found on both sides (15 rounds each).
- Mi1 and Tm3 converging on each T4 subtype appear in rounds 2-7 on both sides; with minimum-image
  support, L1 ⇄ Mi1 -> T4c comes in round 1, in 714 of the 796 columns. Tm9 -> T5 appears for all four
  T5 subtypes.
- It does not converge (new motifs keep passing z >= 10), because the spatial null mixes neighbouring
  columns and so leaves almost every within-column triad enriched.

### Where inputs land on T4 / T5 dendrites (geometry)

`fly_columns.py` assigns columnar cells to the 796 columns (Mi1 columns and hexagonal coordinates
from [OpticLobe.jl](https://github.com/hsseung/OpticLobe.jl), `data/`), `fly_synapses.py` streams the
9.5 GB `flywire_synapses_783.feather` (Zenodo 10676866) and keeps the 2.44 million synapses among
these cells, and `fly_geometry.py` measures, for every T4 / T5 cell, where each input's synapses lie
relative to the dendrite centre, in column units.

```bash
python examples/fly_columns.py OpticLobe.jl/data
python examples/fly_synapses.py
python examples/fly_geometry.py
```

Mean offset (columns; 95 % intervals about ±0.02-0.05) along each subtype's axis, about 2,900 T4 cells:

| | Mi4 / C3 | Mi1 / Tm3 | Mi9 | same-subtype T4 |
|---|---|---|---|---|
| T4a (horizontal) | -0.6 | ~0 | +0.4 | +0.4 |
| T4b (horizontal) | +0.6 | ~0 | -0.4 | -0.35 |
| T4c (vertical) | +0.9 | ~0 | -0.5 | -0.65 |
| T4d (vertical) | -1.0 | ~0 | +0.6 | +0.7 |

This reproduces, over thousands of cells, the arrangement reported from a seven-column
reconstruction (Takemura et al. 2017): Mi1 and Tm3 central, Mi9 and other T4 cells on one side, Mi4
and C3 on the other. T5 shows the same with Tm9 on one side and Tm1/Tm2 toward the other.

## Limits

- Fragment size: at most 16 nodes in the C core (`KMAX = 16`, with sub-cell-pruned and
  structural-twin-reduced canonicalisation); full enumeration grows quickly (all 5-node subgraphs
  of *C. elegans* are about 90 million), so use `grow` from small seeds (`k0 = 3` or `4`).
- Edge labels: nonzero integers in -128..127 (`mine_graph.py` codes any values as 1..127). Node
  labels: at most 65,535 distinct values. Self-loops (autoregulation) are ignored.
- Local maxima are computed with C canonical forms (`fastmotifs.local_maxima`; 70,000 fragment types
  in under a second).
- Null graphs: the C versions take about 0.3 s on 120,000 edges, most of it the Python `group`
  function called once per edge; `permuted_labels` is Python only (seconds per null). The example
  scripts other than `mine_graph.py` use the Python nulls that produced the numbers shown.
- With `support="sets"` (the default in the Python API), a motif built around one hub or one hub
  pair can have a huge count from a single instance; use `support="mni"`.
- Local maxima above the starting size are greedy (among grown candidates); `permuted_labels`, the
  graph neighbour rule, minimum-image scoring with these nulls and the family scores have no
  established benchmark.
- Families: edges among the nodes filling the repeated role are not checked; with `--undirected`,
  `--group-labels` is not available.
- Calibrated shoulders (`shoulders=True`, `screen_motifs`): with 5 pooled-total strata the smallest
  achievable stratified empirical $p$-value is `strata / (n_null + 1)`, so use at least 99 null
  graphs (199+ recommended) for `alpha = 0.05`; because observed and null graphs are counted
  symmetrically to preserve exact exchangeability, `shoulders=True` counts all fragments in each
  null graph rather than restricting nulls to observed keys. Unmodelled direct-jump spill and
  1-edit dangling-leaf shadows on very small cores ($k = 3\text{–}4$) remain identifiability limits
  when no orthogonal flank exists.

## References

- Nitta KR, Jolma A, Yin Y, et al. (2015) Conservation of transcription factor binding specificities
  across 600 million years of bilateria evolution. eLife.
- Shen-Orr SS, Milo R, Mangan S, Alon U (2002) Network motifs in the transcriptional regulation network
  of *Escherichia coli*. Nature Genetics 31:64-68.
- Milo R, et al. (2002) Network motifs: simple building blocks of complex networks. Science 298:824-827.
- Mangan S, Alon U (2003) Structure and function of the feed-forward loop network motif. PNAS 100:11980-11985.
- Maslov S, Sneppen K (2002) Specificity and stability in topology of protein networks. Science 296:910-913.
- Wernicke S (2006) Efficient detection of network motifs. IEEE/ACM Trans Comput Biol Bioinform 3:347-359.
- Mueller-Dott S, et al. (2023) Expanding the coverage of regulons from high-confidence prior knowledge
  for accurate estimation of transcription factor activities. Nucleic Acids Research.
- RegulonDB v12.0: a comprehensive resource of transcriptional regulation in *E. coli* K-12 (2024).
  Nucleic Acids Research.
- Cook SJ, et al. (2019) Whole-animal connectomes of both *Caenorhabditis elegans* sexes. Nature 571:63-71.
- Dorkenwald S, et al. (2024) Neuronal wiring diagram of an adult brain. Nature.
- Schlegel P, et al. (2024) Whole-brain annotation and multi-connectome cell typing of *Drosophila*. Nature 634:139-152.
- Eckstein N, Bates AS, et al. (2024) Neurotransmitter classification from electron microscopy images
  at synaptic sites in *Drosophila melanogaster*. Cell.
- Takemura S, et al. (2017) The comprehensive connectome of a neural substrate for 'ON' motion
  detection in *Drosophila*. eLife.

Follow the data providers' terms (RegulonDB, CollecTRI and its sources, FlyWire, Netzschleuder)
when using their data.
