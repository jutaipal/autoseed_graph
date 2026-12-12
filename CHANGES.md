# Changes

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
